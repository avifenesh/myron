"""Peak memory of a join, a leave and a capacity growth of a batched affine8
cache, driven through the functions the server runs (the scheduler's patched
mlx-lm cache join and batch filter). Synthetic caches in the Glimmer 1.5 layout:
packed affine8 global layers (2 KV heads x 128) and dense sliding layers."""

import argparse
import ctypes
import gc
import importlib
import json
import os
import threading
import time

import mlx.core as mx

parser = argparse.ArgumentParser()
parser.add_argument("--tokens", type=int, default=65536)
parser.add_argument("--device", default="cpu")
parser.add_argument("--ops", default="join,join_lazy,leave,growth")
parser.add_argument("--layers", type=int, default=13)
parser.add_argument("--sliding", type=int, default=3)
parser.add_argument("--scale-flush", action="store_true")
parser.add_argument("--trace", action="store_true")
parser.add_argument("--leave-row", type=int, default=0)
args = parser.parse_args()

HEADS, DIM, WINDOW = 2, 128, 2048

from omlx.affine4 import Affine8KVCache  # noqa: E402

_seed_kv = mx.random.normal((3, HEADS, 1, DIM)).astype(mx.bfloat16)
REF = Affine8KVCache()
REF.update_and_fetch(_seed_kv[:1], _seed_kv[:1])
mx.eval(REF.state)
TOKEN = (REF.key_codec.quantize(_seed_kv), REF.value_codec.quantize(_seed_kv))
mx.eval(TOKEN)

if args.device == "cpu":
    mx.set_default_device(mx.cpu)

import omlx  # noqa: E402
import omlx.scheduler as sched  # noqa: E402
from mlx_lm.models.cache import RotatingKVCache  # noqa: E402
from mlx_vlm.turboquant import (  # noqa: E402
    TurboQuantMSEState,
    _QuantizedStateProxy,
    _state_length,
)
from omlx import turboquant_kv as tq  # noqa: E402
from omlx.patches.turboquant_attention import (  # noqa: E402
    apply_turboquant_attention_patch,
)

apply_turboquant_attention_patch()
generate = importlib.import_module("mlx_lm.generate")
if args.scale_flush:
    sched._RESTORE_POOL_FLUSH_BYTES = int(4 * 1024**3 * args.tokens / 1_000_000)

_libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
_rusage = (ctypes.c_uint64 * 40)()


def footprint():
    _libproc.proc_pid_rusage(os.getpid(), 2, ctypes.byref(_rusage))
    return int(_rusage[9])


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.stop = False
        self.total = self.pool = self.foot = 0

    def sample(self):
        active, pool = mx.get_active_memory(), mx.get_cache_memory()
        self.total = max(self.total, active + pool)
        self.pool = max(self.pool, pool)
        self.foot = max(self.foot, footprint())

    def run(self):
        while not self.stop:
            self.sample()
            time.sleep(0.0005)


def measure(name, fn, **extra):
    gc.collect()
    mx.synchronize()
    mx.clear_cache()
    active = mx.get_active_memory()
    foot = footprint()
    mx.reset_peak_memory()
    sampler = Sampler()
    sampler.sample()
    sampler.start()
    start = time.perf_counter()
    out = fn()
    mx.synchronize()
    seconds = time.perf_counter() - start
    sampler.stop = True
    sampler.join()
    sampler.sample()
    result = {
        "op": name,
        "tokens": args.tokens,
        "device": args.device,
        "peak_active_extra": mx.get_peak_memory() - active,
        "peak_active_plus_pool_extra": sampler.total - active,
        "peak_pool": sampler.pool,
        "peak_footprint_extra": sampler.foot - foot,
        "pool_after": mx.get_cache_memory(),
        "active_after_extra": mx.get_active_memory() - active,
        "seconds": round(seconds, 4),
        **extra,
    }
    print(json.dumps(result), flush=True)
    return out


def packed(ref, tokens, capacity, salt):
    fields = []
    for i, field in enumerate(ref):
        tail = tuple(field.shape[3:])
        block = min(capacity, 4096)
        base = mx.random.randint(
            0, 1 << 20, (1, field.shape[1], block, *tail), key=mx.random.key(salt * 7 + i)
        )
        reps = -(-capacity // block)
        full = mx.tile(base, (1, 1, reps) + (1,) * len(tail))[:, :, :capacity]
        fields.append(mx.contiguous((full + salt).astype(field.dtype)))
    return TurboQuantMSEState(*fields)


def single(tokens, salt):
    step = tq._growth_step(tokens)
    capacity = (tokens + step) // step * step
    state = (
        packed(REF.keys, tokens, capacity, salt),
        packed(REF.values, tokens, capacity, salt + 1),
    )
    meta = (str(tokens), *REF.meta_state[1:])
    cache = Affine8KVCache.from_state(state, meta)
    assert cache.offset == tokens and _state_length(cache.keys) == capacity
    return cache


def sliding(salt):
    cache = RotatingKVCache(max_size=WINDOW)
    kv = mx.random.normal((1, HEADS, WINDOW + 64, DIM), key=mx.random.key(salt))
    cache.update_and_fetch(kv.astype(mx.bfloat16), kv.astype(mx.bfloat16))
    return cache


def request(tokens, salt):
    layers = [single(tokens, salt * 100 + 2 * i) for i in range(args.layers)]
    layers += [sliding(salt * 100 + 60 + i) for i in range(args.sliding)]
    mx.eval([c.state for c in layers])
    return layers


def nbytes(layers):
    return sum(int(c.nbytes) for c in layers)


def rows(count):
    lengths = [args.tokens, args.tokens - 37, args.tokens - 11][:count]
    return [request(n, salt + 1) for salt, n in enumerate(lengths)]


def batch_of(requests):
    host = generate._merge_caches([requests[0]])
    for joiner in requests[1:]:
        host = generate._extend_cache(host, joiner)
    return host


def _token(rows, hidden):
    zero = (hidden * 0).reshape(rows, 1, 1)
    return tuple(
        TurboQuantMSEState(state.norms[:rows] + zero, state.indices[:rows])
        for state in TOKEN
    )


def decode_step(layers, rows):
    """One token shaped like the forward: every layer's append hangs off the
    hidden state, every layer reads its cache, and one eval runs at the end."""
    hidden = mx.zeros((rows, 1), mx.float32)
    for cache in layers:
        for _ in range(24):
            hidden = hidden * 0.999 + 0.001
        cache._try_fused_kv_quantize = lambda k, v, h=hidden: _token(rows, h)
        states = cache.update_and_fetch(_seed_kv[:rows], _seed_kv[:rows])
        if args.trace:
            print("    after update:", mx.get_active_memory() - TRACE_BASE[0], mx.get_cache_memory())
        for state in states:
            if isinstance(state, _QuantizedStateProxy):
                state = state._state
            hidden = hidden + state.norms[:, :, -1:].sum(axis=(1, 2)).reshape(rows, 1)
    mx.eval(hidden)
    mx.eval([(c.keys, c.values) for c in layers])
    if args.trace:
        print("    after eval:", mx.get_active_memory() - TRACE_BASE[0], mx.get_cache_memory())


TRACE_BASE = [0]


def trace_layers():
    original = sched._eval_cache_layer
    log = []

    def wrapped(layer, *a, **kw):
        before = (mx.get_active_memory(), mx.get_cache_memory())
        original(layer, *a, **kw)
        log.append(
            (type(layer).__name__, before, (mx.get_active_memory(), mx.get_cache_memory()))
        )

    sched._eval_cache_layer = wrapped
    return original, log


def op_join(lazy=False):
    requests = rows(3)
    row = nbytes(requests[2])
    host = batch_of(requests[:2])
    joiner = requests[2]
    del requests
    mx.eval([c.state for c in host])
    steady = nbytes(host) + row
    original, log = trace_layers()

    def lazy_join():
        for a, b in zip(host, joiner):
            sched._extend_cache_layer(a, b)
        mx.eval([c.state for c in host])
        return host

    def real_join():
        return generate._extend_cache(host, joiner)

    host = measure(
        "join_lazy" if lazy else "join",
        lazy_join if lazy else real_join,
        row_bytes=row,
        steady_bytes=steady,
    )
    sched._eval_cache_layer = original
    if args.trace:
        base = log[0][1][0] if log else 0
        for name, before, after in log:
            print(
                f"  layer {name}: active {before[0] - base:+d} -> {after[0] - base:+d}, "
                f"pool {before[1]} -> {after[1]}"
            )
    assert nbytes(host) > 0


def fake_batch(layers, count):
    batch = generate.GenerationBatch.__new__(generate.GenerationBatch)
    batch.uids = list(range(count))
    batch.prompt_cache = layers
    batch.tokens = [[0] for _ in range(count)]
    batch.samplers = [None] * count
    batch.logits_processors = [None] * count
    batch.max_tokens = [1] * count
    batch.stop_sequences = [None] * count
    batch._next_tokens = mx.zeros((count,), mx.int32)
    batch._next_logprobs = [None] * count
    batch._token_context = [None] * count
    batch._num_tokens = [0] * count
    batch._matchers = [None] * count
    return batch


def op_leave():
    requests = rows(3)
    row = nbytes(requests[0])
    batch = fake_batch(batch_of(requests), 3)
    del requests
    mx.eval([c.state for c in batch.prompt_cache])
    steady = nbytes(batch.prompt_cache)
    kept = {}

    def leave():
        # GenerationBatch.next builds the finished row's response, then filters.
        finished = [c.extract(args.leave_row) for c in batch.prompt_cache]
        patched = getattr(sched, "_patched_generation_batch_filter", None)
        keep = [i for i in range(3) if i != args.leave_row]
        (patched or generate.GenerationBatch.filter)(batch, keep)
        if args.trace:
            first = batch.prompt_cache[0]
            print(
                "    after filter rows_view", getattr(first, "_rows_view", None),
                "rows", first.left_padding.shape, type(first).filter.__qualname__,
                type(first).filter.__module__, type(batch.prompt_cache).__name__,
            )
        kept["after_filter"] = (mx.get_active_memory(), mx.get_cache_memory())
        detach = getattr(sched, "_detach_finished_row", None)
        # Without the detach copy, the store payload is cut to its unsaved tail.
        return detach(finished) if detach is not None else None

    active = None
    gc.collect()
    mx.synchronize()
    mx.clear_cache()
    active = mx.get_active_memory()
    finished = measure("leave", leave, row_bytes=row, steady_bytes=steady)
    print(
        json.dumps(
            {
                "op": "leave_after_filter",
                "active_extra": kept["after_filter"][0] - active,
                "pool": kept["after_filter"][1],
            }
        )
    )

    if args.trace:
        first = batch.prompt_cache[0]
        print(
            "    rows_view", getattr(first, "_rows_view", None),
            "update_and_fetch", type(first).update_and_fetch.__qualname__,
            type(first).update_and_fetch.__module__,
        )
    TRACE_BASE[0] = mx.get_active_memory()
    measure(
        "leave_next_token",
        lambda: decode_step(batch.prompt_cache[: args.layers], 2),
        row_bytes=row,
        steady_bytes=steady,
    )
    del finished


def exact_capacity(cache):
    end = cache._phys_end
    for name in ("keys", "values"):
        state = getattr(cache, name)
        fields = [mx.contiguous(f[:, :, :end]) for f in state]
        setattr(cache, name, TurboQuantMSEState(*fields))
    cache._cached_state = None
    cache._cached_state_offset = -1


def set_spare(cache, spare):
    end = cache._phys_end
    for name in ("keys", "values"):
        fields = []
        for f in getattr(cache, name):
            pad = mx.zeros((f.shape[0], f.shape[1], spare, *f.shape[3:]), f.dtype)
            fields.append(mx.contiguous(mx.concatenate([f[:, :, :end], pad], axis=2)))
        setattr(cache, name, TurboQuantMSEState(*fields))
    cache._cached_state = None
    cache._cached_state_offset = -1


def op_growth_paced():
    from omlx.patches.vlm_batch_kv_capacity import (
        allow_early_kv_growth,
        take_early_kv_growth,
    )

    requests = rows(3)
    row = nbytes(requests[0])
    layers = batch_of(requests)[: args.layers]
    del requests
    step_tokens = tq._growth_step(layers[0]._phys_end)
    for cache in layers:
        set_spare(cache, step_tokens // 2 - 1)
    mx.eval([(c.keys, c.values) for c in layers])
    steady = nbytes(layers)
    before = [_state_length(c.keys) for c in layers]
    times = []

    def run():
        deferred = None
        allow_early_kv_growth(True)
        for i in range(1, args.layers * 9 + 12):
            start = time.perf_counter()
            decode_step(layers, 3)
            times.append(time.perf_counter() - start)
            if deferred is not None and i >= deferred:
                sched._sync_and_clear_cache()
                deferred = None
            if take_early_kv_growth():
                deferred = i + 8
            allow_early_kv_growth(deferred is None)

    measure("growth_paced", run, row_bytes=row, steady_bytes=steady)
    allow_early_kv_growth(False)
    grown = sum(_state_length(c.keys) > b for c, b in zip(layers, before))
    print(
        json.dumps(
            {
                "op": "growth_paced_steps",
                "layers_grown": grown,
                "steps": len(times),
                "max_step_s": round(max(times), 4),
                "median_step_s": round(sorted(times)[len(times) // 2], 4),
            }
        )
    )


def op_growth():
    requests = rows(3)
    row = nbytes(requests[0])
    layers = batch_of(requests)[: args.layers]
    del requests
    for cache in layers:
        exact_capacity(cache)
    mx.eval([(c.keys, c.values) for c in layers])
    steady = nbytes(layers)
    before = _state_length(layers[0].keys)

    def step():
        decode_step(layers, 3)

    measure("growth", step, row_bytes=row, steady_bytes=steady)
    assert _state_length(layers[0].keys) > before
    measure("growth_next_step", step, row_bytes=row, steady_bytes=steady)


print(json.dumps({"omlx": omlx.__file__, "mlx": mx.__version__, "flush": sched._RESTORE_POOL_FLUSH_BYTES}))
for op in args.ops.split(","):
    if op == "join":
        op_join()
    elif op == "join_lazy":
        op_join(lazy=True)
    elif op == "leave":
        op_leave()
    elif op == "growth":
        op_growth()
    elif op == "growth_paced":
        op_growth_paced()
    gc.collect()
    mx.clear_cache()
