# Scratch probe: memory and bytes copied when one row of a decoding batch crosses a
# cache block boundary, on synthetic caches of the Muse Glimmer 1.5 30B layout
# (13 global layers with 8-bit affine KV, 39 sliding layers with a 2048-token
# window, 2 KV heads of 128 dims, bf16). CPU stream, no model.
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--tokens", default="16384,32768,65536")
ap.add_argument("--rows", type=int, default=3)
ap.add_argument("--affine-layers", type=int, default=13)
ap.add_argument("--rotating-layers", type=int, default=39)
ap.add_argument("--window", type=int, default=2048)
ap.add_argument("--heads", type=int, default=2)
ap.add_argument("--dim", type=int, default=128)
ap.add_argument("--extrapolate", default="988000,1000000")
ap.add_argument("--extras", action="store_true", help="also measure a join and a leave")
args = ap.parse_args()
sys.path.insert(0, args.root)

import mlx.core as mx
from mlx.utils import tree_flatten
from mlx_vlm.models import cache as vlm_cache

import omlx
from omlx.affine4 import Affine8KVCache, BatchAffine8KVCache
from omlx.patches.mlx_lm_mtp import batch_generator as bg
from omlx.patches.mlx_lm_mtp import cache_rollback, fused_batch

mx.set_default_device(mx.cpu)
cache_rollback.apply()
H, D, W = args.heads, args.dim, args.window
CHUNK = 4096


def kv(rows, tokens, seed):
    return mx.random.normal((rows, H, tokens, D), key=mx.random.key(seed)).astype(mx.bfloat16)


def state_arrays(cache):
    return [a for _, a in tree_flatten(cache.state) if isinstance(a, mx.array)]


def nbytes(cache):
    return sum(a.nbytes for a in state_arrays(cache))


def settle(caches):
    mx.eval([state_arrays(c) for c in caches])


def build_row(tokens, seed):
    row = []
    block = kv(1, CHUNK, seed)
    mx.eval(block)
    for layer in range(args.affine_layers):
        cache = Affine8KVCache()
        done = 0
        while done < tokens:
            n = min(CHUNK, tokens - done)
            cache.update_and_fetch(block[:, :, :n], block[:, :, :n])
            mx.eval(state_arrays(cache))
            done += n
        row.append(cache)
    window = kv(1, W, seed + 1)
    one = kv(1, 1, seed + 2)
    mx.eval(window, one)
    for layer in range(args.rotating_layers):
        cache = vlm_cache.RotatingKVCache(W)
        cache.update_and_fetch(window, window)
        for _ in range(4):
            cache.update_and_fetch(one, one)
        mx.eval(cache.keys, cache.values)
        row.append(cache)
    return row


def build_batch(tokens, rows):
    row_caches = [build_row(tokens, 10 * r) for r in range(rows)]
    merged = bg._merge_row_caches(row_caches)
    settle(merged)
    del row_caches
    return merged


class Stub:
    """Appends one token to every layer cache, as a decode forward does."""

    def __call__(self, inputs, cache=None, return_hidden=False, **kwargs):
        rows = inputs.shape[0]
        step = mx.broadcast_to(kv(1, 1, 99), (rows, H, 1, D))
        for layer in cache:
            layer.update_and_fetch(step, step)
        out = mx.zeros((rows, 1, 8))
        return out, out


def measured(fn):
    mx.clear_cache()
    active = mx.get_active_memory()
    mx.reset_peak_memory()
    started = time.perf_counter()
    result = fn()
    seconds = time.perf_counter() - started
    peak = mx.get_peak_memory() - active
    return result, dict(peak_extra=peak, seconds=round(seconds, 4))


def boundary_before(cache, row_index):
    """The private-row path: extract the row, forward it alone, merge every row again."""
    model = Stub()
    gen_batch = SimpleNamespace(uids=list(range(args.rows)), prompt_cache=cache)
    gen_batch.extract_cache = lambda i: [c.extract(i) for c in gen_batch.prompt_cache]

    def run():
        row = [c.extract(row_index) for c in cache]
        bg._call_backbone_captured(model, mx.zeros((1, 1), dtype=mx.uint32), row)
        bg._clear_rollback(row)
        settle(row)
        private = sum(nbytes(c) for c in row)
        bg._replace_cache_rows(gen_batch, {row_index: row})
        settle(gen_batch.prompt_cache)
        return private

    private, stats = measured(run)
    merged = sum(nbytes(c) for c in gen_batch.prompt_cache)
    stats["bytes_copied"] = private + merged
    return gen_batch.prompt_cache, stats


def boundary_after(cache, row_index):
    """The in-batch path: every row forwards the token, the other rows are put back."""
    model = Stub()
    batch = SimpleNamespace(uids=list(range(args.rows)), model=model, prompt_cache=cache)
    row = SimpleNamespace(uids=[row_index], model=model)
    rebuilt_before = [id(c) for c in cache]

    def run():
        fused_batch._step_row_in_batch(
            batch, cache, row_index, row, mx.zeros((1,), dtype=mx.uint32)
        )
        settle(cache)

    _, stats = measured(run)
    rebuilt = [c for c, old in zip(cache, rebuilt_before) if id(c) != old]
    token = (nbytes(cache[0]) // max(1, int(cache[0].offset.max().item()))) if cache else 0
    stats["bytes_copied"] = sum(2 * nbytes(c) for c in rebuilt) + token * args.affine_layers
    stats["layers_rebuilt"] = len(rebuilt)
    return cache, stats


def main():
    print("omlx from", omlx.__file__, "mlx", mx.__version__)
    results = []
    for tokens in [int(t) for t in args.tokens.split(",")]:
        entry = dict(tokens=tokens, rows=args.rows)
        cache = build_batch(tokens, args.rows)
        affine = sum(nbytes(c) for c in cache[: args.affine_layers])
        rotating = sum(nbytes(c) for c in cache[args.affine_layers :])
        entry["affine_bank_bytes"] = affine
        entry["rotating_bank_bytes"] = rotating
        entry["affine_bytes_per_row_token"] = affine / args.rows / tokens
        cache, entry["before"] = boundary_before(cache, 1)
        cache, entry["before_again"] = boundary_before(cache, 0)
        if hasattr(fused_batch, "_step_row_in_batch"):
            cache, entry["after"] = boundary_after(cache, 1)
            cache, entry["after_again"] = boundary_after(cache, 2)
        if args.extras:
            # A row leaves, then a row of the same length joins.
            def leave():
                for layer in cache:
                    layer.filter([1, 2])
                settle(cache)

            _, entry["leave_first_row"] = measured(leave)
            joiner = build_batch(tokens, 1)

            def join():
                for layer, other in zip(cache, joiner):
                    layer.extend(other)
                settle(cache)

            _, entry["join_third_row"] = measured(join)
            del joiner
        results.append(entry)
        del cache
        mx.clear_cache()
        print(json.dumps(entry))
    per_token = results[-1]["affine_bytes_per_row_token"]
    if len(results) < 2:
        return
    xs = [r["tokens"] for r in results]

    def fit(name, key):
        # Least squares line through the measured sizes.
        ys = [r[name][key] for r in results]
        mean_x, mean_y = sum(xs) / len(xs), sum(ys) / len(ys)
        slope = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / sum(
            (x - mean_x) ** 2 for x in xs
        )
        return slope, mean_y - slope * mean_x

    for target in [int(t) for t in args.extrapolate.split(",")]:
        line = dict(
            tokens=target,
            rows=args.rows,
            affine_bank_gb=round(per_token * target * args.rows / 1e9, 2),
        )
        for name in ("before", "after", "leave_first_row", "join_third_row"):
            if name not in results[-1]:
                continue
            line[name] = {}
            for key, unit, scale in (
                ("peak_extra", "peak_extra_gb", 1e9),
                ("bytes_copied", "bytes_copied_gb", 1e9),
                ("seconds", "seconds_cpu", 1),
            ):
                if key not in results[-1][name]:
                    continue
                slope, base = fit(name, key)
                line[name][unit] = round((base + slope * target) / scale, 3)
        print("extrapolated", json.dumps(line))

main()
