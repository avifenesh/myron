#!/usr/bin/env python3
"""Time the served Glimmer language model at fabricated cache depths, split by component.

usage: context_depth_profile.py MODEL_DIR --format native|affine8 [--depths 0,50000,100000,250000,500000,1000000]
                                [--real-depths 20480] [--rows 9,3] [--runs 3] [--step-runs 12] [--experiments]
                                [--out FILE]

For each depth it times one prefill chunk, one multi-row verify forward and one one-row step, as oMLX runs them:
the same runtime patches, the same cache classes (a sliding-window RotatingKVCache on 39 layers, and on the 13
global layers a KVCache for native BF16 or an Affine8KVCache for the 8-bit format), the server's prefill chunk
size and its evaluation points. At least two real chunks build the caches and fill the sliding windows, then the
global layers' keys and values are replaced by random ones of the wanted length in the same class, dtype and
layout, with the spare capacity the server reserves.

Each case is timed twice. "total" is the forward as the server evaluates it. The split repeats it with an
evaluation and a synchronize around every attention call and every cache append, so each part can be timed alone:
global-layer attention, sliding-layer attention, cache appends, the head, and the rest (projections, MLP, norms).
The depth-0 row times the prefill chunk on an empty cache and the decode forwards on the two real chunks.
--real-depths builds the listed depths by a real prefill instead, to check the fabricated caches against one.
--experiments adds, per depth, candidate changes tried on one global layer's attention with the engine's own
kernels (row grouping and token partitions of the int8 kernel, the prefill route with and without the
dequantization, query block sizes of the fused attention, a matrix-product yardstick). They change module
attributes for the duration of a measurement only.
"""
import argparse
import collections
import inspect
import json
import os
import re
import statistics
import subprocess
import sys
import time

import mlx.core as mx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from out_file import out_file, save

GIB = 1024**3
BLOCK = 8192  # tokens of random keys and values that are tiled to the wanted depth
PARTS = ("attn_global", "attn_sliding", "append_global", "append_sliding", "head")


def available_bytes():
    """Free, inactive and speculative pages: what a new allocation can take without swapping."""
    out = subprocess.run(["vm_stat"], capture_output=True, text=True, check=True).stdout
    page = int(re.search(r"page size of (\d+)", out).group(1))
    return page * sum(int(re.search(rf"Pages {kind}:\s+(\d+)", out).group(1)) for kind in ("free", "inactive", "speculative"))


def arrays_of(x):
    if isinstance(x, mx.array):
        return [x]
    state = getattr(x, "_state", x)
    return [a for a in state if isinstance(a, mx.array)] if isinstance(state, tuple) else []


def settle(*arrays):
    mx.eval(*arrays)
    mx.synchronize()


def tile_tokens(block, length):
    """Repeat a (batch, heads, tokens, ...) block along the token axis into its own buffer of length tokens."""
    reps, rest = divmod(length, block.shape[2])
    parts = [block] * reps + ([block[:, :, :rest]] if rest else [])
    out = mx.contiguous(mx.concatenate(parts, axis=2) if len(parts) > 1 else parts[0])
    mx.eval(out)
    return out


def is_sliding(cache):
    return type(cache).__name__ == "RotatingKVCache"


class Split:
    """Wall time per component of one forward; active only on instrumented runs."""

    def __init__(self):
        self.on = False
        self.mode = None
        self.layers = 0
        self.reset()

    def reset(self):
        self.acc = collections.defaultdict(float)
        self.layer = 0
        self.body_end = None

    def add(self, name, start):
        self.acc[name] += time.perf_counter() - start


def install_split(split, language, cache_classes):
    """Wrap the attention entry, the cache appends and the decoder stack with timers. No engine file changes."""
    inner_sdpa = language.scaled_dot_product_attention

    def timed_sdpa(queries, keys, values, cache=None, scale=1.0, mask=None, sinks=None):
        if not split.on:
            return inner_sdpa(queries, keys, values, cache=cache, scale=scale, mask=mask)
        # The server evaluates only the cache states after a prefill chunk, so the last layer's attention
        # output is never needed there. Leave it lazy, as the server does.
        dead = split.mode == "prefill" and split.layer == split.layers - 1
        split.layer += 1
        ready = arrays_of(keys) + arrays_of(values) + ([mask] if isinstance(mask, mx.array) else [])
        settle(*ready, *([] if dead else [queries]))
        start = time.perf_counter()
        out = inner_sdpa(queries, keys, values, cache=cache, scale=scale, mask=mask)
        if dead:
            mx.synchronize()
        else:
            settle(out)
        split.add("attn_sliding" if is_sliding(cache) else "attn_global", start)
        return out

    language.scaled_dot_product_attention = timed_sdpa

    def wrap_append(cls):
        inner = cls.update_and_fetch
        name = "append_sliding" if cls.__name__ == "RotatingKVCache" else "append_global"

        def timed_append(self, keys, values):
            if not split.on:
                return inner(self, keys, values)
            settle(keys, values)
            start = time.perf_counter()
            out = inner(self, keys, values)
            settle(*arrays_of(out[0]), *arrays_of(out[1]))
            split.add(name, start)
            return out

        cls.update_and_fetch = timed_append

    for cls in cache_classes:
        wrap_append(cls)

    inner_stack = language.TextModel.__call__

    def timed_stack(self, *args, **kwargs):
        out = inner_stack(self, *args, **kwargs)
        if split.on and split.mode != "prefill":
            settle(out)
            split.body_end = time.perf_counter()
        return out

    language.TextModel.__call__ = timed_stack


def args_experiments_long(args, depth):
    """The long-row experiments run one launch for seconds at depth; keep them to the depths asked for."""
    return depth in {int(d) for d in args.long_experiment_depths.split(",") if d}


class Profile:
    def __init__(self, args):
        from omlx.patches.mlx_vlm_muse_glimmer_compat import (
            apply_mlx_vlm_muse_glimmer_compat_patch,
        )

        apply_mlx_vlm_muse_glimmer_compat_patch()
        from mlx_vlm.models import cache as vlm_cache
        from mlx_vlm.models.muse_glimmer import language
        from mlx_vlm.utils import load
        from omlx.patches import qwen35_verify_qmm as verify_qmm
        from omlx.patches.mlx_lm_mtp import cache_rollback, drafter_target
        from omlx.scheduler import SchedulerConfig

        self.args = args
        self.fmt = args.format
        self.vlm_cache, self.verify_qmm, self.rollback = vlm_cache, verify_qmm, cache_rollback
        model, _ = load(args.model)
        self.lm = model.language_model
        # The model type has no prefill floor in the scheduler, so a chunk is the config default.
        self.chunk = args.chunk or SchedulerConfig().prefill_step_size
        self.capture = [int(i) for i in args.capture.split(",")]
        self.real_depths = {int(d) for d in args.real_depths.split(",") if d}
        self.patches = {}

        def attempt(name, fn):
            try:
                self.patches[name] = bool(fn())
            except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as error:
                # The engine treats each of these patches as optional too.
                self.patches[name] = f"not applied: {type(error).__name__}"

        # The order the engine applies them in for this model (engine/vlm.py).
        attempt("cache_rollback", cache_rollback.apply)
        attempt("verify_qmm", verify_qmm.apply_verify_qmm_patch)
        attempt("drafter_target", lambda: drafter_target.apply(self.lm))
        if self.fmt == "affine8":
            from omlx.patches.turboquant_attention import (
                apply_turboquant_attention_patch,
            )

            attempt("turboquant_attention", apply_turboquant_attention_patch)
        from omlx.patches.qwen35_q4_mlp import (
            apply_muse_glimmer_q4_prefill_patch,
            apply_qwen35_q4_mlp_patch,
            apply_qwen35_q4_prefill_linear_patch,
        )
        from omlx.patches.qwen35_verify_sdpa_split import (
            apply_qwen35_verify_sdpa_split_patch,
        )
        from omlx.patches.sdpa256_attention import apply_sdpa256_attention_patch

        attempt("sdpa256_attention", apply_sdpa256_attention_patch)
        attempt("verify_sdpa_split", apply_qwen35_verify_sdpa_split_patch)
        attempt("q4_mlp", apply_qwen35_q4_mlp_patch)
        attempt("q4_prefill_linear", lambda: apply_qwen35_q4_prefill_linear_patch(model))
        attempt("muse_q4_prefill", apply_muse_glimmer_q4_prefill_patch)

        self.split = Split()
        self.split.layers = len(self.lm.model.layers)
        install_split(self.split, language, {type(c) for c in self.fresh_cache()})
        mx.random.seed(7)

    def fresh_cache(self):
        """The cache list the scheduler hands to prefill: affine formats convert the global layers at entry."""
        cache = self.lm.make_cache()
        if self.fmt == "affine8":
            from omlx.turboquant_kv import quantized_cache_class

            packed = quantized_cache_class("affine8")
            for i, c in enumerate(cache):
                if isinstance(c, self.vlm_cache.KVCache):
                    cache[i] = packed.from_cache(c, bits=8.0)
            if self.args.final_layer:
                # The scheduler marks the last layer's cache in engines that leave its prefill output lazy.
                if not hasattr(type(cache[-1]), "final_layer"):
                    raise SystemExit("this engine has no final_layer flag on its packed cache")
                cache[-1].final_layer = True
        return cache

    def ids(self, tokens):
        return mx.random.randint(1000, 150000, (1, tokens))

    def forward(self, mode, cache, ids, instrument):
        split = self.split
        split.reset()
        split.on, split.mode = instrument, mode
        mx.synchronize()
        start = time.perf_counter()
        if mode == "prefill":
            # scheduler.py: the chunk's logits stay lazy, only the cache states are evaluated.
            self.lm(ids, cache=cache)
            mx.eval([c.state for c in cache])
        else:
            # batch_generator._call_backbone_impl: undo stash and verify kernels armed around the forward.
            self.rollback.set_undo_armed(True)
            self.verify_qmm.set_verify_qmm_armed(True, row_exact=False)
            try:
                out = self.lm(ids, cache=cache, return_hidden=True, capture_layer_ids=self.capture)
                mx.eval(out.logits, out.hidden_states, [c.state for c in cache])
            finally:
                self.verify_qmm.set_verify_qmm_armed(False)
                self.rollback.set_undo_armed(False)
        mx.synchronize()
        end = time.perf_counter()
        split.on = False
        parts = dict(split.acc)
        if instrument and split.body_end is not None:
            parts["head"] = end - split.body_end
        return end - start, parts

    def inflate(self, cache, depth):
        """Replace the global layers' state by random keys and values of the wanted depth."""
        capacity = -(-(depth + 4 * self.chunk) // 256) * 256
        for c in cache:
            if is_sliding(c):
                c.offset = depth
                continue
            if self.fmt == "native":
                keys, values = c.keys, c.values
                shape = (*keys.shape[:2], BLOCK, keys.shape[3])
                spread = mx.std(values[:, :, : c.offset].astype(mx.float32))
                c.keys = tile_tokens(mx.random.normal(shape).astype(keys.dtype), capacity)
                c.values = tile_tokens((mx.random.normal(shape) * spread).astype(values.dtype), capacity)
            else:
                real_keys, real_values = c.keys, c.values
                shape = (*real_keys.norms.shape[:2], BLOCK, c.key_codec.dim)
                packed = []
                for codec, real in ((c.key_codec, real_keys), (c.value_codec, real_values)):
                    state = codec.quantize(mx.random.normal(shape))
                    if (state.norms.dtype, state.indices.dtype, state.indices.shape[-1]) != (
                            real.norms.dtype, real.indices.dtype, real.indices.shape[-1]):
                        raise SystemExit("the fabricated packed state differs from the layout a real chunk wrote")
                    packed.append(type(real)(tile_tokens(state.norms, capacity), tile_tokens(state.indices, capacity)))
                c.keys, c.values = packed
            self.rewind([c], depth)
        mx.eval([c.state for c in cache])

    def layout(self, cache):
        c = next(c for c in cache if not is_sliding(c))

        def describe(state):
            if self.fmt == "native":
                return [list(state.shape), str(state.dtype)]
            return {"scales": [list(state.norms.shape), str(state.norms.dtype)],
                    "codes": [list(state.indices.shape), str(state.indices.dtype)]}

        return {"class": f"{type(c).__module__}.{type(c).__name__}", "offset": int(c.offset),
                "keys": describe(c.keys), "values": describe(c.values)}

    def rewind(self, cache, depth):
        """Reset global write cursors. No timed append overwrites the prefix."""
        for c in cache:
            if is_sliding(c):
                continue
            c.offset = depth
            if hasattr(c, "_cached_state"):
                c._cached_state, c._cached_state_offset = None, -1

    def fixed_depth(self, cache):
        """Restore the overwritten sliding banks and global cursors between timed calls."""
        depth = next(c.offset for c in cache if not is_sliding(c))
        windows = [(c, c.meta_state, c.keys, c.values) for c in cache if is_sliding(c)]

        def trial():
            self.rewind(cache, depth)
            for c, metadata, keys, values in windows:
                c.keys, c.values = keys + 0, values + 0
                c.meta_state = metadata
                c._mtp_undo = None
            mx.eval([c.state for c, *_ in windows])
            return cache, lambda: None

        return trial

    def cache_bytes(self, depth):
        tokens = depth + 4 * self.chunk
        per_token = 2 * 128 * 2 * 2 if self.fmt == "native" else 2 * (128 + 4) * 2
        return 13 * tokens * per_token

    def time_case(self, mode, tokens, runs, step):
        """Median of runs after one warm-up, without and with the split."""
        mx.reset_peak_memory()
        report = {}
        for instrument in (False, True):
            totals, samples = [], []
            for i in range(runs + 1):
                cache, after = step()
                total, split = self.forward(mode, cache, self.ids(tokens), instrument)
                after()
                if i:
                    totals.append(total)
                    if instrument:
                        sample = {name: split.get(name, 0.0) for name in PARTS}
                        sample["rest"] = total - sum(sample.values())
                        samples.append(sample)
            if instrument:
                report["split_total_ms"] = round(1e3 * statistics.median(totals), 2)
                report["split_ms"] = {
                    name: round(1e3 * statistics.median(s[name] for s in samples), 2) for name in (*PARTS, "rest")
                }
                report["split_runs_ms"] = [
                    {k: round(1e3 * v, 4) for k, v in dict(total=t, **s).items()} for t, s in zip(totals, samples)
                ]
            else:
                report["total_ms"] = round(1e3 * statistics.median(totals), 2)
                report["runs_ms"] = [round(1e3 * t, 1) for t in totals]
        report["peak_gib"] = round(mx.get_peak_memory() / GIB, 2)
        return report

    def floors(self, cache):
        """One global layer's stored keys and values: bytes, and the 8-bit dequantization.

        The memory rate is the copy pass of --experiments. A reduction over these arrays is no lower bound for
        attention: the int8 kernel serves a row faster than one.
        """
        c = next(c for c in cache if not is_sliding(c))
        keys, values = c.state
        arrays = arrays_of(keys) + arrays_of(values)
        report = {"layer_bytes": sum(a.nbytes for a in arrays)}
        if self.fmt == "affine8":
            passes = []
            for _ in range(4):
                mx.synchronize()
                start = time.perf_counter()
                settle(c.key_codec.dequantize_rotated(keys, mx.bfloat16), c.value_codec.dequantize_rotated(values, mx.bfloat16))
                passes.append(time.perf_counter() - start)
            report["dequantize_ms"] = round(1e3 * statistics.median(passes[1:]), 2)
        return report

    # ---- experiments: one global layer's attention alone, on the fabricated cache -------------------------------

    def queries(self, rows):
        """Query rows shaped like the model's: RMS-normed per head, times the model's query scale."""
        q = mx.random.normal((1, 32, rows, 128))
        q = q * mx.rsqrt(mx.mean(mx.square(q), axis=-1, keepdims=True)) * self.lm.model.layers[0].self_attn.qk_scale_factor
        q = q.astype(mx.bfloat16)
        mx.eval(q)
        return q

    @staticmethod
    def clock(fn, runs=5, warm=2):
        """Median milliseconds of fn(), evaluated and synchronized; None when fn declines (returns None)."""
        times = []
        for i in range(warm + runs):
            mx.synchronize()
            start = time.perf_counter()
            out = fn()
            if out is None:
                return None
            settle(*(out if isinstance(out, (list, tuple)) else [out]))
            if i >= warm:
                times.append(time.perf_counter() - start)
        return round(1e3 * statistics.median(times), 3)

    def experiments(self, cache, depth):
        """Candidate changes, each tried on one global layer (times are per layer; a forward has 13)."""
        scale = 128**-0.5
        c = next(c for c in cache if not is_sliding(c))
        keys, values = c.state
        tokens = depth
        report = {"tokens": tokens}

        def mask_for(rows):
            return None if rows == 1 else "causal"

        def gmac(rows, ms):  # multiply-accumulates per second, in units of 1e12, for scores plus the value sum
            return None if not ms else round(32 * rows * tokens * 128 * 2 / (ms * 1e-3) / 1e12, 2)

        def table(rows_list, fn):
            out = {}
            for rows in rows_list:
                q = self.queries(rows)
                ms = self.clock(lambda q=q, rows=rows: fn(q, mask_for(rows)), runs=9, warm=3)
                out[str(rows)] = {"ms": ms, "tmac_s": gmac(rows, ms)}
            return out

        fast = mx.fast.scaled_dot_product_attention
        if self.fmt == "affine8":
            from omlx import affine4

            # An engine with the rows kernel picks one of two kernels per shape. The experiments that change the
            # chunked kernel's geometry pin that kernel; the row table is also taken for each kernel alone.
            routed = "rows_kernel" in inspect.signature(affine4._native_attention).parameters

            def kernel(q, mask, **route):
                return affine4._native_attention(c, q, keys, values, scale, mask, **route)

            def chunked(q, mask):
                return kernel(q, mask, **({"rows_kernel": False} if routed else {}))

            # (1) The packed int8 kernel the server runs for 1 to 48 rows, by row count.
            report["int8_kernel_rows"] = table([1, 2, 3, 6, 9, 18, 48], kernel)
            if routed:
                report["int8_chunked_kernel_rows"] = table([1, 2, 3, 6, 9, 18, 48], chunked)
                report["int8_rows_kernel_rows"] = table([1, 2, 3, 6, 9, 18, 48], lambda q, mask: kernel(q, mask, rows_kernel=True))
            # (2) Rows per threadgroup: fewer, wider row chunks re-read the stored keys and values fewer times.
            default_group = affine4._MAX_PADDED_ROWS
            report["int8_kernel_rows_per_group"] = {}
            for group in (8, 16, 24, 32, 48):
                affine4._MAX_PADDED_ROWS = group
                report["int8_kernel_rows_per_group"][str(group)] = table([1, 3, 9], chunked)
            affine4._MAX_PADDED_ROWS = default_group
            # (3) Token partitions per launch (the kernel splits the tokens over this many threadgroups per row chunk).
            default_blocks = affine4._attention_blocks
            report["int8_kernel_token_blocks"] = {"default": default_blocks(tokens, 2, 128)}
            for blocks in (21, 42, 84, 168, 336, 672):
                affine4._attention_blocks = lambda t, heads, dim, b=blocks: min((t + 63) // 64, b)
                report["int8_kernel_token_blocks"][str(blocks)] = table([1, 9], chunked)
            affine4._attention_blocks = default_blocks
            # (4) The prefill route: dequantize the whole history to BF16, then MLX's fused attention.
            rotated = [c.key_codec.dequantize_rotated(keys, mx.bfloat16), c.value_codec.dequantize_rotated(values, mx.bfloat16)]
            report["prefill_route"] = {
                "dequantize_ms": self.clock(lambda: [c.key_codec.dequantize_rotated(keys, mx.bfloat16),
                                                     c.value_codec.dequantize_rotated(values, mx.bfloat16)]),
            }
            mx.eval(rotated)
            dense_keys, dense_values, fused = rotated[0], rotated[1], {"force_fused": True}
            if args_experiments_long(self.args, depth):
                # The same chunk through the int8 kernel instead, with its row limit lifted (no dequantization).
                default_limit = affine4._MAX_NATIVE_QUERY_LENGTH_SMALL_DIM
                affine4._MAX_NATIVE_QUERY_LENGTH_SMALL_DIM = 1 << 20
                report["prefill_route"]["int8_kernel_long_rows"] = table([128, 512, self.chunk], kernel)
                affine4._MAX_NATIVE_QUERY_LENGTH_SMALL_DIM = default_limit
        else:
            dense_keys, dense_values, fused = keys, values, {}
            # (1) MLX's attention as the server calls it for a decode forward, by row count.
            report["sdpa_rows"] = table([1, 2, 3, 6, 9, 18, 48],
                                        lambda q, mask: fast(q, dense_keys, dense_values, scale=scale, mask=mask))
            report["sdpa_rows_force_fused"] = table([1, 3, 9], lambda q, mask: fast(
                q, dense_keys, dense_values, scale=scale, mask=mask, force_fused=True))
            # One row with the causal mask a multi-row block gets (the same result: the last row sees every key).
            report["sdpa_1_row_causal_mask"] = table([1], lambda q, mask: fast(
                q, dense_keys, dense_values, scale=scale, mask="causal"))["1"]
            # A 9-row verify block split so that no call has more than 6 rows, each over its own prefix: exact,
            # because a causal block that ends at row r never reads the keys after r.
            q9 = self.queries(9)

            def split_rows(sizes):
                out, done = [], 0
                for size in sizes:
                    done += size
                    end = tokens - 9 + done
                    out.append(fast(q9[:, :, done - size:done], dense_keys[:, :, :end], dense_values[:, :, :end],
                                    scale=scale, mask=mask_for(size)))
                return out

            report["sdpa_9_rows_split_ms"] = {
                "9": self.clock(lambda: split_rows([9]), runs=9, warm=3),
                "6+3": self.clock(lambda: split_rows([6, 3]), runs=9, warm=3),
                "3+3+3": self.clock(lambda: split_rows([3, 3, 3]), runs=9, warm=3),
                "1x9": self.clock(lambda: split_rows([1] * 9), runs=9, warm=3),
            }
            # Growing a KVCache by one 256-token step copies both arrays.
            pad = mx.zeros((*dense_keys.shape[:2], 256, dense_keys.shape[3]), dense_keys.dtype)
            report["grow_256_tokens_ms"] = self.clock(lambda: [mx.concatenate([dense_keys, pad], axis=2),
                                                              mx.concatenate([dense_values, pad], axis=2)], runs=3, warm=1)
        # MLX's fused attention over the dense history by query block size (does the chunk size change its rate?).
        if args_experiments_long(self.args, depth):
            report["fused_sdpa_query_block"] = table(
                [128, 512, 1024, self.chunk, 2 * self.chunk],
                lambda q, mask: fast(q, dense_keys, dense_values, scale=scale, mask=mask, **fused))
            # The same fused attention on FP16 and FP32 copies of the queries, keys and values.
            q = self.queries(self.chunk)
            report["fused_sdpa_dtype"] = {}
            for dtype in (mx.bfloat16, mx.float16, mx.float32):
                cast = [x.astype(dtype) for x in (q, dense_keys, dense_values)]
                mx.eval(cast)
                ms = self.clock(lambda cast=cast: fast(*cast, scale=scale, mask="causal", **fused), runs=3, warm=1)
                report["fused_sdpa_dtype"][str(dtype).split(".")[-1]] = {"ms": ms, "tmac_s": gmac(self.chunk, ms)}
                del cast
            # A plain BF16 matrix product of the score shape, as a yardstick for the GPU's rate.
            rows, cols = 4096, min(tokens, 131072)
            a = mx.random.normal((rows, 128)).astype(mx.bfloat16)
            b = mx.random.normal((128, cols)).astype(mx.bfloat16)
            mx.eval(a, b)
            ms = self.clock(lambda: mx.matmul(a, b), runs=5, warm=2)
            report["matmul_yardstick"] = {"shape": [rows, 128, cols], "ms": ms, "tmac_s": round(rows * 128 * cols / (ms * 1e-3) / 1e12, 2)}
        # Memory rate: an elementwise pass that reads and writes one stored array.
        probe = dense_keys if self.fmt == "native" else keys.indices
        ms = self.clock(lambda: probe + 1, runs=5, warm=2)
        report["copy_pass"] = {"bytes": probe.nbytes, "ms": ms, "read_plus_write_gb_s": round(2 * probe.nbytes / (ms * 1e-3) / 1e9, 1)}
        report["stored_bytes_per_layer"] = sum(a.nbytes for a in arrays_of(keys) + arrays_of(values))
        return report

    def skip_dead_attention(self, cache, depth):
        """A prefill chunk with the last layer's attention left out: nothing reads its output during prefill."""
        from mlx_vlm.models.muse_glimmer import language

        inner = language.scaled_dot_product_attention
        seen = {"layer": 0}

        def skipping(queries, keys, values, cache=None, scale=1.0, mask=None, sinks=None):
            seen["layer"] += 1
            if seen["layer"] % self.split.layers == 0:
                return mx.zeros_like(queries)
            return inner(queries, keys, values, cache=cache, scale=scale, mask=mask)

        def run():
            seen["layer"] = 0
            total, _ = self.forward("prefill", cache, self.ids(self.chunk), False)
            self.rewind(cache, depth)
            return total

        report = {}
        for name, fn in (("as_served_ms", inner), ("last_layer_attention_skipped_ms", skipping)):
            language.scaled_dot_product_attention = fn
            try:
                times = [run() for _ in range(self.args.runs + 1)][1:]
            finally:
                language.scaled_dot_product_attention = inner
            report[name] = round(1e3 * statistics.median(times), 1)
        return report

    def run_depth(self, depth):
        args = self.args
        report = {"available_gib": round(available_bytes() / GIB, 1), "cache_gib": round(self.cache_bytes(depth) / GIB, 2)}
        # One layer's dequantized BF16 copy lives beside the packed cache during an 8-bit prefill chunk.
        transient = (depth + self.chunk) * 2 * 128 * 2 * 2 if self.fmt == "affine8" else 0
        if depth and self.cache_bytes(depth) + transient + args.headroom_gib * GIB > available_bytes():
            report["skipped"] = "the cache would not fit in free memory with the headroom"
            return report
        nothing = lambda: None
        if depth == 0:
            report["prefill"] = self.time_case("prefill", self.chunk, args.runs, lambda: (self.fresh_cache(), nothing))
        cache = self.fresh_cache()
        # Setting a fabricated offset assumes every rotating window is already full.
        warm_chunks = 2
        if depth and depth not in self.real_depths:
            window = max((c.max_size for c in cache if is_sliding(c)), default=0)
            warm_chunks = max(warm_chunks, -(-window // self.chunk))
        for _ in range(warm_chunks):
            self.forward("prefill", cache, self.ids(self.chunk), False)
        if depth in self.real_depths:
            for _ in range(warm_chunks, -(-depth // self.chunk)):
                self.forward("prefill", cache, self.ids(self.chunk), False)
            depth = next(c for c in cache if not is_sliding(c)).offset
            report["cache"] = f"real prefill of {depth} tokens"
        elif depth:
            self.inflate(cache, depth)
            report["cache"] = "fabricated"
        report["global_layer_cache"] = self.layout(cache)
        trial = self.fixed_depth(cache)
        if depth:
            report["prefill"] = self.time_case("prefill", self.chunk, args.runs, trial)
            trial()
            report["floors"] = self.floors(cache)
        report["prefill"]["tok_s"] = round(self.chunk / report["prefill"]["total_ms"] * 1e3, 1)
        report["decode_cache_tokens"] = depth or 2 * self.chunk
        for rows in [int(r) for r in args.rows.split(",")] + [1]:
            name = "step1" if rows == 1 else f"verify{rows}"
            report[name] = self.time_case("decode", rows, args.step_runs, trial)
        if depth and args.experiments:
            trial()
            report["experiments"] = self.experiments(cache, depth)
            if self.fmt == "affine8":
                report["experiments"]["prefill_chunk_without_dead_attention"] = self.skip_dead_attention(cache, depth)
        return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--format", choices=("native", "affine8"), required=True)
    ap.add_argument("--depths", default="0,50000,100000,250000,500000,1000000")
    ap.add_argument("--real-depths", default="", help="depths built by a real prefill instead of random state")
    ap.add_argument("--rows", default="9,3", help="row counts of the verify forwards; a one-row step is always timed")
    ap.add_argument("--chunk", type=int, default=0, help="prefill chunk tokens; default is the scheduler's")
    ap.add_argument("--capture", default="1,13,25,37,49", help="layers whose outputs the drafter reads")
    ap.add_argument("--runs", type=int, default=3, help="timed prefill chunks per depth")
    ap.add_argument("--step-runs", type=int, default=12, help="timed verify forwards and one-row steps per depth")
    ap.add_argument("--experiments", action="store_true", help="also try the candidate changes at each depth")
    ap.add_argument("--long-experiment-depths", default="250000", help="depths that also run the long-row experiments")
    ap.add_argument("--headroom-gib", type=float, default=6.0)
    ap.add_argument("--final-layer", action="store_true",
                    help="mark the last layer's packed cache as the scheduler does (engines with that flag)")
    ap.add_argument("--out", type=out_file, help="write the report here; until the last depth, to FILE.partial")
    args = ap.parse_args()
    if args.final_layer and args.format != "affine8":
        ap.error("--final-layer needs --format affine8")
    profile = Profile(args)
    import omlx

    report = {
        "model": os.path.basename(args.model.rstrip("/")),
        "format": args.format,
        "engine": {"omlx": getattr(omlx, "__version__", None), "mlx": mx.__version__},
        "final_layer": args.final_layer, "prefill_chunk_tokens": profile.chunk,
        "patches": profile.patches,
        "depths": {},
    }
    for depth in (int(d) for d in args.depths.split(",")):
        mx.clear_cache()
        report["depths"][str(depth)] = profile.run_depth(depth)
        print(f"depth {depth}: {json.dumps(report['depths'][str(depth)])}", flush=True)
        save(report, args.out, finished=False)
    save(report, args.out)
    print(json.dumps(report))


if __name__ == "__main__":
    main()
