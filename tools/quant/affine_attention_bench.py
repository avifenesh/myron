"""Per-layer time of the int8 attention kernel as dispatched, by cached tokens and query positions.

usage: affine_attention_bench.py TOKENS[,TOKENS...] POSITIONS[,POSITIONS...] OUT.json [both-kernels]

Run once with the engine at main and once with the change on the import path. Two clocks per case: one launch on
one layer's keys and values, and a chain of 13 launches over 13 layers' own keys and values evaluated together,
where each layer's queries depend on the layer before it, as in a forward. The keys and values are random blocks
tiled to the wanted length, packed by the engine's own codec. With both-kernels (an engine that has the rows
kernel) it also times the chunked and the rows kernel behind the dispatch in the same process, and checks the rows
kernel's output against the chunked kernel and against float attention over the dequantized keys and values.
"""
import json
import statistics
import sys
import time

import mlx.core as mx

from mlx_vlm.turboquant import TurboQuantMSEState

from omlx import affine4
from omlx.affine4 import Affine8KVCache

LAYERS = 13
BLOCK = 8192  # tokens of random keys and values that are tiled to the wanted length


def settle(*arrays):
    mx.eval(*arrays)
    mx.synchronize()


def tile_tokens(block, length):
    reps, rest = divmod(length, block.shape[2])
    parts = [block] * reps + ([block[:, :, :rest]] if rest else [])
    out = mx.contiguous(mx.concatenate(parts, axis=2) if len(parts) > 1 else parts[0])
    mx.eval(out)
    return out


def fabricate(depth, seed):
    """A cache object and packed key and value states of the wanted length (2 KV heads, head dim 128)."""
    cache = Affine8KVCache()
    first = min(BLOCK, depth)
    blocks = [mx.random.normal((1, 2, first, 128), key=mx.random.key(seed + i)).astype(mx.bfloat16) for i in range(2)]
    cache.update_and_fetch(*blocks)
    states = [TurboQuantMSEState(tile_tokens(s.norms, depth), tile_tokens(s.indices, depth)) for s in cache.state]
    return cache, states[0], states[1]


def queries(rows, gain=4.0):
    q = mx.random.normal((1, 32, rows, 128), key=mx.random.key(3))
    q = (q * mx.rsqrt(mx.mean(mx.square(q), axis=-1, keepdims=True)) * gain).astype(mx.bfloat16)
    mx.eval(q)
    return q


def rounds(cases, runs=9, warm=3):
    """Interleaved timing of {name: fn}: the median of runs per name, in ms."""
    times = {name: [] for name in cases}
    for i in range(warm + runs):
        for name, fn in cases.items():
            mx.synchronize()
            start = time.perf_counter()
            settle(fn())
            if i >= warm:
                times[name].append(time.perf_counter() - start)
    return {name: round(1e3 * statistics.median(t), 3) for name, t in times.items()}


def diff(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    worst = mx.max(mx.abs(a - b))
    return {"max_abs": round(float(worst), 6), "rel_to_max": round(float(worst / mx.max(mx.abs(b))), 6),
            "max_output": round(float(mx.max(mx.abs(b))), 4)}
depths = [int(x) for x in sys.argv[1].split(",")]
rows_list = [int(x) for x in sys.argv[2].split(",")]
out_path = sys.argv[3]
changed = hasattr(affine4, "_MPP_ROWS_SOURCE")
both = changed and len(sys.argv) > 4 and sys.argv[4] == "both-kernels"
scale = 128 ** -0.5
report = {"engine": "change" if changed else "main", "mlx": mx.__version__, "device": mx.device_info()["device_name"],
          "shape": "32 query heads, 2 KV heads, head dim 128, affine8", "layers": LAYERS, "runs": 9, "cases": []}


def chain_ms(build, runs=9, warm=3):
    times = []
    for i in range(warm + runs):
        mx.synchronize()
        start = time.perf_counter()
        settle(*build())
        if i >= warm:
            times.append(time.perf_counter() - start)
    return round(1e3 * statistics.median(times), 3)


for depth in depths:
    layers = [fabricate(depth, 2 * i) for i in range(LAYERS)]
    cache, keys, values = layers[0]
    for rows in rows_list:
        q = queries(rows)
        mask = None if rows == 1 else "causal"
        kernels = {"dispatch": ()}
        if both:
            kernels.update(chunked=(None, False), rows=(None, True))
        single = {name: (lambda extra=extra: affine4._native_attention(cache, q, keys, values, scale, mask, *extra))
                  for name, extra in kernels.items()}

        def chain(extra):
            x, outs = q, []
            for c, k, v in layers:
                outs.append(affine4._native_attention(c, x, k, v, scale, mask, *extra))
                x = q + outs[-1] * 1e-3
            return outs

        chains = {name: (lambda extra=extra: chain(extra)) for name, extra in kernels.items()}
        for fn in single.values():
            settle(fn())
        line = {"tokens": depth, "positions": rows, "one_layer_ms": rounds(single),
                "chain_13_layers_ms": {name: chain_ms(build) for name, build in chains.items()}}
        if changed:
            from omlx.utils import gpu_timing
            line["rows_kernel_chosen"] = gpu_timing._FASTER.get(("affine_rows", (1, 2, 16, rows, 128, 8), False, depth.bit_length()))
        if both:
            line["rows_vs_chunked"] = diff(single["rows"](), single["chunked"]())
            if depth in (depths[0], depths[-1]) and rows in (1, 3, 9):
                dk, dv = cache.dequantize(keys, values)
                ref = mx.fast.scaled_dot_product_attention(q.astype(mx.float32), dk, dv, scale=scale, mask=mask).astype(q.dtype)
                mx.eval(ref)
                line["rows_vs_float"] = diff(single["rows"](), ref)
                line["chunked_vs_float"] = diff(single["chunked"](), ref)
                del dk, dv, ref
        report["cases"].append(line)
        print(json.dumps(line), flush=True)
        with open(out_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)
    del layers, cache, keys, values
    mx.clear_cache()
