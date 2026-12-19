#!/usr/bin/env python3
"""The rows kernel against the chunked kernel and against float attention, case by case.

usage: equality_matrix.py OUT.json      (an engine with the rows kernel on the import path)

Each case builds a packed cache with the engine's own codec, runs the packed attention with each kernel forced,
and compares both with MLX's float32 attention over the dequantized keys and values. Differences are the largest
absolute difference and that difference over the largest reference output.
"""
import json
import sys

import mlx.core as mx
from mlx_lm.models.base import create_causal_mask

from omlx import affine4
from omlx.affine4 import Affine4KVCache, Affine8KVCache, BatchAffine4KVCache, BatchAffine8KVCache

cases = []


def random(shape, dtype=mx.bfloat16, seed=0):
    return mx.random.normal(shape, key=mx.random.key(seed)).astype(dtype)


def diff(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    worst = mx.max(mx.abs(a - b))
    return [round(float(worst), 6), round(float(worst / mx.maximum(mx.max(mx.abs(b)), 1e-30)), 6)]


def dense(cache, queries, mask=None, sinks=None):
    keys, values = cache.dequantize()
    return mx.fast.scaled_dot_product_attention(
        queries.astype(mx.float32), keys, values, scale=queries.shape[-1] ** -0.5, mask=mask,
        sinks=None if sinks is None else sinks.astype(mx.float32)).astype(queries.dtype)


def row_reference(cache, queries, ends, causal=False):
    keys, values = cache.dequantize()
    return mx.concatenate([
        mx.fast.scaled_dot_product_attention(
            queries[b:b + 1].astype(mx.float32), keys[b:b + 1, :, :end], values[b:b + 1, :, :end],
            scale=queries.shape[-1] ** -0.5, mask="causal" if causal else None)
        for b, end in enumerate(ends)]).astype(queries.dtype)


def check(name, cache, q, mask, sinks=None, reference=None):
    scale = q.shape[-1] ** -0.5
    chunked = affine4._native_attention(cache, q, *cache.state, scale, mask, sinks, False)
    rows = affine4._native_attention(cache, q, *cache.state, scale, mask, sinks, True)
    ref = reference if reference is not None else dense(cache, q, mask, sinks)
    mx.eval(chunked, rows, ref)
    cases.append({"case": name, "finite": bool(mx.all(mx.isfinite(rows.astype(mx.float32))).item()),
                  "rows_vs_chunked": diff(rows, chunked), "rows_vs_float": diff(rows, ref), "chunked_vs_float": diff(chunked, ref)})
    print(json.dumps(cases[-1]), flush=True)


def single(cls, heads, tokens, dim, dtype=mx.bfloat16):
    cache = cls()
    cache.update_and_fetch(random((1, heads, tokens, dim), dtype), random((1, heads, tokens, dim), dtype, 1))
    return cache


# Head dim 128, 2 KV heads x 16: positions, token counts off the tile and partition sizes, both widths, sinks.
for cls in (Affine8KVCache, Affine4KVCache):
    for tokens in (100003, 4097, 257):
        cache = single(cls, 2, tokens, 128)
        for rows in ((1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 48) if tokens == 100003 and cls is Affine8KVCache else (1, 3, 9)):
            q = random((1, 32, rows, 128), seed=2) * 3
            check(f"{cls.__name__} dim 128 2x16 {tokens} tokens {rows} positions", cache, q, "causal" if rows > 1 else None)
        q = random((1, 32, 3, 128), seed=2) * 3
        check(f"{cls.__name__} dim 128 2x16 {tokens} tokens 3 positions sinks", cache, q, "causal", sinks=mx.linspace(4, 9, 32))
        check(f"{cls.__name__} dim 128 2x16 {tokens} tokens 3 positions no mask", cache, q, None)

# Other head dims and repeats; rows per KV head that are not a multiple of 16 leave padding rows.
for cls, heads, repeats, rows, dim, tokens, dtype in (
    (Affine4KVCache, 1, 1, 1, 32, 257, mx.float16), (Affine8KVCache, 2, 3, 1, 64, 260, mx.bfloat16),
    (Affine8KVCache, 3, 4, 2, 96, 257, mx.float16), (Affine4KVCache, 2, 2, 4, 128, 513, mx.bfloat16),
    (Affine4KVCache, 2, 8, 4, 256, 1025, mx.float16), (Affine8KVCache, 2, 8, 4, 256, 150000, mx.bfloat16),
    (Affine4KVCache, 1, 32, 1, 256, 150000, mx.bfloat16), (Affine8KVCache, 1, 4, 1, 512, 259, mx.float16),
    (Affine4KVCache, 4, 8, 4, 512, 1025, mx.bfloat16), (Affine8KVCache, 4, 6, 8, 256, 1025, mx.bfloat16),
    (Affine8KVCache, 8, 8, 1, 64, 1025, mx.bfloat16), (Affine4KVCache, 2, 3, 7, 64, 700, mx.float16),
    (Affine8KVCache, 2, 3, 39, 256, 1500, mx.bfloat16), (Affine4KVCache, 2, 4, 48, 128, 1500, mx.bfloat16),
    (Affine8KVCache, 3, 4, 5, 96, 3000, mx.bfloat16),
):
    cache = single(cls, heads, tokens, dim, dtype)
    q = random((1, heads * repeats, rows, dim), dtype, 2)
    sinks = mx.linspace(4, 9, heads * repeats) if rows % 2 else None
    check(f"{cls.__name__} dim {dim} {heads}x{repeats} {tokens} tokens {rows} positions{' sinks' if sinks is not None else ''}",
          cache, q, "causal" if rows > 1 else None, sinks)

# Batch caches: left padding, explicit bool masks, per-row ends.
for cls in (BatchAffine4KVCache, BatchAffine8KVCache):
    for rows in (1, 3, 7):
        cache = cls([37, 0])
        cache.update_and_fetch(random((2, 2, 260, 64)), random((2, 2, 260, 64), seed=1))
        mask = cache.make_mask(rows)
        cache.update_and_fetch(random((2, 2, rows, 64), seed=3), random((2, 2, rows, 64), seed=4))
        q = random((2, 6, rows, 64), seed=2)
        check(f"{cls.__name__} left padding [37, 0] dim 64 {rows} positions, the cache's own mask", cache, q, mask)
        if isinstance(mask, mx.array):
            check(f"{cls.__name__} left padding [37, 0] dim 64 {rows} positions, every third token masked", cache, q,
                  mask & (mx.arange(260 + rows) % 3 != 0))
    for rows in (1, 3):
        cache = cls([0, 250, 590])
        cache.update_and_fetch(random((3, 2, 600, 128)), random((3, 2, 600, 128), seed=1))
        cache.update_and_fetch(random((3, 2, rows, 128), seed=3), random((3, 2, rows, 128), seed=4))
        q = random((3, 32, rows, 128), seed=2)
        check(f"{cls.__name__} left padding [0, 250, 590] dim 128 {rows} positions, causal and padding mask", cache, q,
              create_causal_mask(rows, offset=600, left_padding=cache.left_padding))
    cache = cls([0, 0, 0])
    for length, seed in ((700, 0), (5, 2)):
        cache.update_and_fetch(random((3, 2, length, 128), seed=seed), random((3, 2, length, 128), seed=seed + 1))
    cache.trim_rows([0, 4, 2])
    cache.update_and_fetch(random((3, 2, 1, 128), seed=4), random((3, 2, 1, 128), seed=5))
    q = random((3, 32, 1, 128), seed=6)
    check(f"{cls.__name__} row ends {cache._row_ends} dim 128 1 position", cache, q, None, reference=row_reference(cache, q, cache._row_ends))
    cache = cls([0, 0])
    for length, seed in ((600, 0), (3, 2)):
        cache.update_and_fetch(random((2, 2, length, 128), seed=seed), random((2, 2, length, 128), seed=seed + 1))
    cache.trim_rows([2, 0])
    mask = cache.make_mask(4)
    cache.update_and_fetch(random((2, 2, 4, 128), seed=4), random((2, 2, 4, 128), seed=5))
    q = random((2, 32, 4, 128), seed=6)
    ref = row_reference(cache, q, cache._row_ends, causal=True)
    for m, label in (("causal", "causal"), (mask, "the cache's own mask")):
        check(f"{cls.__name__} row ends {cache._row_ends} dim 128 4 positions, {label}", cache, q, m, reference=ref)

# Queries beyond FP16 and key and value scales at the ends of the range.
for cls in (Affine4KVCache, Affine8KVCache):
    cache = single(cls, 2, 257, 128, mx.float16)
    for magnitude in (60000, 1e6):
        check(f"{cls.__name__} every query element {magnitude:g}", cache, mx.full((1, 32, 1, 128), magnitude, mx.bfloat16), None)
    for magnitude in (1e-8, 1000.0, 1e6):
        cache = cls()
        kv = random((1, 2, 300, 128), mx.float32) * magnitude
        cache.update_and_fetch(kv, kv)
        q = random((1, 32, 2, 128), mx.float32, 2).astype(mx.bfloat16)
        check(f"{cls.__name__} keys and values times {magnitude:g}", cache, q, "causal")

worst = {key: max(case[key][1] for case in cases) for key in ("rows_vs_chunked", "rows_vs_float", "chunked_vs_float")}
with open(sys.argv[1], "w", encoding="utf-8") as fh:
    json.dump({"mlx": mx.__version__, "device": mx.device_info()["device_name"], "differences": "[largest absolute, over largest reference output]",
               "all_finite": all(case["finite"] for case in cases), "largest_relative": worst, "cases": cases}, fh, indent=1)
print("largest relative", json.dumps(worst), "cases", len(cases))
