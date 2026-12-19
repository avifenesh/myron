#!/usr/bin/env python3
"""Is the chunked int8 attention kernel bound by reading the keys and values, or by its own work?

usage: kernel_bound.py TOKENS[,TOKENS...] OUT.json      (engine at main on the import path)

Times one global layer's attention (32 query heads, 2 KV heads, head dim 128, 8-bit) with edited copies of the
engine's kernel header: the key and value tiles read from the first 8192 or 512 tokens only (the same work on
memory that is already in cache), and the two matrix products removed one at a time (the memory still streamed
by what is left). The 8192-token variant reads the same codes as the full history here, because the history is
that block tiled, so its output is compared with the unedited kernel's.
"""
import json
import statistics
import sys
import time

import mlx.core as mx
from mlx_vlm.turboquant import TurboQuantMSEState

from omlx import affine4
from omlx.affine4 import Affine8KVCache

BLOCK = 8192
K_ANCHOR = "0, token + int(sg) * QKCols);"
V_ANCHOR = "int(sg) * OutDim, token);\n        av_op.run"
QK_RUN = "            qk_op.run(q_slice, k_slice, score_tile);"
AV_RUN = "        av_op.run(p_tensor, v_slice, output_tile);"
VARIANTS = {
    "as_shipped": None,
    "keys_values_from_8192_tokens": [(K_ANCHOR, "0, (token % 8192) + int(sg) * QKCols);"),
                                     (V_ANCHOR, "int(sg) * OutDim, token % 8192);\n        av_op.run")],
    "keys_values_from_512_tokens": [(K_ANCHOR, "0, (token % 512) + int(sg) * QKCols);"),
                                    (V_ANCHOR, "int(sg) * OutDim, token % 512);\n        av_op.run")],
    "no_value_product": [(AV_RUN, "")],
    "no_score_product": [(QK_RUN, "")],
    "no_products": [(AV_RUN, ""), (QK_RUN, "")],
}
INPUTS = ["queries", "keys", "key_scales", "values", "value_scales", "valid_starts", "valid_ends", "mask", "params"]
SHIPPED_FACTORY, SHIPPED_HEADER = affine4._mpp_attention_kernel, affine4._MPP_HEADER


def settle(*arrays):
    mx.eval(*arrays)
    mx.synchronize()


def clock(fn, runs=7, warm=3):
    times = []
    for i in range(warm + runs):
        mx.synchronize()
        start = time.perf_counter()
        settle(fn())
        if i >= warm:
            times.append(time.perf_counter() - start)
    return round(1e3 * statistics.median(times), 3)


def tile_tokens(block, length):
    reps, rest = divmod(length, block.shape[2])
    parts = [block] * reps + ([block[:, :, :rest]] if rest else [])
    out = mx.contiguous(mx.concatenate(parts, axis=2) if len(parts) > 1 else parts[0])
    mx.eval(out)
    return out


def use_variant(name, edits):
    """Route the engine's attention through an edited copy of its kernel header (None restores it)."""
    if edits is None:
        affine4._mpp_attention_kernel = SHIPPED_FACTORY
        return
    header = SHIPPED_HEADER
    for old, new in edits:
        if old not in header:
            raise SystemExit(f"the kernel header no longer has the line this edit replaces: {old.strip()[:60]}")
        header = header.replace(old, new)
    made = {}

    def factory(dim, repeats, query_length, chunk_rows, chunks, padded_rows, warps, kv_heads, bits=4, *rest):
        key = (dim, repeats, query_length, chunk_rows, chunks, padded_rows, warps, kv_heads, bits)
        if key not in made:
            made[key] = mx.fast.metal_kernel(
                name=f"bound_{name}_a{bits}_d{dim}_r{repeats}_l{query_length}_c{chunk_rows}x{chunks}_m{padded_rows}_w{warps}_h{kv_heads}",
                input_names=INPUTS, output_names=["partials", "sums", "maxs"], header=header,
                source=affine4._MPP_ATTENTION_SOURCE, ensure_row_contiguous=False, compile_options={"math_mode": "fast"})
        return made[key]

    affine4._mpp_attention_kernel = factory


def main():
    depths = [int(x) for x in sys.argv[1].split(",")]
    scale = 128 ** -0.5
    # An engine with a second kernel behind the dispatch is pinned to the chunked one.
    pin = (None, False) if hasattr(affine4, "_MPP_ROWS_SOURCE") else ()
    report = {"mlx": mx.__version__, "device": mx.device_info()["device_name"],
              "shape": "32 query heads, 2 KV heads, head dim 128, affine8", "unit": "ms per layer, median of 7", "depths": {}}
    for depth in depths:
        cache = Affine8KVCache()
        cache.update_and_fetch(*[mx.random.normal((1, 2, BLOCK, 128), key=mx.random.key(i)).astype(mx.bfloat16) for i in range(2)])
        keys, values = [TurboQuantMSEState(tile_tokens(s.norms, depth), tile_tokens(s.indices, depth)) for s in cache.state]
        codes = [keys.indices, values.indices]
        ms = clock(lambda: [mx.max(a) for a in codes])
        out = report["depths"][str(depth)] = {
            "packed_code_bytes": sum(a.nbytes for a in codes), "read_pass_ms": ms,
            "read_gb_s": round(sum(a.nbytes for a in codes) / (ms * 1e-3) / 1e9, 1)}
        reference = {}
        warm = mx.random.normal((1, 32, 9, 128)).astype(mx.bfloat16)
        for _ in range(60):  # bring the GPU out of its idle state before the first timed case
            settle(affine4._native_attention(cache, warm, keys, values, scale, "causal", *pin))
        for name, edits in VARIANTS.items():
            use_variant(name, edits)
            row = out[name] = {}
            for rows in (1, 3, 6, 9):
                q = mx.random.normal((1, 32, rows, 128), key=mx.random.key(3))
                q = (q * mx.rsqrt(mx.mean(mx.square(q), axis=-1, keepdims=True)) * 4.0).astype(mx.bfloat16)
                mask = None if rows == 1 else "causal"
                fn = lambda q=q, mask=mask: affine4._native_attention(cache, q, keys, values, scale, mask, *pin)
                settle(fn())
                row[str(rows)] = clock(fn)
                if edits is None:
                    reference[rows] = fn()
                elif name == "keys_values_from_8192_tokens" and depth % BLOCK == 0:
                    row[f"max_abs_diff_{rows}"] = float(mx.max(mx.abs(fn().astype(mx.float32) - reference[rows].astype(mx.float32))))
            print(depth, name, json.dumps(row), flush=True)
        use_variant(None, None)
        del cache, keys, values, codes, reference
        mx.clear_cache()
        with open(sys.argv[2], "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)


if __name__ == "__main__":
    main()
