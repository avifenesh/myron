"""Compare array and implicit causal masks on a three-row packed batch.

Run under MLX with the oMLX source on PYTHONPATH. The three sessions have
different left pads and different numbers of rejected speculative tokens.
"""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import mlx.core as mx
from mlx_vlm.turboquant import TurboQuantMSEState
from omlx import affine4
from omlx.affine4 import BatchAffine8KVCache


def repeated(state, copies):
    scales = mx.tile(state.norms, (1, 1, copies))
    codes = mx.tile(state.indices, (1, 1, copies, 1))
    return TurboQuantMSEState(mx.contiguous(scales), mx.contiguous(codes))


def fixture(depth, rows):
    cache = BatchAffine8KVCache([0, 7, 3])
    inputs = [mx.random.normal((3, 2, 4096, 128)).astype(mx.bfloat16) for _ in range(2)]
    cache.update_and_fetch(*inputs)
    keys, values = [repeated(state, depth // 4096) for state in cache.state]
    cache._phys_end = depth - rows
    cache._row_ends = [depth - rows - trim for trim in (0, 3, 1)]
    mask = cache.make_mask(rows)
    cache._phys_end = depth
    cache._row_ends = [depth - trim for trim in (0, 3, 1)]
    q = mx.random.normal((3, 32, rows, 128)).astype(mx.bfloat16)
    mx.eval(keys, values, q, mask)
    return cache, keys, values, q, mask


def measure(depth, rows, kernel):
    cache, keys, values, q, mask = fixture(depth, rows)
    cases = [("array", mask), ("causal", "causal")]
    times = {name: [] for name, _ in cases}
    results = {}
    for i in range(12):
        for name, current in cases if i % 2 else cases[::-1]:
            mx.synchronize()
            start = time.perf_counter()
            y = affine4._native_attention(cache, q, keys, values, 128**-0.5, current, None, kernel)
            if y is None:
                raise RuntimeError("Packed attention is unavailable")
            mx.eval(y)
            mx.synchronize()
            if i >= 3:
                times[name].append(round((time.perf_counter() - start) * 1000, 4))
            results[name] = y
    maximum = float(mx.max(mx.abs(results["array"] - results["causal"])))
    ms = {name: statistics.median(t) for name, t in times.items()}
    return {
        "batch": 3, "depth": depth, "rows": rows, "kernel": {None: "auto", True: "rows", False: "chunked"}[kernel],
        "ms": ms, "maximum": maximum, "times": times,
    }


def model_mask(depth, rows):
    """Time Glimmer's actual mask creation plus one packed attention call on either source tree."""
    from omlx.patches.mlx_vlm_muse_glimmer_compat import (
        apply_mlx_vlm_muse_glimmer_compat_patch,
    )

    apply_mlx_vlm_muse_glimmer_compat_patch()
    import numpy as np
    from mlx_vlm.models.muse_glimmer.config import TextConfig
    from mlx_vlm.models.muse_glimmer.language import TextModel

    cache, keys, values, q, _ = fixture(depth, rows)

    class GlobalLayer:
        is_sliding = False

        def __call__(self, x, mask, cache):
            cache._phys_end = depth
            cache._row_ends = [depth - trim for trim in (0, 3, 1)]
            self.mask = "array" if isinstance(mask, mx.array) else str(mask)
            return affine4._native_attention(cache, q, keys, values, 128**-0.5, mask)

    model = TextModel(TextConfig(vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1))
    layer = GlobalLayer()
    model.layers = [layer]
    model.norm = lambda x: x
    hidden = mx.zeros((3, rows, 16))
    mx.eval(hidden)
    samples = []
    for i in range(15):
        cache._phys_end = depth - rows
        cache._row_ends = [depth - rows - trim for trim in (0, 3, 1)]
        mx.synchronize()
        start = time.perf_counter()
        y = model(None, cache=[cache], inputs_embeds=hidden)
        if y is None:
            raise RuntimeError("Packed attention is unavailable")
        mx.eval(y)
        mx.synchronize()
        if i >= 4:
            samples.append(round((time.perf_counter() - start) * 1000, 4))
    return {
        "depth": depth, "rows": rows, "mask": layer.mask,
        "sha256": hashlib.sha256(np.asarray(y.astype(mx.float32)).tobytes()).hexdigest(),
        "median_ms": statistics.median(samples), "samples_ms": samples,
    }


def partitions(depth, rows):
    """Sweep the rows kernel's launch width, keeping the inputs fixed."""
    cache, keys, values, q, _ = fixture(depth, rows)
    baseline = affine4._ROWS_SIMDGROUPS
    widths = sorted({160, 240, 288, 320, 336, 384, 480, 640, 960, baseline})
    samples = {n: [] for n in widths}
    outputs = {}
    try:
        for trial in range(14):
            first = trial % len(widths)
            order = widths[first:] + widths[:first]
            for n in order if trial % 2 else order[::-1]:
                affine4._ROWS_SIMDGROUPS = n
                mx.synchronize()
                start = time.perf_counter()
                y = affine4._native_attention(cache, q, keys, values, 128**-0.5, "causal", None, True)
                if y is None:
                    raise RuntimeError("Rows kernel is unavailable")
                mx.eval(y)
                mx.synchronize()
                if trial >= 3:
                    samples[n].append(1000 * (time.perf_counter() - start))
                outputs[n] = y
    finally:
        affine4._ROWS_SIMDGROUPS = baseline
    ref = outputs[baseline].astype(mx.float32)
    result = {
        n: [round(statistics.median(samples[n]), 4), round(float(mx.max(mx.abs(ref - y)) / mx.max(mx.abs(ref))), 6)]
        for n, y in outputs.items()
    }
    return {"depth": depth, "rows": rows, "median_ms_and_rel_max": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--model-mask", action="store_true", help="Measure mask creation and one global layer on stock or patched oMLX")
    mode.add_argument("--partitions", action="store_true", help="Compare launch widths with the default rows kernel")
    args = parser.parse_args()
    mx.random.seed(29)
    if args.partitions:
        results = [partitions(d, n) for d in (65536, 987136) for n in (1, 2, 3, 5)]
        args.out.write_text(json.dumps(results, indent=1) + "\n")
        return
    if args.model_mask:
        results = [model_mask(d, n) for d in (65536, 987136) for n in (2, 3, 5, 9)]
        args.out.write_text(json.dumps(results, indent=1) + "\n")
        return
    results = [measure(depth, n, True) for depth in (65536, 262144, 987136) for n in (1, 2, 3, 4, 5, 9)]
    results.extend(measure(65536, n, kernel) for kernel in (False, None) for n in (2, 3, 5))
    args.out.write_text(json.dumps(results, indent=1) + "\n")
    if any(case["maximum"] != 0 for case in results):
        raise SystemExit("Packed attention changed its output")


if __name__ == "__main__":
    main()
