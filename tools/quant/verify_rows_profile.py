#!/usr/bin/env python3
"""Time the served Glimmer language model for 1 to 16 query rows. Each row count starts from a fresh cache.

usage: verify_rows_profile.py MODEL_DIR [--prefix 512] [--rows 1,2,4,6,9,16] [--patches]
--patches applies the oMLX runtime patches the server applies to this model.
"""
import argparse
import json
import statistics
import time

import mlx.core as mx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--prefix", type=int, default=512)
    ap.add_argument("--rows", default="1,2,4,6,9,16")
    ap.add_argument("--runs", type=int, default=12)
    ap.add_argument("--patches", action="store_true")
    args = ap.parse_args()
    from omlx.patches.mlx_vlm_muse_glimmer_compat import (
        apply_mlx_vlm_muse_glimmer_compat_patch,
    )
    apply_mlx_vlm_muse_glimmer_compat_patch()
    from mlx_vlm.utils import load
    model, _ = load(args.model)
    if args.patches:
        from omlx.patches.qwen35_q4_mlp import apply_muse_glimmer_q4_prefill_patch
        apply_muse_glimmer_q4_prefill_patch()
    lm = model.language_model
    mx.random.seed(7)
    ids = mx.random.randint(1000, 150000, (1, args.prefix + 4096))
    report = {}
    for m in (int(r) for r in args.rows.split(",")):
        # A fresh cache per row count, so every count is timed from the same prefix length.
        cache = lm.make_cache()
        out = lm(ids[:, :args.prefix], cache=cache).logits
        mx.eval(out, [c.state for c in cache])
        pos = args.prefix
        times = []
        for i in range(args.runs + 2):
            start = time.perf_counter()
            out = lm(ids[:, pos:pos + m], cache=cache).logits
            mx.eval(out, [c.state for c in cache])
            if i >= 2:
                times.append(time.perf_counter() - start)
            pos += m
        report[m] = round(1e3 * statistics.median(times), 1)
    one = report[min(report)]
    print(json.dumps({"model": args.model.rstrip("/").split("/")[-1], "patches": args.patches, "ms": report,
                      "ratio_to_one_row": {m: round(v / one, 2) for m, v in report.items()}}))


if __name__ == "__main__":
    main()
