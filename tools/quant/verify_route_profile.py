#!/usr/bin/env python3
"""Time the Glimmer language model's multi-row forward under oMLX's armed verify kernel routing.

usage: verify_route_profile.py MODEL_DIR --mode stock|armed|prefer-stock [--rows 5,6,7,8,9,12,16] [--prefix 512]
stock: no routing, MLX's own quantized matmul.  armed: oMLX's verify routing as the server arms it.
prefer-stock: armed, but a projection routed to the mma or vk kernel takes MLX's tensor-unit kernel when it has one.
Reports the median forward time per row count and which kernel each projection took.
"""
import argparse
import collections
import json
import statistics
import time

import mlx.core as mx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--mode", choices=("stock", "armed", "prefer-stock"), default="armed")
    ap.add_argument("--prefix", type=int, default=512)
    ap.add_argument("--rows", default="5,6,7,8,9,12,16")
    ap.add_argument("--runs", type=int, default=12)
    args = ap.parse_args()
    from omlx.patches.mlx_vlm_muse_glimmer_compat import (
        apply_mlx_vlm_muse_glimmer_compat_patch,
    )
    apply_mlx_vlm_muse_glimmer_compat_patch()
    from mlx_vlm.utils import load
    from omlx.patches import qwen35_verify_qmm as vq
    model, _ = load(args.model)
    lm = model.language_model
    routes = collections.Counter()
    if args.mode != "stock":
        vq.apply_verify_qmm_patch()
        route_of, run = vq._verify_route, vq.run_route

        def stock_has_tensor_kernel(rows, K, N, bits):
            return vq.is_nax_available() and 6 <= rows <= 16 and bits != 2 and K >= 1024 and K % 128 == 0 and N % 32 == 0

        def routed(rows, K, N, bits, group_size, dtype):
            route = route_of(rows, K, N, bits, group_size, dtype)
            if args.mode == "prefer-stock" and route in ("mma", "vk") and stock_has_tensor_kernel(rows, K, N, bits):
                route = None
            if route is None:
                routes[(rows, "stock")] += 1
            return route

        def counted(layer, x2, route, **kw):
            y = run(layer, x2, route, **kw)
            routes[(x2.shape[0], route if y is not None else "stock")] += 1
            return y

        vq._verify_route, vq.run_route = routed, counted
    mx.random.seed(7)
    ids = mx.random.randint(1000, 150000, (1, args.prefix + 8192))
    cache = lm.make_cache()
    out = lm(ids[:, :args.prefix], cache=cache).logits
    mx.eval(out, [c.state for c in cache])
    pos = args.prefix
    report = {}
    for m in (int(r) for r in args.rows.split(",")):
        times = []
        for i in range(args.runs + 3):
            if args.mode != "stock":
                vq.set_verify_qmm_armed(True)
            start = time.perf_counter()
            out = lm(ids[:, pos:pos + m], cache=cache).logits
            mx.eval(out, [c.state for c in cache])
            if args.mode != "stock":
                vq.set_verify_qmm_armed(False)
            if i >= 3:
                times.append(time.perf_counter() - start)
            pos += m
        report[m] = round(1e3 * statistics.median(times), 1)
    used = collections.defaultdict(dict)
    for (rows, route), n in sorted(routes.items()):
        used[rows][route] = n
    print(json.dumps({"model": args.model.rstrip("/").split("/")[-1], "mode": args.mode, "ms": report, "routes": used}))


if __name__ == "__main__":
    main()
