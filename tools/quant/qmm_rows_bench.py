#!/usr/bin/env python3
"""Time MLX affine quantized matmul by row count: how much a 2 to 16 row verify costs against one decode row.

usage: qmm_rows_bench.py [--bits 4,5,6,8] [--groups 64,128] [--rows 1,2,3,4,5,6,8,9,12,16] [--out R.json]
Shapes are Glimmer's projections. Each cell is the median of timed runs after a warm-up, in milliseconds.
"""
import argparse
import os
import statistics
import sys
import time

import mlx.core as mx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from out_file import out_file, save

SHAPES = {"mlp_up": (6656, 19968), "mlp_down": (19968, 6656), "attn_q": (6656, 4096), "attn_o": (4096, 6656),
          "attn_kv": (6656, 256), "head": (6656, 202048)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", default="4,5,6,8")
    ap.add_argument("--groups", default="64,128")
    ap.add_argument("--rows", default="1,2,3,4,5,6,8,9,12,16")
    ap.add_argument("--shapes", default=",".join(SHAPES))
    ap.add_argument("--runs", type=int, default=30)
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--out", type=out_file)
    args = ap.parse_args()
    dtype = getattr(mx, args.dtype)
    rows = [int(r) for r in args.rows.split(",")]
    report = {"mlx": mx.__version__, "dtype": args.dtype, "nax": bool(getattr(mx.metal, "is_nax_available", lambda: False)()), "cells": {}}
    for name in args.shapes.split(","):
        k, n = SHAPES[name]
        weight = (mx.random.normal((n, k)) * 0.02).astype(dtype)
        mx.eval(weight)
        for bits in (int(b) for b in args.bits.split(",")):
            for group in (int(g) for g in args.groups.split(",")):
                w, s, b = mx.quantize(weight, group_size=group, bits=bits)
                mx.eval(w, s, b)
                cell = {}
                for m in rows:
                    x = mx.random.normal((1, m, k)).astype(dtype)
                    mx.eval(x)
                    times = []
                    for i in range(args.runs + 5):
                        start = time.perf_counter()
                        mx.eval(mx.quantized_matmul(x, w, s, b, transpose=True, group_size=group, bits=bits))
                        if i >= 5:
                            times.append(time.perf_counter() - start)
                    cell[m] = round(1e3 * statistics.median(times), 3)
                report["cells"][f"{name}:q{bits}:g{group}"] = cell
                print(f"{name:9s} q{bits} g{group:3d} " + " ".join(f"{m}:{cell[m]:.2f}" for m in rows), flush=True)
                del w, s, b
        del weight
    save(report, args.out)


if __name__ == "__main__":
    main()
