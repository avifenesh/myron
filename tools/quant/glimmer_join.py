"""Measure a single packed layer as a second and third Glimmer request join.

The contents are synthetic affine8 codes with the served shape. Both joins
go through the scheduler, including any buffer pool waits in that build.
Check the full written rows, including their zero padding, after both joins.
"""
import argparse
import importlib
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx
from mlx_vlm.turboquant import TurboQuantMSEState
from omlx.affine4 import Affine8KVCache

sys.path.insert(0, str(Path(__file__).resolve().parent))
from out_file import out_file, save


def make_row(tokens, index):
    cache = Affine8KVCache()
    example = mx.ones((1, 2, 1, 128), dtype=mx.bfloat16)
    cache.update_and_fetch(example, example)
    states = []
    for kv in range(2):
        salt = index * 2 + kv + 1
        scales = mx.full((1, 2, tokens), salt * 0.01, dtype=mx.float32)
        codes = mx.arange(tokens, dtype=mx.uint32)[None, None, :, None] + salt
        codes = mx.contiguous(mx.broadcast_to(codes, (1, 2, tokens, 32)))
        states.append(TurboQuantMSEState(mx.contiguous(scales), codes))
    cache.state = tuple(states)
    mx.eval(cache.keys, cache.values)
    return cache


def check(joined, lengths):
    pads = [max(lengths) - n for n in lengths]
    if joined.offset.tolist() != lengths or joined.left_padding.tolist() != pads:
        raise ValueError("Incorrect row offsets after join")
    for i, (n, pad) in enumerate(zip(lengths, pads)):
        for kv, state in enumerate(joined.state):
            salt = i * 2 + kv + 1
            codes = mx.arange(n, dtype=mx.uint32)[None, :, None] + salt
            if not mx.all(state.indices[i, :, pad:] == codes).item():
                raise ValueError("Packed codes changed")
            if not mx.all(state.norms[i, :, pad:] == salt * 0.01).item():
                raise ValueError("Scales changed")
            if pad and (mx.any(state.indices[i, :, :pad]).item() or mx.any(state.norms[i, :, :pad]).item()):
                raise ValueError("Nonzero left padding")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=988215)
    parser.add_argument("--out", type=out_file, required=True)
    args = parser.parse_args()
    if args.tokens <= 6:
        parser.error("--tokens must exceed 6")
    importlib.import_module("omlx.scheduler")
    generate = importlib.import_module("mlx_lm.generate")
    lengths = [args.tokens - 6, args.tokens, args.tokens - 4]
    samples = {2: [], 3: []}
    for trial in range(9):
        batch = [make_row(lengths[0], 0)]
        for i in (1, 2):
            donor = [make_row(lengths[i], i)]
            mx.synchronize()
            mx.reset_peak_memory()
            start_bytes = mx.get_active_memory()
            start = time.perf_counter()
            batch = generate._extend_cache(batch, donor)
            mx.eval(batch[0].state)
            mx.synchronize()
            ms = (time.perf_counter() - start) * 1000
            peak = mx.get_peak_memory() - start_bytes
            if trial >= 2:
                samples[i + 1].append({"ms": round(ms, 3), "peak_extra_bytes": peak})
            check(batch[0], lengths[:i + 1])
        del batch
    report = {"lengths": lengths, "samples": samples}
    for n, runs in samples.items():
        print(n, statistics.median(r["ms"] for r in runs), max(r["peak_extra_bytes"] for r in runs))
    save(report, args.out)


if __name__ == "__main__":
    main()
