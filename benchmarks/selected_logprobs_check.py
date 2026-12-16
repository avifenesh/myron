"""Synthetic MTP scoring. Include projection and reduction in every timing.

PYTHONPATH=. python benchmarks/selected_logprobs_check.py --output benchmarks/receipts/selected_logprobs_wrx.json
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch
import triton
from torch.nn import functional as F

from myron.backends.torch_cuda.kernels.selected_logprobs import selected_logprobs


def compare(z, y, mode):
    if mode == "eager":
        a = z.float()
        return a.gather(1, y[:, None]).flatten() - torch.logsumexp(a, 1), z.argmax(-1)
    if mode == "log_softmax":
        return selected_logprobs(z, y, backend="torch")
    if mode == "log_softmax_max":
        return F.log_softmax(z, 1, dtype=torch.float32).gather(1, y[:, None]).flatten(), z.max(-1).indices
    if mode == "auto":
        return selected_logprobs(z, y)
    return selected_logprobs(z, y, int(mode.removeprefix("fused_")), backend="triton")


@torch.inference_mode()
def run_case(dtype, n, v, h, reps):
    torch.manual_seed(77)
    weight = torch.randn(v, h, device="cuda", dtype=dtype) * 0.03
    hidden = torch.randn(n, h, device="cuda", dtype=dtype)
    y = torch.randint(v, (n,), device="cuda")
    hidden[0] = 0
    y[0] = 0
    if n > 1:
        hidden[1] = 0
        y[1] = 2

    def score(mode):
        return compare(F.linear(hidden, weight), y, mode)

    reference, winner = score("log_softmax")
    results = {}
    modes = ("eager", "log_softmax", "log_softmax_max", "fused_1024", "fused_2048", "fused_4096", "auto")
    samples = {k: [] for k in modes}
    for mode in modes:
        val, ix = score(mode)
        torch.testing.assert_close(val, reference, atol=8e-6, rtol=1e-6)
        if not torch.equal(ix, winner):
            raise RuntimeError("argmax changed")
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            score(mode)
        torch.cuda.synchronize()
        results[mode] = {
            "error": float((reference - val).abs().max()),
            "top1_changes": int((ix != winner).sum()),
            "peak_delta_mib": (torch.cuda.max_memory_allocated() - baseline) / 2**20,
        }
    for i in range(reps):
        begin = i % len(modes)
        for mode in modes[begin:] + modes[:begin]:
            a = torch.cuda.Event(enable_timing=True)
            b = torch.cuda.Event(enable_timing=True)
            a.record()
            for _ in range(3):
                score(mode)
            b.record()
            b.synchronize()
            samples[mode].append(a.elapsed_time(b) / 3)
    for mode in modes:
        t = samples[mode]
        results[mode].update(median_ms=statistics.median(t), low_ms=min(t), high_ms=max(t))
    for row in results.values():
        row["speedup_vs_softmax"] = results["log_softmax"]["median_ms"] / row["median_ms"]
        row["speedup_vs_eager"] = results["eager"]["median_ms"] / row["median_ms"]
    print(dtype, n, v, {k: round(x["median_ms"], 5) for k, x in results.items()}, flush=True)
    return {"dtype": str(dtype), "rows": n, "vocab": v, "hidden": h, "results": results}


@torch.inference_mode()
def check_stability():
    tests = []
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        z = torch.randn(7, 151937, device="cuda", dtype=dtype)
        z[0] = 0
        z[1, 1023] = z[1, 1024] = z[1, -1] = 1000
        z[2, 0] = z[2, -1] = 25
        z[3, -1] = 27
        z[4, :] = -500
        z[5, 4095] = z[5, 4096] = 23
        y = torch.tensor([0, 1024, 151936, 151936, 24, 4096, 71], device="cuda")
        ref, top = compare(z, y, "log_softmax")
        for block in (1024, 2048, 4096):
            lp, first = selected_logprobs(z, y, block, backend="triton")
            torch.testing.assert_close(lp, ref, rtol=1e-6, atol=5e-6)
            if not torch.equal(first, top):
                raise RuntimeError("tie order mismatch")
            tests.append(
                {
                    "dtype": str(dtype),
                    "block": block,
                    "max_logp_error": float((lp - ref).abs().max()),
                    "top1_changes": int((first != top).sum()),
                    "large_tie_logp": float(lp[1]),
                }
            )
    return tests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "gpu": torch.cuda.get_device_name(),
        "seed": 77,
        "timing": "Median of 14 rotating CUDA event measurements with 3 synthetic projection and top-1 scoring calls each. Three warmups after compilation.",
        "reference": "FP32 log_softmax and first-index argmax on the same projected logits.",
        "stability": check_stability(),
        "cases": [
            run_case(dtype, n, v, h, 14)
            for dtype in (torch.float16, torch.bfloat16)
            for n, v, h in (
                (8, 4096, 512),
                (8, 151936, 2560),
                (128, 151936, 2560),
                (512, 151936, 2560),
                (1024, 151936, 2560),
            )
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
