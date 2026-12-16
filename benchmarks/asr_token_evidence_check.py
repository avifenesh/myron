"""Synthetic aligned-token support. Run from the repository root.

PYTHONPATH=. python benchmarks/asr_token_evidence_check.py --device cuda

Use --device cpu for a compact functional check. Dense uses a full projection,
FP32 log_softmax and two count reductions. An independent sorted FP64 oracle
checks the exact same projection tiles outside timed regions. Elapsed samples
include validation and synchronization. Peak bytes exclude resident inputs.
"""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time

import torch

from myron.recipes.asr_token_evidence import TokenEvidence, asr_token_evidence

CHUNK = 64
SEED = 121616
TOLERANCE = 1e-4


def inputs(device, n, width, vocab, dtype, *, tied):
    g = torch.Generator().manual_seed(SEED + n)
    y = torch.randint(vocab, (n,), generator=g)
    if tied:
        # Integer reductions followed by dyadic scaling keep the projection
        # reproducible across matrix layouts. Six equal high-scoring rows.
        h = torch.randint(2, (n, width), generator=g).float() * 2 - 1
        w = torch.randint(-2, 3, (vocab, width), generator=g).float() / 64
        h[:, 0] = 1
        w[:6] = 0
        w[:6, 0] = 16
        y[::8] = 5
    else:
        h = torch.randn(n, width, generator=g)
        w = torch.randn(vocab, width, generator=g) / width**0.5
    return h.to(device, dtype), w.to(device, dtype), y.to(device)


def dense(h, w, y):
    z = h @ w.T
    gold = z.gather(1, y[:, None])
    best = 1 + torch.count_nonzero(z > gold, dim=1)
    worst = torch.count_nonzero(z >= gold, dim=1)
    gap = gold[:, 0].float() - z.amax(1).float()
    lp = z.log_softmax(1, dtype=torch.float32).gather(1, y[:, None])[:, 0]
    return TokenEvidence(lp, gap, best, worst)


def sorted_oracle(h, w, y):
    chunks = []
    for states, ids in zip(h.split(CHUNK), y.split(CHUNK), strict=True):
        z = (states @ w.T).double()
        target = z.gather(1, ids[:, None])
        ordered = z.sort(dim=1).values
        lo = torch.searchsorted(ordered, target)
        hi = torch.searchsorted(ordered, target, right=True)
        chunks.append(
            (
                target - z.logsumexp(dim=1, keepdim=True),
                target - ordered[:, -1:],
                1 + z.size(1) - hi,
                z.size(1) - lo,
            )
        )
    return TokenEvidence(*(torch.cat(v).ravel() for v in zip(*chunks, strict=True)))


def difference(a, b):
    return {
        "max_abs_log_prob": (a.log_probs - b.log_probs).abs().max().item(),
        "max_abs_gap": (a.gap - b.gap).abs().max().item(),
        "rank_mismatches": (
            (a.best_rank != b.best_rank) | (a.worst_rank != b.worst_rank)
        )
        .sum()
        .item(),
    }


def require_parity(d):
    if (
        d["rank_mismatches"]
        or not max(d["max_abs_log_prob"], d["max_abs_gap"]) <= TOLERANCE
    ):
        raise RuntimeError(f"evidence mismatch {d}")


def tiled(h, w, y):
    return asr_token_evidence(h, w, y, chunk_size=CHUNK)


def accuracy(x, *, tied):
    result = tiled(*x)
    exact = difference(result, sorted_oracle(*x))
    require_parity(exact)
    layout = difference(result, dense(*x))
    boundaries = ((result.best_rank <= 5) & (result.worst_rank > 5)).sum().item()
    if tied:
        require_parity(layout)
        if boundaries < len(x[0]) // 8:
            raise RuntimeError("missing forced ties")
    return {
        "same_projection_vs_sorted": exact,
        "vs_untiled": layout,
        "top5_ambiguous": boundaries,
    }


def measure(x):
    cuda = x[0].is_cuda
    funcs = {"dense": dense, "tiled": tiled}
    samples = {key: [] for key in funcs}
    peaks = {key: [] for key in funcs}

    def sync():
        if cuda:
            torch.cuda.synchronize()

    for fn in funcs.values():
        for _ in range(3):
            fn(*x)
    sync()
    for i in range(10):
        for key in list(funcs)[:: 1 if i % 2 else -1]:
            sync()
            if cuda:
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
            start = time.perf_counter_ns()
            result = funcs[key](*x)
            sync()
            samples[key].append((time.perf_counter_ns() - start) / 1e6)
            if cuda:
                peaks[key].append(torch.cuda.max_memory_allocated() - base)
            del result
    return {
        key: {
            "samples_ms": v,
            "median_ms": statistics.median(v),
            "peak_extra_bytes": max(peaks[key], default=None),
        }
        for key, v in samples.items()
    }


@torch.inference_mode()
def run(device):
    cuda = device == "cuda"
    width, vocab = (1280, 50258) if cuda else (64, 257)
    cases = []
    torch.set_num_threads(1)
    for n in (8, 512 if cuda else 128):
        ties = accuracy(
            inputs(device, n, width, vocab, torch.bfloat16, tied=True), tied=True
        )
        x = inputs(device, n, width, vocab, torch.bfloat16, tied=False)
        cases.append(
            {
                "positions": n,
                "bf16_ties": ties,
                "bf16_random": accuracy(x, tied=False),
                "bf16_random_benchmark": measure(x),
            }
        )
        del x
    fp32 = accuracy(
        inputs(device, 8, width, vocab, torch.float32, tied=True), tied=True
    )
    if cuda:
        largest = cases[-1]["bf16_random_benchmark"]
        if (
            2 * largest["tiled"]["peak_extra_bytes"]
            > largest["dense"]["peak_extra_bytes"]
        ):
            raise RuntimeError("peak memory gate")
    return {
        "synthetic_only": True,
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "device": torch.cuda.get_device_name(0) if cuda else "cpu",
        "cuda": torch.version.cuda if cuda else None,
        "capability": list(torch.cuda.get_device_capability()) if cuda else None,
        "tile": CHUNK,
        "width": width,
        "vocab": vocab,
        "seed": SEED,
        "tolerance": TOLERANCE,
        "timing": "synchronized wall, 3 warmups, 10 alternating pairs, preallocated inputs",
        "baseline": "dense projection, two comparison counts and FP32 log_softmax",
        "fp32_8_ties": fp32,
        "cases": cases,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    print(
        json.dumps(
            run(p.parse_args().device), sort_keys=True, allow_nan=False, indent=2
        )
    )
