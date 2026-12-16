"""Measure exact transducer gradients and projection limits on synthetic inputs."""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import time

import torch
from torch import nn

from myron.backends.torch_cuda.kernels.rnnt_loss import (
    closed_form_nonspeech_blank_loss,
    int32_safe_rnnt_loss,
)
from myron.recipes.asr_transducer import asr_transducer_loss

SIZES = ((41, 16), (37, 9), (25, 12), (18, 2), (1, 3), (34, 0))


def measure(device, backward):
    if device == "cuda":
        torch.cuda.synchronize()
        start_bytes = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    result = backward()
    if device == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - start) * 1e3
    peak = torch.cuda.max_memory_allocated() - start_bytes if device == "cuda" else None
    if peak is not None and peak >= 8 * 2**30:
        raise AssertionError(f"Exceeded 8 GiB peak extra allocation: {peak}")
    return result, ms, peak


def parity(dense, tiled, bf16):
    err = abs(dense["nll"] - tiled["nll"])
    if not math.isfinite(err) or err > (0.01 if bf16 else 2e-4):
        raise AssertionError(f"Loss mismatch: {err}")
    ref, actual = dense["grads"], tiled["grads"]
    a, b = (torch.cat([x.flatten() for x in s.values()]) for s in (ref, actual))
    rel = ((a - b).norm() / a.norm()).item()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0).item()
    if not (rel <= (0.025 if bf16 else 2e-4) and cos >= 0.999):
        raise AssertionError(f"Gradient mismatch: {rel=}, {cos=}")
    return {
        "abs_loss_error": err,
        "gradient_relative_l2": rel,
        "gradient_cosine": cos,
        "gradient_norms": {
            key: {
                "dense": ref[key].norm().item(),
                "tiled": actual[key].norm().item(),
                "max_abs_delta": (ref[key] - actual[key]).abs().max().item(),
            }
            for key in ref
        },
    }


def mixed(device, vocab, bf16):
    torch.manual_seed(817)
    h, blank, tile = 64, vocab - 1, 256
    t, u = zip(*SIZES, strict=True)
    lengths = torch.tensor(t, device=device, dtype=torch.int32)
    labels = torch.tensor(u, device=device, dtype=torch.int32)
    n, ft, fu = len(t), max(t), max(u)
    active = sum(a * (b + 1) for a, b in SIZES)
    y = torch.randint(blank, (n, fu)).to(device)
    x = nn.Parameter(torch.randn(n, ft, h).to(device))
    p = nn.Parameter(torch.randn(n, fu + 1, h).to(device))
    head = nn.Linear(h, vocab).to(device)
    params = {"encoder": x, "predictor": p, **dict(head.named_parameters())}
    calls = []

    def joint(z, prefix):
        calls.append(z.shape[0])
        return head((z + prefix).tanh())

    def backward(kind):
        with torch.autocast(
            device, dtype=torch.bfloat16, enabled=bf16, cache_enabled=False
        ):
            if kind == "dense":
                scores = head((x[:, :, None] + p[:, None]).tanh())
                speech = int32_safe_rnnt_loss(
                    scores[:-1], y[:-1], lengths[:-1], labels[:-1], blank, False
                )
                silence = closed_form_nonspeech_blank_loss(
                    scores[-1:, :, 0], lengths[-1:], blank
                )
                loss = ((n - 1) * speech + 0.4 * silence) / (sum(u) + 0.04 * t[-1])
                rows = (n * ft * (fu + 1),)
            else:
                loss = asr_transducer_loss(
                    joint,
                    x,
                    p,
                    y,
                    lengths,
                    labels,
                    blank_id=blank,
                    vocab_size=vocab,
                    max_logits=tile * vocab,
                )
                rows = tuple(calls)
        loss.backward()
        return loss.detach(), rows

    def trial(kind, snapshot=False):
        calls.clear()
        (loss, rows), ms, extra = measure(device, lambda: backward(kind))
        if kind == "tiled" and (sum(rows) != active or max(rows) > tile):
            raise AssertionError(f"Invalid projection footprint: {rows}")
        if not torch.isfinite(loss):
            raise AssertionError(f"Non-finite loss: {kind}")
        if any(
            torch.count_nonzero(x.grad[i, a:])
            or torch.count_nonzero(p.grad[i, b + 1 :])
            for i, (a, b) in enumerate(SIZES)
        ):
            raise AssertionError("Nonzero gradient on padding")
        result = {
            "nll": loss.item(),
            "forward_rows": sum(rows),
            "max_rows": max(rows),
            "forward_calls": len(rows),
            "extra_peak_bytes": extra,
            "elapsed_ms": ms,
        }
        if snapshot:
            result["grads"] = {
                k: v.grad.detach().to("cpu", torch.float64) for k, v in params.items()
            }
        for v in params.values():
            v.grad = None
        return result

    first = {k: trial(k, snapshot=True) for k in ("dense", "tiled")}
    errors = parity(first["dense"], first["tiled"], bf16)
    for k, v in first.items():
        del v["grads"]
        trial(k)
    measured = {"dense": [], "tiled": []}
    for i in range(3):
        for k in ("dense", "tiled") if i % 2 == 0 else ("tiled", "dense"):
            measured[k].append(trial(k))
    for k, values in measured.items():
        if any(
            abs(r["nll"] - first[k]["nll"]) > (0.01 if bf16 else 2e-4) for r in values
        ):
            raise AssertionError(f"Unstable measurement: {k}")
    if device == "cuda" and max(
        r["extra_peak_bytes"] for r in measured["tiled"]
    ) >= min(r["extra_peak_bytes"] for r in measured["dense"]):
        raise AssertionError("No incremental memory reduction")
    return {
        "autocast_bf16": bf16,
        "width": h,
        "blank_id": blank,
        "tile_rows": tile,
        "active_rows": active,
        "sizes": SIZES,
        "initial": first,
        "errors": errors,
        "measurements": measured,
        "median_ms": {
            k: statistics.median(r["elapsed_ms"] for r in v)
            for k, v in measured.items()
        },
    }


def uniform(device, vocab):
    # Count all paths as arrangements of U labels among T + U - 1
    # transitions. Every path finishes with one more blank.
    t, u, cap = (256, 316, 1024) if device == "cuda" else (9, 6, 8)
    x = torch.zeros(1, t, 1, device=device)
    p = torch.zeros(1, u + 1, 1, device=device)
    y = torch.ones(1, u, dtype=torch.long, device=device)
    bias = nn.Parameter(torch.zeros(vocab, device=device))
    calls = []

    def joint(z, _prefix):
        calls.append(len(z))
        return bias.expand(len(z), -1)

    def backward():
        loss = asr_transducer_loss(
            joint,
            x,
            p,
            y,
            torch.tensor([t]),
            torch.tensor([u]),
            vocab_size=vocab,
            max_logits=cap * vocab,
        )
        rows = tuple(calls)
        loss.backward()
        return loss.detach(), rows

    (loss, rows), ms, extra = measure(device, backward)
    paths = math.lgamma(t + u) - math.lgamma(u + 1) - math.lgamma(t)
    expected = ((t + u) * math.log(vocab) - paths) / u
    grad = torch.full((vocab,), (t + u) / vocab, dtype=torch.double)
    grad[0] -= t
    grad[1] -= u
    err = abs(loss.item() - expected)
    delta = (bias.grad.detach().cpu().double() - grad / u).abs().max().item()
    if not (
        err <= 2e-4 and delta <= 2e-4 and sum(rows) == t * (u + 1) and max(rows) <= cap
    ):
        raise AssertionError(
            f"Uniform alignment control failed: {err=}, {delta=}, {rows=}"
        )
    if extra is not None and extra >= 2**30:
        raise AssertionError(f"Exceeded 1 GiB extra allocation: {extra}")
    return {
        "t": t,
        "u": u,
        "total_logits": t * (u + 1) * vocab,
        "max_rows": max(rows),
        "forward_calls": len(rows),
        "expected_nll": expected,
        "nll": loss.item(),
        "abs_loss_error": err,
        "gradient_max_abs_error": delta,
        "ms": ms,
        "extra_peak_bytes": extra,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    device = parser.parse_args().device
    torch.set_num_threads(1)
    gpu = device == "cuda"
    if gpu:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    report = {
        "workload": "Synthetic joint and transducer forward + backward, two warmups, three alternating pairs per precision. Uniform case uses an analytic control.",
        "device": device,
        "hardware": torch.cuda.get_device_name() if gpu else platform.machine(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "vocab_size": 13088 if gpu else 97,
    }
    report["mixed"] = [
        mixed(device, report["vocab_size"], bf16) for bf16 in (False, True)
    ]
    report["uniform"] = uniform(device, report["vocab_size"])
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
