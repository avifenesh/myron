"""Synthetic, paired timing for sparse speech supervision and a frozen projection."""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import time

import torch

from myron.recipes.asr_distill import asr_distillation_loss, asr_teacher_topk


def dense_loss(h, w, targets, teacher, control, mass):
    keep = targets != -100
    states = h[keep]
    ids = teacher.ids[keep]
    probs = teacher.log_probs[keep].exp()
    labels = targets[keep]
    a = mass[:, None].expand_as(targets)[keep]
    switches = control[keep]
    losses = []
    for start in range(0, len(states), 1536):
        part = slice(start, start + 1536)
        logp = (states[part] @ w.T).float().log_softmax(-1)
        hard = -logp.gather(1, labels[part, None]).squeeze(-1)
        inherited = -(logp.gather(1, ids[part]) * probs[part]).sum(1)
        losses.append(
            hard + a[part] * (inherited - probs[part].sum(1).clamp_max(1) * hard)
        )
    ce = torch.cat(losses)
    return (ce * ~switches).sum() / (~switches).sum().clamp_min(1) + 0.1 * (
        ce * switches
    ).sum() / len(h)


def measure_pair(functions, device):
    cuda = device == "cuda"

    def sync():
        if cuda:
            torch.cuda.synchronize()

    for run in functions.values():
        run()
    sync()
    trials = {key: [] for key in functions}
    for index in range(3):
        for key in list(functions) if index % 2 == 0 else list(reversed(functions)):
            sync()
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated() if cuda else None
            start = time.perf_counter()
            outputs = functions[key]()
            sync()
            elapsed = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated() if cuda else None
            trials[key].append(
                {
                    "seconds": elapsed,
                    "peak_bytes": peak,
                    "increment_bytes": peak - base if cuda else None,
                }
            )
            del outputs
    return {
        key: {
            "trials": rows,
            "median_s": statistics.median(row["seconds"] for row in rows),
            "max_increment_bytes": max(row["increment_bytes"] for row in rows)
            if cuda
            else None,
        }
        for key, rows in trials.items()
    }


def run_case(device, dtype, shape):
    b, t, d, vocab = shape
    gen = torch.Generator(device=device).manual_seed(151621)
    kwargs = {"generator": gen, "device": device}
    w = (torch.randn(vocab, d, **kwargs) / math.sqrt(d)).to(dtype)
    h = torch.randn(b, t, d, **kwargs).to(dtype).requires_grad_()
    z = torch.randn(b, t, d, **kwargs).to(dtype)
    labels = torch.randint(vocab, (b, t), **kwargs)
    control = torch.zeros_like(labels, dtype=torch.bool)
    control[:, 0] = True
    labels[:, 1:3] = -100
    labels[1::4, -2:] = -100
    mass = torch.full((b,), 0.40, device=device)
    mass[::4] = 0.58

    def extract(tile):
        return asr_teacher_topk(z, w, labels, chunk_size=tile)

    teacher = extract(1536)
    tiled_teacher = extract(128)
    same = (teacher.ids == tiled_teacher.ids).all(-1)
    same_set = (teacher.ids.sort(-1).values == tiled_teacher.ids.sort(-1).values).all(
        -1
    )
    teacher_diff = {
        "ids_or_order_changed": int((~same).sum()),
        "support_changed": int((~same_set).sum()),
        "max_sorted_logp_error": float(
            (teacher.log_probs - tiled_teacher.log_probs).abs().max()
        ),
    }
    del tiled_teacher

    # Keep teacher indices identical for loss and gradient comparisons, including ties.
    def step(obj):
        loss = obj(h, w, labels, teacher, control, mass)
        return loss.detach(), torch.autograd.grad(loss, h)[0]

    ref, exact = step(dense_loss)
    actual, grad = step(asr_distillation_loss)
    gap = float((ref - actual).abs())
    diff = grad.float() - exact.float()
    rel = float(diff.norm() / exact.float().norm())
    ignored = int(grad[labels == -100].count_nonzero())
    if dtype == torch.float32:
        limits = 2e-5, 2e-5
    else:
        limits = 0.01, 0.02
    if not (gap <= limits[0] and rel <= limits[1] and ignored == 0):
        raise ValueError(
            f"supervision mismatch: loss {gap}, relative gradient error {rel}, padding {ignored}"
        )
    result = {
        "dtype": str(dtype),
        "batch_time_hidden_vocab": list(shape),
        "labeled_positions": int((labels != -100).sum()),
        "ignored_positions": int((labels == -100).sum()),
        "control_positions": int(control.sum()),
        "teacher": teacher_diff,
        "reference_loss": float(ref),
        "tiled_loss": float(actual),
        "loss_error": gap,
        "relative_gradient_l2_error": rel,
        "max_gradient_error": float(diff.abs().max()),
        "ignored_gradient_nonzero": ignored,
    }
    del exact, grad, diff, ref, actual
    pair = measure_pair(
        {
            "dense_1536": lambda: step(dense_loss),
            "myron_128": lambda: step(asr_distillation_loss),
        },
        device,
    )
    result["student_forward_backward"] = pair
    teacher = None  # Release the student benchmark support before measuring extraction.
    result["teacher_only"] = measure_pair(
        {"tile_1536": lambda: extract(1536), "tile_128": lambda: extract(128)}, device
    )
    if device == "cuda" and dtype == torch.bfloat16:
        result["lower_peak"] = (
            pair["myron_128"]["max_increment_bytes"]
            < pair["dense_1536"]["max_increment_bytes"]
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    gpu = args.device == "cuda"
    if gpu and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    torch.set_num_threads(1)
    if gpu:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    small = (8, 25, 64, 521)
    receipt = {
        "workload": "synthetic ASR sparse decoder supervision",
        "device": args.device,
        "hardware": torch.cuda.get_device_name() if gpu else platform.machine(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "cases": [
            run_case(
                args.device, torch.float32, (12, 24, 256, 51866) if gpu else small
            ),
            run_case(
                args.device, torch.bfloat16, (48, 48, 1280, 51866) if gpu else small
            ),
        ],
    }
    print(json.dumps(receipt, indent=2, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
