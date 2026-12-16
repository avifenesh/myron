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


def feature_reuse(device):
    """A single path sums 513 labels and one blank at a shared frame."""
    result = {}
    for mode, precise in (("native", False), ("fp32", True)):
        z = torch.zeros(
            1, 1, 1, device=device, dtype=torch.bfloat16, requires_grad=True
        )
        p = torch.zeros(1, 514, 1, device=device)

        def joint(a, b):
            if a.dtype != torch.bfloat16 or b.dtype != torch.float32:
                raise AssertionError("Changed a feature dtype")
            x = a + b
            return torch.cat((x, -x), dim=1)

        loss = asr_transducer_loss(
            joint,
            z,
            p,
            torch.ones(1, 513, device=device, dtype=torch.long),
            torch.tensor([1]),
            torch.tensor([513]),
            vocab_size=2,
            max_logits=2,
            checkpoint=False,
            reduction="mean",
            accumulate_feature_grads_fp32=precise,
        )
        loss.backward()
        result[mode] = {"nll": loss.item(), "derivative": z.grad.item()}
    if (
        result["native"]["nll"] != result["fp32"]["nll"]
        or abs(result["fp32"]["nll"] - 514 * math.log(2)) > 1e-4
        or result["fp32"]["derivative"] != 512
    ):
        raise AssertionError(f"Incorrect repeated-frame gradient: {result}")
    return result


def packed_layout():
    """Verify position order and terminal coordinates without a vocabulary tensor."""
    from myron.recipes.asr_transducer import _positions, _wavefront_positions

    t = torch.tensor([256, 11, 1, 9, 4096]).numpy()
    u = torch.tensor([316, 1, 511, 3, 0]).numpy()
    device = torch.device("cpu")
    prior, _, last = _positions(t, u, device)
    positions, rank, metadata = _wavefront_positions(t, u, device)
    starts, frames, prefixes = metadata.unbind(1)
    if not torch.equal(prior[:3], positions) or not torch.equal(
        last, rank[starts + frames * prefixes - 1]
    ):
        raise AssertionError("Alignment permutation changed")
    b, row, col = positions
    if not torch.equal(
        rank[starts[b] + row * prefixes[b] + col], torch.arange(len(rank))
    ):
        raise AssertionError("Inverse permutation changed")
    return {
        "sizes": torch.stack((frames, prefixes - 1), dim=1).tolist(),
        "positions": len(rank),
        "terminal_rows": last.tolist(),
    }


def joint_projection(vocab, *, alignment=False):
    """Compare the same BF16 projected frames and FP32 prediction features."""
    import triton

    torch.manual_seed(178)
    sizes = ((128, 63), (119, 47), (97, 31), (88, 0)) * 3
    width = 640
    t, u = zip(*sizes, strict=True)
    n = len(sizes)
    frames, labels = (torch.tensor(a, dtype=torch.int32, device="cuda") for a in (t, u))
    count = sum(a * (b + 1) for a, b in sizes)
    x = nn.Parameter(torch.randn(n, max(t), width).to("cuda", torch.bfloat16))
    p = nn.Parameter(torch.randn(n, max(u) + 1, width).cuda())
    y = torch.randint(vocab - 1, (n, max(u))).cuda()
    head = nn.Linear(width, vocab).cuda()
    params = {"encoder": x, "predictor": p, **dict(head.named_parameters())}
    cases = {
        "native": (1024, "torch", False),
        "precise": (1024, "torch", True),
        "fused": (1024, "triton", True),
        "fused_wide": (8192, "triton", True),
    }
    if alignment:
        cases = {
            "fused": cases["fused"],
            "wavefront": cases["fused"],
            "fused_wide": cases["fused_wide"],
            "wavefront_wide": cases["fused_wide"],
        }

    def trial(name, snapshot=False):
        cap, backend, precise = cases[name]
        calls = []

        def joint(left, right):
            calls.append(left.size(0))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return head((left + right).relu())

        def step():
            loss = asr_transducer_loss(
                joint,
                x,
                p,
                y,
                frames,
                labels,
                vocab_size=vocab,
                blank_id=vocab - 1,
                max_logits=cap * vocab,
                accumulate_feature_grads_fp32=precise,
                edge_backend=backend,
                alignment_backend="triton" if name.startswith("wavefront") else "torch",
            )
            forward_calls = len(calls)
            loss.backward()
            return loss.item(), forward_calls

        (loss, forward), ms, extra = measure("cuda", step)
        if (
            not math.isfinite(loss)
            or forward != math.ceil(count / cap)
            or len(calls) != 2 * forward
            or max(calls) > cap
            or sum(calls[:forward]) != count
            or sorted(calls[forward:]) != sorted(calls[:forward])
        ):
            raise AssertionError("Invalid objective or tile schedule")
        for i, (a, b) in enumerate(sizes):
            if x.grad[i, a:].count_nonzero() or p.grad[i, b + 1 :].count_nonzero():
                raise AssertionError("Nonzero padding derivative")
        out = {
            "nll": loss,
            "elapsed_ms": ms,
            "extra_peak_bytes": extra,
            "forward_calls": forward,
        }
        if snapshot:
            out["grads"] = {
                k: v.grad.detach().to("cpu", torch.float64) for k, v in params.items()
            }
        for param in params.values():
            param.grad = None
        return out

    if alignment:
        errors = {}
        for control, treatment in (
            ("fused", "wavefront"),
            ("fused_wide", "wavefront_wide"),
        ):
            reference = trial(control, snapshot=True)
            test = trial(treatment, snapshot=True)
            comparison = parity(reference, test, True)
            if (
                comparison["abs_loss_error"] > 2.0e-6
                or comparison["gradient_relative_l2"] > 2.0e-6
            ):
                raise AssertionError("Alignment changed the projection result")
            errors[treatment] = {
                "control": control,
                "abs_loss_error": comparison["abs_loss_error"],
                "gradient_relative_l2": comparison["gradient_relative_l2"],
                "gradient_cosine": comparison["gradient_cosine"],
                "max_abs_by_parameter": {
                    k: v["max_abs_delta"]
                    for k, v in comparison["gradient_norms"].items()
                },
            }
            ref_loss = reference["nll"]
            del reference, test
    else:
        baseline = trial("native", snapshot=True)
        errors = {}
        for name in ("precise", "fused", "fused_wide"):
            errors[name] = parity(baseline, trial(name, snapshot=True), True)
        if errors["precise"]["abs_loss_error"] != 0:
            raise AssertionError("FP32 accumulation changed the loss")
        ref_loss = baseline["nll"]
        del baseline
    for name in cases:
        trial(name)
    order = list(cases)
    runs = {k: [] for k in order}
    for permutation in ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1)):
        for i in permutation:
            name = order[i]
            row = trial(name)
            if abs(row["nll"] - ref_loss) > 0.01:
                raise AssertionError(f"Unstable {name} likelihood")
            runs[name].append(row)
    return {
        "triton": str(triton.__version__),
        "sizes": sizes,
        "width": width,
        "active_rows": count,
        "tile_rows": {k: v[0] for k, v in cases.items()},
        ("errors_vs_same_width" if alignment else "errors_vs_native"): errors,
        "measurements": runs,
        "median": {
            k: {
                metric: statistics.median(r[metric] for r in records)
                for metric in ("elapsed_ms", "extra_peak_bytes")
            }
            for k, records in runs.items()
        },
    }


def accumulation(device):
    """Compare a quiet and a spoken microbatch with the same pooled update."""
    from myron.recipes.asr_transducer import asr_transducer_accumulation_scales

    groups = (((3, 0), (1, 0)), ((2, 3), (5, 2)))
    factors = asr_transducer_accumulation_scales(groups)
    generator = torch.Generator().manual_seed(9821)

    def tensor(shape):
        return (
            torch.randn(*shape, generator=generator, dtype=torch.float64)
            .to(device)
            .requires_grad_()
        )

    z, p, weight = tensor((4, 5, 5)), tensor((4, 4, 5)), tensor((7, 5))
    ids = torch.tensor([[0, 0, 0], [0, 0, 0], [1, 1, 3], [2, 1, 0]], device=device)
    frames, labels = torch.tensor(groups[0] + groups[1]).T

    def joint(x, y):
        return torch.nn.functional.linear((x + y).tanh(), weight)

    def call(start, end):
        rows = slice(start, end)
        return asr_transducer_loss(
            joint,
            z[rows],
            p[rows],
            ids[rows],
            frames[rows],
            labels[rows],
            vocab_size=7,
            max_logits=7 * 8,
        )

    def gradients(value):
        flat = torch.cat(
            [v.flatten() for v in torch.autograd.grad(value, (z, p, weight))]
        )
        return value.detach().item(), flat

    ref, grad = gradients(call(0, 4))
    result = {"groups": groups, "factors": factors, "pooled_nll": ref}
    for key, mult in (("unweighted", (1.0, 1.0)), ("pooled_weighting", factors)):
        data = (mult[0] * call(0, 2) + mult[1] * call(2, 4)) / 2
        val, other = gradients(data)
        relative = float((grad - other).norm() / grad.norm())
        if not (math.isfinite(relative) and math.isfinite(val)):
            raise AssertionError("Nonfinite gradient comparison")
        result[key] = {
            "loss": val,
            "abs_loss_error": abs(val - ref),
            "gradient_relative_l2": relative,
        }
    if result["unweighted"]["gradient_relative_l2"] <= 0.01:
        raise AssertionError(
            "The negative control did not distinguish the two objectives"
        )
    match = result["pooled_weighting"]
    if max(match["abs_loss_error"], match["gradient_relative_l2"]) > 1.0e-10:
        raise AssertionError("The accumulated loss or gradient changed")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument(
        "--include-triton",
        action="store_true",
        help="Compare CUDA edges and path sums on BF16 projections at two bounded widths.",
    )
    options = parser.parse_args()
    device = options.device
    if options.include_triton and device != "cuda":
        parser.error("--include-triton requires --device cuda")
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
    report["feature_reuse"] = feature_reuse(device)
    report["packed_layout"] = packed_layout()
    if options.include_triton:
        report["joint_projection"] = joint_projection(report["vocab_size"])
        report["alignment"] = joint_projection(report["vocab_size"], alignment=True)
    torch.use_deterministic_algorithms(True)
    report["accumulation"] = accumulation(device)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
