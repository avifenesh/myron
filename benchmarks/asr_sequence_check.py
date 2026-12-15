"""Projected sequence scores and training loss on fabricated speech alternatives."""

from __future__ import annotations

import argparse
import json
import math
import platform

import torch
import torch.nn.functional as F

from myron.recipes.asr_sequence import asr_sequence_logprobs, asr_sequence_loss

if __package__:
    from .asr_distill_check import measure_pair
else:
    from asr_distill_check import measure_pair


def baseline_scores(h, w, y, eot):
    valid = y != -100
    scores = []
    for states, labels in zip(h[valid].split(1024), y[valid].split(1024), strict=True):
        logits = (states @ w.T).float()[:, : eot + 1]
        scores.append(-F.cross_entropy(logits, labels, reduction="none"))
    values = torch.cat(scores)
    return values.new_zeros(y.shape).masked_scatter(valid, values).sum(1)


def baseline_loss(scores, edits, owner, slot, shape, kind, anchor, evidence):
    def pack(values):
        return values.new_zeros(shape).index_put((owner, slot), values)

    valid = pack(torch.ones_like(owner, dtype=torch.bool))
    active = valid.any(1).sum().clamp_min(1)
    # This fixture has at least one zero-cost alternative in each nonempty list.
    errors = pack(edits.float().clamp(max=3))
    if kind == "risk":
        posterior = (pack(scores) / 1.3).masked_fill(~valid, -1e8).softmax(1)
        return (posterior * errors * valid).sum() / active
    adjusted = pack(scores) - pack(anchor)
    ordered = (
        (errors[:, :, None] < errors[:, None, :])
        & valid[:, :, None]
        & valid[:, None, :]
    )
    margin = adjusted[:, :, None] - adjusted[:, None, :]
    weight = ordered.float() * (errors[:, None, :] - errors[:, :, None]).clamp(0, 3)
    if kind == "evidence":
        teacher = pack(evidence)
        weight = weight * (
            0.06 + 1.88 * (teacher[:, :, None] - teacher[:, None, :]).sigmoid()
        )
    terms = F.softplus(-0.6 * margin) * weight
    return (terms.sum((1, 2)) / ordered.sum((1, 2)).clamp_min(1)).sum() / active


def run_case(device, dtype, shape):
    batch, time, dim, vocab, eot = shape
    rng = torch.Generator(device=device).manual_seed(151621)
    kwargs = {"device": device, "generator": rng}
    positions = [(i, j) for i in range(batch) if i % 6 != 1 for j in range(2 + i % 4)]
    owner, slot = torch.tensor(positions, device=device).T.contiguous()
    n = len(positions)
    edits = (2 * slot + 1) % 5
    edits[slot == 0] = 0
    # Assign the same token count to some pairs and a one-token difference to others.
    length = 4 + (owner * 17) % (time - 7) + slot % 2
    idx = torch.arange(time, device=device)
    end = (length + 2)[:, None]
    y = torch.randint(eot, (n, time), **kwargs)
    y.masked_fill_((idx < 3) | (idx > end), -100)
    y.masked_fill_(idx == end, eot)
    assert torch.equal((y != -100).sum(1), length)
    weight = (torch.randn(vocab, dim, **kwargs) / math.sqrt(dim)).to(dtype)
    h = torch.randn(n, time, dim, **kwargs).to(dtype).requires_grad_()
    z = (h.detach().float() + 0.2 * torch.randn(n, time, dim, **kwargs)).to(dtype)
    support = -0.56 * torch.rand(n, **kwargs) - 0.18 * torch.rand(n, **kwargs)

    def step(kind, tiled):
        def score(states):
            if tiled:
                return asr_sequence_logprobs(
                    states, weight, y, eot_id=eot, prompt_length=3, chunk_size=128
                )
            return baseline_scores(states, weight, y, eot)

        anchor = score(z) if kind != "risk" else None
        scores = score(h)
        args = (scores, edits, owner, slot)
        if tiled:
            value = asr_sequence_loss(
                *args,
                shape=(batch, 5),
                criterion=kind,
                edit_cap=3,
                temperature=1.3,
                anchor_logprobs=anchor,
                beta=0.6,
                teacher_scores=support if kind == "evidence" else None,
            )
        else:
            value = baseline_loss(*args, (batch, 5), kind, anchor, support)
        (grad,) = torch.autograd.grad(value, h)
        return scores.detach(), anchor, value.detach(), grad

    fp32 = dtype == torch.float32
    limits = (2e-4, 5e-5, 0.001) if fp32 else (0.01, 0.01, 0.025)
    cases = {}
    for kind in ("risk", "relative", "evidence"):
        left = step(kind, False)
        right = step(kind, True)
        score = max(
            float((a - b).abs().max())
            for a, b in zip(left[:2], right[:2], strict=True)
            if a is not None
        )
        loss = float((left[2] - right[2]).abs())
        grad = left[3].float()
        rel = float((grad - right[3].float()).norm() / grad.norm())
        pad = int(right[3][y == -100].count_nonzero())
        if not (
            score <= limits[0] and loss <= limits[1] and rel <= limits[2] and pad == 0
        ):
            raise ValueError(
                f"{dtype} {kind}: score {score}, loss {loss}, relative dH {rel}, ignored {pad}"
            )
        cases[kind] = {
            "score_error": score,
            "loss_error": loss,
            "relative_gradient_l2_error": rel,
            "reference_loss": float(left[2]),
            "myron_loss": float(right[2]),
            "ignored_gradient_nonzero": pad,
        }
        del left, right, grad

    timings = {}
    for mode in ("risk", "evidence"):
        timings[mode] = measure_pair(
            {
                "dense_1024": lambda kind=mode: step(kind, False),
                "myron_128": lambda kind=mode: step(kind, True),
            },
            device,
        )
    return {
        "dtype": str(dtype),
        "utterances": batch,
        "active": len({k for k, _ in positions}),
        "beam_limit": 5,
        "alternatives": n,
        "time": time,
        "hidden": dim,
        "vocab": vocab,
        "lexical_vocab": eot + 1,
        "ends": int((y == eot).sum()),
        "targets": int(length.sum()),
        "ignored": int((y == -100).sum()),
        "comparisons": cases,
        "forward_backward": timings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    gpu = args.device == "cuda"
    if gpu and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    torch.set_num_threads(1)
    if gpu:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    small = (12, 20, 64, 547, 502)
    receipt = {
        "workload": "synthetic ASR grouped sequence scoring, including reference pass for evidence",
        "device": args.device,
        "hardware": torch.cuda.get_device_name() if gpu else platform.machine(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "cases": [
            run_case(
                args.device,
                torch.float32,
                (12, 20, 256, 51866, 50257) if gpu else small,
            ),
            run_case(
                args.device,
                torch.bfloat16,
                (48, 32, 1280, 51866, 50257) if gpu else small,
            ),
        ],
    }
    print(json.dumps(receipt, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
