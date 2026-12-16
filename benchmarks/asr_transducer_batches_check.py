"""Compare pooled and planned transducer losses on deterministic generated arrays."""

from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import time

import torch
from torch import nn

from myron.recipes.asr_transducer import (
    asr_transducer_accumulation_scales,
    asr_transducer_loss,
)
from myron.recipes.asr_transducer_batches import plan_asr_transducer_batches

ROWS = ((4, 2), (9, 0), (2, 1), (7, 3), (14, 8), (5, 2), (3, 0), (3, 2))
VOCAB = 13
ORDER = (
    "pooled",
    "planned",
    "planned",
    "pooled",
    "planned",
    "pooled",
    "pooled",
    "planned",
)


def make_plan():
    return plan_asr_transducer_batches(
        ROWS,
        vocab_size=VOCAB,
        max_padded_logits=32 * VOCAB,
        max_singleton_logits=126 * VOCAB,
    )


def benchmark(device: str):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(9382)
    cuda = device == "cuda"
    plan = make_plan()
    assert sorted(i for g in plan.groups for i in g.indices) == list(range(len(ROWS)))
    assert [g.indices for g in plan.groups if g.singleton_exception] == [(4,)]
    scales = asr_transducer_accumulation_scales(plan.lengths)
    assert math.isclose(sum(scales), len(scales))
    try:
        plan_asr_transducer_batches(
            [(2**30, 1)], vocab_size=VOCAB, max_padded_logits=2**31 - 1
        )
    except ValueError as exc:
        assert "int32" in str(exc)
    else:
        raise AssertionError("Unsafe lattice admitted")
    joint = nn.Linear(7, VOCAB, dtype=torch.float64).to(device)
    x = torch.randn(len(ROWS), 14, 7, dtype=torch.float64).to(device).requires_grad_()
    y = torch.randn(len(ROWS), 9, 7, dtype=torch.float64).to(device).requires_grad_()
    labels = torch.randint(
        1, VOCAB, (len(ROWS), 8), dtype=torch.int32, device="cpu"
    ).to(device)
    labels[4, 1] = labels[4, 0]
    sizes = torch.tensor(ROWS, dtype=torch.int32, device=device)
    params = (x, y, *joint.parameters())
    initial = [t.detach().clone() for t in params]
    calls = []

    def project(a, b):
        calls.append(a.shape[0] * VOCAB)
        return joint(torch.tanh(a + b))

    def loss(a, b, z, lens):
        return asr_transducer_loss(
            project,
            a,
            b,
            z,
            lens[:, 0],
            lens[:, 1],
            vocab_size=VOCAB,
            max_logits=24 * VOCAB,
        )

    def run(arm):
        for t in params:
            t.grad = None
        calls.clear()
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
        start = time.perf_counter()
        if arm == "pooled":
            value = loss(x, y, labels, sizes)
            value.backward()
            total = value.detach()
        else:
            active = make_plan()
            factors = asr_transducer_accumulation_scales(active.lengths)
            total = x.new_zeros(())
            for group, scale in zip(active.groups, factors, strict=True):
                idx = torch.tensor(group.indices, device=device, dtype=torch.long)
                u = group.max_targets
                value = loss(
                    x[idx, : group.max_frames],
                    y[idx, : u + 1],
                    labels[idx, :u],
                    sizes[idx],
                ) * (scale / len(factors))
                value.backward()
                total += value.detach()
        if cuda:
            torch.cuda.synchronize()
        elapsed = 1000 * (time.perf_counter() - start)
        peak = torch.cuda.max_memory_allocated() - base if cuda else None
        assert elapsed > 0 and (not cuda or 0 < peak < 2**30)
        assert max(calls) <= 24 * VOCAB
        grads = torch.cat([t.grad.flatten() for t in params]).detach().cpu()
        assert grads.isfinite().all() and total.isfinite() and total > 0
        return {
            "loss": total.item(),
            "elapsed_ms": elapsed,
            "extra_peak_bytes": peak,
            "joint_calls": len(calls),
            "max_call_logits": max(calls),
        }, grads

    a, reference = run("pooled")
    b, planned = run("planned")
    gap = abs(a["loss"] - b["loss"])
    relative = float((reference - planned).norm() / reference.norm())
    assert gap <= 1e-5 and relative <= 1e-5
    records = {"planned": [], "pooled": []}
    for arm in ORDER:
        row, g = run(arm)
        assert torch.equal(g, reference if arm == "pooled" else planned)
        assert row["loss"] == (a if arm == "pooled" else b)["loss"]
        records[arm].append(row)
    assert all(torch.equal(t, prior) for t, prior in zip(params, initial, strict=True))
    median = {
        k: {
            "elapsed_ms": statistics.median(r["elapsed_ms"] for r in v),
            "extra_peak_bytes": statistics.median(r["extra_peak_bytes"] for r in v)
            if cuda
            else None,
        }
        for k, v in records.items()
    }
    return {
        "device": device,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda if cuda else None,
        "hardware": torch.cuda.get_device_name() if cuda else platform.machine(),
        "rows": ROWS,
        "vocab_size": VOCAB,
        "order": ORDER,
        "groups": [g._asdict() for g in plan.groups],
        "target": plan.max_padded_logits,
        "single_limit": plan.max_singleton_logits,
        "plan_id": plan.resume_identity("synthetic-seed-9382"),
        "scales": scales,
        "loss_gap": gap,
        "gradient_relative_l2": relative,
        "compared": reference.numel(),
        "overflow_rejected": True,
        "optimizer_steps": 0,
        "trials": records,
        "median": median,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    print(
        json.dumps(
            benchmark(parser.parse_args().device),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )
