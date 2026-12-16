"""Synthetic comparison of the two early EMA weight schedules."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import statistics
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn

from myron.backends.torch_cuda.runner import CudaEngineRunner, TorchTrainState
from myron.protocol import ParityReport, RunConfig, SliceMetric
from myron.weight_ops.ema_swa import DeviceEmaTracker

if __package__:
    from .optimizer_identity_check import identical
else:
    from optimizer_identity_check import identical

STEPS, CUT, FLOOR = 192, 73, 0.012
SAMPLES = (1, 2, 73, 83, 84, 165, 166, 192)
LAW = ("linear", "uniform")


def digest(t):
    return hashlib.sha256(
        t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    ).hexdigest()


def pack(parameters):
    return torch.cat([p.detach().reshape(-1) for p in parameters]).cpu()


def build(start):
    model = nn.ParameterList(
        [nn.Parameter(p.clone()) for p in start.split([1024, 32, 1024, 32])]
    )
    groups = [
        {
            "params": [p],
            "lr_mult": 3.4e-5 if i < 2 else 1.1e-4,
            "weight_decay": 0.015 if i % 2 == 0 else 0.0,
        }
        for i, p in enumerate(model)
    ]
    return model, torch.optim.AdamW(
        groups, betas=(0.9, 0.98), eps=1e-8, fused=start.is_cuda, foreach=False
    )


class Tape:
    def __init__(self, initial, gradients):
        self.initial = initial
        self.tape = gradients
        self.raw = []
        self.shadow = []

    def build_state(self, cfg):
        return TorchTrainState(*build(self.initial))

    def parity_gate(self, state):
        equal = torch.equal(pack(state.model), self.initial.cpu())
        return ParityReport(equal, 0.0, 0.0, float(equal), 0.0)

    def resume_identity(self):
        return digest(self.initial) + digest(self.tape)

    def build_data(self, cfg):
        return range(STEPS), {"primary": [0]}

    def forward_and_loss(self, state, batch):
        self.raw.append(pack(state.model))
        return (torch.cat(list(state.model)) * self.tape[batch]).sum(), {}

    def evaluate_slice(self, state, name, batches):
        self.shadow.append(pack(state.model))
        return SliceMetric(
            float(not torch.equal(self.shadow[-1], self.initial.cpu())), 1
        )


def reference(start, gradients):
    model, opt = build(start)
    averages = {name: [x.detach().clone() for x in model] for name in LAW}
    history = {name: [start.cpu()] for name in (*LAW, "raw")}
    clipped = 0
    for i, grad in enumerate(gradients, 1):
        for p, g in zip(model, grad.split([1024, 32, 1024, 32]), strict=True):
            p.grad = g.clone()
        clipped += int(
            torch.nn.utils.clip_grad_norm_(model, 1.0, error_if_nonfinite=True).item()
            > 1.0
        )
        factor = (
            i / 11
            if i <= 11
            else 0.07
            + 0.5 * (1.0 - 0.07) * (1.0 + math.cos(math.pi * (i - 11) / (STEPS - 11)))
        )
        for group in opt.param_groups:
            group["lr"] = group["lr_mult"] * factor
        opt.step()
        history["raw"].append(pack(model))
        with torch.no_grad():
            for law in LAW:
                weight = max(FLOOR, 1 / i if law == "uniform" else 2 / (1 + i))
                torch._foreach_lerp_(averages[law], list(model), weight)
                history[law].append(pack(averages[law]))
    if not 0 < clipped < STEPS:
        raise AssertionError("Missing gradient clipping control")
    return history, opt.state_dict()["state"], clipped


def replay(cfg, start, tape, history, moments):
    law = cfg.torch_device_ema_warmup
    checkpoints = []
    peak = 0
    for split in (False, True):
        path = cfg.run_dir / str(split)
        raw, ema = [], []
        for stop in [CUT, None] if split else [None]:
            task = Tape(start, tape)
            receipt = CudaEngineRunner(
                replace(cfg, run_dir=path, stop_at_step=stop)
            ).run(task)
            peak = max(peak, receipt.train_peak_vram_bytes)
            raw.extend(task.raw)
            ema.extend(task.shadow)
            saved = torch.load(
                path / "ckpt/latest/trainer_state.pt",
                map_location="cpu",
                weights_only=False,
            )
            step = stop or STEPS
            if receipt.completed_steps != step or saved["ema"]["num_updates"] != step:
                raise AssertionError("Step mismatch")
            identical(pack(saved["model"].values()), history["raw"][step])
            identical(pack(saved["ema"]["shadow"].values()), history[law][step])
        identical(torch.stack(raw), torch.stack(history["raw"][:-1]))
        identical(torch.stack(ema), torch.stack(history[law]))
        for k, v in moments.items():
            identical(
                saved["optimizer"]["state"][k], {m: p.cpu() for m, p in v.items()}
            )
        checkpoints.append(
            (
                saved["resume_identity"],
                saved["optimizer"],
                saved["ema"],
                (path / "log.jsonl").read_bytes(),
            )
        )
    identical(*checkpoints)
    return peak


def timings(device):
    n, steps = 655, 24
    models = [
        nn.ParameterList(
            [nn.Parameter(torch.full((2048,), x, device=device)) for _ in range(n)]
        )
        for x in (1.0, -0.5)
    ]
    stream = [models[i % 2] for i in range(steps)]
    expected = {}
    with torch.no_grad():
        for name in LAW:
            shadow = [p.detach().clone() for p in models[-1]]
            for j, model in enumerate(stream, 1):
                weight = 1.0 / j if name == "uniform" else 2.0 / (j + 1)
                torch._foreach_lerp_(shadow, list(model), max(FLOOR, weight))
            expected[name] = pack(shadow)
            del shadow
    if torch.equal(*expected.values()):
        raise AssertionError("Timing fixture must distinguish the two laws")
    timings = {name: [] for name in LAW}
    for i in range(5):
        for name in LAW if i % 2 == 0 else reversed(LAW):
            tracker = DeviceEmaTracker(models[-1], update_floor=FLOOR, warmup=name)
            if device == "cuda":
                torch.cuda.synchronize()
            start = time.perf_counter()
            for model in stream:
                tracker.update(model)
            if device == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter() - start) * 1000 / steps
            if i >= 2:
                timings[name].append(ms)
            identical(pack(tracker.shadow.values()), expected[name])
            del tracker
    return {
        "tensors": n,
        "scalars": n * 2048,
        "steps_per_trial": steps,
        "alternating_inputs": True,
        "warmup_pairs": 2,
        "trials_ms": timings,
        "median_ms": {k: statistics.median(v) for k, v in timings.items()},
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=("cpu", "cuda"), required=True)
    device = p.parse_args().device
    torch.set_num_threads(1)
    gpu = device == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    rng = torch.Generator().manual_seed(7181)
    start = (torch.randn(2112, generator=rng) * 0.02).to(device)
    tape = torch.randn(STEPS, 2112, generator=rng)
    tape[::3] *= 0.01
    tape[::17].zero_()
    tape = tape.to(device)
    expected, moments, clipped = reference(start, tape)
    snapshots = {
        k: {
            s: {
                "fp32": digest(expected[k][s]),
                "bf16": digest(expected[k][s].bfloat16()),
            }
            for s in SAMPLES
        }
        for k in (*LAW, "raw")
    }
    if (
        snapshots["linear"][1] != snapshots["uniform"][1]
        or snapshots["linear"][83]["bf16"] == snapshots["uniform"][83]["bf16"]
    ):
        raise AssertionError("Missing warmup control")
    peak = torch.cuda.max_memory_allocated() if gpu else 0
    with tempfile.TemporaryDirectory() as tmp:
        for law in LAW:
            cfg = RunConfig(
                Path(tmp) / law,
                seed=7181,
                total_steps=STEPS,
                warmup_steps=11,
                lr=1.0,
                min_lr_ratio=0.07,
                eval_every=1,
                ckpt_every=STEPS,
                torch_device_ema_floor=FLOOR,
                torch_device_ema_warmup=law,
                torch_strict_optimizer_resume=True,
                torch_cosine_at_step_end=True,
                save_trainable_only=True,
            )
            peak = max(peak, replay(cfg, start, tape, expected, moments))
    if Path(tmp).exists():
        raise AssertionError("Temporary directory remains")
    measured = timings(device)
    if gpu:
        peak = max(peak, torch.cuda.max_memory_allocated())
        if peak >= 2**30:
            raise AssertionError("Exceeded 1 GiB allocation")
    result = {
        "workload": "Synthetic AdamW and device EMA, step-by-step replay, isolated update timings",
        "steps": STEPS,
        "stop": CUT,
        "seed": 7181,
        "floor": FLOOR,
        "clipped": clipped,
        "snapshots": snapshots,
        "device": device,
        "hardware": torch.cuda.get_device_name() if gpu else platform.machine(),
        "cuda": torch.version.cuda,
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "exact": True,
        "temporary_removed": True,
        "peak_bytes": peak,
        "measurement": measured,
    }
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
