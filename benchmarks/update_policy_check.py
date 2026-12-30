"""Exact optimizer replay and isolated EMA costs on artificial dense parameters."""

from __future__ import annotations

import argparse
import gc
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
from myron.weight_ops.ema_swa import CpuEmaTracker, DeviceEmaTracker

TOTAL = 160
STOP = 73
PEAK = 1.1e-6
FLOOR = 0.014
SEED = 151621


def _hash(tensors):
    digest = hashlib.sha256()
    for t in tensors:
        digest.update(t.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def _optimizer(p):
    return torch.optim.AdamW(
        [p], lr=PEAK, betas=(0.9, 0.98), weight_decay=0.01, fused=p.is_cuda
    )


class _Tape:
    def __init__(self, start, gradients):
        self.start = start
        self.gradients = gradients
        self.observed = []
        self.checks = []

    def build_state(self, cfg):
        model = nn.Module()
        model.theta = nn.Parameter(self.start.clone())
        return TorchTrainState(model, _optimizer(model.theta))

    def parity_gate(self, state):
        ok = torch.equal(state.model.theta, self.start)
        return ParityReport(ok, 0.0, 0.0, float(ok), 0.0)

    def build_data(self, cfg):
        return range(len(self.gradients)), {"primary": [0]}

    def resume_identity(self):
        return _hash([self.start, self.gradients])

    def forward_and_loss(self, state, batch):
        p = state.model.theta
        self.observed.append(p.detach().clone())
        return (p * self.gradients[batch]).sum(), {}

    def evaluate_slice(self, state, name, batches):
        p = state.model.theta
        self.checks.append(p.detach().clone())
        return SliceMetric(float(not torch.equal(p, self.start)), 1)


def _reference(start, tape):
    p = nn.Parameter(start.clone())
    optimizer = _optimizer(p)
    ema = p.detach().clone()
    rates = []
    raw, shadows = [], []
    clipped = 0
    for i, gradient in enumerate(tape, 1):
        p.grad = gradient.clone()
        norm = torch.nn.utils.clip_grad_norm_(
            [p], 1.0, error_if_nonfinite=True, foreach=True
        )
        clipped += int(norm.item() > 1.0)
        factor = min(1.0, i / 7) * (
            0.15 + 0.425 * (1.0 + math.cos(math.pi * max(0, i - 7) / (TOTAL - 7)))
        )
        lr = factor * PEAK
        optimizer.param_groups[0]["lr"] = lr
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            torch._foreach_lerp_([ema], [p], max(FLOOR, 2.0 / (1 + i)))
        rates.append(lr)
        raw.append(p.detach().clone())
        shadows.append(ema.clone())
    assert 0 < clipped < TOTAL
    return rates, raw, shadows, optimizer.state_dict()["state"][0], clipped


def _load(root):
    return torch.load(
        root / "ckpt/latest/trainer_state.pt", map_location="cpu", weights_only=False
    )


def verify(device):
    rng = torch.Generator().manual_seed(SEED)
    start = (torch.randn(2112, generator=rng) * 0.02).bfloat16().float().to(device)
    tape = torch.randn(TOTAL, 2112, generator=rng)
    tape[::3] *= 0.01
    tape[::31].zero_()
    tape = tape.bfloat16().float().to(device)
    rates, raw, shadows, moments, clipped = _reference(start, tape)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp).resolve()
        template = RunConfig(
            root / "single",
            total_steps=TOTAL,
            lr=PEAK,
            warmup_steps=7,
            min_lr_ratio=0.15,
            weight_decay=0.01,
            eval_every=TOTAL,
            ckpt_every=TOTAL,
            seed=SEED,
            torch_cosine_at_step_end=True,
            torch_device_ema_floor=FLOOR,
        )
        results = []
        for name in ("single", "resumed"):
            cfg = replace(template, run_dir=root / name)
            all_states = []
            if name == "resumed":
                first = _Tape(start, tape)
                assert (
                    CudaEngineRunner(replace(cfg, stop_at_step=STOP))
                    .run(first)
                    .completed_steps
                    == STOP
                )
                cut = _load(cfg.run_dir)
                assert cut["step"] == cut["ema"]["num_updates"] == STOP
                assert torch.equal(cut["model"]["theta"], raw[STOP - 1].cpu())
                assert torch.equal(
                    cut["ema"]["shadow"]["theta"], shadows[STOP - 1].cpu()
                )
                all_states.extend(first.observed)
            task = _Tape(start, tape)
            result = CudaEngineRunner(cfg).run(task)
            assert (
                result.completed_steps == result.best_step == TOTAL
                and not result.stopped_by_deadline
            )
            all_states.extend(task.observed)
            assert torch.equal(torch.stack(all_states), torch.stack([start, *raw[:-1]]))
            assert torch.equal(task.checks[-1], shadows[-1])
            saved = _load(cfg.run_dir)
            assert (
                saved["step"]
                == saved["batches_consumed"]
                == saved["ema"]["num_updates"]
                == TOTAL
            )
            assert torch.equal(saved["model"]["theta"], raw[-1].cpu())
            assert torch.equal(saved["ema"]["shadow"]["theta"], shadows[-1].cpu())
            for k, t in moments.items():
                assert torch.equal(t.cpu(), saved["optimizer"]["state"][0][k])
            # Validation scored the average, so both exports hold it.
            for folder in ("best", "best_raw"):
                weights = torch.load(
                    cfg.run_dir / folder / "weights.pt",
                    weights_only=True,
                    map_location="cpu",
                )
                assert torch.equal(weights["theta"], shadows[-1].cpu())
            history = [
                json.loads(row)
                for row in (cfg.run_dir / "log.jsonl").read_bytes().splitlines()
            ]
            assert rates == [r["lr"] for r in history if r["event"] == "step"]
            results.append((saved["resume_identity"], saved["gate"], history))
        assert results[0] == results[1]
    assert not Path(temp).exists()
    assert torch.isfinite(raw[-1]).all() and torch.isfinite(shadows[-1]).all()
    assert not torch.equal(raw[-1], shadows[-1]) and not torch.equal(start, raw[-1])
    return {
        "steps": TOTAL,
        "stop": STOP,
        "clipped": clipped,
        "zero": int((tape.abs().sum(1) == 0).sum().item()),
        "params": start.numel(),
        "raw": _hash(raw),
        "averages": _hash(shadows),
        "moments": _hash(moments.values()),
        "first_lr": rates[0],
        "last_lr": rates[-1],
        "rate": PEAK,
        "floor": FLOOR,
        "exact": True,
        "resume": True,
        "temporary_removed": True,
    }


def _allocated(device):
    return torch.cuda.memory_allocated() if device == "cuda" else 0


@torch.no_grad()
def _trial(models, kind, device):
    _sync(device)
    before = _allocated(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    if kind == "device":
        tracker = DeviceEmaTracker(models[0], update_floor=FLOOR)
        shadow = list(tracker.shadow.values())
    elif kind == "host":
        tracker = CpuEmaTracker(models[0], decay=1.0 - FLOOR)
        shadow = list(tracker.shadow.values())
    else:
        tracker = None
        shadow = [p.detach().clone() for p in models[0].parameters()]
    _sync(device)
    init_s = time.perf_counter() - begin
    after_init = _allocated(device)
    # The explicit implementation also keeps direct references to both parameter lists.
    weights = [list(m.parameters()) for m in models]
    for i in range(1, 17):
        if i == 5:
            _sync(device)
            begin = time.perf_counter()
        if tracker is None:
            torch._foreach_lerp_(shadow, weights[i % 2], max(FLOOR, 2.0 / (1 + i)))
        else:
            tracker.update(models[i % 2])
    _sync(device)
    step_s = (time.perf_counter() - begin) / 12
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else 0
    assert peak < 2 * 1024**3
    assert all(torch.isfinite(t).all() for t in shadow)
    return {
        "init_s": init_s,
        "step_s": step_s,
        "base": before,
        "resident": after_init - before,
        "peak": peak,
        "shadow_bytes": sum(t.numel() * t.element_size() for t in shadow),
        "fingerprint": _hash(shadow),
    }


def measurements(device):
    width = 1280 if device == "cuda" else 64
    torch.manual_seed(SEED)
    models = [
        nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.Linear(2 * width, width),
            nn.LayerNorm(width),
        ).to(device)
        for _ in range(2)
    ]
    params = sum(t.numel() for t in models[0].parameters())
    assert params == 4 * width * width + 5 * width
    methods = ("explicit", "device", "host")
    trials = {name: [] for name in methods}
    prior = _hash([t for model in models for t in model.parameters()])
    for index in range(3):
        for name in methods[index:] + methods[:index]:
            gc.collect()
            _sync(device)
            before = _allocated(device)
            rec = _trial(models, name, device)
            _sync(device)
            assert _allocated(device) == before
            assert rec["step_s"] > 0 and rec["shadow_bytes"] == 4 * params
            if device == "cuda":
                assert rec["resident"] == (0 if name == "host" else 4 * params)
            trials[name].append(rec)
    assert prior == _hash([t for model in models for t in model.parameters()])
    hashes = {k: {t["fingerprint"] for t in v} for k, v in trials.items()}
    assert all(len(values) == 1 for values in hashes.values())
    assert hashes["explicit"] == hashes["device"] != hashes["host"]
    return {
        "width": width,
        "params": params,
        "steps": 12,
        "warmup": 4,
        "exact": True,
        "source": prior,
        "methods": {
            k: {"median_s": statistics.median(t["step_s"] for t in v), "trials": v}
            for k, v in trials.items()
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    device = parser.parse_args().device
    if not __debug__ or torch.cuda.is_available() != (device == "cuda"):
        raise RuntimeError(
            "Run with assertions enabled and only the requested device visible"
        )
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        assert torch.cuda.device_count() == 1
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.cuda.reset_peak_memory_stats()
    parity = verify(device)
    check_peak = torch.cuda.max_memory_allocated() if device == "cuda" else 0
    assert check_peak < 2 * 1024**3
    _sync(device)
    perf = measurements(device)
    print(
        json.dumps(
            {
                "device": device,
                "hardware": torch.cuda.get_device_name()
                if device == "cuda"
                else platform.machine(),
                "torch": str(torch.__version__),
                "cuda": torch.version.cuda,
                "seed": SEED,
                "calibration": parity,
                "runner_peak": check_peak,
                "measurement": perf,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
