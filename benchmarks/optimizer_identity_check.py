"""Synthetic grouped-optimizer restart and checkpoint metadata costs."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import statistics
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from myron.backends.torch_cuda import runner
from myron.backends.torch_cuda.optimizer_identity import (
    optimizer_identity,
    verify_optimizer_state,
)
from myron.protocol import ParityReport, RunConfig

STEPS, CUT = 8, 3


class Synthetic:
    def __init__(self, device, change="none"):
        self.device = device
        self.change = change

    def resume_identity(self):
        return "synthetic-four-groups-1"

    def build_state(self, cfg):
        net = nn.ParameterDict(
            {
                f"layer_{k}": nn.Parameter(
                    torch.arange(12, dtype=torch.float32, device=self.device).reshape(
                        4, 3
                    )
                    * 0.01
                    + k * 0.02
                )
                for k in range(8)
            }
        )
        net["fixed"] = nn.Parameter(
            torch.ones(1, device=self.device), requires_grad=False
        )
        groups = []
        for i in range(4):
            names = list(net)[2 * i : 2 * i + 2]
            if self.change == "order" and i == 0:
                names.reverse()
            scale = (0.5 if self.change == "scale" else 0.25) if i < 2 else 1.0
            groups.append(
                {
                    "params": [net[k] for k in names],
                    "param_names": names,
                    "lr_mult": scale,
                    "weight_decay": 0.01 if i % 2 == 0 else 0.0,
                }
            )
        cls = torch.optim.Adam if self.change == "class" else torch.optim.AdamW
        opt = cls(
            groups,
            betas=(0.9, 0.95 if self.change == "beta" else 0.98),
            fused=self.device == "cuda",
            foreach=False,
        )
        return runner.TorchTrainState(net, opt)

    def parity_gate(self, state):
        if not all(torch.isfinite(p).all() for p in state.model.parameters()):
            raise AssertionError("Invalid synthetic initial parameters")
        return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

    def build_data(self, cfg):
        return list(range(1, STEPS + 1)), {}

    def forward_and_loss(self, state, batch):
        terms = [
            (p * (k + 1) - batch * 0.1).square().mean()
            for k, p in enumerate(state.model.parameters())
            if p.requires_grad
        ]
        return torch.stack(terms).sum(), {}


def identical(x, y):
    if type(x) is not type(y):
        raise AssertionError("Field type changed")
    if isinstance(x, dict):
        if x.keys() != y.keys():
            raise AssertionError("State keys changed")
        for k in x:
            identical(x[k], y[k])
    elif isinstance(x, (tuple, list)):
        for a, b in zip(x, y, strict=True):
            identical(a, b)
    elif isinstance(x, torch.Tensor):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    elif x != y:
        raise AssertionError("State fields changed")


def replay(device):
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        base = RunConfig(
            root / "full",
            seed=81191,
            total_steps=STEPS,
            lr=1e-4,
            warmup_steps=2,
            torch_strict_optimizer_resume=True,
            torch_device_ema_floor=0.02,
            torch_cosine_at_step_end=True,
            eval_every=0,
            ckpt_every=STEPS,
            save_trainable_only=True,
        )
        checkpoint = Path("ckpt/latest/trainer_state.pt")

        def load(path):
            return torch.load(path / checkpoint, weights_only=False, map_location="cpu")

        def run(path, stop=None, change="none"):
            cfg = replace(base, run_dir=path, stop_at_step=stop)
            result = runner.CudaEngineRunner(cfg).run(Synthetic(device, change))
            if result.completed_steps != (stop or STEPS):
                raise AssertionError("Wrong step count")

        full = root / "full"
        part = root / "partial"
        run(full)
        run(part, CUT)
        original = (part / checkpoint).read_bytes()
        rejected = []
        for change in ("order", "beta", "class", "scale", "saved_scale"):
            d = root / change
            shutil.copytree(part, d)
            if change == "saved_scale":
                saved = load(d)
                saved["optimizer"]["param_groups"][0]["lr_mult"] = 0.5
                torch.save(saved, d / checkpoint)
            prior = (d / checkpoint).read_bytes()
            with (
                patch.object(nn.Module, "load_state_dict", side_effect=AssertionError),
                patch.object(
                    torch.optim.Optimizer, "load_state_dict", side_effect=AssertionError
                ),
                patch.object(
                    runner.DeviceEmaTracker,
                    "load_state_dict",
                    side_effect=AssertionError,
                ),
            ):
                try:
                    run(d, change=change)
                except ValueError as exc:
                    if "Cannot resume" not in str(exc) and "optimizer" not in str(exc):
                        raise
                    rejected.append(change)
                else:
                    raise AssertionError(f"Accepted {change}")
            if prior != (d / checkpoint).read_bytes():
                raise AssertionError("Changed a rejected checkpoint")
        if original != (part / checkpoint).read_bytes():
            raise AssertionError("Changed the control checkpoint")
        run(part)
        control, resumed = load(full), load(part)
        for k in (
            "model",
            "optimizer",
            "ema",
            "torch_rng",
            "cuda_rng",
            "resume_identity",
            "step",
            "batches_consumed",
            "gate",
        ):
            identical(control[k], resumed[k])
        if (
            not resumed["is_partial"]
            or "fixed" in resumed["model"]
            or len(resumed["optimizer"]["state"]) != 8
        ):
            raise AssertionError("Incomplete calibration")
        if (full / "log.jsonl").read_bytes() != (part / "log.jsonl").read_bytes():
            raise AssertionError("Training log mismatch")
    if root.exists():
        raise AssertionError("Temporary checkpoint cleanup failed")
    return {
        "steps": STEPS,
        "stop": CUT,
        "negative_controls": rejected,
        "exact": True,
        "temporary_removed": True,
        "partial": True,
        "groups": 4,
    }


def costs(device):
    # Keep tensor contents on the training device. The check handles names, shapes and IDs.
    count, n = 655, 10
    model = nn.ParameterList(
        [nn.Parameter(torch.ones(8, 8, device=device)) for _ in range(count)]
    )
    opt = torch.optim.AdamW(
        [{"params": list(model)[i::4], "lr_mult": 0.25 * (i + 1)} for i in range(4)],
        lr=1e-4,
        fused=device == "cuda",
        foreach=False,
    )
    for param in model:
        param.grad = torch.ones_like(param)
    opt.step()
    opt.zero_grad(set_to_none=True)
    expected = optimizer_identity(model, opt)
    if len(opt.state) != count:
        raise AssertionError("Missing moments")

    def trial(strict):
        if device == "cuda":
            torch.cuda.synchronize()
            allocated = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        for _ in range(n):
            state = opt.state_dict()
            if strict:
                verify_optimizer_state(expected, model, opt, state)
        if device == "cuda":
            torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000 / n
        if device == "cuda" and torch.cuda.max_memory_allocated() != allocated:
            raise AssertionError(
                "Allocated additional device storage during metadata check"
            )
        return elapsed

    samples = {"pack": [], "pack_with_check": []}
    for i in range(5):
        for k in list(samples) if i % 2 == 0 else list(reversed(samples)):
            ms = trial(k == "pack_with_check")
            if i >= 2:
                samples[k].append(ms)
    if optimizer_identity(model, opt) != expected:
        raise AssertionError("Metadata changed")
    return {
        "groups": 4,
        "parameters": count,
        "shape": [8, 8],
        "iterations": n,
        "warmup_pairs": 2,
        "additional_device_bytes": 0 if device == "cuda" else None,
        "samples_ms": samples,
        "median_ms": {k: statistics.median(v) for k, v in samples.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    device = parser.parse_args().device
    torch.set_num_threads(1)
    gpu = device == "cuda"
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    result = {
        "workload": "Synthetic grouped AdamW restart and optimizer checkpoint metadata, excluding serialization and storage",
        "device": device,
        "hardware": torch.cuda.get_device_name() if gpu else platform.machine(),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "cuda": torch.version.cuda,
        "calibration": replay(device),
    }
    result["replay_peak_bytes"] = torch.cuda.max_memory_allocated() if gpu else None
    if gpu and result["replay_peak_bytes"] >= 2**30:
        raise AssertionError("Exceeded 1 GiB during replay")
    result["measurement"] = costs(device)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
