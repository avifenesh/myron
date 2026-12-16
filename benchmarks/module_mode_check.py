"""Synthetic training-mode parity, restart and evaluation overhead on CPU or CUDA."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import statistics
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn

from myron.backends.torch_cuda.module_modes import ModuleModes
from myron.backends.torch_cuda.runner import (
    CudaEngineRunner,
    TorchTrainState,
    cosine_lr,
)
from myron.protocol import ParityReport, RunConfig, SliceMetric

DEPTH = 24
WIDTH = 8
STEPS = 4
SEED = 3307


class Model(nn.Module):
    def __init__(self, active):
        super().__init__()
        self.encoder = nn.ModuleList(
            nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.Dropout(0.1))
            for _ in range(DEPTH)
        )
        self.head = nn.Linear(WIDTH, 2)
        self.active = active
        self.configure()

    def configure(self):
        self.train()
        if self.active < DEPTH:
            self.encoder.eval()
        for i, block in enumerate(self.encoder):
            enabled = i >= DEPTH - self.active
            block.requires_grad_(enabled)
            if enabled:
                block.train()

    def forward(self, x):
        for layer in self.encoder:
            x = x + 0.1 * torch.tanh(layer(x))
        return self.head(x)


def inputs(device):
    return torch.arange(8 * WIDTH, device=device).float().reshape(8, WIDTH) / 32


def build(device, active):
    net = Model(active).to(device)
    opt = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad],
        lr=0.002,
        betas=(0.9, 0.98),
        weight_decay=0.01,
        foreach=False,
    )
    return TorchTrainState(net, opt)


def flags(model):
    return tuple(m.training for m in model.modules())


class Workload:
    def __init__(self, device, active):
        self.device = device
        self.active = active
        self.steps = []
        self.losses = []

    def build_state(self, cfg):
        self.state = build(self.device, self.active)
        self.original = flags(self.state.model)
        self.x = inputs(self.device)
        return self.state

    def parity_gate(self, state):
        return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

    def build_data(self, cfg):
        return range(1, STEPS + 1), {"primary": [0]}

    def forward_and_loss(self, state, batch):
        self.steps.append(flags(state.model))
        loss = (state.model(self.x) - batch).square().mean()
        self.losses.append(loss.detach().item())
        return loss, {}

    def evaluate_slice(self, state, name, batches):
        assert not any(flags(state.model))
        return SliceMetric(-state.model(self.x).square().mean().item(), 1)


def reference(device, active, cfg):
    torch.manual_seed(cfg.seed)
    state = build(device, active)
    net, opt = state.model, state.optimizer
    trainable = [p for p in net.parameters() if p.requires_grad]
    x = inputs(device)
    losses = []
    for step in range(STEPS):
        opt.param_groups[0]["lr"] = cosine_lr(step, cfg)
        opt.zero_grad(set_to_none=True)
        loss = (net(x) - (step + 1)).square().mean()
        losses.append(loss.detach().item())
        loss.backward()
        nn.utils.clip_grad_norm_(trainable, cfg.max_grad_norm)
        opt.step()
    return net, losses


def read(cfg):
    path = cfg.run_dir / "ckpt/latest/trainer_state.pt"
    return torch.load(path, map_location="cpu", weights_only=False)


def compare(a, b):
    assert type(a) is type(b)
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            compare(a[k], b[k])
    elif isinstance(a, (tuple, list)):
        for x, y in zip(a, b, strict=True):
            compare(x, y)
    elif torch.is_tensor(a):
        assert a.dtype == b.dtype and torch.equal(a, b)
    else:
        assert a == b


def calibrate(root, device, active):
    cfg = RunConfig(
        root / "full",
        total_steps=STEPS,
        seed=SEED,
        lr=0.002,
        eval_every=2,
        ckpt_every=STEPS,
        warmup_steps=1,
        torch_preserve_module_modes=True,
        torch_strict_optimizer_resume=True,
        torch_device_ema_floor=0.02,
        torch_device_ema_warmup="uniform",
    )
    target, losses = reference(device, active, cfg)
    whole = Workload(device, active)
    receipt = CudaEngineRunner(cfg).run(whole)
    assert receipt.completed_steps == STEPS
    assert whole.steps == [flags(target)] * STEPS and whole.losses == losses
    assert flags(whole.state.model) == flags(target)
    compare(target.state_dict(), whole.state.model.state_dict())

    split = replace(cfg, run_dir=root / "split")
    first, last = Workload(device, active), Workload(device, active)
    CudaEngineRunner(replace(split, stop_at_step=2)).run(first)
    assert read(split)["step"] == 2
    CudaEngineRunner(split).run(last)
    assert first.steps + last.steps == whole.steps
    assert first.losses + last.losses == losses
    a, b = read(cfg), read(split)
    for key in (
        "model",
        "optimizer",
        "ema",
        "step",
        "batches_consumed",
        "resume_identity",
        "torch_rng",
        "cuda_rng",
    ):
        compare(a[key], b[key])
    assert (cfg.run_dir / "log.jsonl").read_bytes() == (
        split.run_dir / "log.jsonl"
    ).read_bytes()

    previous = Workload(device, active)
    CudaEngineRunner(
        replace(cfg, run_dir=root / "default", torch_preserve_module_modes=False)
    ).run(previous)
    assert all(all(v) for v in previous.steps)
    earlier = read(replace(cfg, run_dir=root / "default"))["model"]
    changed = sum((a["model"][k] != earlier[k]).count_nonzero().item() for k in earlier)
    assert (changed == 0) == (active == DEPTH)
    return {
        "active": active,
        "exact": True,
        "restart_step": 2,
        "steps": STEPS,
        "trainable": sum(p.numel() for p in target.parameters() if p.requires_grad),
        "different_from_default": changed,
    }


def measure(device):
    torch.manual_seed(SEED)
    net = Model(8).to(device)
    x = inputs(device)
    policy = ModuleModes(net)
    use_cuda = device == "cuda"

    def sync():
        if use_cuda:
            torch.cuda.synchronize()

    @torch.no_grad()
    def explicit():
        net.eval()
        try:
            return net(x)
        finally:
            net.train()
            net.encoder.eval()
            for i in range(DEPTH - net.active, DEPTH):
                net.encoder[i].train()

    @torch.no_grad()
    def preserved():
        with policy.preserved(net):
            net.eval()
            return net(x)

    calls = {"explicit": explicit, "preserved": preserved}
    times = {k: [] for k in calls}
    peaks = {k: [] for k in calls}
    repeats = 8
    reference_result = explicit()
    policy.verify(net)
    assert torch.equal(reference_result, preserved())
    policy.verify(net)
    for pair in range(4):
        for key in reversed(calls) if pair % 2 else calls:
            sync()
            if use_cuda:
                torch.cuda.reset_peak_memory_stats()
                before = torch.cuda.memory_allocated()
            start = time.perf_counter()
            for _ in range(repeats):
                calls[key]()
            sync()
            elapsed = (time.perf_counter() - start) * 1e3 / repeats
            if pair:
                times[key].append(elapsed)
                if use_cuda:
                    peaks[key].append(torch.cuda.max_memory_allocated() - before)
            policy.verify(net)
    return {
        "active": 8,
        "depth": DEPTH,
        "width": WIDTH,
        "batch": x.shape[0],
        "iterations": repeats,
        "warmup_pairs": 1,
        "samples_ms": times,
        "median_ms": {k: statistics.median(v) for k, v in times.items()},
        "peak_extra_bytes": {k: max(v) if v else None for k, v in peaks.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    device = parser.parse_args().device
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with tempfile.TemporaryDirectory() as directory:
        result = [calibrate(Path(directory) / str(n), device, n) for n in (0, 8, DEPTH)]
    assert not Path(directory).exists()
    gc.collect()
    peak = torch.cuda.max_memory_allocated() if device == "cuda" else None
    report = {
        "device": device,
        "torch": str(torch.__version__),
        "hardware": torch.cuda.get_device_name()
        if device == "cuda"
        else platform.machine(),
        "cuda": torch.version.cuda if device == "cuda" else None,
        "calibration": result,
        "temporary_removed": True,
        "calibration_peak_bytes": peak,
        "measurement": measure(device),
    }
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
