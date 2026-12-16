"""Check atomic failure, recovery and finite-gradient overhead with synthetic batches."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import statistics
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import torch
from torch import nn

from myron.backends.torch_cuda.dist import DistContext
from myron.backends.torch_cuda.finite_update import check_and_clip
from myron.backends.torch_cuda.runner import CudaEngineRunner, TorchTrainState
from myron.protocol import ParityReport, RunConfig

ROWS, WIDTH, REPEATS, PAIRS, WARMUP = 655, 2048, 16, 7, 2


class Workload:
    def __init__(self, device, fault=None):
        self.device = device
        self.fault = fault
        self.updates = 0

    def build_state(self, cfg):
        self.net = nn.Sequential(nn.Linear(8, 4), nn.Dropout(0.25), nn.Linear(4, 1)).to(
            self.device
        )
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr)

        def observe(*_):
            self.updates += 1

        self.opt.register_step_post_hook(observe)
        self.x = (
            torch.arange(32, dtype=torch.float32, device=self.device).reshape(4, 8) / 32
        )
        return TorchTrainState(self.net, self.opt)

    def resume_identity(self):
        return "synthetic-reduced-gradient-check"

    def build_data(self, cfg):
        return range(1, 7), {}

    def parity_gate(self, state):
        return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

    def forward_and_loss(self, state, batch):
        loss = (state.model(self.x).sum() - batch).square()
        if batch == 3:
            w = state.model[0].weight[0, 0]
            zero = w - w.detach()
            if self.fault == "derivative":
                loss = loss + zero.sqrt()
            if self.fault == "loss":
                loss = loss + float("inf")
            if self.fault == "norm":
                loss = loss + zero * 2e38
        return loss, {}


def compare(a, b):
    if isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            compare(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b, strict=True):
            compare(x, y)
    else:
        assert a == b


def checkpoint(cfg):
    return cfg.run_dir / "ckpt/latest/trainer_state.pt"


def log(cfg):
    return (cfg.run_dir / "log.jsonl").read_bytes()


def read(cfg):
    return torch.load(checkpoint(cfg), map_location="cpu", weights_only=False)


def recovery(folder, device, clip):
    cfg = RunConfig(
        folder / "guarded",
        total_steps=3,
        warmup_steps=1,
        grad_accum=2,
        lr=0.001,
        ckpt_every=1,
        seed=8126,
        eval_every=0,
        max_grad_norm=clip,
        torch_device_ema_floor=0.012,
        torch_device_ema_warmup="uniform",
        torch_strict_optimizer_resume=True,
        torch_preserve_module_modes=True,
        torch_require_finite_update=True,
    )
    reference = replace(
        cfg, run_dir=folder / "default", torch_require_finite_update=False
    )
    assert CudaEngineRunner(reference).run(Workload(device)).completed_steps == 3
    assert (
        CudaEngineRunner(replace(cfg, stop_at_step=1))
        .run(Workload(device))
        .completed_steps
        == 1
    )
    cold = read(cfg)
    assert cold["batches_consumed"] == 2 and cold["ema"]["num_updates"] == 1
    digest = hashlib.sha256(checkpoint(cfg).read_bytes()).digest()
    prior_log = log(cfg)
    blocked = []
    for fault in ("loss", "derivative", "norm"):
        task = Workload(device, fault)
        try:
            CudaEngineRunner(cfg).run(task)
        except FloatingPointError:
            blocked.append(fault)
        else:
            raise AssertionError("invalid update accepted")
        assert (
            task.updates == 0
            and digest == hashlib.sha256(checkpoint(cfg).read_bytes()).digest()
        )
        assert log(cfg) == prior_log
        compare(cold["model"], {k: v.cpu() for k, v in task.net.state_dict().items()})
        for i, group in task.opt.state_dict()["state"].items():
            compare(
                cold["optimizer"]["state"][i], {k: v.cpu() for k, v in group.items()}
            )
    assert CudaEngineRunner(cfg).run(Workload(device)).completed_steps == 3
    base, current = read(reference), read(cfg)
    assert base["resume_identity"] != current["resume_identity"]
    for name in (
        "model",
        "optimizer",
        "ema",
        "step",
        "batches_consumed",
        "torch_rng",
        "cuda_rng",
    ):
        compare(base[name], current[name])
    assert log(reference) == log(cfg)
    assert current["batches_consumed"] == 6 and current["ema"]["num_updates"] == 3
    return {
        "rejected": blocked,
        "prior_checkpoint_unchanged": True,
        "failed_updates": 0,
        "cursor": current["batches_consumed"],
        "resumed_from": 1,
        "steps": current["step"],
        "exact": True,
    }


def measure(device, clip):
    ctx = DistContext.detect_and_init()
    assert not ctx.is_distributed
    rng = torch.Generator().manual_seed(603)
    source = torch.randn(ROWS, WIDTH, generator=rng).to(device)
    grads = torch.empty_like(source)
    params = [nn.Parameter(row) for row in torch.zeros_like(source).unbind()]
    for p, g in zip(params, grads.unbind(), strict=True):
        p.grad = g
    names = ("default", "guarded")
    raw = {n: [] for n in names}
    peak = {n: 0 for n in names} if device == "cuda" else None
    expected = None
    for i in range(WARMUP + PAIRS):
        for name in names if i % 2 == 0 else names[::-1]:
            if device == "cuda":
                torch.cuda.synchronize()
                start_bytes = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter_ns()
            for _ in range(REPEATS):
                grads.copy_(source)
                if name == "guarded":
                    check_and_clip(params, 2.5, clip, ctx)
                elif clip > 0:
                    nn.utils.clip_grad_norm_(params, clip)
            if device == "cuda":
                torch.cuda.synchronize()
            ms = (time.perf_counter_ns() - start) / (1e6 * REPEATS)
            if i >= WARMUP:
                raw[name].append(ms)
                if peak is not None:
                    extra = torch.cuda.max_memory_allocated() - start_bytes
                    assert 0 <= extra < source.numel() * source.element_size()
                    peak[name] = max(peak[name], extra)
            if expected is None:
                expected = grads.clone()
            assert torch.equal(expected, grads)
    assert torch.equal(grads, source) == (clip == 0)
    if clip > 0:
        assert abs(float(grads.norm()) - clip) < 0.0001
    return {
        "scalars": source.numel(),
        "tensors": len(params),
        "warmup_pairs": WARMUP,
        "iterations": REPEATS,
        "includes_refill": True,
        "samples_ms": raw,
        "median_ms": {k: statistics.median(v) for k, v in raw.items()},
        "median_delta_ms": statistics.median(
            y - x for x, y in zip(raw["default"], raw["guarded"], strict=True)
        ),
        "peak_extra_bytes": peak,
        "identical_gradients": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    device = parser.parse_args().device
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    torch.set_num_threads(1)
    assert not DistContext.detect_and_init().is_distributed
    hardware = platform.machine()
    if device == "cuda":
        hardware = torch.cuda.get_device_name()
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    out = {
        "device": device,
        "hardware": hardware,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda if device == "cuda" else None,
        "results": {},
    }
    with tempfile.TemporaryDirectory(prefix="finite-step-") as temp:
        for name, clip in (("clipped", 1.0), ("unclipped", 0.0)):
            status = recovery(Path(temp) / name, device, clip)
            gc.collect()
            out["results"][name] = {
                "recovery": status,
                "limit": clip,
                "measurement": measure(device, clip),
            }
    assert not Path(temp).exists()
    out["temporary_removed"] = True
    print(json.dumps(out, allow_nan=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
