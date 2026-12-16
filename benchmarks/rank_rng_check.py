"""Verify unequal-length rank restarts and measure generator-only checkpoint costs.

Run in a single Python process. CPU creates two Gloo workers. CUDA uses one GPU.
Use CUDA_VISIBLE_DEVICES="" when running the CPU benchmark on a CUDA machine.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import platform
import random
import statistics
import tempfile
import time
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch import nn

from myron.backends.torch_cuda import rank_rng, runner
from myron.backends.torch_cuda.dist import DistContext
from myron.protocol import ParityReport, RunConfig


class Variable:
    def __init__(self, device):
        self.device = device
        self.rows = []

    def resume_identity(self):
        return "fixed-12-variable-3-11-v1"

    def parity_gate(self, state):
        return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

    def build_state(self, cfg):
        self.net = nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.25), nn.Linear(8, 2)).to(
            self.device
        )
        params = list(self.net.parameters())
        opt = torch.optim.AdamW(
            [
                {"params": params[:2], "lr_mult": 0.5},
                {"params": params[2:], "lr_mult": 1.0},
            ],
            lr=cfg.lr,
            betas=(0.9, 0.98),
        )
        return runner.TorchTrainState(self.net, opt)

    def build_data(self, cfg):
        return list(range(12)), {}

    def forward_and_loss(self, state, batch):
        n = 11 if batch % 2 else 3
        sig = fingerprint(self.device)
        x = torch.randn(n, 4, generator=torch.Generator().manual_seed(1000 + batch))
        mask = torch.tensor([random.random() for _ in range(n)])
        mask = mask + torch.from_numpy(np.random.random(n)).float() + torch.rand(n)
        x = (x * (0.5 + mask[:, None] / 3)).to(self.device)
        loss = (self.net(x) - batch / 11).square().mean()
        self.rows.append((batch, n, sig, loss.item()))
        return loss, {}


def fingerprint(device):
    packet = json.dumps(
        rank_rng._capture(device), sort_keys=True, allow_nan=False
    ).encode()
    return hashlib.sha256(packet).hexdigest()


def equal(a, b):
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def replay(root, ctx):
    cfg = RunConfig(
        root / "reference",
        total_steps=6,
        grad_accum=1,
        warmup_steps=1,
        seed=10391,
        lr=0.002,
        max_grad_norm=1.0,
        ckpt_every=2,
        eval_every=0,
        torch_device_ema_floor=0.012,
        torch_device_ema_warmup="uniform",
        torch_strict_optimizer_resume=True,
        torch_preserve_module_modes=True,
        torch_require_finite_update=True,
    )

    def execute(c, steps):
        task = Variable(ctx.device)
        receipt = runner.CudaEngineRunner(c).run(task)
        assert receipt.completed_steps == steps
        ctx.barrier()
        data = torch.load(
            c.run_dir / "ckpt/latest/trainer_state.pt",
            map_location="cpu",
            weights_only=False,
        )
        assert (
            data["step"]
            == data["batches_consumed"]
            == data["ema"]["num_updates"]
            == steps
        )
        assert all(torch.isfinite(v).all() for v in data["model"].values())
        return data, task.rows, fingerprint(ctx.device)

    ref, trajectory, final = execute(cfg, 6)
    enabled = replace(cfg, run_dir=root / "whole", torch_rank_rng=True)
    full, full_rows, full_rng = execute(enabled, 6)
    split = replace(enabled, run_dir=root / "split")
    first, prefix, interrupted = execute(replace(split, stop_at_step=2), 2)
    last, suffix, last_rng = execute(split, 6)
    assert [r[0] for r in trajectory] == [
        ctx.rank + i * ctx.world_size for i in range(6)
    ]
    assert (
        ref["resume_identity"]
        != full["resume_identity"]
        == first["resume_identity"]
        == last["resume_identity"]
    )
    assert all(
        equal(ref[k], full[k]) and equal(ref[k], last[k])
        for k in ("model", "optimizer", "ema", "step", "batches_consumed", "gate")
    )
    assert "rank_rng" not in ref and full["rank_rng"] == last["rank_rng"]
    assert (
        trajectory == full_rows == prefix + suffix and interrupted == trajectory[2][2]
    )
    assert final == full_rng == last_rng
    logs = [(c.run_dir / "log.jsonl").read_bytes() for c in (cfg, enabled, split)]
    assert logs[0] == logs[1] == logs[2] and len(logs[0].splitlines()) == 6
    return {
        "rank": ctx.rank,
        "frames": [r[1] for r in trajectory],
        "steps": 6,
        "split_after": 2,
        "reference_trajectory_equal": True,
        "resumed_trajectory_equal": True,
        "reference_and_resumed_log_equal": True,
        "cursor_equal": True,
        "worker_rng_equal": True,
        "state_equal": ["model", "optimizer", "ema", "gate"],
        "scalars": sum(t.numel() for t in ref["model"].values()),
    }


def measure(ctx):
    # Time the publishing rank. Peers only participate in the collective snapshot.
    # Restore includes local validation, excludes path I/O and rank agreement.
    rng = rank_rng.RankRng(ctx, "a" * 64)

    def shared():
        if ctx.is_main:
            return {
                "py_rng": random.getstate(),
                "np_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all()
                if ctx.device.type == "cuda"
                else None,
            }

    def gathered():
        return {"rank_rng": rng.collect(6, 6)}

    base = shared()
    bundle = gathered()
    payload = {
        "step": 6,
        "batches_consumed": 6,
        "resume_identity": rng.signature,
        **bundle,
    }

    def restore_base():
        if ctx.is_main:
            random.setstate(base["py_rng"])
            np.random.set_state(base["np_rng"])
            torch.set_rng_state(base["torch_rng"])
            if base["cuda_rng"] is not None:
                torch.cuda.set_rng_state_all(base["cuda_rng"])

    def restore_all():
        _, rng.pending = rng._inspect(payload)
        rng.restore()

    def sync():
        if ctx.device.type == "cuda":
            torch.cuda.synchronize(ctx.device)

    def size(data):
        buf = io.BytesIO()
        torch.save(data, buf)
        return buf.tell()

    start_state = fingerprint(ctx.device)
    report = {
        "warmup_pairs": 2,
        "iterations": 8,
        "capture_includes_collective": ctx.is_distributed,
        "restore_includes_rank_agreement": False,
        "includes_model_or_io": False,
    }
    if ctx.is_main:
        report["serialized_bytes"] = {"default": size(base), "rank_rng": size(bundle)}
    for name, functions in (
        ("capture", [shared, gathered]),
        ("local_restore", [restore_base, restore_all]),
    ):
        samples = {"default": [], "rank_rng": []}
        for j in range(-2, 7):
            for i in (1, 0) if j % 2 else (0, 1):
                sync()
                ctx.barrier()
                fn = functions[i]
                start = time.perf_counter()
                for _ in range(8):
                    fn()
                sync()
                duration = (time.perf_counter() - start) * 125
                if j >= 0:
                    samples[("default", "rank_rng")[i]].append(duration)
        report[name] = {
            "samples_ms": samples,
            "median_ms": {k: statistics.median(v) for k, v in samples.items()},
            "paired_delta_ms": statistics.median(
                b - a
                for a, b in zip(samples["default"], samples["rank_rng"], strict=True)
            ),
        }
    assert fingerprint(ctx.device) == start_state
    return report


def worker(rank, root, device):
    torch.set_num_threads(1)
    if device == "cpu":
        dist.init_process_group(
            "gloo",
            init_method=(root / "store").as_uri(),
            rank=rank,
            world_size=2,
            timeout=timedelta(seconds=60),
        )
    else:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    try:
        ctx = DistContext.detect_and_init()
        assert ctx.device.type == device and ctx.rank == rank
        result = replay(root, ctx)
        timing = measure(ctx)
        (root / f"worker-{rank}").write_text(json.dumps(result, allow_nan=False))
        if ctx.is_main:
            (root / "metrics").write_text(json.dumps(timing, allow_nan=False))
        ctx.barrier()
    finally:
        if device == "cpu":
            dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    device = parser.parse_args().device
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    assert not DistContext.detect_and_init().is_distributed
    workers = 2 if device == "cpu" else 1
    with tempfile.TemporaryDirectory(prefix="rank-rng-") as tmp:
        root = Path(tmp).resolve()
        if device == "cpu":
            if torch.cuda.is_available():
                raise RuntimeError("Hide CUDA devices before the CPU benchmark")
            torch.multiprocessing.spawn(
                worker, args=(root, device), nprocs=workers, join=True
            )
        else:
            assert torch.cuda.device_count() == 1
            worker(0, root, device)
        result = {
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "device": device,
            "hardware": torch.cuda.get_device_name()
            if device == "cuda"
            else platform.machine(),
            "cuda": torch.version.cuda if device == "cuda" else None,
            "world_size": workers,
            "checks": [
                json.loads((root / f"worker-{i}").read_text()) for i in range(workers)
            ],
            "publishing_rank": json.loads((root / "metrics").read_text()),
        }
    assert not root.exists()
    print(json.dumps(result, sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
