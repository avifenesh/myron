"""Measure a synthetic two-branch BF16 block against explicit FP32 AdamW copies."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import statistics
import time
from typing import Any

import torch
from torch import Tensor, nn

from myron.backends.torch_cuda.master_weights import Fp32Master


class JointBlock(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Linear(2 * width, width),
            nn.LayerNorm(width),
        )
        self.frozen = nn.Linear(width, 128, bias=False).requires_grad_(False)

    def forward(self, a: Tensor, b: Tensor) -> Tensor:
        x = self.frozen(self.layer(a)).float()
        y = self.frozen(self.layer(b)).float()
        return x.square().mean() + 0.075 * y.square().mean()


def fingerprint(ts: list[Tensor]) -> str:
    dig = hashlib.sha256()
    for x in ts:
        dig.update(str((tuple(x.shape), x.dtype)).encode("ascii"))
        dig.update(
            x.detach()
            .contiguous()
            .reshape(-1)
            .view(torch.uint8)
            .cpu()
            .numpy()
            .tobytes()
        )
    return dig.hexdigest()


def one(device: str, path: str, *, measure: bool) -> dict[str, Any]:
    # Return scalars and digests only so each side runs without the other's weights.
    cuda = device == "cuda"
    gc.collect()
    if cuda:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        idle = torch.cuda.memory_allocated()
    else:
        idle = 0
    width = 1280 if cuda else 64
    rows = (768, 1024) if cuda else (12, 16)
    torch.manual_seed(151621)
    raw = JointBlock(width).to(device=device, dtype=torch.bfloat16)
    feed = tuple(
        torch.randn(n, width, device=device, dtype=torch.bfloat16) for n in rows
    )
    params = [p for p in raw.parameters() if p.requires_grad]
    wrapped = path == "myron"
    if wrapped:
        model = Fp32Master(raw)
        masters = [v for v in model.parameters() if v.requires_grad]
    else:
        model = raw
        masters = [nn.Parameter(p.detach().float()) for p in params]
    start = [v.detach().cpu().clone() for v in masters]
    rate = 1.1e-6
    opt = torch.optim.AdamW(
        masters, lr=rate, betas=(0.9, 0.98), eps=1.0e-8, weight_decay=0.01, fused=cuda
    )

    def step() -> tuple[Tensor, Tensor]:
        opt.zero_grad(set_to_none=True)
        loss = model(*feed)
        loss.backward()
        if not wrapped:
            for src, dst in zip(params, masters, strict=True):
                dst.grad = src.grad.float()
                src.grad = None
        size = nn.utils.clip_grad_norm_(
            masters, 1.0, error_if_nonfinite=True, foreach=True
        )
        opt.step()
        if not wrapped:
            with torch.no_grad():
                torch._foreach_copy_(params, masters)
        return loss.detach(), size.detach()

    def record(loss: Tensor, size: Tensor) -> dict[str, Any]:
        with torch.no_grad():
            assert torch.isfinite(loss) and torch.isfinite(size)
            assert all(
                x.dtype == torch.float32 and x.grad.dtype == torch.float32
                for x in masters
            )
            assert all(p.grad is None for p in raw.frozen.parameters())
            assert all(torch.isfinite(v).all() for v in masters)
            avg = [opt.state[p]["exp_avg"] for p in masters]
            var = [opt.state[p]["exp_avg_sq"] for p in masters]
            steps = [opt.state[p]["step"] for p in masters]
            assert all(
                s.dtype == torch.float32 and torch.isfinite(s).all() for s in avg + var
            )
            if wrapped:
                weights = list(model.compute_state_dict(trainable_only=True).values())
            else:
                weights = [v.detach().cpu() for v in params]
            assert all(v.dtype == torch.bfloat16 for v in weights)
            changed = sum(
                int((v.cpu() != src).sum())
                for v, src in zip(masters, start, strict=True)
            )
            visible = sum(
                int((v != src.bfloat16()).sum())
                for v, src in zip(weights, start, strict=True)
            )
            assert changed > 0 and visible > 0
            return {
                "loss": float(loss),
                "norm": float(size),
                "master": fingerprint(masters),
                "gradient": fingerprint([x.grad for x in masters]),
                "state": fingerprint(avg + var + steps),
                "compute": fingerprint(weights),
                "master_changed": changed,
                "export_changed": visible,
            }

    trace = []
    for _ in range(8):
        loss, norm = step()
        if not measure:
            trace.append(record(loss, norm))
    if not measure:
        return {
            "trace": trace,
            "shape": {
                "width": width,
                "rows": rows,
                "trainable": sum(p.numel() for p in masters),
            },
        }
    if cuda:
        torch.cuda.synchronize()
        warm_peak = torch.cuda.max_memory_allocated()
        baseline = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    else:
        warm_peak = baseline = 0
    t0 = time.perf_counter()
    loss, norm = step()
    if cuda:
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() if cuda else 0
    assert peak < 4 * 1024**3 and warm_peak < 4 * 1024**3 and peak >= baseline >= idle
    return {
        "seconds": elapsed,
        "peak_bytes": peak,
        "warm_peak_bytes": warm_peak,
        "idle_bytes": idle,
        "baseline_bytes": baseline,
        "increment_bytes": peak - baseline,
        "signature": record(loss, norm),
    }


def benchmark(device: str) -> dict[str, Any]:
    cuda = device == "cuda"
    if cuda:
        assert torch.cuda.is_available() and torch.cuda.device_count() == 1
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    sides = ["explicit", "myron"]
    ref = one(device, sides[0], measure=False)
    candidate = one(device, sides[1], measure=False)
    if ref != candidate:
        raise RuntimeError(
            "FP32 masters, moments, gradients or BF16 exports differ from explicit copies"
        )
    profile: dict[str, list[dict[str, Any]]] = {name: [] for name in sides}
    final = None
    for j in range(3):
        for name in sides[:: 1 - 2 * (j % 2)]:
            item = one(device, name, measure=True)
            this = item.pop("signature")
            if final is None:
                final = this
            if final != this:
                raise RuntimeError("different end state on warmed replay")
            profile[name].append(item)
    return {
        "device": device,
        "workload": "synthetic BF16 shared projections with FP32 AdamW",
        "hardware": torch.cuda.get_device_name() if cuda else platform.machine(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda if cuda else None,
        "rate": 1.1e-6,
        "seed": 151621,
        "clip": 1.0,
        "betas": [0.9, 0.98],
        "fused": cuda,
        "equal": True,
        "shape": ref["shape"],
        "trace": ref["trace"],
        "step9": final,
        "measurements": {
            k: {
                "median_s": statistics.median(r["seconds"] for r in v),
                "peak_bytes": max(r["peak_bytes"] for r in v),
                "max_increment_bytes": max(r["increment_bytes"] for r in v),
                "trials": v,
            }
            for k, v in profile.items()
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    print(
        json.dumps(
            benchmark(parser.parse_args().device),
            sort_keys=True,
            allow_nan=False,
            indent=2,
        )
    )
