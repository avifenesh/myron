"""Regression test for DistContext collectives on non-contiguous transposed parameters (e.g. T5/ByT5)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

import myron.backends.torch_cuda.dist as dist_module
from myron.backends.torch_cuda.dist import DistContext


def _worker_noncontiguous(rank: int, world_size: int, init_file: str, out_file: str) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
    )
    try:
        ctx = DistContext.detect_and_init()
        # Gloo accepts non-contiguous tensors; NCCL raises. Enforce the NCCL rule here.
        original = dist_module.dist.broadcast

        def nccl_like_broadcast(tensor, *args, **kwargs):
            if not tensor.is_contiguous():
                raise ValueError("Tensors must be contiguous")
            return original(tensor, *args, **kwargs)

        dist_module.dist.broadcast = nccl_like_broadcast
        base = torch.arange(24, dtype=torch.float32).reshape(4, 6) + float(rank * 100)
        noncontig = base.t()
        assert not noncontig.is_contiguous()
        p = nn.Parameter(noncontig)
        p.grad = torch.full_like(p.data, float(rank + 1))
        assert not p.grad.is_contiguous()

        ctx.broadcast_trainable_params([p])
        ctx.all_reduce_trainable_grads([p])

        if rank == 1:
            torch.save({"param": p.detach().clone(), "grad": p.grad.detach().clone()}, out_file)
    finally:
        dist.destroy_process_group()


def test_dist_broadcast_and_allreduce_handle_noncontiguous_params(tmp_path: Path) -> None:
    init_file = str(tmp_path / "pg_init")
    out_file = str(tmp_path / "rank1_out.pt")
    mp.spawn(_worker_noncontiguous, args=(2, init_file, out_file), nprocs=2, join=True)

    res = torch.load(out_file, weights_only=True)
    expected_p = torch.arange(24, dtype=torch.float32).reshape(4, 6).t()
    assert torch.allclose(res["param"], expected_p)
    assert torch.allclose(res["grad"], torch.full_like(expected_p, 1.5))
