"""Zero-wrapper multi-GPU `torchrun` data-parallel coordinator (`NCCL` / `Gloo`).

Synchronizes trainable adapter/sidecar/drafter gradients via a single coalesced `fp32`
`all_reduce(AVG)` per optimizer step; parameters no rank produced a gradient for keep `grad=None`. Avoids `DistributedDataParallel` `.module.` prefix
drift and double-forward autograd bucket errors on SMPO/DPO/GSPO recipes.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.distributed as dist
import torch.nn as nn


@dataclass
class DistContext:
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    owns_process_group: bool = False
    use_cuda: bool = True

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def device(self) -> torch.device:
        if self.use_cuda and torch.cuda.is_available() and self.local_rank < torch.cuda.device_count():
            return torch.device(f"cuda:{self.local_rank}")
        return torch.device("cpu")

    @classmethod
    def detect_and_init(cls) -> DistContext:
        """Auto-detect `torchrun` (`WORLD_SIZE`, `RANK`, `LOCAL_RANK`) or existing `torch.distributed` group."""
        forced_backend = os.environ.get("MYRON_DIST_BACKEND", "").strip().lower()
        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0

        if dist.is_available() and dist.is_initialized():
            rk = dist.get_rank()
            ws = dist.get_world_size()
            cur_backend = str(dist.get_backend()).lower()
            lrk = int(os.environ.get("LOCAL_RANK", str(rk)))
            can_cuda = (cur_backend != "gloo") and (n_gpus > 0) and (lrk < n_gpus)
            if can_cuda:
                torch.cuda.set_device(lrk)
            return cls(rank=rk, local_rank=lrk, world_size=ws, owns_process_group=False, use_cuda=can_cuda)

        ws_env = int(os.environ.get("WORLD_SIZE", "1"))
        if ws_env <= 1:
            return cls(rank=0, local_rank=0, world_size=1, owns_process_group=False, use_cuda=(n_gpus > 0))

        rk_env = int(os.environ.get("RANK", "0"))
        lrk_env = int(os.environ.get("LOCAL_RANK", "0"))
        backend = forced_backend or ("nccl" if n_gpus > 0 else "gloo")
        can_cuda = (backend != "gloo") and (n_gpus > 0)
        if can_cuda:
            torch.cuda.set_device(lrk_env)

        dist.init_process_group(backend=backend, rank=rk_env, world_size=ws_env)
        return cls(rank=rk_env, local_rank=lrk_env, world_size=ws_env, owns_process_group=True, use_cuda=can_cuda)

    @torch.no_grad()
    def broadcast_trainable_params(self, trainable: Sequence[nn.Parameter]) -> None:
        """Broadcast initial trainable parameters from Rank 0 so all ranks start bit-identically."""
        if not self.is_distributed or not trainable:
            return
        for p in trainable:
            if p.data.is_contiguous():
                dist.broadcast(p.data, src=0)
            else:
                buf = p.data.contiguous()
                dist.broadcast(buf, src=0)
                p.data.copy_(buf)

    @torch.no_grad()
    def all_reduce_trainable_grads(self, trainable: Sequence[nn.Parameter]) -> None:
        """Average trainable gradients across ranks with one coalesced fp32 `all_reduce`.

        A has-grad flag per parameter rides in the same buffer. A parameter that no rank
        produced a gradient for keeps `grad=None`, as under `DistributedDataParallel`, so
        AdamW applies neither weight decay nor momentum to it.
        """
        if not self.is_distributed or not trainable:
            return
        dev = trainable[0].device
        total_numel = sum(p.numel() for p in trainable)
        n_params = len(trainable)
        flat = torch.empty((total_numel + n_params,), device=dev, dtype=torch.float32)

        offset = 0
        for i, p in enumerate(trainable):
            n = p.numel()
            if p.grad is None:
                flat[offset : offset + n].zero_()
                flat[total_numel + i] = 0.0
            else:
                flat[offset : offset + n].copy_(p.grad.detach().reshape(-1).float())
                flat[total_numel + i] = 1.0
            offset += n

        # Use SUM + manual `/ world_size` so both NCCL and Gloo behave identically across dtypes
        dist.all_reduce(flat, op=dist.ReduceOp.SUM)
        has_grad = flat[total_numel:].tolist()
        grads = flat[:total_numel]
        grads.mul_(1.0 / float(self.world_size))

        offset = 0
        for i, p in enumerate(trainable):
            n = p.numel()
            if has_grad[i] == 0.0:
                p.grad = None
            else:
                chunk = grads[offset : offset + n].view_as(p).to(dtype=p.dtype)
                if p.grad is None:
                    p.grad = chunk.clone()
                else:
                    p.grad.copy_(chunk)
            offset += n

    @torch.no_grad()
    def all_reduce_sum(self, value: float, device: torch.device) -> float:
        """Sum a scalar across ranks (fp64 so integer counts stay exact)."""
        if not self.is_distributed:
            return value
        t = torch.tensor([value], device=device, dtype=torch.float64)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return float(t.item())

    @torch.no_grad()
    def all_reduce_scalar(self, value: float, device: torch.device) -> float:
        if not self.is_distributed:
            return value
        t = torch.tensor([value], device=device, dtype=torch.float32)
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
        return float(t.item()) / float(self.world_size)

    def broadcast_object(self, obj: Any) -> Any:
        if not self.is_distributed:
            return obj
        box = [obj if self.is_main else None]
        dist.broadcast_object_list(box, src=0)
        return box[0]

    def barrier(self) -> None:
        if self.is_distributed:
            dist.barrier()

    def cleanup(self) -> None:
        if self.owns_process_group and dist.is_initialized():
            dist.destroy_process_group()
            self.owns_process_group = False
