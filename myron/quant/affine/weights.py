"""Activation-only differentiation through a frozen group-affine checkpoint."""

import torch
from torch import nn
from torch.nn import functional as F

from .kernels import decode, dispatch, encode, grouped


class _Frozen(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, grid, bits, group, schedule):
        ctx.bits, ctx.group, ctx.schedule = bits, group, schedule
        ctx.save_for_backward(w, grid)
        if schedule is None:
            return F.linear(x, decode(w, grid, bits, group))
        return grouped(x, w, grid, bits, group, schedule)

    @staticmethod
    def backward(ctx, dy):
        w, grid = ctx.saved_tensors
        if ctx.schedule is None:
            dx = dy @ decode(w, grid, ctx.bits, ctx.group)
        else:
            dx = grouped(dy, w, grid, ctx.bits, ctx.group, ctx.schedule, transpose=True)
        return dx, None, None, None, None, None


class Packed(nn.Module):
    """A frozen matrix or expert bank: uint8 codes and one FP16 (step, bias) pair per group.

    Both tensors are the stored checkpoint. They follow the module to another device, never to another dtype.
    """
    def __init__(self, w, grid, bits, group):
        super().__init__()
        if (bits not in (4, 8) or group not in (16, 32, 64, 128)
                or w.ndim not in (2, 3) or w.device != grid.device or w.dtype != torch.uint8
                or grid.dtype != torch.float16 or not grid.is_contiguous() or not w.is_contiguous()
                or w.shape[:-1] != grid.shape[:-2] or grid.shape[-1] != 2
                or grid.shape[-2] * group != w.shape[-1] * (8 // bits)
                or (w.numel() * (8 // bits)) % 1024 or not 0 < w.numel() * (8 // bits) < 2**31):
            raise ValueError("Invalid packed matrix")
        self.bits, self.group = bits, group
        self.in_features = grid.shape[-2] * group
        self.out_features = w.shape[-2]
        # Frozen parameters, not mutable buffers. Adapter-only state saves must
        # never include tens of GiB of static codes and coefficients.
        self.codes = nn.Parameter(w, requires_grad=False)
        self.grid = nn.Parameter(grid, requires_grad=False)

    @classmethod
    def pack(cls, x, bits, group, refit=2):
        return cls(*encode(x.detach(), bits, group, refit), bits, group)

    def _apply(self, fn, recurse=True):
        # model.to(torch.bfloat16) reaches every floating parameter and would round the grid to 8 significant bits.
        stored = self.codes, self.grid

        def place(t):
            out = fn(t)
            return t.to(out.device) if out.dtype != t.dtype and any(t is s for s in stored) else out

        return super()._apply(place, recurse)

    def forward(self, x, schedule=None):
        if (x.dtype != torch.bfloat16 or x.device != self.codes.device
                or x.shape[-1] != self.in_features or (schedule is None) != (self.codes.ndim == 2)):
            raise ValueError("Expected matching BF16 activations")
        return _Frozen.apply(x, self.codes, self.grid, self.bits, self.group, schedule)


class Routed(nn.Module):
    """The original top-k scores stay in the graph. Only the sort is discrete."""
    def __init__(self, gate_up, down):
        super().__init__()
        self.gate_up_proj, self.down_proj = gate_up, down
        self.num_experts = gate_up.codes.shape[0]
        if (down.codes.shape[0] != self.num_experts or gate_up.in_features != down.out_features
                or gate_up.out_features != 2 * down.in_features):
            raise ValueError("Incompatible expert projections")

    def forward(self, x, ids, scores):
        if (x.ndim != 2 or ids.ndim != 2 or ids.shape != scores.shape or x.shape[0] != ids.shape[0]
                or ids.dtype != torch.long or x.device != ids.device or scores.device != x.device):
            raise ValueError("Expected one set of expert indices and router scores per hidden row")
        # Transformers grouped_mm casts the input to the expert weight dtype
        # and casts the weighted result back to the residual stream dtype.
        # Under autocast Qwen4 can deliver FP32 hyper-connection reductions.
        dtype = x.dtype
        if dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("Expected FP32 or BF16 residuals")
        order, schedule = dispatch(ids, self.num_experts)
        x = x.bfloat16().index_select(0, order // ids.shape[1])
        gate, up = self.gate_up_proj(x, schedule).chunk(2, dim=-1)
        y = self.down_proj(F.silu(gate) * up, schedule)
        # Restore route order before the reduction. Summing sorted-by-expert
        # values with atomic adds can change a subsequent router decision.
        inv = torch.empty_like(order)
        inv.scatter_(0, order, torch.arange(order.numel(), device=order.device))
        original = y.index_select(0, inv).view(*ids.shape, -1)
        return (original * scores[..., None]).sum(1).to(dtype)
