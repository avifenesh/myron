"""Tiled linear cross-entropy with in-chunk analytical gradients (0 [N, V] logit allocation)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


class _ChunkedLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        targets: Tensor,
        ignore_index: int,
        chunk_size: int,
    ) -> Tensor:
        orig_shape = hidden.shape[:-1]
        d_model = hidden.shape[-1]
        h_2d = hidden.reshape(-1, d_model)
        t_1d = targets.reshape(-1)
        n_rows = h_2d.shape[0]

        valid_mask = t_1d != ignore_index
        n_valid = int(valid_mask.sum().item())
        if n_valid == 0:
            zero_grad_h = torch.zeros_like(h_2d) if hidden.requires_grad else None
            zero_grad_w = torch.zeros_like(weight) if weight.requires_grad else None
            zero_grad_b = (
                torch.zeros_like(bias) if (bias is not None and bias.requires_grad) else None
            )
            ctx.save_for_backward(zero_grad_h, zero_grad_w, zero_grad_b)
            ctx.orig_shape = orig_shape
            return h_2d.new_zeros((), dtype=torch.float32)

        need_gh, need_gw, need_gb = (
            bool(ctx.needs_input_grad[0]),
            bool(ctx.needs_input_grad[1]),
            bool(bias is not None and ctx.needs_input_grad[2]),
        )
        need_grad = need_gh or need_gw or need_gb
        grad_h = torch.zeros_like(h_2d) if need_gh else None
        grad_w = torch.zeros_like(weight, dtype=torch.float32) if need_gw else None
        grad_b = (
            torch.zeros_like(bias, dtype=torch.float32)
            if (need_gb and bias is not None)
            else None
        )

        inv_valid = 1.0 / float(n_valid)
        loss_acc = torch.zeros((), device=h_2d.device, dtype=torch.float32)

        for s in range(0, n_rows, chunk_size):
            e = min(n_rows, s + chunk_size)
            t_c = t_1d[s:e]
            v_c = valid_mask[s:e]
            if not bool(v_c.any().item()):
                continue

            h_c = h_2d[s:e]
            z = F.linear(h_c, weight, bias).float()  # [C, V] scratch tile only
            lse = torch.logsumexp(z, dim=-1)  # [C]
            safe_t = t_c.clamp(min=0)
            gold_z = z.gather(1, safe_t.unsqueeze(1)).squeeze(1)
            loss_acc = loss_acc + ((lse - gold_z) * v_c.float()).sum()

            if need_grad:
                # In-place softmax -> analytical dL/dz without storing [N, V] or recomputing in backward
                z.sub_(lse.unsqueeze(1)).exp_()
                z.scatter_add_(
                    1,
                    safe_t.unsqueeze(1),
                    -torch.ones((e - s, 1), device=z.device, dtype=torch.float32),
                )
                z.mul_((v_c.float() * inv_valid).unsqueeze(1))

                if grad_b is not None:
                    grad_b.add_(z.sum(dim=0))
                z_cast = z.to(weight.dtype)
                if grad_h is not None:
                    grad_h[s:e] = (z_cast @ weight).to(h_2d.dtype)
                if grad_w is not None:
                    grad_w.add_((z_cast.t() @ h_c.to(weight.dtype)).float())

        ctx.save_for_backward(
            grad_h,
            grad_w.to(weight.dtype) if grad_w is not None else None,
            grad_b.to(bias.dtype) if (grad_b is not None and bias is not None) else None,
        )
        ctx.orig_shape = orig_shape
        return loss_acc * inv_valid

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        grad_h, grad_w, grad_b = ctx.saved_tensors
        go = grad_output.float()
        out_h = (
            (grad_h.float() * go).to(grad_h.dtype).reshape(*ctx.orig_shape, -1)
            if grad_h is not None
            else None
        )
        out_w = (grad_w.float() * go).to(grad_w.dtype) if grad_w is not None else None
        out_b = (grad_b.float() * go).to(grad_b.dtype) if grad_b is not None else None
        return out_h, out_w, out_b, None, None, None


def chunked_linear_cross_entropy(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    bias: Tensor | None = None,
    ignore_index: int = -100,
    chunk_size: int = 2048,
) -> Tensor:
    """Compute cross-entropy over [..., D] @ [V, D]^T in 2,048-row tiles with 1 fwd + 1 bwd GEMM."""
    return _ChunkedLinearCE.apply(hidden, weight, bias, targets, ignore_index, chunk_size)
