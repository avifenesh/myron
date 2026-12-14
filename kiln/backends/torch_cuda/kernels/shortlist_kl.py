"""Single-GEMM tiled Top-K Soft-KL + Hard CE + Shortlist & D-PACE survival kernel."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor


@dataclass(frozen=True)
class ShortlistKLOutput:
    total_loss: Tensor
    ce_loss: Tensor
    kl_loss: Tensor
    shortlist_ids: Tensor  # int64[N, M]
    dpace_overlap: Tensor  # float32[N] -> sum_k min(p_teacher_k, q_student_k) + min(p_tail, q_tail)


class _FusedShortlistTopKKL(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: Tensor,
        weight: Tensor,
        targets: Tensor,
        topk_ids: Tensor,
        topk_logprobs: Tensor,
        tail_prob: Tensor,
        alpha_kl: float,
        temperature: float,
        shortlist_m: int,
        ignore_index: int,
        chunk_size: int,
    ):
        orig_shape = hidden.shape[:-1]
        d_model = hidden.shape[-1]
        h_2d = hidden.reshape(-1, d_model)
        t_1d = targets.reshape(-1)
        tk_ids = topk_ids.reshape(h_2d.shape[0], -1)
        tk_lp = topk_logprobs.reshape(h_2d.shape[0], -1).float()
        t_tail = tail_prob.reshape(h_2d.shape[0]).float().clamp(0.0, 1.0)

        n_rows = h_2d.shape[0]
        valid_mask = t_1d != ignore_index
        n_valid = int(valid_mask.sum().item())

        shortlist_out = torch.empty(
            (n_rows, shortlist_m), device=h_2d.device, dtype=torch.int64
        )
        overlap_out = torch.zeros((n_rows,), device=h_2d.device, dtype=torch.float32)

        if n_valid == 0:
            zero_gh = torch.zeros_like(h_2d) if hidden.requires_grad else None
            zero_gw = torch.zeros_like(weight) if weight.requires_grad else None
            ctx.save_for_backward(zero_gh, zero_gw)
            ctx.orig_shape = orig_shape
            z0 = h_2d.new_zeros((), dtype=torch.float32)
            return z0, z0, z0, shortlist_out, overlap_out

        need_gh = bool(ctx.needs_input_grad[0])
        need_gw = bool(ctx.needs_input_grad[1])
        need_grad = need_gh or need_gw
        grad_h = torch.zeros_like(h_2d) if need_gh else None
        grad_w = torch.zeros_like(weight, dtype=torch.float32) if need_gw else None

        inv_valid = 1.0 / float(n_valid)
        w_ce = 1.0 - alpha_kl
        w_kl = alpha_kl
        inv_temp = 1.0 / temperature
        temp_sq = temperature * temperature

        ce_acc = torch.zeros((), device=h_2d.device, dtype=torch.float32)
        kl_acc = torch.zeros((), device=h_2d.device, dtype=torch.float32)

        for s in range(0, n_rows, chunk_size):
            e = min(n_rows, s + chunk_size)
            c_len = e - s
            h_c = h_2d[s:e]
            t_c = t_1d[s:e]
            v_c = valid_mask[s:e]
            ids_c = tk_ids[s:e]
            lp_c = tk_lp[s:e]
            ptail_c = t_tail[s:e]

            # Single [C, V] GEMM serving shortlist, D-PACE overlap, CE, and Top-K Soft-KL
            z = F.linear(h_c, weight).float()
            _, topm_idx = torch.topk(z, k=min(shortlist_m, z.shape[-1]), dim=-1)
            shortlist_out[s:e] = topm_idx

            if not bool(v_c.any().item()):
                continue

            v_f = v_c.float()
            safe_t = t_c.clamp(min=0)

            # 1. Hard-label Cross-Entropy at T = 1.0
            lse_1 = torch.logsumexp(z, dim=-1)
            gold_z = z.gather(1, safe_t.unsqueeze(1)).squeeze(1)
            ce_row = lse_1 - gold_z
            ce_acc = ce_acc + (ce_row * v_f).sum()

            # 2. Bucketed Top-K + Residual Tail-Mass KL at temperature T
            u = z * inv_temp if temperature != 1.0 else z
            lse_t = torch.logsumexp(u, dim=-1)  # [C]
            u_topk = u.gather(1, ids_c)  # [C, K]
            logq_topk = u_topk - lse_t.unsqueeze(1)  # [C, K]
            q_topk = torch.exp(logq_topk.clamp(min=-80.0))  # [C, K]
            p_topk = torch.exp(lp_c.clamp(min=-80.0))  # [C, K]

            q_tail = (1.0 - q_topk.sum(dim=-1)).clamp(min=1e-7, max=1.0)
            p_tail_safe = ptail_c.clamp(min=0.0, max=1.0)

            # D-PACE total-variation acceptance overlap: 1 - 0.5 * L1(P, Q) = sum min(P, Q)
            overlap_out[s:e] = torch.minimum(p_topk, q_topk).sum(dim=-1) + torch.minimum(
                p_tail_safe, q_tail
            )

            kl_topk = (p_topk * (lp_c - logq_topk)).sum(dim=-1)
            tail_term = torch.where(
                p_tail_safe > 1e-8,
                p_tail_safe * (torch.log(p_tail_safe.clamp(min=1e-12)) - torch.log(q_tail)),
                torch.zeros_like(q_tail),
            )
            kl_row = (kl_topk + tail_term).clamp(min=0.0) * temp_sq
            kl_acc = kl_acc + (kl_row * v_f).sum()

            if need_grad:
                # Analytical gradient dL/dz assembled in one [C, V] buffer:
                #   d(CE)/dz_m = q^{(1)}_m - 1[m == y]
                #   d(T^2 KL)/dz_m = T * (q^{(T)}_m * (1 - p_tail / q_tail))  for m not in S
                #                  = T * (q^{(T)}_m - p_m)                    for m in S
                row_scale = (v_f * inv_valid).unsqueeze(1)

                if temperature == 1.0:
                    # Share single exp() across both CE and KL when T == 1.0!
                    q1 = z.sub_(lse_1.unsqueeze(1)).exp_()
                    tail_scale = (1.0 - (p_tail_safe / q_tail)).unsqueeze(1)  # [C, 1]
                    grad_z = q1.mul_(w_ce + w_kl * tail_scale)
                    if w_ce != 0.0:
                        grad_z.scatter_add_(
                            1,
                            safe_t.unsqueeze(1),
                            torch.full((c_len, 1), -w_ce, device=z.device, dtype=torch.float32),
                        )
                    if w_kl != 0.0:
                        # Replace complement factor q*(1 - p_tail/q_tail) on S with (q_S - p_S):
                        # delta on S = w_kl * ((q_S - p_S) - q_S * (1 - p_tail/q_tail))
                        #            = w_kl * (q_S * (p_tail / q_tail) - p_S)
                        corr_s = w_kl * (q_topk * (p_tail_safe / q_tail).unsqueeze(1) - p_topk)
                        grad_z.scatter_add_(1, ids_c, corr_s)
                else:
                    q_t = torch.exp(u - lse_t.unsqueeze(1))
                    tail_scale = (1.0 - (p_tail_safe / q_tail)).unsqueeze(1)
                    grad_z = q_t.mul_(w_kl * temperature * tail_scale)
                    corr_s = (
                        w_kl
                        * temperature
                        * (q_topk * (p_tail_safe / q_tail).unsqueeze(1) - p_topk)
                    )
                    grad_z.scatter_add_(1, ids_c, corr_s)

                    if w_ce != 0.0:
                        q1 = z.sub_(lse_1.unsqueeze(1)).exp_()
                        grad_z.add_(q1, alpha=w_ce)
                        grad_z.scatter_add_(
                            1,
                            safe_t.unsqueeze(1),
                            torch.full((c_len, 1), -w_ce, device=z.device, dtype=torch.float32),
                        )

                grad_z.mul_(row_scale)
                gz_cast = grad_z.to(weight.dtype)
                if grad_h is not None:
                    grad_h[s:e] = (gz_cast @ weight).to(h_2d.dtype)
                if grad_w is not None:
                    grad_w.add_((gz_cast.t() @ h_c.to(weight.dtype)).float())

        ce_mean = ce_acc * inv_valid
        kl_mean = kl_acc * inv_valid
        total_loss = w_ce * ce_mean + w_kl * kl_mean

        ctx.save_for_backward(
            grad_h,
            grad_w.to(weight.dtype) if grad_w is not None else None,
        )
        ctx.orig_shape = orig_shape
        ctx.mark_non_differentiable(ce_mean, kl_mean, shortlist_out, overlap_out)
        return (
            total_loss,
            ce_mean.detach(),
            kl_mean.detach(),
            shortlist_out,
            overlap_out,
        )

    @staticmethod
    def backward(ctx, grad_total: Tensor, _g_ce, _g_kl, _g_sl, _g_ov):
        grad_h, grad_w = ctx.saved_tensors
        go = grad_total.float()
        out_h = (
            (grad_h.float() * go).to(grad_h.dtype).reshape(*ctx.orig_shape, -1)
            if grad_h is not None
            else None
        )
        out_w = (grad_w.float() * go).to(grad_w.dtype) if grad_w is not None else None
        return out_h, out_w, None, None, None, None, None, None, None, None, None


def fused_shortlist_topk_kl(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    topk_ids: Tensor,
    topk_logprobs: Tensor,
    tail_prob: Tensor,
    alpha_kl: float = 0.5,
    temperature: float = 1.0,
    shortlist_m: int = 16,
    ignore_index: int = -100,
    chunk_size: int = 2048,
) -> ShortlistKLOutput:
    """Single-GEMM tiled Top-K Soft-KL + CE + Top-M shortlist + D-PACE survival overlap."""
    tot, ce, kl, sl, ov = _FusedShortlistTopKKL.apply(
        hidden,
        weight,
        targets,
        topk_ids,
        topk_logprobs,
        tail_prob,
        float(alpha_kl),
        float(temperature),
        int(shortlist_m),
        int(ignore_index),
        int(chunk_size),
    )
    return ShortlistKLOutput(
        total_loss=tot,
        ce_loss=ce,
        kl_loss=kl,
        shortlist_ids=sl,
        dpace_overlap=ov,
    )
