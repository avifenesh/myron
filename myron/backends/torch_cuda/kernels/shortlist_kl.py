"""Preallocated-scratch single-GEMM Top-K Soft-KL + Hard CE + Shortlist & D-PACE kernel."""

from __future__ import annotations

from dataclasses import dataclass

import torch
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
        token_weights: Tensor | None,
        token_alpha_kl: Tensor | None,
        alpha_kl: float,
        temperature: float,
        shortlist_m: int,
        ignore_index: int,
        chunk_size: int,
        logit_softcap: float | None,
    ):
        orig_shape = hidden.shape[:-1]
        d_model = hidden.shape[-1]
        vocab_size = weight.shape[0]
        h_2d = hidden.reshape(-1, d_model)
        t_1d = targets.reshape(-1)
        tk_ids = topk_ids.reshape(h_2d.shape[0], -1)
        tk_lp = topk_logprobs.reshape(h_2d.shape[0], -1).float()
        t_tail = tail_prob.reshape(h_2d.shape[0]).float().clamp(0.0, 1.0)

        n_rows = h_2d.shape[0]
        valid_mask = t_1d != ignore_index
        w_1d = (
            token_weights.reshape(-1).to(device=h_2d.device, dtype=torch.float32) * valid_mask.float()
            if token_weights is not None
            else valid_mask.float()
        )
        alpha_1d = (
            token_alpha_kl.reshape(-1).to(device=h_2d.device, dtype=torch.float32).clamp(0.0, 1.0)
            if token_alpha_kl is not None
            else None
        )
        w_sum = float(w_1d.sum().item())

        shortlist_out = torch.empty(
            (n_rows, shortlist_m), device=h_2d.device, dtype=torch.int64
        )
        overlap_out = torch.zeros((n_rows,), device=h_2d.device, dtype=torch.float32)

        if w_sum <= 0.0:
            zero_gh = torch.zeros_like(h_2d) if ctx.needs_input_grad[0] else None
            zero_gw = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
            ctx.save_for_backward(zero_gh, zero_gw)
            ctx.orig_shape = orig_shape
            z0 = h_2d.new_zeros((), dtype=torch.float32)
            return z0, z0, z0, shortlist_out, overlap_out

        need_gh = bool(ctx.needs_input_grad[0])
        need_gw = bool(ctx.needs_input_grad[1])
        need_grad = need_gh or need_gw
        grad_h = torch.zeros_like(h_2d) if need_gh else None
        grad_w = torch.zeros_like(weight, dtype=torch.float32) if need_gw else None

        # Preallocate reusable tile buffers (zero per-iteration [C, V] allocations!)
        tile_rows = min(n_rows, chunk_size)
        same_fp32 = weight.dtype == torch.float32
        use_softcap = logit_softcap is not None and float(logit_softcap) > 0.0
        softcap_val = float(logit_softcap) if use_softcap else 0.0
        inv_softcap = (1.0 / softcap_val) if use_softcap else 0.0
        buf_io = torch.empty((tile_rows, vocab_size), device=h_2d.device, dtype=weight.dtype)
        buf_fp32 = buf_io if same_fp32 else torch.empty(
            (tile_rows, vocab_size), device=h_2d.device, dtype=torch.float32
        )
        buf_cap = (
            torch.empty((tile_rows, vocab_size), device=h_2d.device, dtype=torch.float32)
            if (need_grad and use_softcap)
            else None
        )
        buf_qt = (
            torch.empty((tile_rows, vocab_size), device=h_2d.device, dtype=torch.float32)
            if (need_grad and temperature != 1.0 and (alpha_1d is not None or (1.0 - alpha_kl) != 0.0))
            else None
        )
        neg_wce = torch.full(
            (tile_rows, 1), -(1.0 - alpha_kl), device=h_2d.device, dtype=torch.float32
        )
        w_t = weight.t()

        inv_valid = 1.0 / w_sum
        w_ce = 1.0 - alpha_kl
        w_kl = alpha_kl
        inv_temp = 1.0 / temperature
        temp_sq = temperature * temperature

        ce_acc = torch.zeros((), device=h_2d.device, dtype=torch.float32)
        kl_acc = torch.zeros((), device=h_2d.device, dtype=torch.float32)
        tot_acc = torch.zeros((), device=h_2d.device, dtype=torch.float32)

        for s in range(0, n_rows, chunk_size):
            e = min(n_rows, s + chunk_size)
            c_len = e - s
            h_c = h_2d[s:e]
            t_c = t_1d[s:e]
            v_f = w_1d[s:e]
            ids_c = tk_ids[s:e]
            lp_c = tk_lp[s:e]
            ptail_c = t_tail[s:e]

            h_w = h_c if h_c.dtype == weight.dtype else h_c.to(weight.dtype)
            io_slice = buf_io[:c_len]
            torch.mm(h_w, w_t, out=io_slice)
            z = io_slice if same_fp32 else buf_fp32[:c_len].copy_(io_slice)
            has_valid = bool((v_f > 0.0).any().item())
            if use_softcap:
                z.mul_(inv_softcap).tanh_()
                if need_grad and has_valid and buf_cap is not None:
                    cap_deriv = buf_cap[:c_len]
                    torch.mul(z, z, out=cap_deriv)
                    cap_deriv.neg_().add_(1.0)
                z.mul_(softcap_val)

            _, topm_idx = torch.topk(z, k=min(shortlist_m, vocab_size), dim=-1)
            shortlist_out[s:e] = topm_idx

            if not has_valid:
                continue

            safe_t = t_c.clamp(min=0)

            lse_1 = torch.logsumexp(z, dim=-1)
            gold_z = z.gather(1, safe_t.unsqueeze(1)).squeeze(1)
            ce_row = lse_1 - gold_z
            ce_acc = ce_acc + (ce_row * v_f).sum()

            if temperature == 1.0:
                lse_t = lse_1
                u_topk = z.gather(1, ids_c)
            else:
                # Compute lse_t and topk without allocating a separate [C, V] tensor during forward
                z.mul_(inv_temp)
                lse_t = torch.logsumexp(z, dim=-1)
                u_topk = z.gather(1, ids_c)

            logq_topk = u_topk - lse_t.unsqueeze(1)
            q_topk = torch.exp(logq_topk.clamp(min=-80.0))
            lp_safe = lp_c.clamp(min=-80.0)
            p_topk = torch.exp(lp_safe)

            # 1 - sum(q_topk) cancels in fp32 once the student tail is small, so rows below 1e-4
            # take the tail from a logsumexp over their non-top-K logits.
            q_tail = (1.0 - q_topk.sum(dim=-1)).clamp(min=0.0, max=1.0)
            log_q_tail = torch.log(q_tail.clamp(min=1e-30))
            low_rows = (q_tail < 1e-4).nonzero(as_tuple=True)[0]
            for b0 in range(0, int(low_rows.numel()), 64):
                rows = low_rows[b0 : b0 + 64]
                z_rows = z.index_select(0, rows)
                z_rows.scatter_(1, ids_c.index_select(0, rows), float("-inf"))
                exact = torch.logsumexp(z_rows, dim=-1) - lse_t.index_select(0, rows)
                log_q_tail.index_copy_(0, rows, exact)
            log_q_tail = log_q_tail.clamp(min=-69.0, max=0.0)
            q_tail = torch.exp(log_q_tail)
            p_tail_safe = ptail_c.clamp(min=0.0, max=1.0)

            overlap_out[s:e] = torch.minimum(p_topk, q_topk).sum(dim=-1) + torch.minimum(
                p_tail_safe, q_tail
            )

            kl_topk = (p_topk * (lp_safe - logq_topk)).sum(dim=-1)
            tail_term = torch.where(
                p_tail_safe > 1e-8,
                p_tail_safe * (torch.log(p_tail_safe.clamp(min=1e-12)) - log_q_tail),
                torch.zeros_like(q_tail),
            )
            kl_row = (kl_topk + tail_term).clamp(min=0.0) * temp_sq
            kl_acc = kl_acc + (kl_row * v_f).sum()
            if alpha_1d is not None:
                a_c = alpha_1d[s:e]
                tot_acc = tot_acc + (((1.0 - a_c) * ce_row + a_c * kl_row) * v_f).sum()

            if need_grad:
                row_scale = (v_f * inv_valid).unsqueeze(1)
                if alpha_1d is not None:
                    wkl_col = alpha_1d[s:e].unsqueeze(1)
                    wce_col = 1.0 - wkl_col
                    neg_wce_col = -wce_col
                else:
                    wkl_col = None
                    wce_col = None
                    neg_wce_col = neg_wce[:c_len]

                if temperature == 1.0:
                    z.sub_(lse_1.unsqueeze(1)).exp_()
                    tail_scale = (1.0 - (p_tail_safe / q_tail)).unsqueeze(1)
                    if wkl_col is not None and wce_col is not None:
                        z.mul_(wce_col + wkl_col * tail_scale)
                        z.scatter_(1, ids_c, q_topk * (wce_col + wkl_col) - wkl_col * p_topk)
                        z.scatter_add_(1, safe_t.unsqueeze(1), neg_wce_col)
                    else:
                        z.mul_(w_ce + w_kl * tail_scale)
                        if w_kl != 0.0:
                            z.scatter_(1, ids_c, q_topk * (w_ce + w_kl) - w_kl * p_topk)
                        if w_ce != 0.0:
                            z.scatter_add_(1, safe_t.unsqueeze(1), neg_wce_col)
                else:
                    # z currently holds u = raw_z / T
                    if buf_qt is not None:
                        q1_buf = buf_qt[:c_len]
                        torch.mul(z, temperature, out=q1_buf)
                        q1_buf.sub_(lse_1.unsqueeze(1)).exp_()
                    z.sub_(lse_t.unsqueeze(1)).exp_()
                    tail_scale = (1.0 - (p_tail_safe / q_tail)).unsqueeze(1)
                    if wkl_col is not None and wce_col is not None:
                        z.mul_(wkl_col * temperature * tail_scale)
                        z.scatter_(1, ids_c, wkl_col * temperature * (q_topk - p_topk))
                        if buf_qt is not None:
                            buf_qt[:c_len].mul_(wce_col)
                            z.add_(buf_qt[:c_len])
                            z.scatter_add_(1, safe_t.unsqueeze(1), neg_wce_col)
                    else:
                        z.mul_(w_kl * temperature * tail_scale)
                        z.scatter_(1, ids_c, w_kl * temperature * (q_topk - p_topk))
                        if w_ce != 0.0 and buf_qt is not None:
                            z.add_(buf_qt[:c_len], alpha=w_ce)
                            z.scatter_add_(1, safe_t.unsqueeze(1), neg_wce_col)

                z.mul_(row_scale)
                if use_softcap and buf_cap is not None:
                    z.mul_(buf_cap[:c_len])
                gz_cast = z if same_fp32 else io_slice.copy_(z)
                if grad_h is not None:
                    if h_2d.dtype == weight.dtype:
                        torch.mm(gz_cast, weight, out=grad_h[s:e])
                    else:
                        grad_h[s:e] = (gz_cast @ weight).to(h_2d.dtype)
                if grad_w is not None:
                    grad_w.add_((gz_cast.t() @ h_w).float())

        del buf_cap, buf_qt, buf_fp32, buf_io
        ce_mean = ce_acc * inv_valid
        kl_mean = kl_acc * inv_valid
        total_loss = (tot_acc * inv_valid) if alpha_1d is not None else (w_ce * ce_mean + w_kl * kl_mean)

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
        return out_h, out_w, None, None, None, None, None, None, None, None, None, None, None, None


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
    chunk_size: int = 1024,
    token_weights: Tensor | None = None,
    token_alpha_kl: Tensor | None = None,
    logit_softcap: float | None = None,
) -> ShortlistKLOutput:
    """Single-GEMM preallocated-tile Top-K Soft-KL + CE + Top-M shortlist + D-PACE overlap."""
    tot, ce, kl, sl, ov = _FusedShortlistTopKKL.apply(
        hidden,
        weight,
        targets,
        topk_ids,
        topk_logprobs,
        tail_prob,
        token_weights,
        token_alpha_kl,
        float(alpha_kl),
        float(temperature),
        int(shortlist_m),
        int(ignore_index),
        int(chunk_size),
        logit_softcap,
    )
    return ShortlistKLOutput(
        total_loss=tot,
        ce_loss=ce,
        kl_loss=kl,
        shortlist_ids=sl,
        dpace_overlap=ov,
    )
