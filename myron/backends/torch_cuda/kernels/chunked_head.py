"""Preallocated-scratch tiled linear cross-entropy & token log-probabilities (zero per-tile syncs or FP32 [tile, V] HBM copies)."""

from __future__ import annotations

import torch
from torch import Tensor

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


_TRITON_BLOCK_V = 2048


if triton is not None:

    @triton.jit
    def _lse_part_kernel(
        logits_ptr,
        bias_ptr,
        maxima_ptr,
        sums_ptr,
        vocab: tl.constexpr,
        parts: tl.constexpr,
        softcap: tl.constexpr,
        inv_softcap: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        USE_SOFTCAP: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        part = tl.program_id(1)
        cols = part * BLOCK_V + tl.arange(0, BLOCK_V)
        mask = cols < vocab
        z = tl.load(logits_ptr + row * vocab + cols, mask=mask, other=-float("inf")).to(
            tl.float32
        )
        if HAS_BIAS:
            b = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            z = tl.where(mask, z + b, -float("inf"))
        if USE_SOFTCAP:
            u = z * inv_softcap
            e2 = tl.exp(-2.0 * tl.abs(u))
            th = tl.where(u >= 0.0, (1.0 - e2) / (1.0 + e2), -(1.0 - e2) / (1.0 + e2))
            z = tl.where(mask, th * softcap, -float("inf"))
        hi = tl.max(z, 0)
        scale = tl.sum(tl.exp(z - hi), 0)
        pid = row * parts + part
        tl.store(maxima_ptr + pid, hi)
        tl.store(sums_ptr + pid, scale)

    @triton.jit
    def _lse_gold_finish_kernel(
        logits_ptr,
        bias_ptr,
        targets_ptr,
        maxima_ptr,
        sums_ptr,
        lse_ptr,
        logp_ptr,
        ignore_index,
        vocab: tl.constexpr,
        parts: tl.constexpr,
        softcap: tl.constexpr,
        inv_softcap: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        USE_SOFTCAP: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        j = tl.arange(0, BLOCK_P)
        p_mask = j < parts
        offset = row * parts + j
        highs = tl.load(maxima_ptr + offset, mask=p_mask, other=-float("inf"))
        sums_local = tl.load(sums_ptr + offset, mask=p_mask, other=0.0)
        hi = tl.max(highs, 0)
        z_sum = tl.sum(sums_local * tl.exp(highs - hi), 0)
        lse = hi + tl.log(z_sum)

        t = tl.load(targets_ptr + row)
        is_valid = (t != ignore_index) & (t >= 0) & (t < vocab)
        safe_t = tl.where(is_valid, t, 0)
        gold = tl.load(logits_ptr + row * vocab + safe_t, mask=is_valid, other=0.0).to(
            tl.float32
        )
        if HAS_BIAS:
            gb = tl.load(bias_ptr + safe_t, mask=is_valid, other=0.0).to(tl.float32)
            gold = gold + gb
        if USE_SOFTCAP:
            u = gold * inv_softcap
            e2 = tl.exp(-2.0 * tl.abs(u))
            th = tl.where(u >= 0.0, (1.0 - e2) / (1.0 + e2), -(1.0 - e2) / (1.0 + e2))
            gold = th * softcap

        lp = tl.where(is_valid, gold - lse, 0.0)
        lse_clean = tl.where(is_valid, lse, 0.0)
        tl.store(lse_ptr + row, lse_clean)
        tl.store(logp_ptr + row, lp)

    @triton.jit
    def _softmax_grad_inplace_kernel(
        logits_ptr,
        bias_ptr,
        targets_ptr,
        lse_ptr,
        row_scales_ptr,
        vocab: tl.constexpr,
        softcap: tl.constexpr,
        inv_softcap: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        USE_SOFTCAP: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        part = tl.program_id(1)
        cols = part * BLOCK_V + tl.arange(0, BLOCK_V)
        mask = cols < vocab
        row_base = logits_ptr + row * vocab
        scale = tl.load(row_scales_ptr + row).to(tl.float32)
        if scale == 0.0:
            tl.store(row_base + cols, 0.0, mask=mask)
            return

        lse = tl.load(lse_ptr + row).to(tl.float32)
        t = tl.load(targets_ptr + row)
        z = tl.load(row_base + cols, mask=mask, other=0.0).to(tl.float32)
        if HAS_BIAS:
            b = tl.load(bias_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            z = z + b
        if USE_SOFTCAP:
            u = z * inv_softcap
            e2 = tl.exp(-2.0 * tl.abs(u))
            th = tl.where(u >= 0.0, (1.0 - e2) / (1.0 + e2), -(1.0 - e2) / (1.0 + e2))
            z_eff = th * softcap
            cap_d = 1.0 - th * th
        else:
            z_eff = z
            cap_d = 1.0

        prob = tl.exp(z_eff - lse)
        ind = tl.where(cols == t, 1.0, 0.0)
        dz = scale * (ind - prob) * cap_d
        tl.store(row_base + cols, dz, mask=mask)


def _check_targets(targets: Tensor, vocab_size: int) -> None:
    """Raise when a non-ignored target lies outside [0, vocab_size), as F.cross_entropy does."""
    bad = (targets < 0) | (targets >= vocab_size)
    if bool(bad.any()):
        first = int(targets[bad][0])
        raise ValueError(
            f"target id {first} is outside the vocabulary [0, {vocab_size}) and is not ignore_index"
        )


def _resolve_triton_path(
    tensor: Tensor,
    vocab_size: int,
    backend: str,
) -> bool:
    if backend not in ("auto", "torch", "triton"):
        raise ValueError(
            f"Unsupported backend {backend!r}; expected 'auto', 'torch', or 'triton'"
        )
    supported = (
        triton is not None
        and tensor.is_cuda
        and torch.version.cuda is not None
        and 0 < vocab_size <= 524288
        and tensor.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and torch.cuda.get_device_capability(tensor.device)[0] >= 8
    )
    if backend == "triton":
        if not supported:
            raise RuntimeError(
                "Triton chunked vocabulary head requires a supported CUDA device (SM80+)"
            )
        return True
    if backend == "torch":
        return False
    return bool(supported and vocab_size >= 4096)


def _triton_lse_and_logp(
    io_slice: Tensor,
    bias: Tensor | None,
    t_c: Tensor,
    maxima: Tensor,
    sums: Tensor,
    lse_out: Tensor,
    logp_out: Tensor,
    ignore_index: int,
    softcap_val: float,
    inv_softcap: float,
    use_softcap: bool,
) -> None:
    c_len, vocab_size = io_slice.shape
    parts = triton.cdiv(vocab_size, _TRITON_BLOCK_V)
    has_bias = bias is not None
    b_ptr = bias if has_bias else io_slice
    with torch.cuda.device(io_slice.device):
        _lse_part_kernel[(c_len, parts)](
            io_slice,
            b_ptr,
            maxima,
            sums,
            vocab=vocab_size,
            parts=parts,
            softcap=softcap_val,
            inv_softcap=inv_softcap,
            HAS_BIAS=has_bias,
            USE_SOFTCAP=use_softcap,
            BLOCK_V=_TRITON_BLOCK_V,
            num_warps=8,
        )
        _lse_gold_finish_kernel[(c_len,)](
            io_slice,
            b_ptr,
            t_c,
            maxima,
            sums,
            lse_out,
            logp_out,
            int(ignore_index),
            vocab=vocab_size,
            parts=parts,
            softcap=softcap_val,
            inv_softcap=inv_softcap,
            HAS_BIAS=has_bias,
            USE_SOFTCAP=use_softcap,
            BLOCK_P=triton.next_power_of_2(parts),
            num_warps=1,
        )


def _triton_softmax_grad_inplace(
    io_slice: Tensor,
    bias: Tensor | None,
    t_c: Tensor,
    lse_c: Tensor,
    row_scales: Tensor,
    softcap_val: float,
    inv_softcap: float,
    use_softcap: bool,
) -> None:
    c_len, vocab_size = io_slice.shape
    parts = triton.cdiv(vocab_size, _TRITON_BLOCK_V)
    has_bias = bias is not None
    b_ptr = bias if has_bias else io_slice
    with torch.cuda.device(io_slice.device):
        _softmax_grad_inplace_kernel[(c_len, parts)](
            io_slice,
            b_ptr,
            t_c,
            lse_c,
            row_scales,
            vocab=vocab_size,
            softcap=softcap_val,
            inv_softcap=inv_softcap,
            HAS_BIAS=has_bias,
            USE_SOFTCAP=use_softcap,
            BLOCK_V=_TRITON_BLOCK_V,
            num_warps=8,
        )


class _ChunkedLinearCE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        targets: Tensor,
        token_weights: Tensor | None,
        ignore_index: int,
        chunk_size: int,
        logit_softcap: float | None,
        backend: str,
    ) -> Tensor:
        orig_shape = hidden.shape[:-1]
        d_model = hidden.shape[-1]
        vocab_size = weight.shape[0]
        h_2d = hidden.reshape(-1, d_model)
        t_1d = targets.reshape(-1)
        n_rows = h_2d.shape[0]

        need_gh = bool(ctx.needs_input_grad[0])
        need_gw = bool(ctx.needs_input_grad[1])
        need_gb = bool(bias is not None and ctx.needs_input_grad[2])
        need_grad = need_gh or need_gw or need_gb

        if n_rows == 0:
            ctx.save_for_backward(
                torch.zeros_like(h_2d) if need_gh else None,
                torch.zeros_like(weight) if need_gw else None,
                torch.zeros_like(bias) if (need_gb and bias is not None) else None,
            )
            ctx.orig_shape = orig_shape
            return h_2d.new_zeros((), dtype=torch.float32)

        valid_mask = t_1d != ignore_index
        keep = valid_mask.nonzero(as_tuple=True)[0]
        n_valid = int(keep.numel())
        if n_valid == 0:
            ctx.save_for_backward(
                torch.zeros_like(h_2d) if need_gh else None,
                torch.zeros_like(weight) if need_gw else None,
                torch.zeros_like(bias) if (need_gb and bias is not None) else None,
            )
            ctx.orig_shape = orig_shape
            return h_2d.new_zeros((), dtype=torch.float32)

        compacted = n_valid < n_rows
        h_work = h_2d.index_select(0, keep) if compacted else h_2d
        t_work = t_1d.index_select(0, keep) if compacted else t_1d
        _check_targets(t_work, vocab_size)
        if token_weights is not None:
            tw_all = token_weights.reshape(-1).to(
                device=h_2d.device, dtype=torch.float32
            )
            w_work = tw_all.index_select(0, keep) if compacted else tw_all
        else:
            w_work = torch.ones((n_valid,), device=h_2d.device, dtype=torch.float32)

        w_sum_t = w_work.sum()
        inv_valid_t = torch.where(
            w_sum_t > 0.0,
            1.0 / w_sum_t.clamp_min(1e-30),
            torch.zeros_like(w_sum_t),
        )

        grad_h_work = torch.zeros_like(h_work) if need_gh else None
        grad_w = torch.zeros_like(weight, dtype=torch.float32) if need_gw else None
        grad_b = (
            torch.zeros_like(bias, dtype=torch.float32)
            if (need_gb and bias is not None)
            else None
        )

        tile_rows = min(n_valid, chunk_size)
        same_fp32 = weight.dtype == torch.float32
        use_softcap = logit_softcap is not None and float(logit_softcap) > 0.0
        softcap_val = float(logit_softcap) if use_softcap else 0.0
        inv_softcap = (1.0 / softcap_val) if use_softcap else 0.0
        use_triton = _resolve_triton_path(weight, vocab_size, backend) and (
            bias is None or bias.is_contiguous()
        )

        buf_io = torch.empty(
            (tile_rows, vocab_size), device=h_2d.device, dtype=weight.dtype
        )
        w_t = weight.t()
        loss_acc = torch.zeros((), device=h_2d.device, dtype=torch.float32)

        if use_triton:
            parts = triton.cdiv(vocab_size, _TRITON_BLOCK_V)
            maxima = torch.empty(
                (tile_rows * parts,), device=h_2d.device, dtype=torch.float32
            )
            sums = torch.empty_like(maxima)
            lse_tile = torch.empty(
                (tile_rows,), device=h_2d.device, dtype=torch.float32
            )
            logp_tile = torch.empty(
                (tile_rows,), device=h_2d.device, dtype=torch.float32
            )
            bias_c = (
                bias.to(torch.float32)
                if (bias is not None and bias.dtype != torch.float32)
                else bias
            )

            for s in range(0, n_valid, chunk_size):
                e = min(n_valid, s + chunk_size)
                c_len = e - s
                t_c = t_work[s:e]
                w_c = w_work[s:e]
                h_c = h_work[s:e]
                h_w = h_c if h_c.dtype == weight.dtype else h_c.to(weight.dtype)
                io_slice = buf_io[:c_len]
                torch.mm(h_w, w_t, out=io_slice)

                lse_c = lse_tile[:c_len]
                lp_c = logp_tile[:c_len]
                _triton_lse_and_logp(
                    io_slice,
                    bias_c,
                    t_c,
                    maxima[: c_len * parts],
                    sums[: c_len * parts],
                    lse_c,
                    lp_c,
                    ignore_index,
                    softcap_val,
                    inv_softcap,
                    use_softcap,
                )
                loss_acc = loss_acc - (lp_c * w_c).sum()

                if need_grad:
                    row_scales = -(w_c * inv_valid_t)
                    _triton_softmax_grad_inplace(
                        io_slice,
                        bias_c,
                        t_c,
                        lse_c,
                        row_scales,
                        softcap_val,
                        inv_softcap,
                        use_softcap,
                    )
                    if grad_b is not None:
                        grad_b.add_(io_slice.sum(dim=0, dtype=torch.float32))
                    if grad_h_work is not None:
                        if h_work.dtype == weight.dtype:
                            torch.mm(io_slice, weight, out=grad_h_work[s:e])
                        else:
                            grad_h_work[s:e] = (io_slice @ weight).to(h_work.dtype)
                    if grad_w is not None:
                        grad_w.add_((io_slice.t() @ h_w).float())

            del maxima, sums, lse_tile, logp_tile, buf_io
        else:
            buf_fp32 = (
                buf_io
                if same_fp32
                else torch.empty(
                    (tile_rows, vocab_size), device=h_2d.device, dtype=torch.float32
                )
            )
            buf_cap = (
                torch.empty(
                    (tile_rows, vocab_size), device=h_2d.device, dtype=torch.float32
                )
                if (need_grad and use_softcap)
                else None
            )
            neg_ones = torch.full(
                (tile_rows, 1), -1.0, device=h_2d.device, dtype=torch.float32
            )

            for s in range(0, n_valid, chunk_size):
                e = min(n_valid, s + chunk_size)
                c_len = e - s
                t_c = t_work[s:e]
                w_c = w_work[s:e]
                h_c = h_work[s:e]
                h_w = h_c if h_c.dtype == weight.dtype else h_c.to(weight.dtype)
                io_slice = buf_io[:c_len]
                torch.mm(h_w, w_t, out=io_slice)

                z = io_slice if same_fp32 else buf_fp32[:c_len].copy_(io_slice)
                if bias is not None:
                    z.add_(bias.float().unsqueeze(0))
                if use_softcap:
                    z.mul_(inv_softcap).tanh_()
                    if need_grad and buf_cap is not None:
                        cap_deriv = buf_cap[:c_len]
                        torch.mul(z, z, out=cap_deriv)
                        cap_deriv.neg_().add_(1.0)
                    z.mul_(softcap_val)
                lse = torch.logsumexp(z, dim=-1)
                safe_t = t_c.clamp(min=0)
                gold_z = z.gather(1, safe_t.unsqueeze(1)).squeeze(1)
                loss_acc = loss_acc + ((lse - gold_z) * w_c).sum()

                if need_grad:
                    z.sub_(lse.unsqueeze(1)).exp_()
                    z.scatter_add_(1, safe_t.unsqueeze(1), neg_ones[:c_len])
                    z.mul_((w_c * inv_valid_t).unsqueeze(1))
                    if use_softcap and buf_cap is not None:
                        z.mul_(buf_cap[:c_len])

                    if grad_b is not None:
                        grad_b.add_(z.sum(dim=0))
                    z_cast = z if same_fp32 else io_slice.copy_(z)
                    if grad_h_work is not None:
                        if h_work.dtype == weight.dtype:
                            torch.mm(z_cast, weight, out=grad_h_work[s:e])
                        else:
                            grad_h_work[s:e] = (z_cast @ weight).to(h_work.dtype)
                    if grad_w is not None:
                        grad_w.add_((z_cast.t() @ h_w).float())

            del buf_cap, buf_fp32, buf_io

        if grad_h_work is not None and compacted:
            grad_h = torch.zeros_like(h_2d)
            grad_h.index_copy_(0, keep, grad_h_work)
        else:
            grad_h = grad_h_work

        ctx.save_for_backward(
            grad_h,
            grad_w.to(weight.dtype) if grad_w is not None else None,
            grad_b.to(bias.dtype)
            if (grad_b is not None and bias is not None)
            else None,
        )
        ctx.orig_shape = orig_shape
        return loss_acc * inv_valid_t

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
        return out_h, out_w, out_b, None, None, None, None, None, None


def chunked_linear_cross_entropy(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    bias: Tensor | None = None,
    ignore_index: int = -100,
    chunk_size: int = 1024,
    token_weights: Tensor | None = None,
    logit_softcap: float | None = None,
    *,
    backend: str = "auto",
) -> Tensor:
    """Compute (optionally payload-weighted and tanh-softcapped) cross-entropy over [..., D] @ [V, D]^T.

    The vocabulary is processed in preallocated tiles.
    """
    return _ChunkedLinearCE.apply(
        hidden,
        weight,
        bias,
        targets,
        token_weights,
        ignore_index,
        chunk_size,
        logit_softcap,
        backend,
    )


class _ChunkedTokenLogprobs(torch.autograd.Function):
    """Per-token log-probabilities log pi(y_t | x, y_<t) without materializing [N, V] logits."""

    @staticmethod
    def forward(
        ctx,
        hidden: Tensor,
        weight: Tensor,
        targets: Tensor,
        ignore_index: int,
        chunk_size: int,
        logit_softcap: float | None,
        backend: str,
    ) -> Tensor:
        orig_shape = hidden.shape[:-1]
        d_model = hidden.shape[-1]
        vocab_size = weight.shape[0]
        h_2d = hidden.reshape(-1, d_model)
        t_1d = targets.reshape(-1)
        n_rows = h_2d.shape[0]

        logp_out = torch.zeros((n_rows,), device=h_2d.device, dtype=torch.float32)
        keep = (t_1d != ignore_index).nonzero(as_tuple=True)[0]
        n_valid = int(keep.numel())
        compacted = 0 < n_valid < n_rows
        h_work = h_2d.index_select(0, keep) if compacted else h_2d
        t_work = t_1d.index_select(0, keep) if compacted else t_1d
        if n_valid > 0:
            _check_targets(t_work, vocab_size)
        lse_saved = torch.zeros((n_valid,), device=h_2d.device, dtype=torch.float32)

        if n_valid > 0:
            logp_work = torch.empty((n_valid,), device=h_2d.device, dtype=torch.float32)
            tile_rows = min(n_valid, chunk_size)
            same_fp32 = weight.dtype == torch.float32
            use_softcap = logit_softcap is not None and float(logit_softcap) > 0.0
            softcap_val = float(logit_softcap) if use_softcap else 0.0
            inv_softcap = (1.0 / softcap_val) if use_softcap else 0.0
            use_triton = _resolve_triton_path(weight, vocab_size, backend)

            buf_io = torch.empty(
                (tile_rows, vocab_size), device=h_2d.device, dtype=weight.dtype
            )
            w_t = weight.t()

            if use_triton:
                parts = triton.cdiv(vocab_size, _TRITON_BLOCK_V)
                maxima = torch.empty(
                    (tile_rows * parts,), device=h_2d.device, dtype=torch.float32
                )
                sums = torch.empty_like(maxima)
                for s in range(0, n_valid, chunk_size):
                    e = min(n_valid, s + chunk_size)
                    c_len = e - s
                    h_c = h_work[s:e]
                    h_w = h_c if h_c.dtype == weight.dtype else h_c.to(weight.dtype)
                    io_slice = buf_io[:c_len]
                    torch.mm(h_w, w_t, out=io_slice)
                    _triton_lse_and_logp(
                        io_slice,
                        None,
                        t_work[s:e],
                        maxima[: c_len * parts],
                        sums[: c_len * parts],
                        lse_saved[s:e],
                        logp_work[s:e],
                        ignore_index,
                        softcap_val,
                        inv_softcap,
                        use_softcap,
                    )
                del maxima, sums
            else:
                buf_fp32 = (
                    buf_io
                    if same_fp32
                    else torch.empty(
                        (tile_rows, vocab_size), device=h_2d.device, dtype=torch.float32
                    )
                )
                for s in range(0, n_valid, chunk_size):
                    e = min(n_valid, s + chunk_size)
                    c_len = e - s
                    t_c = t_work[s:e]
                    h_c = h_work[s:e]
                    h_w = h_c if h_c.dtype == weight.dtype else h_c.to(weight.dtype)
                    io_slice = buf_io[:c_len]
                    torch.mm(h_w, w_t, out=io_slice)
                    z = io_slice if same_fp32 else buf_fp32[:c_len].copy_(io_slice)
                    if use_softcap:
                        z.mul_(inv_softcap).tanh_().mul_(softcap_val)

                    lse = torch.logsumexp(z, dim=-1)
                    safe_t = t_c.clamp(min=0)
                    gold_z = z.gather(1, safe_t.unsqueeze(1)).squeeze(1)
                    lse_saved[s:e] = lse
                    logp_work[s:e] = gold_z - lse
                del buf_fp32

            del buf_io
            if compacted:
                logp_out.index_copy_(0, keep, logp_work)
            else:
                logp_out = logp_work
        else:
            use_triton = False

        ctx.save_for_backward(
            h_work, weight, t_work, lse_saved, keep if compacted else None
        )
        ctx.orig_shape = orig_shape
        ctx.n_rows = n_rows
        ctx.n_valid = n_valid
        ctx.compacted = compacted
        ctx.ignore_index = ignore_index
        ctx.chunk_size = chunk_size
        ctx.logit_softcap = logit_softcap
        ctx.use_triton = use_triton
        return logp_out.reshape(*orig_shape)

    @staticmethod
    def backward(ctx, grad_logp: Tensor):
        h_work, weight, t_work, lse_saved, keep = ctx.saved_tensors
        need_gh = bool(ctx.needs_input_grad[0])
        need_gw = bool(ctx.needs_input_grad[1])
        if not (need_gh or need_gw):
            return None, None, None, None, None, None, None

        n_rows = ctx.n_rows
        n_valid = ctx.n_valid
        d_model = h_work.shape[-1]
        vocab_size = weight.shape[0]
        chunk_size = ctx.chunk_size
        logit_softcap = ctx.logit_softcap
        use_softcap = logit_softcap is not None and float(logit_softcap) > 0.0
        softcap_val = float(logit_softcap) if use_softcap else 0.0
        inv_softcap = (1.0 / softcap_val) if use_softcap else 0.0
        g_all = grad_logp.reshape(-1).float()
        g_work = (
            g_all.index_select(0, keep)
            if (ctx.compacted and keep is not None)
            else g_all
        )

        grad_h_work = torch.zeros_like(h_work) if (need_gh and n_valid > 0) else None
        grad_w = torch.zeros_like(weight, dtype=torch.float32) if need_gw else None

        if n_valid > 0:
            tile_rows = min(n_valid, chunk_size)
            same_fp32 = weight.dtype == torch.float32
            buf_io = torch.empty(
                (tile_rows, vocab_size), device=h_work.device, dtype=weight.dtype
            )
            w_t = weight.t()

            if ctx.use_triton:
                for s in range(0, n_valid, chunk_size):
                    e = min(n_valid, s + chunk_size)
                    c_len = e - s
                    h_c = h_work[s:e]
                    h_w = h_c if h_c.dtype == weight.dtype else h_c.to(weight.dtype)
                    io_slice = buf_io[:c_len]
                    torch.mm(h_w, w_t, out=io_slice)
                    _triton_softmax_grad_inplace(
                        io_slice,
                        None,
                        t_work[s:e],
                        lse_saved[s:e],
                        g_work[s:e],
                        softcap_val,
                        inv_softcap,
                        use_softcap,
                    )
                    if grad_h_work is not None:
                        if h_work.dtype == weight.dtype:
                            torch.mm(io_slice, weight, out=grad_h_work[s:e])
                        else:
                            grad_h_work[s:e] = (io_slice @ weight).to(h_work.dtype)
                    if grad_w is not None:
                        grad_w.add_((io_slice.t() @ h_w).float())
            else:
                buf_fp32 = (
                    buf_io
                    if same_fp32
                    else torch.empty(
                        (tile_rows, vocab_size),
                        device=h_work.device,
                        dtype=torch.float32,
                    )
                )
                buf_cap = (
                    torch.empty(
                        (tile_rows, vocab_size),
                        device=h_work.device,
                        dtype=torch.float32,
                    )
                    if use_softcap
                    else None
                )
                pos_ones = torch.ones(
                    (tile_rows, 1), device=h_work.device, dtype=torch.float32
                )

                for s in range(0, n_valid, chunk_size):
                    e = min(n_valid, s + chunk_size)
                    c_len = e - s
                    t_c = t_work[s:e]
                    g_c = g_work[s:e]
                    h_c = h_work[s:e]
                    h_w = h_c if h_c.dtype == weight.dtype else h_c.to(weight.dtype)
                    io_slice = buf_io[:c_len]
                    torch.mm(h_w, w_t, out=io_slice)
                    z = io_slice if same_fp32 else buf_fp32[:c_len].copy_(io_slice)
                    if use_softcap and buf_cap is not None:
                        z.mul_(inv_softcap).tanh_()
                        cap_deriv = buf_cap[:c_len]
                        torch.mul(z, z, out=cap_deriv)
                        cap_deriv.neg_().add_(1.0)
                        z.mul_(softcap_val)

                    z.sub_(lse_saved[s:e].unsqueeze(1)).exp_().neg_()
                    safe_t = t_c.clamp(min=0)
                    z.scatter_add_(1, safe_t.unsqueeze(1), pos_ones[:c_len])
                    z.mul_(g_c.unsqueeze(1))
                    if use_softcap and buf_cap is not None:
                        z.mul_(buf_cap[:c_len])

                    z_cast = z if same_fp32 else io_slice.copy_(z)
                    if grad_h_work is not None:
                        if h_work.dtype == weight.dtype:
                            torch.mm(z_cast, weight, out=grad_h_work[s:e])
                        else:
                            grad_h_work[s:e] = (z_cast @ weight).to(h_work.dtype)
                    if grad_w is not None:
                        grad_w.add_((z_cast.t() @ h_w).float())
                del buf_cap, buf_fp32

            del buf_io

        if need_gh:
            if n_valid == 0:
                grad_h = torch.zeros(
                    (n_rows, d_model), device=h_work.device, dtype=h_work.dtype
                )
            elif ctx.compacted and keep is not None and grad_h_work is not None:
                grad_h = torch.zeros(
                    (n_rows, d_model), device=h_work.device, dtype=h_work.dtype
                )
                grad_h.index_copy_(0, keep, grad_h_work)
            else:
                grad_h = grad_h_work
        else:
            grad_h = None

        out_h = grad_h.reshape(*ctx.orig_shape, d_model) if grad_h is not None else None
        out_w = grad_w.to(weight.dtype) if grad_w is not None else None
        return out_h, out_w, None, None, None, None, None


def chunked_token_logprobs(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    ignore_index: int = -100,
    chunk_size: int = 1024,
    logit_softcap: float | None = None,
    *,
    backend: str = "auto",
    temperature: float = 1.0,
) -> Tensor:
    """Return per-token log-probabilities [...,] in preallocated tiles (0 [N, V] allocation, 0 tile syncs).

    `temperature` scores log_softmax(softcap(h @ W^T) / T), the distribution a sampler at temperature T
    draws from (TRL's `selective_log_softmax(logits / temperature)`).
    """
    temperature = float(temperature)
    if not temperature > 0.0:
        raise ValueError(f"chunked_token_logprobs needs temperature > 0, got {temperature}")
    if temperature != 1.0:
        # cap_s(z) / T == cap_{s/T}(z / T) and z / T == (h / T) @ W^T, so the tiled kernel stays unchanged
        # and autograd carries the 1/T factor through the hidden-state scaling.
        hidden = hidden / temperature
        if logit_softcap is not None and float(logit_softcap) > 0.0:
            logit_softcap = float(logit_softcap) / temperature
    return _ChunkedTokenLogprobs.apply(
        hidden, weight, targets, ignore_index, chunk_size, logit_softcap, backend
    )


def _mm_fp32(a: Tensor, b_t: Tensor, out: Tensor) -> None:
    """a @ b_t into an fp32 `out`. On CUDA the half-precision GEMM keeps its fp32 sums instead of rounding them."""
    if a.dtype == torch.float32:
        torch.mm(a, b_t, out=out)
    elif a.is_cuda:
        torch.mm(a, b_t, torch.float32, out=out)
    else:
        torch.mm(a.float(), b_t.float(), out=out)


def _project_fp32(h: Tensor, w_t: Tensor, out: Tensor) -> None:
    """h @ w_t into an fp32 `out`. An fp32 h over a half-precision head goes in two parts, so no bits of it are lost."""
    part = h.to(w_t.dtype)
    _mm_fp32(part, w_t, out)
    if h.dtype != w_t.dtype and h.dtype == torch.float32:
        out.add_((h - part).to(w_t.dtype) @ w_t)


class _ChunkedFrozenHeadLogprobs(torch.autograd.Function):
    """Single-forward-pass log-probabilities + unit hidden derivative for a frozen vocabulary head.

    Eliminates the backward recompute GEMM (3 -> 2 vocab matmuls per token) by computing
    local_grad_h = ((1[col == target] - prob) * cap_deriv) @ W while W is hot in cache during forward.
    """

    @staticmethod
    def forward(
        ctx,
        hidden: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        targets: Tensor,
        ignore_index: int,
        chunk_size: int,
        logit_softcap: float | None,
        backend: str,
        fp32_logits: bool = False,
    ) -> Tensor:
        if weight.requires_grad or (bias is not None and bias.requires_grad):
            raise ValueError(
                "chunked_frozen_head_logprobs requires a frozen weight (and bias)"
            )

        orig_shape = hidden.shape[:-1]
        d_model = hidden.shape[-1]
        vocab_size = weight.shape[0]
        h_2d = hidden.reshape(-1, d_model)
        t_1d = targets.reshape(-1)
        n_rows = h_2d.shape[0]
        need_gh = bool(ctx.needs_input_grad[0])

        logp_out = torch.zeros((n_rows,), device=h_2d.device, dtype=torch.float32)
        keep = (t_1d != ignore_index).nonzero(as_tuple=True)[0]
        n_valid = int(keep.numel())
        compacted = 0 < n_valid < n_rows
        h_work = h_2d.index_select(0, keep) if compacted else h_2d
        t_work = t_1d.index_select(0, keep) if compacted else t_1d
        if n_valid > 0:
            _check_targets(t_work, vocab_size)
        local_grad_work = (
            torch.zeros_like(h_work) if (need_gh and n_valid > 0) else None
        )

        if n_valid > 0:
            logp_work = torch.empty((n_valid,), device=h_2d.device, dtype=torch.float32)
            tile_rows = min(n_valid, chunk_size)
            logit_dtype = torch.float32 if fp32_logits else weight.dtype
            same_fp32 = logit_dtype == torch.float32
            use_softcap = logit_softcap is not None and float(logit_softcap) > 0.0
            softcap_val = float(logit_softcap) if use_softcap else 0.0
            inv_softcap = (1.0 / softcap_val) if use_softcap else 0.0
            use_triton = _resolve_triton_path(weight, vocab_size, backend) and (
                bias is None or bias.is_contiguous()
            )

            buf_io = torch.empty(
                (tile_rows, vocab_size), device=h_2d.device, dtype=logit_dtype
            )
            w_t = weight.t()

            if use_triton:
                parts = triton.cdiv(vocab_size, _TRITON_BLOCK_V)
                maxima = torch.empty(
                    (tile_rows * parts,), device=h_2d.device, dtype=torch.float32
                )
                sums = torch.empty_like(maxima)
                lse_tile = torch.empty(
                    (tile_rows,), device=h_2d.device, dtype=torch.float32
                )
                bias_c = (
                    bias.to(torch.float32)
                    if (bias is not None and bias.dtype != torch.float32)
                    else bias
                )
                unit_scales = torch.ones(
                    (tile_rows,), device=h_2d.device, dtype=torch.float32
                )

                for s in range(0, n_valid, chunk_size):
                    e = min(n_valid, s + chunk_size)
                    c_len = e - s
                    t_c = t_work[s:e]
                    h_c = h_work[s:e]
                    io_slice = buf_io[:c_len]
                    if fp32_logits:
                        _project_fp32(h_c, w_t, io_slice)
                    else:
                        torch.mm(h_c.to(weight.dtype), w_t, out=io_slice)

                    lse_c = lse_tile[:c_len]
                    _triton_lse_and_logp(
                        io_slice,
                        bias_c,
                        t_c,
                        maxima[: c_len * parts],
                        sums[: c_len * parts],
                        lse_c,
                        logp_work[s:e],
                        ignore_index,
                        softcap_val,
                        inv_softcap,
                        use_softcap,
                    )
                    if local_grad_work is not None:
                        _triton_softmax_grad_inplace(
                            io_slice,
                            bias_c,
                            t_c,
                            lse_c,
                            unit_scales[:c_len],
                            softcap_val,
                            inv_softcap,
                            use_softcap,
                        )
                        dz = io_slice.to(weight.dtype)
                        if h_work.dtype == weight.dtype:
                            torch.mm(dz, weight, out=local_grad_work[s:e])
                        else:
                            local_grad_work[s:e] = (dz @ weight).to(h_work.dtype)

                del maxima, sums, lse_tile
            else:
                buf_fp32 = (
                    buf_io
                    if same_fp32
                    else torch.empty(
                        (tile_rows, vocab_size), device=h_2d.device, dtype=torch.float32
                    )
                )
                buf_cap = (
                    torch.empty(
                        (tile_rows, vocab_size), device=h_2d.device, dtype=torch.float32
                    )
                    if (need_gh and use_softcap)
                    else None
                )
                pos_ones = torch.ones(
                    (tile_rows, 1), device=h_2d.device, dtype=torch.float32
                )

                for s in range(0, n_valid, chunk_size):
                    e = min(n_valid, s + chunk_size)
                    c_len = e - s
                    t_c = t_work[s:e]
                    h_c = h_work[s:e]
                    io_slice = buf_io[:c_len]
                    if fp32_logits:
                        _project_fp32(h_c, w_t, io_slice)
                    else:
                        torch.mm(h_c.to(weight.dtype), w_t, out=io_slice)

                    z = io_slice if same_fp32 else buf_fp32[:c_len].copy_(io_slice)
                    if bias is not None:
                        z.add_(bias.float().unsqueeze(0))
                    if use_softcap:
                        z.mul_(inv_softcap).tanh_()
                        if local_grad_work is not None and buf_cap is not None:
                            cap_deriv = buf_cap[:c_len]
                            torch.mul(z, z, out=cap_deriv)
                            cap_deriv.neg_().add_(1.0)
                        z.mul_(softcap_val)

                    lse = torch.logsumexp(z, dim=-1)
                    safe_t = t_c.clamp(min=0)
                    gold_z = z.gather(1, safe_t.unsqueeze(1)).squeeze(1)
                    logp_work[s:e] = gold_z - lse

                    if local_grad_work is not None:
                        z.sub_(lse.unsqueeze(1)).exp_().neg_()
                        z.scatter_add_(1, safe_t.unsqueeze(1), pos_ones[:c_len])
                        if use_softcap and buf_cap is not None:
                            z.mul_(buf_cap[:c_len])
                        z_cast = z.to(weight.dtype) if same_fp32 else io_slice.copy_(z)
                        if h_work.dtype == weight.dtype:
                            torch.mm(z_cast, weight, out=local_grad_work[s:e])
                        else:
                            local_grad_work[s:e] = (z_cast @ weight).to(h_work.dtype)

                del buf_cap, buf_fp32

            del buf_io
            if compacted:
                logp_out.index_copy_(0, keep, logp_work)
            else:
                logp_out = logp_work

        if need_gh:
            if n_valid == 0:
                local_grad_h = torch.zeros_like(h_2d)
            elif compacted and local_grad_work is not None:
                local_grad_h = torch.zeros_like(h_2d)
                local_grad_h.index_copy_(0, keep, local_grad_work)
            else:
                local_grad_h = local_grad_work
        else:
            local_grad_h = None

        ctx.save_for_backward(local_grad_h)
        ctx.orig_shape = orig_shape
        ctx.d_model = d_model
        return logp_out.reshape(*orig_shape)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_logp: Tensor):
        (local_grad_h,) = ctx.saved_tensors
        if local_grad_h is None:
            return (None,) * 9
        g = grad_logp.reshape(-1, 1).float()
        out_h = (
            (g * local_grad_h.float())
            .to(local_grad_h.dtype)
            .reshape(*ctx.orig_shape, ctx.d_model)
        )
        return (out_h, *(None,) * 8)


def chunked_frozen_head_logprobs(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    bias: Tensor | None = None,
    ignore_index: int = -100,
    chunk_size: int = 1024,
    logit_softcap: float | None = None,
    *,
    backend: str = "auto",
    fp32_logits: bool = False,
) -> Tensor:
    """Single-pass per-token log-probabilities + precomputed unit hidden gradient for a frozen head.

    With `fp32_logits` a bf16 head keeps the logits in fp32, without an fp32 copy of its weight. fp32 hidden states then
    count in full too, for a second GEMM.
    """
    return _ChunkedFrozenHeadLogprobs.apply(
        hidden, weight, bias, targets, ignore_index, chunk_size, logit_softcap, backend, fp32_logits
    )
