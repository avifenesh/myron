"""INT32-safe RNN-Transducer loss (CUDA torchaudio + pure-PyTorch fallback) & closed-form <blank> silence loss."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

_INT32_MAX = (1 << 31) - 1


def closed_form_nonspeech_blank_loss(
    joint_u0_logits: Tensor,
    logit_lengths: Tensor,
    blank_id: int = 0,
    per_frame: bool = False,
) -> Tensor:
    """Exact transducer negative log-likelihood on empty-target non-speech clips (U_target == 0).

    For an empty transcript, the only valid transducer alignment across T acoustic frames is
    emitting <blank> at predictor state u = 0 on every active frame 0..T-1:
        L = -sum_{t=0}^{T-1} log_softmax(z_{t, u=0})[blank_id]
    (or divided by T when per_frame=True). Eliminates 4D [B, T, U, V] lattice allocation on
    silence/noise clips while preserving full sequence-level gradient authority against hallucinations.
    """
    if joint_u0_logits.ndim != 3:
        raise ValueError(f"Expected 3D [B, T, V] u=0 logits, got {joint_u0_logits.shape}")
    _, max_t, _ = joint_u0_logits.shape
    z = joint_u0_logits.float()
    lse = torch.logsumexp(z, dim=-1)  # [B, T]
    blank_z = z[:, :, blank_id]  # [B, T]
    frame_nll = lse - blank_z  # [B, T] >= 0

    t_idx = torch.arange(max_t, device=z.device).unsqueeze(0)  # [1, T]
    valid = t_idx < logit_lengths.to(z.device).unsqueeze(1)
    seq_nll = (frame_nll * valid.float()).sum(dim=-1)
    if per_frame:
        lengths_f = logit_lengths.to(z.device).float().clamp(min=1.0)
        seq_nll = seq_nll / lengths_f
    return seq_nll.mean()


def _pure_torch_rnnt_loss_single(
    logits_3d: Tensor,
    targets_1d: Tensor,
    t_len: int,
    u_len: int,
    blank_id: int,
) -> Tensor:
    """Exact log-space forward dynamic-programming RNN-T loss for a single (T, U+1, V) lattice."""
    # logits_3d: [T_max, U_max, V], active slice is [t_len, u_len + 1, V]
    z = logits_3d[:t_len, : u_len + 1, :].float()
    log_probs = F.log_softmax(z, dim=-1)  # [T, U+1, V]
    blank_lp = log_probs[:, :, blank_id]  # [T, U+1]

    # Gather label emission log-probabilities at states u = 0..u_len-1 -> [T, U]
    if u_len > 0:
        tgt_idx = targets_1d[:u_len].long().view(1, u_len, 1).expand(t_len, u_len, 1)
        emit_lp = log_probs[:, :u_len, :].gather(-1, tgt_idx).squeeze(-1)  # [T, U]
    else:
        return -blank_lp[:, 0].sum()

    neg_inf = torch.tensor(-1e30, device=z.device, dtype=torch.float32)
    # Process diagonal anti-diagonals d = t + u for t in [0..t_len-1], u in [0..u_len]
    # Store rows dynamically so autograd differentiates cleanly without in-place mutation errors.
    alpha: list[list[Tensor]] = [[neg_inf for _ in range(u_len + 1)] for _ in range(t_len)]
    alpha[0][0] = z.new_zeros(())

    for t in range(t_len):
        for u in range(u_len + 1):
            if t == 0 and u == 0:
                continue
            terms: list[Tensor] = []
            if t > 0:
                terms.append(alpha[t - 1][u] + blank_lp[t - 1, u])
            if u > 0:
                terms.append(alpha[t][u - 1] + emit_lp[t, u - 1])
            if len(terms) == 1:
                alpha[t][u] = terms[0]
            else:
                alpha[t][u] = torch.logaddexp(terms[0], terms[1])

    total_log_lik = alpha[t_len - 1][u_len] + blank_lp[t_len - 1, u_len]
    return -total_log_lik


def _pure_torch_rnnt_loss_batch(
    logits: Tensor,
    targets: Tensor,
    logit_lengths: Tensor,
    target_lengths: Tensor,
    blank_id: int,
) -> Tensor:
    """Vectorized anti-diagonal O(T + U) forward DP RNN-T loss (summed across batch) for speech clips (U > 0)."""
    bsz = logits.shape[0]
    dev = logits.device
    t_max = int(logit_lengths.max().item())
    u_max = int(target_lengths.max().item())

    z = logits[:, :t_max, : u_max + 1, :].float()
    log_probs = F.log_softmax(z, dim=-1)  # [B, T, U+1, V]
    blank_lp = log_probs[:, :, :, blank_id]  # [B, T, U+1]

    safe_y = targets[:, :u_max].clamp(min=0).long()  # [B, U]
    gather_idx = safe_y.unsqueeze(1).unsqueeze(-1).expand(bsz, t_max, u_max, 1)
    emit_lp = log_probs[:, :, :u_max, :].gather(-1, gather_idx).squeeze(-1)  # [B, T, U]

    neg_inf = torch.full((bsz, 1), -1e30, device=dev, dtype=torch.float32)
    diag_alphas: list[Tensor] = [torch.zeros((bsz, 1), device=dev, dtype=torch.float32)]

    max_diag = (t_max - 1) + u_max
    for d in range(1, max_diag + 1):
        t_start = max(0, d - u_max)
        t_end = min(t_max - 1, d)
        prev_t_start = max(0, (d - 1) - u_max)
        prev_alpha = diag_alphas[d - 1]

        t_idx = torch.arange(t_start, t_end + 1, device=dev, dtype=torch.int64)
        u_idx = d - t_idx
        l_d = int(t_idx.numel())

        # Horizontal blank transition from (t - 1, u) where t > 0
        has_horiz = t_idx > 0
        h_prev_off = (t_idx - 1 - prev_t_start).clamp(min=0)
        h_prev_val = prev_alpha.index_select(1, h_prev_off)
        h_step_lp = blank_lp[:, (t_idx - 1).clamp(min=0), u_idx]
        horiz_term = torch.where(
            has_horiz.unsqueeze(0), h_prev_val + h_step_lp, neg_inf.expand(bsz, l_d)
        )

        # Vertical label emission from (t, u - 1) where u > 0
        has_vert = u_idx > 0
        v_prev_off = (t_idx - prev_t_start).clamp(min=0, max=prev_alpha.shape[1] - 1)
        v_prev_val = prev_alpha.index_select(1, v_prev_off)
        v_step_lp = emit_lp[:, t_idx, (u_idx - 1).clamp(min=0)]
        vert_term = torch.where(
            has_vert.unsqueeze(0), v_prev_val + v_step_lp, neg_inf.expand(bsz, l_d)
        )

        diag_alphas.append(torch.logaddexp(horiz_term, vert_term))

    seq_losses: list[Tensor] = []
    t_list = logit_lengths.tolist()
    u_list = target_lengths.tolist()
    for b in range(bsz):
        tb = int(t_list[b]) - 1
        ub = int(u_list[b])
        db = tb + ub
        t_start_db = max(0, db - u_max)
        term_ll = diag_alphas[db][b, tb - t_start_db] + blank_lp[b, tb, ub]
        seq_losses.append(-term_ll)

    return torch.stack(seq_losses).sum()


def int32_safe_rnnt_loss(
    logits: Tensor,
    targets: Tensor,
    logit_lengths: Tensor,
    target_lengths: Tensor,
    blank_id: int = 0,
    prefer_torchaudio_cuda: bool = True,
) -> Tensor:
    """INT32-safe RNN-T loss splitting giant [B, T, U, V] batches and routing U==0 to closed-form blank loss."""
    if logits.ndim != 4:
        raise ValueError(f"Expected 4D [B, T, U, V] RNN-T joint logits, got {logits.shape}")

    bsz, max_t, max_u, vocab_size = logits.shape
    dev = logits.device
    t_lens = logit_lengths.to(device=dev, dtype=torch.int32)
    u_lens = target_lengths.to(device=dev, dtype=torch.int32)

    nonspeech_mask = u_lens == 0
    speech_mask = u_lens > 0

    losses: list[Tensor] = []
    weights: list[int] = []

    if bool(nonspeech_mask.any().item()):
        ns_idx = torch.where(nonspeech_mask)[0]
        ns_loss = closed_form_nonspeech_blank_loss(
            logits.index_select(0, ns_idx)[:, :, 0, :],
            t_lens.index_select(0, ns_idx),
            blank_id=blank_id,
        )
        losses.append(ns_loss * float(ns_idx.numel()))
        weights.append(int(ns_idx.numel()))

    if bool(speech_mask.any().item()):
        sp_idx = torch.where(speech_mask)[0]
        sp_logits = logits.index_select(0, sp_idx)
        sp_targets = targets.index_select(0, sp_idx).to(device=dev, dtype=torch.int32)
        sp_tlens = t_lens.index_select(0, sp_idx)
        sp_ulens = u_lens.index_select(0, sp_idx)

        # Prevent cuDNN / CUDA Warp-RNNT INT32 element-index overflow by bounding micro-batch size
        elems_per_item = max(1, max_t * max_u * vocab_size)
        max_b = max(1, (_INT32_MAX // 2) // elems_per_item)

        ta_rnnt = None
        if prefer_torchaudio_cuda:
            try:
                import torchaudio.functional as taf  # type: ignore[import-not-found]

                ta_rnnt = taf.rnnt_loss
            except Exception:
                ta_rnnt = None

        n_sp = sp_logits.shape[0]
        t_list, u_list = sp_tlens.tolist(), sp_ulens.tolist()
        for b0 in range(0, n_sp, max_b):
            b1 = min(n_sp, b0 + max_b)
            # torchaudio refuses a lattice or targets longer than the longest clip and transcript of the call.
            t, u = max(t_list[b0:b1]), max(u_list[b0:b1])
            sub_z = sp_logits[b0:b1, :t, : u + 1].float().contiguous()
            sub_y = sp_targets[b0:b1, :u].contiguous()
            sub_tl = sp_tlens[b0:b1].contiguous()
            sub_ul = sp_ulens[b0:b1].contiguous()

            if ta_rnnt is not None:
                sub_loss = ta_rnnt(
                    logits=sub_z,
                    targets=sub_y,
                    logit_lengths=sub_tl,
                    target_lengths=sub_ul,
                    blank=blank_id,
                    reduction="sum",
                )
                losses.append(sub_loss)
            else:
                losses.append(
                    _pure_torch_rnnt_loss_batch(
                        sub_z,
                        sub_y,
                        sub_tl,
                        sub_ul,
                        blank_id=blank_id,
                    )
                )
            weights.append(b1 - b0)

    total_items = max(1, sum(weights))
    return torch.stack(losses).sum() / float(total_items)
