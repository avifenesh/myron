"""Cross-tokenizer span-aligned Hybrid Universal Logit Distillation (ULD) kernel."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

from myron.backends.torch_cuda.kernels.chunked_head import chunked_linear_cross_entropy


@dataclass(frozen=True)
class AlignedSpan:
    t_start: int
    t_end: int
    s_start: int
    s_end: int


@dataclass(frozen=True)
class ULDLossOutput:
    total_loss: Tensor
    ce_loss: Tensor
    matched_kl_loss: Tensor
    ot_l1_loss: Tensor
    num_aligned_spans: int


def align_token_byte_spans(
    teacher_byte_lens: Sequence[int],
    student_byte_lens: Sequence[int],
) -> list[AlignedSpan]:
    """Two-pointer O(T_t + T_s) minimal synchronized UTF-8 byte-boundary span partitioner."""
    n_t = len(teacher_byte_lens)
    n_s = len(student_byte_lens)
    if n_t == 0 or n_s == 0:
        return []
    if sum(teacher_byte_lens) != sum(student_byte_lens):
        raise ValueError(
            f"Teacher ({sum(teacher_byte_lens)} B) and student ({sum(student_byte_lens)} B) "
            "token byte lengths do not cover the same UTF-8 byte length"
        )

    spans: list[AlignedSpan] = []
    ti = 0
    si = 0
    t0 = 0
    s0 = 0
    t_bytes = 0
    s_bytes = 0

    while ti < n_t and si < n_s:
        if t_bytes == 0 and s_bytes == 0:
            t0, s0 = ti, si
            t_bytes += int(teacher_byte_lens[ti])
            ti += 1
            s_bytes += int(student_byte_lens[si])
            si += 1
        elif t_bytes < s_bytes:
            t_bytes += int(teacher_byte_lens[ti])
            ti += 1
        elif s_bytes < t_bytes:
            s_bytes += int(student_byte_lens[si])
            si += 1

        # Handle zero-byte special markers cleanly before sealing synchronized boundary
        while ti < n_t and teacher_byte_lens[ti] == 0:
            ti += 1
        while si < n_s and student_byte_lens[si] == 0:
            si += 1

        if t_bytes == s_bytes and t_bytes > 0:
            spans.append(AlignedSpan(t_start=t0, t_end=ti, s_start=s0, s_end=si))
            t_bytes = 0
            s_bytes = 0

    if t_bytes != 0 or s_bytes != 0 or ti < n_t or si < n_s:
        spans.append(AlignedSpan(t_start=t0, t_end=n_t, s_start=s0, s_end=n_s))

    return spans


def build_vocab_overlap_table(
    teacher_piece_to_id: Mapping[bytes | str, int],
    student_piece_to_id: Mapping[bytes | str, int],
    teacher_vocab_size: int,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Build int64[V_teacher] lookup mapping exact shared surface pieces to student token IDs (-1 if unmatched)."""
    norm_student: dict[bytes, int] = {}
    for piece, sid in student_piece_to_id.items():
        key = piece.encode("utf-8") if isinstance(piece, str) else bytes(piece)
        norm_student[key] = int(sid)

    table = torch.full((teacher_vocab_size,), -1, dtype=torch.int64)
    for piece, tid in teacher_piece_to_id.items():
        if 0 <= int(tid) < teacher_vocab_size:
            key = piece.encode("utf-8") if isinstance(piece, str) else bytes(piece)
            if key in norm_student:
                table[int(tid)] = norm_student[key]
    return table.to(device=device)


def _span_rows(
    aligned_spans: Sequence[AlignedSpan] | Sequence[Sequence[AlignedSpan]],
    batch_size: int,
) -> list[Sequence[AlignedSpan]]:
    """Normalise spans to one list per batch row (a flat list is only valid for batch size 1)."""
    spans = list(aligned_spans)
    if not spans or isinstance(spans[0], AlignedSpan):
        if batch_size != 1:
            raise ValueError(
                f"aligned_spans is a flat span list but the batch has {batch_size} rows; "
                "pass one span list per batch row"
            )
        return [spans]  # type: ignore[list-item]
    if len(spans) != batch_size:
        raise ValueError(f"aligned_spans has {len(spans)} span lists for a batch of {batch_size} rows")
    return spans  # type: ignore[return-value]


def hybrid_cross_tokenizer_uld_loss(
    student_hidden: Tensor,
    student_lm_head: Tensor,
    student_targets: Tensor,
    aligned_spans: Sequence[AlignedSpan] | Sequence[Sequence[AlignedSpan]],
    teacher_topk_ids: Tensor,
    teacher_topk_logprobs: Tensor,
    teacher_tail_prob: Tensor,
    t2s_vocab_map: Tensor,
    alpha_uld: float = 0.6,
    matched_weight: float = 1.0,
    unmatched_ot_weight: float = 0.5,
    temperature: float = 1.0,
    ignore_index: int = -100,
    chunk_size: int = 1024,
    logit_softcap: float | None = None,
) -> ULDLossOutput:
    """Tiled Hybrid ULD loss: works online or from offline Top-K shards with 0 [N, V] allocation.

    Layout: `student_hidden` is the backbone output on `student_ids[:, :-1]`, so student row r
    predicts student token r+1 (`student_targets[r]`). Teacher rows follow the same convention on
    the teacher's own tokens. Tensors are [B, R, ...] or flat [R, ...] for a single sequence.
    `aligned_spans` are in token coordinates (from `align_token_byte_spans`): one list per batch
    row, or a flat list when B == 1.

    1. All valid student tokens receive chunked hard-label CE anchor ((1 - alpha_uld) * CE).
    2. A span starting at teacher token t_start and student token s_start begins at the same
       byte, so teacher row t_start-1 and student row s_start-1 condition on the same UTF-8
       prefix and both predict the span's first token. At each such pair we evaluate:
         - Matched Term: exact token-mapped KL over shared vocabulary pieces in Top-K, plus the
           complement-mass bucket.
         - Unmatched OT Term: sorted-probability Wasserstein-1 / L1 alignment over Top-K + tail mass.
       Spans that start at token 0 have no previous row and are skipped; so are spans whose
       student target (the span's first student token) is `ignore_index`.
    """
    k_top = teacher_topk_ids.shape[-1]
    if student_hidden.dim() == 3:
        bsz, s_rows = int(student_hidden.shape[0]), int(student_hidden.shape[1])
    else:
        bsz, s_rows = 1, int(student_hidden.shape[0])
    if teacher_topk_ids.dim() == 3:
        if int(teacher_topk_ids.shape[0]) != bsz:
            raise ValueError(f"teacher batch {teacher_topk_ids.shape[0]} != student batch {bsz}")
        t_rows = int(teacher_topk_ids.shape[1])
    else:
        if bsz != 1:
            raise ValueError("flat teacher tensors are only valid for batch size 1; pass [B, R, K]")
        t_rows = int(teacher_topk_ids.shape[0])
    per_row_spans = _span_rows(aligned_spans, bsz)

    h_2d = student_hidden.reshape(-1, student_hidden.shape[-1])
    t_1d = student_targets.reshape(-1)
    teacher_topk_ids = teacher_topk_ids.reshape(-1, k_top)
    teacher_topk_logprobs = teacher_topk_logprobs.reshape(-1, k_top)
    teacher_tail_prob = teacher_tail_prob.reshape(-1)

    ce_loss = chunked_linear_cross_entropy(
        h_2d,
        student_lm_head,
        t_1d,
        ignore_index=ignore_index,
        chunk_size=chunk_size,
        logit_softcap=logit_softcap,
    )

    s_list: list[int] = []
    t_list: list[int] = []
    for b, spans in enumerate(per_row_spans):
        for sp in spans:
            s_row, t_row = sp.s_start - 1, sp.t_start - 1
            if s_row < 0 or t_row < 0 or s_row >= s_rows or t_row >= t_rows:
                continue
            s_list.append(b * s_rows + s_row)
            t_list.append(b * t_rows + t_row)
    if s_list:
        s_cand = torch.tensor(s_list, dtype=torch.int64)
        keep = (t_1d.index_select(0, s_cand.to(t_1d.device)) != ignore_index).cpu()
        s_list = s_cand[keep].tolist()
        t_list = torch.tensor(t_list, dtype=torch.int64)[keep].tolist()
    if not s_list:
        z0 = ce_loss.new_zeros(())
        return ULDLossOutput(
            total_loss=ce_loss,
            ce_loss=ce_loss.detach(),
            matched_kl_loss=z0,
            ot_l1_loss=z0,
            num_aligned_spans=0,
        )

    s_indices = torch.tensor(s_list, device=h_2d.device, dtype=torch.int64)
    t_indices = torch.tensor(t_list, device=teacher_topk_ids.device, dtype=torch.int64)

    h_sync = h_2d.index_select(0, s_indices)  # [S, D]
    t_ids_sync = teacher_topk_ids.index_select(0, t_indices).to(h_2d.device)  # [S, K]
    t_lp_sync = teacher_topk_logprobs.index_select(0, t_indices).to(h_2d.device).float()  # [S, K]
    t_tail_sync = teacher_tail_prob.index_select(0, t_indices).to(h_2d.device).float().clamp(0.0, 1.0)

    n_sync = h_sync.shape[0]
    vocab_s = student_lm_head.shape[0]
    inv_temp = 1.0 / temperature

    matched_acc = h_2d.new_zeros((), dtype=torch.float32)
    ot_acc = h_2d.new_zeros((), dtype=torch.float32)

    for s0 in range(0, n_sync, chunk_size):
        e0 = min(n_sync, s0 + chunk_size)
        h_c = h_sync[s0:e0]
        tid_c = t_ids_sync[s0:e0]
        tlp_c = t_lp_sync[s0:e0]
        ptail_c = t_tail_sync[s0:e0]

        z_c = F.linear(h_c.to(student_lm_head.dtype), student_lm_head).float()
        if logit_softcap is not None and float(logit_softcap) > 0.0:
            sc = float(logit_softcap)
            z_c = torch.tanh(z_c / sc) * sc
        u_c = z_c * inv_temp if temperature != 1.0 else z_c
        lse_c = torch.logsumexp(u_c, dim=-1, keepdim=True)  # [C, 1]

        p_topk = torch.exp(tlp_c.clamp(min=-80.0))  # [C, K]
        p_sorted, _ = torch.sort(p_topk, dim=-1, descending=True)

        # 1. Matched Vocabulary Term with Exact Unmatched-Complement Mass Conservation:
        #    (p_{k in M}, 1 - m_T) || (q_{pi(k) in M}, 1 - m_S) prevents subset mass collapse (m_S -> 1 > m_T)!
        mapped_s_ids = t2s_vocab_map[tid_c]  # [C, K], -1 where unmatched
        is_matched = mapped_s_ids >= 0
        safe_s_ids = mapped_s_ids.clamp(min=0, max=vocab_s - 1)
        logq_mapped = u_c.gather(1, safe_s_ids) - lse_c  # [C, K]
        q_mapped = torch.exp(logq_mapped.clamp(min=-80.0))

        p_matched = torch.where(is_matched, p_topk, torch.zeros_like(p_topk))
        q_matched = torch.where(is_matched, q_mapped, torch.zeros_like(q_mapped))
        m_t = p_matched.sum(dim=-1).clamp(min=0.0, max=1.0)
        m_s = q_matched.sum(dim=-1).clamp(min=0.0, max=1.0 - 1e-7)
        rem_t = (1.0 - m_t).clamp(min=0.0, max=1.0)
        rem_s = (1.0 - m_s).clamp(min=1e-7, max=1.0)

        matched_kl_tokens = torch.where(
            is_matched,
            p_topk * (tlp_c - logq_mapped),
            torch.zeros_like(p_topk),
        ).sum(dim=-1)
        complement_kl = torch.where(
            rem_t > 1e-8,
            rem_t * (torch.log(rem_t.clamp(min=1e-12)) - torch.log(rem_s)),
            torch.zeros_like(rem_s),
        )
        matched_acc = matched_acc + (matched_kl_tokens + complement_kl).clamp(min=0.0).sum()

        # 2. Unmatched Optimal-Transport Sorted-Top-K Wasserstein-1 / L1 Term
        top_u, _ = torch.topk(u_c, k=min(k_top, vocab_s), dim=-1)  # [C, K_eff] sorted descending!
        q_sorted = torch.exp((top_u - lse_c).clamp(min=-80.0))
        if q_sorted.shape[1] < k_top:
            q_sorted = F.pad(q_sorted, (0, k_top - q_sorted.shape[1]), value=0.0)
        q_tail = (1.0 - q_sorted.sum(dim=-1)).clamp(min=0.0, max=1.0)

        ot_row = torch.abs(p_sorted - q_sorted).sum(dim=-1) + torch.abs(ptail_c - q_tail)
        ot_acc = ot_acc + ot_row.sum()

    inv_s = 1.0 / float(n_sync)
    matched_mean = matched_acc * inv_s * (temperature * temperature)
    ot_mean = ot_acc * inv_s
    uld_combined = matched_weight * matched_mean + unmatched_ot_weight * ot_mean
    total = (1.0 - alpha_uld) * ce_loss + alpha_uld * uld_combined

    return ULDLossOutput(
        total_loss=total,
        ce_loss=ce_loss.detach(),
        matched_kl_loss=matched_mean.detach(),
        ot_l1_loss=ot_mean.detach(),
        num_aligned_spans=n_sync,
    )
