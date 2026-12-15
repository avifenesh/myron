"""Supervise a speech decoder with a frozen head and sparse teacher targets.

The caller aligns both decoders to the SAME next-token labels before projection.
Each row has exactly one language or silence decision. Other masked prompt
positions and padding have target -100. No internal shift or EOS suppression.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from myron.backends.torch_cuda.kernels.shortlist_kl import fused_shortlist_topk_kl


@dataclass(frozen=True)
class SpeechTopK:
    """[batch, time, k] ids and full-vocabulary log probabilities, prior to truncation."""

    ids: Tensor
    log_probs: Tensor


def _valid(hidden: Tensor, weight: Tensor, targets: Tensor, chunk_size: int) -> Tensor:
    if (
        hidden.ndim != 3
        or min(hidden.shape) < 1
        or weight.ndim != 2
        or weight.size(0) == 0
        or weight.size(1) != hidden.size(2)
        or targets.shape != hidden.shape[:2]
        or type(chunk_size) is not int
        or chunk_size < 1
    ):
        raise ValueError(
            "expected nonempty [B,T,D] states, [V,D] projection, [B,T] labels and positive tile size"
        )
    if (
        hidden.dtype not in (torch.float32, torch.bfloat16)
        or weight.dtype != hidden.dtype
    ):
        raise TypeError(
            "use a matching float32 or bfloat16 hidden state and projection"
        )
    if targets.dtype != torch.long:
        raise TypeError("targets must be int64")
    if (
        weight.requires_grad
        or weight.device != hidden.device
        or targets.device != hidden.device
    ):
        raise ValueError(
            "expected a frozen projection on the same device as states and labels"
        )
    keep = targets != -100
    if not (
        keep.any(1).all()
        & (~keep | ((targets >= 0) & (targets < weight.size(0)))).all()
    ):
        raise ValueError("each utterance needs valid, aligned target ids")
    return keep


@torch.no_grad()
def asr_teacher_topk(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    *,
    k: int = 8,
    chunk_size: int = 128,
) -> SpeechTopK:
    """Compress teacher states in tiles. Ignored cells carry id -1.

    Save or reuse the returned ids for exact comparisons. At a tie the set of
    indices chosen by topk can depend on the device and projection layout.
    """
    keep = _valid(hidden, weight, targets, chunk_size)
    if hidden.requires_grad or type(k) is not int or not 1 <= k <= weight.size(0):
        raise ValueError(
            "expected detached teacher states and 1 <= k <= vocabulary size"
        )
    flat = hidden[keep]
    ids = targets.new_full((*targets.shape, k), -1)
    logs = torch.zeros_like(ids, dtype=torch.float32)
    support = targets.new_empty((flat.size(0), k))
    values = torch.empty_like(support, dtype=torch.float32)
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        for start in range(0, len(flat), chunk_size):
            region = slice(start, start + chunk_size)
            logits = (flat[region] @ weight.T).float()
            top, support[region] = logits.topk(k, dim=-1)
            values[region] = top - logits.logsumexp(dim=-1, keepdim=True)
            del logits
    if not torch.isfinite(values).all():
        raise ValueError("non-finite teacher logits")
    ids[keep] = support
    logs[keep] = values
    return SpeechTopK(ids, logs)


def asr_distillation_loss(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    teacher: SpeechTopK,
    control: Tensor,
    teacher_mass: Tensor,
    *,
    control_weight: float = 0.1,
    chunk_size: int = 128,
) -> Tensor:
    """Algebraically retain the teacher's top-k mass and place the rest on gold.

    For each row, a = teacher_mass[utterance] and p_i are original top-k
    probabilities with sum s. The target is (1 - a min(s,1)) on gold PLUS
    a p_i on each teacher id, even when gold is in the shortlist. Reduce the
    [B,T] boolean control mask separately, once per utterance. The returned
    loss is the mean lexical CE plus control_weight times mean control CE.
    Only the student states receive gradients.
    """
    keep = _valid(hidden, weight, targets, chunk_size)
    ids, lp = teacher.ids, teacher.log_probs
    if (
        ids.ndim != 3
        or ids.shape[:2] != targets.shape
        or not 1 <= ids.size(-1) <= weight.size(0)
        or lp.shape != ids.shape
        or control.shape != targets.shape
        or teacher_mass.shape != (len(targets),)
        or any(t.device != hidden.device for t in (ids, lp, control, teacher_mass))
        or lp.requires_grad
        or teacher_mass.requires_grad
        or not math.isfinite(control_weight)
        or not 0 <= control_weight <= torch.finfo(torch.float32).max
    ):
        raise ValueError("invalid aligned teacher, control or mixing weights")
    if (
        ids.dtype != torch.long
        or lp.dtype != torch.float32
        or control.dtype != torch.bool
        or teacher_mass.dtype != torch.float32
    ):
        raise TypeError(
            "expected int64 ids, boolean controls, float32 log probabilities and mass"
        )

    indices, raw = ids[keep], lp[keep]
    ordered = indices.sort(dim=1).values
    s = raw.exp().sum(1)
    h = hidden[keep]
    if not (
        ((control & keep).sum(1) == 1).all()
        & ~(control & ~keep).any()
        & ((teacher_mass >= 0) & (teacher_mass <= 1)).all()
        & (ordered[:, 0] >= 0).all()
        & (ordered[:, -1] < weight.size(0)).all()
        & (ordered[:, 1:] != ordered[:, :-1]).all()
        & torch.isfinite(raw).all()
        & ((s >= torch.finfo(torch.float32).tiny) & (s <= 1.00002)).all()
        & torch.isfinite(h).all()
    ):
        raise ValueError("invalid speech support, mass, state or control position")

    # With zero tail, the existing KL primitive treats p/s as a distribution.
    # Restore its entropy and undo weighted-mean normalization to recover CE.
    is_control = control[keep]
    lexical = (~is_control).sum().clamp_min(1).float().reciprocal()
    factor = torch.where(is_control, control_weight / len(targets), lexical)
    a = teacher_mass[:, None].expand_as(targets)[keep]
    scale = 1.0 + a * (s - s.clamp_max(1.0))
    alpha = a * s / scale
    normalized = (raw - s.log()[:, None]).clamp_min(-80.0)
    entropy = -(normalized.exp() * normalized).sum(1)
    factors = factor * scale
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        out = fused_shortlist_topk_kl(
            h,
            weight,
            targets[keep],
            indices,
            normalized,
            torch.zeros_like(s),
            chunk_size=chunk_size,
            shortlist_m=1,
            token_weights=factors,
            token_alpha_kl=alpha,
        )
    loss = out.total_loss * factors.sum() + (factor * a * s * entropy).sum()
    if not torch.isfinite(loss):
        raise ValueError("non-finite speech loss")
    return loss
