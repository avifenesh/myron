"""Exact, tie-aware evidence for aligned speech tokens under a frozen head."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True)
class TokenEvidence:
    """Aligned FP32 log probabilities and logit gaps, with int64 rank bounds.

    For a scored position the gap is the target logit minus the maximum (<=0).
    The one-based ranks describe every possible placement within an exact tie.
    A token is certainly among k if worst_rank <= k, certainly outside when
    best_rank > k, and otherwise on the boundary. All fields are zero at -100.
    """

    log_probs: Tensor
    gap: Tensor
    best_rank: Tensor
    worst_rank: Tensor


@torch.no_grad()
def asr_token_evidence(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    *,
    chunk_size: int = 128,
) -> TokenEvidence:
    """Score frozen [..., D] states with [V, D] weights and aligned [...] IDs.

    Pass at least one position dimension. The caller supplies the exact vocabulary
    slice and next-token alignment. No shift, EOT handling or prompt suppression
    is implicit. Ignored positions (-100) never enter the projection. Ties refer
    to the actual projected logits in the input dtype. Different matrix layouts
    can yield different rounding. Only a chunk of rows is projected at a time.
    """
    if not all(
        isinstance(t, Tensor) and t.layout == torch.strided
        for t in (hidden, weight, targets)
    ):
        raise TypeError("expected dense tensors")
    if (
        hidden.ndim < 2
        or weight.ndim != 2
        or min(weight.shape) < 1
        or hidden.size(-1) != weight.size(1)
        or hidden.shape[:-1] != targets.shape
        or type(chunk_size) is not int
        or chunk_size < 1
    ):
        raise ValueError("expected [..., D], [V, D], [...] and a positive chunk size")
    if (
        hidden.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or weight.dtype != hidden.dtype
        or targets.dtype != torch.long
    ):
        raise TypeError("use matching FP32, BF16 or FP16 inputs and int64 targets")
    if (
        hidden.requires_grad
        or weight.requires_grad
        or hidden.device != weight.device
        or hidden.device != targets.device
    ):
        raise ValueError(
            "expected detached states, frozen head and labels on one device"
        )

    ids = targets.reshape(-1)
    positions = (ids != -100).nonzero().flatten()
    labels = ids[positions]
    if ((labels < 0) | (labels >= weight.size(0))).any():
        raise ValueError("target outside the supplied vocabulary")
    states = hidden.reshape(-1, hidden.size(-1))
    log_probs = ids.new_zeros(ids.shape, dtype=torch.float32)
    gap = torch.zeros_like(log_probs)
    best = torch.zeros_like(ids)
    worst = torch.zeros_like(ids)
    finite = ids.new_ones((), dtype=torch.bool)
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        for start in range(0, len(positions), chunk_size):
            tile = slice(start, start + chunk_size)
            index = positions[tile]
            y = labels[tile, None]
            logits = states[index] @ weight.T
            gold = logits.gather(1, y)
            lo, hi = torch.aminmax(logits, dim=1)
            finite &= torch.isfinite(lo).all() & torch.isfinite(hi).all()
            # Count before centering. A large maximum can erase differences in the tail.
            best[index] = 1 + torch.count_nonzero(logits > gold, dim=1)
            worst[index] = torch.count_nonzero(logits >= gold, dim=1)
            gap[index] = gold[:, 0].float() - hi.float()
            log_probs[index] = logits.log_softmax(1, dtype=torch.float32).gather(1, y)[
                :, 0
            ]
            del logits
    if not (finite & torch.isfinite(log_probs).all() & torch.isfinite(gap).all()):
        raise ValueError("non-finite projection or score")
    return TokenEvidence(
        log_probs.view_as(targets),
        gap.view_as(targets),
        best.view_as(targets),
        worst.view_as(targets),
    )
