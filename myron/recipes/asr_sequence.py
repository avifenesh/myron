"""Score aligned speech hypotheses and train on grouped word-edit preferences."""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

from myron.backends.torch_cuda.kernels.chunked_head import chunked_token_logprobs
from myron.recipes.asr_nbest import expected_word_edit_loss


def asr_sequence_logprobs(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    *,
    eot_id: int,
    prompt_length: int = 0,
    chunk_size: int = 128,
) -> Tensor:
    """Sum each hypothesis through EOT, normalizing over vocabulary [0, eot_id].

    Inputs are [hypotheses, time, width], a frozen [vocab, width] projection,
    and aligned int64 next-token targets. The caller masks the prompt and
    trailing padding with -100. Include exactly one final EOT. No extra shift.
    """
    if (
        hidden.ndim != 3
        or min(hidden.shape[1:]) == 0
        or weight.ndim != 2
        or weight.shape[1] != hidden.shape[2]
        or targets.shape != hidden.shape[:2]
        or type(eot_id) is not int
        or not 0 <= eot_id < weight.size(0)
        or type(prompt_length) is not int
        or not 0 <= prompt_length < hidden.size(1)
        or type(chunk_size) is not int
        or chunk_size < 1
    ):
        raise ValueError(
            "invalid state, projection, target, EOT, prompt length or tile size"
        )
    if (
        targets.dtype != torch.long
        or hidden.dtype not in (torch.float32, torch.bfloat16)
        or weight.dtype != hidden.dtype
    ):
        raise TypeError(
            "use int64 targets with matching float32 or bfloat16 states and projection"
        )
    if (
        hidden.device != targets.device
        or weight.device != hidden.device
        or weight.requires_grad
    ):
        raise ValueError("use a frozen projection and inputs on the same device")
    if not len(hidden):
        return hidden.float().sum((1, 2))

    keep = targets != -100
    last = prompt_length + keep.sum(1, keepdim=True) - 1
    t = torch.arange(targets.size(1), device=hidden.device)
    expected = (t >= prompt_length) & (t <= last)
    if not (
        (keep == expected).all()
        & (last >= prompt_length).all()
        & ((targets == eot_id) == (t == last)).all()
        & (~keep | ((targets >= 0) & (targets <= eot_id))).all()
    ):
        raise ValueError("expected a contiguous lexical span ending with a single EOT")
    with torch.autocast(device_type=hidden.device.type, enabled=False):
        scores = chunked_token_logprobs(
            hidden[keep], weight[: eot_id + 1], targets[keep], chunk_size=chunk_size
        )
    result = scores.new_zeros(targets.shape).masked_scatter(keep, scores).sum(1)
    if not torch.isfinite(result).all():
        raise ValueError("non-finite sequence score")
    return result


def asr_sequence_loss(
    logprobs: Tensor,
    word_edits: Tensor,
    owners: Tensor,
    slots: Tensor,
    *,
    shape: tuple[int, int],
    criterion: Literal["risk", "relative", "evidence"],
    edit_cap: int | None = None,
    temperature: float = 1.0,
    anchor_logprobs: Tensor | None = None,
    beta: float = 1.0,
    teacher_scores: Tensor | None = None,
    support_floor: float = 0.06,
) -> Tensor:
    """Reduce flat candidates grouped by (utterance, slot) in a [batch, beam].

    Give raw integer edits. Subtract the best per utterance, then optionally
    cap excess. Risk uses the expected excess at the specified temperature.
    Relative preferences use a fixed anchor and all strictly better pairs,
    weighted by the excess gap. Evidence also weights each comparison by
    support_floor + 2*(1-support_floor)*sigmoid(teacher_i - teacher_j).
    Higher teacher scores indicate better support. Empty lists do not count
    toward the mean, and tied or singleton lists contribute zero.
    """
    if (
        len(shape) != 2
        or any(type(n) is not int for n in shape)
        or shape[0] < 0
        or shape[1] < 1
        or logprobs.ndim != 1
        or (edit_cap is not None and (type(edit_cap) is not int or edit_cap <= 0))
    ):
        raise ValueError(
            "expected flat scores, nonnegative batch size, positive width and optional positive cap"
        )
    if (
        criterion not in ("risk", "relative", "evidence")
        or (anchor_logprobs is not None) != (criterion != "risk")
        or (teacher_scores is not None) != (criterion == "evidence")
    ):
        raise ValueError(
            "relative and evidence require an anchor, only evidence uses teacher scores"
        )
    if not (
        math.isfinite(beta)
        and beta > 0
        and math.isfinite(temperature)
        and temperature > 0
        and 0 <= support_floor <= 1
    ):
        raise ValueError("expected positive scales and an evidence floor in [0,1]")
    if not logprobs.is_floating_point() or any(
        t.dtype != torch.long for t in (word_edits, owners, slots)
    ):
        raise TypeError(
            "use floating point scores with int64 edit counts and list indices"
        )
    for x in (word_edits, owners, slots, anchor_logprobs, teacher_scores):
        if x is not None and (
            x.requires_grad or x.shape != logprobs.shape or x.device != logprobs.device
        ):
            raise ValueError(
                "all metadata must be aligned, detached and on the score device"
            )
    ok = torch.isfinite(logprobs).all() & (word_edits >= 0).all()
    for extra in (anchor_logprobs, teacher_scores):
        if extra is not None:
            if not extra.is_floating_point():
                raise TypeError("use floating point anchor and teacher scores")
            ok = ok & torch.isfinite(extra).all()
    if not (
        ok
        & ((owners >= 0) & (owners < shape[0])).all()
        & ((slots >= 0) & (slots < shape[1])).all()
    ):
        raise ValueError(
            "invalid edit count, non-finite score or out-of-range list position"
        )
    if not len(logprobs):
        return logprobs.sum()
    if torch.unique(owners * shape[1] + slots).numel() != len(owners):
        raise ValueError("duplicate candidate position")

    def pad(v: Tensor) -> Tensor:
        return v.new_zeros(shape).index_put((owners, slots), v)

    valid = pad(torch.ones_like(owners, dtype=torch.bool))
    errors = pad(word_edits)
    best = errors.masked_fill(~valid, torch.iinfo(errors.dtype).max).amin(
        1, keepdim=True
    )
    excess = (errors - best).masked_fill(~valid, 0)
    if edit_cap is not None:
        excess = excess.clamp_max(edit_cap)
    dtype = torch.float64 if logprobs.dtype == torch.float64 else torch.float32
    scores = pad(logprobs.to(dtype))
    if criterion == "risk":
        return expected_word_edit_loss(scores, excess, valid, temperature=temperature)

    assert anchor_logprobs is not None
    relative = scores - pad(anchor_logprobs.to(dtype))
    gap = relative[:, :, None] - relative[:, None, :]
    diff = excess[:, None, :] - excess[:, :, None]
    better = (diff > 0) & valid[:, :, None] & valid[:, None, :]
    weights = diff.masked_fill(~better, 0).to(dtype)
    if teacher_scores is not None:
        t = pad(teacher_scores.to(dtype))
        support = (t[:, :, None] - t[:, None, :]).sigmoid()
        weights = weights * (support_floor + 2 * (1 - support_floor) * support)
    terms = F.softplus(-beta * gap.masked_fill(~better, 0.0)) * weights
    per_list = terms.sum((1, 2)) / better.sum((1, 2)).clamp_min(1)
    loss = per_list.sum() / valid.any(1).sum()
    if not torch.isfinite(loss):
        raise ValueError("non-finite preference loss")
    return loss
