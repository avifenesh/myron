"""Validate the accumulated, reduced training loss and norm before changing gradients."""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
from torch import nn

from myron.backends.torch_cuda.dist import DistContext


def _total_norm(params: Sequence[nn.Parameter]) -> torch.Tensor:
    grads = [p.grad for p in params if p.grad is not None]
    if not grads:
        return torch.tensor(0.0)
    measure = getattr(nn.utils, "get_total_norm", None)
    if measure is not None:
        return measure(grads)
    # PyTorch 2.4 predates the public split norm and clip functions.
    device = grads[0].device
    norms = [torch.linalg.vector_norm(g).to(device) for g in grads]
    return torch.linalg.vector_norm(torch.stack(norms))


@torch.no_grad()
def check_and_clip(
    params: Sequence[nn.Parameter],
    loss: float,
    max_norm: float,
    context: DistContext,
) -> None:
    """All ranks vote on the reduced update before any rank clips or steps."""
    error = None
    norm = None
    try:
        norm = _total_norm(params)
        invalid = not math.isfinite(loss) or not math.isfinite(norm.item())
    except Exception as exc:
        if not context.is_distributed:
            raise
        # A rank-local exception must not leave peers waiting in a later collective.
        error = exc
        invalid = True

    if context.is_distributed:
        invalid = bool(context.all_reduce_scalar(float(invalid), params[0].device))
    if invalid or norm is None:
        raise FloatingPointError(
            "Cannot verify a finite training loss and gradient norm on every rank"
        ) from error
    if max_norm > 0.0:
        clip = getattr(nn.utils, "clip_grads_with_norm_", None)
        if clip is None:
            nn.utils.clip_grad_norm_(params, max_norm, error_if_nonfinite=True)
        else:
            clip(params, max_norm, norm)
