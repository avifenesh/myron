"""Exact full-lattice RNN-T with bounded, recomputable pointwise joint projections."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from fractions import Fraction
from typing import Literal

import numpy as np
import torch
from torch import Tensor
from torch.utils.checkpoint import checkpoint as recompute

_Joint = Callable[[Tensor, Tensor], Tensor]
_Reduction = Literal["token", "mean", "none"]


def _positive(name: str, value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def asr_transducer_accumulation_scales(
    groups: Sequence[Sequence[tuple[int, int]]],
    *,
    nonspeech_weight: float = 0.4,
    nonspeech_frames_per_token: float = 10.0,
) -> tuple[float, ...]:
    """Scale each token-reduced loss before a runner averages the microbatches.

    Pass the whole update in the deterministic order shared by all workers,
    including every rank's microbatches. Each entry is a nonempty group of
    (valid encoder frames, label count) pairs. Rank r consumes entries
    r, r + world_size, ... with the same number of calls on each rank.
    Multiply each asr_transducer_loss(reduction="token") by its factor.
    Rebuild for each update. Use the same silence settings in the loss.
    Do not apply this to a different reduction, or to already summed losses.
    """
    weight = _positive("nonspeech_weight", nonspeech_weight)
    frames_per_token = _positive(
        "nonspeech_frames_per_token", nonspeech_frames_per_token
    )
    if not isinstance(groups, Sequence) or not groups:
        raise ValueError("Expected all nonempty microbatches in one update")
    # Integer counts stay exact. An extreme all-quiet ratio cancels before float conversion.
    unit = Fraction(weight) / Fraction(frames_per_token)
    masses = []
    for group in groups:
        if not isinstance(group, Sequence) or not group:
            raise ValueError("Expected at least one utterance per microbatch")
        quiet_frames = 0
        labels = 0
        for pair in group:
            if type(pair) not in (tuple, list) or len(pair) != 2:
                raise ValueError("Expected a pair of frame and target lengths")
            frames, targets = pair
            if (
                type(frames) is not int
                or frames < 1
                or type(targets) is not int
                or targets < 0
            ):
                raise ValueError(
                    "Expected positive frames and nonnegative integer targets"
                )
            if targets:
                labels += targets
            else:
                quiet_frames += frames
        masses.append(labels + quiet_frames * unit)
    total = sum(masses)
    factors = tuple(float(len(masses) * mass / total) for mass in masses)
    if not all(math.isfinite(x) and x > 0 for x in factors):
        raise ValueError("The share of a microbatch is not representable")
    return factors


def _ordered(frames: np.ndarray, tokens: np.ndarray):
    widths = tokens + 1
    sizes = frames * widths
    ends = sizes.cumsum()
    owner = np.repeat(np.arange(len(sizes)), sizes)
    raster = np.arange(ends[-1])
    t, u = np.divmod(raster - (ends - sizes)[owner], widths[owner])
    order = np.argsort(t + u, kind="stable")
    return owner, t, u, order, ends


def _wavefront_positions(frames: np.ndarray, tokens: np.ndarray, device: torch.device):
    """Match the portable projection order, mapping each valid row back to its edge."""
    if (
        frames.max() > 4096
        or tokens.max() >= 512
        or int(frames @ (tokens + 1)) >= 2**31
    ):
        raise ValueError(
            "Triton alignment supports up to 4,096 frames, 512 prefixes and fewer than 2**31 valid positions"
        )
    owner, t, u, order, ends = _ordered(frames, tokens)
    inverse = np.empty_like(order)
    inverse[order] = np.arange(order.size)
    meta = np.stack((ends - frames * (tokens + 1), frames, tokens + 1), axis=1)
    indices = np.stack((owner, t, u))[:, order]
    return (
        torch.as_tensor(np.ascontiguousarray(indices), device=device),
        torch.as_tensor(inverse, device=device),
        torch.as_tensor(meta, device=device),
    )


def _positions(frames: np.ndarray, tokens: np.ndarray, device: torch.device):
    """Number all valid (time, prefix) states in diagonal order.

    The two incoming indices reference only the previous diagonal's interleaved
    blank and emission edges. Its final slot is a sentinel for a missing edge.
    No padded rectangles are built, even for highly unequal lengths.
    """
    owner, t, u, order, ends = _ordered(frames, tokens)
    row_width = (tokens + 1)[owner]
    raster = np.arange(ends[-1])
    diagonal = t + u
    count = np.bincount(diagonal)
    # Map row-major state numbers to a local offset within their diagonal.
    offsets = count.cumsum() - count
    local = np.empty_like(order)
    local[order] = raster - offsets[diagonal[order]]
    missing = np.roll(count, 1)[diagonal] * 2
    left = np.where(t > 0, 2 * local[np.maximum(0, raster - row_width)], missing)
    above = np.where(u > 0, 2 * local[np.maximum(0, raster - 1)] + 1, missing)
    terminal = offsets[diagonal[ends - 1]] + local[ends - 1]
    indices = np.stack((owner, t, u, left, above))[:, order]
    pos = torch.as_tensor(np.ascontiguousarray(indices), device=device)
    return pos, count.tolist(), torch.as_tensor(terminal, device=device)


def _paths(edges: Tensor, incoming: Tensor, counts: list[int], last: Tensor) -> Tensor:
    """Sum all alignments including the required final blank in each utterance."""
    # Retain full path precision on CPU and CUDA. Values and gradients exposed
    # to the joint remain in the vocabulary reduction's original precision.
    levels = edges.double().split(counts)
    parents = incoming.T.contiguous().split(counts)
    running = levels[0]
    blanks = [running[:, 0]]
    missing = running.new_full((1,), -math.inf)
    for level, pred in zip(levels[1:], parents[1:], strict=True):
        prev = torch.cat((running.flatten(), missing))
        blank, emission = prev.index_select(0, pred.flatten()).view(-1, 2).unbind(1)
        running = level + torch.logaddexp(blank, emission).unsqueeze(1)
        blanks.append(running[:, 0])
    return -torch.cat(blanks).index_select(0, last).to(edges.dtype)


def _sizes(
    encoder: Tensor, predictor: Tensor, targets: Tensor, frames: Tensor, lengths: Tensor
):
    if encoder.ndim != 3 or predictor.ndim != 3 or targets.ndim != 2:
        raise ValueError(
            "Expected encoder [B,T,D], predictor [B,U+1,H] and targets [B,U]"
        )
    b, t, d = encoder.shape
    if (
        min(b, t, d, predictor.shape[-1]) < 1
        or predictor.shape[0] != b
        or targets.shape[0] != b
    ):
        raise ValueError("Expected nonempty features with matching batch dimensions")
    if not (encoder.is_floating_point() and predictor.is_floating_point()):
        raise TypeError("Encoder and predictor states must be floating point")
    if encoder.device.type not in ("cpu", "cuda") or not (
        encoder.device == predictor.device == targets.device
    ):
        raise ValueError("Features and targets must share a CPU or CUDA device")
    if any(
        x.dtype not in (torch.int32, torch.int64) for x in (targets, frames, lengths)
    ):
        raise TypeError("Targets and lengths must be int32 or int64")
    if frames.shape != (b,) or lengths.shape != (b,):
        raise ValueError("Lengths must have shape [batch]")
    # Validate lengths before allocation or any narrowing to int32.
    f = frames.detach().to(device="cpu", dtype=torch.int64).numpy()
    u = lengths.detach().to(device="cpu", dtype=torch.int64).numpy()
    if (
        (f < 1).any()
        or (f > t).any()
        or (u < 0).any()
        or (u > targets.shape[1]).any()
        or (u >= predictor.shape[1]).any()
    ):
        raise ValueError(
            "Lengths do not fit the supplied frames, targets or prediction prefixes"
        )
    return f, u


def asr_transducer_loss(
    joint: _Joint,
    encoder: Tensor,
    predictor: Tensor,
    targets: Tensor,
    logit_lengths: Tensor,
    target_lengths: Tensor,
    *,
    vocab_size: int,
    blank_id: int = 0,
    max_logits: int = 8_388_608,
    nonspeech_weight: float = 0.4,
    nonspeech_frames_per_token: float = 10.0,
    reduction: _Reduction = "token",
    checkpoint: bool = True,
    accumulate_feature_grads_fp32: bool = False,
    edge_backend: Literal["torch", "triton"] = "torch",
    alignment_backend: Literal["torch", "triton"] = "torch",
) -> Tensor:
    """Evaluate a full transducer lattice without a dense [B,T,U+1,V] tensor.

    Pass pre-joint states [B,T,D] and [B,U+1,H] including the initial
    prediction at prefix zero. Only valid target IDs are read from [B,U].
    A pointwise joint maps aligned pairs [N,D], [N,H] to logits [N,V].
    With the default checkpointing the joint runs again during backward.
    Use a stateless joint without mutable buffers or cross-row operations.
    PyTorch RNG state is preserved for replay of a given tiling.

    Each joint call produces at most max_logits elements, including when a
    single utterance exceeds that limit. This bounds the projection, not total
    memory. Recomputed calls must see the same parameters and autocast
    context. When using temporary parameter substitution, put the wrapper
    around the joint callable or set checkpoint=False. Path storage scales with the number of valid alignment positions.
    CPU and CUDA are supported.

    accumulate_feature_grads_fp32 sums repeated uses of FP16/BF16 frames
    and prefixes in FP32 before casting back to the original feature dtype.
    It allocates a shared FP32 copy per trainable low-precision input. The
    pointwise joint receives the original dtypes and the parameter gradient
    precision is unchanged.

    edge_backend="triton" selects an optional fused CUDA reduction for
    first-order gradients, up to 16,384 symbols and FP16, BF16 or FP32
    logits. The joint and the full double-precision path sum are unchanged.
    The default PyTorch path requires no Triton installation.

    alignment_backend="triton" selects an independent first-order CUDA
    path sum in FP64. It preserves the projection order, including when
    combined with Triton edges. It supports up to 4,096 frames and 512
    prefixes (511 targets) per example, with fewer than 2**31 valid
    positions in total. The default uses PyTorch autograd.

    "none" returns unweighted per-utterance negative log likelihoods. "mean"
    averages them. "token" weights empty transcripts by nonspeech_weight and
    divides the resulting sum by the number of emitted targets plus weighted
    quiet frames divided by nonspeech_frames_per_token.
    """
    if (
        type(vocab_size) is not int
        or vocab_size < 2
        or type(blank_id) is not int
        or not 0 <= blank_id < vocab_size
    ):
        raise ValueError("Expected at least two symbols and an in-vocabulary blank ID")
    if type(max_logits) is not int or not vocab_size <= max_logits < 2**31:
        raise ValueError(
            "max_logits must fit at least one vocabulary row and be below 2**31"
        )
    if reduction not in ("token", "mean", "none") or type(checkpoint) is not bool:
        raise ValueError(
            "Expected token, mean or none reduction and a boolean checkpoint flag"
        )
    if type(accumulate_feature_grads_fp32) is not bool:
        raise ValueError("Expected a boolean accumulate_feature_grads_fp32 flag")
    if edge_backend not in ("torch", "triton"):
        raise ValueError("Expected edge_backend to be torch or triton")
    if alignment_backend not in ("torch", "triton"):
        raise ValueError("Expected alignment_backend to be torch or triton")
    weight = _positive("nonspeech_weight", nonspeech_weight)
    scale = _positive("nonspeech_frames_per_token", nonspeech_frames_per_token)
    frames, lengths = _sizes(encoder, predictor, targets, logit_lengths, target_lengths)
    device = encoder.device
    fused = None
    if edge_backend == "triton":
        if (
            device.type != "cuda"
            or torch.version.hip is not None
            or vocab_size > 16_384
        ):
            raise ValueError("Triton edges require CUDA and at most 16,384 symbols")
        try:
            from .asr_transducer_triton import transitions
        except ImportError as exc:
            raise ImportError("The Triton edge backend requires Triton") from exc
        fused = transitions
    wavefront = None
    if alignment_backend == "triton":
        if device.type != "cuda" or torch.version.hip is not None:
            raise ValueError("Triton alignment requires CUDA")
        try:
            from .asr_transducer_triton import _Wavefront
        except ImportError as exc:
            raise ImportError("The Triton alignment backend requires Triton") from exc
        wavefront = _Wavefront.apply
    # Replace all padding, including the unused emission at each final prefix.
    active = (
        torch.arange(targets.shape[1], device=device)
        < target_lengths.to(device)[:, None]
    )
    invalid = (targets < 0) | (targets >= vocab_size) | (targets == blank_id)
    if (active & invalid).any().item():
        raise ValueError(
            "Valid target tokens must be in vocabulary and cannot equal blank_id"
        )
    ids = torch.nn.functional.pad(
        targets.long().masked_fill(~active, blank_id), (0, 1), value=blank_id
    )
    if wavefront is not None:
        pos, inverse, metadata = _wavefront_positions(frames, lengths, device)
    else:
        pos, counts, last = _positions(frames, lengths, device)

    def source(x: Tensor) -> Tensor:
        # Cast once outside all checkpoint regions. The expanded gradient
        # must reach the shared FP32 state before either indexed scatter or
        # addition across tiles, even if a frame spans many projections.
        if (
            accumulate_feature_grads_fp32
            and torch.is_grad_enabled()
            and x.requires_grad
            and x.dtype in (torch.bfloat16, torch.float16)
        ):
            return x.float()
        return x

    left, right = source(encoder), source(predictor)
    left_dtype, right_dtype = encoder.dtype, predictor.dtype

    def project(z: Tensor, p: Tensor, index: Tensor) -> Tensor:
        b, t, u = index.unbind(0)
        logits = joint(z[b, t].to(left_dtype), p[b, u].to(right_dtype))
        if not isinstance(logits, Tensor) or not logits.is_floating_point():
            raise TypeError("The joint must return floating-point logits")
        if logits.shape != (b.numel(), vocab_size) or logits.device != device:
            raise ValueError(
                "The joint must preserve the batch and device and produce vocab_size columns"
            )
        if fused is not None:
            return fused(logits, ids[b, u], blank_id)
        dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
        logp = logits.log_softmax(-1, dtype=dtype)
        label = logp.gather(1, ids[b, u, None]).squeeze(1)
        return torch.stack((logp[:, blank_id], label), dim=1)

    parts = []
    for tile in pos[:3].split(max_logits // vocab_size, dim=1):
        if checkpoint and torch.is_grad_enabled():
            parts.append(recompute(project, left, right, tile, use_reentrant=False))
        else:
            parts.append(project(left, right, tile))
    edges = torch.cat(parts)
    if wavefront is not None:
        losses = wavefront(
            edges.contiguous(), inverse, metadata, int(lengths.max()) + 1
        )
    else:
        losses = _paths(edges, pos[3:], counts, last)
    if reduction == "none":
        value = losses
    elif reduction == "mean":
        value = losses.mean()
    else:
        quiet = lengths == 0
        # Cancel a common factor before narrowing. On all-quiet batches
        # even an extremely small or large positive silence weight cancels.
        if quiet.all():
            value = (losses.double().sum() / float(frames.sum()) * scale).to(
                losses.dtype
            )
        elif not quiet.any():
            value = losses.sum() / float(lengths.sum())
        else:
            normalizer = max(1.0, weight)
            mass = (
                float(lengths.sum()) / normalizer
                + (weight / normalizer) * float(frames[quiet].sum()) / scale
            )
            factors = np.where(quiet, weight, 1.0) / normalizer / mass
            value = (
                (losses.double() * torch.as_tensor(factors, device=device))
                .sum()
                .to(losses.dtype)
            )
    if not torch.isfinite(value).all().item():
        raise FloatingPointError("Non-finite transducer likelihood")
    return value
