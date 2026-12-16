"""Plan deterministic padded RNN-T batches from lengths before allocating tensors."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import NamedTuple

_INT32_MAX = 2**31 - 1
_Lengths = tuple[tuple[int, int], ...]


class TransducerBatch(NamedTuple):
    """Positions in the input, valid lengths and the dense padded lattice size."""

    indices: tuple[int, ...]
    lengths: _Lengths
    max_frames: int
    max_targets: int
    padded_logits: int
    singleton_exception: bool


class TransducerBatchPlan(NamedTuple):
    """Ordered, immutable groups and the policy used to produce them."""

    groups: tuple[TransducerBatch, ...]
    vocab_size: int
    max_padded_logits: int
    max_singleton_logits: int | None

    @property
    def lengths(self) -> tuple[_Lengths, ...]:
        """For asr_transducer_accumulation_scales when these groups form one update."""
        return tuple(group.lengths for group in self.groups)

    def resume_identity(self, source_identity: str) -> str:
        """Bind the plan to the caller's ordered source and recipe identity.

        Include the exact examples, targets, settings and their order in
        source_identity. Shapes alone cannot distinguish different utterances.
        A one-plan recipe can return plan.resume_identity(source_digest).
        For a stream of plans include their digests in order in the recipe's
        resume_identity() alongside its other training settings.
        """
        if not isinstance(source_identity, str) or not source_identity.strip():
            raise ValueError("Expected a nonempty ordered source identity")
        fields = ("asr-transducer-batches", 1, source_identity, self)
        return hashlib.sha256(
            json.dumps(fields, separators=(",", ":")).encode()
        ).hexdigest()


def _check(name: str, value: int, minimum: int) -> None:
    if type(value) is not int or not minimum <= value <= _INT32_MAX:
        raise ValueError(f"{name} must be an integer in [{minimum}, {_INT32_MAX}]")


def plan_asr_transducer_batches(
    lengths: Sequence[tuple[int, int]],
    *,
    vocab_size: int,
    max_padded_logits: int,
    max_singleton_logits: int | None = None,
) -> TransducerBatchPlan:
    """Pack (encoder frames, target count) pairs without dropping or splitting rows.

    Speech is sorted stably by targets then frames. Empty transcripts form
    separate trailing groups in input order. Each group costs
    len(indices) * max_frames * (max_targets + 1) * vocab_size elements.
    Gather rows by indices and trim both axes to those maxima, allowing the
    extra initial prefix for the predictor. Scatter any row outputs back by
    the same indices.

    By default every group must fit max_padded_logits. A larger explicit
    max_singleton_logits admits individually oversized rows alone. The
    ordinary packing budget never changes. All products for emitted groups
    must fit signed int32. These are element counts, not memory guarantees.
    This planner does not change asr_transducer_loss's per-call tiling cap
    or divide work among ranks.
    """
    _check("vocab_size", vocab_size, 2)
    _check("max_padded_logits", max_padded_logits, 1)
    cap = max_padded_logits
    if max_singleton_logits is not None:
        _check("max_singleton_logits", max_singleton_logits, max_padded_logits)
        cap = max_singleton_logits
    if not isinstance(lengths, Sequence) or not lengths:
        raise ValueError("Expected a nonempty sequence of frame and target lengths")

    sizes: list[tuple[int, int]] = []
    speech: list[int] = []
    quiet: list[int] = []
    for i, pair in enumerate(lengths):
        if type(pair) not in (tuple, list) or len(pair) != 2:
            raise ValueError("Expected pairs of frame and target lengths")
        frames, targets = pair
        _check("frames", frames, 1)
        _check("targets", targets, 0)
        cost = frames * (targets + 1) * vocab_size
        if cost > _INT32_MAX:
            raise ValueError(f"Utterance {i} exceeds signed int32 indexing")
        if cost > cap:
            raise ValueError(f"Utterance {i} exceeds the per-utterance limit")
        sizes.append((frames, targets))
        (speech if targets else quiet).append(i)

    speech.sort(key=lambda i: (sizes[i][1], sizes[i][0]))
    groups: list[TransducerBatch] = []
    for order in (speech, quiet):
        start = 0
        while start < len(order):
            end = start
            t = u = 0
            while end < len(order):
                frames, targets = sizes[order[end]]
                next_t, next_u = max(t, frames), max(u, targets)
                padded = (end - start + 1) * next_t * (next_u + 1) * vocab_size
                # The first row already passed the independent singleton bound.
                if end > start and padded > max_padded_logits:
                    break
                t, u = next_t, next_u
                end += 1
            indices = tuple(order[start:end])
            cost = len(indices) * t * (u + 1) * vocab_size
            groups.append(
                TransducerBatch(
                    indices,
                    tuple(sizes[i] for i in indices),
                    t,
                    u,
                    cost,
                    cost > max_padded_logits,
                )
            )
            start = end
    return TransducerBatchPlan(
        tuple(groups), vocab_size, max_padded_logits, max_singleton_logits
    )
