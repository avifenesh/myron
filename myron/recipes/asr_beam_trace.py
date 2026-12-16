"""Locate the first loss of a reference prefix in a frozen beam.

Observe identities at the two actual selection stages, including any ties.
Run this check after decoding, with no scores, prompt tokens or model calls.
Losing an exact token path need not lose its spelling or imply a search error.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


def _index(x: int) -> bool:
    return type(x) is int and x >= 0


@dataclass(frozen=True, slots=True)
class BeamStep:
    """One fixed-width expansion, with no masked or padded entries.

    shortlists[parent][choice] is a token ID. retained[new_slot] is the
    (parent, choice) edge actually selected, in decoder order. There is
    one parent at the root. Active parents propose beam-width distinct IDs,
    and ended parents propose only EOT at choice zero. For an ended parent
    discard masked siblings and remap the selected EOT to zero.
    """

    shortlists: tuple[tuple[int, ...], ...]
    retained: tuple[tuple[int, int], ...]

    def __post_init__(self) -> None:
        if type(self.retained) is not tuple or not self.retained:
            raise ValueError("expected a nonempty tuple of retained edges")
        width = len(self.retained)
        if type(self.shortlists) is not tuple or len(self.shortlists) not in (1, width):
            raise ValueError("expected one root or a full parent beam")
        for ids in self.shortlists:
            if (
                type(ids) is not tuple
                or len(ids) not in (1, width)
                or not all(_index(i) for i in ids)
                or len(set(ids)) != len(ids)
            ):
                raise ValueError("expected distinct nonnegative token IDs per parent")
        for edge in self.retained:
            if (
                type(edge) is not tuple
                or len(edge) != 2
                or not all(_index(i) for i in edge)
                or edge[0] >= len(self.shortlists)
                or edge[1] >= len(self.shortlists[edge[0]])
            ):
                raise ValueError("retained edge must index a proposed token")
        if len(set(self.retained)) != width:
            raise ValueError("retained edges must be distinct")


@dataclass(frozen=True, slots=True)
class PrefixResult:
    """matched counts retained target tokens, including EOT once if reached.

    loss_step is zero-based and only present for a loss. final_slot is the
    surviving path or prefix at the horizon, with root slot zero if empty.
    """

    outcome: Literal["not_shortlisted", "pruned", "post_eot", "horizon", "survived"]
    matched: int
    loss_step: int | None
    final_slot: int | None


def trace_reference(
    steps: tuple[BeamStep, ...], reference: tuple[int, ...], *, eot: int
) -> PrefixResult:
    """Follow one exact target in a complete, immutable, fixed-width trace.

    The target includes exactly one EOT at the end. A local omission
    (not_shortlisted) is separate from global rejection (pruned). An
    already completed path may still be dropped (post_eot). Finishing
    with only a live target prefix is horizon, even if just EOT is missing.
    Validate every step even after a loss. No path histories are built.
    """
    if (
        not _index(eot)
        or type(reference) is not tuple
        or not reference
        or not all(_index(i) for i in reference)
        or reference[-1] != eot
        or reference.count(eot) != 1
    ):
        raise ValueError("expected nonnegative IDs with exactly one final EOT")
    if type(steps) is not tuple:
        raise ValueError("expected a tuple of BeamStep records")

    slot = 0
    ended = (False,)
    loss = None
    for t, step in enumerate(steps):
        if type(step) is not BeamStep:
            raise ValueError("expected a BeamStep")
        width = len(step.retained)
        if (t and width != len(ended)) or len(step.shortlists) != len(ended):
            raise ValueError("expected a single root and fixed beam width")
        for done, ids in zip(ended, step.shortlists, strict=True):
            if done and ids != (eot,):
                raise ValueError("ended paths can only repeat EOT")
            if not done and len(ids) != width:
                raise ValueError("active shortlist must have beam width")
        ended = tuple(step.shortlists[p][j] == eot for p, j in step.retained)
        if loss is not None:
            continue

        complete = t >= len(reference)
        token = eot if complete else reference[t]
        row = step.shortlists[slot]
        if token not in row:
            loss = PrefixResult("not_shortlisted", t, t, None)
            continue
        edge = (slot, row.index(token))
        if edge in step.retained:
            slot = step.retained.index(edge)
        elif complete:
            loss = PrefixResult("post_eot", len(reference), t, None)
        else:
            loss = PrefixResult("pruned", t, t, None)
    if loss is not None:
        return loss
    if len(steps) < len(reference):
        return PrefixResult("horizon", len(steps), None, slot)
    return PrefixResult("survived", len(reference), None, slot)
