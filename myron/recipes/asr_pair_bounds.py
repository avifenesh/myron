"""Deterministic paired error bounds with optional shared transcripts.

Compare the same frozen units, reference convention and tokenization for
both systems. A positive difference means fewer errors for the trial.
Independent eligibility and a complete roster are caller responsibilities.
These are finite-set bounds, never a confidence interval or absolute WER.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

from myron.recipes.audio_mm import word_edit_count

Metric = Literal["word_edits", "mismatch"]
Tokens = tuple[str, ...]


@dataclass(frozen=True, slots=True, repr=False)
class TranscriptPair:
    """One aligned row. None is unknown, () is a known empty transcript.

    Use opaque, globally unique row IDs and stable recording group IDs.
    Pass pretokenized words. No splitting, Unicode folding or other
    normalization is performed here.
    """

    row_id: str
    group_id: str
    baseline: Tokens
    trial: Tokens
    reference: Tokens | None = None

    def __post_init__(self) -> None:
        for key in (self.row_id, self.group_id):
            if type(key) is not str or not key or key != key.strip():
                raise ValueError("expected nonempty, trimmed row and group IDs")
        sequences: tuple[Tokens, ...] = (self.baseline, self.trial)
        if self.reference is not None:
            sequences += (self.reference,)
        for words in sequences:
            if type(words) is not tuple or any(
                type(w) is not str or not w or any(c.isspace() for c in w)
                for w in words
            ):
                raise ValueError(
                    "expected tuples of nonempty tokens without whitespace"
                )


@dataclass(frozen=True, slots=True)
class ErrorInterval:
    """Counts over all rows, including unchanged outputs and missing labels.

    reviewed counts rows with a reference. unresolved counts differing
    outputs without a reference. The remaining unreviewed pairs cancel.
    known_saved is the signed sum on reviewed rows. radius is the sum of
    distances between outputs on the unresolved rows.
    """

    rows: int
    agreements: int
    reviewed: int
    unresolved: int
    known_saved: int
    radius: int

    @property
    def lower(self) -> int:
        return self.known_saved - self.radius

    @property
    def upper(self) -> int:
        return self.known_saved + self.radius


@dataclass(frozen=True, slots=True)
class PairedBounds:
    """Total plus every group in sorted ID order, including zero changes."""

    metric: Metric
    total: ErrorInterval
    groups: tuple[tuple[str, ErrorInterval], ...] = field(repr=False)


@dataclass(slots=True)
class _Counts:
    rows: int = 0
    agreements: int = 0
    reviewed: int = 0
    unresolved: int = 0
    known_saved: int = 0
    radius: int = 0

    def freeze(self) -> ErrorInterval:
        return ErrorInterval(
            self.rows,
            self.agreements,
            self.reviewed,
            self.unresolved,
            self.known_saved,
            self.radius,
        )


def _mismatch(first: Tokens, second: Tokens) -> int:
    return int(first != second)


def paired_error_bounds(
    pairs: Iterable[TranscriptPair], *, metric: Metric = "word_edits"
) -> PairedBounds:
    """Bound total baseline errors minus trial errors on a fixed panel.

    Use uncapped unit word edits or one mismatch per unequal sequence.
    By the triangle inequality, |d(b, r) - d(t, r)| <= d(b, t).
    Both endpoints are attainable by taking the unknown reference to be
    one or the other output, if each row's reference is unconstrained.
    Correlated labels or extra restrictions can make the bounds conservative.

    Include agreements even if both systems could be wrong. Once all changed
    rows have references, the paired count is exact. Individual error totals
    and the WER denominator still require references on agreements. Never use
    these sums for per-row rates, clipped costs or concatenated recordings.
    """
    if type(metric) is not str or metric not in ("word_edits", "mismatch"):
        raise ValueError("expected word_edits or mismatch")
    distance = word_edit_count if metric == "word_edits" else _mismatch
    seen: set[str] = set()
    by_group: dict[str, _Counts] = {}
    total = _Counts()
    for pair in pairs:
        if type(pair) is not TranscriptPair:
            raise TypeError("expected TranscriptPair rows")
        if pair.row_id in seen:
            raise ValueError("duplicate row ID")
        seen.add(pair.row_id)
        if pair.group_id not in by_group:
            by_group[pair.group_id] = _Counts()
        a, b, r = pair.baseline, pair.trial, pair.reference
        same = a == b
        saved = radius = 0
        if not same:
            if r is None:
                radius = distance(a, b)
            else:
                saved = distance(r, a) - distance(r, b)
        for counts in (total, by_group[pair.group_id]):
            counts.rows += 1
            counts.agreements += same
            counts.reviewed += r is not None
            counts.unresolved += radius > 0
            counts.known_saved += saved
            counts.radius += radius
    if not seen:
        raise ValueError("a comparison requires at least one row")
    groups = tuple((key, by_group[key].freeze()) for key in sorted(by_group))
    return PairedBounds(metric, total.freeze(), groups)
