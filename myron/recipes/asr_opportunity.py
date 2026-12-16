"""Check candidate feasibility and recording support before a ranking fit.

Use CPU integer edit counts, with the original first choice in column zero.
Each mask selects from the same immutable, unpadded choices. The bounds use
references and give no guarantee about model scores, training gains or WER.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType


def _name(value: str) -> None:
    if type(value) is not str or not value or value != value.strip():
        raise ValueError("expected a nonempty key without outer whitespace")


@dataclass(frozen=True)
class OpportunityRow:
    """Aligned whole-word and target edit counts for a single utterance.

    A target can be a word sequence or any independently scored criterion
    for which zero means exact. Provide a complete boolean mask per policy,
    including the fallback. Different policies need not be nested.
    """

    key: str
    group: str
    edits: tuple[int, ...]
    target_edits: tuple[int, ...]
    masks: Mapping[str, tuple[bool, ...]]

    def __post_init__(self) -> None:
        _name(self.key)
        _name(self.group)
        for costs in (self.edits, self.target_edits):
            if type(costs) is not tuple or any(
                type(c) is not int or c < 0 for c in costs
            ):
                raise ValueError("costs must be tuples of nonnegative Python integers")
        if not self.edits or len(self.edits) != len(self.target_edits):
            raise ValueError("expected aligned nonempty cost tuples")
        if not isinstance(self.masks, Mapping) or not self.masks:
            raise ValueError("expected at least one named eligibility mask")
        masks = dict(self.masks)
        for view, valid in masks.items():
            _name(view)
            if (
                type(valid) is not tuple
                or len(valid) != len(self.edits)
                or any(type(bit) is not bool for bit in valid)
                or not valid[0]
            ):
                raise ValueError(
                    "expected a boolean tuple covering each choice and keeping the first"
                )
        object.__setattr__(self, "masks", MappingProxyType(masks))


@dataclass(frozen=True)
class Support:
    rows: int
    groups: int


@dataclass(frozen=True)
class TargetSwitch:
    """A repair changes a miss to exact. A risk changes exact to a miss.

    available counts any such choice. better requires a lower word cost
    than the first choice. forced requires every minimum-word-cost choice
    to make the switch. tied means some but not all minima switch.
    """

    available: Support
    better: Support
    forced: Support
    tied: Support


@dataclass(frozen=True)
class OpportunitySummary:
    """Totals across utterances for one view, with independent cost minima.

    target_contrast counts any variation in eligible target edit counts,
    even between two misses. Each group counts once per event. A recording
    with multiple utterances can support both repairs and risks.
    """

    population: Support
    eligible_paths: int
    first_edits: int
    min_edits: int
    first_target_edits: int
    min_target_edits: int
    first_exact: Support
    target_contrast: Support
    repairs: TargetSwitch
    risks: TargetSwitch


@dataclass
class _Counter:
    rows: int = 0
    groups: set[str] = field(default_factory=set)

    def add(self, group: str) -> None:
        self.rows += 1
        self.groups.add(group)

    def result(self) -> Support:
        return Support(self.rows, len(self.groups))


@dataclass
class _Switches:
    available: _Counter = field(default_factory=_Counter)
    better: _Counter = field(default_factory=_Counter)
    forced: _Counter = field(default_factory=_Counter)
    tied: _Counter = field(default_factory=_Counter)

    def result(self) -> TargetSwitch:
        return TargetSwitch(
            self.available.result(),
            self.better.result(),
            self.forced.result(),
            self.tied.result(),
        )


@dataclass
class _Totals:
    population: _Counter = field(default_factory=_Counter)
    eligible_paths: int = 0
    first_edits: int = 0
    min_edits: int = 0
    first_target_edits: int = 0
    min_target_edits: int = 0
    first_exact: _Counter = field(default_factory=_Counter)
    target_contrast: _Counter = field(default_factory=_Counter)
    repairs: _Switches = field(default_factory=_Switches)
    risks: _Switches = field(default_factory=_Switches)

    def add(self, row: OpportunityRow, valid: tuple[bool, ...]) -> None:
        group = row.group
        self.population.add(group)
        first = row.edits[0]
        target = row.target_edits[0]
        self.first_edits += first
        self.first_target_edits += target
        if target == 0:
            self.first_exact.add(group)

        # Preserve both sides of a tie even when several paths share a cost.
        stay, switch = first, None
        least = target
        contrast = False
        for keep, words, secondary in zip(
            valid, row.edits, row.target_edits, strict=True
        ):
            if not keep:
                continue
            self.eligible_paths += 1
            least = min(least, secondary)
            contrast |= secondary != target
            if (secondary == 0) == (target == 0):
                stay = min(stay, words)
            elif switch is None or words < switch:
                switch = words

        self.min_target_edits += least
        self.min_edits += stay if switch is None else min(stay, switch)
        if contrast:
            self.target_contrast.add(group)
        if switch is None:
            return
        change = self.risks if target == 0 else self.repairs
        change.available.add(group)
        if switch < first:
            change.better.add(group)
        if switch < stay:
            change.forced.add(group)
        elif switch == stay:
            change.tied.add(group)

    def result(self) -> OpportunitySummary:
        return OpportunitySummary(
            self.population.result(),
            self.eligible_paths,
            self.first_edits,
            self.min_edits,
            self.first_target_edits,
            self.min_target_edits,
            self.first_exact.result(),
            self.target_contrast.result(),
            self.repairs.result(),
            self.risks.result(),
        )


def summarize_opportunities(
    rows: Iterable[OpportunityRow],
) -> dict[str, OpportunitySummary]:
    """Compare named views on a single pass over the same unpadded rows.

    Caller supplies reference costs and recording identities. Enforce unique
    utterances and the same set of views throughout. Only aggregates leave
    this function. Memory scales with distinct keys and groups per view.
    """
    seen: set[str] = set()
    totals: dict[str, _Totals] = {}
    for row in rows:
        if not isinstance(row, OpportunityRow):
            raise TypeError("expected an OpportunityRow")
        if row.key in seen:
            raise ValueError("repeated utterance key")
        seen.add(row.key)
        if not totals:
            totals = {name: _Totals() for name in row.masks}
        if totals.keys() != row.masks.keys():
            raise ValueError("each utterance needs the same named views")
        for name, valid in row.masks.items():
            totals[name].add(row, valid)
    if not totals:
        raise ValueError("empty opportunity stream")
    return {name: value.result() for name, value in totals.items()}
