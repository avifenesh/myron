"""Sample-size-aware per-slice non-regression Pareto checkpoint promoter ([VAL-DELTA])."""

from __future__ import annotations

import math
import warnings
from typing import Iterable, Mapping

from myron.protocol import GateDecision, SliceMetric, SliceScores

# RunConfig.primary_metric value that selects the uniform mean over all eval slices.
UNIFORM_SLICE_MEAN = "primary"


def check_primary_metric(primary_metric: str, slice_names: Iterable[str]) -> None:
    """Raise unless primary_metric names an eval slice or the uniform slice mean."""
    names = list(slice_names)
    if primary_metric not in names and primary_metric != UNIFORM_SLICE_MEAN:
        raise ValueError(
            f"primary_metric {primary_metric!r} is not an eval slice (slices: {sorted(names)}); "
            f"use {UNIFORM_SLICE_MEAN!r} for the uniform slice mean"
        )


def check_slices_measured(slices: Mapping[str, SliceMetric], step: int, step0: SliceScores | None = None) -> None:
    """Raise when a slice has nothing to score at step 0, and warn when a score is NaN for another reason or later.

    Every later score is compared with that of step 0, so the gate would hold every checkpoint of the run. `step0` has
    the scores of step 0, which a resumed run takes from its checkpoint.
    """
    if step0 is not None and (never := sorted(k for k in slices if k in step0.slices and math.isnan(step0.slices[k].score))):
        warnings.warn(
            f"The score of {', '.join(never)} was NaN at step 0, so the validation gate holds every checkpoint of this run. "
            "A new run from its weights scores step 0 again",
            stacklevel=2,
        )
        return
    unmeasured = {name: metric.count for name, metric in sorted(slices.items()) if math.isnan(metric.score)}
    empty = [name for name, count in unmeasured.items() if not count]
    if empty and step == 0:
        raise ValueError(
            f"There is nothing to score in {', '.join(empty)}, so no checkpoint could pass the validation gate. Give each "
            "eval slice rows that count, or leave it out"
        )
    if unmeasured:
        warnings.warn(
            f"The score of {', '.join(unmeasured)} is NaN at step {step}, so the validation gate holds "
            f"{'this checkpoint' if step else 'every checkpoint'}"
            f"{': there is nothing to score in ' + ', '.join(empty) if empty else ''}",
            stacklevel=2,
        )


def primary_score(slices: Mapping[str, SliceMetric], primary_metric: str) -> float:
    """The named slice's score, or the unweighted mean over slices for UNIFORM_SLICE_MEAN."""
    check_primary_metric(primary_metric, slices.keys())
    if primary_metric in slices:
        return slices[primary_metric].score
    if not slices:
        raise ValueError("Cannot compute a primary metric without eval slices")
    return sum(m.score for m in slices.values()) / len(slices)


class ValDeltaGate:
    """Promotes best/ only when primary metric improves AND zero slices breach tolerance vs step 0."""

    def __init__(
        self,
        higher_is_better: bool = True,
        large_slice_tol: float = -0.012,
        small_slice_tol: float = -0.020,
        small_slice_cutoff: int = 75,
        slice_overrides: Mapping[str, float] | None = None,
    ) -> None:
        self.higher_is_better = higher_is_better
        self.large_slice_tol = large_slice_tol
        self.small_slice_tol = small_slice_tol
        self.small_slice_cutoff = small_slice_cutoff
        self.slice_overrides = dict(slice_overrides or {})

        self.step0: SliceScores | None = None
        self.best_primary: float | None = None
        self.best_raw_primary: float | None = None
        self.best_step: int = 0

    def _signed_improvement(self, cur: float, ref: float) -> float:
        return (cur - ref) if self.higher_is_better else (ref - cur)

    def _is_better_or_equal(self, cur: float, best: float | None) -> bool:
        if math.isnan(cur):
            return False
        if best is None:
            return True
        return (cur >= best) if self.higher_is_better else (cur <= best)

    def tolerance_for(self, slice_name: str, count: int) -> float:
        if slice_name in self.slice_overrides:
            return self.slice_overrides[slice_name]
        return self.small_slice_tol if count < self.small_slice_cutoff else self.large_slice_tol

    def evaluate(self, current: SliceScores) -> GateDecision:
        if self.step0 is None:
            self.step0 = current

        pri_delta = round(self._signed_improvement(current.primary, self.step0.primary), 6)
        deltas: dict[str, float] = {}
        breaches: list[tuple[str, float, float]] = []

        for name, metric in current.slices.items():
            if name not in self.step0.slices:
                continue
            base_score = self.step0.slices[name].score
            delt = round(self._signed_improvement(metric.score, base_score), 6)
            deltas[name] = delt
            tol = self.tolerance_for(name, metric.count)
            # A NaN score cannot show non-regression.
            if math.isnan(delt) or delt < tol:
                breaches.append((name, delt, tol))
        # A slice measured at step 0 that is no longer reported cannot show non-regression.
        for name, base in self.step0.slices.items():
            if name not in current.slices:
                breaches.append((name, float("-inf"), self.tolerance_for(name, base.count)))

        raw_better = self._is_better_or_equal(current.primary, self.best_raw_primary)
        if raw_better:
            self.best_raw_primary = current.primary

        pareto_better = self._is_better_or_equal(current.primary, self.best_primary) and (
            len(breaches) == 0
        )
        if pareto_better:
            self.best_primary = current.primary
            self.best_step = current.step

        return GateDecision(
            step=current.step,
            primary=current.primary,
            primary_delta_vs_step0=pri_delta,
            slice_deltas=deltas,
            breaches=tuple(breaches),
            promote_best=pareto_better,
            save_best_raw=raw_better,
        )
