"""Sample-size-aware per-slice non-regression Pareto checkpoint promoter ([VAL-DELTA])."""

from __future__ import annotations

from typing import Mapping

from myron.protocol import GateDecision, SliceScores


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
            if delt < tol:
                breaches.append((name, delt, tol))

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
