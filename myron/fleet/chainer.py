"""Autonomous multi-stage post-training chainer (Audit -> Stages -> SWA/WiSE-FT -> Parity & Seal)."""

from __future__ import annotations

import json
import math
import time
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch
import torch.nn as nn
from torch import Tensor

from myron.backends.torch_cuda.runner import CudaEngineRunner
from myron.contracts.leak_guard import AuditReceipt, LeakageGuard
from myron.contracts.library_bridge import build_sha256_manifest
from myron.contracts.val_delta import ValDeltaGate
from myron.protocol import ParityReport, RunConfig, SliceScores, StageReceipt, TaskRecipe
from myron.weight_ops.ema_swa import uniform_swa_soup
from myron.weight_ops.wise_ft import has_dora, sweep_layerwise_wise_ft


@dataclass(frozen=True)
class PipelineStageSpec:
    name: str
    config: RunConfig
    recipe_factory: Callable[[Path | None], TaskRecipe[Any, Any]]


@dataclass(frozen=True)
class ChainedPipelineReceipt:
    """A check that did not run (no leak guard, no final_parity_fn) is None, never True."""

    pipeline_id: str
    audit_passed: bool | None
    stage_receipts: Mapping[str, dict[str, Any]]
    wise_ft_winner_alphas: Mapping[str, float] | None
    final_serving_parity_passed: bool | None
    sealed_manifest_path: str
    total_elapsed_seconds: float


class AutonomousStageChainer:
    """Runs pre-flight LeakageGuard -> sequential ValDelta-gated stages -> SWA + WiSE-FT -> SHA-256 Seal.

    Every stage needs eval slices: the next stage and the sealed checkpoint take only weights that passed its gate.
    DoRA adapters cannot be mixed, so a chain with them seals its last stage without the soup and the sweep.
    """

    def __init__(
        self,
        pipeline_id: str,
        output_root: Path,
        leak_guard: LeakageGuard | None = None,
        corpus_rows: Iterable[Mapping[str, Any]] | None = None,
    ) -> None:
        if (leak_guard is None) != (corpus_rows is None):
            raise ValueError("leak_guard and corpus_rows go together: with only one of them nothing would be audited")
        self.pipeline_id = pipeline_id
        self.output_root = output_root
        self.leak_guard = leak_guard
        self.corpus_rows = corpus_rows

    def execute(
        self,
        stages: Sequence[PipelineStageSpec],
        base_state_dict_fn: Callable[[], dict[str, Tensor]] | None = None,
        wise_ft_grid: Sequence[Mapping[str, float]] | None = None,
        group_classifier: Callable[[str], str] | None = None,
        slice_evaluator_fn: Callable[[dict[str, Tensor]], SliceScores] | None = None,
        final_parity_fn: Callable[[dict[str, Tensor]], ParityReport] | None = None,
    ) -> ChainedPipelineReceipt:
        t0 = time.perf_counter()
        for st_spec in stages:
            if st_spec.config.eval_every <= 0:
                raise ValueError(
                    f"Stage {st_spec.name!r} has eval_every={st_spec.config.eval_every}, so nothing it trains could pass its gate"
                )
        self.output_root.mkdir(parents=True, exist_ok=True)

        # 1. Pre-Flight Zero-Leakage Corpus Audit before spending 1 GPU millisecond
        audit_passed: bool | None = None
        if self.leak_guard is not None and self.corpus_rows is not None:
            audit_rec: AuditReceipt = self.leak_guard.audit_rows(self.corpus_rows)
            if not audit_rec.passed:
                raise RuntimeError(f"Pre-flight LeakageGuard ABORTED pipeline: {audit_rec}")
            audit_passed = True

        # 2. Sequential Stage Execution — each stage warm-starts strictly from prior stage's Pareto best/
        prev_best_weights: Path | None = None
        collected_best_sds: list[dict[str, Tensor]] = []
        stage_summaries: dict[str, dict[str, Any]] = {}

        for st_spec in stages:
            recipe = st_spec.recipe_factory(prev_best_weights)
            runner = CudaEngineRunner(st_spec.config)
            runner.needs_eval = True
            st_rec: StageReceipt = runner.run(recipe)
            stage_summaries[st_spec.name] = asdict(st_rec)

            prev_best_weights = st_spec.config.run_dir / "best" / "weights.pt"
            if not prev_best_weights.exists():
                raise RuntimeError(
                    f"Stage {st_spec.name!r} left no {prev_best_weights}: no evaluation passed its validation gate, "
                    "so there is nothing to pass on or seal"
                )
            collected_best_sds.append(torch.load(prev_best_weights, map_location="cpu", weights_only=True))

        final_sd = collected_best_sds[-1]
        winner_alphas: Mapping[str, float] | None = None

        # 3. Optional Post-Stage SWA Soup + Layer-Wise WiSE-FT Pareto Sweep
        can_mix = not any(map(has_dora, collected_best_sds))
        if wise_ft_grid is not None and not can_mix:
            warnings.warn(
                "This chain has DoRA adapters, which cannot be mixed: the best weights of its last stage are sealed, "
                "without the soup and the WiSE-FT sweep",
                stacklevel=2,
            )
        if (
            can_mix
            and base_state_dict_fn is not None
            and wise_ft_grid is not None
            and group_classifier is not None
            and slice_evaluator_fn is not None
        ):
            base_sd = base_state_dict_fn()  # first, because the evaluator may load weights into the same model
            # Anchor step0 baseline at the raw base checkpoint or final stage checkpoint
            baseline = slice_evaluator_fn(final_sd)
            if unmeasured := sorted(name for name, metric in baseline.slices.items() if math.isnan(metric.score)):
                warnings.warn(
                    f"The best weights of the last stage have no score on {', '.join(unmeasured)}, so no mix can pass "
                    "the gate, and these weights are sealed",
                    stacklevel=2,
                )
            else:
                # The sweep scores candidates with the final stage's metric, so it uses that direction.
                wf_gate = ValDeltaGate(higher_is_better=stages[-1].config.higher_is_better)
                wf_gate.evaluate(baseline)
                w_alphas, w_sd, _ = sweep_layerwise_wise_ft(
                    base_sd=base_sd,
                    soup_sd=uniform_swa_soup(collected_best_sds),
                    candidate_grids=wise_ft_grid,
                    group_classifier=group_classifier,
                    evaluator=slice_evaluator_fn,
                    gate=wf_gate,
                )
                if w_sd is not None:
                    final_sd = w_sd
                    winner_alphas = w_alphas

        # 4. Final Serving-Engine Parity Certification
        parity_passed: bool | None = None
        if final_parity_fn is not None:
            p_rep = final_parity_fn(final_sd)
            if not p_rep.passed:
                raise RuntimeError(f"Final serving ParityGate failed before seal: {p_rep.detail}")
            parity_passed = True

        # 5. Seal Final Artifact Directory in drive:ml-library Layout (README.md, MANIFEST.json, data/)
        seal_dir = self.output_root / "sealed_checkpoint" / "v1"
        data_dir = seal_dir / "data"
        data_dir.mkdir(parents=True, exist_ok=True)
        torch.save(final_sd, data_dir / "weights.pt")

        readme_lines = [
            f"# {self.pipeline_id} (v1)",
            "",
            "- **Kind:** `checkpoints`",
            f"- **Stages Completed:** `{', '.join(s.name for s in stages)}`",
            f"- **WiSE-FT Alphas:** `{json.dumps(winner_alphas)}`",
            f"- **Audit Passed:** `{'not run' if audit_passed is None else audit_passed}`",
            "- **Held Out / Never Train:** `false`",
        ]
        (seal_dir / "README.md").write_text("\n".join(readme_lines) + "\n", encoding="utf-8")

        build_sha256_manifest(
            asset_dir=seal_dir,
            asset_id=self.pipeline_id,
            kind="checkpoints",
            version="v1",
            held_out=False,
            metadata={
                "stages": stage_summaries,
                "wise_ft_winner_alphas": dict(winner_alphas) if winner_alphas else None,
            },
        )

        receipt = ChainedPipelineReceipt(
            pipeline_id=self.pipeline_id,
            audit_passed=audit_passed,
            stage_receipts=stage_summaries,
            wise_ft_winner_alphas=winner_alphas,
            final_serving_parity_passed=parity_passed,
            sealed_manifest_path=str(seal_dir / "MANIFEST.json"),
            total_elapsed_seconds=round(time.perf_counter() - t0, 3),
        )
        (self.output_root / "pipeline_receipt.json").write_text(
            json.dumps(asdict(receipt), indent=2) + "\n", encoding="utf-8"
        )
        return receipt
