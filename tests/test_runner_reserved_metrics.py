"""Regression tests protecting core step telemetry fields in CudaEngineRunner log.jsonl."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from myron.backends.torch_cuda.runner import CudaEngineRunner, TorchTrainState, _build_step_log_record
from myron.protocol import ParityReport, RunConfig


class _CollidingMetricsRecipe:
    def __init__(self, *, emit_reserved: bool = True) -> None:
        self._emit_reserved = emit_reserved

    def build_state(self, _cfg: RunConfig) -> TorchTrainState:
        model = nn.Linear(1, 1, bias=False)
        with torch.no_grad():
            model.weight.fill_(1.0)
        return TorchTrainState(model=model)

    def parity_gate(self, _state: TorchTrainState) -> ParityReport:
        return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

    def build_data(self, _cfg: RunConfig):
        # Global stream values: rank r in 4-rank DDP sees 4.0 - r on step 1 -> [4.0, 3.0, 2.0, 1.0].
        def _stream():
            vals = [4.0, 3.0, 2.0, 1.0, 8.0, 6.0, 4.0, 2.0]
            idx = 0
            while True:
                yield torch.tensor([[vals[idx % len(vals)]]], dtype=torch.float32)
                idx += 1

        return _stream(), {}

    def forward_and_loss(self, state: TorchTrainState, batch: torch.Tensor):
        # Linear(1, 1) with weight=1.0 at step 1 gives out == batch, so loss == batch.mean().
        loss = state.model(batch).mean()
        local_val = float(loss.detach().item())
        metrics: dict[str, float] = {"nll": local_val - 0.5, "aux_ce": 0.5}
        if self._emit_reserved:
            metrics.update(
                {
                    "loss": local_val,
                    "event": -9.0,
                    "step": 999.0,
                    "lr": 42.0,
                    "world_size": 1.0,
                    "recipe_metrics": 7.0,
                }
            )
        return loss, metrics

    def evaluate_slice(self, *_args):
        raise AssertionError("No validation configured")


def test_build_step_log_record_omits_recipe_metrics_when_clean() -> None:
    clean = _build_step_log_record(
        step=3,
        loss=1.25,
        lr=1e-4,
        world_size=4,
        agg_metrics={"nll": 1.0, "kl": 0.25},
    )
    assert clean == {
        "event": "step",
        "step": 3,
        "loss": 1.25,
        "lr": 1e-4,
        "world_size": 4,
        "nll": 1.0,
        "kl": 0.25,
    }
    assert "recipe_metrics" not in clean


def test_single_rank_protects_reserved_step_fields_and_preserves_collisions(tmp_path: Path) -> None:
    cfg = RunConfig(
        run_dir=tmp_path / "single",
        total_steps=1,
        grad_accum=2,
        lr=0.0,
        warmup_steps=0,
        eval_every=0,
        ckpt_every=0,
    )
    receipt = CudaEngineRunner(cfg).run(_CollidingMetricsRecipe(emit_reserved=True))
    lines = (cfg.run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    # Batches 4.0 and 3.0 averaged over grad_accum=2 -> 3.5.
    assert receipt.final_loss == pytest.approx(3.5)
    assert rec["event"] == "step"
    assert rec["step"] == 1
    assert rec["loss"] == pytest.approx(3.5)
    assert rec["lr"] == pytest.approx(0.0)
    assert rec["world_size"] == 1
    assert rec["nll"] == pytest.approx(3.0)
    assert rec["aux_ce"] == pytest.approx(0.5)
    assert rec["recipe_metrics"] == {
        "loss": pytest.approx(3.5),
        "event": pytest.approx(-9.0),
        "step": pytest.approx(999.0),
        "lr": pytest.approx(42.0),
        "world_size": pytest.approx(1.0),
        "recipe_metrics": pytest.approx(7.0),
    }


def _gloo_four_rank_worker(rank: int, world_size: int, store_uri: str, run_dir: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=store_uri,
        world_size=world_size,
        rank=rank,
        timeout=timedelta(seconds=20),
    )
    try:
        cfg = RunConfig(
            run_dir=Path(run_dir),
            total_steps=2,
            grad_accum=1,
            lr=0.0,
            warmup_steps=0,
            eval_every=0,
            ckpt_every=0,
        )
        receipt = CudaEngineRunner(cfg).run(_CollidingMetricsRecipe(emit_reserved=True))
        # Step 1 ranks see [4, 3, 2, 1] -> global mean 2.5 (rank-0 local is 4.0).
        # Step 2 ranks see [8, 6, 4, 2] -> global mean 5.0 (rank-0 local is 8.0).
        assert receipt.final_loss == pytest.approx(5.0)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def test_four_rank_gloo_log_preserves_reduced_loss_over_rank0_local_metric(tmp_path: Path) -> None:
    store_uri = (tmp_path / "store").as_uri()
    run_dir = tmp_path / "ddp_run"
    mp.spawn(
        _gloo_four_rank_worker,
        args=(4, store_uri, str(run_dir)),
        nprocs=4,
        join=True,
    )
    records = [
        json.loads(line)
        for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 2

    step1, step2 = records
    assert step1["event"] == "step"
    assert step1["step"] == 1
    assert step1["world_size"] == 4
    assert step1["loss"] == pytest.approx(2.5)
    assert step1["recipe_metrics"]["loss"] == pytest.approx(4.0)
    assert step1["recipe_metrics"]["world_size"] == pytest.approx(1.0)
    assert step1["nll"] == pytest.approx(3.5)

    assert step2["event"] == "step"
    assert step2["step"] == 2
    assert step2["world_size"] == 4
    assert step2["loss"] == pytest.approx(5.0)
    assert step2["recipe_metrics"]["loss"] == pytest.approx(8.0)
    assert step2["nll"] == pytest.approx(7.5)
