"""Tests for RunConfig.ema_start_step delayed EMA accumulation and restart parity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from myron.backends.torch_cuda.runner import CudaEngineRunner, TorchTrainState, _resume_signature
from myron.contracts.val_delta import ValDeltaGate
from myron.protocol import ParityReport, RunConfig, SliceMetric


class _SignedLinearRecipe:
    def __init__(self, stream_id: str = "ema_start_stream_v1") -> None:
        self._stream_id = stream_id

    def resume_identity(self) -> str:
        return self._stream_id

    def build_state(self, _cfg: RunConfig) -> TorchTrainState:
        torch.manual_seed(123)
        model = nn.Linear(4, 2, bias=True)
        return TorchTrainState(model=model)

    def build_data(self, _cfg: RunConfig):
        gen = torch.Generator().manual_seed(999)
        batches = [
            (torch.randn(4, 4, generator=gen), torch.randn(4, 2, generator=gen))
            for _ in range(12)
        ]
        return batches, {"val": batches[:2]}

    def parity_gate(self, _state: TorchTrainState) -> ParityReport:
        return ParityReport(passed=True, max_state_abs_err=0.0, max_top5_logprob_err=0.0, greedy_match_rate=1.0, max_mismatch_tie_margin=0.0)

    def forward_and_loss(self, state: TorchTrainState, batch):
        x, y = batch
        pred = state.model(x)
        loss = torch.mean((pred - y) ** 2)
        return loss, {"mse": float(loss.detach().item())}

    def evaluate_slice(self, state: TorchTrainState, _name: str, batches) -> SliceMetric:
        losses = []
        for x, y in batches:
            losses.append(float(torch.mean((state.model(x) - y) ** 2).item()))
        return SliceMetric(score=-sum(losses) / len(losses), count=len(losses), aux={"neg_mse": -sum(losses) / len(losses)})


def test_default_ema_start_step_zero_keeps_existing_resume_signature(tmp_path: Path) -> None:
    recipe = _SignedLinearRecipe()
    gate = ValDeltaGate(higher_is_better=True)
    cfg0 = RunConfig(run_dir=tmp_path / "r0", torch_device_ema_floor=0.01, ema_start_step=0)
    cfg4 = RunConfig(run_dir=tmp_path / "r4", torch_device_ema_floor=0.01, ema_start_step=4)

    sig0 = _resume_signature(recipe, cfg0, gate, world_size=1)
    sig4 = _resume_signature(recipe, cfg4, gate, world_size=1)
    assert sig0 is not None and sig4 is not None
    assert sig0 != sig4

    with pytest.raises(ValueError, match="non-negative int"):
        _resume_signature(recipe, RunConfig(run_dir=tmp_path / "bad1", torch_device_ema_floor=0.01, ema_start_step=-1), gate, 1)
    with pytest.raises(ValueError, match="non-negative int"):
        _resume_signature(recipe, RunConfig(run_dir=tmp_path / "bad2", torch_device_ema_floor=0.01, ema_start_step=True), gate, 1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="requires CPU or device EMA"):
        _resume_signature(recipe, RunConfig(run_dir=tmp_path / "bad3", ema_start_step=2), gate, 1)


@pytest.mark.parametrize("use_device_ema", [True, False])
@pytest.mark.parametrize("stop_step", [2, 4, 6])
def test_ema_start_step_skips_warmup_drag_and_resumes_bitwise(
    tmp_path: Path, use_device_ema: bool, stop_step: int
) -> None:
    recipe = _SignedLinearRecipe()
    ema_kwargs = {"torch_device_ema_floor": 0.05} if use_device_ema else {"ema_decay": 0.9}

    full_dir = tmp_path / "full"
    full_cfg = RunConfig(
        run_dir=full_dir,
        total_steps=8,
        warmup_steps=4,
        ema_start_step=4,
        lr=1e-2,
        eval_every=2,
        ckpt_every=2,
        primary_metric="val",
        **ema_kwargs,
    )
    CudaEngineRunner(full_cfg).run(recipe)

    eval_events = [
        json.loads(line)
        for line in (full_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()
        if json.loads(line)["event"] == "eval"
    ]
    by_step = {ev["step"]: ev for ev in eval_events}
    # Steps 0, 2, and 4 must evaluate live weights (0 post-warmup EMA updates), while 6 and 8 use EMA!
    assert by_step[0]["evaluated_with_ema"] is False
    assert by_step[2]["evaluated_with_ema"] is False
    assert by_step[4]["evaluated_with_ema"] is False
    assert by_step[6]["evaluated_with_ema"] is True
    assert by_step[8]["evaluated_with_ema"] is True
    assert "neg_mse" in by_step[6]["slices"]["val"]["aux"]

    # Interrupted run at stop_step (< K, == K, > K) must match full run bitwise after resuming to 8
    split_dir = tmp_path / f"split_{stop_step}"
    part1_cfg = RunConfig(
        run_dir=split_dir,
        total_steps=8,
        stop_at_step=stop_step,
        warmup_steps=4,
        ema_start_step=4,
        lr=1e-2,
        eval_every=2,
        ckpt_every=2,
        primary_metric="val",
        **ema_kwargs,
    )
    CudaEngineRunner(part1_cfg).run(recipe)

    # Changing ema_start_step on resume must be rejected before mutating weights
    wrong_cfg = RunConfig(
        run_dir=split_dir,
        total_steps=8,
        warmup_steps=4,
        ema_start_step=2,
        lr=1e-2,
        eval_every=2,
        ckpt_every=2,
        primary_metric="val",
        **ema_kwargs,
    )
    with pytest.raises(ValueError, match="Cannot resume"):
        CudaEngineRunner(wrong_cfg).run(recipe)

    part2_cfg = RunConfig(
        run_dir=split_dir,
        total_steps=8,
        warmup_steps=4,
        ema_start_step=4,
        lr=1e-2,
        eval_every=2,
        ckpt_every=2,
        primary_metric="val",
        **ema_kwargs,
    )
    CudaEngineRunner(part2_cfg).run(recipe)

    full_ckpt = torch.load(full_dir / "ckpt" / "latest" / "trainer_state.pt", map_location="cpu", weights_only=False)
    split_ckpt = torch.load(split_dir / "ckpt" / "latest" / "trainer_state.pt", map_location="cpu", weights_only=False)
    assert full_ckpt["ema"]["num_updates"] == 4
    assert split_ckpt["ema"]["num_updates"] == 4
    for k in full_ckpt["model"]:
        assert torch.equal(full_ckpt["model"][k], split_ckpt["model"][k])
        assert torch.equal(full_ckpt["ema"]["shadow"][k], split_ckpt["ema"]["shadow"][k])
