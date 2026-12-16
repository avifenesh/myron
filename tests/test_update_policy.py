"""Learning rate and EMA compatibility for short dense-model runs."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import nn

from myron.backends.torch_cuda import runner
from myron.contracts import ValDeltaGate
from myron.protocol import ParityReport, RunConfig, SliceMetric
from myron.recipes.asr_nbest import AsrNBestRecipe, NBestHypothesis, prepare_nbest_batch
from myron.weight_ops import ema_swa


def _legacy_recipe():
    def batches():
        return [
            prepare_nbest_batch(
                [
                    [
                        NBestHypothesis("כן", 0.0, (0.0,)),
                        NBestHypothesis("לא", -0.2, (v,)),
                    ]
                ],
                ["לא"],
            )
            for v in (0.2, -1.0, 1.0)
        ]

    return AsrNBestRecipe(
        batches(), {"primary": batches(), "other": batches()[:1]}, temperature=1.3
    )


def test_legacy_identity_and_host_shadow(tmp_path):
    cfg = RunConfig(
        tmp_path,
        total_steps=5,
        lr=0.05,
        warmup_steps=1,
        ckpt_every=2,
        eval_every=2,
        grad_accum=2,
        ema_decay=0.7,
    )
    signed = runner._resume_signature(_legacy_recipe(), cfg, ValDeltaGate(), 1)
    assert signed == "a2b8ed5a592e9bf1e600edc2050061392eee2b97491022b6d1cab5ba6122583c"
    assert runner._resume_signature(object(), cfg, ValDeltaGate(), 1) is None
    host = ema_swa.CpuEmaTracker(nn.Linear(3, 2), decay=0.7)
    assert set(host.state_dict()) == {"shadow", "num_updates", "decay"}
    assert runner.cosine_lr(0, cfg) == runner.cosine_lr(1, cfg) == cfg.lr
    assert runner.cosine_lr(4, cfg) > cfg.lr * cfg.min_lr_ratio


@pytest.mark.parametrize(
    ("total", "warm"), [(1, 0), (1, 1), (7, 2), (5, 5), (2708, 122)]
)
def test_end_of_step_cosine_matches_the_full_schedule(tmp_path, total, warm):
    cfg = RunConfig(
        tmp_path,
        total_steps=total,
        warmup_steps=warm,
        min_lr_ratio=0.15,
        lr=1.1e-6,
        torch_cosine_at_step_end=True,
    )
    for i in range(1, total + 1):
        ramp = min(1.0, i / warm) if warm else 1.0
        factor = ramp * (
            0.15
            + 0.425 * (1 + math.cos(math.pi * max(0, i - warm) / max(total - warm, 1)))
        )
        assert runner.cosine_lr(i - 1, cfg) == factor * cfg.lr
    if total > warm:
        assert runner.cosine_lr(total - 1, cfg) == 0.15 * cfg.lr


class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.theta = nn.Parameter(torch.tensor([0.25, 0.01, -0.003, -0.02]))
        self.fixed = nn.Parameter(torch.ones(1), requires_grad=False)
        self.register_buffer("scale", torch.ones(()))


def _copy(model):
    return model.theta.detach().clone()


@pytest.mark.parametrize("floor", [0.0, 0.014, 0.37, 1.0])
def test_dense_ema_warmup_and_exception_restore(floor):
    model = _Tiny()
    model.also = model.theta
    tracker = ema_swa.DeviceEmaTracker(model, update_floor=floor)
    assert set(tracker.shadow) == {"theta"}
    expected = _copy(model)
    with torch.no_grad():
        for i in range(1, 156):
            model.theta.add_(0.002 * math.sin(i))
            tracker.update(model)
            expected.lerp_(model.theta, max(floor, 2 / (i + 1)))
            assert torch.equal(tracker.shadow["theta"], expected)
    current = _copy(model)
    with pytest.raises(RuntimeError, match="deliberate"), tracker.swapped_into(model):
        assert torch.equal(model.theta, expected) and model.theta is model.also
        raise RuntimeError("deliberate")
    assert torch.equal(model.theta, current)
    state = tracker.state_dict()
    restored = ema_swa.DeviceEmaTracker(model, update_floor=floor)
    restored.load_state_dict(state)
    assert torch.equal(restored.shadow["theta"], expected)
    assert restored.num_updates == 155
    state["shadow"]["theta"].zero_()
    assert torch.equal(restored.shadow["theta"], expected) and torch.equal(
        tracker.shadow["theta"], expected
    )


class _Task:
    def __init__(self):
        self.model = _Tiny()
        self.initial = _copy(self.model)
        self.observed = []

    def build_state(self, cfg):
        return runner.TorchTrainState(self.model, self.optimizer(self.model))

    @staticmethod
    def optimizer(model):
        return torch.optim.AdamW(
            [model.theta], lr=0.005, betas=(0.9, 0.98), weight_decay=0.01
        )

    def parity_gate(self, state):
        return ParityReport(True, 0, 0, 1.0, 0)

    def build_data(self, cfg):
        return range(1, cfg.total_steps + 1), {"primary": [0]}

    @staticmethod
    def gradient(i):
        return torch.tensor([math.cos(i), math.sin(i), -0.25, 0.002])

    def forward_and_loss(self, state, batch):
        return state.model.theta.dot(self.gradient(batch)), {}

    def evaluate_slice(self, state, name, data):
        self.observed.append(_copy(state.model))
        return SliceMetric(float(not torch.equal(self.observed[-1], self.initial)), 1)


def _config(path: Path, **kw):
    return RunConfig(
        path,
        total_steps=12,
        warmup_steps=2,
        lr=0.005,
        min_lr_ratio=0.15,
        eval_every=12,
        ckpt_every=12,
        torch_cosine_at_step_end=True,
        torch_device_ema_floor=0.25,
        **kw,
    )


def _state(path):
    return torch.load(
        path / "ckpt/latest/trainer_state.pt", map_location="cpu", weights_only=False
    )


@pytest.mark.parametrize("partial", [True, False])
def test_exact_dense_update_restart_and_validation(tmp_path, partial):
    cfg = _config(tmp_path / "straight", save_trainable_only=partial)
    task = _Task()
    runner.CudaEngineRunner(cfg).run(task)
    model = _Tiny()
    optimizer = task.optimizer(model)
    expected = _copy(model)
    for i in range(1, 13):
        model.theta.grad = task.gradient(i)
        torch.nn.utils.clip_grad_norm_([model.theta], 1.0, foreach=True)
        factor = min(1.0, i / 2) * (
            0.15 + 0.425 * (1 + math.cos(math.pi * max(0, i - 2) / 10))
        )
        optimizer.param_groups[0]["lr"] = 0.005 * factor
        optimizer.step()
        expected.lerp_(_copy(model), max(0.25, 2 / (1 + i)))
    assert torch.equal(task.observed[-1], expected)
    assert torch.equal(task.model.theta, model.theta)
    assert not torch.equal(expected, model.theta)
    best = torch.load(cfg.run_dir / "best/weights.pt", weights_only=True)
    assert torch.equal(best["theta"], expected)
    assert ("fixed" in best) != partial
    assert "scale" in best
    split = replace(cfg, run_dir=tmp_path / "split")
    runner.CudaEngineRunner(replace(split, stop_at_step=5)).run(_Task())
    # A resumed job restores the step-zero gate and performs only the last validation.
    other = _Task()
    runner.CudaEngineRunner(split).run(other)
    assert torch.equal(other.model.theta, model.theta)
    assert torch.equal(other.observed[-1], expected)
    a, b = _state(cfg.run_dir), _state(split.run_dir)
    assert a["resume_identity"] == b["resume_identity"]
    for saved in (a, b):
        assert saved["ema"]["num_updates"] == saved["step"] == 12
        assert torch.equal(saved["ema"]["shadow"]["theta"], expected)
        assert torch.equal(saved["model"]["theta"], model.theta)
        for k, t in optimizer.state_dict()["state"][0].items():
            assert torch.equal(t, saved["optimizer"]["state"][0][k])
    logs = [
        json.loads(r) for r in (split.run_dir / "log.jsonl").read_text().splitlines()
    ]
    assert [r["lr"] for r in logs if r["event"] == "step"] == [
        runner.cosine_lr(i, cfg) for i in range(12)
    ]


@pytest.mark.parametrize("signed", [False, True])
@pytest.mark.parametrize(
    "change",
    [
        {"torch_device_ema_floor": None},
        {"torch_device_ema_floor": 0.8},
        {"torch_cosine_at_step_end": False},
        {"warmup_steps": 3},
    ],
)
def test_policy_change_blocks_resume(tmp_path, signed, change):
    cfg = _config(tmp_path)
    make = _legacy_recipe if signed else _Task
    runner.CudaEngineRunner(replace(cfg, stop_at_step=3)).run(make())
    with pytest.raises(ValueError, match="Cannot resume"):
        runner.CudaEngineRunner(replace(cfg, **change)).run(make())


@pytest.mark.parametrize(
    "key", ["missing", "name", "dtype", "shape", "floor", "step", "nan", "kind"]
)
def test_corrupt_shadow_blocks_resume_before_model_load(tmp_path, key):
    cfg = _config(tmp_path)
    runner.CudaEngineRunner(replace(cfg, stop_at_step=3)).run(_Task())
    state = _state(tmp_path)
    ema = state["ema"]
    if key == "missing":
        state.pop("ema")
    elif key == "name":
        ema["shadow"]["other"] = ema["shadow"].pop("theta")
    elif key == "dtype":
        ema["shadow"]["theta"] = ema["shadow"]["theta"].double()
    elif key == "shape":
        ema["shadow"]["theta"] = torch.ones(1)
    elif key == "floor":
        ema["update_floor"] = 0.9
    elif key == "step":
        ema["num_updates"] += 1
    elif key == "nan":
        ema["shadow"]["theta"][0] = math.nan
    else:
        ema["kind"] = "unsupported"
    torch.save(state, cfg.run_dir / "ckpt/latest/trainer_state.pt")
    task = _Task()
    with (
        patch.object(
            task.model, "load_state_dict", side_effect=AssertionError("late check")
        ),
        pytest.raises(ValueError, match="EMA"),
    ):
        runner.CudaEngineRunner(cfg).run(task)


@pytest.mark.parametrize("bad", [-0.1, 1.01, math.nan, math.inf, True])
def test_reject_invalid_device_floor(tmp_path, bad):
    cfg = replace(_config(tmp_path), torch_device_ema_floor=bad)
    with pytest.raises(ValueError, match="EMA"):
        runner.CudaEngineRunner(cfg).run(_Task())


def test_ema_modes_exclude_each_other(tmp_path):
    with pytest.raises(ValueError, match="EMA"):
        runner.CudaEngineRunner(_config(tmp_path, ema_decay=0.9)).run(_Task())


def test_refuse_parameter_replacement_before_moving_the_shadow():
    model = _Tiny()
    tracker = ema_swa.DeviceEmaTracker(model, update_floor=0.5)
    initial = tracker.shadow["theta"].clone()
    model.theta = nn.Parameter(torch.ones(1))
    with pytest.raises(ValueError, match="EMA"):
        tracker.update(model)
    assert tracker.num_updates == 0
    assert torch.equal(tracker.shadow["theta"], initial)


def test_wrong_cosine_flag_is_rejected(tmp_path):
    cfg = replace(_config(tmp_path), torch_cosine_at_step_end="false")
    with pytest.raises(ValueError, match="bool"):
        runner.CudaEngineRunner(cfg).run(_Task())


def test_opting_into_zero_floor_signs_the_schedule_with_canonical_types(tmp_path):
    task = _Task()
    left = replace(_config(tmp_path), torch_device_ema_floor=0, torch_cosine_at_step_end=False)
    right = replace(left, torch_device_ema_floor=0.0)
    gate = ValDeltaGate()
    stored = runner._resume_signature(task, left, gate, 1)
    assert stored is not None and stored == runner._resume_signature(task, right, gate, 1)
