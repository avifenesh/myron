"""Device EMA warmup laws and restart compatibility."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from myron.backends.torch_cuda import runner
from myron.contracts import ValDeltaGate
from myron.protocol import ParityReport, RunConfig
from myron.weight_ops.ema_swa import DeviceEmaTracker


def test_signature_and_checkpoint_default_preserved(tmp_path):
    cfg = RunConfig(tmp_path, total_steps=73, lr=0.001, torch_device_ema_floor=0.012)
    original = "6ff22f8020a2dd3753157d627ac9cf0c6e086a3333ff2c8528c78ddd91743e6c"
    for option in (cfg, replace(cfg, torch_device_ema_warmup="linear")):
        assert runner._resume_signature(object(), option, ValDeltaGate(), 1) == original
    updated = replace(cfg, torch_device_ema_warmup="uniform")
    assert runner._resume_signature(object(), updated, ValDeltaGate(), 1) != original
    state = DeviceEmaTracker(nn.Linear(3, 3), update_floor=0.012).state_dict()
    assert set(state) == {"kind", "update_floor", "num_updates", "shadow"}
    assert state["kind"] == "device_lerp_v1"


@pytest.mark.parametrize("warmup", ["linear", "uniform"])
@pytest.mark.parametrize("floor", [0, 0.012, 0.5, 1])
def test_reference_after_every_update_and_restore(warmup, floor):
    torch.manual_seed(817)
    m = nn.Linear(3, 2)
    tracker = DeviceEmaTracker(m, update_floor=floor, warmup=warmup)
    expected = {k: v.detach().clone() for k, v in m.named_parameters()}
    for step in range(1, 196):
        with torch.no_grad():
            for v in m.parameters():
                v.copy_(torch.randn_like(v))
            weight = max(floor, 1 / step if warmup == "uniform" else 2 / (step + 1))
            torch._foreach_lerp_(list(expected.values()), list(m.parameters()), weight)
            tracker.update(m)
        assert tracker.num_updates == step
        torch.testing.assert_close(tracker.shadow, expected, rtol=0, atol=0)
        if step in {1, 2, 82, 83, 84, 165, 166}:
            state = tracker.state_dict()
            tracker = DeviceEmaTracker(m, update_floor=floor, warmup=warmup)
            tracker.load_state_dict(state, expected_updates=step)
            torch.testing.assert_close(tracker.shadow, expected, rtol=0, atol=0)


@pytest.mark.parametrize("uniform", [True, False])
def test_reject_cross_policy_before_mutation(uniform):
    m = nn.Linear(2, 2)
    a, b = ("uniform", "linear") if uniform else ("linear", "uniform")
    x = DeviceEmaTracker(m, update_floor=0.1, warmup=a)
    y = DeviceEmaTracker(m, update_floor=0.1, warmup=b)
    with torch.no_grad():
        m.weight.add_(1)
    x.update(m)
    before = y.state_dict()
    with pytest.raises(ValueError, match="incompatible"):
        y.load_state_dict(x.state_dict(), expected_updates=1)
    assert y.num_updates == 0
    torch.testing.assert_close(y.shadow, before["shadow"], rtol=0, atol=0)
    with pytest.raises(ValueError, match="incompatible"):
        DeviceEmaTracker.validated(
            x.state_dict(), dict(m.named_parameters()), 0.1, 1, warmup=b
        )


@pytest.mark.parametrize(
    "name", [True, False, 1, None, [], {}, 0.0, "constant", "Uniform", ""]
)
def test_unspecified_warmups_rejected(tmp_path, name):
    with pytest.raises(ValueError, match="warmup"):
        DeviceEmaTracker(nn.Linear(2, 2), update_floor=0.1, warmup=name)
    cfg = RunConfig(tmp_path, torch_device_ema_floor=0.1, torch_device_ema_warmup=name)
    with pytest.raises(ValueError, match="warmup"):
        runner._resume_signature(object(), cfg, ValDeltaGate(), 1)


def test_uniform_requires_device_tracker(tmp_path):
    cfg = RunConfig(tmp_path, torch_device_ema_warmup="uniform")
    with pytest.raises(ValueError, match="torch_device_ema_floor"):
        runner._resume_signature(object(), cfg, ValDeltaGate(), 1)


class Small:
    def build_state(self, cfg):
        net = nn.Linear(2, 3)
        return runner.TorchTrainState(net)

    def parity_gate(self, state):
        return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

    def build_data(self, cfg):
        return [torch.tensor([float(k), -1.0]) for k in range(1, 8)], {}

    def forward_and_loss(self, state, batch):
        return state.model(batch).square().sum(), {}


@pytest.mark.parametrize("strict", [True, False])
def test_uniform_checkpoint_is_independent_of_optimizer_guard(tmp_path, strict):
    cfg = RunConfig(
        tmp_path,
        total_steps=6,
        stop_at_step=3,
        eval_every=0,
        ckpt_every=6,
        warmup_steps=1,
        torch_device_ema_floor=0.012,
        torch_device_ema_warmup="uniform",
        torch_strict_optimizer_resume=strict,
    )
    assert runner.CudaEngineRunner(cfg).run(Small()).completed_steps == 3
    path = tmp_path / "ckpt/latest/trainer_state.pt"
    data = path.read_bytes()
    cfg = replace(cfg, stop_at_step=None)
    with (
        patch.object(nn.Module, "load_state_dict", side_effect=AssertionError),
        pytest.raises(ValueError, match="Cannot resume"),
    ):
        runner.CudaEngineRunner(replace(cfg, torch_device_ema_warmup="linear")).run(
            Small()
        )
    assert path.read_bytes() == data
    saved = torch.load(path, map_location="cpu", weights_only=False)
    saved["ema"]["kind"] = "device_lerp_v1"
    torch.save(saved, path)
    with (
        patch.object(nn.Module, "load_state_dict", side_effect=AssertionError),
        pytest.raises(ValueError, match="incompatible"),
    ):
        runner.CudaEngineRunner(cfg).run(Small())
    path.write_bytes(data)
    assert runner.CudaEngineRunner(cfg).run(Small()).completed_steps == 6
    whole = tmp_path / "full"
    runner.CudaEngineRunner(replace(cfg, run_dir=whole)).run(Small())
    final = torch.load(path, map_location="cpu", weights_only=False)
    expected = torch.load(
        whole / path.relative_to(tmp_path), map_location="cpu", weights_only=False
    )
    torch.testing.assert_close(final["model"], expected["model"], rtol=0, atol=0)
    torch.testing.assert_close(
        final["ema"]["shadow"], expected["ema"]["shadow"], rtol=0, atol=0
    )
    assert (tmp_path / "log.jsonl").read_bytes() == (whole / "log.jsonl").read_bytes()
