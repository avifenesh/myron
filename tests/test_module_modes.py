"""Keep explicitly configured module modes while training, validating and restarting."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from myron.backends.torch_cuda import runner
from myron.backends.torch_cuda.module_modes import ModuleModes
from myron.contracts import ValDeltaGate
from myron.protocol import ParityReport, RunConfig, SliceMetric


def flags(model):
    return tuple(module.training for module in model.modules())


def tree():
    # A shared leaf must be restored *after* each parent, including a later alias.
    shared = nn.Dropout(0.4)
    net = nn.Module()
    net.early = nn.Sequential(nn.Linear(3, 3), shared)
    net.late = nn.Sequential(nn.Linear(3, 3), shared)
    net.early.eval()
    net.late.train()
    shared.eval()
    return net


def test_shared_children_and_topology():
    net = tree()
    policy = ModuleModes(net)
    expected = flags(net)
    assert ModuleModes(tree()).identity == policy.identity
    net.eval()
    policy.restore(net)
    assert flags(net) == expected
    assert net.early[1] is net.late[1]
    net.late[1] = nn.Dropout(0.4).eval()
    assert ModuleModes(net).identity != policy.identity
    with pytest.raises(ValueError, match="module"):
        policy.verify(net)


def test_distinguish_classes_names_and_flags():
    key = ModuleModes(tree()).identity
    net = tree()
    net.early[0] = nn.Identity().eval()
    assert ModuleModes(net).identity != key
    net = tree()
    net.extra = net.early
    assert ModuleModes(net).identity != key
    net = tree()
    net.early.train()
    assert ModuleModes(net).identity != key


def test_restore_overrides_and_recheck_flags():
    calls = []

    class Observer(nn.Identity):
        def train(self, mode=True):
            calls.append(mode)
            return super().train(mode)

    net = nn.Sequential(Observer(), nn.Dropout().eval())
    policy = ModuleModes(net)
    net.eval()
    policy.restore(net)
    assert calls == [False, True]
    assert flags(net) == (True, True, False)
    net[0].training = False
    with (
        patch.object(net[0], "train", return_value=net[0]),
        pytest.raises(ValueError, match="module"),
    ):
        policy.restore(net)


def test_invalid_topology_and_mode():
    net = tree()
    net.early.training = 0
    with pytest.raises(ValueError, match="bool"):
        ModuleModes(net)
    net = tree()
    net.loop = net
    with pytest.raises(ValueError, match="cycle|cyclic"):
        ModuleModes(net)


def test_legacy_signature_unchanged(tmp_path):
    cfg = RunConfig(
        tmp_path,
        total_steps=4,
        lr=0.0003,
        torch_device_ema_floor=0.012,
        torch_device_ema_warmup="uniform",
    )
    for saved in (cfg, replace(cfg, torch_preserve_module_modes=False)):
        assert runner._resume_signature(object(), saved, ValDeltaGate(), 1) == (
            "d98027a15c83f7f01437e871bffab2fba7383df0870375d212c1dc3489476b81"
        )
    assert (
        runner._resume_signature(object(), RunConfig(tmp_path), ValDeltaGate(), 1)
        is None
    )
    enabled = RunConfig(tmp_path, torch_preserve_module_modes=True)
    with pytest.raises(ValueError, match="mode"):
        runner._resume_signature(object(), enabled, ValDeltaGate(), 1)
    key = ModuleModes(tree()).identity
    assert runner._resume_signature(object(), enabled, ValDeltaGate(), 1, mode_key=key)


class Task:
    def __init__(self, *, variant="stable", validate=True):
        self.variant = variant
        self.validate = validate
        self.values = []
        self.steps = []
        self.validations = []

    def build_state(self, cfg):
        self.net = nn.Sequential(
            nn.Sequential(nn.Linear(3, 3), nn.BatchNorm1d(3), nn.Dropout(0.4)),
            nn.Sequential(nn.Linear(3, 3), nn.Dropout(0.2)),
            nn.Linear(3, 1),
        )
        self.net[0].requires_grad_(False).eval()
        # Frozen weights need not imply disabled dropout, or the reverse.
        self.net[1][1].eval()
        if self.variant == "changed":
            self.net[0][2].train()
        if self.variant == "root_eval":
            self.net.eval()
            self.net[1].train()
        self.modes = flags(self.net)
        return runner.TorchTrainState(self.net)

    def parity_gate(self, state):
        if self.variant in ("check", "parity_error"):
            self.net.eval()
        if self.variant == "parity_error":
            raise RuntimeError("parity error")
        return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

    def build_data(self, cfg):
        return [1, 2, 3, 4], {"primary": [0]} if self.validate else {}

    def forward_and_loss(self, state, batch):
        self.steps.append(flags(self.net))
        x = torch.arange(12).view(4, 3).float() / 8
        loss = (self.net(x) - batch).square().mean()
        self.values.append(loss.item())
        if self.variant == "drift":
            self.net[0].train()
        return loss, {}

    def evaluate_slice(self, state, name, stream):
        self.validations.append(flags(self.net))
        assert not any(self.validations[-1])
        if self.variant == "fail" and self.values:
            raise RuntimeError("validation error")
        return SliceMetric(1.0 + len(self.values), 1)


def config(path, **kw):
    return replace(
        RunConfig(
            path,
            total_steps=4,
            warmup_steps=1,
            lr=0.002,
            eval_every=2,
            ckpt_every=2,
            seed=2101,
            torch_preserve_module_modes=True,
        ),
        **kw,
    )


def run(cfg, task):
    return runner.CudaEngineRunner(cfg).run(task)


def ckpt(cfg):
    return cfg.run_dir / "ckpt/latest/trainer_state.pt"


@pytest.mark.parametrize("variant", ["stable", "check", "root_eval", "changed"])
@pytest.mark.parametrize("validate", [True, False])
def test_mode_policy_across_steps_and_validation(tmp_path, variant, validate):
    task = Task(variant=variant, validate=validate)
    assert run(config(tmp_path), task).completed_steps == 4
    assert task.steps == [task.modes] * 4
    assert flags(task.net) == task.modes
    assert task.net[0][1].num_batches_tracked.item() == 0
    assert len(task.validations) == (3 if validate else 0)


def test_disabled_uses_existing_model_train_path(tmp_path):
    task = Task()
    run(config(tmp_path, torch_preserve_module_modes=False), task)
    assert all(all(s) for s in task.steps)
    assert task.net[0][1].num_batches_tracked.item() == 4


@pytest.mark.parametrize("variant", ["fail", "parity_error"])
@pytest.mark.parametrize("ema", ["none", "host", "device"])
def test_exception_restores_original_flags(tmp_path, variant, ema):
    options = {"host": {"ema_decay": 0.8}, "device": {"torch_device_ema_floor": 0.01}}
    task = Task(variant=variant)
    with pytest.raises(RuntimeError, match="error"):
        run(config(tmp_path, **options.get(ema, {})), task)
    assert flags(task.net) == task.modes
    assert not ckpt(config(tmp_path)).exists()


@pytest.mark.parametrize("value", ["false", 0, 1, None])
def test_bad_option(tmp_path, value):
    with pytest.raises(ValueError, match="bool"):
        run(config(tmp_path, torch_preserve_module_modes=value), Task())


@pytest.mark.parametrize("save_partial", [False, True])
@pytest.mark.parametrize("optimizer_guard", [False, True])
def test_resume_identity_precedes_mutation(tmp_path, save_partial, optimizer_guard):
    cfg = config(
        tmp_path,
        torch_strict_optimizer_resume=optimizer_guard,
        save_trainable_only=save_partial,
        torch_device_ema_floor=0.01,
    )
    task = Task()
    run(replace(cfg, stop_at_step=2), task)
    original = ckpt(cfg).read_bytes()
    for attempt, variant in (
        (cfg, "changed"),
        (replace(cfg, torch_preserve_module_modes=False), "stable"),
    ):
        with (
            patch.object(nn.Sequential, "load_state_dict", side_effect=AssertionError),
            patch.object(
                torch.optim.AdamW, "load_state_dict", side_effect=AssertionError
            ),
            pytest.raises(ValueError, match="Cannot resume"),
        ):
            run(attempt, Task(variant=variant))
        assert ckpt(cfg).read_bytes() == original
    resumed = Task()
    run(cfg, resumed)
    full = Task()
    run(replace(cfg, run_dir=tmp_path / "full"), full)
    assert full.values == task.values + resumed.values
    assert resumed.steps == [task.modes] * 2
    assert flags(resumed.net) == task.modes
    torch.testing.assert_close(
        full.net.state_dict(), resumed.net.state_dict(), atol=0, rtol=0
    )


def test_legacy_unsigned_checkpoint_is_not_upgraded(tmp_path):
    run(config(tmp_path, torch_preserve_module_modes=False, stop_at_step=2), Task())
    with pytest.raises(ValueError, match="Cannot resume"):
        run(config(tmp_path), Task())


@pytest.mark.parametrize("validate", [True, False])
def test_refuse_policy_drift_before_publication(tmp_path, validate):
    cfg = config(tmp_path)
    with pytest.raises(ValueError, match="module"):
        run(cfg, Task(variant="drift", validate=validate))
    assert not ckpt(cfg).exists()


def test_check_after_data_setup(tmp_path):
    class Drift(Task):
        def build_data(self, cfg):
            self.net[0].train()
            return super().build_data(cfg)

    task = Drift()
    with pytest.raises(ValueError, match="module"):
        run(config(tmp_path), task)
    assert not task.steps


def test_bad_eval_override_restores_policy(tmp_path):
    class Active(nn.Identity):
        def train(self, mode=True):
            return self

    class BadValidation(Task):
        def build_state(self, cfg):
            state = super().build_state(cfg)
            state.model.append(Active())
            self.modes = flags(self.net)
            return state

    task = BadValidation()
    with pytest.raises(ValueError, match="evaluation mode"):
        run(config(tmp_path), task)
    assert not task.validations
    assert flags(task.net) == task.modes
