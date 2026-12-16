"""Strict optimizer restart identity, including equal-shaped parameters."""

from __future__ import annotations

import copy
from dataclasses import replace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from myron.backends.torch_cuda import runner
from myron.backends.torch_cuda.optimizer_identity import (
    optimizer_identity,
    verify_optimizer_state,
)
from myron.protocol import ParityReport, RunConfig


class Recipe:
    def __init__(self, variant="base", *, named=False):
        self.variant = variant
        self.named = named

    def build_state(self, cfg):
        net = nn.ParameterDict(
            {k: nn.Parameter(torch.full((2, 3), i * 0.1)) for i, k in enumerate("abcd")}
        )
        net["unused"] = nn.Parameter(torch.ones(2), requires_grad=False)
        groups = []
        for i, names in enumerate([["a", "b"], ["c", "d"]]):
            if self.variant == "reverse" and i == 0:
                names.reverse()
            opt = {
                "params": [net[k] for k in names],
                "lr_mult": 1.0 if i else 0.25,
                "weight_decay": 0.01 if i else 0.0,
            }
            if self.named:
                opt["param_names"] = names
            groups.append(opt)
        if self.variant == "mult":
            groups[0]["lr_mult"] = 0.5
        if self.variant == "group_order":
            groups.reverse()
        if self.variant == "decay":
            groups[0]["weight_decay"] = 0.04
        if self.variant == "dtype":
            net.double()
        if self.variant == "shape":
            net["a"].data = net["a"].data.reshape(3, 2)
        cls = torch.optim.Adam if self.variant == "algorithm" else torch.optim.AdamW
        opt = cls(
            groups, betas=(0.9, 0.97 if self.variant == "beta" else 0.98), foreach=False
        )
        self.state = runner.TorchTrainState(net, opt)
        return self.state

    def parity_gate(self, state):
        return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

    def build_data(self, cfg):
        return [0, 1, 2, 3, 4], {}

    def forward_and_loss(self, state, batch):
        if self.variant == "mutate":
            state.optimizer.param_groups[0]["lr_mult"] = 0.3
        terms = [
            (x * (i + 1) - batch).square().mean()
            for i, x in enumerate(state.model.parameters())
            if x.requires_grad
        ]
        return torch.stack(terms).sum(), {}


def config(path):
    return RunConfig(
        path,
        total_steps=5,
        eval_every=0,
        ckpt_every=2,
        warmup_steps=1,
        lr=0.01,
        torch_cosine_at_step_end=True,
        torch_device_ema_floor=0.03,
        torch_strict_optimizer_resume=True,
    )


def run(cfg, job=None):
    return runner.CudaEngineRunner(cfg).run(job or Recipe())


def _assert_identical(a, b):
    assert type(a) is type(b)
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            _assert_identical(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        for x, y in zip(a, b, strict=True):
            _assert_identical(x, y)
    elif isinstance(a, torch.Tensor):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    else:
        assert a == b


def checkpoint(path):
    return path / "ckpt/latest/trainer_state.pt"


def read(path):
    return torch.load(checkpoint(path), map_location="cpu", weights_only=False)


@pytest.mark.parametrize("partial", [True, False])
@pytest.mark.parametrize("names", [True, False])
def test_resume_exact(tmp_path, partial, names):
    whole = replace(config(tmp_path / "full"), save_trainable_only=partial)
    short = replace(whole, run_dir=tmp_path / "resume", stop_at_step=2)
    run(whole, Recipe(named=names))
    run(short, Recipe(named=names))
    assert (
        run(replace(short, stop_at_step=None), Recipe(named=names)).completed_steps == 5
    )
    full, restored = read(whole.run_dir), read(short.run_dir)
    assert full["resume_identity"] == restored["resume_identity"]
    for key in ("model", "optimizer", "ema", "torch_rng", "step", "batches_consumed"):
        _assert_identical(full[key], restored[key])
    assert (whole.run_dir / "log.jsonl").read_bytes() == (
        short.run_dir / "log.jsonl"
    ).read_bytes()


@pytest.mark.parametrize("names", [True, False])
@pytest.mark.parametrize(
    "variant",
    ["reverse", "mult", "group_order", "beta", "algorithm", "decay", "dtype", "shape"],
)
def test_group_drift_rejected_before_any_restore(tmp_path, variant, names):
    cfg = config(tmp_path)
    run(replace(cfg, stop_at_step=2), Recipe(named=names))
    unchanged = checkpoint(tmp_path).read_bytes()
    log = (tmp_path / "log.jsonl").read_bytes()
    with (
        patch.object(nn.Module, "load_state_dict", side_effect=AssertionError),
        patch.object(
            torch.optim.Optimizer, "load_state_dict", side_effect=AssertionError
        ),
        patch.object(
            runner.DeviceEmaTracker, "load_state_dict", side_effect=AssertionError
        ),
        pytest.raises(ValueError, match="Cannot resume"),
    ):
        run(cfg, Recipe(variant, named=names))
    assert checkpoint(tmp_path).read_bytes() == unchanged
    assert (tmp_path / "log.jsonl").read_bytes() == log


@pytest.mark.parametrize(
    "variant",
    [
        "id",
        "bool_id",
        "length",
        "missing",
        "unordered",
        "lr_mult",
        "beta",
        "names",
        "state",
        "state_type",
        "negative_lr",
        "none",
        "swap",
    ],
)
def test_modified_optimizer_record_fails_closed(tmp_path, variant):
    cfg = config(tmp_path)
    run(replace(cfg, stop_at_step=2), Recipe(named=True))
    d = read(tmp_path)
    opt = d["optimizer"]
    g = opt["param_groups"][0]
    if variant == "id":
        g["params"][0] = 12
    if variant == "bool_id":
        g["params"][0] = False
    if variant == "length":
        g["params"].pop()
    if variant == "missing":
        del d["optimizer"]
    if variant == "unordered":
        g["params"].reverse()
    if variant == "lr_mult":
        g["lr_mult"] = 0.4
    if variant == "beta":
        g["betas"] = (0.9, 0.99)
    if variant == "names":
        g["param_names"].reverse()
    if variant == "state":
        opt["state"][12] = {}
    if variant == "state_type":
        opt["state"] = None
    if variant == "negative_lr":
        g["lr"] = -1.0
    if variant == "none":
        d["optimizer"] = None
    if variant == "swap":
        opt["param_groups"].reverse()
    torch.save(d, checkpoint(tmp_path))
    original = checkpoint(tmp_path).read_bytes()
    with (
        patch.object(
            runner.DeviceEmaTracker, "load_state_dict", side_effect=AssertionError
        ),
        pytest.raises(ValueError, match="optimizer"),
    ):
        run(cfg, Recipe(named=True))
    assert checkpoint(tmp_path).read_bytes() == original


def test_before_first_step_and_without_stream_hook(tmp_path):
    cfg = replace(
        config(tmp_path), torch_cosine_at_step_end=False, torch_device_ema_floor=None
    )
    assert run(replace(cfg, deadline_minutes=1e-14)).stopped_by_deadline
    prev = read(tmp_path)
    assert (
        prev["step"] == 0
        and prev["optimizer"]["state"] == {}
        and prev["resume_identity"]
    )
    with pytest.raises(ValueError, match="Cannot resume"):
        run(cfg, Recipe("reverse"))
    assert run(cfg).completed_steps == 5


def test_legacy_checkpoint_and_opt_in_are_distinct(tmp_path):
    cfg = replace(config(tmp_path), torch_strict_optimizer_resume=False, stop_at_step=2)
    run(cfg)
    with pytest.raises(ValueError, match="Cannot resume"):
        run(config(tmp_path))
    assert run(replace(cfg, stop_at_step=None)).completed_steps == 5


@pytest.mark.parametrize("flag", [1, None, "yes"])
def test_no_truthy_coercion(tmp_path, flag):
    with pytest.raises(ValueError, match="torch_strict_optimizer_resume"):
        run(replace(config(tmp_path), torch_strict_optimizer_resume=flag))


def test_static_settings_may_not_change_before_save(tmp_path):
    with pytest.raises(ValueError, match="optimizer"):
        run(config(tmp_path), Recipe("mutate"))
    assert not checkpoint(tmp_path).exists()


def test_names_and_aliases_without_tensor_data():
    m = nn.Linear(2, 2)
    opt = torch.optim.SGD(m.parameters(), lr=0.7, momentum=0.9)
    a = optimizer_identity(m, opt)
    with torch.no_grad():
        m.weight.add_(1)
    opt.param_groups[0]["lr"] = 1e-7
    assert optimizer_identity(m, opt) == a
    m.alias = m.weight
    b = optimizer_identity(m, opt)
    assert a != b
    verify_optimizer_state(b, m, opt, opt.state_dict())
    m.alias = nn.Parameter(m.weight.detach().clone())
    assert optimizer_identity(m, opt) != b


@pytest.mark.parametrize(
    "bad", [float("nan"), float("inf"), object(), torch.tensor(1.0), {1: "a"}]
)
def test_unsupported_group_options_rejected(bad):
    state = Recipe().build_state(None)
    state.optimizer.param_groups[0]["custom"] = bad
    with pytest.raises(ValueError, match="optimizer"):
        optimizer_identity(state.model, state.optimizer)


def test_type_sensitive_options_and_stable_mapping_order():
    state = Recipe().build_state(None)
    m, opt = state.model, state.optimizer
    g = opt.param_groups[0]
    g["custom"] = {"a": [1, True], "b": ("x", None)}
    sig = optimizer_identity(m, opt)
    g["custom"] = {"b": ("x", None), "a": [1, True]}
    assert optimizer_identity(m, opt) == sig
    g["custom"]["a"] = (1, True)
    assert optimizer_identity(m, opt) != sig
    g["custom"]["a"] = [1, 1]
    assert optimizer_identity(m, opt) != sig


@pytest.mark.parametrize(
    "variant",
    ["repeat", "external", "bad_names", "negative", "bad_mult", "bad_lr", "wrong_name"],
)
def test_invalid_live_binding(variant):
    state = Recipe(named=True).build_state(None)
    opt = state.optimizer
    g = opt.param_groups[0]
    if variant == "repeat":
        g["params"].append(g["params"][0])
    if variant == "external":
        g["params"][1] = nn.Parameter(torch.ones((2, 3)))
    if variant == "bad_names":
        g["param_names"].pop()
    if variant == "wrong_name":
        g["param_names"].reverse()
    if variant == "negative":
        g["lr_mult"] = -1
    if variant == "bad_mult":
        g["lr_mult"] = True
    if variant == "bad_lr":
        g["lr"] = float("nan")
    with pytest.raises(ValueError, match="optimizer"):
        optimizer_identity(state.model, opt)


def test_missing_moments_for_unused_parameters_allowed():
    state = Recipe().build_state(None)
    opt = state.optimizer
    state.model["a"].sum().backward()
    opt.step()
    saved = copy.deepcopy(opt.state_dict())
    assert len(saved["state"]) == 1
    verify_optimizer_state(
        optimizer_identity(state.model, opt), state.model, opt, saved
    )
