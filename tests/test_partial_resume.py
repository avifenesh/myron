"""Signed restarts for adapters trained on a fixed base."""

from __future__ import annotations

import random
import shutil
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch import nn

from myron.adapters.lora import inject_lora
from myron.backends.torch_cuda import runner
from myron.backends.torch_cuda.partial_resume import PartialResume, _BLOCK_BYTES, _blocks
from myron.contracts import ValDeltaGate
from myron.protocol import ParityReport, RunConfig, SliceMetric


class Demo:
    def __init__(self, change="none"):
        self.change = change

    def build_state(self, cfg):
        net = nn.Sequential(nn.Linear(5, 4, bias=False))
        net.register_buffer("ticks", torch.tensor(0))
        net.register_buffer("scratch", torch.tensor(1.0), persistent=False)
        assert inject_lora(net, ("0",), rank=2, alpha=4) == 1
        with torch.no_grad():
            if self.change == "frozen":
                net[0].base.weight[0, 0] += 0.25
            if self.change == "trained":
                net[0].lora_a.fill_(-0.3)
                net.ticks.fill_(900)
        self.model = net
        return runner.TorchTrainState(net)

    def parity_gate(self, state):
        return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

    def build_data(self, cfg):
        return list(range(6)), {"primary": [1]}

    def forward_and_loss(self, state, batch):
        self.model.ticks.add_(1)
        if self.change == "drift":
            self.model[0].base.weight[0, 1].add_(1)
        return (self.model(torch.randn(2, 5)) - batch * 0.1).square().mean(), {}

    def evaluate_slice(self, state, name, batches):
        return SliceMetric(1.0, 1)


def config(root: Path):
    return RunConfig(
        root,
        total_steps=6,
        eval_every=2,
        ckpt_every=3,
        lr=0.03,
        warmup_steps=1,
        save_trainable_only=True,
        torch_strict_partial_resume=True,
        torch_device_ema_floor=0.1,
    )


def train(cfg, change="none"):
    job = Demo(change)
    runner.CudaEngineRunner(cfg).run(job)
    return job.model


def checkpoint(root):
    return root / "ckpt/latest/trainer_state.pt"


def read(root):
    return torch.load(checkpoint(root), map_location="cpu", weights_only=False)


def test_changed_base_rejected_before_loading(tmp_path):
    cfg = config(tmp_path)
    train(replace(cfg, stop_at_step=3))
    with (
        patch.object(nn.Module, "load_state_dict", side_effect=AssertionError),
        patch.object(runner.DeviceEmaTracker, "load_state_dict", side_effect=AssertionError),
        patch.object(torch.optim.AdamW, "load_state_dict", side_effect=AssertionError),
        pytest.raises(ValueError, match="Cannot resume"),
    ):
        train(cfg, "frozen")


def assert_exact(a, b):
    assert type(a) is type(b)
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for name in a:
            assert_exact(a[name], b[name])
    elif isinstance(a, (list, tuple)):
        for x, y in zip(a, b, strict=True):
            assert_exact(x, y)
    elif isinstance(a, np.ndarray):
        np.testing.assert_array_equal(a, b)
    elif isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and torch.equal(a, b)
    else:
        assert a == b


@pytest.mark.parametrize("partial,change", [(True, "trained"), (False, "frozen")])
@pytest.mark.parametrize("ema", ["cpu", "device", "none"])
def test_identical_restart_after_move(tmp_path, partial, change, ema):
    cfg = replace(
        config(tmp_path / "single"),
        save_trainable_only=partial,
        ema_decay=0.9 if ema == "cpu" else 0,
        torch_device_ema_floor=0.1 if ema == "device" else None,
        torch_strict_optimizer_resume=True,
        torch_preserve_module_modes=True,
        torch_require_finite_update=True,
    )
    ref = train(cfg)
    split = tmp_path / "split"
    train(replace(cfg, run_dir=tmp_path / "old", stop_at_step=3))
    shutil.move(tmp_path / "old", split)
    payload = read(split)
    assert payload["step"] == 3 and payload["is_partial"] is partial
    assert set(payload["model"]) == {"0.lora_a", "0.lora_b", "ticks"} | (
        set() if partial else {"0.base.weight"}
    )
    resumed = train(replace(cfg, run_dir=split, ckpt_every=2), change)
    assert resumed.ticks.item() == 6
    assert_exact(ref.state_dict(), resumed.state_dict())
    assert_exact(read(cfg.run_dir), read(split))
    for path in ("best/weights.pt", "best_raw/weights.pt"):
        a, b = (torch.load(p / path, map_location="cpu", weights_only=True) for p in (cfg.run_dir, split))
        assert_exact(a, b)
        assert a.keys() == payload["model"].keys()
    assert (split / "log.jsonl").read_text() == (cfg.run_dir / "log.jsonl").read_text()


def test_only_flag_binds_signature_and_preserves_legacy(tmp_path):
    class Sample:
        def resume_identity(self):
            return "demo-v1"

    Sample.__qualname__ = "Sample"
    Sample.__module__ = "__main__"
    cfg = RunConfig(tmp_path, save_trainable_only=True)
    sig = runner._resume_signature
    gate = ValDeltaGate()
    assert sig(Demo(), cfg, gate, 1) is None
    # Digest from the parent release, including the original default settings.
    assert sig(Sample(), cfg, gate, 1) == "cd5f463f390976ee392ab79a2fdb2fc57354c274af01fa3b9fe06e39bee96dfa"
    strict = replace(cfg, torch_strict_partial_resume=True)
    with pytest.raises(ValueError, match="model identity"):
        sig(Demo(), strict, gate, 1)
    signed = sig(Demo(), strict, gate, 1, partial_key="base")
    assert signed and signed != sig(Demo(), strict, gate, 1, partial_key="other")
    with pytest.raises(ValueError, match="must be a bool"):
        sig(Demo(), replace(cfg, torch_strict_partial_resume=1), gate, 1)
    with pytest.raises(ValueError, match="save_trainable_only"):
        PartialResume.capture(nn.Linear(2, 1), 1)


@pytest.mark.parametrize("strict", [False, True])
def test_cannot_switch_restart_contract(tmp_path, strict):
    cfg = config(tmp_path)
    train(replace(cfg, stop_at_step=3, torch_strict_partial_resume=strict))
    with pytest.raises(ValueError, match="Cannot resume"):
        train(replace(cfg, torch_strict_partial_resume=not strict))


@pytest.mark.parametrize("is_partial", [True, False])
def test_preflight_model_before_ema_optimizer_rng_or_gate(tmp_path, is_partial):
    cfg = replace(config(tmp_path), stop_at_step=3, save_trainable_only=is_partial)
    job = Demo()
    engine = runner.CudaEngineRunner(cfg)
    engine.run(job)
    net = job.model
    original = read(tmp_path)
    state = original["model"]
    a = state["0.lora_a"]
    frozen = "0.base.weight"
    changes = [
        {"is_partial": None},
        {"is_partial": not is_partial},
        {"is_partial": int(is_partial)},
        {"model": None},
        {"model": list(state)},
        {"model": dict(state, scratch=torch.zeros(1))},
        {"model": dict(state, ticks=torch.zeros(()))},
        {"model": {k: v for k, v in state.items() if k != "ticks"}},
        {"model": {k: v for k, v in state.items() if k != "0.lora_b"}},
    ]
    changes.append(
        {"model": {**state, frozen: net[0].base.weight}}
        if is_partial
        else {"model": {k: v for k, v in state.items() if k != frozen}}
    )
    for invalid in [
        None,
        1,
        a[:1],
        a.double(),
        a.to_sparse(),
        a.to("meta"),
        torch.full_like(a, float("nan")),
        torch.full_like(a, float("inf")),
    ]:
        changes.append({"model": {**state, "0.lora_a": invalid}})
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad])
    ema = runner.DeviceEmaTracker(net, update_floor=0.1)
    engine.gate.best_step = 888
    before = [t.detach().clone() for t in net.state_dict().values()]
    rng = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    ckpt = checkpoint(tmp_path)
    for change in changes:
        corrupt = {**original, **change}
        with (
            patch.object(torch, "load", return_value=corrupt),
            patch.object(ema, "load_state_dict", side_effect=AssertionError),
            patch.object(net, "load_state_dict", side_effect=AssertionError),
            patch.object(optimizer, "load_state_dict", side_effect=AssertionError),
            pytest.raises(ValueError, match="checkpoint"),
        ):
            engine._try_resume(ckpt.parent, net, optimizer, ema)
        assert engine.gate.best_step == 888
        assert_exact(rng, (random.getstate(), np.random.get_state(), torch.get_rng_state()))
        assert_exact(before, list(net.state_dict().values()))
        assert not optimizer.state and ema.num_updates == 0
    assert_exact(read(tmp_path), original)


def test_drift_does_not_replace_latest(tmp_path):
    cfg = config(tmp_path)
    train(replace(cfg, stop_at_step=3))
    old = checkpoint(tmp_path).read_bytes()
    with pytest.raises(ValueError, match="Frozen parameters"):
        train(cfg, "drift")
    assert old == checkpoint(tmp_path).read_bytes()


def test_aliases_and_buffer_persistence():
    m = nn.Linear(3, 2)
    m.weight.requires_grad_(False)
    m.fixed = m.weight
    m.duplicate = m.bias
    m.register_buffer("used", torch.tensor(1))
    m.register_buffer("used_again", m.used)
    m.register_buffer("temporary", m.used, persistent=False)
    contract = PartialResume.capture(m, True)
    saved, flag = contract.export(m)
    assert flag and set(saved) == {"bias", "duplicate", "used", "used_again"}
    assert saved["bias"] is saved["duplicate"] and saved["used"] is saved["used_again"]
    assert saved["bias"].data_ptr() != m.bias.data_ptr()
    with pytest.raises(ValueError, match="tied"):
        contract.validate({**saved, "duplicate": saved["bias"] + 1}, flag)
    m.fixed = nn.Parameter(m.weight.clone(), requires_grad=False)
    with pytest.raises(ValueError, match="layout"):
        contract.check_live(m)


def test_unsupported_omission_and_destinations():
    m = nn.Linear(3, 2)
    m.tied = nn.Parameter(m.weight.detach().t(), requires_grad=False)
    with pytest.raises(ValueError, match="shared"):
        PartialResume.capture(m, True)
    m.weight.requires_grad_(False)
    # Distinct frozen views are never loaded over one another.
    PartialResume.capture(m, True)
    with pytest.raises(ValueError, match="shared"):
        PartialResume.capture(m, False)
    with pytest.raises(ValueError, match="strided"):
        PartialResume.capture(nn.Linear(2, 3, device="meta"), True)
    lazy = nn.Module()
    lazy.register_parameter("lazy", nn.parameter.UninitializedParameter())
    with pytest.raises(ValueError, match="strided"):
        PartialResume.capture(lazy, True)
    n = nn.Linear(3, 2)
    n.register_buffer("expanded", torch.zeros(1).expand(4))
    with pytest.raises(ValueError, match="overlapping"):
        PartialResume.capture(n, True)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16, torch.complex64])
def test_frozen_values_dtypes_and_strides(dtype):
    x = torch.arange(6).reshape(3, 2).to(dtype)
    m = nn.Module()
    m.p = nn.Parameter(x.t(), requires_grad=False)
    m.register_buffer("scalar", torch.tensor(3, dtype=dtype))
    m.register_buffer("empty", torch.empty(0, dtype=dtype))
    a = PartialResume.capture(m, True)
    assert a.partial
    m.p = nn.Parameter(x.t().contiguous(), requires_grad=False)
    a.check_live(m)
    a.export(m)
    m.p[0, 0] = 1
    with pytest.raises(ValueError, match="Frozen"):
        a.check_live(m)
    m.p[0, 0] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        PartialResume.capture(m, True)


def test_large_noncontiguous_logical_order_and_bound():
    x = torch.arange(4198400, dtype=torch.float32).reshape(8200, 512).t()
    blocks = list(_blocks(x))
    assert len(blocks) > 1
    assert max(b.numel() * b.element_size() for b in blocks) <= _BLOCK_BYTES
    assert torch.equal(torch.cat([b.flatten() for b in blocks]), x.flatten())


def test_trainable_only_without_frozen_parameters_is_full():
    m = nn.Linear(4, 2)
    check = PartialResume.capture(m, True)
    state, flag = check.export(m)
    assert not flag and state.keys() == m.state_dict().keys()
    m.weight.requires_grad_(False)
    with pytest.raises(ValueError, match="layout"):
        check.check_live(m)


def _worker(index, root):
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(root / "rendezvous").as_uri(),
        world_size=2,
        rank=index,
        timeout=timedelta(seconds=35),
    )
    try:
        cfg = replace(config(root / "split"), torch_rank_rng=True)
        train(replace(cfg, stop_at_step=3))
        file = checkpoint(cfg.run_dir)
        old = file.read_bytes()
        with pytest.raises(ValueError, match="ranks failed"):
            train(cfg, "frozen" if index else "none")
        for failure in ("missing", "bad", "unreadable", "different"):
            payload = read(cfg.run_dir)
            if index:
                if failure == "bad":
                    del payload["model"]["ticks"]
                if failure == "different":
                    payload["model"]["ticks"] += 1
            with (
                patch.object(
                    torch,
                    "load",
                    return_value=payload,
                    side_effect=OSError if failure == "unreadable" and index else None,
                ),
                patch.object(Path, "exists", return_value=not (failure == "missing" and index)),
                patch.object(nn.Module, "load_state_dict", side_effect=AssertionError),
                patch.object(runner.DeviceEmaTracker, "load_state_dict", side_effect=AssertionError),
                pytest.raises(ValueError, match="validate checkpoint model"),
            ):
                train(cfg)
        assert file.read_bytes() == old
        train(cfg)
        for interval in (2, 0):
            fault = replace(cfg, run_dir=root / f"fault_{interval}", eval_every=interval)
            train(replace(fault, stop_at_step=3))
            paths = [
                checkpoint(fault.run_dir),
                *(fault.run_dir / k / "weights.pt" for k in ("best", "best_raw")),
            ]
            before = [p.read_bytes() for p in paths]
            for bad_rank in (0, 1):
                if bad_rank:
                    failure = pytest.raises(ValueError, match="changed on a rank")
                elif interval:
                    failure = pytest.raises(RuntimeError, match="Strict partial validation failed")
                else:
                    failure = pytest.raises(ValueError, match="checkpoint save failed")
                with failure:
                    train(replace(fault, stop_at_step=4), "drift" if index == bad_rank else "none")
                assert before == [p.read_bytes() for p in paths]
        # Also exercise independent checkpoint readers without rank RNG.
        paired = replace(config(root / "paired"), torch_rank_rng=False)
        train(replace(paired, stop_at_step=3))
        train(paired)
        train(replace(paired, run_dir=root / "control"))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(), reason="needs Gloo"
)
def test_distributed_restart_and_disagreement(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    if sys.platform in ("linux", "darwin"):
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    torch.multiprocessing.spawn(_worker, args=(tmp_path,), nprocs=2, join=True)
    ref = read(tmp_path / "control")
    for folder in ("paired", "split"):
        check = read(tmp_path / folder)
        for field in ("model", "ema", "optimizer", "gate", "step", "batches_consumed"):
            assert_exact(check[field], ref[field])
    assert (tmp_path / "paired/log.jsonl").read_bytes() == (tmp_path / "control/log.jsonl").read_bytes()
