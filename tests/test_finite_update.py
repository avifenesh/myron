"""Pre-update checks must protect the last good training step, including on restart."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
from torch import nn

from myron.backends.torch_cuda import runner
from myron.contracts import ValDeltaGate
from myron.protocol import ParityReport, RunConfig


def assert_equal(x, y):
    if isinstance(x, torch.Tensor):
        assert x.dtype == y.dtype and torch.equal(x, y)
    elif isinstance(x, dict):
        assert x.keys() == y.keys()
        for k in x:
            assert_equal(x[k], y[k])
    elif isinstance(x, (tuple, list)):
        assert len(x) == len(y)
        for left, right in zip(x, y, strict=True):
            assert_equal(left, right)
    else:
        assert x == y


def config(root, **kw):
    return replace(
        RunConfig(
            root,
            total_steps=3,
            grad_accum=2,
            warmup_steps=1,
            lr=0.001,
            eval_every=0,
            ckpt_every=1,
            seed=3982,
            torch_require_finite_update=True,
            torch_strict_optimizer_resume=True,
            torch_device_ema_floor=0.012,
            torch_device_ema_warmup="uniform",
        ),
        **kw,
    )


class Trial:
    def __init__(self, fault=None, *, index=1):
        self.fault = fault
        self.index = index
        self.calls = 0
        self.updates = 0

    def resume_identity(self):
        return "synthetic-finite-update"

    def build_state(self, cfg):
        self.net = nn.Sequential(nn.Linear(4, 2), nn.Dropout(0.25), nn.Linear(2, 1))
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=cfg.lr)

        def counted(*_):
            self.updates += 1

        self.opt.register_step_post_hook(counted)
        return runner.TorchTrainState(self.net, self.opt)

    def build_data(self, cfg):
        return list(range(1, 21)), {}

    def parity_gate(self, state):
        return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

    def forward_and_loss(self, state, batch):
        self.calls += 1
        x = torch.arange(8, dtype=torch.float32).reshape(2, 4) * (batch / 8)
        loss = (self.net(x).sum() - 5).square()
        if self.calls == self.index:
            w = state.model[0].weight[0, 0]
            zero = w - w.detach()
            if self.fault == "derivative":
                loss = loss + zero.sqrt()
            if self.fault == "nan":
                loss = loss + zero * float("nan")
            if self.fault == "loss":
                loss = loss + float("inf")
            if self.fault == "norm":
                loss = loss + zero * 2e38
            if self.fault == "sum":
                loss = loss + 2e38
        return loss, {}


def latest(root):
    return root / "ckpt/latest/trainer_state.pt"


def read(root):
    return torch.load(latest(root), map_location="cpu", weights_only=False)


def run(cfg, task):
    return runner.CudaEngineRunner(cfg).run(task)


def test_every_step_is_on_disk_before_the_next_begins(tmp_path):
    seen = []

    class Watched(Trial):
        def on_step(self, _state, step):
            records = map(json.loads, (tmp_path / "log.jsonl").read_text().splitlines())
            seen.append((step, [r["step"] for r in records if r["event"] == "step"]))

    run(config(tmp_path, ckpt_every=0), Watched())
    assert [s for s in seen if s[0]] == [(1, [1]), (2, [1, 2]), (3, [1, 2, 3])]


def test_a_resume_replaces_only_the_steps_it_runs_again(tmp_path):
    cfg = config(tmp_path)
    run(replace(cfg, stop_at_step=1), Trial())
    log = tmp_path / "log.jsonl"
    first = log.read_text()
    log.write_text(first + '{"event": "step", "step": 2, "loss": 9.0}\n{"event": "eval", "step": 2}\ncut off')
    run(cfg, Trial())
    lines = log.read_text().splitlines()
    assert lines[:3] == [*first.splitlines(), '{"event": "eval", "step": 2}', "cut off"]
    assert [json.loads(line)["step"] for line in lines[3:]] == [2, 3]
    whole = log.read_text()
    (tmp_path / "ckpt/latest/trainer_state.pt").unlink()
    run(cfg, Trial())  # Without a checkpoint nothing says that the old records are replayed.
    assert log.read_text().startswith(whole)


@pytest.mark.parametrize("fault", ["derivative", "loss", "nan", "norm"])
@pytest.mark.parametrize("clip", [0.0, 1.0])
@pytest.mark.parametrize("microbatch", [1, 2])
def test_stop_before_mutation_and_recover(tmp_path, fault, clip, microbatch):
    cfg = config(tmp_path, max_grad_norm=clip)
    assert run(replace(cfg, stop_at_step=1), Trial()).completed_steps == 1
    before, saved = latest(tmp_path).read_bytes(), read(tmp_path)
    log = (tmp_path / "log.jsonl").read_bytes()
    task = Trial(fault, index=microbatch)
    with (
        patch.object(
            runner.DeviceEmaTracker,
            "update",
            side_effect=AssertionError("EMA advanced"),
        ),
        pytest.raises(FloatingPointError, match="loss|norm"),
    ):
        run(cfg, task)
    assert task.updates == 0 and task.calls == 2
    assert_equal(task.net.state_dict(), saved["model"])
    assert_equal(task.opt.state_dict()["state"], saved["optimizer"]["state"])
    assert latest(tmp_path).read_bytes() == before
    assert (tmp_path / "log.jsonl").read_bytes() == log
    assert saved["batches_consumed"] == 2 and saved["ema"]["num_updates"] == 1
    # An invalid loss alone must also prevent an otherwise valid gradient being clipped.
    if fault == "loss" and clip:
        assert (
            torch.linalg.vector_norm(
                torch.cat([p.grad.flatten() for p in task.net.parameters()])
            )
            > clip
        )
    assert run(cfg, Trial()).completed_steps == 3
    base = tmp_path / "reference"
    assert run(replace(cfg, run_dir=base), Trial()).completed_steps == 3
    ref, actual = read(base), read(tmp_path)
    for key in (
        "model",
        "optimizer",
        "ema",
        "step",
        "batches_consumed",
        "torch_rng",
        "resume_identity",
    ):
        assert_equal(actual[key], ref[key])
    assert (tmp_path / "log.jsonl").read_bytes() == (base / "log.jsonl").read_bytes()


@pytest.mark.parametrize("clip", [0.0, 1.0])
@pytest.mark.parametrize("fallback", [True, False])
def test_finite_path_unchanged(tmp_path, clip, fallback, monkeypatch):
    cfg = config(tmp_path, max_grad_norm=clip)
    reference = tmp_path / "reference"
    run(replace(cfg, run_dir=reference, torch_require_finite_update=False), Trial())
    if fallback:
        monkeypatch.delattr(nn.utils, "get_total_norm", raising=False)
        monkeypatch.delattr(nn.utils, "clip_grads_with_norm_", raising=False)
    run(cfg, Trial())
    prior, current = read(reference), read(tmp_path)
    assert prior["resume_identity"] != current["resume_identity"]
    for key in ("model", "optimizer", "ema", "torch_rng"):
        assert_equal(prior[key], current[key])
    assert (tmp_path / "log.jsonl").read_bytes() == (
        reference / "log.jsonl"
    ).read_bytes()


@pytest.mark.parametrize("value", [None, 1, 0, "False"])
def test_flag_requires_bool(tmp_path, value):
    with pytest.raises(ValueError, match="torch_require_finite_update"):
        run(config(tmp_path, torch_require_finite_update=value), Trial())


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_bad_threshold(tmp_path, value):
    with pytest.raises(ValueError, match="max_grad_norm"):
        run(config(tmp_path, max_grad_norm=value), Trial())


def test_signature_and_default(tmp_path):
    unsigned = RunConfig(tmp_path)
    assert unsigned.torch_require_finite_update is False
    assert runner._resume_signature(object(), unsigned, ValDeltaGate(), 1) is None
    assert runner._resume_signature(
        object(), replace(unsigned, torch_require_finite_update=True), ValDeltaGate(), 1
    )
    cfg = config(tmp_path)
    run(replace(cfg, stop_at_step=1), Trial())
    data = latest(tmp_path).read_bytes()
    with pytest.raises(ValueError, match="settings"):
        run(replace(cfg, torch_require_finite_update=False), Trial())
    assert latest(tmp_path).read_bytes() == data


def test_zero_and_unused_gradients(tmp_path):
    from myron.backends.torch_cuda.dist import DistContext
    from myron.backends.torch_cuda.finite_update import check_and_clip

    context = DistContext.detect_and_init()
    first, second = nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(1))
    check_and_clip([first, second], 0.0, 1.0, context)
    first.grad = torch.zeros_like(first)
    check_and_clip([first, second], 0.0, 1.0, context)
    assert not first.grad.count_nonzero() and second.grad is None


def _worker(rank, folder):
    import torch.distributed as dist

    from myron.backends.torch_cuda import finite_update

    dist.init_process_group(
        "gloo",
        init_method=(folder / "store").as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=40),
    )
    try:
        cfg = config(folder, grad_accum=1)
        run(replace(cfg, stop_at_step=1), Trial())
        dist.barrier()
        original = latest(folder).read_bytes()
        for kind in ["derivative", "loss", "norm", "sum", "local"]:
            # Both finite losses overflow during the FP32 scalar SUM in the fourth case.
            fault = kind if rank == 1 or kind == "sum" else None
            task = Trial(fault)
            norm = finite_update._total_norm

            def measure(params, kind=kind, norm=norm):
                if kind == "local" and rank == 1:
                    raise RuntimeError("one worker cannot measure its norm")
                return norm(params)

            with (
                patch.object(finite_update, "_total_norm", measure),
                pytest.raises(FloatingPointError),
            ):
                run(cfg, task)
            assert task.updates == 0 and latest(folder).read_bytes() == original
            dist.barrier()
        with pytest.raises(ValueError, match="ranks"):
            run(replace(cfg, torch_require_finite_update=rank == 1), Trial())
        dist.barrier()
        assert latest(folder).read_bytes() == original
        assert run(cfg, Trial()).completed_steps == 3
        dist.barrier()
        assert read(folder)["batches_consumed"] == 3
        assert [
            json.loads(line)["step"]
            for line in (folder / "log.jsonl").read_text().splitlines()
        ] == [1, 2, 3]
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.distributed.is_available() or not torch.distributed.is_gloo_available(),
    reason="Gloo required",
)
def test_worker_agreement(tmp_path):
    torch.multiprocessing.spawn(_worker, args=(tmp_path,), nprocs=2, join=True)
