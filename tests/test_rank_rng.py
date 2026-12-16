"""Unequal data shards consume different random streams even with identical seeds."""

from __future__ import annotations

import json
import random
from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.distributed as dist
from torch import nn

from myron.backends.torch_cuda import rank_rng, runner
from myron.backends.torch_cuda.dist import DistContext
from myron.contracts import ValDeltaGate
from myron.protocol import ParityReport, RunConfig


def snapshot():
    return rank_rng._capture(torch.device("cpu"))


class Order:
    def __iter__(self):
        for j in range(7):
            # Cursor replay may advance global state. Item values never depend on it.
            random.random()
            np.random.random()
            torch.rand(1)
            yield j


class Demo:
    def __init__(self):
        self.seen = []

    def resume_identity(self):
        return "seven-variable-rows"

    def build_state(self, cfg):
        self.model = nn.Sequential(nn.Linear(2, 3), nn.Dropout(0.2), nn.Linear(3, 1))
        return runner.TorchTrainState(self.model)

    def parity_gate(self, state):
        return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

    def build_data(self, cfg):
        return Order(), {}

    def forward_and_loss(self, state, batch):
        n = batch + 1
        x = (
            torch.rand(n, 2)
            + torch.tensor([random.random() for _ in range(n)])[:, None]
        )
        x = x + torch.from_numpy(np.random.random((n, 2))).float()
        loss = self.model(x).square().mean()
        self.seen.append((batch, loss.item()))
        return loss, {}


def run(root, **kwargs):
    cfg = replace(
        RunConfig(
            root,
            total_steps=5,
            grad_accum=2,
            warmup_steps=1,
            ckpt_every=1,
            eval_every=0,
            torch_rank_rng=True,
        ),
        **kwargs,
    )
    task = Demo()
    runner.CudaEngineRunner(cfg).run(task)
    return task.seen, snapshot()


def path(root):
    return root / "ckpt/latest/trainer_state.pt"


def read(root):
    return torch.load(path(root), map_location="cpu", weights_only=False)


@pytest.fixture
def cpu(monkeypatch):
    monkeypatch.setattr(
        DistContext, "detect_and_init", lambda: DistContext(use_cuda=False)
    )


@pytest.mark.parametrize("value", [None, 1, 0, "False"])
def test_flag(tmp_path, value):
    with pytest.raises(ValueError, match="torch_rank_rng"):
        runner._resume_signature(
            object(), RunConfig(tmp_path, torch_rank_rng=value), ValDeltaGate(), 1
        )


def test_default_and_signed(tmp_path, cpu):
    cfg = RunConfig(tmp_path)
    assert cfg.torch_rank_rng is False

    def key(c, ws=1):
        return runner._resume_signature(object(), c, ValDeltaGate(), ws)

    assert key(cfg) is None
    enabled = replace(cfg, torch_rank_rng=True)
    assert key(enabled) and key(enabled) != key(enabled, 2)
    assert key(enabled) == key(replace(enabled, ckpt_every=37, stop_at_step=1))
    run(tmp_path, stop_at_step=1, torch_rank_rng=False)
    row = read(tmp_path)
    assert "rank_rng" not in row
    assert {"np_rng", "py_rng", "torch_rng", "cuda_rng"} <= set(row)
    with pytest.raises(ValueError, match="rank RNG"):
        run(tmp_path)


def test_strict_device(tmp_path, monkeypatch):
    monkeypatch.setattr(
        DistContext, "device", property(lambda ctx: torch.device("meta"))
    )
    with pytest.raises(ValueError, match="single local"):
        run(tmp_path)


def test_roundtrip_cached_normal(tmp_path):
    rng = rank_rng.RankRng(DistContext(use_cuda=False), "v1")
    random.gauss(0, 1)
    np.random.standard_normal()
    before = snapshot()
    bundle = rng.collect(4, 8)
    assert snapshot() == before
    file = tmp_path / "state.pt"
    torch.save(
        {"rank_rng": bundle, "step": 4, "batches_consumed": 8, "resume_identity": "v1"},
        file,
    )
    random.gauss(0, 1)
    np.random.standard_normal()
    torch.rand(11)
    observed = snapshot()
    rng.read(file)
    assert snapshot() == observed
    rng.restore()
    assert snapshot() == before
    torch.rand(2)
    rng.restore()
    assert snapshot() != before
    rng.read(file)
    assert rng.read(tmp_path / "absent") is None
    rng.restore()
    assert snapshot() != before


def change(payload, case):
    part = payload["rank_rng"]
    rows = part["records"]
    row = json.loads(rows[0])
    if case == "missing":
        del payload["rank_rng"]
    elif case == "digest":
        part["sha256"] = "invalid"
    elif case == "empty":
        rows.clear()
    elif case in ("step", "batches_consumed", "resume_identity"):
        payload[case] = 31
    elif case in ("rank", "device", "workers", "version"):
        i = {"rank": 5, "device": 6, "workers": 4, "version": 0}[case]
        row["identity"][i] = 19
    elif case == "cpu":
        row["state"]["cpu"] = "20"
    elif case == "cuda":
        row["state"]["cuda"] = "00"
    elif case == "python":
        row["state"]["python"][1][-1] = 989
    elif case == "gauss":
        row["state"]["python"][2] = "x"
    elif case == "numpy":
        row["state"]["numpy"][1][-1] = -1
    elif case == "position":
        row["state"]["numpy"][2] = 2.5
    else:
        raise AssertionError(case)
    if rows:
        rows[0] = json.dumps(row).encode()
    if case != "digest":
        part["sha256"] = rank_rng._digest(rows)


@pytest.mark.parametrize(
    "case",
    [
        "missing",
        "digest",
        "empty",
        "step",
        "batches_consumed",
        "resume_identity",
        "rank",
        "device",
        "workers",
        "version",
        "cpu",
        "cuda",
        "python",
        "gauss",
        "numpy",
        "position",
    ],
)
def test_fail_before_loading(tmp_path, cpu, case):
    run(tmp_path, stop_at_step=1)
    data = read(tmp_path)
    change(data, case)
    torch.save(data, path(tmp_path))
    old = path(tmp_path).read_bytes()
    with (
        patch.object(nn.Module, "load_state_dict", side_effect=AssertionError),
        patch.object(torch.optim.AdamW, "load_state_dict", side_effect=AssertionError),
        pytest.raises(ValueError, match="rank RNG"),
    ):
        run(tmp_path)
    assert old == path(tmp_path).read_bytes()


def exercise(root, **kw):
    expected, state = run(root / "whole", **kw)
    first, _ = run(root / "split", stop_at_step=3, **kw)
    suffix, actual = run(root / "split", **kw)
    assert first + suffix == expected and len(first) == 6 and state == actual
    left, right = read(root / "whole"), read(root / "split")
    assert left["rank_rng"] == right["rank_rng"]
    assert not {"np_rng", "py_rng", "torch_rng", "cuda_rng"} & set(right)
    assert (root / "whole/log.jsonl").read_bytes() == (
        root / "split/log.jsonl"
    ).read_bytes()
    for k, v in left["model"].items():
        assert torch.equal(v, right["model"][k])


def test_reseek(tmp_path, cpu):
    exercise(tmp_path)
    with pytest.raises(ValueError, match="settings"):
        run(tmp_path / "split", torch_rank_rng=False)


def worker(index, root):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=(root / "store").as_uri(),
        world_size=2,
        rank=index,
        timeout=timedelta(seconds=35),
    )
    try:
        exercise(root)
        folder = root / "resume"
        run(folder, stop_at_step=1)
        before = path(folder).read_bytes()
        data = read(folder)
        rng = rank_rng.RankRng(DistContext.detect_and_init(), data["resume_identity"])
        with pytest.raises(ValueError, match="identity"):
            rng.collect(1 + index, 2)
        with (
            (
                patch.object(rng, "_packet", side_effect=RuntimeError)
                if index
                else nullcontext()
            ),
            pytest.raises(ValueError, match="capture"),
        ):
            rng.collect(1, 2)
        for case in ("absent", "unreadable", "reordered", "valid_but_different"):
            source = path(folder)
            if index:
                source = root / case
                if case == "unreadable":
                    source.write_bytes(b"invalid")
                elif case in ("reordered", "valid_but_different"):
                    item = read(folder)
                    bundle = item["rank_rng"]
                    if case == "reordered":
                        bundle["records"].reverse()
                    else:
                        bundle["records"][0] += b" "
                    bundle["sha256"] = rank_rng._digest(bundle["records"])
                    torch.save(item, source)
            with pytest.raises(ValueError, match="rank RNG"):
                rng.read(source)
            assert rng.pending is None
        with (
            patch.object(runner.os, "replace", side_effect=OSError),
            pytest.raises(ValueError, match="checkpoint save failed"),
        ):
            run(folder)
        assert path(folder).read_bytes() == before
        assert not list(path(folder).parent.glob("*.tmp.*"))
        run(folder)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(
    not dist.is_available() or not dist.is_gloo_available(), reason="needs Gloo"
)
def test_workers(tmp_path):
    torch.multiprocessing.spawn(worker, args=(tmp_path,), nprocs=2, join=True)
