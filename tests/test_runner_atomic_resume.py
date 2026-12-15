"""Exercise published file paths and signed input cursors on disposable runs."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from myron.backends.torch_cuda.runner import CudaEngineRunner
from myron.contracts import ValDeltaGate
from myron.protocol import RunConfig
from myron.recipes.asr_nbest import AsrNBestRecipe, NBestHypothesis, prepare_nbest_batch


def _rows():
    return [
        prepare_nbest_batch(
            [[NBestHypothesis("כן", 0.0, (0.0,)), NBestHypothesis("לא", -0.2, (v,))]],
            ["לא"],
        )
        for v in (0.2, -1.0, 1.0)
    ]


def _recipe():
    return AsrNBestRecipe(_rows(), {"primary": _rows(), "other": _rows()[:1]}, temperature=1.3)


def _config(folder):
    return RunConfig(
        folder,
        total_steps=5,
        lr=0.05,
        warmup_steps=1,
        ckpt_every=2,
        eval_every=2,
        grad_accum=2,
        ema_decay=0.7,
    )


def _trainer(cfg):
    return cfg.run_dir / "ckpt" / "latest" / "trainer_state.pt"


def _saved(cfg):
    return torch.load(_trainer(cfg), map_location="cpu", weights_only=False)


def _first(cfg, recipe=None):
    run = CudaEngineRunner(replace(cfg, stop_at_step=2))
    assert run.run(recipe or _recipe()).completed_steps == 2


def test_signed_relocation_and_fresh_inputs(tmp_path):
    cfg = _config(tmp_path / "origin")
    _first(cfg)
    payload = _saved(cfg)
    assert len(payload["resume_identity"]) == 64
    assert payload["batches_consumed"] == 4
    moved = replace(cfg, run_dir=tmp_path / "moved", deadline_minutes=30, ckpt_every=1)
    cfg.run_dir.rename(moved.run_dir)
    run = CudaEngineRunner(moved).run(_recipe())
    control = replace(cfg, run_dir=tmp_path / "control")
    baseline = CudaEngineRunner(control).run(_recipe())
    assert run.final_loss == baseline.final_loss
    a, b = _saved(moved), _saved(control)
    assert a["resume_identity"] == b["resume_identity"]
    assert a["step"] == b["step"] == 5
    for field in ("model", "optimizer", "torch_rng", "ema"):
        torch.testing.assert_close(a[field], b[field], rtol=0, atol=0)


@pytest.mark.parametrize(
    "change",
    [
        "order",
        "valid",
        "edits",
        "words",
        "feature",
        "score",
        "temperature",
        "validation",
        "slice_name",
        "total_steps",
        "warmup_steps",
        "lr",
        "grad_accum",
        "ema_decay",
        "gate",
        "seed",
        "eval_every",
        "primary_metric",
        "cursor",
        "missing",
        "unsigned",
    ],
)
def test_changed_input_rejected_before_restore(tmp_path, change):
    cfg = _config(tmp_path)
    _first(cfg)
    data = _recipe()
    inputs = data.train[1].inputs
    gate = ValDeltaGate()
    if change == "order":
        data.train = tuple(reversed(data.train))
    elif change == "valid":
        inputs.valid[0, 1] = False
    elif change == "edits":
        data.train[1].edits[0, 1] += 1
    elif change == "words":
        data.train[1].words[0] += 1
    elif change == "feature":
        inputs.features[0, 1, 0] -= 0.125
    elif change == "score":
        inputs.scores[0, 1] -= 0.25
    elif change == "temperature":
        data.temperature = 1.0
    elif change == "validation":
        data.validation["other"][0].words[0] += 1
    elif change == "slice_name":
        data.validation["renamed"] = data.validation.pop("other")
    elif change == "primary_metric":
        cfg = replace(cfg, primary_metric="other")
    elif change == "ema_decay":
        cfg = replace(cfg, ema_decay=0.5)
    elif change == "gate":
        gate = ValDeltaGate(slice_overrides={"other": 0.0})
    elif change in ("cursor", "missing"):
        state = _saved(cfg)
        if change == "cursor":
            state["batches_consumed"] -= 1
        else:
            state.pop("resume_identity", None)
        torch.save(state, _trainer(cfg))
    elif change == "unsigned":
        data.resume_identity = None
    else:
        cfg = replace(cfg, **{change: getattr(cfg, change) * 2})
    before = _trainer(cfg).read_bytes()
    log = (tmp_path / "log.jsonl").read_bytes()
    with (
        patch.object(torch.optim.AdamW, "load_state_dict", side_effect=AssertionError("early load")),
        pytest.raises(ValueError, match="(?i)resume"),
    ):
        CudaEngineRunner(cfg, gate=gate).run(data)
    assert _trainer(cfg).read_bytes() == before
    assert (tmp_path / "log.jsonl").read_bytes() == log and gate.step0 is None


def test_legacy_unsigned_recipe_and_checkpoint(tmp_path):
    cfg = _config(tmp_path)
    recipe = _recipe()
    recipe.resume_identity = None
    _first(cfg, recipe)
    assert "resume_identity" not in _saved(cfg)
    assert CudaEngineRunner(cfg).run(recipe).completed_steps == 5


@pytest.mark.parametrize("bad", [None, "", 123])
def test_malformed_hook(tmp_path, bad):
    data = _recipe()
    data.resume_identity = lambda: bad
    with pytest.raises((TypeError, ValueError), match="resume_identity"):
        CudaEngineRunner(_config(tmp_path)).run(data)
    assert not (tmp_path / "log.jsonl").exists()


@pytest.mark.parametrize("target", ["ckpt/latest/trainer_state.pt", "best/weights.pt", "best_raw/weights.pt"])
@pytest.mark.parametrize("fault", ["write", "publish"])
def test_failure_never_removes_the_previous_file(tmp_path, monkeypatch, target, fault):
    cfg = _config(tmp_path / "checkpoint")
    _first(cfg)
    dest = cfg.run_dir / target
    previous = dest.read_bytes()
    expected = set(dest.parent.iterdir())
    sibling = dest.parent / "keep.txt"
    sibling.write_bytes(b"unrelated")
    original_replace, original_save = os.replace, torch.save
    seen = []

    def fail():
        seen.append(True)
        assert dest.read_bytes() == previous
        raise OSError("injected publication fault")

    def replace_file(src, dst, *args, **kwargs):
        if Path(dst) == dest:
            assert Path(src).parent == dest.parent
            fail()
        return original_replace(src, dst, *args, **kwargs)

    def interrupted_save(obj, file, *args, **kwargs):
        name = Path(file.name if hasattr(file, "write") else file)
        if name.parent == dest.parent:
            if hasattr(file, "write"):
                file.write(b"partial")
            else:
                name.write_bytes(b"partial")
            fail()
        return original_save(obj, file, *args, **kwargs)

    with monkeypatch.context() as faults:
        if fault == "publish":
            faults.setattr(os, "replace", replace_file)
        else:
            faults.setattr(torch, "save", interrupted_save)
        with pytest.raises(OSError, match="injected"):
            CudaEngineRunner(cfg).run(_recipe())
    assert seen == [True]
    assert dest.read_bytes() == previous and sibling.read_bytes() == b"unrelated"
    assert set(dest.parent.iterdir()) == expected | {sibling}
    recovered = CudaEngineRunner(cfg).run(_recipe())
    baseline = CudaEngineRunner(replace(cfg, run_dir=tmp_path / "control")).run(_recipe())
    assert recovered.completed_steps == 5 and baseline.final_loss == recovered.final_loss


def _distributed_worker(rank, root):
    from datetime import timedelta

    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=(root / "rendezvous").as_uri(),
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=25),
    )
    try:
        cfg = _config(root / "paired")
        _first(cfg)
        for mode in ("permuted", "omitted", "failed"):
            data = _recipe()
            if rank == 1:
                if mode == "permuted":
                    data.train = tuple(reversed(data.train))
                elif mode == "omitted":
                    data.resume_identity = None
                else:
                    data.resume_identity = lambda: ""
            with pytest.raises(ValueError, match="ranks failed"):
                CudaEngineRunner(cfg).run(data)
        resumed = CudaEngineRunner(cfg).run(_recipe())
        baseline = CudaEngineRunner(replace(cfg, run_dir=root / "full")).run(_recipe())
        assert resumed.final_loss == baseline.final_loss
        assert resumed.best_primary == baseline.best_primary
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo unavailable")
def test_distributed_restart_and_worker_disagreement(tmp_path, monkeypatch):
    import sys

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    if sys.platform in ("linux", "darwin"):
        monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    torch.multiprocessing.spawn(_distributed_worker, args=(tmp_path,), nprocs=2, join=True)
    cfg = _config(tmp_path / "paired")
    reference = _saved(_config(tmp_path / "full"))
    for key in ("model", "optimizer", "ema"):
        torch.testing.assert_close(_saved(cfg)[key], reference[key], rtol=0, atol=0)
    with pytest.raises(ValueError, match="Cannot resume"):
        CudaEngineRunner(cfg).run(_recipe())
