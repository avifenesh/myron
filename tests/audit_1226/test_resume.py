"""Audit 2026-12-26, area `resume`: checkpoint save/resume, data order, RNG, sharding.

Every test uses tiny real models on CPU. Exact-resume tests compare a straight
run against a run that stops at step k, is rebuilt from disk in fresh objects,
and finishes. On CPU fp32 the two must agree bitwise.
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from myron.backends.torch_cuda import runner
from myron.backends.torch_cuda.dist import DistContext
from myron.backends.torch_cuda.samplers import LengthMatchedGroupSampler
from myron.protocol import ParityReport, RunConfig


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _batches(n=10):
    g = torch.Generator().manual_seed(1234)
    return [(i, torch.randn(3, 4, generator=g), torch.randn(3, 1, generator=g)) for i in range(n)]


class ListStream:
    """Deterministic list of batches; item values never depend on global RNG."""

    def __init__(self, n=10, draws_rng=False):
        self.items = _batches(n)
        self.draws_rng = draws_rng

    def __iter__(self):
        for item in self.items:
            if self.draws_rng:
                # Like a sampler or a DataLoader that touches the default generators
                # while iterating. The item itself is fixed.
                random.random()
                np.random.random()
                torch.rand(1)
            yield item


class TinyRecipe:
    def __init__(self, n=10, draws_rng=False, signed=False, seen_log=None):
        self.n = n
        self.draws_rng = draws_rng
        self.seen: list[int] = []
        self.losses: list[float] = []
        self.seen_log = seen_log
        if signed:
            self.resume_identity = lambda: f"tiny-{n}-{draws_rng}"

    def build_state(self, cfg):
        self.model = nn.Sequential(nn.Linear(4, 8), nn.Dropout(0.3), nn.Linear(8, 1))
        return runner.TorchTrainState(self.model)

    def parity_gate(self, state):
        return ParityReport(True, 0.0, 0.0, 1.0, 0.0)

    def build_data(self, cfg):
        return ListStream(self.n, self.draws_rng), {}

    def forward_and_loss(self, state, batch):
        idx, x, y = batch
        # Python / numpy / torch draws inside the step, as sampling recipes do.
        noise = random.random() * 1e-3 + float(np.random.random()) * 1e-3
        loss = (self.model(x + noise) - y).square().mean()
        self.seen.append(idx)
        self.losses.append(loss.item())
        if self.seen_log is not None:
            with open(self.seen_log, "a") as f:
                f.write(json.dumps(idx) + "\n")
        return loss, {}

    def evaluate_slice(self, state, name, batches):  # pragma: no cover - no eval streams
        raise AssertionError


def _cfg(root, **kw):
    base = RunConfig(
        Path(root),
        total_steps=8,
        lr=0.05,
        warmup_steps=2,
        min_lr_ratio=0.1,
        grad_accum=2,
        ckpt_every=1,
        eval_every=0,
        ema_decay=0.0,
    )
    return replace(base, **kw)


def _state(root):
    return torch.load(Path(root) / "ckpt/latest/trainer_state.pt", map_location="cpu", weights_only=False)


def _log(root):
    rows = [json.loads(x) for x in (Path(root) / "log.jsonl").read_text().splitlines() if x.strip()]
    return [(r["step"], r["loss"], r["lr"]) for r in rows if r.get("event") == "step"]


@pytest.fixture
def cpu(monkeypatch):
    monkeypatch.setattr(DistContext, "detect_and_init", lambda: DistContext(use_cuda=False))


def _run_pair(tmp_path, k, recipe_kw, cfg_kw):
    full_cfg = _cfg(tmp_path / "full", **cfg_kw)
    straight = TinyRecipe(**recipe_kw)
    runner.CudaEngineRunner(full_cfg).run(straight)

    part_cfg = _cfg(tmp_path / "part", **cfg_kw)
    first = TinyRecipe(**recipe_kw)
    runner.CudaEngineRunner(replace(part_cfg, stop_at_step=k)).run(first)
    # Fresh runner, fresh recipe, fresh model: everything comes back from disk.
    second = TinyRecipe(**recipe_kw)
    runner.CudaEngineRunner(part_cfg).run(second)
    return full_cfg, part_cfg, straight, first, second


# ---------------------------------------------------------------------------
# coverage: correct
# Exact resume through CudaEngineRunner on a deterministic list stream, legacy
# RNG path and rank-RNG path, CPU EMA on, k inside epoch 0 and after the epoch
# boundary (10 batches / grad_accum 2 = 5 steps per epoch).
# Mid-accumulation k cannot be expressed: the runner only checkpoints at
# optimizer-step boundaries (deadline and ckpt_every are checked there), and a
# signed resume rejects cursor != step * grad_accum.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rank_rng", [False, True])
@pytest.mark.parametrize("k", [3, 6])
def test_resume_exact_list_stream(tmp_path, cpu, rank_rng, k):
    full_cfg, part_cfg, straight, first, second = _run_pair(
        tmp_path, k, {}, {"torch_rank_rng": rank_rng, "ema_decay": 0.9}
    )
    assert first.seen + second.seen == straight.seen
    assert first.losses + second.losses == straight.losses
    assert _log(part_cfg.run_dir) == _log(full_cfg.run_dir)
    a, b = _state(part_cfg.run_dir), _state(full_cfg.run_dir)
    assert a["step"] == b["step"] == 8 and a["batches_consumed"] == b["batches_consumed"] == 16
    for key in ("model", "optimizer", "ema"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)


# coverage: correct -- rank-RNG path restores after the cursor seek, so a stream
# that draws from the default generators while iterating still resumes exactly
# inside the first pass.
def test_resume_rank_rng_stream_draws_within_first_epoch(tmp_path, cpu):
    full_cfg, part_cfg, straight, first, second = _run_pair(
        tmp_path, 3, {"draws_rng": True}, {"torch_rank_rng": True}
    )
    assert first.losses + second.losses == straight.losses


# ---------------------------------------------------------------------------
# FINDING resume-1: the default (legacy) RNG path restores the saved RNG state
# BEFORE fast-forwarding the data cursor. Any stream that touches the default
# generators while iterating (torch DataLoader(shuffle=True) without its own
# generator draws a seed from torch's default generator on every iter();
# samplers that use `random`) consumes draws on top of the restored state, so
# every random draw after resume (dropout, sampling, on-policy coin flips)
# differs from the straight run. The rank-RNG path (runner.py:611-613) already
# restores after the seek; the legacy path (runner.py:404-409) does not.
# ---------------------------------------------------------------------------


def test_resume1_legacy_rng_restored_before_cursor_seek(tmp_path, cpu):
    full_cfg, part_cfg, straight, first, second = _run_pair(
        tmp_path, 3, {"draws_rng": True}, {"torch_rank_rng": False}
    )
    assert first.seen + second.seen == straight.seen  # data order itself is fixed
    assert first.losses + second.losses == straight.losses, (
        "legacy resume diverges: RNG restored before the stream fast-forward"
    )


# Same root cause with a real torch DataLoader(shuffle=True): the epoch order is
# drawn from the default torch generator when the iterator is created, so the
# replayed epoch after resume is a different permutation -> repeats and skips.
class LoaderRecipe(TinyRecipe):
    def build_data(self, cfg):
        ds = torch.utils.data.TensorDataset(
            torch.arange(10), torch.stack([b[1] for b in _batches(10)]), torch.stack([b[2] for b in _batches(10)])
        )
        loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=True)
        return _Unbatch(loader), {}


class _Unbatch:
    def __init__(self, loader):
        self.loader = loader

    def __iter__(self):
        for idx, x, y in self.loader:
            yield int(idx[0]), x[0], y[0]


def _run_pair_cls(tmp_path, k, cls, cfg_kw):
    full_cfg = _cfg(tmp_path / "full_l", **cfg_kw)
    straight = cls()
    runner.CudaEngineRunner(full_cfg).run(straight)
    part_cfg = _cfg(tmp_path / "part_l", **cfg_kw)
    first = cls()
    runner.CudaEngineRunner(replace(part_cfg, stop_at_step=k)).run(first)
    second = cls()
    runner.CudaEngineRunner(part_cfg).run(second)
    return straight, first, second


def test_resume1_legacy_dataloader_shuffle_data_order(tmp_path, cpu):
    straight, first, second = _run_pair_cls(tmp_path, 3, LoaderRecipe, {"torch_rank_rng": False})
    assert first.seen + second.seen == straight.seen, (
        f"straight {straight.seen} vs resumed {first.seen}+{second.seen}"
    )


# ---------------------------------------------------------------------------
# FINDING resume-2: an unsigned recipe (no resume_identity hook, default
# RunConfig flags) resumes from a checkpoint written at a different world size
# without any check. batches_consumed is a per-rank cursor, so a 1-GPU
# checkpoint resumed under 2 ranks skips global batches. This is the path of
# `myron train` (cli.py: SftPreferenceRecipe has no resume_identity), which
# auto-resumes any existing <out>/ckpt/latest. Signed recipes refuse
# (tests/test_runner_atomic_resume.py:330). Expected: refuse, or continue with
# the next unseen global batches.
# ---------------------------------------------------------------------------


def _ws_worker(rank, root):
    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=(Path(root) / "rendezvous").as_uri(),
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=30),
    )
    out = Path(root) / f"rank{rank}.json"
    try:
        cfg = _cfg(Path(root) / "run", grad_accum=1, total_steps=6, stop_at_step=3)
        recipe = TinyRecipe(n=12)
        try:
            runner.CudaEngineRunner(cfg).run(recipe)
            out.write_text(json.dumps({"refused": False, "seen": recipe.seen}))
        except ValueError as exc:
            out.write_text(json.dumps({"refused": True, "error": str(exc)}))
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo unavailable")
def test_resume2_unsigned_world_size_change_skips_batches(tmp_path, cpu, monkeypatch):
    cfg = _cfg(tmp_path / "run", grad_accum=1, total_steps=6, stop_at_step=2)
    single = TinyRecipe(n=12)
    runner.CudaEngineRunner(cfg).run(single)
    assert single.seen == [0, 1]

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    torch.multiprocessing.spawn(_ws_worker, args=(str(tmp_path),), nprocs=2, join=True)
    r0 = json.loads((tmp_path / "rank0.json").read_text())
    r1 = json.loads((tmp_path / "rank1.json").read_text())
    if r0["refused"] and r1["refused"]:
        return
    resumed_step3 = sorted([r0["seen"][0], r1["seen"][0]])
    assert resumed_step3 == [2, 3], (
        f"1-rank checkpoint resumed on 2 ranks trained global batches {resumed_step3}; "
        "global batches 2 and 3 were never seen (silent skip)"
    )


# coverage: correct -- the same world size (2 -> 2) on an unsigned recipe
# resumes to the same per-rank batches as a straight 2-rank run.
def _same_ws_worker(rank, root):
    import torch.distributed as dist

    dist.init_process_group(
        "gloo",
        init_method=(Path(root) / "rendezvous").as_uri(),
        world_size=2,
        rank=rank,
        timeout=timedelta(seconds=30),
    )
    try:
        full = TinyRecipe(n=12)
        runner.CudaEngineRunner(_cfg(Path(root) / "full", grad_accum=2, total_steps=5)).run(full)
        part_cfg = _cfg(Path(root) / "part", grad_accum=2, total_steps=5)
        a = TinyRecipe(n=12)
        runner.CudaEngineRunner(replace(part_cfg, stop_at_step=2)).run(a)
        b = TinyRecipe(n=12)
        runner.CudaEngineRunner(part_cfg).run(b)
        (Path(root) / f"same{rank}.json").write_text(
            json.dumps({"full": full.seen, "resumed": a.seen + b.seen, "fl": full.losses, "rl": a.losses + b.losses})
        )
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="Gloo unavailable")
def test_resume_same_world_size_two_ranks(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    torch.multiprocessing.spawn(_same_ws_worker, args=(str(tmp_path),), nprocs=2, join=True)
    seen = []
    for r in (0, 1):
        row = json.loads((tmp_path / f"same{r}.json").read_text())
        assert row["full"] == row["resumed"]
        assert row["fl"] == row["rl"]
        seen.append(row["full"])
    # Rank shards are disjoint and interleaved over the global stream.
    assert seen[0][:6] == [0, 2, 4, 6, 8, 10] and seen[1][:6] == [1, 3, 5, 7, 9, 11]
    a, b = _state(tmp_path / "part"), _state(tmp_path / "full")
    for key in ("model", "optimizer"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)


# ---------------------------------------------------------------------------
# coverage: correct -- LengthMatchedGroupSampler sharding for world sizes 1-3:
# rank shards are disjoint, every rank gets the same number of steps and
# per-rank batch size, the union is the shuffled pool minus n % (ws*bs)
# dropped rows, and all ranks agree on the epoch order (shared seed).
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ws", [1, 2, 3])
@pytest.mark.parametrize("bs", [1, 2, 4])
@pytest.mark.parametrize("n", [1, 37, 64, 257])
def test_sampler_shards_cover_once(ws, bs, n):
    lengths = [(i * 7919) % 513 + 1 for i in range(n)]
    for epoch in (0, 1):
        per_rank = [LengthMatchedGroupSampler(lengths, ws, bs, seed=3).rank_batches(r, epoch) for r in range(ws)]
        steps = {len(b) for b in per_rank}
        assert len(steps) == 1
        assert all(len(batch) == bs for b in per_rank for batch in b)
        flat = [i for b in per_rank for batch in b for i in batch]
        assert len(flat) == len(set(flat))
        assert len(flat) == (n // (ws * bs)) * ws * bs
    o0 = LengthMatchedGroupSampler(lengths, ws, bs, seed=3).build_epoch_order(0)
    o1 = LengthMatchedGroupSampler(lengths, ws, bs, seed=3).build_epoch_order(1)
    if len(o0) > ws * bs:
        assert o0 != o1  # reshuffled per epoch


# ---------------------------------------------------------------------------
# coverage: correct -- the runner's rank sharding (islice rank::ws over the
# infinite re-iterated stream) gives each global batch to exactly one rank per
# pass and never stops one rank early (no DDP hang), also when the batch count
# is not divisible by world size.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ws", [1, 2, 3])
@pytest.mark.parametrize("n", [9, 10, 12])
def test_runner_islice_sharding(ws, n):
    import itertools

    def infinite():
        while True:
            yield from range(n)

    steps = 2 * n  # per rank, spans several passes
    shards = [list(itertools.islice(itertools.islice(infinite(), r, None, ws), steps)) for r in range(ws)]
    # Interleave back into the global stream order.
    merged = [shards[j % ws][j // ws] for j in range(steps * ws)]
    assert merged == [j % n for j in range(steps * ws)]


# ---------------------------------------------------------------------------
# coverage: correct -- atomic runner saves are tested in
# tests/test_runner_atomic_resume.py::test_failure_never_removes_the_previous_file
# (write fault and publish fault both leave the previous file loadable).
# The runner keeps exactly one latest checkpoint, so "newest complete" is that file.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# FINDING resume-3: myron/tether/train.py save_tether_checkpoint (train.py:961)
# writes model.safetensors straight to its final path. A crash or ENOSPC
# during save_file truncates the only `latest` (and `best`) checkpoint, so
# `--resume-from` has nothing loadable. dflash2 and flash_train/flash_distill
# write to a temp file and os.replace.
# ---------------------------------------------------------------------------


def test_resume3_tether_checkpoint_not_atomic(tmp_path, monkeypatch):
    from safetensors.torch import load_file

    from myron.tether import train as tether_train

    class _Cfg:
        def save_pretrained(self, out_dir):
            (Path(out_dir) / "config.json").write_text("{}")

    class _Model:
        config = _Cfg()

        def __init__(self, v):
            self.v = v

        def export_inference_state_dict(self):
            return {"w": torch.full((4, 4), float(self.v))}

    out = tmp_path / "latest"
    tether_train.save_tether_checkpoint(_Model(1), out, 100)
    before = load_file(str(out / "model.safetensors"))

    def crashing_save(tensors, filename, *a, **kw):
        # Simulate a crash part-way through writing whatever path the caller chose.
        Path(filename).write_bytes(b"\x00partial")
        raise OSError("injected crash during save")

    monkeypatch.setattr(tether_train, "save_file", crashing_save)
    with pytest.raises(OSError, match="injected"):
        tether_train.save_tether_checkpoint(_Model(2), out, 200)
    after = load_file(str(out / "model.safetensors"))
    torch.testing.assert_close(after["w"], before["w"], rtol=0, atol=0)
    meta = json.loads((out / "training_meta.json").read_text())
    assert meta["step"] == 100
