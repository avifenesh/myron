"""Audit 2026-12-29, group `passes`: what Pass 0 takes over from an earlier run.

The tests call the real run_pass0 and load_real_pass0_stats. The modules that the pass imports from --scripts (dsv41q,
p4_pass0) are small CPU stand-ins here.
"""

from __future__ import annotations

import json
import re
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from myron.quant.allocator import load_real_pass0_stats
from myron.quant.cli import main as quant_cli
from myron.quant.pass0_1214 import run_pass0


def load_seqs(path, max_seqs):
    seqs = json.loads(Path(path).read_text())
    return seqs[:max_seqs] if max_seqs else seqs


def write_checkpoint(path, shard=b"weights"):
    """A checkpoint directory. Config and index are always the same, as in DeepSeek-V4.1-Flash and its 1017 release."""
    path.mkdir(exist_ok=True)
    (path / "config.json").write_text("{}")
    (path / "model.safetensors.index.json").write_text("{}")
    (path / "model-00001-of-00001.safetensors").write_bytes(shard)
    return str(path)


def module(name, **attributes):
    m = types.ModuleType(name)
    vars(m).update(attributes)
    return m


@pytest.fixture(autouse=True)
def process_state(monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))  # both passes put --scripts in front
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("DSV41_CUDA_MEM_FRACTION", "0.90")
    yield
    torch.set_default_dtype(torch.float32)


# ------------------------------------------------------------------------------------------------
# Q2-2 and L5-3: Pass 0 kept the layer files of an earlier run, and the planner could not tell
# ------------------------------------------------------------------------------------------------

WIDTH = 16
SMOKE = [[1, 2, 3, 4, 5, 6, 7, 8]]
FULL = SMOKE + [[(11 * i + 5 * j) % 64 for j in range(8)] for i in range(1, 9)]


def linear():
    return nn.Linear(WIDTH, WIDTH, bias=False)


class Expert(nn.Linear):
    def forward(self, x, weight):
        return super().forward(x) * weight


class RoutedFFN(nn.Module):
    n_routed_experts = 4

    def __init__(self):
        super().__init__()
        self.experts = nn.ModuleList(Expert(WIDTH, WIDTH, bias=False) for _ in range(4))
        self.shared_experts = linear()
        self.router = nn.Linear(WIDTH, 4, bias=False)

    def gate(self, x, _):
        return self.router(x).float().softmax(-1).topk(2, -1)


class Decoder(nn.Module):
    """The modules that run_pass0 hooks. Layer 1 also has an engram table, as in the model."""

    def __init__(self, l):
        super().__init__()
        torch.manual_seed(l)
        self.ffn = RoutedFFN()
        self.attn = nn.ModuleDict({"wq_b": linear(), "wo_b": linear()})
        self.engram = nn.Module() if l == 1 else None
        if l == 1:
            self.engram.wkv = linear()


class CalibrationStream:
    device = torch.device("cpu")
    stop_at = None

    def __init__(self, ckpt, seqs):
        self.args = SimpleNamespace(n_layers=2)
        table = torch.randn(64, WIDTH, generator=torch.Generator().manual_seed(7))
        self.h = [table[torch.tensor(s)] for s in seqs]

    def load(self, l):
        if l == self.stop_at:
            raise KeyboardInterrupt
        return Decoder(l)

    @torch.inference_mode()
    def run_layer(self, blk, moe, moe_chunk_tokens, block_hook):
        for i, h in enumerate(self.h):
            x = blk.attn.wo_b(blk.attn.wq_b(h)) + h
            if blk.engram is not None:
                x = x + blk.engram.wkv(x)
            self.h[i] = x + moe(x, blk)
            block_hook(i, h[None], self.h[i][None])


class LayerStats:
    ROWS = ("count", "sum_g", "sum_g2", "out_energy", "tshare")

    def __init__(self, experts, dev, domains):
        self.E, self.sums = experts, {}
        for name in self.ROWS:
            setattr(self, name, torch.zeros(experts, dtype=torch.float64))

    def add(self, name, value):
        self.sums[name] = self.sums.get(name, 0.0) + float(value)

    def to_json(self):
        return {**self.sums, **{name: getattr(self, name).tolist() for name in self.ROWS}}


@pytest.fixture
def pass0(monkeypatch, tmp_path):
    """run(out, seqs) is the real run_pass0 on calibration, index and checkpoint files with the given content."""
    for m in (
        module("dsv41q.stream", Streamer=CalibrationStream),
        module("p4_pass0", LayerStats=LayerStats, load_seqs=load_seqs, sq=lambda x: x.float().square().sum(),
               domain_tokens=lambda seqs, index, _, dev: ([], None)),
    ):
        monkeypatch.setitem(sys.modules, m.__name__, m)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)

    def run(out, seqs, *, domain="chat", shard=b"weights", max_seqs=0, stop_at=None):
        cal, index = tmp_path / "cal.json", tmp_path / "index.json"
        cal.write_text(json.dumps(seqs))
        index.write_text(json.dumps([{"domain": domain, "length": len(s)} for s in seqs]))
        monkeypatch.setattr(CalibrationStream, "stop_at", stop_at)
        try:
            run_pass0(write_checkpoint(tmp_path / "ckpt", shard), str(cal), str(index), str(out), str(tmp_path),
                      max_seqs=max_seqs)
        finally:
            torch.set_default_dtype(torch.float32)

    return run


def test_q2_2_a_rerun_replaces_the_statistics_of_every_layer(pass0, tmp_path):
    again, fresh = tmp_path / "again", tmp_path / "fresh"
    pass0(again, FULL, max_seqs=1)
    pass0(again, FULL)
    pass0(fresh, FULL)
    for l in range(2):
        got, want = (json.loads((d / f"layer_{l:02d}.json").read_text()) for d in (again, fresh))
        assert {k: v for k, v in got.items() if k not in ("load_s", "run_s")} == {
            k: v for k, v in want.items() if k not in ("load_s", "run_s")}
    # The planner reads one token count from every layer, and the engram Hessian has that many rows.
    tokens = sum(map(len, FULL))
    assert [row.tokens for row in load_real_pass0_stats(str(again), 2).values()] == [tokens, tokens]
    assert torch.load(again / "hcap" / "model.layers.1.engram.wkv.rank0.pt")["rows"] == tokens


@pytest.mark.parametrize("change", [
    dict(seqs=FULL[::-1]),  # another calibration set of the same size
    dict(domain="code"),
    dict(shard=b"other weights"),
    dict(max_seqs=len(FULL) - 1),
], ids=["calibration", "index", "checkpoint", "max_seqs"])
def test_l5_3_layers_of_a_stopped_rerun_are_refused(pass0, tmp_path, change):
    out = tmp_path / "stats"
    pass0(out, FULL)
    rerun = {"seqs": FULL, **change}
    with pytest.raises(KeyboardInterrupt):
        pass0(out, **rerun, stop_at=1)
    with pytest.raises(ValueError, match="different Pass-0 runs") as refused:
        load_real_pass0_stats(str(out), 2)
    digests = [json.loads((out / f"layer_{l:02d}.json").read_text())["input_digest"] for l in range(2)]
    assert digests[0] != digests[1]
    for l, digest in enumerate(digests):
        assert re.search(rf"{digest}[^;]*: layers {l}\b", str(refused.value))
    pass0(out, **rerun)  # the way out that the message names
    assert len(load_real_pass0_stats(str(out), 2)) == 2


def test_l5_3_a_stopped_rerun_of_the_same_inputs_still_loads(pass0, tmp_path):
    out = tmp_path / "stats"
    pass0(out, FULL)
    with pytest.raises(KeyboardInterrupt):
        pass0(out, FULL, max_seqs=len(FULL), stop_at=1)  # all sequences, by number
    assert len(load_real_pass0_stats(str(out), 2)) == 2


def write_stats(directory, tokens, experts=384, top_k=6):
    """Layer files as Pass 0 wrote them before they had an input digest."""
    directory.mkdir(exist_ok=True)
    for l, n in enumerate(tokens):
        (directory / f"layer_{l:02d}.json").write_text(json.dumps({
            "layer": l, "tokens": float(n), "count": [n * top_k / experts] * experts,
            "out_energy": [1.0] * experts, "tshare": [1.0] * experts}))


def test_l5_3_statistics_without_a_digest_load_when_their_token_counts_agree(tmp_path):
    write_stats(tmp_path, [640] * 3)
    assert [row.tokens for row in load_real_pass0_stats(str(tmp_path), 3).values()] == [640] * 3


def test_l5_3_statistics_without_a_digest_are_refused_when_their_token_counts_differ(tmp_path, capsys):
    write_stats(tmp_path / "stats", [640] * 2 + [64] * 38)
    plan = tmp_path / "plan.json"
    assert quant_cli(["solve", "--door", "2x-spark-1m", "--model", "dsv41-flash-1214", "--rounds", "1",
                      "--stats-dir", str(tmp_path / "stats"), "-o", str(plan)]) == 2
    assert "no digest, 640 tokens: layers 0, 1; no digest, 64 tokens: layers 2, 3, 4," in capsys.readouterr().err
    assert not plan.exists()


def test_l5_3_layers_with_and_without_a_digest_are_two_runs(pass0, tmp_path):
    out = tmp_path / "stats"
    write_stats(out, [sum(map(len, FULL))] * 2, experts=4, top_k=2)
    with pytest.raises(KeyboardInterrupt):
        pass0(out, FULL, stop_at=1)
    with pytest.raises(ValueError, match="no digest.*: layers 1"):
        load_real_pass0_stats(str(out), 2)
