"""Audit 2026-12-29, group `passes`: what Pass 0 and Pass 1 take over from earlier runs, and how parallel parts wait.

The tests call the real run_pass0, load_real_pass0_stats, pass1_sauce.main, wait_parts and the launcher script. The
modules that the passes import from --scripts (dsv41q, p4_*) and ExLlamaV3 are small CPU stand-ins here, and tensor
files hold shapes only, so a layer of 384 experts takes kilobytes instead of gigabytes.
"""

from __future__ import annotations

import contextlib
import errno
import fcntl
import itertools
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn

from myron.quant import gpu_lease, pass1_sauce, sauce_encoder
from myron.quant.allocator import load_real_pass0_stats
from myron.quant.cli import main as quant_cli
from myron.quant.pass0_1214 import run_pass0

LAUNCHER = Path(pass1_sauce.__file__).parents[2] / "tools" / "quant" / "run_full_1214_spark1m.sh"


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


# ------------------------------------------------------------------------------------------------
# Pass 1: a build of two layers on stand-ins
# ------------------------------------------------------------------------------------------------

LAYERS = 2
SEQS = [[5, 6, 7, 8 + i % 3] for i in range(300)]
TOKENS = 1200


class Shape:
    """A tensor of which only the shape matters."""

    def __init__(self, *shape):
        self.shape = shape

    def contiguous(self):
        return self

    cpu = contiguous


def save_shapes(tensors, path):
    Path(path).write_text(json.dumps({name: list(t.shape) for name, t in tensors.items()}))


def load_shapes(path, device="cpu"):
    return {name: Shape(*shape) for name, shape in json.loads(Path(path).read_text()).items()}


def trellis(k_gu, k_d):
    return {p: {"trellis": Shape(*((144, 320) if p == "w2" else (320, 144)), int(16 * k))}
            for p, k in (("w1", k_gu), ("w3", k_gu), ("w2", k_d))}


class Encoded:
    """What the stand-in encoders were asked for."""

    experts, dense, heads = [], [], []
    stop_at_head = None

    @classmethod
    def expert(cls, *tensors, k_gu, k_d, seed, **settings):
        cls.experts.append(seed)
        return trellis(k_gu, k_d)

    @classmethod
    def dense_layer(cls, blk, l, *tensors, dense_out, **settings):
        cls.dense.append(l)
        Path(dense_out, f"dense_L{l:02d}.safetensors").write_text("{}")

    @classmethod
    def head(cls, w, H, settings, return_weight_q):
        if settings["K"] == cls.stop_at_head:
            raise KeyboardInterrupt
        cls.heads.append(settings["K"])
        return None, None, {"w": w.clone()}


class Streamer:
    """The calibration stream. `loaded` lists the checkpoints of the runs that got as far as loading the model."""

    loaded = []

    def __init__(self, ckpt, seqs):
        self.loaded.append(ckpt)
        self.loading()
        self.device = torch.device("cpu")
        self.args = SimpleNamespace(n_layers=LAYERS, swiglu_limit=10.0, norm_eps=1e-6)
        self.tokens = sum(map(len, seqs))
        self.states = [SimpleNamespace(h=torch.ones(self.tokens, WIDTH), pre_mix=None)]
        self.ckpt = SimpleNamespace(get=lambda name, device: torch.ones(WIDTH) if "norm" in name else torch.eye(WIDTH))

    def loading(self):
        pass

    def load(self, l):
        weight = SimpleNamespace(weight=torch.zeros(1), scale=None)
        return SimpleNamespace(
            ffn=SimpleNamespace(
                experts=[SimpleNamespace(w1=weight, w2=weight, w3=weight)] * 384,
                gate=lambda x, _: (torch.ones(len(x), 1), torch.zeros(len(x), 1, dtype=torch.long)),
            ),
            attn=SimpleNamespace(wq_a=nn.Identity(), wq_b=nn.Identity(), wo_b=nn.Identity()),
            hc_pre=lambda h, pre_mix: h,
        )

    def phase_a(self, blk, keep_pend):
        return torch.ones(1, 1).expand(self.tokens, 5120), None

    def run_layer(self, blk, moe, moe_chunk_tokens):
        pass


def write_index(directory):
    files = sorted(p.name for p in Path(directory).glob("*.safetensors"))
    Path(directory, "model.safetensors.index.json").write_text(json.dumps(files))


@contextlib.contextmanager
def any_gpu(index):
    yield "GPU-0"


def stand_ins():
    return {m.__name__: m for m in (
        module("dsv41q.exl3", mxfp4_dequant=lambda weight, scale: weight, expert_forward_dense=None,
               h_data=lambda H, n, tag: H, reconstruct=lambda t, rows, cols: t["w"].t() if "w" in t else None),
        module("dsv41q.refmodel", drop_page_cache=lambda path: None, _dequant_block_fp8=None),
        module("dsv41q.stream", Streamer=Streamer),
        module("p4_dense", write_index=write_index),
        module("p4_pass0", coarse=lambda domain: domain),
        module("p4_pass1", chunked_err=lambda *tensors: (0.0, 1.0), load_seqs=load_seqs),
        module("exllamav3.modules.quant.exl3_lib.quantize", quantize_exl3=Encoded.head, quantize_exl3_batch=None),
    )}


def plan(k="3"):
    return {"layers": {str(l): {"k": k * 384} for l in range(LAYERS)}}


def domains(*names):
    return [{"domain": names[i % len(names)], "length": len(s)} for i, s in enumerate(SEQS)]


class Build:
    """The input files, output directories and command line of one Pass-1 run."""

    def __init__(self, root):
        self.root, self.out, self.dense = root, root / "experts", root / "dense"
        self.inputs = ["--plan", self.file("plan.json", plan()), "--cal", self.file("cal.json", SEQS),
                       "--index", self.file("index.json", domains("chat", "code")),
                       "--ckpt", write_checkpoint(root / "ckpt"), "--scripts", str(root)]

    def file(self, name, value, **style):
        path = self.root / name
        path.write_text(json.dumps(value, **style))
        return str(path)

    def argv(self, *flags, part="0/1"):
        return [*self.inputs, "--out", str(self.out), "--dense-out", str(self.dense), "--gpu", "0", "--part", part,
                "--layers", f"0-{LAYERS - 1}", *flags]

    def __call__(self, *flags, part="0/1"):
        return pass1_sauce.main(self.argv(*flags, part=part))

    def finish(self, nparts=1, parts=None, tokens=TOKENS, dense=True):
        """Leave the layer files of finished parts, as a run before the settings records left them."""
        self.out.mkdir(exist_ok=True)
        self.dense.mkdir(exist_ok=True)
        for l in range(LAYERS):
            for p in range(nparts) if parts is None else parts:
                self.layer(l, p, nparts, tokens)
            if dense:
                (self.dense / f"dense_L{l:02d}.safetensors").write_text("{}")
                (self.dense / f"dense_L{l:02d}.json").write_text(json.dumps(
                    {"attn.wq_a": {"k": 5}, "attn.wq_b": {"k": 5}, "attn.wo_a.slice.0": {"k": 6}}))

    def layer(self, l, p, nparts, tokens=TOKENS):
        name = f"layer_{l:02d}.part{p}"
        experts = range(p, 384, nparts)
        save_shapes({f"layers.{l}.ffn.experts.{e}.{proj}.trellis": t["trellis"]
                     for e in experts for proj, t in trellis(3, 3).items()}, self.out / f"{name}.safetensors")
        (self.out / f"{name}.json").write_text(json.dumps(
            {"layer": l, "part": p, "experts": {str(e): {} for e in experts}, "tokens": tokens,
             "files": [f"{name}.safetensors"]}))

    def heads(self):
        return sorted(p.name for p in self.dense.glob("*head.safetensors"))


def install_stand_ins(monkeypatch):
    for name, m in stand_ins().items():
        monkeypatch.setitem(sys.modules, name, m)
    monkeypatch.setattr("safetensors.torch.save_file", save_shapes)
    monkeypatch.setattr("safetensors.torch.load_file", load_shapes)
    monkeypatch.setattr(gpu_lease, "lease_gpu", any_gpu)
    monkeypatch.setattr(sauce_encoder, "encode_swiglu_expert_sauce", Encoded.expert)
    monkeypatch.setattr(pass1_sauce, "encode_dense_layer_sauce", Encoded.dense_layer)


@pytest.fixture
def build(monkeypatch, tmp_path):
    install_stand_ins(monkeypatch)
    monkeypatch.setattr(Streamer, "loaded", [])
    for name in ("experts", "dense", "heads"):
        monkeypatch.setattr(Encoded, name, [])
    return Build(tmp_path)


# ------------------------------------------------------------------------------------------------
# Q3-1: a restart took over files made with other settings
# ------------------------------------------------------------------------------------------------


def test_q3_1_a_fresh_build_encodes_everything_once_and_then_holds_its_settings(build):
    assert build() == 0
    assert (len(set(Encoded.experts)), Encoded.dense, Encoded.heads) == (LAYERS * 384, [0, 1], [6, 4])
    # The assembler reads both directories: nothing else in them may look like one of its inputs.
    assert sorted(p.name for p in build.out.glob("*.json")) == ["layer_00.part0.json", "layer_01.part0.json"]
    assert sorted(p.name for p in build.dense.glob("*.json")) == [
        "dense_head.json", "model.safetensors.index.json", "mtp_head.json"]
    assert build() == 0
    assert (len(Encoded.experts), Encoded.dense, Encoded.heads) == (LAYERS * 384, [0, 1], [6, 4])
    with pytest.raises(ValueError, match="tau 512.0, now 64.0"):
        build("--tau", "64")


DIGEST = "[0-9a-f]{16}"
CHANGES = [
    ("plan", DIGEST, DIGEST, lambda b: ["--plan", b.file("plan2.json", plan("4"))]),
    ("calibration", DIGEST, DIGEST, lambda b: ["--cal", b.file("cal2.json", SEQS[::-1])]),
    ("index", DIGEST, DIGEST, lambda b: ["--index", b.file("index2.json", domains("code", "chat"))]),
    ("tokens", "1200", "1196", lambda b: ["--max-seqs", "299"]),
    ("checkpoint", DIGEST, DIGEST, lambda b: ["--ckpt", write_checkpoint(b.root / "ckpt2", b"other weights")]),
    ("tau", "512.0", "64.0", lambda b: ["--tau", "64"]),
    ("decision_boost", "2.0", "4.0", lambda b: ["--decision-boost", "4"]),
    ("domain_weights", "{}", "{'chat': 1.0, 'code': 3.0}", lambda b: ["--domain-weights", "code=3,chat=1"]),
    ("dense_k", "5", "4", lambda b: ["--dense-k", "4"]),
    ("wqb_k", "5", "4", lambda b: ["--wqb-k", "4"]),
    ("woa_k", "6", "4", lambda b: ["--woa-k", "4"]),
    ("encode_engram", "False", "True", lambda b: ["--encode-engram"]),
]


@pytest.mark.parametrize("field, before, now, change", CHANGES, ids=[c[0] for c in CHANGES])
def test_q3_1_a_changed_setting_is_refused_before_any_work(build, field, before, now, change):
    build.finish()
    assert build() == 0
    before, now = (v if v == DIGEST else re.escape(v) for v in (before, now))
    with pytest.raises(ValueError) as refused:
        build(*change(build))
    values = re.search(rf"\b{field} ({before}), now ({now})", str(refused.value))
    assert values and values[1] != values[2]
    assert len(Streamer.loaded) == 1


def test_domain_weights_may_have_spaces_and_a_malformed_one_is_refused_before_any_work(build):
    assert pass1_sauce.parse_domain_weights("code=3, chat = 1,") == {"code": 3.0, "chat": 1.0}
    with pytest.raises(ValueError, match="'chat' is not name=weight"):
        build("--domain-weights", "code=3,chat")
    assert not Streamer.loaded


@pytest.mark.parametrize("part", ["4/4", "-1/4"])
def test_a_part_number_outside_the_run_is_refused(build, part):
    with pytest.raises(ValueError, match="0/4 to 3/4"):
        pass1_sauce.main([*build.argv(), f"--part={part}"])
    assert not Streamer.loaded and not build.out.exists()


def unlink_layer(build, l, parts):
    for p in parts:
        for path in build.out.glob(f"layer_{l:02d}.part{p}.*"):
            path.unlink()


@pytest.mark.parametrize("now", [3, 8])
def test_a_build_goes_on_with_another_number_of_parts(build, clock, now):
    """A GPU is lost, or there are more. The finished layers stay."""
    build.finish(nparts=4)
    unlink_layer(build, 1, [0])
    assert build(part="0/4") == 0
    assert len(Encoded.experts) == 96
    unlink_layer(build, 1, [2])
    with pytest.raises(ValueError, match=f"layer_01.part0 in .* has 96 .* one of {now} parts.* delete the part files of layer 1"):
        build(part=f"0/{now}")
    assert len(Streamer.loaded) == 1
    unlink_layer(build, 1, range(4))
    clock.at(60, lambda: [build.layer(1, p, now) for p in range(1, now)])
    assert build(part=f"0/{now}") == 0
    assert len(Encoded.experts) == 96 + 384 // now
    # Only parts that run together have to agree.
    with (build.out / ".pass1_experts").open() as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        with pytest.raises(ValueError, match=rf"parts {now}, now 4\..* A part runs there now"):
            build(part="0/4")
    assert build(part="0/4") == 0


@pytest.mark.parametrize("left", [(0, 1, 2), (1, 2, 3), (3,)])
@pytest.mark.parametrize("part", ["0/3", "0/8"])
def test_an_unfinished_layer_of_another_number_of_parts_is_refused_before_any_work(build, clock, part, left):
    """In a directory from before the records, only the layer files tell how many parts there were."""
    build.finish(nparts=4)
    unlink_layer(build, 1, set(range(4)) - set(left))
    before = {p.name: p.read_bytes() for p in build.out.iterdir()}
    with pytest.raises(ValueError, match=f"layer_01.part{left[0]} in .* has 96 .* delete the part files of layer 1"):
        build(part=part)
    assert not Streamer.loaded and before.items() <= {p.name: p.read_bytes() for p in build.out.iterdir() if p.is_file()}.items()


@pytest.mark.parametrize("before", [2, 4, 8])
def test_the_layers_of_any_number_of_parts_are_replayed_below_the_first_one(build, clock, before):
    """--layers 1-1 with 4 parts, after another number of parts has done layer 0."""
    build.finish(nparts=before)
    unlink_layer(build, 1, range(before))
    clock.at(60, lambda: [build.layer(1, p, 4) for p in range(1, 4)])
    assert build("--layers", "1-1", part="0/4") == 0
    assert len(Encoded.experts) == 96


@pytest.mark.parametrize("change", [
    lambda b: [],
    lambda b: ["--layers", "0-0"],
    lambda b: ["--gpu", "3"],
    lambda b: ["--max-seqs", "300"],
    lambda b: ["--domain-weights", "chat=1.0,code=2.0"],
    lambda b: ["--head-k", "0"],
    lambda b: ["--mtp-head-k", "0"],
    lambda b: ["--plan", b.file("copy.json", {"summary": {"bpw": 3}, **plan()}, indent=2)],
    lambda b: ["--cal", b.file("copy.json", SEQS), "--index", b.file("copy2.json", domains("chat", "code")),
               "--ckpt", write_checkpoint(b.root / "copy"), "--scripts", "/elsewhere"],
], ids=["same", "layers", "gpu", "max_seqs", "domain_weights", "head_k", "mtp_head_k", "plan copy", "input copies"])
def test_q3_1_a_restart_with_the_same_settings_is_accepted(build, change):
    build.finish()
    assert build("--domain-weights", "code=2,chat=1") == 0
    assert build("--domain-weights", "code=2,chat=1", *change(build)) == 0
    assert not Encoded.experts and not Encoded.dense


def test_q3_1_a_directory_without_a_record_is_used_with_a_warning(build, capsys):
    build.finish()
    assert build() == 0
    warned = lambda: re.findall(r"WARNING: (\S+) has files but no record", capsys.readouterr().out)
    assert warned() == [str(build.out), str(build.dense)]
    assert build() == 0
    assert warned() == [str(build.out)]  # the first run wrote the heads, and nothing here
    for path in build.out.glob("layer_01.*"):
        path.unlink()
    assert build() == 0 and warned() == [str(build.out)]
    assert build() == 0 and not warned()


WRONG = [
    ("typo in --ckpt", lambda b: ["--ckpt", str(b.root / "typo")], FileNotFoundError, "--ckpt .*typo"),
    ("typo in --index", lambda b: ["--index", str(b.root / "typo")], FileNotFoundError, "--index .*typo"),
    ("stopped while it loads", lambda b: ["--tau", "64"], KeyboardInterrupt, ""),
    ("ran to its end", lambda b: ["--tau", "64", "--head-k", "0", "--mtp-head-k", "0"], None, ""),
]


@pytest.mark.parametrize("wrong, error, message", [w[1:] for w in WRONG], ids=[w[0] for w in WRONG])
def test_a_wrong_first_start_in_an_older_directory_can_be_corrected(build, monkeypatch, wrong, error, message):
    """It has written nothing there, so nothing there has its settings."""
    def interrupted(self):
        raise KeyboardInterrupt

    build.finish()
    with monkeypatch.context() as m, pytest.raises(error, match=message) if error else contextlib.nullcontext():
        if error is KeyboardInterrupt:
            m.setattr(Streamer, "loading", interrupted)
        assert build(*wrong(build)) == 0
    if error is FileNotFoundError:
        assert not Streamer.loaded
    assert build() == 0
    with pytest.raises(ValueError, match="tau 512.0, now 64.0"):
        build("--tau", "64")


def test_a_wrong_start_that_encoded_a_layer_again_binds_an_older_directory(build):
    """The new layer file has the name and the size of the older one."""
    build.finish(dense=False)
    metrics = build.out / "layer_01.part0.json"
    metrics.unlink()
    assert build("--tau", "64", "--dense-out", "") == 0
    metrics.unlink()
    with pytest.raises(ValueError, match="tau 64.0, now 512.0"):
        build("--dense-out", "")


@pytest.mark.parametrize("text", ["", '{"attn.wq_a": {"k": 5}, "attn'])
def test_metrics_that_an_older_version_left_cut_short_say_nothing(build, text):
    build.finish()
    (build.dense / "dense_L01.json").write_text(text)
    for name, k in (("dense_head", 6), ("mtp_head", 4)):
        (build.dense / f"{name}.safetensors").write_text("{}")
        (build.dense / f"{name}.json").write_text(text)
    assert build() == 0
    assert not (Encoded.experts or Encoded.dense or Encoded.heads)
    with pytest.raises(ValueError, match=r"dense_L00\.json .*dense_k 5, now 4"):
        build("--dense-k", "4")


def test_a_record_that_a_power_cut_left_empty_counts_as_none(build, capsys):
    assert build() == 0
    (build.out / ".pass1_experts").write_text("")
    capsys.readouterr()
    assert build() == 0
    assert f"WARNING: {build.out} has files but no record" in capsys.readouterr().out


def test_q3_1_an_older_file_that_names_another_setting_is_refused_before_any_work(build):
    build.finish(tokens=256)
    with pytest.raises(ValueError, match=r"layer_00\.part0\.json .*tokens 256, now 1200"):
        build()
    build.finish()
    with pytest.raises(ValueError, match=r"dense_L00\.json .*dense_k 5, now 4; woa_k 6, now 4\."):
        build("--dense-k", "4", "--woa-k", "4")
    head = build.dense / "dense_head.json"
    head.write_text(json.dumps({"k": 6, "rel_err": 0.1, "tokens": 256, "seconds": 1.0}))
    with pytest.raises(ValueError, match=r"dense_head\.json .*tokens 256, now 1200"):
        build()
    assert not Streamer.loaded
    head.unlink()
    assert build() == 0  # the refused starts left nothing behind


def test_q3_1_parts_started_together_share_one_set_of_settings(build, monkeypatch):
    """Four parts start at once in a new directory, one of them with another --tau. The first one decides."""
    tau, outcome, decided = ("512", "512", "64", "512"), {}, threading.Event()

    def note(part, result):
        outcome[part] = result
        if len(outcome) == 4:
            decided.set()

    def loading(self):
        note(int(threading.current_thread().name), "loaded")
        decided.wait(60)
        raise KeyboardInterrupt

    def start(part):
        with contextlib.suppress(KeyboardInterrupt):
            try:
                build("--tau", tau[part], part=f"{part}/4")
            except ValueError as refused:
                note(part, str(refused))

    monkeypatch.setattr(Streamer, "loading", loading)
    threads = [threading.Thread(target=start, args=(p,), name=str(p)) for p in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert len(outcome) == 4
    accepted = {tau[p] for p, result in outcome.items() if result == "loaded"}
    assert len(accepted) == 1
    for p, result in outcome.items():
        assert (result == "loaded") == (tau[p] in accepted)
        assert result == "loaded" or re.search(r"tau (512|64)\.0, now (512|64)\.0", result)


def test_q3_1_a_start_that_wrote_no_file_does_not_bind_the_next_one(build, monkeypatch):
    def interrupted(self):
        raise KeyboardInterrupt

    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(Streamer, "loading", interrupted)
        build("--tau", "5120", "--dense-k", "4")
    assert build() == 0
    with pytest.raises(ValueError, match="tau 512.0, now 5120.0"):
        build("--tau", "5120")


def test_q3_1_dense_tensors_can_follow_later_or_share_the_directory(build):
    build.finish(dense=False)
    assert build("--dense-out", "") == 0
    assert build() == 0
    assert Encoded.dense == [0, 1]
    both = ["--dense-out", str(build.out)]
    assert build(*both) == 0
    assert build(*both) == 0
    with pytest.raises(ValueError, match="woa_k 6, now 5"):
        build(*both, "--woa-k", "5")


def test_q3_1_a_head_of_another_rate_is_refused_before_the_first_layer(build, monkeypatch):
    build.finish()
    assert build("--mtp-head-k", "0") == 0
    monkeypatch.setattr(Streamer, "load", lambda self, l: pytest.fail("a layer was loaded"))
    with pytest.raises(ValueError, match=r"dense_head\.safetensors has K6 .* K5"):
        build("--head-k", "5")


# ------------------------------------------------------------------------------------------------
# Q3-3: the head of the drafter was only encoded together with the target's head
# ------------------------------------------------------------------------------------------------


def test_q3_3_a_restart_encodes_the_head_that_is_missing(build, monkeypatch):
    build.finish()
    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(Encoded, "stop_at_head", 4)
        build()
    assert build.heads() == ["dense_head.safetensors"]
    assert build() == 0
    assert build.heads() == ["dense_head.safetensors", "mtp_head.safetensors"]
    assert Encoded.heads == [6, 4]
    assert set(build.heads()) < set(json.loads((build.dense / "model.safetensors.index.json").read_text()))


@pytest.mark.parametrize("finished", [True, False], ids=["replayed", "encoded"])
@pytest.mark.parametrize("head_k, mtp_head_k, files", [
    (0, 4, ["mtp_head.safetensors"]),
    (6, 0, ["dense_head.safetensors"]),
    (0, 0, []),
])
def test_q3_3_each_head_follows_its_own_rate(build, finished, head_k, mtp_head_k, files):
    if finished:
        build.finish()
    assert build("--head-k", str(head_k), "--mtp-head-k", str(mtp_head_k)) == 0
    assert build.heads() == files


def test_q3_3_a_head_can_be_added_to_a_finished_build(build):
    build.finish()
    assert build("--mtp-head-k", "0") == 0
    assert build() == 0
    assert Encoded.heads == [6, 4]


# ------------------------------------------------------------------------------------------------
# Q3-4 and L6-10: parts waited in silence and for ever for the files of a part that had died
# ------------------------------------------------------------------------------------------------


class StillWaiting(Exception):
    pass


class Clock:
    """Stands in for the time module: sleep() returns at once, moves the time on and runs what is due."""

    def __init__(self):
        self.now, self.due = 0.0, []

    def time(self):
        return self.now

    monotonic = time

    def at(self, when, action):
        self.due.append((when, action))

    def sleep(self, seconds):
        self.now += seconds
        for item in [d for d in self.due if d[0] <= self.now]:
            self.due.remove(item)
            item[1]()
        if self.now > 4 * 3600:
            raise StillWaiting(f"after {self.now:.0f} seconds")


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(pass1_sauce, "time", c)
    return c


def running(build, part, host=None):
    """Hold the lock that a part holds as long as it runs. close() is what SIGKILL leaves of that part."""
    path = build.out / f"work_p{part}" / "alive"
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("w")
    f.write(host or socket.gethostname())
    f.flush()
    fcntl.flock(f, fcntl.LOCK_EX)
    return f


def host(monkeypatch, tmp_path, name, boot_id, device=7):
    """Give this process another host name, and the id that the kernel of a machine has until that starts again. A volume
    that a container mounts for itself has a `device` number of its own."""
    (tmp_path / "boot_id").write_text(boot_id + "\n")
    monkeypatch.setattr(socket, "gethostname", lambda: name)
    monkeypatch.setattr(os, "fstat", lambda fd, real=os.fstat: os.stat_result([device if i == 2 else x for i, x in enumerate(real(fd))]))
    monkeypatch.setattr(pass1_sauce, "BOOT_ID", str(tmp_path / "boot_id"), raising=False)


def killed(build, *flags, part):
    """Leave what SIGKILL leaves of a part that was about to load the model."""
    alive = build.out / f"work_p{part.split('/')[0]}" / "alive"
    left = []

    def loading(self):
        left.append(alive.read_text())
        raise KeyboardInterrupt

    with pytest.MonkeyPatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(Streamer, "loading", loading)
        build(*flags, part=part)
    alive.write_text(left[0])


@pytest.mark.parametrize("state", ["has not started", "is running"])
def test_q3_4_a_part_that_can_still_write_is_waited_for_without_limit(build, clock, capsys, state):
    lock = running(build, 1) if state == "is running" else None
    clock.at(7200, lambda: build.finish(nparts=2, parts=[1]))
    pass1_sauce.wait_parts(str(build.out), 0, 0, 2)
    assert clock.now == 7200
    log = capsys.readouterr().out.splitlines()
    assert len(log) == 120  # at once, then every minute
    assert all("layer_00.part1.json" in line and f"part 1 {state}" in line for line in log)
    if lock:
        lock.close()


@pytest.mark.parametrize("missing", ["layer_00.part1.json", "layer_00.part1.safetensors"])
def test_q3_4_ten_minutes_after_a_part_is_gone_the_others_stop(build, clock, capsys, missing):
    build.finish(nparts=2)
    (build.out / missing).unlink()
    running(build, 1).close()
    with pytest.raises(RuntimeError, match=f"[Pp]art 1 .*{re.escape(missing)}"):
        pass1_sauce.wait_parts(str(build.out), 0, 0, 2)
    assert 600 <= clock.now <= 602
    assert "part 1 is not running" in capsys.readouterr().out


def test_q3_4_the_ten_minutes_start_again_when_the_part_comes_back(build, clock):
    running(build, 1).close()
    lock = []
    clock.at(500, lambda: lock.append(running(build, 1)))
    clock.at(3000, lambda: lock.pop().close())
    with pytest.raises(RuntimeError, match="[Pp]art 1 "):
        pass1_sauce.wait_parts(str(build.out), 0, 0, 2)
    assert 3600 <= clock.now <= 3602


def test_q3_4_a_part_restarted_in_time_is_used(build, clock):
    running(build, 1).close()
    clock.at(590, lambda: build.finish(nparts=2, parts=[1]))
    pass1_sauce.wait_parts(str(build.out), 0, 0, 2)
    assert clock.now == 590


def test_a_part_on_another_host_is_waited_for_when_its_lock_was_never_seen(build, clock, capsys):
    """NFS with nolock and Lustre with localflock show each host its own locks only."""
    running(build, 1, host="node-b").close()
    clock.at(7200, lambda: build.finish(nparts=2, parts=[1]))
    pass1_sauce.wait_parts(str(build.out), 0, 0, 2)
    assert clock.now == 7200 and "part 1 may be running on node-b" in capsys.readouterr().out


def test_a_part_on_another_host_whose_lock_was_seen_is_missed(build, clock):
    lock = running(build, 1, host="node-b")
    clock.at(3000, lock.close)
    with pytest.raises(RuntimeError, match="[Pp]art 1 "):
        pass1_sauce.wait_parts(str(build.out), 0, 0, 2)
    assert 3600 <= clock.now <= 3602


@pytest.mark.parametrize("start", [0, 30])
def test_a_part_on_another_host_that_dies_before_it_is_waited_for_is_missed(build, clock, monkeypatch, start):
    """Part 0 is busy with its own share meanwhile, and looks at the locks now and then."""
    build.finish(nparts=2)
    unlink_layer(build, 1, [0, 1])
    lock, encode = [], Encoded.expert

    def expert(*tensors, **settings):
        if len(Encoded.experts) == start:
            lock.append(running(build, 1, host="node-b"))
        if len(Encoded.experts) == 100:
            lock.pop().close()
        return encode(*tensors, **settings)

    monkeypatch.setattr(sauce_encoder, "encode_swiglu_expert_sauce", expert)
    with pytest.raises(RuntimeError, match="[Pp]art 1 "):
        build(part="0/2")
    assert len(Encoded.experts) == 192 and 600 <= clock.now <= 602


def test_a_part_that_went_on_on_another_host_is_waited_for(build, clock, capsys):
    """Its lock was seen on node-b. It died there, and node-c shows its locks to nobody."""
    lock = running(build, 1, host="node-b")
    clock.at(3000, lambda: (lock.close(), running(build, 1, host="node-c").close()))
    clock.at(7200, lambda: build.finish(nparts=2, parts=[1]))
    pass1_sauce.wait_parts(str(build.out), 0, 0, 2)
    assert clock.now == 7200 and "part 1 may be running on node-c" in capsys.readouterr().out


def test_a_killed_part_is_missed_in_a_new_container(build, clock, monkeypatch, tmp_path):
    """A container that is started again has another host name, and the locks of its machine."""
    host(monkeypatch, tmp_path, "c1", "boot-a")
    killed(build, part="1/2")
    host(monkeypatch, tmp_path, "c2", "boot-a")
    with pytest.raises(RuntimeError, match="[Pp]art 1 "):
        pass1_sauce.wait_parts(str(build.out), 0, 0, 2)
    assert 600 <= clock.now <= 602


@pytest.mark.parametrize("flags, change", [(("--tau", "64"), "tau 64.0, now 512.0"), ((), "parts 4, now 3")], ids=["settings", "parts"])
def test_killed_parts_hold_a_build_only_against_another_machine(build, clock, monkeypatch, tmp_path, flags, change):
    host(monkeypatch, tmp_path, "c1", "boot-a")
    for p in range(4):
        killed(build, *flags, part=f"{p}/4")
    host(monkeypatch, tmp_path, "c2", "boot-b")
    with pytest.raises(ValueError, match=f"{change}.* Part 1 may be running on c1: if it has ended, delete "):
        build(part="0/3")
    host(monkeypatch, tmp_path, "c2", "boot-a")
    clock.at(60, lambda: build.finish(nparts=3, parts=[1, 2]))
    assert build(part="0/3") == 0


def test_containers_with_a_mount_each_do_not_see_each_others_locks(build, clock, monkeypatch, tmp_path):
    """As with a FUSE file system. The part in the other container still runs, and here its lock looks free."""
    host(monkeypatch, tmp_path, "c1", "boot-a", device=51)
    killed(build, "--tau", "64", part="1/2")
    host(monkeypatch, tmp_path, "c2", "boot-a", device=52)
    with pytest.raises(ValueError, match="tau 64.0, now 512.0.* Part 1 may be running on c1"):
        build(part="0/2")
    clock.at(7200, lambda: build.finish(nparts=2, parts=[1]))
    pass1_sauce.wait_parts(str(build.out), 0, 0, 2)
    assert clock.now == 7200


@pytest.mark.parametrize("every", [1, 2])
@pytest.mark.parametrize("code", [errno.ESTALE, errno.EIO, errno.EACCES])
def test_a_failed_look_at_another_part_does_not_end_a_part(build, clock, monkeypatch, capsys, every, code):
    """As on a network file system. What it has encoded would be lost."""
    build.finish(nparts=2)
    unlink_layer(build, 1, [0, 1])
    running(build, 1).close()
    looks = itertools.count()

    def fail(path, *mode):
        if str(path) == str(build.out / "work_p1" / "alive") and next(looks) % every == 0:
            raise OSError(code, os.strerror(code), path)
        return open(path, *mode)

    monkeypatch.setattr(pass1_sauce, "open", fail, raising=False)
    clock.at(3000, lambda: build.layer(1, 1, 2))
    assert build(part="0/2") == 0
    said = f"part 1 cannot be seen ({os.strerror(code)})" in capsys.readouterr().out
    assert next(looks) > 1000 and (said or every == 2)


@pytest.mark.parametrize("host", ["here", "node-b"])
def test_a_part_that_stopped_with_an_error_is_missed_on_every_host(build, clock, monkeypatch, host):
    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(socket, "gethostname", lambda: host)
        m.setattr(Streamer, "loading", mock.Mock(side_effect=KeyboardInterrupt))
        build(part="1/2")
    with pytest.raises(RuntimeError, match="[Pp]art 1 "):
        pass1_sauce.wait_parts(str(build.out), 0, 0, 2)
    assert 600 <= clock.now <= 602


@pytest.mark.parametrize("code", [errno.ENOLCK, errno.ENOSYS, errno.EOPNOTSUPP])
def test_a_file_system_without_locks_does_not_stop_a_build(build, clock, monkeypatch, capsys, code):
    without_locks(monkeypatch, code)
    assert build() == 0
    assert re.search(rf"WARNING: {re.escape(str(build.out))} .*no file locks", capsys.readouterr().out)
    with pytest.raises(ValueError, match="tau 512.0, now 64.0"):
        build("--tau", "64")
    (build.out / "work_p1").mkdir()
    (build.out / "work_p1" / "alive").write_text(socket.gethostname())
    clock.at(7200, lambda: build.finish(nparts=2, parts=[1]))
    pass1_sauce.wait_parts(str(build.out), 0, 0, 2)
    assert clock.now == 7200


def without_locks(monkeypatch, code=errno.ENOLCK):
    def flock(f, mode):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(fcntl, "flock", flock)


@pytest.mark.parametrize("there", [[0, 1, 2], [2]], ids=["all others", "the one of the same number"])
def test_a_part_that_may_run_on_another_host_holds_the_number_of_parts(build, clock, there):
    """Each host sees only its own locks, as with BeeGFS and Lustre. node-b had part 3 of 4, and lost its GPU."""
    build.finish(nparts=4)
    unlink_layer(build, 1, range(4))
    assert build("--layers", "0-0", part="3/4") == 0
    for p in there:
        running(build, p, host="node-a").close()
    (build.out / "work_plans").mkdir()
    for _ in range(2):  # a refused start changes nothing
        with pytest.raises(ValueError, match=r"parts 4, now 3\. ") as refused:
            build(part="2/3")
        assert re.findall(r"Part (\d) may be running on node-a: .*?delete \S*/work_p(\d)/alive", str(refused.value)) == [
            (str(p), str(p)) for p in there]
    assert len(Streamer.loaded) == 1
    for p in there:
        (build.out / f"work_p{p}" / "alive").unlink()
    clock.at(60, lambda: [build.layer(1, p, 3) for p in (0, 1)])
    assert build(part="2/3") == 0
    assert len(Encoded.experts) == 128


def test_a_part_that_may_run_on_another_host_holds_the_settings(build, clock, monkeypatch):
    """It has not written a file yet. A start that nobody runs any more could be corrected."""
    with monkeypatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(Streamer, "loading", mock.Mock(side_effect=KeyboardInterrupt))
        build("--tau", "5120", part="0/2")
    running(build, 1, host="node-a").close()
    with pytest.raises(ValueError, match="tau 5120.0, now 512.0.* Part 1 may be running on node-a"):
        build(part="0/2")
    (build.out / "work_p1" / "alive").unlink()
    assert build() == 0


def test_new_parts_do_not_hide_the_parts_on_another_host(build, clock):
    """They hold their locks before their settings are accepted, and their files still name the other host."""
    with pytest.MonkeyPatch.context() as m, pytest.raises(KeyboardInterrupt):
        m.setattr(Streamer, "loading", mock.Mock(side_effect=KeyboardInterrupt))
        build(part="1/2")
    record = (build.out / ".pass1_experts").read_text()
    new = [running(build, p, host="node-a") for p in (0, 1)]
    with pytest.raises(ValueError, match="parts 2, now 4.* Part 0 may be running on node-a: .* Part 1 may be running on node-a: "):
        build(part="2/4")
    assert (build.out / ".pass1_experts").read_text() == record
    for f in new:
        f.close()


def test_a_part_that_may_run_on_another_host_too_says_so(build, clock, monkeypatch, tmp_path, capsys):
    host(monkeypatch, tmp_path, "node-a", "boot-a")
    killed(build, part="0/1")
    capsys.readouterr()
    host(monkeypatch, tmp_path, "node-b", "boot-b")
    assert build() == 0
    assert "WARNING: part 0 was started on node-a before" in capsys.readouterr().out
    assert build() == 0
    assert "WARNING" not in capsys.readouterr().out


def test_without_locks_a_build_goes_on_with_other_parts_once_all_have_ended(build, clock, monkeypatch):
    without_locks(monkeypatch)
    build.finish(nparts=4)
    unlink_layer(build, 1, range(4))
    assert build("--layers", "0-0", part="0/4") == 0
    killed = build.out / "work_p1" / "alive"
    killed.parent.mkdir()
    killed.write_text(socket.gethostname())
    with pytest.raises(ValueError, match=f"parts 4, now 3.* Part 1 may be running on {socket.gethostname()}.* delete {re.escape(str(killed))}"):
        build(part="0/3")
    killed.unlink()
    clock.at(60, lambda: [build.layer(1, p, 3) for p in (1, 2)])
    assert build(part="0/3") == 0
    assert len(Encoded.experts) == 128


def test_parts_that_restart_together_can_be_fewer(build):
    """They look at the locks of each other while they load. Killed parts have left their files."""
    build.finish(nparts=4)
    unlink_layer(build, 1, range(4))
    assert build("--layers", "0-0", part="0/4") == 0
    for p in range(4):
        running(build, p).close()
    codes, logs = ends_of([start_part(build, f"{p}/3", load_s=p) for p in range(3)])
    assert codes == [0, 0, 0], logs


def test_parts_that_start_together_without_locks_write_one_record(build, tmp_path):
    codes, logs = ends_of([start_part(build, f"{p}/2", load_s=0, together=tmp_path / "together") for p in range(2)])
    assert codes == [0, 0], logs
    assert json.loads((build.out / ".pass1_experts").read_text())["parts"] == 2


needs_file_modes = pytest.mark.skipif(os.geteuid() == 0, reason="root may write to a read-only file")


@needs_file_modes
def test_a_second_account_joins_a_build(build, clock):
    """A umask of 022 lets it read the files of the first account, which had part 1."""
    build.finish(nparts=2)
    assert build(part="1/2") == 0
    unlink_layer(build, 1, [0])
    theirs = [p for d in (build.out, build.dense) for p in d.rglob("*") if p.is_file() and "layer_" not in p.name]
    for path in theirs:
        path.chmod(0o444)
    assert {".pass1_experts", ".pass1_experts.lock", ".pass1_dense", "alive"} <= {p.name for p in theirs}
    assert build(part="0/2") == 0
    assert len(Encoded.experts) == 192
    with pytest.raises(ValueError, match="tau 512.0, now 64.0"):
        build("--tau", "64", part="0/2")


@needs_file_modes
@pytest.mark.parametrize("part, flags", [("0/2", ("--tau", "64")), ("2/4", ())], ids=["settings", "parts"])
def test_a_second_account_changes_nothing_while_a_part_runs(build, clock, monkeypatch, part, flags):
    """Over NFS an exclusive lock needs a file that may be written to, and the second account may only read this one."""
    lock = fcntl.flock

    def nfs(f, mode):
        if mode & fcntl.LOCK_EX and not f.writable():
            raise OSError(errno.EBADF, os.strerror(errno.EBADF))
        lock(f, mode)

    theirs = start_part(build, "1/2", load_s=600)
    try:
        assert theirs.stdout.readline() == "loading\n"
        for path in [p for d in (build.out, build.dense) for p in d.rglob("*") if p.is_file()]:
            path.chmod(0o444)
        monkeypatch.setattr(fcntl, "flock", nfs)
        with pytest.raises(ValueError, match="A part runs there now"):
            build(*flags, part=part)
    finally:
        theirs.kill()
        theirs.communicate()


PART = """
import errno, fcntl, importlib.util, json, os, pathlib, runpy, sys, time
import pytest
spec = importlib.util.spec_from_file_location("test_passes", sys.argv[1])
tests = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tests)

def loading(self):
    print("loading", flush=True)
    time.sleep(load_s)

def replace(source, target):
    if target.endswith(".pass1_experts"):  # wait until the other part is here too
        together.mkdir(exist_ok=True)
        (together / str(os.getpid())).touch()
        until = time.monotonic() + 60
        while len(list(together.iterdir())) < 2 and time.monotonic() < until:
            time.sleep(0.01)
    put(source, target)

load_s, argv, as_command = float(sys.argv[2]), json.loads(sys.argv[3]), len(sys.argv) > 5
patch, put, together = pytest.MonkeyPatch(), os.replace, pathlib.Path(sys.argv[4])
if sys.argv[4]:
    tests.without_locks(patch)
    patch.setattr(os, "replace", replace)
tests.install_stand_ins(patch)
tests.Streamer.loading = loading
if as_command:
    sys.argv[1:] = argv
    del sys.modules["myron.quant.pass1_sauce"]
    runpy.run_module("myron.quant.pass1_sauce", run_name="__main__")  # "python -m" does this
sys.exit(tests.pass1_sauce.main(argv))
"""


def start_part(build, part, load_s, together="", *as_command):
    """Run a part in a process of its own. With `together`, without locks, and two of them write their record at one time."""
    return subprocess.Popen([sys.executable, "-c", PART, __file__, str(load_s), json.dumps(build.argv(part=part)), str(together),
                             *as_command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def ends_of(parts):
    """The exit codes and the logs of parts that run together. The others are killed when one fails, as by the launcher."""
    until = time.monotonic() + 120
    while None in (codes := [p.poll() for p in parts]) and not any(codes) and time.monotonic() < until:
        time.sleep(0.05)
    for p in parts:
        p.kill()
    logs = [p.communicate()[0] for p in parts]
    return [p.returncode for p in parts], logs


def test_q3_4_two_parts_side_by_side_finish_a_build(build):
    codes, logs = ends_of([start_part(build, f"{p}/2", load_s=p) for p in range(2)])
    assert codes == [0, 0]
    assert "WARNING" not in "".join(logs)
    assert build.heads() == ["dense_head.safetensors", "mtp_head.safetensors"]
    assert build(part="0/2") == 0
    assert not (Encoded.experts or Encoded.dense or Encoded.heads)  # nothing was left to encode


def test_q3_4_a_killed_part_is_noticed(build, clock):
    """Part 1 is a real process: it is waited for as long as it lives, and for ten minutes after SIGKILL."""
    part = start_part(build, "1/2", load_s=600)
    try:
        assert part.stdout.readline() == "loading\n"

        def kill():
            part.kill()
            part.wait()

        clock.at(7200, kill)
        with pytest.raises(RuntimeError, match="[Pp]art 1 "):
            pass1_sauce.wait_parts(str(build.out), 0, 0, 2)
        assert 7800 <= clock.now <= 7802
    finally:
        part.kill()
        part.communicate()


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGHUP])
def test_a_part_that_is_stopped_ends_in_order(build, signum):
    """The launcher stops the others with SIGTERM when one fails. After that no file says that they may still run."""
    part = start_part(build, "1/2", 600, "", "as a command")
    try:
        assert part.stdout.readline() == "loading\n"
        assert (build.out / "work_p1" / "alive").read_text()
        part.send_signal(signum)
        assert part.wait(30) == 128 + signum
        assert (build.out / "work_p1" / "alive").read_text() == ""
    finally:
        part.kill()
        part.communicate()


@pytest.mark.parametrize("finished, dense_head", [([0, 1], False), ([1], True)], ids=["replay", "index"])
def test_l6_10_dense_tensors_of_a_gone_part_are_not_awaited_for_ever(build, clock, finished, dense_head):
    """dense_L01 belongs to part 1. Part 0 needs it to replay a finished layer, and at the end for the index."""
    build.finish(nparts=2, parts=finished)
    (build.dense / "dense_L01.safetensors").unlink()
    running(build, 1).close()
    with pytest.raises(RuntimeError, match=r"[Pp]art 1 .*dense_L01\.safetensors"):
        build(part="0/2")
    assert 600 <= clock.now <= 602
    assert bool(build.heads()) == dense_head


def test_q3_4_a_part_does_not_wait_for_its_own_dense_file(build, clock):
    with pytest.raises(RuntimeError, match="layer 0: found 0/384 experts"):
        build("--layers", "1-1")


def test_q3_4_a_part_number_runs_once_in_a_directory(build, clock):
    build.finish()
    lock = running(build, 0)
    with pytest.raises(RuntimeError, match="[Pp]art 0 .*already runs"):
        build()
    assert not Streamer.loaded
    lock.close()
    assert build() == 0
    assert build() == 0


# ------------------------------------------------------------------------------------------------
# Q3-4: the launcher waited for the parts in order, and called modules that python -m cannot run
# ------------------------------------------------------------------------------------------------


def bash_with_wait_n():
    for bash in filter(os.path.exists, (shutil.which("bash") or "", "/opt/homebrew/bin/bash", "/usr/local/bin/bash")):
        version = subprocess.check_output([bash, "-c", "echo $((BASH_VERSINFO[0] * 100 + BASH_VERSINFO[1]))"])
        if int(version) >= 403:
            return bash


@pytest.fixture
def launch(tmp_path):
    """Run the real launcher with a stand-in for python. `case` is what it does with its arguments."""
    bash = bash_with_wait_n()
    if bash is None:
        pytest.skip("wait -n needs bash 4.3 or later")
    calls = tmp_path / "calls"
    started = []

    def run(case, reader="", **environment):
        python = tmp_path / "python"
        python.write_text(f'#!/bin/sh\necho "$$ $*" >> "{calls}"\ncase "$*" in\n{case}\nesac\n')
        python.chmod(0o755)
        env = {**os.environ, "PYTHON": str(python), "DRINKME_DSV41_CKPT": "ckpt",
               "DRINKME_RUN_DIR": str(tmp_path / "run"), "DRINKME_DSV41_OUT_CKPT": str(tmp_path / "final" / "ckpt"),
               **environment}
        # In a suite that runs in the background SIGINT is ignored, and bash cannot trap it then.
        handler = signal.signal(signal.SIGINT, signal.default_int_handler)
        piped = ["-o", "pipefail", "-c", f'"$BASH" "$0" 2>&1 | {reader}'] if reader else []
        started.append(subprocess.Popen([bash, *piped, str(LAUNCHER)], cwd=tmp_path, env=env, start_new_session=True,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True))
        signal.signal(signal.SIGINT, handler)
        output, _ = started[-1].communicate(timeout=30)
        lines = [line.split(" ", 1) for line in calls.read_text().splitlines()]
        return started[-1].returncode, output, {int(pid): arguments for pid, arguments in lines}

    yield run
    for p in started:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(p.pid, signal.SIGKILL)
        p.communicate()


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.parametrize("end, status", [("exit 3", 3), ("sleep 1; exit 3", 3), ("kill -9 $$", 137)],
                         ids=["at once", "later", "killed"])
def test_q3_4_the_launcher_stops_every_part_when_one_fails(launch, end, status):
    begun = "until [ $(wc -l < calls) -ge 4 ]; do sleep 0.1; done"
    code, output, calls = launch(f'*"--part 2/4"*) {begun}; {end} ;;\n*pass1_sauce*) exec sleep 60 ;;')
    assert code == status
    assert "full_pass1_p" in output  # where to read why
    assert len(calls) == 4 and all("pass1_sauce" in arguments for arguments in calls.values())
    assert not any(map(alive, calls))


@pytest.mark.parametrize("reader", ["", "head -n 1"], ids=["", "nobody reads the output any more"])
@pytest.mark.parametrize("stop, status", [("kill -INT 0", 130), ("kill -TERM $PPID", 143), ("exit 3", 3)],
                         ids=["Ctrl-C", "SIGTERM", "a part fails"])
def test_q3_4_the_launcher_stops_its_parts_when_it_is_stopped(launch, stop, status, reader):
    """Bash starts them with SIGINT ignored, so Ctrl-C ended the launcher and left four parts on the GPUs.

    With "| tee" Ctrl-C ends the reader as well, and SIGPIPE the launcher when it writes something then.
    """
    begun = "until [ $(wc -l < calls) -ge 4 ]; do sleep 0.1; done"
    code, output, calls = launch(f'*"--part 2/4"*) {begun}; {stop}; exec sleep 60 ;;\n*pass1_sauce*) exec sleep 60 ;;', reader)
    assert code == status and (reader or re.search("[Ss]topping the ", output))
    assert len(calls) == 4 and not any(map(alive, calls))


def test_q3_4_the_launcher_kills_a_part_that_hangs(launch, tmp_path):
    """One that is stuck in a call of the driver does not react to SIGTERM, and would keep its GPU."""
    (tmp_path / "bin").mkdir()
    (tmp_path / "bin" / "sleep").write_text("#!/bin/sh\nexec /bin/sleep 0.02\n")  # the launcher waits for a minute
    (tmp_path / "bin" / "sleep").chmod(0o755)
    begun = "until [ $(wc -l < calls) -ge 4 ]; do sleep 0.1; done"
    code, _, calls = launch(f'*"--part 2/4"*) {begun}; exit 3 ;;\n*"--part 1/4"*) trap "" TERM; exec /bin/sleep 60 ;;\n'
                            "*pass1_sauce*) exec /bin/sleep 60 ;;", PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    assert code == 3 and not any(map(alive, calls))


def test_q3_4_the_launcher_goes_on_when_all_parts_are_done(launch):
    code, _, calls = launch('*"--part 0/4"*) sleep 1 ;;\n*pass1_sauce*) ;;\n*) exit 7 ;;')
    assert code == 7
    assert sorted(re.search(r"--part (\S+)", a)[1] for a in calls.values() if "--part" in a) == [
        "0/4", "1/4", "2/4", "3/4"]
    assert "encode_drafter_1214" in list(calls.values())[-1]


def test_q3_4_a_bash_without_wait_n_is_refused_before_anything_starts(tmp_path):
    """Its `wait -n` fails at once, and the launcher would stop all parts."""
    bash = "/bin/bash"  # 3.2 on macOS
    if not os.path.exists(bash) or int(subprocess.check_output([bash, "-c", "echo $((BASH_VERSINFO[0] * 100 + BASH_VERSINFO[1]))"])) >= 403:
        pytest.skip("needs a bash older than 4.3")
    env = {**os.environ, "PYTHON": str(tmp_path / "none"), "DRINKME_DSV41_CKPT": "ckpt", "DRINKME_RUN_DIR": str(tmp_path / "run")}
    done = subprocess.run([bash, str(LAUNCHER)], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert done.returncode == 2 and re.search(r"bash 4\.3 .*this is 3\.", done.stderr)
    assert not list(tmp_path.iterdir())


def test_q3_4_the_launcher_calls_modules_that_python_can_run():
    modules = re.findall(r'"\$PY" -m (\S+)', LAUNCHER.read_text())
    assert len(modules) == 2
    for name in modules:
        done = subprocess.run([sys.executable, "-m", name, "--help"], capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, done.stderr
