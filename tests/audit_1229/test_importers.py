"""Audit 2026-12-29, group `importers`: the Inkling-2 teacher exporter and the Glimmer importer.

The exporter runs on the CPU here, with a stand-in for ExLlamaV3.
"""

from __future__ import annotations

import errno
import importlib
import json
import os
import shutil
import stat
import sys
import types
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.numpy import save_file

import myron.quant
from myron.quant import glimmer
from myron.quant.artifacts import VerificationWindow, sha

# ---------------------------------------------------------------------------
# the exporter in directories of its own
# ---------------------------------------------------------------------------


@pytest.fixture
def modules(tmp_path, monkeypatch):
    """The exporter's modules. They read their directories from the environment when they are imported."""
    for name in ("INKLING_MOUNT", "INKLING_STATES"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("INKLING_WORK", str(tmp_path / "work"))
    monkeypatch.setenv("INKLING_DRIVE", str(tmp_path / "drive"))
    monkeypatch.setenv("INKLING_DATA", str(tmp_path / "data" / "inkling2_mc_data"))

    class Loop:
        def __init__(self, *args):
            pass

    for name in ("exllamav3", "exllamav3.architecture", "exllamav3.architecture.inkling2_loop"):
        stub = types.ModuleType(name)
        stub.__path__ = []
        stub.Inkling2LoopConfig = stub.Inkling2LoopModel = Loop
        monkeypatch.setitem(sys.modules, name, stub)

    def loaded() -> list[str]:
        return [name for name in sys.modules if name.startswith(("myron.quant.inkling2", "drinkme.inkling2"))]

    for name in loaded():
        monkeypatch.delitem(sys.modules, name)
        monkeypatch.delattr(myron.quant, name.rpartition(".")[2], raising=False)
    found = {name: importlib.import_module(f"myron.quant.inkling2_{name}")
             for name in ("stream", "records", "receipt", "verify", "quant")}
    stream = found["stream"]
    for folder in (stream.RAW, stream.DRIVE / "packed", stream.DATA):
        folder.mkdir(parents=True)
    (stream.RAW / "config.json").write_text("{}")
    yield SimpleNamespace(**found)
    # Other test files must import these modules anew, with the real ExLlamaV3 or not at all.
    for name in loaded():
        del sys.modules[name]
        vars(myron.quant).pop(name.rpartition(".")[2], None)


def _batches(stream, rows: int) -> list:
    """What prepare_myron_kd_token_batches returns: four rows in a batch, the last one may be short."""
    out = []
    for index, first in enumerate(range(0, rows, 4)):
        ids = torch.randint(4, 128, (min(4, rows - first), 4), generator=torch.Generator().manual_seed(index))
        labels = ids.clone()
        labels[:, :2] = -100
        out.append(stream.bridge.PreparedKDBatch(index, ids, torch.ones_like(ids), labels, [False] * len(ids)))
    return out


def _inputs(kd: list, dev_rows: int) -> dict:
    """The counts that batches() binds in inputs.json."""
    return dict(
        kd_rows=sum(len(b.labels) for b in kd),
        dev_rows=dev_rows,
        kd_tokens=sum(b.input_ids[:, :-1].numel() for b in kd),
        kd_targets=sum(int((b.labels[:, 1:] != -100).sum()) for b in kd),
    )


class _CharTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [4 + ord(c) % 120 for c in text]


# ---------------------------------------------------------------------------
# counts
# ---------------------------------------------------------------------------


class _TwoLayers:
    """A run of two layers with four experts each, after its encoding: what run() hands to retire()."""

    def __init__(self, modules: SimpleNamespace, patch: pytest.MonkeyPatch, rows: int, dev_rows: int) -> None:
        self.modules, stream = modules, modules.stream
        self.kd = _batches(stream, rows)
        spec = replace(stream.SPEC, num_layers=2, num_routed_experts=4)
        for module in (stream, modules.quant, modules.receipt):
            patch.setattr(module, "SPEC", spec)
        patch.setattr(stream, "STATES", stream.ROOT / "states")
        patch.setattr(torch.cuda, "get_device_name", lambda index=0: "none")
        stream.STATES.mkdir()
        (stream.RAW / "model.safetensors.index.json").write_text(json.dumps(
            {"weight_map": {f"model.llm.layers.{i}.weight": f"raw-{i}.safetensors" for i in range(2)}}))
        (stream.ROOT / "shared.safetensors").touch()
        inputs, plan = stream.ROOT / "inputs.json", stream.ROOT / "plan.json"
        stream.atomic(inputs, _inputs(self.kd, dev_rows))
        stream.atomic(stream.ROOT / "benchmark.json", {})
        modules.records.bind_plan(plan, dict(input_sha256=sha(inputs), k_gu=4), stream.RAW, stream.atomic)
        for layer in range(2):
            cal, raw = stream.ROOT / f"cal-{layer}.safetensors", stream.RAW / f"raw-{layer}.safetensors"
            cal.write_bytes(b"calibration")
            raw.write_bytes(b"source")
            origin = dict(calibration_sha256=sha(cal), prefix=stream.KD_TAG)
            batches = []
            for first in (0, 2):
                path = stream.ROOT / f"exl-{layer}-{first}.safetensors"
                path.write_bytes(f"experts {layer} {first}".encode())
                batches.append(dict(origin, first=first, end=first + 2, plan=sha(plan), sha256=sha(path)))
            stream.atomic(stream.ROOT / f"natural-{layer}.json",
                          dict(origin, layer=layer, seconds=1.0, inputs=sha(inputs)))
            stream.atomic(stream.ROOT / f"quant-{layer}.json", dict(
                layer=layer, experts=4, fixed_parameters=10, batches=batches, encode_s=2.0, nbytes=64,
                replay=dict(tokens=7, nmse=0.1), kd_teacher=stream.KD_TAG, kd_batches=len(self.kd),
                kd_tokens=json.loads(inputs.read_text())["kd_tokens"], calibration_sha256=sha(cal)))
            for batch in self.kd:
                stream.slot_path(stream.KD_TAG, batch.batch_index, f"s{layer + 1}").write_bytes(b"state")

    def retire(self) -> dict:
        """The end of every layer in run(), then the receipt that finish() asks for."""
        stream = self.modules.stream
        with VerificationWindow() as window:
            for name in ("inputs.json", "benchmark.json", "raw/config.json", "raw/model.safetensors.index.json",
                         "plan.json"):
                window.bind(stream.ROOT / name)
            for layer in range(2):
                self.modules.quant.retire(layer, self.kd, [], window)
            return self.modules.receipt.evidence(dict(tokens=7), window)


def test_rows_are_split_at_line_ends_only(modules, monkeypatch):
    """JSON allows U+2028, U+2029 and U+0085 inside a string. str.splitlines() cuts the row there."""
    stream = modules.stream
    monkeypatch.setattr(stream, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda *args, **kw: _CharTokenizer()))
    train = [{"prompt": "two\u2028lines", "response": "one\u0085two"}, {"prompt": "plain", "response": "three"}]
    dev = [{"prompt": "held\u2029out", "answer": "4"}]
    evals = stream.DATA / "evals" / "dev_heldout" / "dev.jsonl"
    evals.parent.mkdir(parents=True)
    for path, rows in ((stream.TRAIN, train), (evals, dev)):
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    kd, ev = stream.batches()
    assert [sum(len(b.labels) for b in group) for group in (kd, ev)] == [2, 1]


# ---------------------------------------------------------------------------
# what is on disk when a source is deleted
# ---------------------------------------------------------------------------


@pytest.fixture
def disk(monkeypatch) -> list[tuple[str, int]]:
    """Every fsync, rename and deletion in order, with the inode of the file or directory."""
    events = []

    def record(call: str, inode) -> None:
        real = getattr(os, call)

        def recorded(target, *args, **kwargs):
            events.append((call, inode(target)))
            return real(target, *args, **kwargs)

        monkeypatch.setattr(os, call, recorded)

    record("fsync", lambda fd: os.fstat(fd).st_ino)
    for call in ("replace", "unlink"):
        record(call, lambda path: os.lstat(path).st_ino)
    return events


@pytest.mark.parametrize("copied", [False, True], ids=["first try", "after a killed run"])
def test_a_moved_file_is_on_disk_before_its_source_goes(modules, disk, copied):
    src, dst = modules.stream.ROOT / "exl-0-0.safetensors", modules.stream.DRIVE / "packed" / "exl-0-0.safetensors"
    src.write_bytes(b"packed experts")
    if copied:
        shutil.copyfile(src, dst)
    source = src.stat().st_ino
    modules.stream.transfer(src, dst, sha(src))
    copy, folder = dst.stat().st_ino, dst.parent.stat().st_ino
    renamed = [] if copied else [("replace", copy)]
    assert disk == [("fsync", copy), *renamed, ("fsync", folder), ("unlink", source)]


@pytest.mark.parametrize("kind", ["atomic", "save"])
def test_a_record_is_on_disk_before_it_gets_its_name(modules, disk, tmp_path, kind):
    path = tmp_path / "record.json"
    getattr(modules.stream, kind)(path, {"x": torch.zeros(4)} if kind == "save" else {"layer": 0})
    file, folder = path.stat().st_ino, tmp_path.stat().st_ino
    assert disk == [("fsync", file), ("replace", file), ("fsync", folder)]


def test_replay_states_are_on_disk_when_their_layer_ends(modules, disk, monkeypatch):
    stream = modules.stream
    monkeypatch.setattr(stream, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(stream, "STATES", stream.ROOT / "states")
    stream.STATES.mkdir()
    same = SimpleNamespace(forward=lambda x, _: x)
    embed = SimpleNamespace(forward=lambda ids, _: torch.zeros(*ids.shape, 9, 4))
    site = SimpleNamespace(src_slots=())
    layer = SimpleNamespace(attn_hc=site, mlp_hc=site, mlp=SimpleNamespace(is_quantized=True), forward=same.forward)
    stream.advance(SimpleNamespace(modules=[same, same, embed, layer]), 0, stream.KD_TAG, _batches(stream, 12))
    states = [path.stat().st_ino for path in stream.STATES.iterdir()]
    assert len(states) == 6  # the running state and the first block state of three batches
    for state in states:
        assert disk.index(("fsync", state)) < disk.index(("replace", state))
    assert disk[-1] == ("fsync", stream.STATES.stat().st_ino)


def test_a_layer_is_on_disk_before_what_could_rebuild_it_goes(modules, disk, monkeypatch):
    stream, run = modules.stream, _TwoLayers(modules, monkeypatch, 1252, 84)
    kept = stream.DRIVE / "packed"
    encoded = {path.name: path.stat().st_ino for path in stream.ROOT.glob("exl-*")}
    # A lost copy is encoded again from the calibration, the states before the layer and its source weights.
    rebuild = [[path.stat().st_ino for path in (stream.ROOT / f"cal-{layer}.safetensors",
                                                stream.RAW / f"raw-{layer}.safetensors",
                                                *stream.STATES.glob(f"*-s{layer}.safetensors"))] for layer in range(2)]
    disk.clear()
    run.retire()
    for name, source in encoded.items():
        copy, folder = ("fsync", (kept / name).stat().st_ino), ("fsync", kept.stat().st_ino)
        deleted = disk.index(("unlink", source))
        assert copy in disk[:deleted] and folder in disk[disk.index(copy):deleted]
        assert deleted < min(disk.index(("unlink", inode)) for inode in rebuild[int(name.split("-")[1])])


def test_a_drive_that_cannot_sync_a_directory_is_accepted(modules, monkeypatch):
    """Some network file systems have no fsync for a directory and report EINVAL."""
    real = os.fsync

    def fsync(fd: int) -> None:
        if stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.EINVAL, "Invalid argument")
        real(fd)

    monkeypatch.setattr(os, "fsync", fsync)
    src, dst = modules.stream.ROOT / "a.safetensors", modules.stream.DRIVE / "a.safetensors"
    src.write_bytes(b"weights")
    modules.stream.transfer(src, dst, sha(src))
    assert dst.read_bytes() == b"weights" and not src.exists()


def test_a_copy_that_does_not_reach_the_disk_keeps_its_source(modules, monkeypatch):
    def fsync(fd: int) -> None:
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(os, "fsync", fsync)
    src, dst = modules.stream.ROOT / "a.safetensors", modules.stream.DRIVE / "a.safetensors"
    src.write_bytes(b"weights")
    with pytest.raises(OSError, match="Input/output error"):
        modules.stream.transfer(src, dst, sha(src))
    assert src.read_bytes() == b"weights"


# ---------------------------------------------------------------------------
# Glimmer: a source file that does not hold its tensors
# ---------------------------------------------------------------------------

NORM = "model.language_model.norm.weight"


def _glimmer_release(src: Path) -> Path:
    """One packed module and one copied norm, which is last in the file."""
    src.mkdir()
    rng = np.random.default_rng(0)
    stem = "model.language_model.layers.0.self_attn.q_proj"
    glimmer.write_safetensors(src / "model-00001-of-00001.safetensors", [
        (stem + ".weight_packed", "U8", (8, 256), rng.integers(0, 256, (8, 256), np.uint8)),
        (stem + ".weight_scale", "F16", (8, 2), np.full((8, 2), 0.01, np.float16)),
        (stem + ".weight_offset", "F16", (8, 2), np.full((8, 2), -7.5, np.float16)),
        (NORM, "BF16", (512,), glimmer.bf16_bits(rng.standard_normal(512).astype(np.float32))),
    ])
    (src / "config.json").write_text(json.dumps(
        {"model_type": "muse_glimmer", "quantization_config": {"quant_method": "fractional_q4"}}))
    return src / "model-00001-of-00001.safetensors"


def _mlx_build(root: Path, rows: list) -> Path:
    root.mkdir()
    vision = ("vision_tower.a.weight", "BF16", (64,), np.arange(64, dtype=np.uint16))
    glimmer.write_safetensors(root / "model.safetensors", [vision, *rows])
    (root / "config.json").write_text(json.dumps(
        {"model_type": "muse_glimmer", "quantization": {"group_size": 64, "bits": 4, "mode": "affine"}}))
    return root / "model.safetensors"


def _cut(path: Path, size: int) -> None:
    os.truncate(path, path.stat().st_size - size)


def test_an_incomplete_release_is_refused_before_anything_is_written(tmp_path):
    shard = _glimmer_release(tmp_path / "src")
    _cut(shard, 700)
    with pytest.raises(ValueError, match=f"{shard.name}: {NORM}"):
        glimmer.import_checkpoint(tmp_path / "src", tmp_path / "out", workers=1)
    assert [path.name for path in tmp_path.iterdir()] == ["src"]


def test_an_incomplete_build_is_not_grafted(tmp_path):
    module = "language_model.model.layers.0.mlp.up_proj"
    grid = np.ones((8, 2), np.uint16)
    shard = _mlx_build(tmp_path / "language", [
        (module + ".scales", "BF16", (8, 2), grid), (module + ".biases", "BF16", (8, 2), grid),
        (module + ".weight", "U32", (8, 16), np.arange(128, dtype=np.uint32)),
    ])
    _mlx_build(tmp_path / "vision", [])
    _cut(shard, 200)
    with pytest.raises(ValueError, match=f"{shard.name}: {module}.weight"):
        glimmer.graft_vision(tmp_path / "language", tmp_path / "vision", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def _container(path: Path, header: dict, data: bytes, padding: int = 0) -> None:
    blob = json.dumps(header).encode() + b" " * padding
    path.write_bytes(len(blob).to_bytes(8, "little") + blob + data)


@pytest.mark.parametrize("dtype, offsets, held", [
    ("BF16", [0, 6], 6),  # too few bytes for four values
    ("U8", [4, 0], 4),
    ("F8_E4M3", [0, 4], 3),  # one byte more than the file has
])
def test_a_tensor_that_does_not_fit_its_file_is_named(tmp_path, dtype, offsets, held):
    row = {"dtype": dtype, "shape": [4], "data_offsets": offsets}
    _container(tmp_path / "model.safetensors", {"a.weight": row}, bytes(held))
    with pytest.raises(ValueError, match="model.safetensors: a.weight"):
        glimmer.Checkpoint(tmp_path)


@pytest.mark.parametrize("content", [
    b"", b"\x10\0\0", b"\xff\0\0\0\0\0\0\0{}", b"version https://git-lfs.github.com/spec/v1\n",
])
def test_a_file_without_a_complete_header_is_named(tmp_path, content):
    (tmp_path / "model.safetensors").write_bytes(content)
    with pytest.raises(ValueError, match="model.safetensors"):
        glimmer.Checkpoint(tmp_path)


def test_valid_containers_still_open(tmp_path):
    ones = np.ones((3, 5), np.float32)
    arrays = {"f32": ones, "bool": ones > 0, "i64": ones.astype(np.int64), "scalar": np.float64(2.0), "empty": ones[:0]}
    arrays = {name: np.asarray(array) for name, array in arrays.items()}
    save_file(arrays, str(tmp_path / "a.safetensors"), metadata={"format": "pt"})
    row = {"dtype": "F8_E4M3", "shape": [2, 2], "data_offsets": [0, 4]}  # a type that the importer does not read
    _container(tmp_path / "b.safetensors", {"__metadata__": {"note": "padded"}, "f8": row}, b"abcd", padding=4099)
    ck = glimmer.Checkpoint(tmp_path)
    for name, array in arrays.items():
        assert ck.shape(name) == array.shape and ck.raw(name).tobytes() == array.tobytes()
    assert ck.raw("f8").tobytes() == b"abcd"
