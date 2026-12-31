"""Audit 2026-12-29, group `importers`: the Inkling-2 teacher exporter and the Glimmer importer.

The exporter runs on the CPU here. ExLlamaV3, the teacher's forward pass and the evidence of 48 encoded layers are
stand-ins. Packing, verification, the audit, layer retirement, the offline reader, `myron data mark` and training are
the real ones.
"""

from __future__ import annotations

import errno
import hashlib
import importlib
import json
import os
import re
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
import torch.nn as nn
from safetensors.numpy import load_file, save_file

import myron.quant
from myron.cli import train_causal_lm
from myron.contracts import data_governance as dg
from myron.data import load_offline_topk_batches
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


class _Export:
    """An exporter that has encoded its 48 layers. finish() packs the shards and audit() re-reads them."""

    experts = 2  # in each retained file, for the audit

    def __init__(self, modules: SimpleNamespace, patch: pytest.MonkeyPatch) -> None:
        self.stream, self.modules = modules.stream, modules
        self.out, self.work, self.receipt = self.stream.OUT, self.stream.ROOT, self.stream.RECEIPT
        self.marker = self.receipt.with_name("inkling2_small_DONE.json")
        self.kl, self.stop_at, self.packed = 0.01, None, []
        self.index = self.stream.RAW / "model.safetensors.index.json"
        self.index.write_text('{"weight_map": {}}')
        self.load(1252, 84)
        self.layers = [self._retained(i) for i in range(48)]
        patch.setattr(modules.verify, "SPEC", replace(self.stream.SPEC, num_routed_experts=self.experts))
        patch.setattr(modules.receipt, "load_tail", lambda: None)
        patch.setattr(modules.receipt, "evaluate", lambda model, ev: {})
        patch.setattr(modules.receipt, "evidence", lambda metrics, window=None: self.evidence())
        patch.setattr(modules.receipt, "hidden", lambda model, tag, batch: batch)
        patch.setattr(modules.receipt, "logits", self._logits)

    def load(self, rows: int, dev_rows: int) -> None:
        self.kd = _batches(self.stream, rows)
        self.inputs = _inputs(self.kd, dev_rows)
        self.stream.atomic(self.work / "inputs.json", self.inputs)

    def _retained(self, layer: int) -> dict:
        path = self.stream.DRIVE / "packed" / f"exl-{layer}-0.safetensors"
        experts = [f"model.llm.layers.{layer}.mlp.experts.{i}" for i in range(self.experts)]
        save_file({f"{expert}.{proj}_proj.{key}": np.zeros(1, np.int16) for expert in experts
                   for proj in ("gate", "up", "down") for key in ("trellis", "suh", "svh", "mul1")}, str(path))
        batch = dict(first=0, end=self.experts, sha256=sha(path))
        self.stream.atomic(self.work / f"quant-{layer}.json",
                           dict(layer=layer, kd_teacher=self.stream.KD_TAG, batches=[batch]))
        return dict(layer=layer, batches=[dict(batch, file=str(path))],
                    ordered_batch_digest_sha256=hashlib.sha256(bytes.fromhex(batch["sha256"])).hexdigest())

    def evidence(self) -> dict:
        spec = self.stream.SPEC
        return dict(
            model=spec.hf_repo, revision=spec.revision, kd_teacher=self.stream.KD_TAG, inputs=self.inputs,
            source_index_sha256=sha(self.index), layers=self.layers, expert_count=18432, kl_nats=self.kl,
            top1_agreement=0.9, top128_overlap=0.9, assistant_nll_delta_nats=0.0, experts_per_second=1.0,
            routed_bpw=4.01,
        )

    def _logits(self, model, batch) -> torch.Tensor:
        if batch.batch_index == self.stop_at:
            raise KeyboardInterrupt
        self.packed.append(batch.batch_index)
        rows, length = batch.labels.shape
        noise = torch.randn(rows, length - 1, 128, generator=torch.Generator().manual_seed(batch.batch_index))
        return 400 * self.kl * noise

    def finish(self) -> None:
        self.packed.clear()
        self.modules.receipt.finish(self.kd, [])

    def audit(self) -> None:
        self.modules.verify.finalize_audit([self.modules.verify.verify_layer(i) for i in range(48)])

    def mark(self) -> None:
        dg.mark_asset(self.out, asset_id="teacher", kind="datasets", ephemeral_distill=True)

    def readable(self) -> bool:
        return len(load_offline_topk_batches(self.out)) == len(self.kd)

    def files(self) -> dict[str, str]:
        return {p.name: sha(p) for p in (*self.out.iterdir(), self.receipt) if p.is_file()}

    def rewrite_as_before(self) -> None:
        """Leave what exporters before this change left: no hash in the manifest, and the marker beside the shards."""
        path = self.out / "shard_manifest.json"
        manifest = json.loads(path.read_text())
        for key in ("sidecar_files", "total_verified_bytes", "sha256_stamped"):
            manifest.pop(key, None)
        for record in manifest["batches"]:
            for key in ("bytes", "sha256", "meta_bytes", "meta_sha256"):
                record.pop(key, None)
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        self.marker.unlink(missing_ok=True)
        self.stream.atomic(self.out / "DONE.json", dict(
            receipt=str(self.receipt), receipt_sha256=sha(self.receipt), manifest=str(path), manifest_sha256=sha(path),
            examples=manifest["num_examples"], batches=manifest["num_batches"],
            total_shard_bytes=manifest["total_shard_bytes"], verified_utc="2026-11-20T12:00:00Z",
        ))


@pytest.fixture
def export(modules, monkeypatch) -> _Export:
    return _Export(modules, monkeypatch)


class _Trunk(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(128, 16)
        self.proj = nn.Linear(16, 16, bias=False)

    def forward(self, input_ids, attention_mask=None, use_cache=False):
        h = self.embed(input_ids)
        return SimpleNamespace(last_hidden_state=h + self.proj(h))


class _TinyLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _Trunk()
        self.lm_head = nn.Linear(16, 128, bias=False)

    def forward(self, input_ids, attention_mask=None):
        return SimpleNamespace(logits=self.lm_head(self.model(input_ids).last_hidden_state))


class _CharTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [4 + ord(c) % 120 for c in text]


# ---------------------------------------------------------------------------
# the completion marker, and `myron data mark` on a finished export
# ---------------------------------------------------------------------------


def test_a_student_trains_on_a_finished_export(export, tmp_path):
    export.finish()
    receipt, _ = train_causal_lm(
        _TinyLM(), out_dir=tmp_path / "run", mode="topk_kd", shard_dir=export.out, tokenizer=_CharTokenizer(),
        lora_r=2, total_steps=2, grad_accum=1, dtype=torch.float32, gradient_checkpointing=False,
    )
    assert receipt.completed_steps == 2
    export.audit()


def test_a_marked_export_stays_readable_and_passes_the_audit(export):
    export.finish()
    export.mark()
    assert export.readable()
    export.audit()


@pytest.mark.parametrize("older", [False, True])
def test_a_repeated_run_leaves_a_marked_export_alone(export, older):
    export.finish()
    if older:
        export.rewrite_as_before()
    export.mark()
    before = export.files()
    export.finish()
    assert export.files() == before and not export.packed
    assert dg.verify_asset(export.out).passed and export.readable()
    export.audit()


def test_a_marked_export_is_not_replaced_by_another_one(export):
    export.finish()
    export.mark()
    before = export.files()
    export.kl = 0.02  # a new run measured something else, so its receipt and its shards differ
    with pytest.raises(RuntimeError, match="MANIFEST.json"):
        export.finish()
    assert export.files() == before and not export.packed
    export.audit()
    # The way out that the message names.
    (export.out / "MANIFEST.json").unlink()
    export.finish()
    assert len(export.packed) == 313 and export.readable()
    export.audit()


@pytest.mark.parametrize("marked", [False, True])
def test_an_older_export_passes_the_audit(export, marked):
    export.finish()
    export.rewrite_as_before()
    if marked:
        export.mark()
    export.audit()
    # Its manifest has no hashes of its own. The pack records of its run have them.
    _change(export.out / "batch_0007.safetensors")
    with pytest.raises(ValueError, match="batch_0007.safetensors"):
        export.audit()


@pytest.mark.parametrize("marked", [False, True])
def test_an_older_export_without_pack_records_passes_with_a_warning(export, marked):
    export.finish()
    export.rewrite_as_before()
    if marked:
        export.mark()
    for batch in export.kd:
        (export.work / f"packed-{batch.batch_index}.json").unlink()
    with pytest.warns(UserWarning, match="626 shard files"):
        export.audit()


def test_the_refusal_of_an_older_export_names_the_command_that_repairs_it(export):
    export.finish()
    export.rewrite_as_before()
    with pytest.raises(ValueError, match=r"DONE\.json.*myron data mark"):
        dg.assert_trainable_input(export.out)
    export.mark()
    dg.assert_trainable_input(export.out)
    assert export.readable()
    export.audit()


def test_a_repeated_run_moves_an_older_export_to_the_new_layout(export):
    export.finish()
    export.rewrite_as_before()
    export.finish()
    assert not export.packed  # every shard is kept
    assert not (export.out / "DONE.json").exists() and export.readable()
    export.audit()


# ---------------------------------------------------------------------------
# hashes of the shards
# ---------------------------------------------------------------------------


def _change(path: Path) -> None:
    """Other teacher values or labels in a file that still loads."""
    if path.suffix == ".npz":
        arrays = dict(np.load(path))
        arrays["labels"][:, -1] = 5
        np.savez_compressed(path, **arrays)
    else:
        tensors = load_file(str(path))
        tensors["topk_qdelta"] = np.zeros_like(tensors["topk_qdelta"])
        save_file(tensors, str(path))


@pytest.mark.parametrize("name", ["batch_0000.safetensors", "batch_0312_meta.npz"])
def test_a_shard_changed_after_the_export_is_refused(export, name):
    export.finish()
    _change(export.out / name)
    with pytest.raises(ValueError, match=name):
        export.audit()
    with pytest.raises(ValueError, match=name):
        export.readable()


@pytest.mark.parametrize("older", [False, True])
def test_a_mark_does_not_cover_for_a_changed_shard(export, older):
    """`myron data mark` hashes what it finds. The audit compares it with what the export wrote."""
    export.finish()
    if older:
        export.rewrite_as_before()
    _change(export.out / "batch_0007.safetensors")
    export.mark()
    assert export.readable()
    with pytest.raises(ValueError, match="mismatch"):
        export.audit()


@pytest.mark.parametrize("older", [False, True])
@pytest.mark.parametrize("change", ["other logits", "a batch less"])
def test_another_manifest_fails_the_audit(export, change, older):
    export.finish()
    if older:
        export.rewrite_as_before()
        export.mark()
    path = export.out / "shard_manifest.json"
    manifest = json.loads(path.read_text())
    if change == "other logits":
        manifest["logit_softcap"] = None
    else:
        manifest["batches"].pop()
    path.write_text(json.dumps(manifest, indent=2) + "\n")
    with pytest.raises(ValueError, match="Handoff provenance mismatch"):
        export.audit()


def test_an_interrupted_second_export_is_refused_and_can_go_on(export):
    export.finish()
    export.kl, export.stop_at = 0.02, 100
    with pytest.raises(KeyboardInterrupt):
        export.finish()
    with pytest.raises(FileNotFoundError, match="shard_manifest.json"):
        export.readable()
    export.stop_at = None
    export.finish()
    assert export.packed == list(range(100, 313)) and export.readable()
    export.audit()


def test_a_manifest_cut_short_by_a_crash_is_written_again(export):
    export.finish()
    manifest = export.out / "shard_manifest.json"
    manifest.write_text(manifest.read_text()[:5000])
    export.finish()
    assert not export.packed and export.readable()
    export.audit()


class _Started(Exception):
    """run() is past its checks and plans the first layer."""


@pytest.fixture
def run(export, monkeypatch):
    def plan():
        raise _Started

    monkeypatch.setattr(export.modules.quant, "bootstrap", lambda: None)
    monkeypatch.setattr(export.modules.quant, "batches", lambda: (export.kd, []))
    monkeypatch.setattr(export.modules.quant, "plan", plan)
    return lambda: export.modules.quant.run(32)


@pytest.mark.parametrize("what", ["shard", "folder", "link", "sealed", "marked"])
def test_a_shard_directory_that_cannot_be_finished_stops_the_run_at_its_start(export, run, what):
    if what == "marked":  # by the export of another work directory
        export.finish()
        export.mark()
        for batch in export.kd:
            (export.work / f"packed-{batch.batch_index}.json").unlink()
    else:
        export.out.mkdir()
        stray = export.out / {"shard": "batch_0313.safetensors", "sealed": "SEALED_ON_DRIVE.txt"}.get(what, "old")
        if what == "folder":
            stray.mkdir()
        elif what == "link":
            stray.symlink_to(export.receipt)
        else:
            stray.write_bytes(b"left by a longer export")
    with pytest.raises(RuntimeError, match=re.escape(str(export.out))):
        run()


def test_ordinary_shard_directories_do_not_stop_a_run(export, run):
    def starts() -> bool:
        with pytest.raises(_Started):
            run()
        return True

    assert starts()  # a first run has none
    export.stop_at = 5
    with pytest.raises(KeyboardInterrupt):
        export.finish()
    assert starts()  # interrupted while it packed
    export.stop_at = None
    export.finish()
    assert starts()  # finished
    (export.out / "notes.txt").write_text("which student used these")
    (export.out / ".DS_Store").write_bytes(b"\0")
    assert starts()
    export.rewrite_as_before()
    assert starts()  # finished by an older version
    export.mark()
    assert starts()  # and marked: finish() keeps it as it is
    (export.out / "MANIFEST.json").unlink()
    for batch in export.kd:
        (export.work / f"packed-{batch.batch_index}.json").unlink()
    assert starts()  # the export of another work directory, which this run replaces


# ---------------------------------------------------------------------------
# counts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rows, dev_rows", [(1250, 84), (1252, 60), (1300, 84), (10, 7)])
def test_an_export_of_any_size_is_published(export, rows, dev_rows):
    export.load(rows, dev_rows)
    export.finish()
    assert json.loads(export.marker.read_text())["examples"] == rows
    assert export.readable()
    export.audit()


def test_an_export_that_misses_rows_is_refused(export):
    export.inputs["kd_rows"] += 4
    with pytest.raises(ValueError, match="Incomplete training data"):
        export.finish()
    assert not export.marker.exists()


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


@pytest.mark.parametrize("rows, dev_rows", [(1252, 84), (1300, 60), (10, 7)])
def test_a_receipt_counts_the_batches_and_the_references_of_its_run(modules, monkeypatch, rows, dev_rows):
    receipt = _TwoLayers(modules, monkeypatch, rows, dev_rows).retire()
    assert receipt["layers"][1]["kd_batches"] == -(-rows // 4)
    # The words of earlier receipts: the same run must give the same bytes, or its shards are packed again.
    assert receipt["evaluation"] == (
        f"{dev_rows} dev references; KL(natural || EXL3) over all nonpad next tokens; "
        "assistant delta = EXL3 minus natural; top128 overlap fraction")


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


@pytest.fixture(params=[True, False], ids=["index", "no index"])
def split(request):
    """Split the one file of a release or a build into three, one tensor in each but the first, with an index or without:
    `hf download` takes the files in the order of their names, and the index comes after the shards."""

    def write(shard: Path) -> list[Path]:
        root, ck = shard.parent, glimmer.Checkpoint(shard.parent)
        rows = [(name, ck.dtype(name), ck.shape(name), np.array(ck.raw(name))) for name in ck.tensors]
        shard.unlink()
        parts = {root / f"model-0000{i + 1}-of-00003.safetensors": part for i, part in enumerate([rows[:-2], rows[-2:-1], rows[-1:]])}
        for path, part in parts.items():
            glimmer.write_safetensors(path, part)
        if request.param:
            (root / "model.safetensors.index.json").write_text(json.dumps(
                {"weight_map": {row[0]: path.name for path, part in parts.items() for row in part}}))
        return list(parts)

    return write


def test_a_release_without_all_of_its_shards_is_refused(tmp_path, split):
    src, out = tmp_path / "src", tmp_path / "out"
    shards = split(_glimmer_release(src))
    glimmer.import_checkpoint(src, out, workers=1)
    shards[2].rename(tmp_path / "later")  # only the norm, which an import copies
    with pytest.raises(ValueError, match=f"{shards[2].name}.*download"):
        glimmer.import_checkpoint(src, tmp_path / "again", workers=1)
    with pytest.raises(ValueError, match=f"{shards[2].name}.*download"):
        glimmer.verify(src, out)
    assert not (tmp_path / "again").exists()
    (tmp_path / "later").rename(shards[2])
    assert glimmer.verify(src, out)["copied_tensors"] == 1


def test_a_graft_needs_every_language_shard_and_only_the_vision_tensors_of_the_other_build(tmp_path, split):
    norm = [(f"language_model.model.norm{i}.weight", "BF16", (4,), np.arange(4, dtype=np.uint16)) for i in range(2)]
    language = split(_mlx_build(tmp_path / "language", norm))
    vision = split(_mlx_build(tmp_path / "vision", norm))
    for shard in vision[1:]:  # only the shard with the tower was downloaded
        shard.unlink()
    glimmer.graft_vision(tmp_path / "language", tmp_path / "vision", tmp_path / "out")
    assert len(glimmer.Checkpoint(tmp_path / "out").tensors) == 3
    language[1].unlink()
    with pytest.raises(ValueError, match=f"{language[1].name}.*download"):
        glimmer.graft_vision(tmp_path / "language", tmp_path / "vision", tmp_path / "again")


def test_a_graft_misses_the_biases_of_a_vision_module(tmp_path):
    """The shard with the weight and the scales was downloaded, the one with the biases was not."""
    module, grid = "vision_tower.a", np.ones((8, 2), np.uint16)
    glimmer.write_safetensors(_mlx_build(tmp_path / "language", []),
                              [(module + ".weight", "BF16", (8, 128), np.zeros((8, 128), np.uint16))])
    weight, scales, biases = ((module + ".weight", "U32", (8, 16), np.arange(128, dtype=np.uint32)),
                              (module + ".scales", "BF16", (8, 2), grid), (module + ".biases", "BF16", (8, 2), grid))
    shard = _mlx_build(tmp_path / "vision", [])
    glimmer.write_safetensors(shard, [weight, scales])
    with pytest.raises(ValueError, match=f"vision build: {module} has no biases.*download"):
        glimmer.graft_vision(tmp_path / "language", tmp_path / "vision", tmp_path / "out")
    glimmer.write_safetensors(shard, [weight, scales, biases])
    glimmer.graft_vision(tmp_path / "language", tmp_path / "vision", tmp_path / "out")
    assert set(glimmer.Checkpoint(tmp_path / "out").tensors) == {row[0] for row in (weight, scales, biases)}


def test_shards_merged_into_one_file_need_no_other(tmp_path):
    shard = _glimmer_release(tmp_path / "src")
    names = glimmer.Checkpoint(tmp_path / "src").tensors
    shard.rename(tmp_path / "src" / "model.safetensors")
    (tmp_path / "src" / "model.safetensors.index.json").write_text(json.dumps(
        {"weight_map": {name: f"model-0000{i % 2 + 1}-of-00002.safetensors" for i, name in enumerate(names)}}))
    glimmer.import_checkpoint(tmp_path / "src", tmp_path / "out", workers=1)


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
