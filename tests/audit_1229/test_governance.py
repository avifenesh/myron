"""Audit 2026-12-29, area `governance`: marking, verifying, sealing, purging and cleaning data assets.

Every test runs the real functions on small files under tmp_path. Shards come from the real capture on a toy CPU
teacher, or from a writer that knows nothing about markers, like an external packer. rclone is a stand-in that keeps
its remotes in a directory, plus one round trip through the installed binary on a local remote.
"""

from __future__ import annotations

import errno
import filecmp
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from myron.backends.torch_cuda.runner import CudaEngineRunner
from myron.cli import main as cli_main
from myron.cli import train_causal_lm
from myron.contracts import data_governance as dg
from myron.contracts.library_bridge import build_sha256_manifest, sha256_file, verify_sha256_manifest
from myron.contracts.shard_format import pack_topk_logits, save_topk_shard
from myron.data import capture_topk_shards, load_offline_topk_batches

RECEIPT = "PURGED_EPHEMERAL_RECEIPT.json"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _names(root: Path) -> list[str]:
    return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())


def _marker(root: Path) -> dict:
    return json.loads((root / dg.EPHEMERAL_DISTILL_MARKER).read_text(encoding="utf-8"))


def _hashes(root: Path) -> dict[str, str]:
    return {n: sha256_file(root / n) for n in _names(root)}


def _packed_shards(
    root: Path, first_token: int = 1, batches: int = 1, logprob: float = -1.5, written: list[int] | None = None
) -> None:
    """Shards from an external packer: no hashes in the manifest, and no marker written or refreshed.

    `written` stops it after these batches. The manifest comes last, so it is not there yet or still the old one.
    """
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for i in range(batches) if written is None else written:
        ids = np.arange(first_token + i, first_token + i + 5, dtype=np.int32)
        shard = pack_topk_logits(
            ids[:-1],
            np.asarray([0, 1, 1, 1], dtype=np.uint8),
            np.tile(np.arange(4, dtype=np.int32), (4, 1)),
            np.full((4, 4), logprob, dtype=np.float32),
        )
        save_topk_shard(shard, root / f"batch_{i:04d}.safetensors")
        np.savez_compressed(
            root / f"batch_{i:04d}_meta.npz", input_ids=ids[None], labels=ids[None], is_replay=np.asarray([False])
        )
        records.append(
            {"file": f"batch_{i:04d}.safetensors", "meta_file": f"batch_{i:04d}_meta.npz", "batch_size": 1, "seq_len": 5}
        )
    if written is not None:
        return
    doc = {"num_batches": batches, "num_examples": batches, "top_k": 4, "vocab_size": 32, "batches": records}
    (root / "shard_manifest.json").write_text(json.dumps(doc), encoding="utf-8")


def _library_export(version_dir: Path) -> None:
    """The training library's layout: a registry entry around a manifest whose paths are relative to data/."""
    data = version_dir / "data"
    files = [{"path": n, "bytes": (data / n).stat().st_size, "sha256": sha256_file(data / n)} for n in _names(data)]
    man = {"asset": "lib", "n_files": len(files), "total_bytes": sum(f["bytes"] for f in files), "files": files}
    raw = (json.dumps(man, indent=1, ensure_ascii=False) + "\n").encode()
    entry = {
        "id": "lib",
        "kind": "datasets",
        "held_out": False,
        "never_train": False,
        "drive_tag": "TRAINABLE",
        "manifest": {k: man[k] for k in ("n_files", "total_bytes")} | {"sha256": hashlib.sha256(raw).hexdigest()},
    }
    (version_dir / "MANIFEST.json").write_text(json.dumps({"registry_entry": entry, "manifest": man}), encoding="utf-8")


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


def _out_of_memory(teacher: nn.Module, at: int) -> nn.Module:
    """The teacher fails in its forward number `at`. On disk this is also what a capture leaves while that batch runs."""
    calls = []

    def fail(*_):
        calls.append(1)
        if len(calls) == at:
            raise RuntimeError("out of memory")

    teacher.model.register_forward_hook(fail)
    return teacher


class _CharTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [4 + ord(c) % 120 for c in text]


def _capture(shard_dir: Path, prompts: list[str], teacher: nn.Module | None = None, **kwargs) -> None:
    rows = [{"id": p, "prompt": p, "response": "<think>x</think>2"} for p in prompts]
    capture_topk_shards(
        teacher or _TinyLM(), _CharTokenizer(), rows, shard_dir,
        top_k=8, batch_size=1, max_length=64, dtype=torch.float32, device="cpu", **kwargs,
    )


def _train_kd(shard_dir: Path, out_dir: Path, **kwargs) -> Path:
    receipt, peft_dir = train_causal_lm(
        _TinyLM(), out_dir=out_dir, mode="topk_kd", shard_dir=shard_dir, tokenizer=_CharTokenizer(),
        lora_r=2, total_steps=2, grad_accum=1, dtype=torch.float32, gradient_checkpointing=False, **kwargs,
    )
    assert receipt.completed_steps == 2 and peft_dir is not None
    return peft_dir


class _Rclone:
    """rclone on remotes kept under a directory. `exits` forces the exit code of a verb, as a failing API call would."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.exits: dict[str, int] = {}
        self.verbs: list[str] = []
        self._run = subprocess.run

    def _loc(self, spec: str) -> Path:
        return self.root / spec.removeprefix("fake:") if spec.startswith("fake:") else Path(spec)

    def __call__(self, cmd, **kwargs):
        if cmd[0] != "rclone":
            return self._run(cmd, **kwargs)
        verb, args = cmd[1], [self._loc(a) for a in cmd[2:] if not a.startswith("--")]
        self.verbs.append(verb)
        code, out = self.exits.get(verb, 0), ""
        if code:
            return subprocess.CompletedProcess(cmd, code, "", f"injected {verb} failure")
        src = args[0]
        if verb == "lsf":
            code = 0 if src.is_dir() else 3  # rclone: 3 is "directory not found"
            out = "\n".join(_names(src)) if src.is_dir() else ""
        elif verb == "copyto":
            shutil.copy2(src, args[1])
        elif verb in ("copy", "sync"):
            if verb == "sync":
                shutil.rmtree(args[1], ignore_errors=True)
            shutil.copytree(src, args[1], dirs_exist_ok=True)
        elif verb == "check":
            here, there = _names(src), _names(args[1])
            code = int(
                any(n not in there or not filecmp.cmp(src / n, args[1] / n, shallow=False) for n in here)
                or ("--one-way" not in cmd and here != there)
            )
        return subprocess.CompletedProcess(cmd, code, out, "")


@pytest.fixture
def rclone(tmp_path, monkeypatch):
    fake = _Rclone(tmp_path / "remotes")
    monkeypatch.setattr(dg.subprocess, "run", fake)
    return fake


# Works on a fresh copy of the asset per step and ends the process just before the asset's n-th change on disk.
_KILL_AT_EVERY_STEP = """
import os, shutil, sys
from pathlib import Path
from myron.contracts import data_governance as dg

work = Path(sys.argv[1])
for step in range(100):
    root = work / f"killed{step}" / "ds"
    shutil.copytree(work / "ds", root)
    pid = os.fork()
    if not pid:
        left = [step]

        def before_change(event, args):
            if event == "open":
                changes = args[1:] and (set(str(args[1])) & set("wax+") or (args[2] or 0) & (os.O_WRONLY | os.O_RDWR))
                paths = args[:1]
            else:
                changes, paths = event in ("os.rename", "os.remove", "os.rmdir", "subprocess.Popen"), args[:2]
            if changes and str(root) in str(paths):
                if not left[0]:
                    os._exit(9)
                left[0] -= 1

        sys.addaudithook(before_change)
        if sys.argv[2] == "seal":
            dg.seal_asset(root, remote_root=str(root.parent / "archive"), purge_local_payload=True)
        elif sys.argv[2] == "restore":
            dg.restore_sealed_asset(root)
        else:
            dg.clean_workspace_storage([root], dry_run=False)
        os._exit(0)
    if not os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1]):
        print(step)
        break
"""


def _kill_at_every_step(work: Path, action: str) -> list[Path]:
    """Run `action` on copies of work/ds, each killed one change later than the one before. The last one finishes."""
    if not hasattr(os, "fork"):
        pytest.skip("needs fork")
    done = subprocess.run(
        [sys.executable, "-c", _KILL_AT_EVERY_STEP, str(work), action],
        env={**os.environ, "MYRON_SCRUMP_BIN": "off"}, capture_output=True, text=True, check=True,
    )
    return [work / f"killed{step}" / "ds" for step in range(int(done.stdout) + 1)]


# ---------------------------------------------------------------------------
# R1-1: a finished KD run wrote an EPHEMERAL-DISTILL marker into shards that nobody had declared temporary. They
# stopped verifying, later runs were refused and the next clean deleted them.
# ---------------------------------------------------------------------------


def test_R1_1_kd_runs_leave_a_permanent_shard_dataset_verified(tmp_path):
    shards = tmp_path / "shards"
    _capture(shards, ["add two", "add three"])
    assert cli_main(["data", "mark", str(shards), "--id", "kept", "--kind", "datasets"]) == 0
    before = _names(shards)
    for seed in (0, 1):
        _train_kd(shards, tmp_path / f"run{seed}", seed=seed)
        assert dg.verify_asset(shards).errors == []
    assert cli_main(["data", "clean", str(tmp_path), "--max-age-hours", "0", "--apply"]) == 0
    assert _names(shards) == before


@pytest.mark.parametrize("layout", ["library", "flat", "flat_over_captured_marker"])
def test_R1_1_every_seed_can_train_on_shards_inside_an_asset(tmp_path, layout):
    asset = tmp_path / "teacher_topk" / "v1"
    shards = asset / "data"
    if layout == "flat_over_captured_marker":
        _capture(shards, ["add two"])
        assert (shards / dg.EPHEMERAL_DISTILL_MARKER).is_file()
    else:
        _packed_shards(shards)
    if layout == "library":
        _library_export(asset)
    else:
        dg.mark_asset(asset, asset_id="lib", kind="datasets")
    before = _names(asset)
    for seed in range(2):
        dg.assert_trainable_input(shards)
        dg.mark_distill_consumed(shards, run_id=f"seed{seed}")
        assert verify_sha256_manifest(asset) == (True, [])
    receipt = dg.clean_workspace_storage([tmp_path], max_unconsumed_distill_age_hours=0, dry_run=False)
    assert receipt.cleaned == [] and _names(asset) == before


def test_R1_1_undeclared_shards_are_not_marked_by_a_run(tmp_path):
    shards = tmp_path / "shards"
    _packed_shards(shards)
    before = _names(shards)
    assert dg.mark_distill_consumed(shards, run_id="run1") == {}
    receipt = dg.clean_workspace_storage([tmp_path], max_unconsumed_distill_age_hours=0, dry_run=False)
    assert receipt.cleaned == [] and _names(shards) == before
    with pytest.raises(ValueError, match="neither marked"):
        dg.mark_distill_consumed(tmp_path, run_id="run1")


def test_R1_1_marker_left_by_the_defect_does_not_condemn_a_permanent_dataset(tmp_path):
    shards = tmp_path / "shards"
    _packed_shards(shards)
    dg.mark_asset(shards, asset_id="kept", kind="datasets")
    stray = {"marker": "EPHEMERAL-DISTILL", "consumed_by_runs": [{"run_id": "run0"}]}
    (shards / dg.EPHEMERAL_DISTILL_MARKER).write_text(json.dumps(stray), encoding="utf-8")
    receipt = dg.clean_workspace_storage([tmp_path], max_unconsumed_distill_age_hours=0, dry_run=False)
    assert receipt.cleaned == [] and receipt.protected_skipped == [str(shards)]
    dg.mark_asset(shards, asset_id="kept", kind="datasets")
    assert dg.verify_asset(shards).errors == []


_DEFECT_MARKER = {  # what a finished run used to write into shards that nobody had marked
    "marker": "EPHEMERAL-DISTILL", "id": "shards", "kind": "datasets", "version": "v1",
    "created_at_utc": "2026-12-20T00:00:00Z", "teacher_model": "", "source_dataset_sha256": "",
    "auto_purge_after_use": True, "consumed_by_runs": [{"run_id": "run0", "consumed_at_utc": "2026-12-20T00:00:00Z"}],
}


@pytest.mark.parametrize(
    ("layout", "reason", "marking_helps"),
    [
        ("undeclared", "has no EPHEMERAL-DISTILL.txt", True),
        ("permanent", "records the lifecycle 'trainable_dataset'", True),
        ("marked_by_the_defect", "written by a run of an older version", True),
        ("library", "teacher/MANIFEST.json' lists these files", False),
        ("inside_an_ephemeral_asset", "teacher/MANIFEST.json' lists these files", False),
        ("below_a_malformed_manifest", "teacher/MANIFEST.json' cannot be read", False),
    ],
)
def test_R1_1_clean_used_shards_refuses_and_names_the_reason(tmp_path, layout, reason, marking_helps):
    asset = tmp_path / "teacher"
    shards = asset / "data"
    _packed_shards(shards)
    if layout == "permanent":
        dg.mark_asset(shards, asset_id="kept", kind="datasets")
    elif layout == "marked_by_the_defect":
        (shards / dg.EPHEMERAL_DISTILL_MARKER).write_text(json.dumps(_DEFECT_MARKER), encoding="utf-8")
    elif layout == "library":
        _library_export(asset)
    elif layout == "inside_an_ephemeral_asset":
        dg.mark_asset(asset, asset_id="camp", kind="datasets", ephemeral_distill=True)
    elif layout == "below_a_malformed_manifest":
        dg.mark_asset(shards, asset_id="s", kind="datasets", ephemeral_distill=True)
        (asset / "MANIFEST.json").write_text(json.dumps({"files": ["index.js"]}), encoding="utf-8")
    before = _hashes(asset)
    with pytest.raises(ValueError, match="clean_used_shards cannot purge") as refusal:
        _train_kd(shards, tmp_path / "run", clean_used_shards=True)
    assert reason in str(refusal.value)
    assert ("myron data mark" in str(refusal.value)) == marking_helps
    assert _hashes(asset) == before and not (tmp_path / "run").exists()
    if marking_helps:
        assert cli_main(["data", "mark", str(shards), "--id", "s", "--kind", "datasets", "--ephemeral-distill"]) == 0
        _train_kd(shards, tmp_path / "run", clean_used_shards=True)
        assert _names(shards) == sorted([dg.EPHEMERAL_DISTILL_MARKER, RECEIPT])


def test_R1_1_marker_the_defect_wrote_into_undeclared_shards_does_not_condemn_them(tmp_path):
    shards = tmp_path / "shards"
    _packed_shards(shards)
    (shards / dg.EPHEMERAL_DISTILL_MARKER).write_text(json.dumps(_DEFECT_MARKER), encoding="utf-8")
    before = _hashes(shards)
    _train_kd(shards, tmp_path / "run1")
    receipt = dg.clean_workspace_storage([tmp_path], max_unconsumed_distill_age_hours=0, dry_run=False)
    assert receipt.cleaned == [] and receipt.protected_skipped == [str(shards)]
    assert _hashes(shards) == before


def test_R1_1_a_manifest_that_is_not_ours_does_not_claim_the_shards_below_it(tmp_path):
    shards = tmp_path / "app" / "topk"
    _packed_shards(shards)
    dg.mark_asset(shards, asset_id="s", kind="datasets", ephemeral_distill=True)
    (tmp_path / "app" / "MANIFEST.json").write_text(json.dumps({"name": "web app", "icons": []}), encoding="utf-8")
    _train_kd(shards, tmp_path / "run1")
    assert [r["run_id"] for r in _marker(shards)["consumed_by_runs"]] == ["run1"]
    receipt = dg.clean_workspace_storage([tmp_path], dry_run=False)
    assert [c.path for c in receipt.cleaned] == [str(shards)]


# ---------------------------------------------------------------------------
# R1-6: the ephemeral purge deleted the whole tree below the marker, held-out assets and run directories included.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("consumed", [True, False], ids=["consumed", "expired"])
def test_R1_6_purge_leaves_a_held_out_asset_below_the_marker(tmp_path, consumed):
    shards = tmp_path / "shards"
    _capture(shards, ["add two"])
    if consumed:
        dg.mark_distill_consumed(shards, run_id="run1")
    held = shards / "heldout_probe"
    _jsonl(held / "eval.jsonl", [{"id": "e1", "prompt": "q", "response": "a"}])
    dg.mark_asset(held, asset_id="probe", kind="evals")
    age = None if consumed else 0
    receipt = dg.clean_workspace_storage([tmp_path], max_unconsumed_distill_age_hours=age, dry_run=False)
    assert dg.verify_asset(held).errors == []
    assert receipt.protected_skipped == [str(held)]
    assert {p.name for p in shards.iterdir()} == {dg.EPHEMERAL_DISTILL_MARKER, RECEIPT, "heldout_probe"}


@pytest.mark.parametrize("marked", [False, True], ids=["captured", "captured_and_marked"])
def test_R1_6_clean_used_shards_keeps_a_run_inside_the_shard_directory(tmp_path, marked):
    shards = tmp_path / "exp"
    _capture(shards, ["add two", "add three"])
    if marked:
        dg.mark_asset(shards, asset_id="exp", kind="datasets", ephemeral_distill=True)
    peft_dir = _train_kd(shards, shards / "student_run", clean_used_shards=True)
    assert (peft_dir / "adapter_model.safetensors").is_file()
    assert (shards / "student_run" / "stage_receipt.json").is_file()
    assert {p.name for p in shards.iterdir()} == {dg.EPHEMERAL_DISTILL_MARKER, RECEIPT, "student_run"}


def test_R1_6_purge_of_marked_traces_takes_only_what_was_marked(tmp_path):
    traces = tmp_path / "traces"
    _jsonl(traces / "data" / "part" / "train.jsonl", [{"id": "1", "prompt": "q", "response": "<think>t</think>a"}])
    dg.mark_asset(traces, asset_id="traces", kind="datasets", ephemeral_distill=True)
    (traces / "run").mkdir()
    (traces / "run" / "adapter.safetensors").write_bytes(b"weights")
    _jsonl(traces / "data" / "probe" / "eval.jsonl", [{"id": "e1"}])
    (traces / "data" / "probe" / dg.NEVER_TRAIN_MARKER).write_text("held out\n", encoding="utf-8")
    dg.mark_distill_consumed(traces, run_id="run1")
    receipt = dg.clean_workspace_storage([tmp_path], dry_run=False)
    assert [c.reason for c in receipt.cleaned] == ["consumed_ephemeral_distillation"]
    assert _names(traces) == sorted(
        [
            dg.EPHEMERAL_DISTILL_MARKER, RECEIPT, "run/adapter.safetensors",
            "data/probe/eval.jsonl", f"data/probe/{dg.NEVER_TRAIN_MARKER}",
        ]
    )
    assert not (traces / "data" / "part").exists()
    again = dg.clean_workspace_storage([tmp_path], dry_run=False)  # the run is still there, and nobody will purge it
    assert again.cleaned == [] and str(traces) in again.protected_skipped


def test_R1_6_files_that_no_manifest_accounts_for_are_reported_not_deleted(tmp_path):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    (scratch / "notes.txt").write_text("not a shard\n", encoding="utf-8")
    marker = {"marker": "EPHEMERAL-DISTILL", "consumed_by_runs": [{"run_id": "run1"}]}
    (scratch / dg.EPHEMERAL_DISTILL_MARKER).write_text(json.dumps(marker), encoding="utf-8")
    receipt = dg.clean_workspace_storage([tmp_path], max_unconsumed_distill_age_hours=0, dry_run=False)
    assert receipt.cleaned == [] and receipt.protected_skipped == [str(scratch)]
    assert (scratch / "notes.txt").is_file()


@pytest.mark.parametrize("damage", ["unreadable", "malformed"])
def test_R1_6_shards_with_a_manifest_that_cannot_be_read_are_left_and_reported(tmp_path, damage):
    if damage == "unreadable" and os.geteuid() == 0:
        pytest.skip("root reads every file")
    for name in ("damaged", "intact"):
        _capture(tmp_path / name, ["add two"])
        dg.mark_distill_consumed(tmp_path / name, run_id="run1")
    manifest = tmp_path / "damaged" / "shard_manifest.json"
    before = _names(manifest.parent)
    if damage == "unreadable":
        manifest.chmod(0)
    else:
        manifest.write_text("{", encoding="utf-8")
    receipt = dg.clean_workspace_storage([tmp_path], dry_run=False)
    assert [c.path for c in receipt.cleaned] == [str(tmp_path / "intact")]
    assert receipt.protected_skipped == [str(manifest.parent)] and _names(manifest.parent) == before


def test_R1_6_checkpoint_pruning_leaves_a_step_directory_that_holds_an_asset(tmp_path):
    run = tmp_path / "run"
    for name in ("best", "step_0010", "step_0020"):
        (run / name).mkdir(parents=True)
        (run / name / "weights.pt").write_bytes(b"weights")
    _jsonl(run / "step_0020" / "probe" / "eval.jsonl", [{"id": "e1", "prompt": "q", "response": "a"}])
    dg.mark_asset(run / "step_0020" / "probe", asset_id="probe", kind="evals")
    receipt = dg.clean_workspace_storage([tmp_path], clean_intermediate_checkpoints=True, dry_run=False)
    assert [c.path for c in receipt.cleaned] == [str(run / "step_0010")]
    assert str(run / "step_0020") in receipt.protected_skipped
    assert dg.verify_asset(run / "step_0020" / "probe").errors == []


@pytest.mark.parametrize("owner", ["run", "version_above", "library_version_above"])
def test_R1_6_checkpoint_pruning_leaves_step_directories_that_an_asset_lists(tmp_path, owner):
    version = tmp_path / "student" / "v1"
    run = version if owner == "run" else version / "data" / "seed0"
    for name in ("best", "step_0010"):
        (run / name).mkdir(parents=True)
        (run / name / "weights.pt").write_bytes(b"weights")
    if owner == "library_version_above":
        _library_export(version)
    else:
        dg.mark_asset(version, asset_id="student", kind="checkpoints")
    other = tmp_path / "other"
    shutil.copytree(run / "best", other / "best")
    shutil.copytree(run / "best", other / "step_0010")
    receipt = dg.clean_workspace_storage([tmp_path], clean_intermediate_checkpoints=True, dry_run=False)
    assert [c.path for c in receipt.cleaned] == [str(other / "step_0010")]
    assert receipt.protected_skipped == [str(run / "step_0010")]
    assert verify_sha256_manifest(version) == (True, [])


# ---------------------------------------------------------------------------
# R1-2: consumption was a property of the directory, so shards captured into a used one counted as used and the next
# clean deleted them unread.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("purged", [True, False], ids=["after_a_purge", "over_consumed_shards"])
def test_R1_2_recaptured_shards_start_unused(tmp_path, purged):
    shards = tmp_path / "shards"
    _capture(shards, ["add two"])
    dg.mark_distill_consumed(shards, run_id="run1")
    if purged:
        receipt = dg.clean_workspace_storage([tmp_path], dry_run=False)
        assert [c.reason for c in receipt.cleaned] == ["consumed_ephemeral_distillation"]
        assert _marker(shards)["consumed_by_runs"] == []
        purge = json.loads((shards / RECEIPT).read_text(encoding="utf-8"))
        assert [r["run_id"] for r in purge["consumed_by_runs"]] == ["run1"]
    _capture(shards, ["add three"])
    assert _marker(shards)["consumed_by_runs"] == [] and not (shards / RECEIPT).exists()
    assert len(load_offline_topk_batches(shards)) == 1
    receipt = dg.clean_workspace_storage([tmp_path], dry_run=True)
    assert receipt.cleaned == [] and receipt.protected_skipped == [str(shards)]


@pytest.mark.parametrize("first_clean", [1, 2], ids=["before_the_first_batch", "after_the_first_batch"])
def test_R1_2_clean_during_a_recapture_keeps_every_new_batch(tmp_path, first_clean):
    shards = tmp_path / "shards"
    prompts = ["add two", "add three", "add four"]
    _capture(shards, prompts)
    dg.mark_distill_consumed(shards, run_id="run1")
    teacher, purges = _TinyLM(), []

    def clean(*_):
        purges.append(len(purges) + 1 >= first_clean and dg.clean_workspace_storage([tmp_path], dry_run=False).cleaned != [])

    teacher.model.register_forward_hook(clean)
    _capture(shards, prompts, teacher=teacher)
    # Until the first new batch is written, the directory still holds the used shards of the old capture.
    assert purges == [first_clean == 1, False, False]
    assert len(load_offline_topk_batches(shards)) == 3


@pytest.mark.parametrize("progress", ["same_names", "older_mtimes", "another_batch", "manifest_removed"])
def test_R1_2_clean_leaves_a_packer_that_is_still_writing_alone(tmp_path, progress):
    shards = tmp_path / "shards"
    _packed_shards(shards, batches=3)
    dg.mark_asset(shards, asset_id="s", kind="datasets", ephemeral_distill=True)
    dg.mark_distill_consumed(shards, run_id="run1")
    assert len(dg.clean_workspace_storage([tmp_path], dry_run=True).cleaned) == 1
    old = {p.name: p.stat() for p in shards.iterdir()}
    if progress == "manifest_removed":
        (shards / "shard_manifest.json").unlink()
    new = [3] if progress == "another_batch" else [0, 1]
    _packed_shards(shards, logprob=-2.5, written=new)  # the same rows from another teacher give files of the same size
    for i in new:
        name = f"batch_{i:04d}.safetensors"
        if progress != "another_batch":
            assert (shards / name).stat().st_size == old[name].st_size
        if progress == "older_mtimes":  # rsync -a from the machine that captured them
            os.utime(shards / name, ns=(old[name].st_mtime_ns, old[name].st_mtime_ns))
    before = _hashes(shards)
    receipt = dg.clean_workspace_storage([tmp_path], dry_run=False)
    assert receipt.cleaned == [] and receipt.protected_skipped == [str(shards)]
    assert _hashes(shards) == before


@pytest.mark.parametrize("cleaner", ["the_run", "another_session"])
@pytest.mark.parametrize("writer", ["capture", "capture_same_teacher", "packer"])
def test_R1_2_a_run_that_ends_during_a_recapture_leaves_the_new_batches(tmp_path, monkeypatch, recwarn, writer, cleaner):
    shards = tmp_path / "shards"
    prompts, teacher = ["add two", "add three", "add four"], _TinyLM()
    if writer == "packer":
        _packed_shards(shards, batches=3)
    else:
        _capture(shards, prompts, teacher=teacher)
    dg.mark_asset(shards, asset_id="s", kind="datasets", ephemeral_distill=True)
    train, new = CudaEngineRunner.run, {}

    def train_while_two_of_three_batches_are_replaced(self, recipe):  # the old ones are in memory by now
        if writer == "packer":
            _packed_shards(shards, logprob=-2.5, written=[0, 1])
        else:
            with pytest.raises(RuntimeError, match="out of memory"):
                _capture(shards, prompts, teacher=_out_of_memory(teacher if "same" in writer else _TinyLM(), at=3))
        new.update({n: h for n, h in _hashes(shards).items() if n.startswith(("batch_0000", "batch_0001"))})
        return train(self, recipe)

    monkeypatch.setattr(CudaEngineRunner, "run", train_while_two_of_three_batches_are_replaced)
    _train_kd(shards, tmp_path / "run", clean_used_shards=cleaner == "the_run")
    dg.clean_workspace_storage([tmp_path], dry_run=False)
    assert len(new) == 4 and new.items() <= _hashes(shards).items()
    said = [str(w.message) for w in recwarn if "changed after this run loaded them" in str(w.message)]
    assert len(said) == (cleaner == "the_run")


@pytest.mark.parametrize("ephemeral", [False, True], ids=["permanent", "ephemeral"])
def test_R1_2_capture_that_fails_before_its_first_batch_changes_nothing(tmp_path, ephemeral):
    shards = tmp_path / "shards"
    _packed_shards(shards, batches=2)
    dg.mark_asset(shards, asset_id="kept", kind="datasets", ephemeral_distill=ephemeral)
    (shards / RECEIPT).write_text("{}", encoding="utf-8")
    dg.mark_asset(shards, asset_id="kept", kind="datasets", ephemeral_distill=ephemeral)
    before = _hashes(shards)
    with pytest.raises(RuntimeError, match="out of memory"):
        _capture(shards, ["add nine"], teacher=_out_of_memory(_TinyLM(), at=1))
    assert _hashes(shards) == before
    dg.assert_trainable_input(shards)


def test_R1_2_a_capture_cut_short_does_not_pass_for_the_one_it_was_replacing(tmp_path):
    shards = tmp_path / "shards"
    prompts = ["add nine", "add ten"]
    _capture(shards, prompts)
    manifest = json.loads((shards / "shard_manifest.json").read_text(encoding="utf-8"))
    del manifest["sha256_stamped"]  # as an external packer writes it, so no hash tells the two teachers apart
    manifest["batches"] = [{k: v for k, v in b.items() if "sha256" not in k} for b in manifest["batches"]]
    (shards / "shard_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(RuntimeError, match="out of memory"):
        _capture(shards, prompts, teacher=_out_of_memory(_TinyLM(), at=2))
    with pytest.raises(FileNotFoundError, match="shard_manifest.json"):
        load_offline_topk_batches(shards)


def test_R1_2_records_follow_the_shards_through_a_remark_and_a_refill(tmp_path):
    shards = tmp_path / "shards"
    _packed_shards(shards)
    dg.mark_asset(shards, asset_id="gen1", kind="datasets", ephemeral_distill=True)
    dg.mark_distill_consumed(shards, run_id="run1")
    dg.mark_asset(shards, asset_id="gen1", kind="datasets", ephemeral_distill=True, languages=["en"])
    assert [r["run_id"] for r in _marker(shards)["consumed_by_runs"]] == ["run1"]
    assert len(dg.clean_workspace_storage([tmp_path], dry_run=True).cleaned) == 1

    _packed_shards(shards, first_token=9)  # an external packer refills the directory and leaves the marker alone
    assert dg.clean_workspace_storage([tmp_path], dry_run=True).cleaned == []
    dg.mark_asset(shards, asset_id="gen2", kind="datasets", ephemeral_distill=True, teacher_model="teacher-B")
    assert _marker(shards)["consumed_by_runs"] == []
    assert dg.verify_asset(shards).errors == []
    receipt = dg.clean_workspace_storage([tmp_path], dry_run=False)
    assert receipt.cleaned == [] and receipt.protected_skipped == [str(shards)]


def test_R1_2_age_counts_from_the_newest_shard(tmp_path):
    shards = tmp_path / "shards"
    _packed_shards(shards)
    dg.mark_asset(shards, asset_id="gen1", kind="datasets", ephemeral_distill=True)
    week_ago = time.time() - 7 * 86400
    os.utime(shards / dg.EPHEMERAL_DISTILL_MARKER, (week_ago, week_ago))
    assert dg.clean_workspace_storage([tmp_path], max_unconsumed_distill_age_hours=24, dry_run=True).cleaned == []
    for path in shards.iterdir():
        os.utime(path, (week_ago, week_ago))
    old = dg.clean_workspace_storage([tmp_path], max_unconsumed_distill_age_hours=24, dry_run=True)
    assert [c.reason for c in old.cleaned] == ["expired_ephemeral_distillation_168.0h"]


def test_R1_2_capture_that_is_not_ephemeral_drops_an_older_marker(tmp_path):
    shards = tmp_path / "shards"
    _capture(shards, ["add two"])
    dg.mark_distill_consumed(shards, run_id="run1")
    _capture(shards, ["add three"], mark_ephemeral=False)
    receipt = dg.clean_workspace_storage([tmp_path], max_unconsumed_distill_age_hours=0, dry_run=False)
    assert receipt.cleaned == [] and len(load_offline_topk_batches(shards)) == 1


def test_R1_2_batches_of_an_interrupted_capture_can_expire(tmp_path):
    shards = tmp_path / "shards"
    with pytest.raises(RuntimeError, match="out of memory"):
        _capture(shards, ["add two", "add three"], teacher=_out_of_memory(_TinyLM(), at=2))
    assert (shards / "batch_0000.safetensors").is_file() and not (shards / "shard_manifest.json").exists()
    receipt = dg.clean_workspace_storage([tmp_path], max_unconsumed_distill_age_hours=0, dry_run=False)
    assert len(receipt.cleaned) == 1
    assert _names(shards) == sorted([dg.EPHEMERAL_DISTILL_MARKER, RECEIPT])


def test_R1_2_a_run_consumes_the_shards_it_read_not_the_ones_it_finds_at_the_end(tmp_path, monkeypatch):
    shards = tmp_path / "shards"
    _capture(shards, ["add two"])
    train = CudaEngineRunner.run

    def recapture_then_train(self, recipe):
        _capture(shards, ["add three"])  # the batches of the first capture are in memory by now
        return train(self, recipe)

    monkeypatch.setattr(CudaEngineRunner, "run", recapture_then_train)
    with pytest.warns(UserWarning, match="changed after this run loaded them"):
        _train_kd(shards, tmp_path / "run", clean_used_shards=True)
    assert _marker(shards)["consumed_by_runs"] == [] and len(load_offline_topk_batches(shards)) == 1
    receipt = dg.clean_workspace_storage([tmp_path], dry_run=False)
    assert receipt.cleaned == [] and receipt.protected_skipped == [str(shards)]


def test_R1_2_cov_next_clean_finishes_a_killed_purge(tmp_path):
    shards = tmp_path / "ds"
    _packed_shards(shards, batches=2)
    (shards / "DONE.json").write_text("{}", encoding="utf-8")
    dg.mark_asset(shards, asset_id="s", kind="datasets", ephemeral_distill=True)
    dg.mark_distill_consumed(shards, run_id="run1")
    killed = _kill_at_every_step(tmp_path, "clean")
    assert len(killed) > 8  # four shard files, a sidecar and three manifests
    for root in killed:
        dg.clean_workspace_storage([root], dry_run=False)
        assert set(_names(root)) <= {dg.EPHEMERAL_DISTILL_MARKER, RECEIPT}


def test_R1_2_shards_that_arrive_between_the_scan_and_the_purge_survive(tmp_path, monkeypatch):
    dirs = [tmp_path / "a", tmp_path / "b"]
    for shards in dirs:
        _capture(shards, ["add two"])
        dg.mark_distill_consumed(shards, run_id="run1")
    real, recaptured = Path.unlink, []

    def unlink(self, missing_ok=False):
        if self.parent in dirs and not recaptured:  # both were found consumed, and the first one is being purged
            recaptured.append(dirs[1 - dirs.index(self.parent)])
            _capture(recaptured[0], ["add three"])
        real(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", unlink)
    receipt = dg.clean_workspace_storage([tmp_path], dry_run=False)
    assert [c.path for c in receipt.cleaned] == [str(d) for d in dirs if d not in recaptured]
    assert receipt.protected_skipped == [str(recaptured[0])]
    assert len(load_offline_topk_batches(recaptured[0])) == 1


def test_R1_2_a_run_that_did_not_load_the_shards_does_not_consume_them(tmp_path):
    shards = tmp_path / "shards"
    _capture(shards, ["add two"])
    with pytest.warns(UserWarning, match="mode='sft' does not read shards"):
        train_causal_lm(
            _TinyLM(), out_dir=tmp_path / "run", mode="sft", train_jsonl=[{"prompt": "add two", "response": "4"}],
            shard_dir=shards, clean_used_shards=True, tokenizer=_CharTokenizer(), lora_r=2, total_steps=1, batch_size=1,
            grad_accum=1, dtype=torch.float32, gradient_checkpointing=False,
        )
    assert _marker(shards)["consumed_by_runs"] == [] and len(load_offline_topk_batches(shards)) == 1


def test_R1_2_a_run_can_consume_shards_whose_marker_is_a_plain_note(tmp_path):
    shards = tmp_path / "shards"
    _packed_shards(shards)
    (shards / dg.EPHEMERAL_DISTILL_MARKER).write_text("temporary shards\n", encoding="utf-8")
    _train_kd(shards, tmp_path / "run1")
    assert [r["run_id"] for r in _marker(shards)["consumed_by_runs"]] == ["run1"]
    assert [c.path for c in dg.clean_workspace_storage([tmp_path], dry_run=False).cleaned] == [str(shards)]


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every file")
def test_R1_2_a_marker_that_cannot_be_read_does_not_end_the_clean(tmp_path):
    locked, used = tmp_path / "locked", tmp_path / "used"
    for shards in (locked, used):
        _capture(shards, ["1+1"])
        dg.mark_distill_consumed(shards, run_id="r")
    marker = locked / dg.EPHEMERAL_DISTILL_MARKER
    marker.chmod(0)
    try:
        receipt = dg.clean_workspace_storage([tmp_path], dry_run=False)
    finally:
        marker.chmod(0o644)
    assert [Path(c.path).name for c in receipt.cleaned] == ["used"]
    assert [Path(p).name for p in receipt.protected_skipped] == ["locked"]
    assert (locked / "batch_0000.safetensors").is_file()


def test_R1_2_cov_documented_flow_still_purges_used_shards(tmp_path):
    shards = tmp_path / "topk"
    _capture(shards, ["add two", "add three"])
    mark = ["data", "mark", str(shards), "--id", "topk", "--kind", "datasets", "--ephemeral-distill"]
    assert cli_main(mark) == 0
    _train_kd(shards, tmp_path / "student")
    assert dg.verify_asset(shards).errors == []
    assert cli_main(["data", "clean", str(tmp_path), "--apply"]) == 0
    assert _names(shards) == sorted([dg.EPHEMERAL_DISTILL_MARKER, RECEIPT])
    assert (tmp_path / "student" / "stage_receipt.json").is_file()


# ---------------------------------------------------------------------------
# R1-3: the verifier called the cleaner's own purge receipt an unlisted file, so refilled shards could not be trained on.
# ---------------------------------------------------------------------------


def test_R1_3_refilled_shards_verify_beside_the_purge_receipt(tmp_path):
    shards = tmp_path / "shards"
    _packed_shards(shards)
    dg.mark_asset(shards, asset_id="gen1", kind="datasets", ephemeral_distill=True)
    dg.mark_distill_consumed(shards, run_id="run1")
    dg.clean_workspace_storage([tmp_path], dry_run=False)
    _packed_shards(shards, first_token=9)
    assert (shards / RECEIPT).is_file()
    assert len(load_offline_topk_batches(shards)) == 1
    dg.mark_asset(shards, asset_id="gen2", kind="datasets", ephemeral_distill=True)
    assert dg.verify_asset(shards).errors == []


def test_R1_3_verifier_accepts_every_file_the_stamper_leaves_unlisted(tmp_path):
    shards = tmp_path / "shards"
    _packed_shards(shards)
    for name in dg._GOVERNANCE_ROOT_MARKERS - {"shard_manifest.json"}:
        (shards / name).write_text("{}", encoding="utf-8")
    dg.stamp_topk_shard_hashes(shards)
    assert dg.verify_topk_shard_dir(shards) == (True, [])
    (shards / "batch_0007.safetensors").write_bytes(b"stray")
    assert dg.verify_topk_shard_dir(shards) == (
        False, ["Unlisted extra file in shard directory: batch_0007.safetensors"],
    )


# ---------------------------------------------------------------------------
# R1-4: seal --purge-local recorded where the payload had gone only after deleting it. A purge that stopped half way
# left a directory that could not be verified, trained on, restored or sealed again.
# ---------------------------------------------------------------------------


def _three_part_dataset(root: Path) -> dict[str, str]:
    for i in range(3):
        _jsonl(root / "data" / f"part{i}.jsonl", [{"id": str(i), "prompt": "q", "response": "a"}])
    dg.mark_asset(root, asset_id="ds", kind="datasets")
    return {n: sha256_file(root / n) for n in _names(root)}


def _assert_whole_or_restorable(root: Path, before: dict[str, str]) -> str:
    report = dg.verify_asset(root)
    if report.status == "verified":
        dg.assert_trainable_input(root)
    else:
        assert dg.restore_sealed_asset(root).errors == []
    assert {n: sha256_file(root / n) for n in _names(root)} == before
    return report.status


@pytest.mark.parametrize("deleted", [0, 1, 2])
@pytest.mark.parametrize("stop", [PermissionError("read-only"), KeyboardInterrupt()], ids=["error", "ctrl_c"])
def test_R1_4_stopped_purge_leaves_a_whole_asset_or_a_restorable_stub(tmp_path, monkeypatch, stop, deleted):
    ds = tmp_path / "ds"
    before = _three_part_dataset(ds)
    real, budget = Path.unlink, [deleted]

    def unlink(self, missing_ok=False):
        if self.suffix == ".jsonl":
            if not budget[0]:
                raise stop
            budget[0] -= 1
        real(self, missing_ok=missing_ok)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "unlink", unlink)
        with pytest.raises(type(stop)):
            dg.seal_asset(ds, remote_root=str(tmp_path / "archive"), purge_local_payload=True)
    assert _assert_whole_or_restorable(ds, before) == ("sealed_stub" if deleted else "verified")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["archive", "ds"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory permissions")
@pytest.mark.parametrize("extra", ["extra", "data/extra"])
def test_R1_4_read_only_payload_stays_whole_and_can_be_sealed_once_writable(tmp_path, extra):
    ds = tmp_path / "ds"
    _jsonl(ds / extra / "part3.jsonl", [{"id": "3", "prompt": "q", "response": "a"}])
    before = _three_part_dataset(ds)
    (ds / "data").chmod(0o555)
    try:
        with pytest.raises(PermissionError):
            dg.seal_asset(ds, remote_root=str(tmp_path / "archive"), purge_local_payload=True)
        assert _assert_whole_or_restorable(ds, before) == "verified"
    finally:
        for folder in list(tmp_path.rglob("data")):  # the archive took over the mode
            folder.chmod(0o755)
    receipt = dg.seal_asset(ds, remote_root=str(tmp_path / "archive"), purge_local_payload=True)
    stub = json.loads((ds / dg.SEALED_MARKER).read_text(encoding="utf-8"))
    assert receipt.purged_files == stub["purged_files"] == 4
    assert receipt.reclaimed_bytes == stub["reclaimed_bytes"] > 0
    assert _assert_whole_or_restorable(ds, before) == "sealed_stub"


def test_R1_4_payload_with_the_name_of_the_stub_archive_is_not_overwritten(tmp_path, monkeypatch):
    monkeypatch.setenv("MYRON_SCRUMP_BIN", "off")
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / dg.METADATA_STUB_ZST).write_bytes(b"part of the dataset")
    before = _three_part_dataset(ds)
    receipt = dg.seal_asset(ds, remote_root=str(tmp_path / "archive"), purge_local_payload=True)
    assert receipt.metadata_archive == dg.METADATA_STUB_GZ and receipt.purged_files == 4
    assert _assert_whole_or_restorable(ds, before) == "sealed_stub"


@pytest.mark.parametrize("name", ["data/late.jsonl", "data/part1.jsonl"], ids=["new_file", "changed_file"])
def test_R1_4_files_that_change_during_the_copy_are_not_purged(tmp_path, monkeypatch, name):
    ds = tmp_path / "ds"
    _three_part_dataset(ds)
    copytree = shutil.copytree

    def slow_copytree(src, dst, *args, **kwargs):
        copytree(src, dst, *args, **kwargs)
        if Path(src) == ds:
            _jsonl(ds / name, [{"id": "late", "prompt": "q", "response": "not in the archive"}])

    monkeypatch.setattr(dg.shutil, "copytree", slow_copytree)
    with pytest.raises(RuntimeError, match=f"changed while it was being sealed.*{name}"):
        dg.seal_asset(ds, remote_root=str(tmp_path / "archive"), purge_local_payload=True)
    assert "not in the archive" in (ds / name).read_text(encoding="utf-8")
    assert {f"data/part{i}.jsonl" for i in range(3)} <= set(_names(ds)) and not (ds / dg.SEALED_MARKER).exists()


def test_R1_4_kill_before_any_step_leaves_a_whole_asset_or_a_restorable_stub(tmp_path):
    before = _three_part_dataset(tmp_path / "ds")
    killed = _kill_at_every_step(tmp_path, "seal")
    assert len(killed) > 5  # three payload files, the archive and the marker change the asset
    seen = [_assert_whole_or_restorable(root, before) for root in killed]
    assert seen[0] == "verified" and seen[-1] == "sealed_stub"


@pytest.mark.parametrize("copied", [False, True], ids=["one_run", "copied_by_an_earlier_run"])
def test_a_local_archive_is_on_disk_before_the_payload_goes(tmp_path, monkeypatch, copied):
    ds, archive = tmp_path / "ds", tmp_path / "archive"
    before = _three_part_dataset(ds)
    payload = {(ds / "data" / f"part{i}.jsonl").stat().st_ino for i in range(3)}
    if copied:
        dg.seal_asset(ds, remote_root=str(archive), purge_local_payload=False)
    synced, order = set(), []
    fsync, unlink = os.fsync, os.unlink

    def record_fsync(fd):
        synced.add(os.fstat(fd).st_ino)
        fsync(fd)

    def record_unlink(path, *args, **kwargs):
        if os.lstat(path).st_ino in payload:
            order.append(set(synced))
        unlink(path, *args, **kwargs)

    monkeypatch.setattr(os, "fsync", record_fsync)
    monkeypatch.setattr(os, "unlink", record_unlink)
    dg.seal_asset(ds, remote_root=str(archive), purge_local_payload=True)
    [copy] = (p.parent for p in archive.rglob("MANIFEST.json"))
    above = [p for p in copy.parents if p.is_relative_to(tmp_path)]  # the first seal makes the archive and its directories
    needed = {p.stat().st_ino for p in (copy, *above, *copy.rglob("*"), ds, ds / dg.SEALED_MARKER) if p.exists()}
    needed.discard((ds / dg.SEALED_MARKER).stat().st_ino)  # it is written once more at the end, with the totals
    assert len(order) == 3 and all(needed <= seen for seen in order)
    monkeypatch.undo()
    assert _assert_whole_or_restorable(ds, before) == "sealed_stub"


@pytest.mark.skipif(os.geteuid() == 0, reason="root can list every directory")
def test_an_archive_in_a_directory_that_cannot_be_listed_is_on_disk_too(tmp_path, monkeypatch):
    ds, inbox, left = tmp_path / "ds", tmp_path / "inbox", []
    before = _three_part_dataset(ds)
    inbox.mkdir()
    inbox.chmod(0o333)
    try:
        monkeypatch.setattr(os, "sync", lambda: left.append(sorted(p.name for p in (ds / "data").iterdir())))
        dg.seal_asset(ds, remote_root=str(inbox / "archive"), purge_local_payload=True)
    finally:
        inbox.chmod(0o755)
    assert left == [[f"part{i}.jsonl" for i in range(3)]]
    assert _assert_whole_or_restorable(ds, before) == "sealed_stub"


@pytest.mark.skipif(sys.platform != "darwin", reason="elsewhere fsync empties the cache of the drive as well")
def test_a_local_archive_leaves_the_cache_of_the_drive_before_the_payload_goes(tmp_path, monkeypatch):
    import fcntl

    ds, steps = tmp_path / "ds", []
    _three_part_dataset(ds)
    payload = {(ds / "data" / f"part{i}.jsonl").stat().st_ino for i in range(3)}
    fsync, control, unlink = os.fsync, fcntl.fcntl, os.unlink
    monkeypatch.setattr(os, "fsync", lambda fd: steps.append("fsync") or fsync(fd))
    monkeypatch.setattr(fcntl, "fcntl", lambda fd, cmd, *arg: steps.append(cmd) or control(fd, cmd, *arg))
    monkeypatch.setattr(os, "unlink", lambda path, **kw: (steps.append("purge") if os.lstat(path).st_ino in payload else None) or unlink(path, **kw))
    dg.seal_asset(ds, remote_root=str(tmp_path / "archive"), purge_local_payload=True)
    before = steps[:steps.index("purge")]
    flushed = before.index(fcntl.F_FULLFSYNC)
    assert "fsync" in before[:flushed] and steps.count("purge") == 3


def test_an_archive_that_does_not_reach_the_disk_keeps_the_payload(tmp_path, monkeypatch):
    ds = tmp_path / "ds"
    before = _three_part_dataset(ds)

    def full(fd):
        raise OSError(28, "No space left on device")

    with monkeypatch.context() as patched:
        patched.setattr(os, "fsync", full)
        with pytest.raises(OSError, match="No space"):
            dg.seal_asset(ds, remote_root=str(tmp_path / "archive"), purge_local_payload=True)
    assert _assert_whole_or_restorable(ds, before) == "verified"


# ---------------------------------------------------------------------------
# Review of 30 December: a restore replaced the stub's directory, with everything that had come into it since the seal.
# ---------------------------------------------------------------------------


def _sealed_dataset(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    ds = tmp_path / "ds"
    before = _three_part_dataset(ds)
    dg.seal_asset(ds, remote_root=str(tmp_path / "archive"), purge_local_payload=True)
    return ds, before


@pytest.mark.parametrize("name", ["data/new_batch.jsonl", "notes.md", dg.NEVER_TRAIN_MARKER, "README.md"])
def test_restore_does_not_drop_what_came_into_the_stub(tmp_path, monkeypatch, name):
    ds, before = _sealed_dataset(tmp_path)
    stub = _names(ds)
    (ds / name).parent.mkdir(exist_ok=True)
    (ds / name).write_text("written after the seal\n", encoding="utf-8")
    copied = []
    copy2 = shutil.copy2
    monkeypatch.setattr(dg.shutil, "copy2", lambda *args, **kwargs: copied.append(args) or copy2(*args, **kwargs))
    with pytest.raises(ValueError, match=f"{name}.*move them out"):
        dg.restore_sealed_asset(ds)
    assert (ds / name).read_text(encoding="utf-8") == "written after the seal\n"
    assert _names(ds) == sorted({*stub, name}) and sorted(p.name for p in tmp_path.iterdir()) == ["archive", "ds"]
    assert bool(copied) == (name == "README.md")  # a new file is found before anything is fetched
    (ds / name).unlink()
    assert dg.restore_sealed_asset(ds).passed and _hashes(ds) == before


def test_a_stub_that_does_not_name_its_archive_restores(tmp_path):
    ds, before = _sealed_dataset(tmp_path)
    doc = json.loads((ds / dg.SEALED_MARKER).read_text(encoding="utf-8"))
    del doc["metadata_archive"]
    (ds / dg.SEALED_MARKER).write_text(json.dumps(doc), encoding="utf-8")
    assert dg.restore_sealed_asset(ds).passed and _hashes(ds) == before


def test_restore_does_not_write_through_a_link(tmp_path):
    ds, _ = _sealed_dataset(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (ds / "data").symlink_to(elsewhere)
    with pytest.raises(ValueError, match="data.*move them out"):
        dg.restore_sealed_asset(ds)
    assert not any(elsewhere.iterdir())


def test_restore_keeps_the_mode_of_the_directory(tmp_path):
    ds, before = _sealed_dataset(tmp_path)
    ds.chmod(0o750)
    assert dg.restore_sealed_asset(ds).passed and _hashes(ds) == before
    assert ds.stat().st_mode & 0o777 == 0o750


def test_kill_before_any_step_of_a_restore_leaves_a_stub_that_restores(tmp_path):
    _, before = _sealed_dataset(tmp_path)
    killed = _kill_at_every_step(tmp_path, "restore")
    assert len(killed) > 5
    seen = [_assert_whole_or_restorable(root, before) for root in killed]
    assert seen[0] == "sealed_stub" and seen[-1] == "verified"


@pytest.mark.parametrize("place", ["read_only_parent", "own_volume"])
def test_an_asset_whose_parent_cannot_be_used_is_purged_and_restored(tmp_path, monkeypatch, place):
    home = tmp_path / "home"
    ds, archive = home / "ds", str(tmp_path / "archive")
    before = _three_part_dataset(ds)
    if place == "own_volume":
        replace = os.replace

        def on_one_volume(src, dst):
            if Path(src).is_relative_to(ds) != Path(dst).is_relative_to(ds):
                raise OSError(errno.EXDEV, "Cross-device link")
            replace(src, dst)

        monkeypatch.setattr(Path, "is_mount", lambda self: self == ds)
        monkeypatch.setattr(dg.os, "replace", on_one_volume)
    elif os.geteuid() == 0:
        pytest.skip("root ignores directory permissions")
    else:
        home.chmod(0o555)
    try:
        receipt = dg.seal_asset(ds, remote_root=archive, purge_local_payload=True)
        assert receipt.purged_files == 3 and dg.verify_asset(ds).status == "sealed_stub"
        assert dg.restore_sealed_asset(ds).passed and _hashes(ds) == before
    finally:
        home.chmod(0o755)
    assert [p.name for p in home.iterdir()] == ["ds"]


# ---------------------------------------------------------------------------
# R1-5: a failed `rclone lsf` was read as "nothing there", and the copy then replaced a published version.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("code", [1, 5, 7])
def test_R1_5_failed_listing_stops_before_anything_is_copied(tmp_path, rclone, code):
    ds, remote = tmp_path / "ds", tmp_path / "remotes" / "lib" / "datasets" / "imm" / "v1"
    _jsonl(ds / "train.jsonl", [{"id": "1", "prompt": "q", "response": "original"}])
    dg.mark_asset(ds, asset_id="imm", kind="datasets")
    assert dg.seal_asset(ds, remote_root="fake:lib").verified_remote  # the first seal lists a directory that is not there
    published = {n: sha256_file(remote / n) for n in _names(remote)}

    _jsonl(ds / "train.jsonl", [{"id": "1", "prompt": "q", "response": "changed"}])
    dg.mark_asset(ds, asset_id="imm", kind="datasets")
    with pytest.raises(ValueError, match="Immutable remote target"):
        dg.seal_asset(ds, remote_root="fake:lib", purge_local_payload=True)
    rclone.exits["lsf"] = code
    rclone.verbs.clear()
    with pytest.raises(RuntimeError, match=rf"lsf failed \(exit {code}\).*injected lsf failure"):
        dg.seal_asset(ds, remote_root="fake:lib", purge_local_payload=True)
    assert rclone.verbs == ["lsf"]
    assert {n: sha256_file(remote / n) for n in _names(remote)} == published
    assert dg.verify_asset(ds).status == "verified"


# ---------------------------------------------------------------------------
# R1-7: thinking_policy='required' let replay rows with reasoning stand in for target rows without it, and passed
# unchecked when there was no row to read. Top-K shards were held to whatever profile or .jsonl file was already with
# them, also when the call named their source.
# ---------------------------------------------------------------------------

_PLAIN = {"prompt": "q", "response": "a"}
_THINKS = {"prompt": "q", "response": "<think>x</think>a"}


def test_R1_7_required_counts_target_rows_only(tmp_path):
    ds = tmp_path / "ds"
    _jsonl(ds / "train.jsonl", [_PLAIN] * 5 + [{**_THINKS, "is_replay": True}] * 5)
    with pytest.raises(ValueError, match="only 0/5 target rows carry thinking traces"):
        dg.mark_asset(ds, asset_id="ds", kind="datasets", thinking_policy="required")
    assert not (ds / "MANIFEST.json").exists()
    _jsonl(ds / "train.jsonl", [_THINKS] * 5 + [{**_PLAIN, "is_replay": True}] * 5)
    man = dg.mark_asset(ds, asset_id="ds", kind="datasets", thinking_policy="required")
    assert man["metadata"]["thinking"]["target_thinking_rows"] == man["metadata"]["thinking"]["target_rows"] == 5
    assert man["metadata"]["thinking"]["thinking_rows"] == 5


@pytest.mark.parametrize("policy", ["required", "forbidden"])
def test_R1_7_a_policy_nothing_was_checked_against_is_refused(tmp_path, policy):
    ds = tmp_path / "ds"
    ds.mkdir()
    (ds / "train.json").write_text(json.dumps([_PLAIN]), encoding="utf-8")
    with pytest.raises(ValueError, match=f"thinking_policy='{policy}' cannot be certified"):
        dg.mark_asset(ds, asset_id="ds", kind="datasets", thinking_policy=policy)
    assert dg.mark_asset(ds, asset_id="ds", kind="datasets")["metadata"]["thinking_policy"] == "auto"


@pytest.mark.parametrize("name", ["more.parquet", "list.json", "lines.json", "more.csv", "part/more.jsonl.gz"])
def test_R1_7_rows_in_a_file_that_was_not_read_are_not_certified(tmp_path, name):
    ds, shards = tmp_path / "ds", tmp_path / "shards"
    _jsonl(ds / "train.jsonl", [_THINKS])
    for metadata, indent in (("stats.json", None), ("config.json", 2)):  # no rows in here
        (ds / metadata).write_text(json.dumps({"rows": 1, "slices": [{"n": 1}]}, indent=indent), encoding="utf-8")
    dg.mark_asset(ds, asset_id="ds", kind="datasets", thinking_policy="required")
    if name == "lines.json":
        _jsonl(ds / name, [_PLAIN] * 100)
    else:
        (ds / name).parent.mkdir(exist_ok=True)
        (ds / name).write_text(json.dumps([_PLAIN] * 100), encoding="utf-8")
    with pytest.raises(ValueError, match=f"'required' cannot be certified.*{name}"):
        dg.mark_asset(ds, asset_id="ds", kind="datasets", thinking_policy="required")
    dg.mark_asset(ds, asset_id="ds", kind="datasets")
    _packed_shards(shards)
    with pytest.raises(ValueError, match=f"'required' cannot be certified.*{name}"):
        dg.mark_asset(shards, asset_id="s", kind="datasets", thinking_policy="required", source_dataset_path=ds)


def test_R1_7_profile_from_before_target_rows_were_counted_says_what_is_missing(tmp_path):
    shards = tmp_path / "shards"
    _packed_shards(shards)
    manifest = json.loads((shards / "shard_manifest.json").read_text(encoding="utf-8"))
    manifest["thinking"] = {"has_thinking": True, "thinking_rows": 1, "non_thinking_rows": 0, "formats": {"x": 1}}
    (shards / "shard_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="profile .* does not count target rows.*--source-dataset"):
        dg.mark_asset(shards, asset_id="s", kind="datasets", thinking_policy="required")


def test_R1_7_shards_are_held_to_the_rows_they_were_captured_from(tmp_path):
    source, shards = tmp_path / "source.jsonl", tmp_path / "shards"
    _packed_shards(shards)
    mark = dict(asset_id="s", kind="datasets", ephemeral_distill=True, thinking_policy="required")
    with pytest.raises(ValueError, match="cannot be certified"):
        dg.mark_asset(shards, **mark)
    _jsonl(source, [_PLAIN, {**_THINKS, "is_replay": True}])
    with pytest.raises(ValueError, match="only 0/1 target rows"):
        dg.mark_asset(shards, source_dataset_path=source, **mark)
    _jsonl(source, [_THINKS, {**_PLAIN, "is_replay": True}])
    dg.mark_asset(shards, source_dataset_path=source, **mark)
    dg.mark_asset(shards, **mark)  # the profile is now recorded with the shards
    assert dg.verify_asset(shards).errors == []


def _shards_with_a_recorded_source(shards: Path, source: Path, recorded_by: str) -> None:
    if recorded_by == "capture":
        capture_topk_shards(
            _TinyLM(), _CharTokenizer(), source, shards,
            top_k=8, batch_size=1, max_length=64, dtype=torch.float32, device="cpu",
        )
    else:
        _packed_shards(shards)
        dg.mark_asset(shards, asset_id="s", kind="datasets", ephemeral_distill=True, source_dataset_path=source)


@pytest.mark.parametrize("recorded_by", ["capture", "data_mark"])
@pytest.mark.parametrize(("policy", "good", "bad"), [("required", _THINKS, _PLAIN), ("forbidden", _PLAIN, _THINKS)])
def test_R1_7_a_recorded_profile_does_not_certify_another_source(tmp_path, recorded_by, policy, good, bad):
    shards = tmp_path / "shards"
    _jsonl(tmp_path / "good.jsonl", [good] * 3)
    _jsonl(tmp_path / "bad.jsonl", [bad] * 2)
    _shards_with_a_recorded_source(shards, tmp_path / "good.jsonl", recorded_by)
    mark = dict(asset_id="s", kind="datasets", ephemeral_distill=True, thinking_policy=policy)
    before = _hashes(shards)
    with pytest.raises(ValueError, match=f"'{policy}' violated.*bad.jsonl"):
        dg.mark_asset(shards, source_dataset_path=tmp_path / "bad.jsonl", **mark)
    assert _hashes(shards) == before


@pytest.mark.parametrize("recorded_by", ["capture", "data_mark"])
@pytest.mark.parametrize(("policy", "good", "bad"), [("required", _THINKS, _PLAIN), ("forbidden", _PLAIN, _THINKS)])
def test_R1_7_a_recorded_profile_does_not_condemn_another_source(tmp_path, recorded_by, policy, good, bad):
    shards = tmp_path / "shards"
    _jsonl(tmp_path / "good.jsonl", [good] * 3)
    _jsonl(tmp_path / "bad.jsonl", [bad] * 2)
    _shards_with_a_recorded_source(shards, tmp_path / "bad.jsonl", recorded_by)
    mark = dict(asset_id="s", kind="datasets", ephemeral_distill=True, thinking_policy=policy)
    dg.mark_asset(shards, source_dataset_path=tmp_path / "good.jsonl", **mark)
    metadata = dg.mark_asset(shards, **mark)["metadata"]  # that source is the recorded one now
    assert metadata["distillation"]["source_dataset_sha256"] == sha256_file(tmp_path / "good.jsonl")
    thinking = metadata["thinking"]
    assert thinking["thinking_rows"] == (3 if policy == "required" else 0)
    assert (thinking["target_rows"], thinking["target_thinking_rows"]) == (3, thinking["thinking_rows"])
    assert dg.verify_asset(shards).errors == []
    # With no source named the recorded rows decide, and the error says so.
    dg.mark_asset(shards, **{**mark, "thinking_policy": "auto"}, source_dataset_path=tmp_path / "bad.jsonl")
    with pytest.raises(ValueError, match=f"'{policy}' violated.*profile recorded with the shards.*--source-dataset"):
        dg.mark_asset(shards, **mark)


@pytest.mark.parametrize("name", ["train.json", "train.txt", "train"])
def test_R1_7_naming_the_captured_file_keeps_its_profile_whatever_its_suffix(tmp_path, name):
    source, shards = tmp_path / name, tmp_path / "topk"
    _jsonl(source, [_THINKS] * 3)
    capture_topk_shards(
        _TinyLM(), _CharTokenizer(), source, shards, top_k=8, batch_size=1, max_length=64, dtype=torch.float32, device="cpu"
    )
    argv = ["data", "mark", str(shards), "--id", "s", "--kind", "datasets", "--ephemeral-distill"]
    assert cli_main([*argv, "--source-dataset", str(source)]) == 0
    assert cli_main([*argv, "--source-dataset", str(source), "--thinking-policy", "required"]) == 0
    recorded = json.loads((shards / "MANIFEST.json").read_text(encoding="utf-8"))["metadata"]["thinking"]
    assert (recorded["has_thinking"], recorded["thinking_rows"]) == (True, 3)
    assert dg.verify_asset(shards).errors == []


def test_R1_7_a_log_beside_the_shards_is_not_the_data_they_hold(tmp_path):
    shards, source = tmp_path / "shards", tmp_path / "source.jsonl"
    _packed_shards(shards)
    _jsonl(shards / "capture_log.jsonl", [{"step": 1}, {"step": 2}])
    _jsonl(source, [_THINKS] * 3)
    mark = dict(asset_id="s", kind="datasets", ephemeral_distill=True)
    for _ in range(2):  # the second time after a mark that could have recorded the log
        for policy in ("required", "forbidden"):
            with pytest.raises(ValueError, match=f"'{policy}' cannot be certified: no rows were inspected"):
                dg.mark_asset(shards, thinking_policy=policy, **mark)
        thinking = dg.mark_asset(shards, **mark)["metadata"]["thinking"]
        assert (thinking["thinking_rows"], thinking["non_thinking_rows"], thinking["formats"]) == (0, 0, {})
    with pytest.raises(ValueError, match="'forbidden' violated: 3 row"):
        dg.mark_asset(shards, thinking_policy="forbidden", source_dataset_path=source, **mark)
    thinking = dg.mark_asset(shards, thinking_policy="required", source_dataset_path=source, **mark)["metadata"]["thinking"]
    assert (thinking["target_rows"], thinking["target_thinking_rows"]) == (3, 3)
    assert "`has_thinking=true` (`3/3`" in (shards / "README.md").read_text(encoding="utf-8")
    assert dg.inspect_asset_content(shards).thinking == thinking


def test_R1_7_forbidden_covers_the_row_files_that_ship_with_the_shards(tmp_path):
    shards, source = tmp_path / "shards", tmp_path / "source.jsonl"
    _packed_shards(shards)
    _jsonl(source, [_PLAIN] * 3)
    mark = dict(asset_id="s", kind="datasets", thinking_policy="forbidden", source_dataset_path=source)
    dg.mark_asset(shards, **mark)
    _jsonl(shards / "samples.jsonl", [_PLAIN, _THINKS])
    with pytest.raises(ValueError, match="'forbidden' violated: 1 row.*beside the shards contain"):
        dg.mark_asset(shards, **mark)


@pytest.mark.parametrize(
    ("name", "reason"), [("ds", "part/more.csv"), ("pool.parquet", "no rows were inspected")], ids=["in_part", "at_all"]
)
def test_R1_7_a_source_that_was_not_read_is_not_certified_by_a_later_mark(tmp_path, name, reason):
    shards, readable, source = tmp_path / "shards", tmp_path / "readable.jsonl", tmp_path / name
    _packed_shards(shards)
    _jsonl(readable, [_THINKS])
    if name == "ds":
        _jsonl(source / "train.jsonl", [_THINKS])
        (source / "part").mkdir()
        (source / "part" / "more.csv").write_text("prompt,response\nq,a\n", encoding="utf-8")
        dg.mark_asset(source, asset_id="ds", kind="datasets")
    else:
        source.write_bytes(b"PAR1")
    mark = dict(asset_id="s", kind="datasets", ephemeral_distill=True)
    dg.mark_asset(shards, source_dataset_path=readable, **mark)
    dg.mark_asset(shards, source_dataset_path=source, **mark)
    with pytest.raises(ValueError, match=f"'required' cannot be certified.*{reason}"):
        dg.mark_asset(shards, thinking_policy="required", **mark)
    dg.mark_asset(shards, thinking_policy="required", source_dataset_path=readable, **mark)


def test_a_file_that_was_not_scanned_is_not_called_a_secret(tmp_path):
    ds = tmp_path / "ds"
    _jsonl(ds / "train.jsonl", [_PLAIN])
    (ds / "more.parquet").write_bytes(b"PAR1")
    with pytest.raises(ValueError) as refused:
        dg.mark_asset(ds, asset_id="ds", kind="datasets")
    assert "Not scanned for secrets: more.parquet" in str(refused.value)
    assert "Secret detected" not in str(refused.value)


# ---------------------------------------------------------------------------
# Review of 30 December: an asset with a git pack, or with a vendored file that only looks like it holds a key, could no
# longer be marked or sealed, with no way to say that somebody had checked the file.
# ---------------------------------------------------------------------------

_PACK = b"PACK\x00\x00\x00\x02" + bytes(24)
_FAKE_KEY = "hf_" + "Z9y8X7w6" * 4


def _harness(root: Path) -> Path:
    _jsonl(root / "rows.jsonl", [_PLAIN])
    (root / "repo/.git").mkdir(parents=True)
    (root / "repo/.git/pack-1.pack").write_bytes(_PACK)
    (root / "repo/hub.py").write_text(f"EXAMPLE = '{_FAKE_KEY}'\n", encoding="utf-8")
    return root


def test_findings_in_checked_files_are_accepted_and_recorded(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MYRON_SCRUMP_BIN", "off")
    root, archive = _harness(tmp_path / "h"), tmp_path / "archive"
    mark = ["data", "mark", str(root), "--id", "h", "--kind", "harness"]
    with pytest.raises(ValueError, match="hub.py.*pack-1.pack.*--accept-findings"):
        cli_main(mark)
    with pytest.raises(ValueError, match="hub.py") as refused:
        cli_main([*mark, "--accept-findings", "*.pack"])
    assert "pack-1.pack" not in str(refused.value)
    assert cli_main([*mark, "--accept-findings", "*.pack", "--accept-findings", "repo/hub.py"]) == 0
    text = (root / "MANIFEST.json").read_text(encoding="utf-8")
    assert json.loads(text)["metadata"]["secret_scan"] == {
        "accepted": {
            "repo/.git/pack-1.pack": ["0:not_scanned:git pack, no decoder"],
            "repo/hub.py": ["1:huggingface_token"],
        }
    }
    assert _FAKE_KEY not in text
    report = dg.verify_asset(root)
    assert report.passed and len(report.secret_findings) == 2
    dg.seal_asset(root, remote_root=str(archive), purge_local_payload=True)
    assert dg.restore_sealed_asset(root).passed


@pytest.mark.parametrize("change", ["accepted_file", "another_file", "mark_again"])
def test_an_accepted_finding_covers_the_bytes_that_were_checked(tmp_path, monkeypatch, change):
    monkeypatch.setenv("MYRON_SCRUMP_BIN", "off")
    root = _harness(tmp_path / "h")
    dg.mark_asset(root, asset_id="h", kind="harness", accept_findings=["repo/*"])
    if change == "mark_again":
        with pytest.raises(ValueError, match="hub.py"):
            dg.mark_asset(root, asset_id="h", kind="harness")
        return
    changed = root / ("repo/hub.py" if change == "accepted_file" else "rows.jsonl")
    changed.write_text(changed.read_text(encoding="utf-8") + f"# {_FAKE_KEY}\n", encoding="utf-8")
    assert not dg.verify_asset(root).passed
    with pytest.raises(ValueError, match="Pre-seal verification failed"):
        dg.seal_asset(root, remote_root=str(tmp_path / "archive"))


# ---------------------------------------------------------------------------
# R1-8: a held-out asset could carry kind 'datasets', and seal then filed it among the trainable data.
# ---------------------------------------------------------------------------


def test_R1_8_remarked_eval_stays_an_eval_and_is_filed_as_one(tmp_path):
    ev, archive = tmp_path / "ev", tmp_path / "archive"
    _jsonl(ev / "eval.jsonl", [{"id": "1", "prompt": "q", "response": "a"}])
    dg.mark_asset(ev, asset_id="ev_1", kind="evals")
    man = dg.mark_asset(ev, asset_id="ev_1", kind="datasets")
    assert (man["kind"], man["held_out"], man["metadata"]["lifecycle"]) == ("evals", True, "held_out_eval")
    dg.seal_asset(ev, remote_root=str(archive))
    assert [p.relative_to(archive).as_posix() for p in archive.glob("*/*/*")] == ["evals/ev_1/v1"]


@pytest.mark.parametrize("kind", ["datasets", "corpora"])
def test_R1_8_new_held_out_asset_among_trainable_data_is_refused(tmp_path, kind):
    ho = tmp_path / "ho"
    _jsonl(ho / "rows.jsonl", [{"id": "1", "prompt": "q", "response": "a"}])
    with pytest.raises(ValueError, match="kind 'evals'"):
        dg.mark_asset(ho, asset_id="ho_1", kind=kind, held_out=True)
    assert _names(ho) == ["rows.jsonl"]
    man = dg.mark_asset(ho, asset_id="ho_1", kind="datasets", never_train=True)
    assert (man["kind"], man["held_out"], man["never_train"]) == ("datasets", False, True)


@pytest.mark.parametrize("kind", ["receipts", "checkpoints", "harness"])
def test_a_held_out_asset_that_is_no_data_keeps_its_kind(tmp_path, kind):
    """Review of 30 December: the receipts of a held-out eval are held out too, and are no eval."""
    ho, archive = tmp_path / "ho", tmp_path / "archive"
    _jsonl(ho / "scores.jsonl", [{"id": "1", "prompt": "q", "response": "a"}])
    dg.mark_asset(ho, asset_id="ho_1", kind=kind, held_out=True)
    man = dg.mark_asset(ho, asset_id="ho_1", kind=kind)
    assert (man["kind"], man["held_out"], man["metadata"]["lifecycle"]) == (kind, True, "held_out_eval")
    assert dg.verify_asset(ho).passed
    assert dg.seal_asset(ho, remote_root=str(archive)).remote_uri == str(archive / kind / "ho_1" / "v1")


def test_R1_8_seal_refuses_a_held_out_asset_recorded_under_another_kind(tmp_path):
    ho, archive = tmp_path / "ho", tmp_path / "archive"
    _jsonl(ho / "rows.jsonl", [{"id": "1", "prompt": "q", "response": "a"}])
    (ho / dg.NEVER_TRAIN_MARKER).write_text("held out\n", encoding="utf-8")
    build_sha256_manifest(ho, asset_id="ho_1", kind="datasets", held_out=True)
    with pytest.raises(ValueError, match="kind 'evals'"):
        dg.seal_asset(ho, remote_root=str(archive))
    assert not archive.exists()
    dg.mark_asset(ho, asset_id="ho_1", kind="evals")
    assert dg.seal_asset(ho, remote_root=str(archive)).remote_uri == str(archive / "evals" / "ho_1" / "v1")


# ---------------------------------------------------------------------------
# R1-9: overwrite_remote=True on an rclone remote copied over the old version and never removed what the new one had
# dropped, so its own check failed on every attempt.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("binary", ["stand_in", "real"])
def test_R1_9_overwrite_leaves_the_remote_equal_to_the_local_asset(tmp_path, monkeypatch, request, binary):
    if binary == "real":
        if shutil.which("rclone") is None:
            pytest.skip("rclone is not installed")
        (tmp_path / "rclone.conf").touch()
        monkeypatch.setenv("RCLONE_CONFIG", str(tmp_path / "rclone.conf"))
        remote_root, lib = f":local:{tmp_path}/lib", tmp_path / "lib"
    else:
        request.getfixturevalue("rclone")
        remote_root, lib = "fake:lib", tmp_path / "remotes" / "lib"
    ds, remote = tmp_path / "ds", lib / "datasets" / "ow" / "v1"
    for name in ("a", "old/b"):
        _jsonl(ds / f"{name}.jsonl", [{"id": name, "prompt": "q", "response": "a"}])
    dg.mark_asset(ds, asset_id="ow", kind="datasets")
    dg.seal_asset(ds, remote_root=remote_root)
    shutil.rmtree(ds / "old")
    dg.mark_asset(ds, asset_id="ow", kind="datasets")
    with pytest.raises(ValueError, match="Immutable remote target"):
        dg.seal_asset(ds, remote_root=remote_root)
    assert dg.seal_asset(ds, remote_root=remote_root, overwrite_remote=True).verified_remote
    assert _names(remote) == _names(ds) and dg.verify_asset(remote).errors == []


@pytest.mark.parametrize("remote_root", ["fake:lib", "archive"], ids=["rclone", "local"])
@pytest.mark.parametrize(
    "field",
    [{"version": " "}, {"version": ".."}, {"version": "/"}, {"asset_id": " "}, {"asset_id": "../ow"}, {"asset_id": "/"}],
    ids=["blank_version", "parent_version", "slash_version", "blank_id", "parent_id", "slash_id"],
)
def test_R1_9_overwrite_cannot_reach_beyond_one_version(tmp_path, monkeypatch, rclone, remote_root, field):
    monkeypatch.chdir(tmp_path)
    ds = tmp_path / "ds"
    _jsonl(ds / "a.jsonl", [{"id": "a", "prompt": "q", "response": "a"}])
    dg.mark_asset(ds, asset_id="ow", kind="datasets")
    dg.seal_asset(ds, remote_root=remote_root)
    lib = tmp_path / ("remotes" if remote_root == "fake:lib" else "archive")
    published = _names(lib)
    dg.mark_asset(ds, **{"asset_id": "ow", "kind": "datasets", **field})
    with pytest.raises(ValueError, match="names no directory of its own"):
        dg.seal_asset(ds, remote_root=remote_root, overwrite_remote=True)
    assert _names(lib) == published


@pytest.mark.parametrize("remote_root", ["fake:lib", "archive"], ids=["rclone", "local"])
def test_R1_9_an_id_with_an_owner_is_sealed_and_restored(tmp_path, monkeypatch, rclone, remote_root):
    monkeypatch.chdir(tmp_path)
    ds = tmp_path / "ds"
    _jsonl(ds / "a.jsonl", [{"id": "a", "prompt": "q", "response": "a"}])
    dg.mark_asset(ds, asset_id="org/name", kind="datasets")
    before = _hashes(ds)
    assert dg.seal_asset(ds, remote_root=remote_root, purge_local_payload=True).remote_uri.endswith("/datasets/org/name/v1")
    assert not (ds / "a.jsonl").exists()
    dg.restore_sealed_asset(ds)
    assert _hashes(ds) == before


# ---------------------------------------------------------------------------
# R1-10: a relative archive root went into the stub as typed, so restore looked for it below the current directory.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("typed", ["archive", "./archive", "../work/archive", "file://archive"])
def test_R1_10_stub_of_a_relative_archive_restores_from_any_directory(tmp_path, monkeypatch, typed):
    work, elsewhere = tmp_path / "work", tmp_path / "elsewhere"
    elsewhere.mkdir()
    _jsonl(work / "ds" / "train.jsonl", [{"id": "1", "prompt": "q", "response": "a"}])
    dg.mark_asset(work / "ds", asset_id="s7", kind="datasets")
    monkeypatch.chdir(work)
    expected = ("file://" if typed.startswith("file://") else "") + str(work / "archive" / "datasets" / "s7" / "v1")
    assert dg.seal_asset("ds", remote_root=typed, dry_run=True).remote_uri == expected
    assert dg.seal_asset("ds", remote_root=typed, purge_local_payload=True).remote_uri == expected
    stub = json.loads((work / "ds" / dg.SEALED_MARKER).read_text(encoding="utf-8"))
    assert stub["remote_uri"] == expected
    monkeypatch.chdir(elsewhere)
    assert dg.restore_sealed_asset(work / "ds").passed
    assert (work / "ds" / "train.jsonl").is_file()


def test_R1_10_absolute_and_rclone_roots_are_stored_as_given(tmp_path, monkeypatch):
    ds, link = tmp_path / "ds", tmp_path / "link"
    link.symlink_to(tmp_path / "disk", target_is_directory=True)
    _jsonl(ds / "train.jsonl", [{"id": "1", "prompt": "q", "response": "a"}])
    dg.mark_asset(ds, asset_id="s7", kind="datasets")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for root, stored in ((f"{link}/", str(link)), ("~/lib", str(tmp_path / "home" / "lib")), ("drive:lib", "drive:lib")):
        assert dg.seal_asset(ds, remote_root=root, dry_run=True).remote_uri == f"{stored}/datasets/s7/v1"
    with pytest.raises(ValueError, match="remote_root is empty"):
        dg.seal_asset(ds, remote_root=" ")
