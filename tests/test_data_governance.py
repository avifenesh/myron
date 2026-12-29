"""Tests for strict data governance: thinking/temp-distillation/held-out marking,
SHA-256 verification, Google Drive / remote sealing, stub restore, secret blocking,
and disk-ceiling / post-use cleanup.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from myron.cli import main as cli_main
from myron.contracts.data_governance import (
    EPHEMERAL_DISTILL_MARKER,
    NEVER_TRAIN_MARKER,
    SEALED_MARKER,
    assert_trainable_input,
    clean_workspace_storage,
    inspect_asset_content,
    mark_asset,
    mark_distill_consumed,
    restore_sealed_asset,
    seal_asset,
    verify_asset,
)
from myron.contracts.shard_format import pack_topk_logits, save_topk_shard


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


def _make_toy_shard_dir(shard_dir: Path) -> None:
    shard_dir.mkdir(parents=True, exist_ok=True)
    toks = np.asarray([1, 2, 3, 4], dtype=np.int32)
    mask = np.asarray([0, 1, 1, 1], dtype=np.uint8)
    topk_ids = np.tile(np.arange(4, dtype=np.int32), (4, 1))
    topk_lp = np.full((4, 4), -1.5, dtype=np.float32)
    sh = pack_topk_logits(toks, mask, topk_ids, topk_lp)
    save_topk_shard(sh, shard_dir / "batch_0000.safetensors")
    np.savez_compressed(
        shard_dir / "batch_0000_meta.npz",
        input_ids=np.asarray([[1, 2, 3, 4, 5]], dtype=np.int32),
        labels=np.asarray([[-100, 2, 3, 4, 5]], dtype=np.int32),
        is_replay=np.asarray([False], dtype=np.bool_),
    )
    (shard_dir / "shard_manifest.json").write_text(
        json.dumps(
            {
                "format": "myron_topk_shards_v1",
                "num_batches": 1,
                "num_examples": 1,
                "top_k": 4,
                "vocab_size": 32,
                "batches": [
                    {
                        "batch_index": 0,
                        "file": "batch_0000.safetensors",
                        "meta_file": "batch_0000_meta.npz",
                        "batch_size": 1,
                        "seq_len": 5,
                        "is_replay": [False],
                    }
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def test_thinking_detection_and_policy_enforcement(tmp_path: Path) -> None:
    ds_dir = tmp_path / "inkling_ds"
    _write_jsonl(
        ds_dir / "data" / "train.jsonl",
        [
            {
                "id": "r1",
                "prompt": "Disassemble 55 48 89 e5",
                "reasoning_content": "55 is push rbp; 48 89 e5 is mov rbp, rsp.",
                "response": "push rbp\nmov rbp, rsp",
                "language": "en",
                "task_type": "mc_translation",
            },
            {
                "id": "r2",
                "prompt": "מהו סכום הזוויות במשולש?",
                "response": "<|content_thinking|>בגאומטריה אוקלידית הסכום הוא 180 מעלות.<|content_text|>180 מעלות.",
                "language": "he",
                "slice": "hebrew_reasoning",
                "is_replay": True,
            },
        ],
    )
    insp = inspect_asset_content(ds_dir)
    assert insp.total_rows == 2
    assert insp.thinking["has_thinking"] is True
    assert insp.thinking["thinking_rows"] == 2
    assert insp.thinking["formats"]["reasoning_content_field"] == 1
    assert insp.thinking["formats"]["structured_content_thinking"] == 1

    # Policy 'forbidden' must reject thinking rows
    with pytest.raises(ValueError, match="thinking_policy='forbidden'"):
        mark_asset(ds_dir, asset_id="inkling_ds", kind="datasets", thinking_policy="forbidden")

    # Policy 'required' succeeds because all target rows carry thinking
    man = mark_asset(
        ds_dir,
        asset_id="inkling_ds",
        kind="datasets",
        thinking_policy="required",
        licences=["apache-2.0"],
    )
    assert man["drive_tag"] == "TRAINABLE"
    assert man["metadata"]["thinking"]["thinking_ratio"] == 1.0
    assert (ds_dir / "README.md").is_file()
    ver = verify_asset(ds_dir)
    assert ver.passed is True


def test_defending_held_out_and_row_level_exclusions(tmp_path: Path) -> None:
    # 1. Row-level held_out inside a trainable asset must fail marking & training
    bad_train = tmp_path / "poisoned_train"
    _write_jsonl(
        bad_train / "train.jsonl",
        [
            {"id": "ok_1", "prompt": "a", "response": "b"},
            {"id": "leak_1", "prompt": "eval q", "response": "eval a", "held_out": True},
        ],
    )
    with pytest.raises(ValueError, match="held_out/never_train"):
        mark_asset(bad_train, asset_id="poisoned", kind="datasets")
    with pytest.raises(PermissionError, match="held_out/never_train"):
        assert_trainable_input(bad_train / "train.jsonl")

    # 2. Marking an eval asset writes NEVER-TRAIN.txt and blocks training even on nested files
    eval_dir = tmp_path / "hebrew_eval"
    _write_jsonl(eval_dir / "data" / "dev.jsonl", [{"id": "e1", "prompt": "שאלה", "response": "תשובה"}])
    man = mark_asset(eval_dir, asset_id="hebrew_eval", kind="evals", version="v1")
    assert man["held_out"] is True
    assert man["never_train"] is True
    assert man["drive_tag"] == "NEVER-TRAIN"
    assert (eval_dir / NEVER_TRAIN_MARKER).is_file()
    with pytest.raises(PermissionError, match="Training blocked"):
        assert_trainable_input(eval_dir / "data" / "dev.jsonl")


def test_secret_scanner_blocks_marking_and_sealing(tmp_path: Path) -> None:
    sec_dir = tmp_path / "leaked_key_ds"
    fake_tok = "hf_" + ("A1b2C3d4" * 4)
    _write_jsonl(sec_dir / "train.jsonl", [{"id": "1", "prompt": f"token={fake_tok}", "response": "noop"}])
    with pytest.raises(ValueError, match="huggingface_token"):
        mark_asset(sec_dir, asset_id="leaked", kind="datasets")


def test_ephemeral_distillation_shard_stamping_lineage_and_cleanup(tmp_path: Path) -> None:
    src_jsonl = tmp_path / "src_train.jsonl"
    _write_jsonl(src_jsonl, [{"id": "x1", "prompt": "p", "response": "<think>t</think>a"}])
    shard_dir = tmp_path / "shards_s11"
    _make_toy_shard_dir(shard_dir)

    man = mark_asset(
        shard_dir,
        asset_id="inkling_s11_shards",
        kind="datasets",
        ephemeral_distill=True,
        teacher_model="thinkingmachines/Inkling-2-Small",
        teacher_quantization="drinkme EXL3 4.1448 bpw",
        logit_softcap=30.0,
        source_dataset_path=src_jsonl,
    )
    assert (shard_dir / EPHEMERAL_DISTILL_MARKER).is_file()
    assert man["metadata"]["lifecycle"] == "ephemeral_distill"
    assert man["metadata"]["distillation"]["is_temp_distillation"] is True
    assert verify_asset(shard_dir).passed is True

    # Stale source dataset SHA-256 must block training
    with pytest.raises(ValueError, match="Stale distillation shards"):
        assert_trainable_input(shard_dir, expected_source_sha256="0" * 64)

    # Corrupting 1 byte in safetensors shard must fail verification & block training
    st_file = shard_dir / "batch_0000.safetensors"
    orig_bytes = st_file.read_bytes()
    st_file.write_bytes(orig_bytes[:-1] + bytes([orig_bytes[-1] ^ 0xFF]))
    assert verify_asset(shard_dir).passed is False
    with pytest.raises(ValueError, match="SHA-256"):
        assert_trainable_input(shard_dir)
    st_file.write_bytes(orig_bytes)
    assert verify_asset(shard_dir).passed is True

    # Refuses accidental permanent sealing of ephemeral shards unless explicitly overridden
    archive_root = tmp_path / "drive_mirror"
    with pytest.raises(ValueError, match="temporary distillation"):
        seal_asset(shard_dir, remote_root=str(archive_root))

    # Protected held-out eval alongside shard_dir must NEVER be touched by workspace cleanup
    eval_dir = tmp_path / "protected_eval"
    _write_jsonl(eval_dir / "eval.jsonl", [{"id": "e1", "prompt": "q", "response": "a"}])
    mark_asset(eval_dir, asset_id="protected_eval", kind="evals")

    # Unconsumed ephemeral shard dir is skipped by default cleanup
    dry_before = clean_workspace_storage([tmp_path], dry_run=False)
    assert dry_before.reclaimed_bytes == 0
    assert st_file.is_file()

    # Once marked consumed, cleanup reclaims the bulky shards and leaves audit receipt while keeping eval untouched
    mark_distill_consumed(shard_dir, run_id="arm5_topk_kd", metrics_summary={"val_acc": 0.75})
    assert verify_asset(shard_dir).passed is True
    cleaned = clean_workspace_storage([tmp_path], dry_run=False)
    assert cleaned.reclaimed_bytes > 0
    assert not st_file.exists()
    assert (shard_dir / "PURGED_EPHEMERAL_RECEIPT.json").is_file()
    assert (eval_dir / "eval.jsonl").is_file()


def test_drive_sealing_purge_stub_and_tamper_checked_restore(tmp_path: Path) -> None:
    # Test both a trainable dataset and a held-out eval sealed to an arranged remote layout
    eval_dir = tmp_path / "local_eval"
    payload_file = eval_dir / "data" / "test_heldout.jsonl"
    _write_jsonl(payload_file, [{"id": f"item_{i}", "prompt": f"q{i}", "response": f"a{i}"} for i in range(50)])
    mark_asset(eval_dir, asset_id="x86_test_heldout", kind="evals", version="v2")

    drive_root = tmp_path / "fake_drive_ml_library"
    seal_rec = seal_asset(eval_dir, remote_root=str(drive_root), purge_local_payload=True)
    assert seal_rec.verified_remote is True
    assert seal_rec.purged_local_payload is True
    assert seal_rec.reclaimed_bytes > 0

    # Arranged layout `<remote>/evals/x86_test_heldout/v2/` exists & verifies
    remote_dest = drive_root / "evals" / "x86_test_heldout" / "v2"
    assert (remote_dest / "data" / "test_heldout.jsonl").is_file()
    assert verify_asset(remote_dest).passed is True

    # Local stub has purged data/, retained NEVER-TRAIN.txt + MANIFEST.json + SEALED_ON_DRIVE.txt + compressed stub
    assert not payload_file.exists()
    assert (eval_dir / SEALED_MARKER).is_file()
    assert (eval_dir / NEVER_TRAIN_MARKER).is_file()
    stub_ver = verify_asset(eval_dir)
    assert stub_ver.passed is True
    assert stub_ver.status == "sealed_stub"
    with pytest.raises(PermissionError, match="Training blocked"):
        assert_trainable_input(eval_dir)

    # If remote payload is corrupted before restore, restore_sealed_asset aborts AND keeps stub locked!
    rem_payload = remote_dest / "data" / "test_heldout.jsonl"
    good_remote_bytes = rem_payload.read_bytes()
    rem_payload.write_bytes(good_remote_bytes + b"corrupt")
    with pytest.raises(RuntimeError, match="failed SHA-256 verification"):
        restore_sealed_asset(eval_dir)
    assert (eval_dir / SEALED_MARKER).is_file()

    # Restore clean remote bytes -> restore succeeds, unlocks SEALED_ON_DRIVE.txt, keeps NEVER-TRAIN.txt!
    rem_payload.write_bytes(good_remote_bytes)
    restored = restore_sealed_asset(eval_dir)
    assert restored.passed is True
    assert restored.status == "verified"
    assert not (eval_dir / SEALED_MARKER).exists()
    assert payload_file.is_file()
    assert (eval_dir / NEVER_TRAIN_MARKER).is_file()


def test_rclone_one_way_check_failure_never_purges_local_files(tmp_path: Path) -> None:
    ds_dir = tmp_path / "train_ds"
    data_p = ds_dir / "train.jsonl"
    _write_jsonl(data_p, [{"id": "1", "prompt": "hello", "response": "world"}])
    mark_asset(ds_dir, asset_id="hello_ds", kind="datasets")

    calls: list[list[str]] = []

    def _fake_run(cmd: list[str], **_kwargs):
        calls.append(cmd)
        rc = 0 if "copy" in cmd else 3 if "lsf" in cmd else 1  # The version is new, and `rclone check --one-way` fails!
        cp = mock.Mock()
        cp.returncode = rc
        cp.stderr = "1 differences found" if rc else ""
        cp.stdout = ""
        return cp

    with (
        mock.patch("myron.contracts.data_governance.subprocess.run", side_effect=_fake_run),
        pytest.raises(RuntimeError, match="rclone check --one-way failed"),
    ):
        seal_asset(ds_dir, remote_root="drive:ml-library", purge_local_payload=True)

    assert any("copy" in c for c in calls)
    assert any("--one-way" in c for c in calls)
    assert data_p.is_file()
    assert not (ds_dir / SEALED_MARKER).exists()


def test_cli_data_subcommands_and_ceiling_cleanup(tmp_path: Path) -> None:
    ds_dir = tmp_path / "cli_ds"
    _write_jsonl(ds_dir / "train.jsonl", [{"id": "1", "prompt": "p", "response": "<think>r</think>ans"}])
    archive = tmp_path / "archive"

    assert cli_main(["data", "inspect", str(ds_dir)]) == 0
    assert (
        cli_main(
            [
                "data",
                "mark",
                str(ds_dir),
                "--id",
                "cli_ds",
                "--kind",
                "datasets",
                "--thinking-policy",
                "required",
                "--languages",
                "en,he",
            ]
        )
        == 0
    )
    assert cli_main(["data", "verify", str(ds_dir)]) == 0
    assert cli_main(["data", "seal", str(ds_dir), "--remote", str(archive), "--purge-local"]) == 0
    assert (ds_dir / SEALED_MARKER).is_file()
    assert cli_main(["data", "verify", str(ds_dir)]) == 0
    assert cli_main(["data", "restore", str(ds_dir)]) == 0
    assert (ds_dir / "train.jsonl").is_file()

    # Intermediate checkpoint cleanup under a ceiling
    run_dir = tmp_path / "run_ckpt"
    (run_dir / "best").mkdir(parents=True)
    (run_dir / "best" / "weights.pt").write_bytes(b"B" * 1024)
    (run_dir / "step_0050").mkdir()
    (run_dir / "step_0050" / "weights.pt").write_bytes(b"S" * 4096)
    assert (
        cli_main(
            [
                "data",
                "clean",
                str(tmp_path),
                "--ceiling-gib",
                "0.000001",
                "--include-intermediate-ckpts",
                "--apply",
            ]
        )
        == 0
    )
    assert not (run_dir / "step_0050").exists()
    assert (run_dir / "best" / "weights.pt").is_file()


def test_remark_inherits_protections_rejects_conflicts_and_stages_restore(tmp_path: Path) -> None:
    from myron.contracts.library_bridge import build_sha256_manifest

    # 1. Protected receipt (NEVER-TRAIN.txt, held_out=False) preserves protection & README tags on re-mark
    rec_dir = tmp_path / "protected_receipt"
    _write_jsonl(rec_dir / "metrics.jsonl", [{"arm": "0", "acc": 0.5}])
    (rec_dir / NEVER_TRAIN_MARKER).write_text("NEVER-TRAIN receipt\n", encoding="utf-8")
    build_sha256_manifest(rec_dir, asset_id="rec_1", kind="receipts", held_out=False)

    # Conflict with ephemeral_distill must fail BEFORE writing EPHEMERAL-DISTILL.txt or corrupting README
    with pytest.raises(ValueError, match="NEVER-TRAIN"):
        mark_asset(rec_dir, asset_id="rec_1", kind="receipts", ephemeral_distill=True)
    assert not (rec_dir / EPHEMERAL_DISTILL_MARKER).exists()

    man = mark_asset(rec_dir, asset_id="rec_1", kind="receipts")
    assert man["never_train"] is True
    assert man["held_out"] is False
    assert man["drive_tag"] == "NEVER-TRAIN"
    assert man["metadata"]["lifecycle"] == "protected_never_train"
    assert "| **Drive Tag** | `NEVER-TRAIN` |" in (rec_dir / "README.md").read_text(encoding="utf-8")
    assert verify_asset(rec_dir).passed is True

    # 2. Held-out eval preserves held_out=True even when re-marked without held_out=True
    ev_dir = tmp_path / "held_out_eval"
    _write_jsonl(ev_dir / "eval.jsonl", [{"id": "1", "prompt": "q", "response": "a"}])
    mark_asset(ev_dir, asset_id="ev_1", kind="evals")
    man_ev2 = mark_asset(ev_dir, asset_id="ev_1", kind="datasets")
    assert man_ev2["held_out"] is True
    assert man_ev2["never_train"] is True
    assert verify_asset(ev_dir).passed is True

    # 3. Remote MANIFEST substitution & damaged payload leave stub completely untouched and retryable
    archive_root = tmp_path / "remote_lib"
    seal_asset(rec_dir, remote_root=str(archive_root), purge_local_payload=True)
    stub_files_snapshot = sorted(p.name for p in rec_dir.iterdir())
    remote_ver_dir = archive_root / "receipts" / "rec_1" / "v1"
    good_man_bytes = (remote_ver_dir / "MANIFEST.json").read_bytes()
    good_readme_bytes = (remote_ver_dir / "README.md").read_bytes()

    # Mutate README in remote archive and rebuild remote MANIFEST (changed manifest SHA!)
    (remote_ver_dir / "README.md").write_text("# Tampered remote README\n", encoding="utf-8")
    build_sha256_manifest(remote_ver_dir, asset_id="rec_1", kind="receipts", held_out=False)
    with pytest.raises(RuntimeError, match="pinned SEALED_ON_DRIVE.txt"):
        restore_sealed_asset(rec_dir)
    assert sorted(p.name for p in rec_dir.iterdir()) == stub_files_snapshot
    assert not (rec_dir / "metrics.jsonl").exists()

    # Restore original remote MANIFEST & README -> retry succeeds cleanly!
    (remote_ver_dir / "README.md").write_bytes(good_readme_bytes)
    (remote_ver_dir / "MANIFEST.json").write_bytes(good_man_bytes)
    restored = restore_sealed_asset(rec_dir)
    assert restored.passed is True
    assert (rec_dir / "metrics.jsonl").is_file()

    # 4. Top-K shard dir with DONE.json sidecar stamps & verifies sidecar SHA-256
    shard_dir = tmp_path / "shards_with_done"
    _make_toy_shard_dir(shard_dir)
    (shard_dir / "DONE.json").write_text('{"status": "complete"}\n', encoding="utf-8")
    mark_asset(shard_dir, asset_id="s_done", kind="datasets", ephemeral_distill=True)
    assert verify_asset(shard_dir).passed is True
    (shard_dir / "DONE.json").write_text('{"status": "mutated"}\n', encoding="utf-8")
    assert verify_asset(shard_dir).passed is False


def test_duplicate_version_and_extra_archive_file_preserve_both_copies(tmp_path: Path) -> None:
    ds = tmp_path / "ds_v1"
    _write_jsonl(ds / "train.jsonl", [{"id": "1", "prompt": "a", "response": "b"}])
    mark_asset(ds, asset_id="imm_ds", kind="datasets", version="v1")
    archive = tmp_path / "archive"

    # Initial seal without purge
    seal_asset(ds, remote_root=str(archive), purge_local_payload=False)
    rem_v1 = archive / "datasets" / "imm_ds" / "v1"

    # Extra file on archive must reject purge-seal and preserve BOTH local train.jsonl and remote leftover.txt
    leftover = rem_v1 / "leftover.txt"
    leftover.write_text("do not delete\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Immutable archive target"):
        seal_asset(ds, remote_root=str(archive), purge_local_payload=True)
    assert (ds / "train.jsonl").is_file()
    assert not (ds / SEALED_MARKER).exists()
    assert leftover.is_file()

    # Remove leftover -> idempotent same-version rerun with purge_local_payload=True succeeds & restores cleanly
    leftover.unlink()
    rec = seal_asset(ds, remote_root=str(archive), purge_local_payload=True)
    assert rec.purged_local_payload is True
    assert restore_sealed_asset(ds).passed is True
    assert (ds / "train.jsonl").is_file()


@pytest.mark.parametrize("field", ["role", "split"])
@pytest.mark.parametrize(
    "name",
    [
        "val",
        "valid",
        "validation",
        "validate",
        "eval",
        "test",
        "dev",
        "calibrate",
        "reserved",
        "confirmation",
        "calibration",
        "development",
        "evaluation",
    ],
)
def test_training_rejects_evaluation_roles_even_with_a_fit_tag(
    tmp_path: Path, field: str, name: str
) -> None:
    path = tmp_path / "speech.jsonl"
    labels = {"split": "fit", "role": "train", field: f" {name.upper()} "}
    _write_jsonl(
        path, [{"text": "טקסט לדוגמה", "split": "fit"}, {"text": "excluded", **labels}]
    )
    with pytest.raises(PermissionError, match="speech.jsonl:2") as failure:
        assert_trainable_input(path)
    assert "excluded" not in str(failure.value)
    assert inspect_asset_content(path).row_level_blocked_rows == 1


@pytest.mark.parametrize("field", ["split", "role"])
@pytest.mark.parametrize(
    "name",
    [
        "confirmation",
        "calibration",
        "development",
        "evaluation",
        "evals",
        "held_out",
        "heldout",
        "benchmark",
        "never_train",
        "reserved",
    ],
)
def test_protected_roles_reach_both_audits(
    tmp_path: Path, field: str, name: str
) -> None:
    from myron.contracts.jsonl_audit import run_leak_audit
    from myron.contracts.leak_guard import LeakageGuard

    train = {"group_id": "one", "split": "fit", "audio_md5": "1" * 32}
    held = {"group_id": "two", field: f" {name.upper()} ", "audio_md5": "2" * 32}
    guard = LeakageGuard()
    assert guard.audit_rows([train, held]).passed
    repeated = {**held, "group_id": "one", "audio_md5": "1" * 32}
    for rows in ([train, repeated], [repeated, train]):
        result = guard.audit_rows(rows)
        assert not result.passed
        assert result.train_val_group_overlap == result.pcm_md5_hits == 1

    # Opposing assignments within one row are invalid, even without a second group.
    conflict = {"role": "train", "split": "fit", **held}
    bad = guard.audit_rows([conflict])
    assert not bad.passed and bad.never_train_marker_found
    assert bad.train_val_group_overlap == bad.pcm_md5_hits == 0

    a, b = tmp_path / "train.jsonl", tmp_path / "eval.jsonl"
    _write_jsonl(a, [train])
    _write_jsonl(b, [{"group_id": "other", "role": name, "never_train": True}])
    assert run_leak_audit([a], [b]).passed
    _write_jsonl(a, [train, conflict])
    report = run_leak_audit([a], [b])
    assert report.total_rows == 2
    assert not report.passed and report.never_train_marker_found
    assert report.train_val_group_overlap == report.exact_text_hits == 0


@pytest.mark.parametrize(
    "tag",
    [
        {"held_out": True},
        {"never_train": True},
        {"drive_tag": " never-train "},
        {"drive_tag": "Never Train"},
        {"drive_tag": "HELD-OUT / NEVER TRAIN"},
    ],
)
def test_both_audits_respect_protection_markers(tmp_path: Path, tag: dict) -> None:
    from myron.contracts.jsonl_audit import run_leak_audit
    from myron.contracts.leak_guard import LeakageGuard

    row = {"split": "fit", "group_id": "a", **tag}
    source = tmp_path / "part.jsonl"
    _write_jsonl(source, [row])
    with pytest.raises(PermissionError):
        assert_trainable_input(source)
    evaluation = tmp_path / "independent.jsonl"
    _write_jsonl(evaluation, [{"group_id": "b"}])
    for report in (
        LeakageGuard().audit_rows([row]),
        run_leak_audit([source], [evaluation]),
    ):
        assert not report.passed and report.never_train_marker_found


def test_original_role_vocabulary_import_is_shared() -> None:
    from myron.contracts import data_governance, leak_guard

    assert data_governance.HELD_OUT_SPLITS is leak_guard.HELD_OUT_SPLITS


def test_only_exact_labels_exclude_rows(tmp_path: Path) -> None:
    from myron.contracts.jsonl_audit import run_leak_audit
    from myron.contracts.leak_guard import LeakageGuard

    rows = [
        {"role": "user", "text": "evaluation"},
        {"role": "confirmation_request", "text": "check"},
        {"role": "development-team", "text": "plan"},
        {"split": "fit", "role": "assistant", "group_id": "one"},
    ]
    train, test = tmp_path / "train.jsonl", tmp_path / "test.jsonl"
    _write_jsonl(train, rows)
    _write_jsonl(test, [{"role": "confirmation", "group_id": "two"}])
    assert_trainable_input(train)
    assert run_leak_audit([train], [test]).passed
    guard = LeakageGuard()
    assert guard.audit_rows(rows).passed
    for tag in (
        {"split": "train", "role": "assistant"},
        {"role": "fit", "split": "other"},
    ):
        assert (
            guard.audit_rows(
                [{"group_id": "one", **tag}, {"group_id": "one", "split": "dev"}]
            ).train_val_group_overlap
            == 1
        )


@pytest.mark.parametrize("suffix", [".rows", ".ROWS", ".ndjson", ".jsonl"])
def test_speech_row_files_use_the_same_protections(tmp_path: Path, suffix: str) -> None:
    root = tmp_path / "speech"
    path = root / "data" / ("part" + suffix)
    good = {"text": "משפט קצר", "role": "fit", "held_out": False, "split": "train"}
    _write_jsonl(path, [good, {"text": "ignored", "never_train": True}])
    with pytest.raises(PermissionError, match="held_out/never_train"):
        assert_trainable_input(path, verify_hashes=False)
    with pytest.raises(PermissionError, match="held_out/never_train"):
        assert_trainable_input(root)
    report = inspect_asset_content(root)
    assert (report.total_rows, report.row_level_blocked_rows) == (2, 1)
    with pytest.raises(ValueError, match="held_out/never_train"):
        mark_asset(root, asset_id="mixed", kind="datasets")
    assert not (root / "MANIFEST.json").exists()
    mark_asset(root, asset_id="dev", kind="evals")
    assert verify_asset(root).passed
    with pytest.raises(PermissionError):
        assert_trainable_input(path)


def test_fit_speech_and_chat_roles_are_usable(tmp_path: Path) -> None:
    path = tmp_path / "data" / "train.rows"
    chat = {"role": "user", "messages": [{"role": "assistant", "content": "example"}]}
    _write_jsonl(path, [chat, {"role": "fit", "split": "train", "text": "שלום", "language": "he"}])
    inspect = inspect_asset_content(tmp_path)
    assert (inspect.total_rows, inspect.row_level_blocked_rows) == (2, 0)
    mark_asset(tmp_path, asset_id="speech", kind="datasets")
    assert verify_asset(tmp_path).passed
    assert_trainable_input(path)
    assert_trainable_input(tmp_path)


@pytest.mark.parametrize("role", ["reserved", "confirmation"])
def test_signed_trainable_metadata_cannot_hide_a_reserved_record(tmp_path: Path, role: str) -> None:
    from myron.contracts.library_bridge import build_sha256_manifest

    path = tmp_path / "data" / "part.rows"
    _write_jsonl(path, [{"text": "example", "role": role}])
    build_sha256_manifest(
        tmp_path,
        asset_id="prior",
        kind="datasets",
        metadata={"lifecycle": "trainable_dataset", "thinking": {"has_thinking": False}},
    )
    report = verify_asset(tmp_path)
    assert not report.passed and any("held_out/never_train" in e for e in report.errors)
    with pytest.raises(PermissionError, match="held_out/never_train"):
        assert_trainable_input(tmp_path)


@pytest.mark.parametrize("bad", ["[]", "false", "{"])
def test_training_requires_valid_objects_in_row_files(tmp_path: Path, bad: str) -> None:
    path = tmp_path / "part.rows"
    path.write_text('\n{"role": "fit"}\n' + bad + '\n', encoding="utf-8")
    with pytest.raises(ValueError, match="part.rows:3"):
        assert_trainable_input(path)
    with pytest.raises(ValueError, match="part.rows:3"):
        inspect_asset_content(tmp_path)


@pytest.mark.parametrize("cached", [True, False])
def test_training_guard_preserves_nested_protection(tmp_path: Path, cached: bool) -> None:
    from myron.contracts.library_bridge import build_sha256_manifest

    protected = tmp_path / "protected"
    path = protected / "data" / "train.rows"
    _write_jsonl(path, [{"role": "fit", "text": "sample"}])
    (protected / NEVER_TRAIN_MARKER).write_text("Reserved for review", encoding="utf-8")
    assert inspect_asset_content(tmp_path).total_rows == 1
    with pytest.raises(PermissionError):
        assert_trainable_input(tmp_path)
    meta = {"thinking": {"has_thinking": False}} if cached else {}
    build_sha256_manifest(tmp_path, asset_id="legacy", kind="datasets", metadata=meta)
    assert not verify_asset(tmp_path).passed
    with pytest.raises((ValueError, PermissionError), match="protected"):
        mark_asset(tmp_path, asset_id="mislabelled", kind="datasets")
    mark_asset(tmp_path, asset_id="audit", kind="evals")
    assert verify_asset(tmp_path).passed


def test_directory_training_checks_do_not_read_the_manifest_per_shard(tmp_path: Path) -> None:
    from myron.contracts import data_governance

    for i in range(32):
        _write_jsonl(tmp_path / "data" / f"{i}.rows", [{"role": "fit"}])
    mark_asset(tmp_path, asset_id="many", kind="datasets")
    with mock.patch.object(data_governance, "training_blocked", wraps=data_governance.training_blocked) as check:
        assert_trainable_input(tmp_path)
        assert check.call_count <= 2


@pytest.mark.parametrize("field", ["held_out", "never_train"])
def test_numeric_speech_exclusions_block_training(tmp_path: Path, field: str) -> None:
    path = tmp_path / "speech.rows"
    _write_jsonl(path, [{field: 0}, {field: 1}])
    assert inspect_asset_content(path).row_level_blocked_rows == 1
    with pytest.raises(PermissionError, match="speech.rows:2"):
        assert_trainable_input(path)


def test_row_guard_hides_invalid_record_content(tmp_path: Path) -> None:
    path = tmp_path / "speech.ndjson"
    path.write_bytes(b'{"text": "do not include this in errors"}\n{"id": "\xff"}\n')
    with pytest.raises(ValueError, match=r"speech.ndjson:2: invalid JSON record$"):
        assert_trainable_input(path)


@pytest.mark.parametrize("filename", ["batch.jsonl", "batch.rows", "batch.ndjson", "batch.json", "batch.txt", "batch"])
def test_explicit_train_file_contract_blocks_held_out_across_all_filenames(
    tmp_path: Path, filename: str
) -> None:
    from myron.data import load_jsonl_rows

    path = tmp_path / filename
    clean_row = {"held_out": False, "messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
    _write_jsonl(path, [clean_row])
    assert_trainable_input(path)
    assert len(load_jsonl_rows(path)) == 1

    blocked_row = {**clean_row, "held_out": True}
    _write_jsonl(path, [blocked_row])
    with pytest.raises(PermissionError, match="held_out/never_train"):
        assert_trainable_input(path)

    path.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected JSON object"):
        assert_trainable_input(path)
    with pytest.raises(ValueError, match="expected JSON object"):
        load_jsonl_rows(path)
