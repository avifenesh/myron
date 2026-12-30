"""Tests for format-aware `scrump` secret scanning and zero-dependency Python fallback."""

from __future__ import annotations

import io
import os
import stat
import tarfile
from pathlib import Path

import pytest

from myron.contracts.data_governance import mark_asset, scan_for_secrets
from myron.contracts.secret_scan import resolve_scrump_binary


def _synthetic_gh_pat() -> str:
    return "ghp_" + ("A1b2C3d4" * 9)


def _synthetic_hf_token() -> str:
    return "hf_" + ("Z9y8X7w6" * 4)


def test_python_fallback_when_scrump_disabled_or_absent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MYRON_SCRUMP_BIN", "0")
    assert resolve_scrump_binary() is None

    ds = tmp_path / "ds"
    ds.mkdir()
    tok = _synthetic_hf_token()
    (ds / "rows.jsonl").write_text(f'{{"prompt": "k={tok}", "response": "ok"}}\n', encoding="utf-8")
    (ds / "clean.md").write_text("# Clean\n", encoding="utf-8")

    clean, hits = scan_for_secrets(ds)
    assert not clean
    assert hits == ["rows.jsonl:1:huggingface_token"]
    assert all(tok not in h for h in hits)


def test_auto_discovery_falls_back_cleanly_when_no_binary_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("MYRON_SCRUMP_BIN", raising=False)
    monkeypatch.setattr("myron.contracts.secret_scan.shutil.which", lambda _name: None)
    monkeypatch.setattr("myron.contracts.secret_scan.Path.home", lambda: tmp_path / "empty_home")
    assert resolve_scrump_binary() is None

    clean_file = tmp_path / "ok.jsonl"
    clean_file.write_text('{"prompt": "hi", "response": "there"}\n', encoding="utf-8")
    assert scan_for_secrets(clean_file) == (True, [])


def test_explicit_missing_or_failing_scrump_fails_closed(tmp_path: Path) -> None:
    target = tmp_path / "clean.txt"
    target.write_text("hello world\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="not executable"):
        scan_for_secrets(target, scrump_bin=tmp_path / "missing_scrump")

    broken = tmp_path / "broken_scrump.sh"
    broken.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    broken.chmod(broken.stat().st_mode | stat.S_IEXEC)

    ok_file, file_hits = scan_for_secrets(target, scrump_bin=broken)
    assert not ok_file
    assert file_hits == ["clean.txt:0:scrump_error:exit_1"]

    ok_dir, dir_hits = scan_for_secrets(tmp_path, scrump_bin=broken)
    assert not ok_dir
    assert any("scrump_error:exit_1" in h for h in dir_hits)


@pytest.mark.skipif(
    resolve_scrump_binary() is None,
    reason="scrump binary not installed on this host",
)
def test_real_scrump_detects_nested_archive_and_record_batches_without_leaking_values(
    tmp_path: Path,
) -> None:
    scrump_exe = resolve_scrump_binary()
    assert scrump_exe is not None and os.access(scrump_exe, os.X_OK)

    pat = _synthetic_gh_pat()
    # 1. Nested tar.gz archive containing a secret member.
    arc_dir = tmp_path / "archive_only"
    arc_dir.mkdir()
    (arc_dir / "README.md").write_text("# Clean metadata\n", encoding="utf-8")
    tar_path = arc_dir / "capture.tar.gz"
    secret_bytes = f"Authorization: token {pat}\n".encode("utf-8")
    with tarfile.open(tar_path, "w:gz") as tf:
        info = tarfile.TarInfo(name="nested/trace.txt")
        info.size = len(secret_bytes)
        tf.addfile(info, io.BytesIO(secret_bytes))

    # Without scrump, the built-in patterns read the archive member:
    ok_no_scrump, hits_no_scrump = scan_for_secrets(arc_dir, use_scrump=False)
    assert not ok_no_scrump
    assert hits_no_scrump == ["capture.tar.gz:1:github_token (nested/trace.txt)"]

    # With scrump, format-aware tar scanning catches the nested member and blocks mark_asset:
    ok_scrump, hits_scrump = scan_for_secrets(arc_dir, use_scrump=True)
    assert not ok_scrump
    assert any(h.startswith("capture.tar.gz:scrump:github") for h in hits_scrump)
    assert all(pat not in h for h in hits_scrump)

    with pytest.raises(ValueError, match="capture.tar.gz:scrump:github"):
        mark_asset(arc_dir, asset_id="nested_leak", kind="datasets")

    # 2. Multi-file record batch with embedded 0x1E inside an earlier file preserves exact file index.
    batch_dir = tmp_path / "record_batch"
    batch_dir.mkdir()
    (batch_dir / "01_has_rs.txt").write_bytes(b"first\x1esecond\x1ethird clean\n")
    (batch_dir / "02_leaked.env").write_text(f"GH_TOKEN={pat}\n", encoding="utf-8")
    (batch_dir / "03_clean.jsonl").write_text('{"prompt": "ok"}\n', encoding="utf-8")

    ok_batch, batch_hits = scan_for_secrets(batch_dir, use_scrump=True)
    assert not ok_batch
    assert any(h.startswith("02_leaked.env:scrump:github") for h in batch_hits)
    assert not any(h.startswith("01_has_rs.txt") or h.startswith("03_clean.jsonl") for h in batch_hits)
    assert all(pat not in h for h in batch_hits)


@pytest.mark.skipif(
    resolve_scrump_binary() is None,
    reason="scrump binary not installed on this host",
)
def test_protocolsio_sha256_preimage_witness_passes_while_real_credential_stays_blocked(
    tmp_path: Path,
) -> None:
    import hashlib
    import json

    from myron.contracts.data_governance import verify_asset

    pkg = tmp_path / "study_eval_pkg"
    (pkg / "protocols").mkdir(parents=True)
    plan_bytes = b"# Synthetic study analysis plan\n"
    (pkg / "protocols" / "Analysis-plan.md").write_bytes(plan_bytes)
    plan_sha = hashlib.sha256(plan_bytes).hexdigest()

    (pkg / "records").mkdir(parents=True)
    reanalysis = pkg / "records" / "reanalysis.json"
    reanalysis.write_text(
        json.dumps({"protocols": {"Analysis-plan.md": plan_sha}}, indent=2) + "\n",
        encoding="utf-8",
    )
    (pkg / "eval.jsonl").write_text('{"id": "1", "prompt": "q", "response": "a"}\n', encoding="utf-8")

    # 1. In-package file preimage witness proves the 64-hex digest is a SHA-256 checksum, not a key.
    assert scan_for_secrets(pkg, use_scrump=True) == (True, [])
    mark_asset(pkg, asset_id="syn_study_eval", kind="evals")
    ver = verify_asset(pkg, check_secrets=True)
    assert ver.passed and ver.secret_findings == []

    # 2. A 64-hex token without a preimage file on disk still triggers protocolsio__keypat!
    unbacked_token = hashlib.sha256(b"not-a-file-in-this-asset-credential").hexdigest()
    leaked_pkg = tmp_path / "leaked_protocolsio_pkg"
    (leaked_pkg / "records").mkdir(parents=True)
    (leaked_pkg / "records" / "reanalysis.json").write_text(
        json.dumps({"protocols": {"Analysis-plan.md": unbacked_token}}, indent=2) + "\n",
        encoding="utf-8",
    )
    ok_unbacked, unbacked_hits = scan_for_secrets(leaked_pkg, use_scrump=True)
    assert not ok_unbacked
    assert "records/reanalysis.json:scrump:protocolsio__keypat" in unbacked_hits
    assert all(unbacked_token not in h for h in unbacked_hits)

    # 3. Co-locating a real/unbacked protocols.io credential with a witnessed SHA-256 fails closed!
    reanalysis.write_text(
        json.dumps(
            {
                "protocols": {"Analysis-plan.md": plan_sha},
                "protocols_io_token": unbacked_token,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    ok_mixed, mixed_hits = scan_for_secrets(pkg, use_scrump=True)
    assert not ok_mixed
    assert "records/reanalysis.json:scrump:protocolsio__keypat" in mixed_hits
    assert all(unbacked_token not in h for h in mixed_hits)
