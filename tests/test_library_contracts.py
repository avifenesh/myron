"""The library exports a nested, data-relative manifest. Myron seals flat directories."""

import hashlib
import json
from pathlib import Path

import pytest

from myron.cli import run_leak_audit
from myron.contracts import LeakageGuard, build_sha256_manifest, verify_sha256_manifest
from myron.contracts.library_bridge import training_blocked


def _seal(root: Path, doc: dict) -> None:
    inner = doc["manifest"]
    raw = (json.dumps(inner, indent=1, ensure_ascii=False) + "\n").encode()
    doc["registry_entry"]["manifest"] = {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "n_files": inner["n_files"],
        "total_bytes": inner["total_bytes"],
    }
    (root / "MANIFEST.json").write_text(json.dumps(doc), encoding="utf-8")


@pytest.fixture
def exported(tmp_path):
    root = tmp_path / "version"
    data = root / "data" / "shard"
    data.mkdir(parents=True)
    (root / "NEVER-TRAIN.txt").write_text("held out")
    (root / "README.md").write_text("library fixture")
    payload = b'{"text": "marker probe"}\n'
    (data / "a.jsonl").write_bytes(payload)
    doc = {
        "registry_entry": {
            "id": "éval",
            "held_out": True,
            "never_train": True,
            "kind": "eval",
            "drive_tag": "NEVER-TRAIN",
        },
        "manifest": {
            "asset": "éval",
            "n_files": 1,
            "total_bytes": len(payload),
            "files": [
                {
                    "path": "shard/a.jsonl",
                    "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
            ],
        },
    }
    _seal(root, doc)
    assert verify_sha256_manifest(root) == (True, [])
    return root, doc


@pytest.mark.parametrize(
    "mutation",
    [
        "missing",
        "same_length",
        "size",
        "extra",
        "marker",
        "marker_dir",
        "digest",
        "count",
        "bytes",
        "duplicate",
        "traversal",
        "absolute",
        "invalid_size",
        "malformed",
        "conflict",
        "empty",
        "id",
        "symlink",
        "directory_link",
        "ambiguous",
        "flag",
        "tag",
        "bad_summary",
    ],
)
def test_nested_export_rejects_damage(exported, mutation):
    root, doc = exported
    data = root / "data"
    target = data / "shard/a.jsonl"
    marker = root / "NEVER-TRAIN.txt"
    man = doc["manifest"]
    info = doc["registry_entry"]
    rec = man["files"][0]
    if mutation == "missing":
        target.unlink()
    elif mutation == "same_length":
        target.write_bytes(b"x" * target.stat().st_size)
    elif mutation == "size":
        target.write_bytes(b"x")
    elif mutation == "extra":
        (data / "other").touch()
    elif mutation in ("marker", "marker_dir"):
        marker.unlink()
        if mutation == "marker_dir":
            marker.mkdir()
    elif mutation == "symlink":
        target.rename(root / "outside")
        target.symlink_to(root / "outside")
    elif mutation == "directory_link":
        (data / "shard").rename(root / "outside")
        (data / "shard").symlink_to(root / "outside", target_is_directory=True)
    elif mutation == "invalid_size":
        rec["bytes"] = True
    elif mutation == "count":
        man["n_files"] = 2
    elif mutation == "bytes":
        man["total_bytes"] += 1
    elif mutation == "duplicate":
        man["files"].append(rec)
        man["n_files"] = 2
        man["total_bytes"] *= 2
    elif mutation == "traversal":
        rec["path"] = "../data/shard/a.jsonl"
    elif mutation == "absolute":
        rec["path"] = str(target)
    elif mutation == "malformed":
        man["files"] = [None]
    elif mutation == "empty":
        man.update(files=[], total_bytes=0, n_files=0)
    elif mutation == "id":
        info["id"] = "different"
    elif mutation == "ambiguous":
        doc["files"] = []
    elif mutation == "conflict":
        info["never_train"] = False
    elif mutation == "flag":
        info["held_out"] = False
    elif mutation == "tag":
        info["drive_tag"] = "TRAINABLE"
    _seal(root, doc)
    if mutation in ("digest", "bad_summary"):
        if mutation == "digest":
            man["extra"] = 1
        else:
            info["manifest"]["total_bytes"] = 0
        (root / "MANIFEST.json").write_text(json.dumps(doc))
    ok, errors = verify_sha256_manifest(root)
    assert not ok and errors


@pytest.mark.parametrize("contents", ["", "{x", "null", "[]", "{}", '{"files":[]}', '{"manifest":{}}'])
def test_malformed_never_passes(tmp_path, contents):
    (tmp_path / "MANIFEST.json").write_text(contents)
    ok, errors = verify_sha256_manifest(tmp_path)
    assert not ok and errors


def test_native_seal_and_nested_payload(tmp_path):
    path = tmp_path / "data"
    path.mkdir()
    payload = path / "MANIFEST.json"
    payload.write_text("{}")
    build_sha256_manifest(tmp_path, "train", "dataset")
    assert verify_sha256_manifest(tmp_path) == (True, [])
    assert not training_blocked(path)
    payload.write_text("[]")
    assert not verify_sha256_manifest(tmp_path)[0]


def test_marker_in_ancestor_and_symlink(exported, tmp_path):
    root, _ = exported
    shard = root / "data/shard/a.jsonl"
    alias = tmp_path / "alias.jsonl"
    alias.symlink_to(shard)
    evaluation = tmp_path / "eval.jsonl"
    evaluation.write_text('{"prompt":"unrelated"}\n')
    for path in (shard, alias):
        receipt = run_leak_audit([path], [evaluation])
        assert not receipt.passed and receipt.never_train_marker_found
    api = LeakageGuard().audit_rows([{"text": "marker probe"}], dataset_dir=shard.parent)
    assert not api.passed and api.never_train_marker_found
    assert not training_blocked(tmp_path / "sibling")
    (root / "NEVER-TRAIN.txt").unlink()
    assert training_blocked(shard)  # Metadata still declares it held out.
    (root / "MANIFEST.json").unlink()
    (root / "NEVER-TRAIN.txt").touch()
    assert training_blocked(shard)  # Marker alone suffices.


def test_empty_or_mislabeled_seal(tmp_path):
    with pytest.raises(ValueError):
        build_sha256_manifest(tmp_path, "missing", "dataset")
    (tmp_path / "a").touch()
    with pytest.raises(ValueError):
        build_sha256_manifest(tmp_path, "eval", "eval")
    (tmp_path / "NEVER-TRAIN.txt").touch()
    build_sha256_manifest(tmp_path, "eval", "eval", held_out=True)
    assert verify_sha256_manifest(tmp_path)[0]
    assert training_blocked(tmp_path)
