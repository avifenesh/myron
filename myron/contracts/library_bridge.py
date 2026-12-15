"""SHA-256 MANIFEST.json builder compatible with drive:ml-library/<kind>/<id>/<version>/."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def sha256_file(path: Path, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def build_sha256_manifest(
    asset_dir: Path,
    asset_id: str,
    kind: str,
    version: str = "v1",
    held_out: bool = False,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if kind in ("eval", "evals") and not held_out:
        raise ValueError("Eval assets must be held out")
    if (asset_dir / "SEALED_ON_DRIVE.txt").exists():
        raise ValueError("Restore the complete asset before sealing")
    marker = asset_dir / "NEVER-TRAIN.txt"
    if marker.is_symlink() or (marker.exists() and not marker.is_file()):
        raise ValueError("NEVER-TRAIN.txt must be a regular file")
    never_train = marker.is_file()
    # Receipts and failed mixtures can forbid training without being held-out evaluations.
    if not never_train and (held_out or training_blocked(asset_dir)):
        raise ValueError("Protected assets must include NEVER-TRAIN.txt before sealing")

    files_list = []
    total_bytes = 0
    for rel, p in sorted(_payload(asset_dir, flat=True).items()):
        sz = p.stat().st_size
        total_bytes += sz
        files_list.append({"path": rel, "bytes": sz, "sha256": sha256_file(p)})

    if not any(item["path"] != "NEVER-TRAIN.txt" for item in files_list):
        raise ValueError("Cannot seal an empty payload")
    manifest: dict[str, Any] = {
        "id": asset_id,
        "kind": kind,
        "version": version,
        "held_out": held_out,
        "never_train": never_train,
        "drive_tag": "NEVER-TRAIN" if never_train else "TRAINABLE",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_bytes": total_bytes,
        "file_count": len(files_list),
        "metadata": dict(metadata or {}),
        "files": files_list,
    }
    (asset_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return manifest


def _protected(entry: dict) -> bool:
    return bool(
        entry.get("held_out")
        or entry.get("never_train")
        or entry.get("kind") in ("eval", "evals")
        or entry.get("drive_tag") in ("NEVER-TRAIN", "NEVER TRAIN", "HELD-OUT / NEVER TRAIN")
    )


def training_blocked(path: Path) -> bool:
    """Look above data shards, including both the named path and the target of a symlink."""
    checked: set[Path] = set()
    for start in (path.absolute(), path.resolve()):
        for parent in (start, *start.parents):
            if parent in checked:
                continue
            checked.add(parent)
            if (parent / "SEALED_ON_DRIVE.txt").exists():
                return True
            marker = parent / "NEVER-TRAIN.txt"
            if marker.exists() or marker.is_symlink():
                return True
            manifest = parent / "MANIFEST.json"
            if manifest.is_file():
                try:
                    doc = json.loads(manifest.read_text(encoding="utf-8"))
                    entry = doc.get("registry_entry", doc)
                    if not isinstance(entry, dict) or _protected(entry):
                        return True
                except (ValueError, OSError, AttributeError):
                    return True
    return False


def _raise_walk_error(error: OSError) -> None:
    raise error


def _payload(root: Path, *, flat: bool) -> dict[str, Path]:
    """Inventory actual files without opening links or following paths from a manifest."""
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Missing or linked payload directory")
    files = {}
    for base, dirs, names in os.walk(root, onerror=_raise_walk_error):
        for name in dirs:
            if (Path(base) / name).is_symlink():
                raise ValueError(f"Linked payload directory: {name}")
        for name in names:
            path = Path(base) / name
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Non-regular payload file: {name}")
            if flat and path == root / "MANIFEST.json":
                continue
            files[path.relative_to(root).as_posix()] = path
    return files


def _check_metadata(asset_dir: Path, doc: dict) -> tuple[dict, bool]:
    nested = "registry_entry" in doc or "manifest" in doc
    if nested:
        if "files" in doc:
            raise ValueError("Ambiguous manifest formats")
        entry, man = doc["registry_entry"], doc["manifest"]
        if not isinstance(entry, dict) or not isinstance(man, dict):
            raise ValueError("Invalid library manifest")
        if not entry["id"] or entry["id"] != man["asset"]:
            raise ValueError("Asset ID mismatch")
        summary = entry["manifest"]
        # training-library/tools/library.py hashes the pretty-printed inner document.
        raw = (json.dumps(man, indent=1, ensure_ascii=False) + "\n").encode("utf-8")
        if hashlib.sha256(raw).hexdigest() != summary["sha256"]:
            raise ValueError("Embedded manifest SHA-256 mismatch")
        if any(summary[k] != man[k] or type(summary[k]) is not int for k in ("n_files", "total_bytes")):
            raise ValueError("Registry manifest counts disagree")
    else:
        entry = man = doc

    if type(entry["held_out"]) is not bool or type(entry["never_train"]) is not bool:
        raise ValueError("Invalid training flags")
    if entry["kind"] in ("eval", "evals") and not entry["held_out"]:
        raise ValueError("Eval asset must be held out")
    marker = asset_dir / "NEVER-TRAIN.txt"
    if _protected(entry) or marker.exists() or marker.is_symlink():
        if not entry["never_train"] or entry.get("drive_tag") != "NEVER-TRAIN":
            raise ValueError("Inconsistent NEVER-TRAIN flags")
        if marker.is_symlink() or not marker.is_file():
            raise ValueError("Protected asset missing NEVER-TRAIN.txt")

    count = man["n_files" if nested else "file_count"]
    if not isinstance(man["files"], list) or not man["files"]:
        raise ValueError("Missing or empty payload list")
    if not nested and all(item["path"] == "NEVER-TRAIN.txt" for item in man["files"]):
        raise ValueError("Missing payload beyond the marker")
    if type(count) is not int or count != len(man["files"]):
        raise ValueError("Manifest file count mismatch")
    return man, nested


def verify_sha256_manifest(asset_dir: Path) -> tuple[bool, list[str]]:
    """Check a Myron seal or a complete library export. The manifest itself must be trusted."""
    manifest_path = asset_dir / "MANIFEST.json"
    errors: list[str] = []
    try:
        if manifest_path.is_symlink() or not manifest_path.is_file():
            return False, ["Missing or linked MANIFEST.json"]
        doc = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise TypeError("Expected a manifest object")
        man, nested = _check_metadata(asset_dir, doc)
        files = _payload(asset_dir / "data" if nested else asset_dir, flat=not nested)
        seen: set[str] = set()
        total = 0
        for entry in man["files"]:
            rel = entry["path"]
            size = entry["bytes"]
            if not isinstance(rel, str) or rel in seen:
                raise ValueError("Invalid or duplicate payload path")
            if type(size) is not int or size < 0:
                raise ValueError(f"Invalid file size for {rel}")
            seen.add(rel)
            total += size
            target = files.get(rel)
            if target is None:
                errors.append(f"Missing file: {rel}")
            elif target.stat().st_size != size:
                errors.append(f"Size mismatch for {rel}")
            elif sha256_file(target) != entry["sha256"]:
                errors.append(f"SHA-256 mismatch for {rel}")
        if type(man["total_bytes"]) is not int or total != man["total_bytes"]:
            errors.append("Manifest byte count mismatch")
        for rel in sorted(files.keys() - seen):
            errors.append(f"Unlisted file: {rel}")
    except (KeyError, TypeError, ValueError, OSError) as exc:
        errors.append(f"Invalid MANIFEST.json or payload: {exc}")
    return not errors, errors
