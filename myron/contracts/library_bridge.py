"""SHA-256 MANIFEST.json builder compatible with drive:ml-library/<kind>/<id>/<version>/."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Mapping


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
    if held_out and not (asset_dir / "NEVER-TRAIN.txt").exists():
        raise ValueError("Held-out eval assets must include NEVER-TRAIN.txt before sealing")

    files_list = []
    total_bytes = 0
    for p in sorted(asset_dir.rglob("*")):
        if not p.is_file() or p.name == "MANIFEST.json":
            continue
        rel = p.relative_to(asset_dir).as_posix()
        sz = p.stat().st_size
        total_bytes += sz
        files_list.append({"path": rel, "bytes": sz, "sha256": sha256_file(p)})

    manifest: dict[str, Any] = {
        "id": asset_id,
        "kind": kind,
        "version": version,
        "held_out": held_out,
        "never_train": held_out,
        "drive_tag": "NEVER-TRAIN" if held_out else "TRAINABLE",
        "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_bytes": total_bytes,
        "file_count": len(files_list),
        "metadata": dict(metadata or {}),
        "files": files_list,
    }
    (asset_dir / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    return manifest


def verify_sha256_manifest(asset_dir: Path) -> tuple[bool, list[str]]:
    """Verify every file recorded in MANIFEST.json matches its size and SHA-256 digest on disk."""
    manifest_path = asset_dir / "MANIFEST.json"
    if not manifest_path.exists():
        return False, ["Missing MANIFEST.json"]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors: list[str] = []
    if manifest.get("held_out") and not (asset_dir / "NEVER-TRAIN.txt").exists():
        errors.append("Held-out asset missing NEVER-TRAIN.txt")

    for entry in manifest.get("files", []):
        rel = entry["path"]
        target = asset_dir / rel
        if not target.exists():
            errors.append(f"Missing file: {rel}")
            continue
        actual_sz = target.stat().st_size
        if actual_sz != int(entry["bytes"]):
            errors.append(f"Size mismatch for {rel}: expected {entry['bytes']}, got {actual_sz}")
        actual_sha = sha256_file(target)
        if actual_sha != entry["sha256"]:
            errors.append(f"SHA-256 mismatch for {rel}: expected {entry['sha256']}, got {actual_sha}")

    return len(errors) == 0, errors
