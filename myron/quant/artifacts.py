"""Streaming integrity checks for large quantized artifacts."""

import hashlib
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def verify_file(path: Path, record: dict) -> dict:
    before = path.stat()
    digest = sha(path)
    after = path.stat()
    if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns) != (
        after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns
    ):
        raise ValueError(f"Changed during read: {path}")
    if digest != record["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return {
        "file": str(path),
        "sha256": digest,
        "file_bytes": after.st_size,
        "mtime_ns": after.st_mtime_ns,
    }
