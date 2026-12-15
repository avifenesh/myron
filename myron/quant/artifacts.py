"""Streaming integrity checks for large quantized artifacts."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _identity(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def verify_file(path: Path, record: dict) -> dict:
    before = _identity(path)
    digest = sha(path)
    if _identity(path) != before:
        raise ValueError(f"Changed during read: {path}")
    if digest != record["sha256"]:
        raise ValueError(f"SHA-256 mismatch: {path}")
    return {
        "file": str(path),
        "sha256": digest,
        "file_bytes": before[2],
        "mtime_ns": before[3],
    }


def verify_files(items: list[tuple[Path, dict]], *, workers: int = 4) -> list[dict]:
    """Hash independent files concurrently, returning proofs in input order.

    Hold only metadata and one streaming read per worker. Check the entire
    set again before publication: an early file can change while the others
    are being hashed. Never update a caller's records on a partial failure.
    """
    before = [_identity(path) for path, _ in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        proofs = list(pool.map(verify_file, (p for p, _ in items), (r for _, r in items)))
    for (path, _), signature in zip(items, before, strict=True):
        if _identity(path) != signature:
            raise ValueError(f"Changed during verification: {path}")
    return proofs
