"""Streaming integrity checks for large quantized artifacts."""

import hashlib
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from time import monotonic


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _identity(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class FileIdentities:
    """Catch replacement or modification between a digest check and publication."""

    def __init__(self):
        self._signatures: dict[Path, tuple[int, ...]] = {}

    def pin(self, path: Path) -> tuple[int, ...]:
        if path in self._signatures:
            raise ValueError(f"Duplicate verification input: {path}")
        signature = _identity(path)
        self._signatures[path] = signature
        return signature

    def check_unchanged(self) -> None:
        for path, signature in self._signatures.items():
            if _identity(path) != signature:
                raise ValueError(f"Changed during verification: {path}")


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


class VerificationWindow:
    """Overlap independent reads of immutable outputs with later producer work.

    The producer can queue one additional wave of work by default. Retire
    any completed read, regardless of manifest order. Only small proofs and
    signatures survive retirement; a new process rehashes the resumed prefix.
    """

    def __init__(self, *, workers: int = 4, max_pending: int | None = None):
        self._limit = 2 * workers if max_pending is None else max_pending
        if type(self._limit) is not int or self._limit < 1:
            raise ValueError("max_pending must be a positive integer")
        self._pool = ThreadPoolExecutor(max_workers=workers)
        self._manifest: list[tuple[Path, str]] = []
        self._pending: dict[Future, Path] = {}
        self._proofs: dict[Path, dict] = {}
        self.peak_pending = 0
        self.backpressure_s = 0.0
        self._files = FileIdentities()
        self._metadata: dict[Path, str] = {}
        self._sealed = False

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self._pool.shutdown(wait=True, cancel_futures=True)

    def bind(self, path: Path) -> bytes:
        """Pin a small input or provenance record, returning the exact bytes read."""
        if self._sealed:
            raise ValueError(f"Unexpected verification input: {path}")
        before = self._files.pin(path)
        data = path.read_bytes()
        if _identity(path) != before:
            raise ValueError(f"Changed during read: {path}")
        self._metadata[path] = hashlib.sha256(data).hexdigest()
        return data

    def _retire(self, *, block: bool) -> None:
        if block:
            done, _ = wait(self._pending, return_when=FIRST_COMPLETED)
        else:
            done = [task for task in self._pending if task.done()]
        for task in done:
            # Keep failed reads pending: a caught exception must never turn
            # into a successful seal on a subsequent call.
            proof = task.result()
            self._proofs[self._pending.pop(task)] = proof

    def submit(self, items: list[tuple[Path, dict]]) -> None:
        if self._sealed:
            raise ValueError("Verification already sealed")
        # Fail on a known bad prefix before scheduling another layer.
        self._retire(block=False)
        for path, record in items:
            if len(self._pending) == self._limit:
                start = monotonic()
                self._retire(block=True)
                self.backpressure_s += monotonic() - start
            digest = record["sha256"]
            self._files.pin(path)
            self._manifest.append((path, digest))
            task = self._pool.submit(verify_file, path, {"sha256": digest})
            self._pending[task] = path
            self.peak_pending = max(self.peak_pending, len(self._pending))

    def check_unchanged(self) -> None:
        """Recheck the whole set, including early files, before publication."""
        for path, digest in self._metadata.items():
            if sha(path) != digest:
                raise ValueError(f"Changed verification record: {path}")
        self._files.check_unchanged()

    def finish(self, items: list[tuple[Path, dict]]) -> list[dict]:
        if self._sealed:
            raise ValueError("Verification already sealed")
        self._sealed = True
        if [(p, r["sha256"]) for p, r in items] != self._manifest:
            raise ValueError("Final manifest differs from submitted files or digests")
        while self._pending:
            self._retire(block=True)
        self.check_unchanged()
        return [self._proofs[p] for p, _ in self._manifest]


def verify_files(items: list[tuple[Path, dict]], *, workers: int = 4) -> list[dict]:
    """One-shot ordered verification when all artifacts already exist."""
    with VerificationWindow(workers=workers) as window:
        window.submit(items)
        return window.finish(items)
