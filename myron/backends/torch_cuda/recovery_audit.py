"""Read-only checks for a quiescent local CudaEngineRunner directory.

Pass the step from the trusted trainer state. This module never deserializes
weights. A log describes publication decisions, not the step inside an export.
Keep a snapshot after a known-good checkpoint to detect subsequent file drift.
An empty issue list alone cannot establish that a model is safe to resume.
"""

from __future__ import annotations

import hashlib
import json
import stat
from dataclasses import dataclass
from pathlib import Path


def _size(n: int) -> None:
    if type(n) is not int or n < 0:
        raise ValueError("Expected a nonnegative integer")


@dataclass(frozen=True)
class FileSizes:
    """Bytes per artifact. Use zero for a missing file or a disabled export."""

    latest: int
    best: int = 0
    best_raw: int = 0

    def __post_init__(self):
        for n in (self.latest, self.best, self.best_raw):
            _size(n)


@dataclass(frozen=True)
class SpaceEstimate:
    """Additional bytes at the first and subsequent peaks, then signed headroom."""

    first_peak: int
    repeated_peak: int
    free_required: int
    headroom: int


_EMPTY = FileSizes(0)


def estimate_space(
    incoming: FileSizes,
    *,
    free_bytes: int,
    reserve_bytes: int,
    resident: FileSizes = _EMPTY,
    extra_bytes: int = 0,
) -> SpaceEstimate:
    """Budget sequential best, best_raw, latest replacements on a single volume.

    Free bytes already exclude resident files. Each temporary file coexists
    with the old destination. Assume successful replacement frees its old
    blocks and take no credit for shrinking files. Use conservative complete
    file sizes and extra_bytes for filesystem overhead, logs and other growth.
    Held descriptors, hard links, snapshots and external writers may need more.
    """
    for amount in (free_bytes, reserve_bytes, extra_bytes):
        _size(amount)
    if not incoming.latest:
        raise ValueError("Provide a positive latest checkpoint budget")
    first = growth = 0
    for attr in ("best", "best_raw", "latest"):
        size = getattr(incoming, attr)
        first = max(first, growth + size)
        growth += max(0, size - getattr(resident, attr))
    repeated = growth + max(incoming.latest, incoming.best, incoming.best_raw)
    needed = repeated + reserve_bytes + extra_bytes
    return SpaceEstimate(first, repeated, needed, free_bytes - needed)


@dataclass(frozen=True)
class Snapshot:
    """Whole-file SHA-256 digests at one caller-supplied cursor, None for absence."""

    step: int
    latest: str | None
    best: str | None
    best_raw: str | None
    log: str | None


@dataclass(frozen=True)
class RecoveryAudit:
    snapshot: Snapshot
    sizes: FileSizes
    issues: tuple[str, ...]
    changed: tuple[str, ...] | None
    logged_best_step: int | None
    logged_raw_step: int | None
    ahead_events: int
    duplicate_steps: int
    duplicate_evals: int
    missing_steps: int
    malformed_lines: int
    temporary_files: int


def _unique(pairs: list[tuple]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def _invalid_number(token: str) -> None:
    raise ValueError("Nonfinite JSON number")


class _Events:
    def __init__(self, step: int):
        self.cursor = step
        self.seen: dict[str, set[int]] = {"step": set(), "eval": set()}
        self.duplicates = {"step": 0, "eval": 0}
        self.ahead = self.malformed = 0
        self.last = (-1, False)
        self.out_of_order = False
        self.promoted: dict[str, int] = {}

    def record(self, line: bytes) -> None:
        try:
            if not line.endswith(b"\n"):
                raise ValueError("Unterminated log line")
            obj = json.loads(
                line.decode("utf-8"),
                object_pairs_hook=_unique,
                parse_constant=_invalid_number,
            )
            event, step = obj["event"], obj["step"]
            if (
                event not in self.seen
                or type(step) is not int
                or step < 0
                or (event == "step" and not step)
            ):
                raise ValueError
            if event == "eval":
                for field in ("promote_best", "save_best_raw"):
                    if type(obj[field]) is not bool:
                        raise ValueError
        except (KeyError, TypeError, ValueError, RecursionError):
            self.malformed += 1
            return
        self.duplicates[event] += int(step in self.seen[event])
        self.seen[event].add(step)
        self.ahead += int(step > self.cursor)
        order = (step, event == "eval")
        self.out_of_order |= order < self.last
        self.last = order
        if event == "eval":
            for key, field in (("best", "promote_best"), ("best_raw", "save_best_raw")):
                if obj[field]:
                    self.promoted[key] = max(step, self.promoted.get(key, 0))


def _stat(path: Path) -> tuple | None:
    try:
        s = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(s.st_mode):
        raise ValueError(f"Expected a regular file for {path.name}")
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _observe(root: Path, files: dict[str, Path]) -> tuple[dict, tuple]:
    for part in ("ckpt", "ckpt/latest", "best", "best_raw"):
        if (root / part).is_symlink():
            raise ValueError("Linked artifact directory")
    info = {k: _stat(path) for k, path in files.items()}
    temps = tuple(
        sorted(
            p
            for k, path in files.items()
            if k != "log"
            for p in path.parent.glob(path.name + ".tmp.*")
        )
    )
    return info, temps


def audit_recovery(
    run_dir: Path, *, committed_step: int, reference: Snapshot | None = None
) -> RecoveryAudit:
    """Stream all four files, using a trusted cursor and optional same-step baseline.

    Intended for the standard runner log from step zero. Reports unexplained
    changes, including export differences when no new log event was written.
    Run only after every writer has stopped. No files are created or repaired.
    """
    _size(committed_step)
    if reference is not None and reference.step != committed_step:
        raise ValueError("Compare snapshots at the same committed step")
    root = Path(run_dir)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Expected a local run directory")
    files = {
        "latest": root / "ckpt/latest/trainer_state.pt",
        "best": root / "best/weights.pt",
        "best_raw": root / "best_raw/weights.pt",
        "log": root / "log.jsonl",
    }
    info, temps = _observe(root, files)
    log = _Events(committed_step)
    digests: dict[str, str | None] = {}
    sizes = {}
    issues = []
    for name, path in files.items():
        st = info[name]
        sizes[name] = st[2] if st else 0
        if st is None:
            digests[name] = None
            continue
        if not st[2] and name != "log":
            issues.append("empty_" + name)
        h = hashlib.sha256()
        with path.open("rb") as stream:
            if name == "log":
                for line in stream:
                    h.update(line)
                    log.record(line)
            else:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
        digests[name] = h.hexdigest()
    if _observe(root, files) != (info, temps):
        raise RuntimeError("Run directory changed during audit")
    now = Snapshot(committed_step, **digests)
    changed = None
    if reference is not None:
        changed = tuple(
            name for name in files if getattr(reference, name) != digests[name]
        )
        if changed:
            issues.append("snapshot_changed")
    if now.latest is None and (
        committed_step or now.best or now.best_raw or sizes["log"]
    ):
        issues.append("missing_latest")
    for name in ("best", "best_raw"):
        if name in log.promoted:
            if digests[name] is None:
                issues.append("missing_" + name)
            if log.promoted[name] > committed_step:
                issues.append("logged_" + name + "_ahead")
        elif digests[name] is not None:
            issues.append("unlogged_" + name)
    missing = committed_step - sum(step <= committed_step for step in log.seen["step"])
    for label, fault in (
        ("malformed_log", log.malformed),
        ("log_ahead", log.ahead),
        ("duplicate_steps", log.duplicates["step"]),
        ("duplicate_evals", log.duplicates["eval"]),
        ("out_of_order", log.out_of_order),
        ("missing_steps", missing),
        ("temporary_files", len(temps)),
    ):
        if fault:
            issues.append(label)
    return RecoveryAudit(
        now,
        FileSizes(sizes["latest"], sizes["best"], sizes["best_raw"]),
        tuple(issues),
        changed,
        log.promoted.get("best"),
        log.promoted.get("best_raw"),
        log.ahead,
        log.duplicates["step"],
        log.duplicates["eval"],
        missing,
        log.malformed,
        len(temps),
    )
