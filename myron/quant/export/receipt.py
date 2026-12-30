"""One JSON receipt per export."""

import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import platform
import shutil

NAME = "myron-export.json"
FAILED = "myron-export.failed.json"
# 2: the gate numbers are always this export's own. Receipts without a version can carry an earlier export's.
VERSION = 2


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def files(out, names=None):
    """Size and SHA-256 of the files in `out`, or of those in `names`. Receipts are left out."""
    out = Path(out)
    paths = sorted(out.rglob("*")) if names is None else [out / n for n in names]
    return {str(p.relative_to(out)): {"bytes": p.stat().st_size, "sha256": sha256(p)}
            for p in paths if p.is_file() and not p.name.endswith((NAME, FAILED))}


def fingerprint(directory, skip=()):
    """Digest of the names, sizes and times of the files in `directory`, apart from the folders in `skip`. A local
    checkpoint has no revision; this tells whether it changed."""
    root, skip = Path(directory).resolve(), {Path(s).resolve() for s in skip}
    found = [p for p in sorted(root.rglob("*")) if p.is_file() and skip.isdisjoint(p.parents)]
    rows = [[p.relative_to(root).as_posix(), p.stat().st_size, p.stat().st_mtime_ns] for p in found]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def versions(*names):
    found = {}
    for n in names:
        try:
            found[n] = md.version(n)
        except md.PackageNotFoundError:
            pass
    return found


def gpu():
    try:
        import torch
        if torch.cuda.is_available():
            return dict(name=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                        torch=torch.__version__, cuda=torch.version.cuda)
    except ImportError:
        pass
    return dict(name=platform.processor() or platform.machine())


def read(out, name=NAME):
    """The receipt in `out`, or None when there is none or only part of one, as a full disk leaves it."""
    try:
        return json.loads((Path(out) / name).read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def finished(out, file=None):
    """The receipt of a finished export in `out` that a failed attempt must leave alone, or None. For a GGUF `file`
    that is myron-export.json, whichever model it is about, or the receipt beside the file."""
    for name in (NAME, f"{file}.{NAME}") if file else (NAME,):
        record = read(out, name)
        if record and "failed" not in record:
            return record
    return None


def write(out, record, file=None, moves=()):
    """Write the receipt of an export, or the record of a failed one, which has the key `failed`. A failure never
    replaces the receipt of a finished export: it goes to myron-export.failed.json beside it.

    A GGUF receipt is about one `file`. `moves` are (from, to) pairs that belong to the receipt. They happen when it
    is complete on disk: whatever fails or is interrupted before that leaves the older files and receipts in place."""
    out, failed = Path(out), "failed" in record
    beside = failed and finished(out, file) is not None
    listed = {} if beside else record.get("files") or files(out, [file] if file else None)
    path = out / (FAILED if beside else NAME)
    part = path.with_suffix(".part")
    try:
        part.write_text(json.dumps(dict(record, files=listed), indent=2, allow_nan=False) + "\n")
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    for old, new in moves:
        shutil.move(old, new)
    part.replace(path)
    if not failed:
        (out / FAILED).unlink(missing_ok=True)
    return path
