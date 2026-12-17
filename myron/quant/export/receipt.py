"""One JSON receipt per export."""

import hashlib
import importlib.metadata as md
import json
from pathlib import Path
import platform


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def files(out):
    out = Path(out)
    rows = {}
    for p in sorted(out.rglob("*")):
        if p.is_file() and p.name != "myron-export.json":
            rows[str(p.relative_to(out))] = {"bytes": p.stat().st_size, "sha256": _sha(p)}
    return rows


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


def write(out, record):
    record = dict(record, files=files(out))
    path = Path(out) / "myron-export.json"
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return path
