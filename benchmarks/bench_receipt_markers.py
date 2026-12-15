"""Check training restrictions on disposable copies of a real library receipt."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import tempfile
from pathlib import Path

import torch

from myron.contracts import library_bridge as bridge


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(export: Path) -> dict:
    payload = export / "data" / "layby_contracts.json"
    ok, _ = bridge.verify_sha256_manifest(export)
    if not ok or not payload.is_file():
        raise ValueError("Supply the intact exported Layby receipt")
    checks = {"intact_library_receipt": ok}
    marker = "NEVER-TRAIN.txt"
    manifest = "MANIFEST.json"

    def add_marker(root: Path) -> None:
        shutil.copyfile(export / marker, root / marker)

    def refuses(root: Path) -> bool:
        try:
            bridge.build_sha256_manifest(root, "measurements", "receipt")
        except ValueError:
            return True
        return False

    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        native = tmp / "native"
        native.mkdir()
        shutil.copyfile(payload, native / payload.name)
        doc = bridge.build_sha256_manifest(native, "control", "dataset")
        checks["trainable_control"] = (
            doc["never_train"] is False
            and doc["drive_tag"] == "TRAINABLE"
            and bridge.verify_sha256_manifest(native)[0]
            and not bridge.training_blocked(native / payload.name)
        )
        add_marker(native)
        doc = bridge.build_sha256_manifest(native, "measurements", "receipt")
        checks["receipt_not_held_out"] = doc["held_out"] is False
        checks["receipt_never_train"] = doc["never_train"] is True and doc["drive_tag"] == "NEVER-TRAIN"
        checks["receipt_verifies"] = bridge.verify_sha256_manifest(native)[0]
        checks["receipt_blocked"] = bridge.training_blocked(native / payload.name)

        child = native / "shard"
        child.mkdir()
        shutil.copyfile(payload, child / payload.name)
        checks["inherited_restriction"] = refuses(child)
        shutil.rmtree(child)
        doc.update(never_train=False, drive_tag="TRAINABLE")
        (native / manifest).write_text(json.dumps(doc))
        checks["native_conflict_rejected"] = not bridge.verify_sha256_manifest(native)[0]

        copy = tmp / "copy"
        shutil.copytree(export, copy)
        doc = json.loads((copy / manifest).read_text())
        entry = doc["registry_entry"]
        entry.update(never_train=False, drive_tag="TRAINABLE")
        (copy / manifest).write_text(json.dumps(doc))
        checks["library_conflict_rejected"] = not bridge.verify_sha256_manifest(copy)[0]
        (copy / marker).unlink()
        entry.update(never_train=True, drive_tag="NEVER-TRAIN")
        (copy / manifest).write_text(json.dumps(doc))
        checks["missing_marker_rejected"] = not bridge.verify_sha256_manifest(copy)[0]
        checks["missing_marker_cannot_reseal"] = refuses(copy)

        bad = tmp / "malformed"
        bad.mkdir()
        (bad / marker).mkdir()
        shutil.copyfile(payload, bad / payload.name)
        checks["directory_marker_rejected"] = refuses(bad)
    return {
        "platform": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "device": "cpu",
        "receipt_sha256": sha(payload),
        "module_sha256": sha(Path(bridge.__file__)),
        "checks": checks,
        "passed": sum(checks.values()),
        "total": len(checks),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("export", type=Path, help="Root of the private library export")
    result = measure(parser.parse_args().export)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] == result["total"] else 1)
