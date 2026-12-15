"""Exercise real library metadata, a disposable payload copy and train-marker checks on CPU."""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import tempfile
import time
from pathlib import Path

import torch

from myron.cli import run_leak_audit
from myron.contracts import LeakageGuard, build_sha256_manifest, verify_sha256_manifest


def audit_cases(tmp: Path) -> dict:
    """All cases use synthetic fixtures. A rejected input may return a failure receipt or raise."""
    cases = {}
    tr = tmp / "tr"
    tr.mkdir()
    train = tr / "rows.jsonl"
    held = tmp / "held.jsonl"
    clean = {"prompt": "Compute the color of water"}
    probe = {"prompt": "Café blue"}
    repeated = "one two three four five six seven eight nine ten eleven twelve"

    def check(name: str, a: dict | None, b: dict | None, expected: bool = False) -> None:
        for path, row in ((train, a), (held, b)):
            path.write_text(json.dumps(row) + "\n" if row is not None else "", encoding="utf-8")
        try:
            ok = run_leak_audit([train], [held]).passed
        except (ValueError, OSError):
            ok = False
        cases[name] = {"accepted": ok, "expected": expected}

    check("different", clean, probe, True)
    check("empty_training", None, probe)
    check("empty_eval", clean, None)
    check("no_content", {}, probe)
    check("short_unicode", {"text": "Cafe\u0301 BLUE!"}, probe)
    check("hebrew_points", {"text": "שָׁלוֹם עולם"}, {"prompt": "שלום עולם"})
    check(
        "second_turn",
        {
            "messages": [
                {"role": "user", "content": "first user question"},
                {"role": "user", "content": "Café blue"},
            ]
        },
        probe,
    )
    check("answer_copies_task", dict(clean, response=probe["prompt"]), probe)
    check("reasoning_copies_span", dict(clean, reasoning_content=repeated), {"prompt": repeated + " plus"})
    check("same_answer_only", dict(clean, response="42"), dict(probe, response="42"), True)
    check("zero_group", dict(clean, group_id=0), dict(probe, group_id=0))
    check("row_id", dict(clean, id="a"), dict(probe, id="a"))
    check("partial", {"text": "intro " + repeated}, {"text": repeated + " end"})
    (tr / "SEALED_ON_DRIVE.txt").write_text("pointer")
    check("sealed_stub", clean, probe)
    return cases


def measure(metadata: Path, payload: Path) -> dict:
    source = json.loads((metadata / "MANIFEST.json").read_text(encoding="utf-8"))
    info = source["registry_entry"]
    assert info["held_out"] and info["never_train"] and info["drive_tag"] == "NEVER-TRAIN"
    results = {}

    def probe(case: str, root: Path, expected: bool = False) -> None:
        start = time.perf_counter_ns()
        ok, errors = verify_sha256_manifest(root)
        results[case] = {
            "accepted": ok,
            "expected": expected,
            "errors": len(errors),
            "elapsed_us": (time.perf_counter_ns() - start) // 1000,
        }

    with tempfile.TemporaryDirectory() as tmp:
        cases = audit_cases(Path(tmp))
        root = Path(tmp) / "eval"
        root.mkdir()
        for name in ("README.md", "MANIFEST.json", "NEVER-TRAIN.txt"):
            shutil.copyfile(metadata / name, root / name)
        probe("missing_payload", root)
        data = root / "data"
        shutil.copytree(payload, data)
        probe("intact", root, True)
        marker = root / "NEVER-TRAIN.txt"
        marker.rename(root / "held")
        probe("marker_removed", root)
        (root / "held").rename(marker)
        item = max(source["manifest"]["files"], key=lambda f: f["bytes"])
        target = data / item["path"]
        assert target.is_relative_to(data) and ".." not in target.parts and item["bytes"] > 0
        with target.open("r+b") as f:
            first = f.read(1)
            f.seek(0)
            f.write(bytes([first[0] ^ 1]))
        probe("changed_one_bit", root)
        with target.open("r+b") as f:
            f.write(first)
        missing = Path(tmp) / "missing"
        target.rename(missing)
        probe("one_file_missing", root)
        missing.rename(target)
        extra = data / "extra" / "train.jsonl"
        extra.parent.mkdir()
        extra.write_text('{"text":"marker probe"}\n', encoding="utf-8")
        probe("unlisted_file", root)
        api = LeakageGuard().audit_rows([{"text": "marker probe"}], dataset_dir=extra.parent)
        cli = run_leak_audit([extra], [Path(tmp) / "held.jsonl"])
        markers = {
            name: record.never_train_marker_found and not record.passed
            for name, record in [("api", api), ("cli", cli)]
        }
        extra.unlink()
        probe("restored", root, True)
        source["registry_entry"]["never_train"] = False
        (root / "MANIFEST.json").write_text(json.dumps(source), encoding="utf-8")
        probe("conflicting_flag", root)
        train = Path(tmp) / "train"
        train.mkdir()
        (train / "sample").write_bytes(b"abc")
        build_sha256_manifest(train, "sample", "dataset")
        probe("native_flat", train, True)
        (train / "sample").write_bytes(b"xyz")
        probe("native_flat_changed", train)

    return {
        "platform": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torch_cuda_build": torch.version.cuda,
        "device": "cpu",
        "gpu_used": False,
        "manifest_sha256": info["manifest"]["sha256"],
        "bytes": info["manifest"]["total_bytes"],
        "files": info["manifest"]["n_files"],
        "checks": results,
        "marker_blocked": markers,
        "audit": cases,
        "passed": all(r["expected"] == r["accepted"] for r in [*results.values(), *cases.values()])
        and all(markers.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("metadata", type=Path)
    parser.add_argument("payload", type=Path)
    args = parser.parse_args()
    receipt = measure(args.metadata, args.payload)
    print(json.dumps(receipt, indent=2))
    raise SystemExit(0 if receipt["passed"] else 1)
