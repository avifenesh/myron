"""Measure how each row reader handles generated assignments on CPU.

Run with PYTHONPATH=. python benchmarks/asr_role_check.py in either tree.
The same script can be invoked by absolute path from a clean parent checkout.
No model, external data, network or GPU. Output captures observed counts, not
training throughput. Compare cases and count fields before comparing times.
"""

from __future__ import annotations

import hashlib
import json
import platform
import statistics
import tempfile
import time
from collections import Counter
from pathlib import Path

from myron.contracts.data_governance import (
    assert_trainable_input,
    inspect_asset_content,
)
from myron.contracts.jsonl_audit import run_leak_audit
from myron.contracts.leak_guard import LeakageGuard

PROTECTED = (
    "test",
    "eval",
    "evals",
    "held_out",
    "heldout",
    "benchmark",
    "never_train",
    "val",
    "valid",
    "validate",
    "validation",
    "dev",
    "calibrate",
    "reserved",
    "confirmation",
    "calibration",
    "development",
    "evaluation",
)
MARKERS = (
    {"never_train": True},
    {"held_out": True},
    {"drive_tag": " never-train "},
    {"drive_tag": "NEVER TRAIN"},
    {"drive_tag": "held-out / never train"},
)


def write(path, rows):
    path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )


def check_controls(root: Path) -> dict:
    a, b = root / "part.jsonl", root / "independent.jsonl"
    guard = LeakageGuard()
    train = {"group_id": "one", "split": "fit", "pcm_md5": "1" * 32}
    other = {"group_id": "two", "pcm_md5": "2" * 32}
    write(b, [{"group_id": "third", "role": "confirmation", "never_train": True}])
    protected = Counter()
    assigned = Counter()
    for name in PROTECTED:
        for field in ("split", "role"):
            label = {field: f" {name.upper()} "}
            row = {**other, **label}
            conflict = {"split": "fit", "role": "train", **row}
            write(a, [train, conflict])
            protected["cases"] += 1
            protected["inspection"] += inspect_asset_content(a).row_level_blocked_rows
            try:
                assert_trainable_input(a)
            except PermissionError:
                protected["training"] += 1
            protected["stream"] += int(not run_leak_audit([a], [b]).passed)
            protected["conflict"] += int(not guard.audit_rows([conflict]).passed)
            assigned["cases"] += 1
            assigned["disjoint"] += int(guard.audit_rows([train, row]).passed)
            repeated = {
                **row,
                "pcm_md5": train["pcm_md5"],
                "group_id": train["group_id"],
            }
            pair = guard.audit_rows([train, repeated])
            assigned["group_hits"] += pair.train_val_group_overlap
            assigned["pcm_hits"] += pair.pcm_md5_hits

    flags = Counter()
    for tag in MARKERS:
        flagged = {**other, **tag}
        write(a, [flagged])
        flags["cases"] += 1
        flags["stream"] += int(not run_leak_audit([a], [b]).passed)
        flags["mixed"] += int(not guard.audit_rows([flagged]).passed)
    controls = []
    for role in (
        "user",
        "assistant",
        "fit",
        "train",
        "confirmation_request",
        "development-team",
    ):
        case = {**other, "role": role}
        write(a, [case])
        assert_trainable_input(a)
        if guard.audit_rows([case]).passed and run_leak_audit([a], [b]).passed:
            controls.append(role)
    return {
        "contradictions_blocked": dict(protected),
        "mixed_rows": dict(assigned),
        "markers_blocked": dict(flags),
        "clean_roles_accepted": len(controls),
    }


def measure() -> dict:
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        counts = check_controls(root)
        rows = []
        for i in range(4096):
            role = PROTECTED[(i // 4) % len(PROTECTED)] if i % 4 == 0 else "fit"
            rows.append({"role": role, "group_id": f"g{i}"})
        path = root / "projection.jsonl"
        write(path, rows)
        sample_ms = []
        for run in range(9):
            start = time.perf_counter_ns()
            inspection = inspect_asset_content(path)
            stop = time.perf_counter_ns()
            if run:
                sample_ms.append((stop - start) / 1e6)
        return {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "rows_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "inputs": "generated group identifiers and split labels only",
            "controls": counts,
            "inspection": {
                "expected_protected": 1024,
                "observed_protected": inspection.row_level_blocked_rows,
                "total": inspection.total_rows,
                "timed": "inspect_asset_content with file reads after one warmup",
                "samples_ms": sample_ms,
                "median_ms": statistics.median(sample_ms),
            },
        }


if __name__ == "__main__":
    print(json.dumps(measure(), sort_keys=True, indent=2))
