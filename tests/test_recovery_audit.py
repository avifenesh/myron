"""Read-only recovery evidence for ordinary single-directory checkpoints."""

from __future__ import annotations

import json
from dataclasses import replace
from itertools import product

import pytest

from myron.backends.torch_cuda import recovery_audit as audit
from myron.backends.torch_cuda.recovery_audit import (
    FileSizes,
    audit_recovery,
    estimate_space,
)


def file(folder, name, content):
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def log(event, step, *, promote=False, raw=False):
    row = {"event": event, "step": step}
    if event == "eval":
        row.update(promote_best=promote, save_best_raw=raw)
    return (json.dumps(row) + "\n").encode()


def create(folder):
    file(folder, "ckpt/latest/trainer_state.pt", b"opaque_trainer")
    file(folder, "best/weights.pt", b"average")
    file(folder, "best_raw/weights.pt", b"raw")
    file(
        folder,
        "log.jsonl",
        log("eval", 0, promote=True, raw=True)
        + log("step", 1)
        + log("eval", 1, raw=True),
    )


def test_snapshot_and_same_size_change(tmp_path):
    create(tmp_path)
    baseline = audit_recovery(tmp_path, committed_step=1)
    assert baseline.changed is None and not baseline.issues
    assert baseline.logged_best_step == 0 and baseline.logged_raw_step == 1
    assert baseline.sizes == FileSizes(14, 7, 3)
    known = baseline.snapshot
    assert not audit_recovery(tmp_path, committed_step=1, reference=known).changed
    file(tmp_path, "best/weights.pt", b"changed")
    silent = audit_recovery(tmp_path, committed_step=1)
    assert not silent.issues and silent.changed is None
    assert silent.sizes == baseline.sizes
    drift = audit_recovery(tmp_path, committed_step=1, reference=known)
    assert drift.changed == ("best",) and drift.issues == ("snapshot_changed",)
    assert drift.logged_best_step == 0
    with pytest.raises(ValueError, match="same committed step"):
        audit_recovery(tmp_path, committed_step=1, reference=replace(known, step=2))


def test_new_directory_and_step_zero(tmp_path):
    before = audit_recovery(tmp_path, committed_step=0)
    assert (
        before.sizes == FileSizes(0)
        and not before.issues
        and not list(tmp_path.iterdir())
    )
    file(tmp_path, "ckpt/latest/trainer_state.pt", b"trusted")
    file(tmp_path, "log.jsonl", log("eval", 0))
    assert not audit_recovery(tmp_path, committed_step=0).issues


def test_partial_publish_and_replay(tmp_path):
    create(tmp_path)
    baseline = audit_recovery(tmp_path, committed_step=1).snapshot
    with (tmp_path / "log.jsonl").open("ab") as f:
        f.write(log("step", 2) + log("eval", 2, promote=True, raw=True))
    file(tmp_path, "best/weights.pt", b"new")
    file(tmp_path, "best_raw/weights.pt", b"new")
    skew = audit_recovery(tmp_path, committed_step=1, reference=baseline)
    assert skew.changed == ("best", "best_raw", "log")
    assert skew.ahead_events == 2 and skew.logged_best_step == skew.logged_raw_step == 2
    assert set(skew.issues) == {
        "logged_best_ahead",
        "logged_best_raw_ahead",
        "log_ahead",
        "snapshot_changed",
    }
    with (tmp_path / "log.jsonl").open("ab") as f:
        f.write(log("step", 2) + log("eval", 2) + log("step", 3))
    after = audit_recovery(tmp_path, committed_step=3)
    assert after.duplicate_steps == after.duplicate_evals == 1
    assert set(after.issues) == {"duplicate_steps", "duplicate_evals", "out_of_order"}


@pytest.mark.parametrize(
    "bad",
    [
        b"\xff\n",
        b"\n",
        b'{"event":"step","step":2}',
        b'{"event":"step","step":true}\n',
        b'{"event":"step","step":1,"step":2}\n',
        b'{"event":"step","step":2,"loss":NaN}\n',
        b'{"event":"eval","step":1,"promote_best":true,"save_best_raw":0}\n',
        b'{"event":"eval","step":2}\n',
        b'{"event":[],"step":2}\n',
        b"null\n",
        log("other", 2),
        log("step", -1),
        log("step", 0),
    ],
)
def test_bad_lines_are_counted_without_becoming_events(tmp_path, bad):
    create(tmp_path)
    with (tmp_path / "log.jsonl").open("ab") as f:
        f.write(bad)
    row = audit_recovery(tmp_path, committed_step=1)
    assert (
        row.malformed_lines == 1
        and row.ahead_events == 0
        and row.issues == ("malformed_log",)
    )


def test_unexplained_and_missing_artifacts(tmp_path):
    file(tmp_path, "log.jsonl", log("eval", 0, raw=True) + log("step", 3))
    file(tmp_path, "best/weights.pt", b"unrecorded")
    file(tmp_path, "ckpt/latest/trainer_state.pt.tmp.left", b"half")
    file(tmp_path, "best_raw/weights.pt.tmp.other", b"pending")
    file(tmp_path, "best/other.tmp.left", b"unrelated")
    report = audit_recovery(tmp_path, committed_step=10**12)
    assert report.missing_steps == 10**12 - 1 and report.temporary_files == 2
    assert set(report.issues) == {
        "missing_latest",
        "missing_best_raw",
        "unlogged_best",
        "missing_steps",
        "temporary_files",
    }
    file(tmp_path, "ckpt/latest/trainer_state.pt", b"")
    assert "empty_latest" in audit_recovery(tmp_path, committed_step=3).issues


def test_no_validation(tmp_path):
    file(tmp_path, "log.jsonl", log("step", 1) + log("step", 2))
    file(tmp_path, "ckpt/latest/trainer_state.pt", b"trainer")
    assert not audit_recovery(tmp_path, committed_step=2).issues


@pytest.mark.parametrize(
    "name", ["ckpt", "ckpt/latest", "best", "best_raw", "log.jsonl", "best/weights.pt"]
)
def test_reject_linked_paths(tmp_path, name):
    dst = tmp_path / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(tmp_path / "missing")
    with pytest.raises(ValueError):
        audit_recovery(tmp_path, committed_step=0)


def test_moving_directory(tmp_path, monkeypatch):
    create(tmp_path)
    observe = audit._observe

    def change(root, files):
        state = observe(root, files)
        with files["log"].open("ab") as f:
            f.write(log("step", 2))
        return state

    monkeypatch.setattr(audit, "_observe", change)
    with pytest.raises(RuntimeError, match="changed"):
        audit_recovery(tmp_path, committed_step=1)


def test_capacity():
    sizes = FileSizes(400, 100, 100)
    r = estimate_space(sizes, free_bytes=1100, reserve_bytes=90, extra_bytes=10)
    assert (r.first_peak, r.repeated_peak, r.free_required, r.headroom) == (
        600,
        1000,
        1100,
        0,
    )
    r = estimate_space(sizes, free_bytes=499, reserve_bytes=100, resident=sizes)
    assert r.first_peak == r.repeated_peak == 400 and r.headroom == -1
    r = estimate_space(FileSizes(400), free_bytes=820, reserve_bytes=20)
    assert r.first_peak == 400 and r.free_required == 820
    with pytest.raises(ValueError, match="positive"):
        estimate_space(FileSizes(0), free_bytes=1, reserve_bytes=0)


def test_two_rounds_under_irregular_existing_sizes():
    # Simulate sequential replacements, including a shrinking export and a disabled one.
    for sizes in product((1, 3), (0, 1, 3), (0, 1, 3)):
        for old in product((0, 1, 2), repeat=3):
            files = list(old)
            peaks = []
            for _ in range(2):
                high = 0
                for k in (1, 2, 0):
                    if sizes[k]:
                        high = max(high, sum(files) + sizes[k] - sum(old))
                        files[k] = sizes[k]
                peaks.append(high)
            r = estimate_space(
                FileSizes(*sizes),
                free_bytes=10,
                reserve_bytes=0,
                resident=FileSizes(*old),
            )
            assert r.first_peak >= peaks[0] and r.repeated_peak >= max(peaks)
            if all(x >= y or not x for x, y in zip(sizes, old, strict=True)):
                assert (r.first_peak, r.repeated_peak) == tuple(peaks)


@pytest.mark.parametrize("value", [True, -1, 3.0, None, "1"])
def test_bad_counts(value, tmp_path):
    with pytest.raises(ValueError):
        FileSizes(1, 0, value)
    with pytest.raises(ValueError):
        audit_recovery(tmp_path, committed_step=value)
    for field in ("free_bytes", "reserve_bytes", "extra_bytes"):
        with pytest.raises(ValueError):
            estimate_space(
                FileSizes(1), **{"free_bytes": 1, "reserve_bytes": 1, field: value}
            )
