import hashlib
from threading import Event

import pytest

from drinkme import artifacts
from drinkme.artifacts import verify_file


def test_retained_payload_corruption_is_rejected(tmp_path):
    dst = tmp_path / "exl-0-0.safetensors"
    payload = bytes(1024 * 1024) + b"original"
    dst.write_bytes(payload)
    record = {"sha256": hashlib.sha256(payload).hexdigest()}
    assert verify_file(dst, record)["file_bytes"] == len(payload)
    with dst.open("r+b") as f:
        f.seek(-8, 2)
        f.write(b"modified")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_file(dst, record)


def test_concurrent_hashes_keep_expert_order_and_reject_corruption(tmp_path, monkeypatch):
    paths = [tmp_path / f"exl-3-{i}.safetensors" for i in (0, 32, 64)]
    items = []
    for p in paths:
        p.write_bytes(p.name.encode())
        items.append((p, {"sha256": artifacts.sha(p)}))
    serial = [verify_file(p, r) for p, r in items]
    second_done = Event()
    original = artifacts.sha

    def reordered(p):
        if p == paths[0]:
            assert second_done.wait(timeout=5)
        value = original(p)
        if p == paths[1]:
            second_done.set()
        return value

    monkeypatch.setattr(artifacts, "sha", reordered)
    assert artifacts.verify_files(items, workers=2) == serial
    paths[-1].write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        artifacts.verify_files(items, workers=2)


def test_replaced_artifact_invalidates_the_whole_set(tmp_path, monkeypatch):
    first, last = tmp_path / "first", tmp_path / "last"
    first.write_bytes(b"one")
    last.write_bytes(b"two")
    items = [(p, {"sha256": artifacts.sha(p)}) for p in (first, last)]
    original = artifacts.sha

    def replace_earlier(p):
        if p == last:
            replacement = tmp_path / "swap"
            replacement.write_bytes(b"bad")
            replacement.replace(first)
        return original(p)

    monkeypatch.setattr(artifacts, "sha", replace_earlier)
    with pytest.raises(ValueError, match="Changed during verification"):
        artifacts.verify_files(items, workers=1)


def test_window_hashes_retired_layers_before_the_last_layer_exists(tmp_path, monkeypatch):
    first, last = tmp_path / "first", tmp_path / "last"
    first.write_bytes(b"retired layer")
    items = [(first, {"sha256": artifacts.sha(first)})]
    read = Event()
    counts = []
    original = artifacts.sha

    def observe(path):
        counts.append(path)
        digest = original(path)
        read.set()
        return digest

    monkeypatch.setattr(artifacts, "sha", observe)
    with artifacts.VerificationWindow(workers=1) as window:
        window.submit(items)
        assert read.wait(timeout=5)
        last.write_bytes(b"final layer")
        items.append((last, {"sha256": original(last)}))
        window.submit(items[1:])
        result = window.finish(items)
        assert [r["sha256"] for r in result] == [r["sha256"] for _, r in items]
        assert counts == [first, last]
        replacement = tmp_path / "replacement"
        replacement.write_bytes(first.read_bytes())
        replacement.replace(first)
        with pytest.raises(ValueError, match="Changed during verification"):
            window.check_unchanged()


@pytest.mark.parametrize("change", ["digest", "missing", "extra", "order"])
def test_window_requires_exact_final_manifest(tmp_path, change):
    items = []
    for i in range(3):
        path = tmp_path / str(i)
        path.write_bytes(bytes([i]))
        items.append((path, {"sha256": artifacts.sha(path)}))
    with artifacts.VerificationWindow() as window:
        window.submit(items[:2])
        if change == "digest":
            items[0][1]["sha256"] = items[1][1]["sha256"]
        end = {"digest": items[:2], "missing": items[:1], "extra": items, "order": items[1::-1]}[change]
        with pytest.raises(ValueError, match="manifest"):
            window.finish(end)


def test_window_rehashes_on_resume_and_refuses_corrupt_old_layer(tmp_path):
    path = tmp_path / "early"
    path.write_bytes(b"good")
    items = [(path, {"sha256": artifacts.sha(path)})]
    with artifacts.VerificationWindow() as first:
        first.submit(items)
        first.finish(items)
    path.write_bytes(b"evil")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        with artifacts.VerificationWindow() as resumed:
            resumed.submit(items)
            resumed.finish(items)


def test_provenance_cannot_change_after_the_last_read(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_bytes(b'{"k":4}')
    path = tmp_path / "payload"
    path.write_bytes(b"verified")
    items = [(path, {"sha256": artifacts.sha(path)})]
    with artifacts.VerificationWindow() as window:
        window.bind(plan)
        window.submit(items)
        window.finish(items)
        plan.write_bytes(b'{"k":5}')
        with pytest.raises(ValueError, match="Changed verification record"):
            window.check_unchanged()


def test_bounded_reads_do_not_block_behind_a_slow_first_file(tmp_path, monkeypatch):
    items = []
    for i in range(19):
        path = tmp_path / f"chunk-{i}"
        path.write_text(str(i))
        items.append((path, {"sha256": artifacts.sha(path)}))
    original = artifacts.sha
    last = Event()

    def out_of_order(path):
        if path == items[0][0]:
            assert last.wait(timeout=5), "queue waited for the first file instead of any completion"
        data = original(path)
        if path == items[-1][0]:
            last.set()
        return data

    monkeypatch.setattr(artifacts, "sha", out_of_order)
    with artifacts.VerificationWindow(workers=2, max_pending=2) as window:
        window.submit(items[:10])
        window.submit(items[10:])
        proofs = window.finish(items)
        assert window.peak_pending == 2
        assert [r["file"] for r in proofs] == [str(p) for p, _ in items]
        with pytest.raises(ValueError, match="sealed"):
            window.submit([])
        with pytest.raises(ValueError, match="sealed"):
            window.finish(items)


def test_rejection_during_backpressure_cannot_be_ignored(tmp_path):
    bad = tmp_path / "bad"
    bad.write_bytes(b"broken")
    records = [(bad, {"sha256": "0" * 64}), (tmp_path / "never-read", {"sha256": "1" * 64})]
    with artifacts.VerificationWindow(workers=1, max_pending=1) as window:
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            window.submit(records)
        with pytest.raises(ValueError, match="SHA-256 mismatch"):
            window.finish(records[:1])


def test_metadata_replaced_during_bind_fails_immediately(tmp_path, monkeypatch):
    from pathlib import Path

    path = tmp_path / "plan.json"
    path.write_bytes(b'{"k":4}')
    original = Path.read_bytes

    def replace(p):
        data = original(p)
        swap = tmp_path / "replacement"
        swap.write_bytes(data)
        swap.replace(p)
        return data

    monkeypatch.setattr(Path, "read_bytes", replace)
    with artifacts.VerificationWindow() as window:
        with pytest.raises(ValueError, match="Changed during read"):
            window.bind(path)


def test_output_identity_changes_during_final_reader_are_rejected(tmp_path):
    shard, metadata = tmp_path / "shard", tmp_path / "metadata"
    shard.write_bytes(b"first batch")
    metadata.write_bytes(b"labels")
    guard = artifacts.FileIdentities()
    guard.pin(shard)
    guard.pin(metadata)
    guard.check_unchanged()
    with pytest.raises(ValueError, match="Duplicate"):
        guard.pin(shard)
    replacement = tmp_path / "other"
    replacement.write_bytes(shard.read_bytes())
    replacement.replace(shard)
    with pytest.raises(ValueError, match="Changed during verification"):
        guard.check_unchanged()
