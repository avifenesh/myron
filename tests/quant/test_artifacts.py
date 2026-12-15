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
