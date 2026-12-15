import hashlib

import pytest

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
