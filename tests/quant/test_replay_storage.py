import pytest

from drinkme.replay_storage import replay_directory


def test_local_replay_survives_restart_but_not_volume_replacement(tmp_path):
    drive = tmp_path / "retained"
    drive.mkdir()
    root = replay_directory(tmp_path, drive)
    assert root == tmp_path / "states" and not (drive / "states").exists()
    (root / "kd-exl3-0000-s41.safetensors").write_bytes(b"batch")
    assert replay_directory(tmp_path, drive) == root
    with pytest.raises(RuntimeError, match="original"):
        replay_directory(tmp_path, drive, str(drive / "states"))
    root.rename(tmp_path / "offline")
    root.mkdir()
    with pytest.raises(RuntimeError, match="Missing"):
        replay_directory(tmp_path, drive)


def test_preserve_legacy_batches(tmp_path):
    drive = tmp_path / "drive"
    slots = drive / "states"
    slots.mkdir(parents=True)
    (tmp_path / "inputs.json").write_text("{}")
    (tmp_path / "quant-0.json").write_text("{}")
    with pytest.raises(RuntimeError, match="without"):
        replay_directory(tmp_path, drive)
    (slots / "kd-exl3-0000-s41.safetensors").write_bytes(b"batch")
    with pytest.raises(RuntimeError, match="original"):
        replay_directory(tmp_path, drive, str(tmp_path / "scratch"))
    assert replay_directory(tmp_path, drive) == slots
    assert replay_directory(tmp_path, drive) == slots


def test_dedicated_scratch_cannot_be_reused_by_another_run(tmp_path):
    drive, work, other, scratch = (tmp_path / s for s in ("drive", "work", "other", "hot"))
    work.mkdir()
    other.mkdir()
    assert replay_directory(work, drive, str(scratch)) == scratch
    assert replay_directory(work, drive) == scratch
    with pytest.raises(RuntimeError, match="empty"):
        replay_directory(other, drive, str(scratch))
