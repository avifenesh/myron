"""Fixes of 2026-12-30: Tether and DFlash2 training, the vLLM patch, the Flash distiller and the healed drafter.

Every test runs Myron's own code on CPU. Only the GPU model, vLLM and the size of the machine are replaced.
"""

from __future__ import annotations

import json
import runpy
import sys
from types import SimpleNamespace

import pytest
import torch


# ---------------------------------------------------------------------------
# T3-2: flash_distill and an --out directory that is already there
# ---------------------------------------------------------------------------


@pytest.fixture
def distill(monkeypatch, tmp_path):
    """Runs "python -m myron.tether.flash_distill" on a machine with the given free memory. The base directory is empty,
    so a command that gets to work stops at harvest.json, the first file every step reads."""
    from myron.quant import flash_pack

    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: SimpleNamespace(total_memory=120 * 2**30))
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *a, **k: None)
    meminfo = tmp_path / "meminfo"
    monkeypatch.setitem(flash_pack.check_memory.__kwdefaults__, "meminfo", meminfo)
    for name in ("base", "overlap", "pack"):
        (tmp_path / name).mkdir()

    def run(action, out, free_gib=100):
        meminfo.write_text(f"MemAvailable: {free_gib * 2**20} kB\n")
        argv = [action, "--base", tmp_path / "base", "--out", out]
        argv += {"project": ["--pack", tmp_path / "pack"], "complete": ["--pack", tmp_path / "pack"],
                 "continue": ["--single-from", tmp_path / "overlap", "--epochs", 12]}.get(action, [])
        argv[0] = "train" if action == "continue" else action
        monkeypatch.setattr(sys, "argv", ["flash_distill", *map(str, argv)])
        monkeypatch.delitem(sys.modules, "myron.tether.flash_distill", raising=False)
        runpy.run_module("myron.tether.flash_distill", run_name="__main__")

    return run


FRESH = pytest.mark.parametrize("action", ["project", "continue"])


@FRESH
def test_distill_accepts_an_empty_output_directory(distill, tmp_path, action):
    """docs/quant/flash.md says "Use an empty directory for the continuation"."""
    (tmp_path / "out").mkdir()
    with pytest.raises(FileNotFoundError, match="harvest.json"):
        distill(action, tmp_path / "out")


@FRESH
def test_a_distill_run_that_failed_early_can_be_repeated(distill, tmp_path, action):
    out = tmp_path / "new" / "out"
    with pytest.raises(MemoryError):
        distill(action, out, free_gib=5)
    for _ in range(2):
        with pytest.raises(FileNotFoundError, match="harvest.json"):
            distill(action, out)


@FRESH
def test_distill_refuses_a_directory_with_files_before_any_work(distill, tmp_path, action, capsys):
    out = tmp_path / "out"
    out.mkdir()
    (out / "draft.safetensors").write_bytes(b"a trained draft")
    with pytest.raises(SystemExit):
        distill(action, out, free_gib=5)  # a check of the memory would raise MemoryError
    error = capsys.readouterr().err
    assert "new or an empty directory" in error and str(out) in error
    assert [p.name for p in out.iterdir()] == ["draft.safetensors"]
    assert (out / "draft.safetensors").read_bytes() == b"a trained draft"


@pytest.mark.parametrize("action", ["complete", "train", "calibrate", "verify"])
def test_distill_steps_that_add_to_a_directory_still_do(distill, tmp_path, action):
    out = tmp_path / "out"
    out.mkdir()
    done = {"complete": ["targets"], "train": ["targets", "complete"]}.get(action, ["targets", "complete", "draft"])
    for name in done:
        (out / f"{name}.safetensors").touch()
        (out / f"{name}.json").touch()
    with pytest.raises(FileNotFoundError, match="harvest.json"):
        distill(action, out)
    (out / f"{action}.safetensors").touch()
    (out / f"{action}.json").touch()  # a step writes its record last
    with pytest.raises(SystemExit):
        distill(action, out)


def test_an_interrupted_complete_step_can_be_repeated(distill, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    for name in ("targets.safetensors", "targets.json", "complete.safetensors"):
        (out / name).touch()
    with pytest.raises(FileNotFoundError, match="harvest.json"):
        distill("complete", out)


def test_a_projection_that_failed_late_can_be_repeated(distill, monkeypatch, tmp_path):
    from safetensors.torch import save_file

    import myron.tether.flash_distill as mod
    from myron.quant.artifacts import sha

    pack, out = tmp_path / "pack", tmp_path / "out"
    out.mkdir()
    save_file({"unused": torch.zeros(1)}, pack / "dense.safetensors")
    (pack / "myron-flash.json").write_text(json.dumps({"files": {"dense.safetensors": {}}}))
    torch.manual_seed(0)
    hidden, head = torch.randn(2, 5, 4), torch.randn(200, 4)
    data = {"hidden": hidden, "teacher": (hidden @ head.T).argmax(-1), "mask": torch.ones(2, 5, dtype=torch.bool)}
    meta = {"source": sha(pack / "myron-flash.json"), "feature_sha256": "f", "domains": ["code", "math"],
            "truncated_replies": 0}
    monkeypatch.setattr(mod, "_features", lambda base: (meta, data))
    monkeypatch.setattr(mod, "verify_file", lambda *a: None)
    monkeypatch.setattr(mod, "read_dense", lambda *a: head)

    def no_driver():
        raise FileNotFoundError("/proc/driver/nvidia/version")

    monkeypatch.setattr(mod, "environment", no_driver)
    with pytest.raises(FileNotFoundError, match="nvidia"):
        mod.project(tmp_path, pack, out)
    with pytest.raises(FileNotFoundError, match="harvest.json"):
        distill("project", out)

    monkeypatch.setattr(mod, "environment", dict)
    mod.project(tmp_path, pack, out)
    assert sorted(p.name for p in out.iterdir()) == ["targets.json", "targets.safetensors"]
    assert json.loads((out / "targets.json").read_text())["sha256"] == sha(out / "targets.safetensors")
