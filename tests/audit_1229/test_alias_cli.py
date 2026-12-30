"""The drinkme name as a command, and the planner CLI without torch."""
import subprocess
import sys

import pytest


def run(*args, code=None):
    cmd = [sys.executable, "-c", code] if code else [sys.executable, *args]
    return subprocess.run(cmd, capture_output=True, text=True, timeout=120)


@pytest.mark.parametrize("module", ["cli", "pass1_sauce"])
def test_python_m_runs_the_module_behind_the_alias(module):
    if module == "pass1_sauce":
        pytest.importorskip("torch")
    old, new = (run("-m", f"{package}.{module}", "--help") for package in ("drinkme", "myron.quant"))
    assert new.returncode == 0, new.stderr
    assert (old.returncode, old.stdout) == (0, new.stdout), old.stderr


def test_a_main_run_through_the_alias_shares_the_imported_modules():
    code = """
import runpy, sys
out = runpy.run_module("drinkme.doors", run_name="__main__", alter_sys=True)
import drinkme.solver, myron.quant.contracts, myron.quant.solver
assert out["__file__"].endswith("doors.py") and out["__package__"] == "drinkme"
assert out["Constraints" if "Constraints" in out else "DOORS"] is not None
assert drinkme.solver is myron.quant.solver
assert sys.modules["drinkme.contracts"] is myron.quant.contracts
"""
    assert (done := run(code=code)).returncode == 0, done.stderr


def test_a_missing_module_is_reported_under_the_name_that_was_asked_for():
    import importlib.util

    import drinkme  # noqa: F401

    assert importlib.util.find_spec("drinkme.no_such_module") is None
    with pytest.raises(ModuleNotFoundError, match=r"drinkme\.no_such_module"):
        importlib.import_module("drinkme.no_such_module")
    done = run("-m", "drinkme.no_such_module")
    assert done.returncode == 1 and "No module named drinkme.no_such_module" in done.stderr


def test_a_package_behind_the_alias_is_still_a_package():
    import drinkme.adapters
    import myron.quant.adapters

    assert drinkme.adapters is myron.quant.adapters
    assert drinkme.adapters.__spec__.name == "myron.quant.adapters"
    done = run("-m", "drinkme.adapters")
    assert done.returncode == 1 and "cannot be directly executed" in done.stderr


NO_TORCH = """
import sys
sys.modules["torch"] = None
from myron.quant.cli import main
raise SystemExit(main(sys.argv[1:]))
"""


@pytest.mark.parametrize("args", [["doors"], ["solve", "--model", "qwen4-35b-a3b", "--door", "rtx5090-32g"], ["--help"],
                                  ["flash-v2", "--help"]])
def test_the_planner_commands_run_without_torch(args):
    done = subprocess.run([sys.executable, "-c", NO_TORCH, *args], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-800:]
    assert done.stdout.strip()


def test_an_unknown_flash_preset_is_a_usage_error_that_lists_the_presets(capsys):
    pytest.importorskip("torch")
    from myron.quant.cli import main
    from myron.quant.flash_v2 import PRESETS

    with pytest.raises(SystemExit) as stop:
        main(["flash-v2", "--source", "a", "--out", "b", "--preset", "nope"])
    err = capsys.readouterr().err
    assert stop.value.code == 2 and all(name in err for name in PRESETS)


def test_the_default_flash_preset_is_a_known_one(monkeypatch):
    pytest.importorskip("torch")
    from myron.quant import flash_v2
    from myron.quant.cli import main

    seen = {}
    monkeypatch.setattr(flash_v2, "convert_and_export_tp2_v2", lambda *a, **k: seen.update(k))
    assert main(["flash-v2", "--source", "a", "--out", "b"]) == 0
    assert seen["policy"] is flash_v2.PRESETS["balanced-mxfp8"]
