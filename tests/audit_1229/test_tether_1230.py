"""Fixes of 2026-12-30: Tether and DFlash2 training, the vLLM patch, the Flash distiller and the healed drafter.

Every test runs Myron's own code on CPU. Only the GPU model, vLLM and the size of the machine are replaced.
"""

from __future__ import annotations

import ast
import json
import os
import runpy
import sys
import types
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


# ---------------------------------------------------------------------------
# T3-1: "myron tether patch-vllm" on vLLM 0.35.0, on a vLLM that knows qwen4_moe, and on one it was not written for
# ---------------------------------------------------------------------------

THINKER = '        elif model_type in _THINKER_MODEL_TYPES and "thinker_config" in config_dict:\n'
# What "myron tether patch-vllm" has written into 0.35.0 since the first version, and what 0.36.0 has itself.
MYRON_BRANCH = '''        elif model_type == "qwen4_moe":
            from transformers import Qwen4ExpConfig

            for section in ("text", "vision"):
                if f"{section}_config" in config_dict:
                    config_dict[f"{section}_config"]["model_type"] = f"qwen4_exp_{section}"
            config_dict["model_type"] = "qwen4_exp"
            kwargs.setdefault("name_or_path", str(model))
            config = Qwen4ExpConfig.from_dict(config_dict, **kwargs)
'''
VLLM_BRANCH = '''        elif model_type == "qwen4_moe":
            from transformers import Qwen4ExpConfig

            # Temporary adapter until Transformers supports qwen4_moe configs.
            for section in ("text", "vision"):
                if f"{section}_config" in config_dict:
                    config_dict[f"{section}_config"]["model_type"] = (
                        f"qwen4_exp_{section}"
                    )
            config_dict["model_type"] = "qwen4_exp"
            kwargs.setdefault("name_or_path", str(model))
            config = Qwen4ExpConfig.from_dict(config_dict, **kwargs)
'''


def _vllm_files(state):
    """The passages of vLLM that the patch edits: "0.35.0", 0.35.0 "patched", or "0.36.0"."""
    exp, moe = "Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"
    add = lambda text: "" if state == "0.35.0" else text
    if state == "0.36.0":
        shared = f'(\n        "Qwen4ExpForCausalLM",\n        "{exp}",\n        "{moe}",\n    )'
    else:
        shared = f'("Qwen4ExpForCausalLM", "{exp}"' + add(f', "{moe}"') + ")"
    entry = lambda name: f'    "{name}": (\n        "vllm.models.qwen4_exp",\n        "{exp}",\n    ),\n'
    return {
        "transformers_utils/config.py": (
            "def parse(model, model_type, config_dict, **kwargs):\n    if config_dict:\n"
            '        if model_type == "gemma4_text":\n            config = None\n'
            + {"0.35.0": "", "patched": MYRON_BRANCH, "0.36.0": VLLM_BRANCH}[state]
            + THINKER + "            config = None\n    return config\n"),
        "model_executor/models/registry.py": "_MULTIMODAL_MODELS = {\n" + entry(exp) + add(entry(moe)) + "}\n",
        "model_executor/models/config.py": (
            f'MODELS_CONFIG_MAP = {{\n    "{exp}": Qwen4ExpForConditionalGenerationConfig,\n'
            + add(f'    "{moe}": Qwen4ExpForConditionalGenerationConfig,\n') + "}\n"),
        "config/engram.py": (
            f'_NGRAM_LAYER_FIELDS = {{\n    "{exp}": "ple_layer_ids",\n' + add(f'    "{moe}": "ple_layer_ids",\n')
            + "}\n"),
        "config/vllm.py": (
            f'_HYBRID = frozenset(\n    {{\n        "{exp}",\n' + add(f'        "{moe}",\n') + "    }\n)\n"
            f'_OFFLOAD = (\n                "{exp}",\n' + add(f'        "{moe}",\n') + ")\n"),
        "distributed/parallel_state.py": f"def shared(arch):\n    return arch in {shared}\n",
    }


@pytest.fixture
def vllm_tree(monkeypatch, tmp_path):
    """Installs a stand-in vLLM of a version, with the given files, and patches it through the CLI."""
    def install(version, files):
        root = tmp_path / "site-packages" / "vllm"
        for rel, text in files.items():
            (root / rel).parent.mkdir(parents=True, exist_ok=True)
            (root / rel).write_text(text)
        vllm = types.ModuleType("vllm")
        vllm.__file__, vllm.__version__ = str(root / "__init__.py"), version
        monkeypatch.setitem(sys.modules, "vllm", vllm)
        monkeypatch.delitem(sys.modules, "myron.tether.vllm_patch", raising=False)
        monkeypatch.delattr("myron.tether.vllm_patch", raising=False)

        def patch():
            from myron.tether.cli import main
            return main(["patch-vllm"])

        def read():
            return {str(p.relative_to(root)): p.read_text() for p in sorted(root.rglob("*")) if p.is_file()}

        return SimpleNamespace(root=root, patch=patch, read=read)
    return install


def test_patch_vllm_registers_qwen4_moe_in_0_35_once(vllm_tree):
    tree = vllm_tree("0.35.0", _vllm_files("0.35.0"))
    for _ in range(2):
        assert tree.patch() == 0
        assert tree.read() == _vllm_files("patched")
    for text in tree.read().values():
        ast.parse(text)


@pytest.mark.parametrize("done", [1, 5])
def test_patch_vllm_finishes_a_tree_that_was_left_half_patched(vllm_tree, done):
    files = _vllm_files("0.35.0")
    files.update(list(_vllm_files("patched").items())[:done])
    tree = vllm_tree("0.35.0", files)
    assert tree.patch() == 0 and tree.read() == _vllm_files("patched")


@pytest.mark.parametrize("edited", [False, True])
def test_patch_vllm_leaves_a_vllm_that_knows_qwen4_moe_alone(vllm_tree, capsys, edited):
    """edited: the old patch put its own branch behind vLLM's, where it is never reached, and stopped at the next file."""
    files = _vllm_files("0.36.0")
    if edited:
        rel = "transformers_utils/config.py"
        files[rel] = files[rel].replace(THINKER, MYRON_BRANCH + THINKER)
    tree, failed = vllm_tree("0.36.0", files), None
    try:
        assert tree.patch() == 0
    except Exception as exc:
        failed = exc
    assert tree.read() == files
    assert failed is None
    said = capsys.readouterr().out
    assert "0.36.0" in said and "nothing to do" in said


@pytest.mark.parametrize("last", ["changed", "missing"])
def test_patch_vllm_changes_no_file_of_a_vllm_it_was_not_written_for(vllm_tree, last):
    files = _vllm_files("0.35.0")
    if last == "changed":
        files["distributed/parallel_state.py"] = "def shared(arch):\n    return arch in _QWEN4_ARCHITECTURES\n"
    else:
        del files["distributed/parallel_state.py"]
    tree = vllm_tree("0.34.0", files)
    with pytest.raises(Exception) as failed:
        tree.patch()
    assert tree.read() == files
    for part in ("0.34.0", "0.35.0", "distributed/parallel_state.py"):
        assert part in str(failed.value)


def test_patch_vllm_leaves_other_links_to_the_installed_files_alone(vllm_tree, tmp_path):
    """uv links the files of a package from its cache into every environment."""
    files = _vllm_files("0.35.0")
    tree = vllm_tree("0.35.0", files)
    cache = tmp_path / "uv-cache"
    cache.mkdir()
    for i, rel in enumerate(files):
        (tree.root / rel).chmod(0o640)
        os.link(tree.root / rel, cache / str(i))
    assert tree.patch() == 0
    assert tree.read() == _vllm_files("patched")
    assert [(cache / str(i)).read_text() for i in range(len(files))] == list(files.values())
    assert {(tree.root / rel).stat().st_mode & 0o777 for rel in files} == {0o640}
