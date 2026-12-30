"""Fixes of 2026-12-30: Tether and DFlash2 training, the vLLM patch, the Flash distiller and the healed drafter.

Every test runs Myron's own code on CPU. Only the GPU model, vLLM and the size of the machine are replaced.
"""

from __future__ import annotations

import ast
import collections
import contextlib
import itertools
import json
import math
import os
import pickle
import random
import runpy
import signal
import subprocess
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from myron.recipes.healed_drafter import pack_int4_group64, pack_int8_per_row, unpack_int4_group64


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


# ---------------------------------------------------------------------------
# L2-3: codes of the healed-drafter packers belong to the FP16 scale that is stored
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("std", [0.2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7])
@pytest.mark.parametrize("bits", [8, 4])
def test_every_weight_gets_the_nearest_code_of_the_stored_scale(bits, std):
    w = torch.randn(256, 64, generator=torch.Generator().manual_seed(0)) * std
    if bits == 8:
        codes, scales = pack_int8_per_row(w)
        decoded, step = codes.float() * scales.float()[:, None], scales.float()[:, None]
    else:
        codes, scales = pack_int4_group64(w)
        decoded, step = unpack_int4_group64(codes, scales, torch.float32), scales.float()
    assert scales.dtype == torch.float16
    # Half a step is the most that rounding to the nearest code can cost.
    assert ((decoded - w).abs() / step).max() <= 0.5 + 1e-3


def test_small_rows_keep_the_precision_of_ordinary_rows():
    w = torch.randn(512, 32, generator=torch.Generator().manual_seed(0)) * 1e-5
    codes, scales = pack_int8_per_row(w)
    assert (codes.float() * scales.float()[:, None] - w).norm() / w.norm() < 0.02  # 0.095 with codes of the FP32 scale


@pytest.mark.parametrize("weight", [1e7, float("inf"), float("nan")])
@pytest.mark.parametrize("pack", [pack_int8_per_row, pack_int4_group64])
def test_a_weight_whose_scale_does_not_fit_fp16_is_refused(pack, weight):
    w = torch.zeros(3, 64)
    w[1, 5] = weight
    with pytest.raises(ValueError, match="FP16"):
        pack(w)


def test_the_largest_scale_fp16_can_store_is_still_packed():
    for pack, levels in ((pack_int8_per_row, 127), (pack_int4_group64, 7)):
        codes, scales = pack(torch.full((1, 64), 65504.0 * levels))
        assert scales.item() == 65504
        decoded = codes.float() * 65504 if levels == 127 else unpack_int4_group64(codes, scales, torch.float32)
        assert torch.equal(decoded, torch.full((1, 64), 65504.0 * levels))


def test_bases_packed_before_the_change_decode_as_before(tmp_path):
    """A quantized base on disk holds codes of the FP32 scale. Loading and decoding it must not change."""
    from safetensors.torch import load_file, save_file

    from myron.recipes.healed_drafter import Quant4BitLinear, Quant8BitTable

    q4 = torch.tensor([[0xF1, 0x08] * 16], dtype=torch.uint8)  # codes -7, 7, 0, -8
    q8 = torch.tensor([[-127, 5, 0, 127]], dtype=torch.int8)
    scale = torch.tensor([1.2e-7], dtype=torch.float16)
    save_file({"linear.qweight": q4, "linear.scales": scale[None].clone(), "table.qweight": q8, "table.scales": scale},
              tmp_path / "base.safetensors")
    net = torch.nn.ModuleDict({"linear": Quant4BitLinear(64, 1), "table": Quant8BitTable(1, 4)})
    net.load_state_dict(load_file(tmp_path / "base.safetensors"))
    step = scale.float().item()
    assert torch.equal(net["linear"](torch.eye(64))[:4, 0], torch.tensor([-7.0, 7.0, 0.0, -8.0]) * step)
    assert torch.equal(net["table"].dequant_all(torch.float32), q8.float() * step)


# ---------------------------------------------------------------------------
# L6-10: the ranks that wait for rank 0's token cache
# ---------------------------------------------------------------------------

# One rank: the real main() up to the teacher load, with a stand-in tokenizer. argv: a JSON object, see _Ranks.start.
RANK = """
import json, os, pickle, sys, time, types
opt = json.loads(sys.argv[1])
import myron.tether.train as T

class Tok:
    chat_template, special_tokens_map = "x", {}
    def get_vocab(self):
        return {"a": 0}

class LLM:
    def __init__(self, **kw):
        print("TEACHER", flush=True)
        os._exit(0)

def until(name):
    while not os.path.exists(name):
        time.sleep(0.05)

def worker(*args):
    print("WORKER", os.getpid(), flush=True)
    if opt.get("build") == "endless":
        time.sleep(600)

def key(*args):
    print("READY", flush=True)
    if opt.get("after"):
        until(opt["after"])
    return "k"

def broken(*args, **kw):
    raise OSError(28, "No space left on device")

def dump(obj, f, real=pickle.dump, **kw):
    real(obj, f, **kw)
    print("DUMPED", flush=True)
    until(opt["replace"])

sys.modules["vllm"] = types.SimpleNamespace(LLM=LLM)
T.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **k: Tok())
T.torch.cuda.get_device_properties = lambda i: types.SimpleNamespace(total_memory=2**36)
T.TOK_WAIT_LOG_S, T.TOK_GONE_S = 0.5, opt.get("gone", 4)
T.tok_cache_key, T._init_mp_tok_worker = key, worker
T.tokenize_conversation_with_assistant_mask = lambda tok, rec, n: ([7] * 40, [True] * 40)
if opt.get("build") == "broken":
    T.collect_tokenized = broken
if opt.get("replace"):
    pickle.dump = dump
sys.argv = ["train", "--model-path", "m", "--harvest-glob", opt["harvest"], "--cache-dir", opt["cache"],
            "--feedback-from-slot0", "--dp-rank", str(opt["rank"]), "--dp-world-size", str(opt.get("ranks", 2))]
T.main()
"""


class _Ranks:
    """Ranks of a two-GPU run, each a process of its own."""

    def __init__(self, tmp_path):
        self.tmp, self.running = tmp_path, []
        self.cache = tmp_path / "cache"
        self.cache.mkdir()
        self.file = self.cache / "tok_cache_k_n1_L2048"
        (tmp_path / "rows.jsonl").write_text('{"id": "a"}\n')

    def start(self, rank, **opt):
        opt = dict(rank=rank, harvest=str(self.tmp / "rows.jsonl"), cache=str(self.cache), **opt)
        log = open(self.tmp / f"log{len(self.running)}.txt", "w+")
        proc = subprocess.Popen([sys.executable, "-c", RANK, json.dumps(opt)], stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, "TETHER_TOK_WORKERS": "1"}, start_new_session=True)
        rank = SimpleNamespace(proc=proc, said=lambda: Path(log.name).read_text())
        self.running.append(rank)
        return rank

    def until(self, check, seconds=60):
        """Whether check() came true in time."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if check():
                return True
            time.sleep(0.05)
        return False

    def stop(self):
        for rank in self.running:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(rank.proc.pid, signal.SIGKILL)  # with the workers a killed rank 0 left behind
            rank.proc.wait()


@pytest.fixture
def ranks(tmp_path):
    started = _Ranks(tmp_path)
    yield started
    started.stop()


@pytest.mark.parametrize("late", [False, True])
def test_a_waiting_rank_notices_that_rank_0_was_killed(ranks, tmp_path, late):
    """late: rank 0 is gone before rank 1, still reading its corpus, looks for the first time."""
    one = ranks.start(1, gone=1, after=str(tmp_path / "go") if late else "")
    assert ranks.until(lambda: "READY" in one.said()), one.said()
    zero = ranks.start(0, build="endless")
    assert ranks.until(lambda: "WORKER" in zero.said()), zero.said()
    time.sleep(1.5)
    zero.proc.kill()  # not its tokenizer worker, as the OOM killer does
    zero.proc.wait()
    (tmp_path / "go").touch()
    assert ranks.until(lambda: one.proc.poll() is not None, 20), f"rank 1 still waits: {one.said()}"
    assert one.proc.returncode != 0
    assert "rank 0" in one.said().splitlines()[-1] and str(ranks.file) in one.said().splitlines()[-1]


def test_a_rank_that_comes_first_waits_through_the_traces_of_an_earlier_run(ranks):
    hour_ago = time.time() - 3600
    for suffix, text in ((".failed", "OSError: the disk was full\n"), (".lock", "4242\n")):
        ranks.file.with_suffix(suffix).write_text(text)
        os.utime(ranks.file.with_suffix(suffix), (hour_ago, hour_ago))
    one = ranks.start(1, gone=1)
    waits = lambda: [line for line in one.said().splitlines() if "waiting for rank 0" in line]
    assert ranks.until(lambda: len(waits()) >= 3 or one.proc.poll() is not None)
    time.sleep(3)
    assert one.proc.poll() is None, one.said()
    assert str(ranks.file) in waits()[0] and "the disk was full" in waits()[0]

    zero = ranks.start(0)
    assert ranks.until(lambda: zero.proc.poll() is not None and one.proc.poll() is not None)
    assert "TEACHER" in zero.said() and "TEACHER" in one.said()
    assert not ranks.file.with_suffix(".failed").exists()


def test_a_waiting_rank_reports_the_error_of_rank_0(ranks):
    one = ranks.start(1)
    zero = ranks.start(0, build="broken")
    assert ranks.until(lambda: zero.proc.poll() is not None and one.proc.poll() is not None)
    assert zero.proc.returncode and one.proc.returncode
    assert "No space left on device" in one.said().splitlines()[-1]


def test_a_killed_tokenizer_worker_stops_every_rank(ranks):
    one, zero = ranks.start(1), ranks.start(0, build="endless")
    assert ranks.until(lambda: "WORKER" in zero.said()), zero.said()
    os.kill(int(zero.said().split("WORKER ")[1].split()[0]), signal.SIGKILL)
    assert ranks.until(lambda: zero.proc.poll() is not None and one.proc.poll() is not None, 20), zero.said()
    assert zero.proc.returncode and one.proc.returncode
    assert "BrokenProcessPool" in one.said().splitlines()[-1]


def test_two_single_gpu_runs_can_write_the_same_cache_at_once(ranks, tmp_path):
    first = ranks.start(0, ranks=1, replace=str(tmp_path / "go"))
    assert ranks.until(lambda: "DUMPED" in first.said()), first.said()
    second = ranks.start(0, ranks=1)
    assert ranks.until(lambda: second.proc.poll() is not None)
    (tmp_path / "go").touch()
    assert ranks.until(lambda: first.proc.poll() is not None)
    for run in (first, second):
        assert "Saved tokenized cache" in run.said() and "TEACHER" in run.said(), run.said()
    assert [p.name for p in ranks.cache.iterdir()] == [ranks.file.name + ".pkl"]


def test_ranks_load_a_cache_from_before_the_change(ranks):
    ranks.file.with_suffix(".pkl").write_bytes(pickle.dumps([([7] * 40, [True] * 40, "math")]))
    both = [ranks.start(1), ranks.start(0)]
    assert ranks.until(lambda: all(rank.proc.poll() is not None for rank in both))
    for rank in both:
        assert "TEACHER" in rank.said() and "WORKER" not in rank.said() and "waiting" not in rank.said()


def test_one_gpu_trains_without_a_writable_cache_directory(ranks):
    ranks.cache.chmod(0o555)
    only, failing = ranks.start(0, ranks=1), ranks.start(0, ranks=1, build="broken")
    try:
        assert ranks.until(lambda: only.proc.poll() is not None and failing.proc.poll() is not None)
    finally:
        ranks.cache.chmod(0o755)
    assert "TEACHER" in only.said() and "could not write tok_cache" in only.said()
    assert "No space left on device" in failing.said().splitlines()[-1]  # its own error, not one about the directory


def test_two_runs_that_need_the_same_cache_build_it_once(ranks):
    first = ranks.start(0, build="endless")
    assert ranks.until(lambda: "WORKER" in first.said()), first.said()
    one, zero = ranks.start(1), ranks.start(0)
    assert ranks.until(lambda: "READY" in one.said() and "READY" in zero.said())
    time.sleep(2)
    assert "WORKER" not in zero.said()
    first.proc.kill()  # the second run takes over, and its other rank does not mistake that for its own rank 0
    assert ranks.until(lambda: zero.proc.poll() is not None and one.proc.poll() is not None)
    assert "TEACHER" in zero.said() and "TEACHER" in one.said()


# ---------------------------------------------------------------------------
# L4-3: which rows are held out depends on the rows, and a start checkpoint is not validated on what it has seen
# ---------------------------------------------------------------------------


class _Drafter(torch.nn.Module):
    """A trunk weight and a new weight, and a selector for six tokens where the options ask for one. The selector and
    the ways in and out of a checkpoint are those of the Tether model."""

    def __init__(self, cfg):
        super().__init__()
        torch.manual_seed(0)
        self.pre_head_norm = torch.nn.Linear(1, 1, bias=False)
        self.attention_conv = torch.nn.Linear(1, 1, bias=False)
        for p in self.parameters():
            torch.nn.init.ones_(p)
        self.candidate_selector = self.token_feedback = None
        if cfg.use_trilinear_selector:
            from myron.tether.model import TrilinearCandidateSelector

            self.candidate_selector = TrilinearCandidateSelector(SimpleNamespace(
                vocab_size=6, hidden_size=4, d_draft=3, selector_rank=2, selector_top_k=2, rms_norm_eps=1e-6,
                tether_version=cfg.tether_version))
        self.config = SimpleNamespace(save_pretrained=lambda directory: None)

    def build_window_bool_mask(self, *args, **kw):
        return None

    def forward_training(self, *args, **kw):
        out = self.pre_head_norm.weight + self.attention_conv.weight
        if self.candidate_selector is not None:
            previous, candidates = torch.tensor([[1, 5]]), torch.tensor([[[0, 2], [3, 4]]])
            out = out + self.candidate_selector.score_shortlist_parallel(torch.ones(1, 2, 3), previous, candidates).sum()
        return out, None, None

    def warm_start_from_v2_state_dict(self, weights, **kw):
        from myron.tether.model import Qwen4TetherModel

        return Qwen4TetherModel.warm_start_from_v2_state_dict(self, weights, **kw)

    def export_inference_state_dict(self):
        from myron.tether.model import Qwen4TetherModel

        return Qwen4TetherModel.export_inference_state_dict(self)


class _Tether:
    """Runs "myron tether train" on rows known by a number, with stand-ins for vLLM, the teacher and the model.

    The rows come from a token cache in the format of earlier versions. Row n starts with token 1000 + n.
    """

    def __init__(self, monkeypatch, tmp_path, capsys):
        import myron.tether.train as mod

        self.mod, self.tmp, self.capsys, self.llm = mod, tmp_path, capsys, mock.MagicMock()
        self.tok = SimpleNamespace(chat_template="x", special_tokens_map={}, get_vocab=lambda: {"a": 0})
        self.plan, evaluate_validation = mod.plan_epoch_batches, mod.evaluate_validation
        batch = dict.fromkeys("anchors max_l ctx_valid bonus_emb anchor_hidden kv_padded prefix_emb bonus_ple_emb "
                              "prefix_ple_embs bonus_ids prev2_ids prev1_ids gdn_states teacher_mixed_h target_top_ids "
                              "target_top_lp valid_mask prefix_ids total_tokens".split(), 0)

        def extract(llm, capturer, rows, **kw):
            if len(self.now.batches) == self.now.stop_after:
                raise KeyboardInterrupt
            self.now.batches.append([self.number(r) for r in rows])
            return batch

        def plan(rows, *args, **kw):
            self.now.trained += [self.number(r) for r in rows]
            return self.plan(rows, *args, **kw)

        def evaluate(model, llm, capturer, rows, **kw):
            self.now.validated = [self.number(r) for r in rows]
            if not rows:
                return evaluate_validation(model, llm, capturer, rows, **kw)
            return {"overall_expected_tokens_per_cycle": 2.0, "by_domain": {}}

        monkeypatch.setenv("TETHER_STUDENT_DEVICE", "cpu")
        monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=self.llm))
        for name, stand_in in dict(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *a, **k: self.tok),
            TeacherFeatureCapture=lambda *a, **k: SimpleNamespace(
                ple_emb=0, lookup_ple=None, embed_weight=torch.arange(24.0).view(6, 4).sin(),
                lm_head_weight=torch.arange(24.0).view(6, 4).cos()),
            Qwen4TetherModel=_Drafter,
            extract_batch_training_tensors=extract,
            plan_epoch_batches=plan,
            evaluate_validation=evaluate,
            compute_dpace_tether_loss=lambda out, *a, **k: (out.sum(), collections.defaultdict(lambda: 1.0)),
        ).items():
            monkeypatch.setattr(mod, name, stand_in)
        if not torch.cuda.is_available():
            monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: SimpleNamespace(total_memory=2**36))
        monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
        monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
        self.monkeypatch = monkeypatch

    @staticmethod
    def row(n, cap, size=None):
        """Tokens and assistant mask of row n, cut at cap. Its length is between 40 and 199 unless size is given."""
        size = min(cap, size or 40 + n * 37 % 160)
        return [1000 + n] * size, [False] * 8 + [True] * (size - 8)

    @staticmethod
    def number(row):
        return row[0][0] - 1000

    def __call__(self, numbers, out, *flags, cap=64, size=lambda n: None, stop_after=-1):
        raw = [{"id": f"{place}-{n}"} for place, n in enumerate(numbers)]
        (self.tmp / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raw))
        cache = f"tok_cache_{self.mod.tok_cache_key(self.tok, raw, cap)}_n{len(raw)}_L{cap}.pkl"
        (self.tmp / cache).write_bytes(pickle.dumps([(*self.row(n, cap, size(n)), "prose", 1) for n in numbers]))
        self.monkeypatch.setattr(sys, "argv", [
            "train", "--model-path", "m", "--harvest-glob", str(self.tmp / "rows.jsonl"), "--cache-dir", str(self.tmp),
            "--output-dir", str(self.tmp / out), "--max-seq-len", str(cap), "--batch-size", "8", "--epochs", "1",
            "--eval-every", "4", "--freeze-trunk-steps", "0", *map(str, flags)])
        self.now = SimpleNamespace(trained=[], validated=[], batches=[], stop_after=stop_after)
        self.capsys.readouterr()
        with contextlib.suppress(KeyboardInterrupt):
            self.mod.main()
        self.now.said = self.capsys.readouterr().out
        return self.now


@pytest.fixture
def tether(monkeypatch, tmp_path, capsys):
    return _Tether(monkeypatch, tmp_path, capsys)


def test_rows_added_to_a_corpus_never_turn_training_rows_into_validation_rows(tether):
    small = tether(range(600), "small", "--val-size", 24)
    grown = tether([*range(600, 700), *range(600)], "grown", "--val-size", 24)
    for run, rows in ((small, 600), (grown, 700)):
        assert len(run.validated) == 24 and len(run.trained) == rows - 24
        assert not set(run.validated) & set(run.trained)
    assert not set(grown.validated) & set(small.trained)
    assert set(grown.validated) & set(small.validated)


@pytest.mark.parametrize("flag", ["--warm-start-v2", "--resume-from"])
@pytest.mark.parametrize("change", ["more rows", "larger validation", "longer rows", "shorter rows"])
def test_a_start_checkpoint_is_not_validated_on_rows_it_was_trained_on(tether, tmp_path, flag, change):
    first = tether(range(600), "first", "--val-size", 24, cap=128)
    start = (flag, tmp_path / "first" / "best")
    second = {
        "more rows": lambda: tether(range(1200), "second", *start, cap=128),
        "larger validation": lambda: tether(range(620), "second", "--val-size", 31, *start, cap=128),
        "longer rows": lambda: tether(range(620), "second", "--val-size", 24, *start, cap=256),
        "shorter rows": lambda: tether(range(620), "second", "--val-size", 24, *start, cap=64),
    }[change]()
    assert first.trained and second.trained and second.validated
    assert not set(second.validated) & set(first.trained)
    assert not set(second.validated) & set(second.trained)
    assert "Warning" not in second.said


def test_rows_of_every_earlier_checkpoint_stay_out_of_validation(tether, tmp_path):
    first = tether(range(500), "first")
    second = tether(range(500, 1000), "second", "--warm-start-v2", tmp_path / "first" / "best")
    third = tether(range(1500), "third", "--warm-start-v2", tmp_path / "second" / "best_raw")
    assert len(third.validated) == 75
    assert not set(third.validated) & {*first.trained, *second.trained}


def test_a_start_checkpoint_without_a_record_gives_a_warning(tether, tmp_path):
    from safetensors.torch import save_file

    (tmp_path / "old").mkdir()
    save_file({"w": torch.ones(1)}, tmp_path / "old" / "model.safetensors")
    first = tether(range(600), "first", "--warm-start-v2", tmp_path / "old")
    second = tether(range(600), "second", "--resume-from", tmp_path / "first" / "best")
    for run in (first, second):  # what the older checkpoint has seen stays unknown for the ones after it
        assert run.trained and run.validated
        warning, = (line for line in run.said.splitlines() if "Warning" in line)
        assert "validation" in warning and str(tmp_path / "old") in warning


def test_a_start_checkpoint_with_another_chat_template_gives_a_warning(tether, tmp_path):
    """Its rows have other token ids, so the digests cannot say which of them it was trained on."""
    tether(range(300), "first")
    tether.tok.chat_template = "y"
    second = tether(range(300), "second", "--warm-start-v2", tmp_path / "first" / "best")
    assert second.trained and any("Warning" in line and "template" in line for line in second.said.splitlines())


def test_copies_of_a_row_stay_on_one_side(tether):
    run = tether([n for n in range(300) for _ in range(2)], "out")
    assert len(run.validated) == 30 and len(run.trained) == 570
    assert not set(run.validated) & set(run.trained)


def test_long_rows_keep_their_share_of_validation(tether):
    run = tether(range(700), "out", cap=4096, size=lambda n: 3800 + n % 9 if n < 200 else None)
    assert len(run.validated) == 35 and sum(n < 200 for n in run.validated) == 7
    assert not set(run.validated) & set(run.trained)


@pytest.mark.parametrize("parent", [False, True])
def test_an_interrupted_run_continues_with_its_split(tether, tmp_path, parent):
    start = ("--tether-v3",)
    if parent:
        tether(range(300, 800), "parent")
        start += ("--warm-start-v2", tmp_path / "parent" / "best")
    whole = tether(range(800), "whole", *start)
    part = tether(range(800), "part", *start, stop_after=30)
    rest = tether(range(800), "part", "--tether-v3", "--resume-from", tmp_path / "part" / "latest")
    assert len(part.batches) == 30 and "Resumed exact training state" in rest.said
    done = len(whole.batches) - len(rest.batches)
    assert 0 < done <= 30 and part.batches[:done] + rest.batches == whole.batches
    assert part.validated == rest.validated == whole.validated
    third = tether(range(1200), "third", "--warm-start-v2", tmp_path / "part" / "best")
    assert not set(third.validated) & set(whole.trained)


@pytest.mark.parametrize("start", ["nothing", "a v2 drafter", "its own kind"])
@pytest.mark.parametrize("flags", ["", "--tether-v3", "--tether-v4 --v4-gdn", "--tether-v4 --v4-gdn --v4-selector"],
                         ids=["v2", "v3", "v4", "v4-selector"])
def test_an_interrupted_run_ends_with_the_weights_of_an_uninterrupted_one(tether, tmp_path, flags, start):
    """A run that started from another drafter has its own optimizer groups, and does not train the trunk at first.

    A selector that no start checkpoint has learns on top of the target's embeddings. The inference weights have the sum
    of both, and the training state has them apart.
    """
    from safetensors.torch import load_file

    has_selector = "v3" in flags or "selector" in flags
    flags = [*flags.split(), "--freeze-trunk-steps", 20]
    if start != "nothing":
        tether(range(100), "first", *(flags if start == "its own kind" else []))
    start_flags = [] if start == "nothing" else ["--warm-start-v2", tmp_path / "first" / "latest"]
    tether(range(400), "whole", *flags, *start_flags)
    tether(range(400), "part", *flags, *start_flags, stop_after=10)
    tether(range(400), "part", *flags, "--resume-from", tmp_path / "part" / "latest")
    whole, part = (torch.load(tmp_path / out / "latest" / "training_state.pt", weights_only=False)
                   for out in ("whole", "part"))
    assert whole["global_step"] == part["global_step"] == 47
    assert len(whole["model"]) == (2 if not has_selector else 5 if start == "its own kind" else 9)
    weights = [load_file(tmp_path / out / "latest" / "model.safetensors") for out in ("whole", "part")]
    for a, b in ((whole["model"], part["model"]), weights):
        assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _split_by_position(rows, val_size):
    """The split of runs before 2026-12-30: (training rows, validation rows)."""
    rows, rng = list(rows), random.Random(20261210)
    rng.shuffle(rows)
    n = min(val_size, max(24, len(rows) // 20))
    long, short = [r for r in rows if len(r[0]) >= 3800], [r for r in rows if len(r[0]) < 3800]
    if len(long) < 64:
        return rows[n:], rows[:n]
    long_n = min(48, len(long) // 10, n // 5)
    train = short[n - long_n:] + long[long_n:]
    rng.shuffle(train)
    return train, short[:n - long_n] + long[:long_n]


def _batches_by_position(tether, n, size, val_size):
    """Numbers of the rows that such a run on rows 0 to n - 1 trained on, by batch, and of those it validated on."""
    rows = [(*tether.row(i, 4096, size(i)), "prose", 1) for i in range(n)]
    train, val = _split_by_position(rows, val_size)
    plan = tether.plan(train, 0, batch_size=8, max_batch_tokens=0, dp_world_size=1, grad_accum=1)
    return [[tether.number(r) for r in batch] for batch in plan], [tether.number(r) for r in val]


@pytest.mark.parametrize("long", [0, 100])
def test_a_run_from_before_the_change_is_resumed_with_its_own_split(tether, tmp_path, long):
    size = lambda n: 3800 + n % 9 if n < long else None
    tether(range(700), "run", cap=4096, size=size)
    latest = tmp_path / "run" / "latest"
    state = torch.load(latest / "training_state.pt", weights_only=False)
    state["extra"].pop("row_split", None)
    state.update(global_step=4, next_batch=4)
    torch.save(state, latest / "training_state.pt")
    (latest / "training_meta.json").write_text(json.dumps({"step": 4}))
    (latest / "row_split.npz").unlink(missing_ok=True)

    batches, val = _batches_by_position(tether, 700, size, 360)
    once = tether(range(700), "run", "--resume-from", latest, cap=4096, size=size, stop_after=10)
    again = tether(range(700), "run", "--resume-from", latest, cap=4096, size=size)  # from step 12 of the resumed run
    assert once.batches == batches[4:14] and again.batches == batches[12:]
    assert once.validated == again.validated == val


@pytest.mark.parametrize("long", [0, 100])
def test_a_run_without_validation_trains_as_it_did_before(tether, long):
    size = lambda n: 3800 + n % 9 if n < long else None
    run = tether(range(700), "run", "--val-size", 0, cap=4096, size=size)
    assert (run.batches, run.validated) == _batches_by_position(tether, 700, size, 0)


@pytest.mark.parametrize("warm", [False, True])
def test_a_run_without_validation_saves_no_step_as_the_best(tether, tmp_path, warm):
    """It has no score that could say which step is the best one."""
    tether(range(100), "first")
    start = ["--warm-start-v2", tmp_path / "first" / "latest"] if warm else []
    out, flags = tmp_path / "out", ["--val-size", 0]
    tether(range(300), "out", *flags, *start, stop_after=20)
    rest = tether(range(300), "out", *flags, "--resume-from", out / "latest")
    assert rest.validated == [] and "Resumed exact training state" in rest.said
    assert "best val" not in rest.said and "no validation rows" in rest.said.splitlines()[-1]
    assert [p.name for p in out.iterdir()] == ["latest"] and (out / "latest" / "model.safetensors").is_file()
    assert json.loads((out / "latest" / "training_meta.json").read_text())["val_summary"] is None


def test_a_step_that_cannot_be_split_is_refused_before_the_corpus_is_read(tether, capsys):
    with pytest.raises(ValueError, match="cannot split a step"):
        tether(range(100), "out", "--grad-accum-steps", 2)
    assert "Loaded" not in capsys.readouterr().out
    tether.llm.assert_not_called()


def test_a_corpus_without_an_unseen_row_is_refused_before_the_teacher_loads(tether, tmp_path):
    tether(range(100), "first", "--val-size", 0)
    start = ("--warm-start-v2", tmp_path / "first" / "latest")
    tether.llm.reset_mock()
    with pytest.raises(ValueError, match="--val-size 0"):
        tether(range(100), "second", *start)
    assert not tether.llm.called
    assert len(tether(range(100), "second", "--val-size", 0, *start).trained) == 100


@pytest.mark.parametrize("same", [True, False])
def test_ranks_that_split_the_corpus_differently_stop(tether, monkeypatch, same):
    group = SimpleNamespace(all_gather_obj=lambda mine: [mine, mine if same else 0])
    for name, stand_in in {
        "utils": SimpleNamespace(StatelessProcessGroup=SimpleNamespace(create=lambda **kw: group)),
        "device_communicators.pynccl": SimpleNamespace(PyNcclCommunicator=lambda *a, **k: mock.MagicMock()),
    }.items():
        monkeypatch.setitem(sys.modules, f"vllm.distributed.{name}", stand_in)
    ranks = ("--dp-world-size", 2, "--dp-rank", 0, "--feedback-from-slot0")
    if same:
        assert tether(range(300), "out", *ranks).batches
    else:
        with pytest.raises(RuntimeError, match="rank"):
            tether(range(300), "out", *ranks)
        assert not tether.now.batches


class _DFlash2:
    """Runs "myron dflash2 train" on conversations known by a number, with stand-ins for the teacher and the model."""

    def __init__(self, monkeypatch, tmp_path, capsys):
        import myron.dflash2.train as mod

        self.mod, self.tmp, self.capsys, self.monkeypatch = mod, tmp_path, capsys, monkeypatch
        net, pack, evaluate, tau = torch.nn.Linear(1, 1), mod.pack, mod.evaluate, itertools.count(1)
        net.cuda = lambda: net
        zeros = torch.zeros
        monkeypatch.setattr(torch, "zeros", lambda *size, device=None: zeros(*size))

        def packed(rows, budget):
            self.now.append([self.number(r) for r in rows])
            return pack(rows, budget)

        for name, stand_in in dict(
            DFlash2=lambda cfg: net,
            load_export=lambda *a: None,
            export_state_dict=lambda model: {"w": torch.ones(1)},
            Teacher=lambda *a: SimpleNamespace(run=lambda rows: [(None, None)] * len(rows)),
            seq_loss=lambda *a, **k: None,
            evaluate=lambda *a: ([0.5], next(tau), 1.0) if a[3] else evaluate(*a),
            pack=packed,
        ).items():
            monkeypatch.setattr(mod, name, stand_in)
        monkeypatch.setattr(mod.D2Config, "from_json", lambda path: SimpleNamespace(taps=(), block=8))
        from safetensors.torch import save_file

        (tmp_path / "old").mkdir()
        (tmp_path / "old" / "config.json").write_text("{}")
        save_file({"w": torch.ones(1)}, tmp_path / "old" / "model.safetensors")

    @staticmethod
    def number(row):
        return row["ids"][2] - 1000

    @staticmethod
    def rows(n, calls=1, domain="math", tag=None):
        """The calls of conversation n: each repeats the first user turn, which starts with token 1000 + n."""
        for call in range(calls):
            prompt = [1, 5, 1000 + n, 2, *([1, 6, 7, 2, 1, 5, 8, 2] * call), 1, 6]
            yield {"domain": domain, "thinking": True, "finish": "stop", "prompt_ids": prompt,
                   "response_ids": [9] * 20, **({"session": tag} if tag else {})}

    def __call__(self, rows, init, out, *flags):
        (self.tmp / "shard.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.monkeypatch.setattr(sys, "argv", [
            "train", "--target", "t", "--init", str(self.tmp / init), "--data", str(self.tmp / "shard.jsonl"),
            "--out", str(self.tmp / out), "--budget", "200", *map(str, flags)])
        self.now = []
        self.capsys.readouterr()
        self.mod.main()
        validated, trained = self.now
        return SimpleNamespace(validated=validated, trained=trained, said=self.capsys.readouterr().out)

    def singles(self, numbers):
        return [row for n in numbers for row in self.rows(n)]


@pytest.fixture
def dflash2(monkeypatch, tmp_path, capsys):
    return _DFlash2(monkeypatch, tmp_path, capsys)


def test_dflash2_holds_out_the_same_conversations_for_every_seed_and_corpus_size(dflash2):
    small = dflash2(dflash2.singles(range(400)), "old", "small", "--eval-rows", 20)
    grown = dflash2(dflash2.singles([*range(400, 500), *range(400)]), "old", "grown", "--eval-rows", 20, "--seed", 1)
    assert len(small.validated) == len(grown.validated) == 20
    assert not set(grown.validated) & set(small.trained) and set(grown.validated) & set(small.validated)


@pytest.mark.parametrize("kept", ["best", "last"])
def test_dflash2_does_not_validate_on_conversations_its_start_was_trained_on(dflash2, kept):
    first = dflash2(dflash2.singles(range(300)), "old", "first", "--eval-rows", 20)
    second = dflash2(dflash2.singles(range(300, 600)), f"first/{kept}", "second", "--eval-rows", 20)
    third = dflash2(dflash2.singles(range(700)), f"second/{kept}", "third", "--eval-rows", 60)
    assert len(third.validated) == 60 and len(third.trained) == 640
    assert not set(third.validated) & {*first.trained, *second.trained}


def test_dflash2_warns_about_a_start_without_a_record(dflash2, tmp_path):
    first = dflash2(dflash2.singles(range(100)), "old", "first", "--eval-rows", 10)
    second = dflash2(dflash2.singles(range(100)), "first/best", "second", "--eval-rows", 10)
    for run in (first, second):
        assert run.trained and run.validated
        warning, = (line for line in run.said.splitlines() if "Warning" in line)
        assert str(tmp_path / "old") in warning


def test_dflash2_does_not_take_a_new_session_for_an_old_one_with_the_same_tag(dflash2):
    """Every agent run numbers its sessions from s0000."""
    sessions = lambda numbers: [r for i, n in enumerate(numbers) for r in dflash2.rows(n, 5, "agent", f"s{i:04d}")]
    first = dflash2(sessions(range(40)), "old", "first", "--eval-rows", 20)
    second = dflash2(sessions(range(40, 80)), "first/best", "second", "--eval-rows", 20)
    same = dflash2(sessions(range(40)), "first/best", "same", "--eval-rows", 20)
    for run in (first, second, same):
        assert len(run.validated) == 20 and len(run.trained) == 180
        assert not set(run.validated) & set(run.trained)
    assert not set(same.validated) & set(first.trained)


def test_dflash2_holds_out_the_only_conversation_that_is_new(dflash2):
    dflash2(dflash2.singles(range(10)), "old", "first", "--eval-rows", 0)
    for n in range(100, 120):
        assert dflash2(dflash2.singles([*range(10), n]), "first/last", f"second{n}", "--eval-rows", 1).validated == [n]


def test_dflash2_reports_no_score_without_held_out_rows(dflash2, tmp_path):
    run = dflash2(dflash2.singles(range(50)), "old", "out", "--eval-rows", 0)
    assert len(run.trained) == 50 and not (tmp_path / "out" / "best").exists()
    scores = [json.loads(line)["tau"] for line in (tmp_path / "out" / "train.jsonl").open() if "tau" in line]
    assert len(scores) == 2 and all(math.isnan(tau) for tau in scores)


def test_dflash2_refuses_data_without_an_unseen_conversation(dflash2):
    dflash2(dflash2.singles(range(50)), "old", "first", "--eval-rows", 0)
    with pytest.raises(ValueError, match="--eval-rows 0"):
        dflash2(dflash2.singles(range(50)), "first/last", "second")
    assert len(dflash2(dflash2.singles(range(50)), "first/last", "second", "--eval-rows", 0).trained) == 50
