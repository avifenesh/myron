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
import re
import runpy
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import types
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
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

# One rank: the real main() up to the teacher load, with a stand-in tokenizer. Its process group has a real TCP store and
# passes objects in the same order as that of vLLM 0.35.0. argv: a JSON object, see _Ranks.start.
RANK = """
import json, os, pickle, sys, time, types
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from unittest import mock
opt = json.loads(sys.argv[1])
import myron.tether.train as T
from torch.distributed import TCPStore

class Tok:
    chat_template, special_tokens_map = "x", {}
    def get_vocab(self):
        return {"a": 0}

class Group:
    @classmethod
    def create(cls, host, port, rank, world_size):
        cls.one = self = cls()
        self.rank, self.size, self.calls = rank, world_size, 0
        self.store = TCPStore(host, port, world_size, rank == 0, timedelta(seconds=60), use_libuv=False)
        self.store.set_timeout(timedelta(seconds=opt.get("limit", 60)))
        return self

    def all_gather_obj(self, obj):
        self.calls += 1
        out = []
        for rank in range(self.size):
            if rank == self.rank:
                self.store.set(f"{self.calls}/{rank}", pickle.dumps(obj))
                time.sleep(opt.get("slow", 0))
            out.append(pickle.loads(self.store.get(f"{self.calls}/{rank}")))
        return out

def end(*args, **kw):
    if opt.get("ranks", 2) > 1 and hasattr(Group, "one"):
        Group.one.all_gather_obj(0)  # the store ends with rank 0
        time.sleep(0 if opt["rank"] else 1)
    print("END", flush=True)
    os._exit(0)

def teacher(**kw):
    print("TEACHER", flush=True)
    if "load" not in opt:
        end()
    if opt["load"] == "fails":
        ThreadPoolExecutor().submit(time.sleep, 600)
        raise OSError("the teacher did not load")
    time.sleep(opt["load"])
    return mock.MagicMock()

def until(name):
    while not os.path.exists(name):
        time.sleep(0.05)

def worker(*args, real=T._init_mp_tok_worker):
    real(*args)
    print("WORKER", os.getpid(), flush=True)
    if opt.get("build") == "endless":
        time.sleep(600)

def key(*args):
    print("READY", flush=True)
    if opt.get("after"):
        until(opt["after"])
    return opt.get("key", "k")

def broken(*args, **kw):
    raise OSError(28, "No space left on device")

def dump(obj, f, real=pickle.dump, **kw):
    real(obj, f, **kw)
    print("DUMPED", flush=True)
    until(opt["replace"])

sys.modules["vllm"] = types.SimpleNamespace(LLM=teacher)
sys.modules["vllm.distributed.utils"] = types.SimpleNamespace(StatelessProcessGroup=Group)
sys.modules["vllm.distributed.device_communicators.pynccl"] = types.SimpleNamespace(PyNcclCommunicator=end)
T.TeacherFeatureCapture = lambda *a, **k: mock.MagicMock()
model = mock.MagicMock(candidate_selector=None)
model.to.return_value = model
T.Qwen4TetherModel = lambda cfg: model
T.torch.cuda.set_device = lambda device: None
T.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda *a, **k: Tok())
T.torch.cuda.get_device_properties = lambda i: types.SimpleNamespace(total_memory=2**36)
T.TOK_WAIT_LOG_S, T.TOK_VISIBLE_S = 0.5, 2
T.ALIVE_EVERY_S, T.GONE_AFTER_S = 0.2, 3
T.tok_cache_key, T._init_mp_tok_worker = key, worker
T.tokenize_conversation_with_assistant_mask = lambda tok, rec, n: ([7] * 40, [True] * 40)
if opt.get("build") == "broken":
    T.collect_tokenized = broken
if opt.get("replace"):
    pickle.dump = dump
sys.argv = ["train", "--model-path", "m", "--harvest-glob", opt["harvest"], "--cache-dir", opt["cache"],
            "--feedback-from-slot0", "--dp-rank", str(opt["rank"]), "--dp-world-size", str(opt.get("ranks", 2)),
            "--dp-port", str(opt["port"]), *opt.get("flags", [])]
T.main()
"""


class _Ranks:
    """Ranks of a two-GPU run, each a process of its own."""

    def __init__(self, tmp_path):
        self.tmp, self.running = tmp_path, []
        self.cache = tmp_path / "cache"
        self.cache.mkdir()
        (tmp_path / "rows.jsonl").write_text("".join(json.dumps({"id": n, "turns": [{"user": n}]}) + "\n" for n in range(100)))
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]

    def start(self, rank, workers=1, **opt):
        opt = {"rank": rank, "harvest": str(self.tmp / "rows.jsonl"), "cache": str(self.cache), "port": self.port, **opt}
        log = open(self.tmp / f"log{len(self.running)}.txt", "w+")
        proc = subprocess.Popen([sys.executable, "-c", RANK, json.dumps(opt)], stdout=log, stderr=subprocess.STDOUT,
                                env={**os.environ, "TETHER_TOK_WORKERS": str(workers), "TETHER_STUDENT_DEVICE": "cpu"},
                                start_new_session=True)
        rank = SimpleNamespace(proc=proc, said=lambda: Path(log.name).read_text(),
                               workers=lambda: [int(line.split()[1]) for line in rank.said().splitlines() if "WORKER" in line])
        self.running.append(rank)
        return rank

    def until(self, check, seconds=180):
        """Whether check() came true in time. The time is for a machine that runs other suites as well."""
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if check():
                return True
            time.sleep(0.05)
        return False

    def ended(self, *ranks, seconds=180):
        return self.until(lambda: all(rank.proc.poll() is not None for rank in ranks), seconds)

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


@pytest.mark.parametrize("when", ["at work", "reading"])
def test_a_waiting_rank_notices_that_rank_0_was_killed(ranks, tmp_path, when):
    """Whether rank 1 waits already, or still reads its rows. The tokenizer processes of rank 0 do not stay either."""
    one, zero = ranks.start(1, after=str(tmp_path / "go")), ranks.start(0, workers=3, build="endless")
    if when == "at work":
        (tmp_path / "go").touch()
        assert ranks.until(lambda: "for rank 0" in one.said()), one.said()
    assert ranks.until(lambda: len(zero.workers()) == 3 and "READY" in one.said()), zero.said()
    zero.proc.kill()  # not its workers, as the OOM killer does
    zero.proc.wait()
    (tmp_path / "go").touch()
    assert ranks.ended(one, seconds=20), f"rank 1 still waits: {one.said()}"
    assert one.proc.returncode and "rank 0 stopped" in one.said().splitlines()[-1]
    alive = lambda: subprocess.run(["ps", "-o", "pid=", "-p", ",".join(map(str, zero.workers()))], capture_output=True,
                                   check=False).stdout
    assert ranks.until(lambda: not alive(), 10), "tokenizer processes stay without their parent"


@pytest.mark.parametrize("first", [0, 1])
def test_ranks_go_on_together_whichever_comes_first(ranks, first):
    order = [first, 1 - first]
    one = ranks.start(order[0])
    time.sleep(2)
    other = ranks.start(order[1])
    assert ranks.ended(one, other), one.said() + other.said()
    for rank in (one, other):
        assert rank.proc.returncode == 0 and "TEACHER" in rank.said(), rank.said()
    assert [p.suffix for p in ranks.cache.iterdir()] == [".pkl"]


def test_a_waiting_rank_reports_the_error_of_rank_0(ranks, tmp_path):
    """Also when it comes to its rows only after rank 0 has failed."""
    one = ranks.start(1, after=str(tmp_path / "go"))
    zero = ranks.start(0, build="broken")
    assert ranks.until(lambda: "READY" in one.said() and "READY" in zero.said())
    time.sleep(2)
    (tmp_path / "go").touch()
    assert ranks.ended(zero, one)
    assert zero.proc.returncode and one.proc.returncode
    for rank in (zero, one):
        assert "No space left on device" in rank.said().splitlines()[-1]


def test_a_killed_tokenizer_worker_stops_every_rank(ranks):
    one, zero = ranks.start(1), ranks.start(0, build="endless")
    assert ranks.until(zero.workers), zero.said()
    os.kill(zero.workers()[0], signal.SIGKILL)
    assert ranks.ended(zero, one, seconds=20), zero.said()
    assert zero.proc.returncode and one.proc.returncode
    assert "BrokenProcessPool" in one.said().splitlines()[-1]


@pytest.mark.parametrize("option, message", [({"key": "other"}, "needs tok_rows_other"), ({"cache": "elsewhere"}, "--cache-dir")])
def test_a_rank_with_other_options_is_refused_before_the_teacher_loads(ranks, tmp_path, option, message):
    if "cache" in option:
        option = {"cache": str(tmp_path / "elsewhere")}
    ranks.start(0)
    one = ranks.start(1, **option)
    assert ranks.ended(one), one.said()
    assert one.proc.returncode and message in one.said().splitlines()[-1]
    assert "TEACHER" not in one.said()


def test_every_rank_reports_that_one_of_them_holds_out_other_rows(ranks):
    """Rank 0, which holds the store, is not the first to end: rank 1 may still have to read what rank 2 holds out."""
    all_three = [ranks.start(0, ranks=3), ranks.start(1, ranks=3, slow=1), ranks.start(2, ranks=3, flags=["--val-size", "3"])]
    assert ranks.ended(*all_three), all_three[0].said()
    for rank in all_three:
        assert rank.proc.returncode and "TEACHER" not in rank.said()
        assert "hold out different rows" in rank.said().splitlines()[-1], rank.said()


@pytest.mark.parametrize("slow", [0, 1])
def test_a_rank_waits_for_one_that_loads_its_teacher_for_longer(ranks, slow):
    """However long that takes: the store has a time limit for a single wait, and it is not one for the load."""
    both = [ranks.start(rank, limit=2, load=8 if rank == slow else 0) for rank in (0, 1)]
    assert ranks.ended(*both), both[0].said() + both[1].said()
    for rank in both:
        assert rank.proc.returncode == 0 and "END" in rank.said(), rank.said()
    assert f"for rank {slow} to load its teacher" in both[1 - slow].said()


@pytest.mark.parametrize("killed", [0, 1])
def test_a_rank_notices_that_another_one_ended_while_it_loaded_its_teacher(ranks, killed):
    both = [ranks.start(rank, load=600 if rank == killed else 0) for rank in (0, 1)]
    waits = both[1 - killed]
    assert ranks.until(lambda: f"for rank {killed} to load" in waits.said()), waits.said()
    both[killed].proc.kill()
    assert ranks.ended(waits, seconds=20), f"still waits: {waits.said()}"
    assert waits.proc.returncode and f"rank {killed} has ended" in waits.said().splitlines()[-1]


def test_a_rank_that_failed_counts_as_gone_while_a_library_keeps_it_alive(ranks):
    failed, waits = ranks.start(1, load="fails"), ranks.start(0, load=0)
    assert ranks.ended(waits, seconds=30), f"still waits: {waits.said()}"
    assert "the teacher did not load" in failed.said() and failed.proc.poll() is None
    assert waits.proc.returncode and "rank 1 has ended" in waits.said().splitlines()[-1]


def test_two_single_gpu_runs_can_write_the_same_cache_at_once(ranks, tmp_path):
    first = ranks.start(0, ranks=1, replace=str(tmp_path / "go"))
    assert ranks.until(lambda: "DUMPED" in first.said()), first.said()
    second = ranks.start(0, ranks=1)
    assert ranks.ended(second)
    (tmp_path / "go").touch()
    assert ranks.ended(first)
    for run in (first, second):
        assert "Saved tokenized cache" in run.said() and "TEACHER" in run.said(), run.said()
    assert [p.suffix for p in ranks.cache.iterdir()] == [".pkl"]
    third = ranks.start(0, ranks=1)
    assert ranks.ended(third) and "TEACHER" in third.said() and not third.workers()


def test_a_cache_from_before_the_change_is_built_again(ranks):
    """It does not say which conversations its rows belong to."""
    (ranks.cache / "tok_cache_k_n100_L2048.pkl").write_bytes(pickle.dumps([([7] * 40, [True] * 40, "math")]))
    both = [ranks.start(1), ranks.start(0)]
    assert ranks.ended(*both)
    assert all("TEACHER" in rank.said() for rank in both) and len(both[1].workers()) == 1


def test_one_gpu_trains_without_a_writable_cache_directory(ranks):
    ranks.cache.chmod(0o555)
    only, failing = ranks.start(0, ranks=1), ranks.start(0, ranks=1, build="broken")
    try:
        assert ranks.ended(only, failing)
    finally:
        ranks.cache.chmod(0o755)
    assert "TEACHER" in only.said() and "could not write tok_cache" in only.said()
    assert "No space left on device" in failing.said().splitlines()[-1]  # its own error, not one about the directory


# ---------------------------------------------------------------------------
# L4-3: which rows a run holds out, and what a checkpoint says about the rows it has seen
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

    The rows come from a token cache. Row n asks question n and starts with token 1000 + n.
    """

    def __init__(self, monkeypatch, tmp_path, capsys):
        import myron.tether.train as mod

        self.mod, self.tmp, self.capsys, self.llm = mod, tmp_path, capsys, mock.MagicMock()
        self.scores = itertools.count(2.0, 0.001)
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
            counts, score = collections.Counter(r[2] for r in rows), next(self.scores)
            return {"overall_expected_tokens_per_cycle": score,
                    "by_domain": {d: {"count": n, "expected_tokens_per_cycle": score} for d, n in counts.items()}}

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
        return row[0][0] % 10_000_000 - 1000

    def __call__(self, numbers, out, *flags, cap=64, size=lambda n: None, domain=lambda n: "prose", stop_after=-1,
                 vocabulary=0, records=True):
        """vocabulary: another number gives every row other tokens. records: whether checkpoints name their rows."""
        raw = [{"id": f"{place}-{n}", "domain": domain(n), "turns": [{"user": f"question {n}"}]}
               for place, n in enumerate(numbers)]
        (self.tmp / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in raw))
        rows = []
        for n in numbers:
            ids, mask = self.row(n, cap, size(n))
            rows.append(([i + 10_000_000 * vocabulary for i in ids], mask, domain(n), 1))
        name = f"{self.mod.tok_cache_key(self.tok, raw, cap)}_n{len(raw)}_L{cap}.pkl"
        (self.tmp / f"tok_cache_{name}").write_bytes(pickle.dumps(rows))  # the cache of versions before 2026-12-31
        if hasattr(self.mod, "conversation_digest"):
            rows = [(*row, self.mod.conversation_digest(rec)) for row, rec in zip(rows, raw)]
            (self.tmp / f"tok_rows_{name}").write_bytes(pickle.dumps(rows))
        self.monkeypatch.setattr(sys, "argv", [
            "train", "--model-path", "m", "--harvest-glob", str(self.tmp / "rows.jsonl"), "--cache-dir", str(self.tmp),
            "--output-dir", str(self.tmp / out), "--max-seq-len", str(cap), "--batch-size", "8", "--epochs", "1",
            "--eval-every", "4", "--freeze-trunk-steps", "0", *map(str, flags)])
        self.now = SimpleNamespace(trained=[], validated=[], batches=[], stop_after=stop_after)
        self.capsys.readouterr()
        with contextlib.suppress(KeyboardInterrupt):
            self.mod.main()
        self.now.said = self.capsys.readouterr().out
        self.now.warnings = [line for line in self.now.said.splitlines() if "Warning" in line]
        if not records:
            for path in (self.tmp / out).glob("*/row_split.npz"):
                path.unlink()
        return self.now

    def before(self, numbers, out, *flags, val_size=360, **options):
        """A run of the version before 2026-12-31, which held rows out by position and kept no record of them."""
        split = self.mod.split_corpus
        self.monkeypatch.setattr(self.mod, "split_corpus", lambda rows, *args, **kw: (
            *_split_by_position(rows, val_size), split(rows, *args, **kw)[2]))
        run = self(numbers, out, *flags, records=False, **options)
        self.monkeypatch.setattr(self.mod, "split_corpus", split)
        return run


@pytest.fixture
def tether(monkeypatch, tmp_path, capsys):
    return _Tether(monkeypatch, tmp_path, capsys)


@pytest.mark.parametrize("flag", ["--warm-start-v2", "--resume-from"])
@pytest.mark.parametrize("change", ["more rows", "more rows in front", "larger validation", "longer rows", "shorter rows",
                                    "another tokenizer"])
def test_a_start_checkpoint_is_not_validated_on_rows_it_was_trained_on(tether, tmp_path, flag, change):
    first = tether(range(600), "first", "--val-size", 24, cap=128)
    assert len(first.validated) == 24 and len(first.trained) == 576
    numbers, size, options = range(620), 24, {"cap": 128}
    if change == "more rows in front":
        numbers = [*range(600, 1200), *range(600)]
    elif change == "more rows":
        numbers, size = range(1200), 24 + 30  # 5% of the new ones
    elif change == "larger validation":
        size = 31
    elif change == "another tokenizer":
        tether.tok.chat_template, options["vocabulary"] = "y", 1
    else:
        options["cap"] = 256 if change == "longer rows" else 64
    wanted = 360 if change in ("more rows", "larger validation") else 24
    second = tether(numbers, "second", "--val-size", wanted, flag, tmp_path / "first" / "best", **options)
    assert not set(second.validated) & {*first.trained, *second.trained}
    assert set(first.validated) <= set(second.validated) and len(second.validated) == size
    assert sorted(second.trained + second.validated) == sorted(numbers) and not second.warnings


def test_rows_of_every_earlier_checkpoint_stay_out_of_validation(tether, tmp_path):
    first = tether(range(500), "first")
    second = tether(range(500, 1000), "second", "--warm-start-v2", tmp_path / "first" / "best")
    third = tether(range(1500), "third", "--warm-start-v2", tmp_path / "second" / "best_raw")
    assert not set(third.validated) & {*first.trained, *second.trained}
    assert set(second.validated) <= set(third.validated)


def test_every_domain_has_its_share_of_validation(tether, tmp_path):
    """Also when a later corpus has more rows in some domains only."""
    domain = lambda n: f"old{n % 5}" if n < 1000 else "prose" if n < 1600 else "multilingual"
    count = lambda run: collections.Counter(map(domain, run.validated))
    first = tether(range(1000), "first", domain=domain)
    assert count(first) == {f"old{i}": 10 for i in range(5)} and not first.warnings
    second = tether(range(1700), "second", "--warm-start-v2", tmp_path / "first" / "best", domain=domain)
    assert count(second) == {**{f"old{i}": 10 for i in range(5)}, "prose": 30, "multilingual": 5} and not second.warnings
    assert set(first.validated) <= set(second.validated) and not set(first.trained) & set(second.validated)


def test_a_small_domain_has_a_row_before_a_large_one_has_two(tether):
    domain = lambda n: "math" if n < 1000 else f"small{n % 10}"
    run = tether(range(1050), "out", domain=domain)
    count = collections.Counter(map(domain, run.validated))
    assert count == {"math": 42, **{f"small{i}": 1 for i in range(10)}}


def test_a_domain_of_one_conversation_takes_no_share_of_validation(tether):
    """It trains, so the others give all rows."""
    domain = lambda n: "math" if n < 460 else f"single{n}"
    run = tether(range(500), "out", domain=domain)
    assert len(run.validated) == 25 and max(run.validated) < 460 and "instead of" not in run.said


@pytest.mark.parametrize("start", ["nothing", "other rows", "a checkpoint without a record"])
def test_a_run_says_why_it_validates_on_fewer_rows(tether, tmp_path, start):
    flags = [] if start == "nothing" else ["--warm-start-v2", tmp_path / "first" / "latest"]
    if flags:
        tether(range(5000, 5100), "first", records="without" not in start)
    long = tether(range(1000), "out", *flags, cap=4096, size=lambda n: 3800 + n % 9)
    assert len(long.validated) == 10
    assert ("10 rows instead of 50: only 0 rows are shorter than 3,800 tokens, and the longer ones give at most 10"
            in long.said)
    if "without" not in start:
        run = tether(range(20), "out", *flags, domain=lambda n: f"d{n % 10}")
        assert len(run.validated) == len({n % 10 for n in run.trained}) == 10
        assert "10 rows instead of 24: every domain keeps a conversation to train on" in run.said


def test_a_domain_without_validation_rows_is_named(tether, tmp_path):
    domain = lambda n: "math" if n < 300 else "prose"
    tether(range(300), "first", "--val-size", 0, domain=domain)
    second = tether(range(600), "second", "--warm-start-v2", tmp_path / "first" / "latest", domain=domain)
    assert second.validated and min(second.validated) >= 300
    assert len(second.warnings) == 1 and "math" in second.warnings[0] and "prose" not in second.warnings[0]


def test_new_rows_are_mostly_for_training(tether, tmp_path):
    """A checkpoint that has seen the whole old corpus is to learn from what was added."""
    tether(range(6000), "first", "--val-size", 0)
    second = tether(range(6100), "second", "--warm-start-v2", tmp_path / "first" / "latest")
    assert len(second.validated) == 24 and min(second.validated) >= 6000 and len(second.trained) == 6076
    assert "24 rows instead of 305" in second.said


@pytest.mark.parametrize("start", [False, True])
def test_long_rows_keep_their_share_of_validation(tether, tmp_path, start):
    options = {"cap": 4096, "size": lambda n: 3800 + n % 9 if n % 7 < 2 else None}
    flags = []
    if start:
        first = tether(range(700), "first", **options)
        assert len(first.validated) == 35 and sum(n % 7 < 2 for n in first.validated) == 7
        flags = ["--warm-start-v2", tmp_path / "first" / "best"]
    run = tether(range(1400), "out", *flags, **options)
    assert len(run.validated) == 70 and sum(n % 7 < 2 for n in run.validated) == 14
    assert not set(run.validated) & set(run.trained)
    if start:
        assert not set(run.validated) & set(first.trained)


def test_rows_of_one_conversation_stay_on_one_side(tether):
    run = tether([n for n in range(300) for _ in range(2)], "out")
    assert len(run.validated) == 30 and len(run.trained) == 570
    assert not set(run.validated) & set(run.trained)


def test_what_makes_rows_one_conversation():
    from myron.tether.train import conversation_digest

    row = {"id": 1, "system": None, "effort": "low", "domain": "math", "turns": [{"user": "a", "token_ids": [1]}, {"user": "b"}]}
    same = [{"system": ""}, {"id": 2, "effort": "high", "domain": "code"}, {"turns": [{"user": "a", "assistant_raw": "x"}]},
            {"turns": [{"user": "a"}, {"user": "c"}]}]
    other = [{"system": "s"}, {"turns": [{"user": "b"}]}, {"turns": [{"user": ["a"]}]}, {"system": "a", "turns": [{"user": None}]},
             {"turns": []}]
    first = conversation_digest(row)
    assert all(conversation_digest(row | change) == first for change in same)
    assert len({first, *(conversation_digest(row | change) for change in other)}) == 1 + len(other)


@pytest.mark.parametrize("flag", ["--warm-start-v2", "--resume-from"])
@pytest.mark.parametrize("long", [0, 100])
def test_a_start_from_before_the_change_keeps_its_validation_rows(tether, tmp_path, flag, long):
    options = {"cap": 4096, "size": lambda n: 3800 + n % 9 if n < long else None}
    old = tether.before(range(700), "old", **options)
    second = tether(range(700), "second", flag, tmp_path / "old" / "best", **options)
    third = tether(range(900), "third", flag, tmp_path / "second" / "best", **options)
    assert second.validated == old.validated and not set(third.validated) & {*old.trained, *second.trained}
    # What the old checkpoint had seen before its own run stays unknown.
    for run, reason in ((second, "old/best has no row_split.npz"),
                        (third, "the row_split.npz of second/best can miss some, because old/best had no row_split.npz")):
        warning, = run.warnings
        assert reason in warning and "--record-split" in warning
    with np.load(tmp_path / "third" / "best" / "row_split.npz") as record:  # a published checkpoint has this file
        assert not any(str(tmp_path) in str(record[name]) for name in record.files)


@pytest.mark.parametrize("state", [True, False], ids=["with a state", "from before states"])
def test_the_split_of_an_earlier_run_can_be_recorded(tether, monkeypatch, tmp_path, state):
    domain = lambda n: "math" if n % 3 else "prose"
    old = tether.before(range(700), "old", domain=domain)
    if not state:
        (tmp_path / "old" / "latest" / "training_state.pt").unlink()
    with monkeypatch.context() as without_vllm:
        without_vllm.setitem(sys.modules, "vllm", None)
        said = tether(range(700), "old", "--record-split", 665, "--grad-accum-steps", 2, domain=domain).said
    assert "Tokenized valid=700 (train=665, val=35" in said and ("Compare the line above" in said) == (not state)
    assert "Recorded as a run from scratch. If it began from a checkpoint, delete" in said  # its files do not say it
    assert all((d / "row_split.npz").is_file() for d in (tmp_path / "old").iterdir())
    again = tether(range(700), "again", "--warm-start-v2", tmp_path / "old" / "best", domain=domain)
    assert set(again.validated) == set(old.validated) and not again.warnings
    second = tether(range(1400), "second", "--warm-start-v2", tmp_path / "old" / "best", domain=domain)
    assert set(old.validated) <= set(second.validated) and not set(second.validated) & set(old.trained)
    assert len(second.validated) == 70 and not second.warnings

    records = {p: p.read_bytes() for p in (tmp_path / "second").glob("*/row_split.npz")}
    tether(range(1400), "second", "--record-split", 1330, domain=domain)
    assert len(records) == 3 and all(p.read_bytes() == record for p, record in records.items())


@pytest.mark.parametrize("change, message", [
    ("more rows", "684 training rows"), ("another --val-size", "670 training rows"), ("as many other rows", "tok_cache_id"),
    ("as many other rows, no state", "was validated on"), ("another directory", "older"),
])
def test_a_command_that_is_not_that_of_the_earlier_run_writes_no_record(tether, tmp_path, change, message):
    domain = lambda n: "math" if n % 3 else "prose"
    tether.before(range(700), "old", domain=domain)
    numbers = range(720) if change == "more rows" else range(5000, 5700) if "as many" in change else range(700)
    flags = ["--val-size", 30] if "--val-size" in change else []
    if "no state" in change:
        (tmp_path / "old" / "latest" / "training_state.pt").unlink()
        domain = lambda n: "code"
    with pytest.raises(FileNotFoundError if "directory" in change else ValueError, match=message):
        tether(numbers, "older" if "directory" in change else "old", "--record-split", 665, *flags, domain=domain)
    assert not list(tmp_path.glob("*/*/row_split.npz")) and not (tmp_path / "older").exists()


@pytest.mark.parametrize("answers", [1, 2])
@pytest.mark.parametrize("gap, trained", [("a start without a record", 950), ("an interrupted run from before the change", 1615)])
def test_a_record_with_a_gap_can_be_completed(tether, tmp_path, gap, trained, answers):
    """By the first command of the run, when the start has a record by now, or when the run started from nothing."""
    rows = lambda *numbers: [n for n in range(*numbers) for _ in range(answers)][:len(range(*numbers))]
    old = tether.before(range(700), "old")
    if "start" in gap:
        first, numbers = ("--warm-start-v2", tmp_path / "old" / "best"), rows(700, 1700)
        run = tether(numbers, "run", *first)
        tether(range(700), "old", "--record-split", 665)
        trained = len(run.trained)
        assert trained == 950 - sum(n in run.validated for n in numbers) + 50
    else:
        first, numbers = (), rows(1700)
        tether.before(numbers, "run", stop_after=10)
        _as_from_before_the_change(tmp_path / "run" / "latest")
        run = tether(numbers, "run", "--resume-from", tmp_path / "run" / "latest")
        assert len(run.trained) == trained
    start = ("--warm-start-v2", tmp_path / "run" / "latest")
    assert len(tether(range(2000), "early", *start).warnings) == 1
    said = tether(numbers, "run", "--record-split", trained, *first).said
    assert said.count("wrote") == len(list((tmp_path / "run").glob("*/row_split.npz"))) and "can be others" not in said
    third = tether(range(2000), "third", *start)
    assert not third.warnings and set(run.validated) - set(run.trained) <= set(third.validated)
    assert not set(third.validated) & {*run.trained, *(old.trained if "start" in gap else [])}


@pytest.mark.parametrize("change, message", [
    ("another number of rows", "has 950 training rows"), ("as many other rows", "tok_cache_id"),
    ("as many other rows, no state", "had other rows"), ("no start", "began from a checkpoint"),
    ("no start, no state", "began from old/best, and this command begins from scratch"),
    ("another start", "began from old/best, and this command begins from old/latest"),
])
def test_a_command_that_is_not_that_of_the_run_completes_no_record(tether, tmp_path, change, message):
    start = ("--warm-start-v2", tmp_path / "old" / "best")
    tether.before(range(700), "old")
    tether(range(700, 1700), "run", *start)
    tether(range(700), "old", "--record-split", 665)
    records = {path: path.read_bytes() for path in (tmp_path / "run").glob("*/row_split.npz")}
    if "no state" in change:
        (tmp_path / "run" / "latest" / "training_state.pt").unlink()
    if "start" in change:
        start = ("--warm-start-v2", tmp_path / "old" / "latest") if "another" in change else ()
    numbers = range(5000, 6000) if "as many" in change else range(700, 1700)
    with pytest.raises(ValueError, match=message):
        tether(numbers, "run", "--record-split", 949 if "number" in change else 950, *start)
    assert len(records) == 3 and all(path.read_bytes() == record for path, record in records.items())


def test_the_warning_names_the_commands_that_complete_the_record_of_a_start(tether, tmp_path):
    """The gap can be older than the run that made the start, and then more than one command is missing."""
    def run(numbers, out, start, *flags):
        return tether(numbers, out, "--warm-start-v2", tmp_path / start / "best", *flags)

    tether.before(range(700), "first")
    warning, = run(range(700, 1700), "second", "first").warnings
    assert "first/best has no row_split.npz. If this trainer made it, repeat its first command with --record-split" in warning
    tether(range(700), "first", "--record-split", 665)
    warning, = run(range(2700), "third", "second").warnings
    assert "of second/best can miss some, because first/best had no row_split.npz" in warning
    assert "repeat its first command with --record-split, then that of each run since" in warning
    run(range(700, 1700), "second", "first", "--record-split", 950)
    assert not run(range(2700), "third", "second").warnings


@pytest.mark.parametrize("flag, message", [
    ("--resume-from", "began from run/best, and this command begins from scratch. It replaced the checkpoint that"),
    ("--warm-start-v2", "began from a checkpoint, and this command does not name it"),
])
def test_a_run_from_its_own_checkpoint_says_why_its_record_keeps_a_gap(tether, tmp_path, flag, message):
    """It replaced the checkpoint that it began from, and nothing else names the rows of that one."""
    own = (flag, tmp_path / "run" / "best")
    tether.before(range(700), "run")
    tether(range(700), "run", *own)
    with pytest.raises(ValueError, match=message):
        tether(range(700), "run", "--record-split", 665)
    said = tether(range(700), "run", "--record-split", 665, *own).said
    assert "can be others, because run/best had no row_split.npz" in said
    warning, = tether(range(1400), "next", *own).warnings
    assert "the row_split.npz of run/best can miss some, because run/best had no row_split.npz" in warning


def test_a_record_with_the_wrong_start_can_be_written_again(tether, tmp_path):
    """That of an earlier run, which does not say itself where it began."""
    tether(range(5000, 5100), "start")
    tether.before(range(700), "old")
    latest, best = (("--warm-start-v2", tmp_path / "start" / name) for name in ("latest", "best"))
    (tmp_path / "start" / "latest" / "row_split.npz").unlink()
    assert "can be others, because start/latest had no" in tether(range(700), "old", "--record-split", 665, *latest).said
    with pytest.raises(ValueError, match="and this command begins from start/best. If this is the right command, delete .*npz"):
        tether(range(700), "old", "--record-split", 665, *best)
    for path in (tmp_path / "old").glob("*/row_split.npz"):
        path.unlink()
    assert "can be others" not in tether(range(700), "old", "--record-split", 665, *best).said


@pytest.mark.parametrize("flag", ["--warm-start-v2", "--resume-from"])
def test_a_start_without_weights_is_refused_before_the_teacher_loads(tether, tmp_path, flag):
    with pytest.raises(FileNotFoundError, match="typo/best has no model.safetensors"):
        tether(range(700), "run", flag, tmp_path / "typo" / "best")
    assert not tether.llm.call_count and not (tmp_path / "run").exists()


@pytest.mark.parametrize("left", ["its record", "nothing"])
def test_a_run_can_be_recorded_after_its_start_was_deleted(tether, tmp_path, left):
    start = tmp_path / "start" / "best"
    tether(range(5000, 5100), "start")
    tether.before(range(700), "run", "--warm-start-v2", start)
    if left == "nothing":
        shutil.rmtree(start)
    else:
        (start / "model.safetensors").unlink()
    said = tether(range(700), "run", "--record-split", 665, "--warm-start-v2", start).said
    assert said.count("wrote") == 3 and said.count("can be others, because start/best had no") == (3 if left == "nothing" else 0)


def test_the_records_of_two_runs_in_one_directory_are_completed_one_by_one(tether, tmp_path):
    """Both began from a checkpoint without a record, and the second one never beat its start."""
    runs = {"first": range(700), "second": range(1000, 1700)}
    for name, numbers in runs.items():
        start = tmp_path / name / "best"
        tether.before(range(9000, 9700), name)
        tether.scores = itertools.chain([9.0], itertools.repeat(1.0)) if name == "second" else tether.scores
        tether(numbers, "run", "--warm-start-v2", start)
        tether(range(9000, 9700), name, "--record-split", 665)
    record = lambda name: tether(runs[name], "run", "--record-split", 665, "--warm-start-v2", tmp_path / name / "best").said
    said = record("second")
    assert "run/best_raw is left out" in said and said.count("wrote") == 2 and "can be others" not in said
    said = record("first")
    assert "run/best_raw is left out" in said and "wrote" not in said
    for name in ("best", "latest"):  # as the message says
        (tmp_path / "run" / name).rename(tmp_path / name)
    said = record("first")
    assert "left out" not in said and said.count("wrote") == 1 and "can be others" not in said


@pytest.mark.parametrize("later", ["of today", "from before the change"])
@pytest.mark.parametrize("numbers", [range(1000, 1700), range(1000, 2000)], ids=["as many rows", "more rows"])
@pytest.mark.parametrize("begins", [2.5, 1.5], ids=["another score", "the same score"])
def test_the_best_raw_of_another_run_is_left_out(tether, tmp_path, later, numbers, begins):
    """A run that never beats its start writes no best_raw/, and that of an earlier run can be there."""
    start = ("--warm-start-v2", tmp_path / "old" / "best")
    tether.before(range(5000, 5700), "old")
    tether.scores = itertools.repeat(1.5)
    first = tether.before(range(700), "run")
    tether.scores = itertools.chain([begins], itertools.repeat(1.0))
    second = (tether if later == "of today" else tether.before)(numbers, "run", *start)
    tether(range(5000, 5700), "old", "--record-split", 665)
    said = tether(numbers, "run", "--record-split", len(second.trained), *start).said
    assert "run/best_raw is left out" in said and "can be others" not in said
    assert sorted(path.parent.name for path in (tmp_path / "run").glob("*/row_split.npz")) == ["best", "latest"]
    # What the message says: the command of the other run writes its rows once best/ and latest/ are out of the way.
    for name in ("best", "latest"):
        (tmp_path / "run" / name).rename(tmp_path / name)
    assert tether(range(700), "run", "--record-split", 665).said.count("wrote") == 1
    third = tether(range(1700), "third", "--warm-start-v2", tmp_path / "run" / "best_raw")
    assert not third.warnings and set(third.validated) >= set(first.validated) and not set(third.validated) & set(first.trained)


def test_a_best_raw_that_the_run_began_from_is_left_out_when_latest_is_gone(tether, tmp_path):
    """Nothing says then which run made it. The run never beat its start, or has replaced it."""
    tether.before(range(700), "run")
    tether.scores = itertools.chain([2.0], itertools.repeat(1.0))
    start = ("--warm-start-v2", tmp_path / "run" / "best_raw")
    second = tether.before(range(1000, 1700), "run", *start)
    shutil.rmtree(tmp_path / "run" / "latest")
    said = tether(range(1000, 1700), "run", "--record-split", len(second.trained), *start).said
    assert "run/best_raw is left out" in said
    assert [path.parent.name for path in (tmp_path / "run").glob("*/row_split.npz")] == ["best"]


def _records(directory):
    return sorted(path.parent.name for path in directory.glob("*/row_split.npz"))


@pytest.mark.parametrize("begins", [None, 2.0, 3.0], ids=["from scratch", "with a gain", "without a gain"])
def test_every_checkpoint_of_an_older_run_that_was_resumed_is_recorded(tether, tmp_path, begins):
    """latest/ has a record of the resumed part. best/ and best_raw/ are from before it."""
    first = ("--warm-start-v2", tmp_path / "old" / "best") if begins else ()
    tether.before(range(5000, 5700), "old")
    tether(range(5000, 5700), "old", "--record-split", 665)
    tether.scores = itertools.chain([begins or 2.5], itertools.repeat(2.5))
    tether.before(range(700), "run", *first, stop_after=30)
    _as_from_before_the_change(tmp_path / "run" / "latest")
    tether.scores = itertools.repeat(1.0)
    tether(range(700), "run", "--resume-from", tmp_path / "run" / "latest")
    said = tether(range(700), "run", "--record-split", 665, *first).said
    assert "left out" not in said and "can be others" not in said
    assert _records(tmp_path / "run") == ["best", *["best_raw"] * (begins != 3.0), "latest"]


@pytest.mark.parametrize("later", ["of today", "from before the change", "and one more that was stopped"])
@pytest.mark.parametrize("score", [1.6, 2.6], ids=["a lower score", "a higher score"])
def test_a_best_raw_of_another_run_is_known_without_a_training_state(tether, tmp_path, later, score):
    """Runs before 26 December had none. A run of today has a record in best/ and latest/."""
    tether.before(range(5000, 5700), "old")
    tether.scores = itertools.repeat(score)
    tether.before(range(700), "run")
    tether.scores = itertools.chain([2.5], itertools.repeat(1.0))
    start = ("--warm-start-v2", tmp_path / "old" / "best")
    second = (tether if later == "of today" else tether.before)(range(1000, 1700), "run", *start)
    (tmp_path / "run" / "latest" / "training_state.pt").unlink()
    if "stopped" in later:
        tether(range(700), "run", *start, stop_after=2)
    said = tether(range(1000, 1700), "run", "--record-split", len(second.trained), *start).said
    assert "run/best_raw is left out: an earlier run" in said and not (tmp_path / "run" / "best_raw" / "row_split.npz").exists()
    assert _records(tmp_path / "run") == ["best", "latest"]


@pytest.mark.parametrize("state", [True, False], ids=["", "no training state"])
@pytest.mark.parametrize("first_start", [(), ("--warm-start-v2", "other/best")], ids=["from scratch", "from a checkpoint"])
def test_the_best_of_a_run_that_was_stopped_is_left_out(tether, tmp_path, state, first_start):
    """A run from a checkpoint writes best/ before its first step, over that of the run before it."""
    first_start = [tmp_path / x if "/" in x else x for x in first_start]
    for name in ("old", "other"):
        tether.before(range(5000, 5700), name)
    first = tether.before(range(700), "run", *first_start)
    second = tether.before(range(1000, 1700), "run", "--warm-start-v2", tmp_path / "old" / "best", stop_after=2)
    assert second.batches
    if not state:
        (tmp_path / "run" / "latest" / "training_state.pt").unlink()
    record = lambda: tether(range(700), "run", "--record-split", len(first.trained), *first_start).said
    if not state and not first_start:
        with pytest.raises(ValueError, match="run/best is the start of a run.* move it away and repeat this command"):
            record()
    else:
        assert "run/best is left out: a later run that was stopped" in record() and "best" not in _records(tmp_path / "run")
    # What the messages say, for either run
    (tmp_path / "run" / "best").rename(tmp_path / "best")
    said = record()
    if not state:  # nothing else shows whether best_raw/ and latest/ are of one run
        assert "run/best_raw is left out: an earlier run" in said and "move latest/ away" in said
        (tmp_path / "run" / "latest").rename(tmp_path / "latest")
        record()
        (tmp_path / "latest").rename(tmp_path / "run" / "latest")
    assert _records(tmp_path / "run") == ["best_raw", "latest"]
    for name in ("best_raw", "latest"):
        (tmp_path / "run" / name).rename(tmp_path / name)
    (tmp_path / "best").rename(tmp_path / "run" / "best")
    said = tether(range(1000, 1700), "run", "--record-split", 665, "--warm-start-v2", tmp_path / "old" / "best").said
    assert "left out" not in said and said.count("wrote") == 1


def test_a_copy_with_another_name_is_left_out(tether, tmp_path):
    """It can be from an earlier run in the directory."""
    tether.before(range(700), "run")
    shutil.copytree(tmp_path / "run" / "best", tmp_path / "run" / "best_run1")
    second = tether.before(range(1000, 1700), "run")
    said = tether(range(1000, 1700), "run", "--record-split", len(second.trained)).said
    assert re.search("run/best_run1 is left out: the trainer writes only best, best_raw, latest", said)
    assert _records(tmp_path / "run") == ["best", "best_raw", "latest"]


@pytest.mark.parametrize("name", ["best", "latest"])
def test_a_start_that_another_run_replaced_is_not_taken_for_the_one_of_the_run(tether, tmp_path, name):
    """A run began from latest/ when that had no training state. The one in it now is of the later run."""
    start = tmp_path / "an old run" / name
    flag = "--warm-start-v2" if name == "best" else "--resume-from"
    tether.before(range(700), "an old run")
    (tmp_path / "an old run" / "latest" / "training_state.pt").unlink()
    run = tether.before(range(1000, 1700), "b", flag, start)
    tether(range(3000, 3700), "an old run")
    record = lambda: tether(range(1000, 1700), "b", "--record-split", len(run.trained), flag, start).said
    gap = lambda: str(np.load(tmp_path / "b" / "best" / "row_split.npz")["gap"])
    said = record()
    assert f"an old run/{name} is newer than " in said and f"an old run/{name} was written after it" in gap()
    # What it says for a copy of the right weights
    subprocess.run(shlex.split(re.search("touch -r .*", said)[0]), check=True)
    assert "newer" not in record() and not gap()


def test_a_record_does_not_name_the_account(monkeypatch, tmp_path):
    from myron.contracts.row_split import short_name

    monkeypatch.setenv("HOME", str(tmp_path))
    assert short_name(tmp_path / "Tether") == "Tether" and short_name(tmp_path / "runs" / "best") == "runs/best"


@pytest.mark.parametrize("gap", ["a start without a record", "an interrupted run from before the change"])
def test_an_interrupted_run_goes_on_with_the_record_completed_since(tether, tmp_path, gap):
    """The training state still has the one with the gap."""
    first, latest = (), tmp_path / "run" / "latest"
    old = tether.before(range(700), "old")
    if "start" in gap:
        first = ("--warm-start-v2", tmp_path / "old" / "best")
        tether(range(700, 1700), "run", *first, stop_after=30)
        tether(range(700), "old", "--record-split", 665)
    else:
        tether.before(range(700, 1700), "run", stop_after=30)
        _as_from_before_the_change(latest)
    tether(range(700, 1700), "run", "--record-split", 950, *first)
    for stop_after in (30, -1):  # a second time, too
        run = tether(range(700, 1700), "run", "--resume-from", latest, stop_after=stop_after)
        assert "Resumed exact training state" in run.said
    third = tether(range(2000), "third", "--warm-start-v2", latest)
    assert not third.warnings and set(run.validated) <= set(third.validated)
    assert not set(third.validated) & {*run.trained, *(old.trained if first else [])}


@pytest.mark.parametrize("recorded", [False, True])
def test_answers_to_one_prompt_do_not_stay_on_both_sides(tether, tmp_path, recorded):
    """The draw by position could validate on one answer to a prompt and train on another one."""
    numbers = [n for n in range(350) for _ in range(2)]
    old = tether.before(numbers, "old")
    assert set(old.validated) & set(old.trained)
    start = ("--warm-start-v2", tmp_path / "old" / "best")
    if recorded:  # it has trained on almost every prompt
        tether(numbers, "old", "--record-split", 665)
        numbers += range(350, 1050)
    second = tether(numbers, "second", *start)
    third = tether(numbers, "third", "--warm-start-v2", tmp_path / "second" / "best")
    assert set(third.validated) <= set(second.validated)
    for run in (second, third):
        assert len(run.validated) >= 35 and not set(run.validated) & set(run.trained)
    if recorded:
        assert not set(second.validated) & set(old.trained)
    else:
        assert second.validated == old.validated
        left_out = sum(n in set(second.validated) for n in old.trained)
        assert f"{left_out} rows are not trained on" in second.said and len(second.trained) == 665 - left_out


def test_an_interrupted_run_leaves_the_same_answers_out(tether, tmp_path):
    numbers, flags = [n for n in range(400) for _ in range(2)], ("--warm-start-v2", tmp_path / "old" / "best")
    tether.before(numbers, "old")
    whole = tether(numbers, "whole", *flags)
    part = tether(numbers, "part", *flags, stop_after=30)
    rest = tether(numbers, "part", "--resume-from", tmp_path / "part" / "latest")
    done = len(whole.batches) - len(rest.batches)
    assert 0 < done <= 30 and part.batches[:done] + rest.batches == whole.batches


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
    assert set(third.validated) >= set(whole.validated)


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
    """The split of runs before 2026-12-31: (training rows, validation rows)."""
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


def _batches_by_position(tether, numbers, size, val_size):
    """Numbers of the rows that such a run trained on, by batch, and of those it validated on."""
    rows = [(*tether.row(i, 4096, size(i)), "prose", 1) for i in numbers]
    train, val = _split_by_position(rows, val_size)
    plan = tether.plan(train, 0, batch_size=8, max_batch_tokens=0, dp_world_size=1, grad_accum=1)
    return [[tether.number(r) for r in batch] for batch in plan], [tether.number(r) for r in val]


def _as_from_before_the_change(latest, **state):
    saved = torch.load(latest / "training_state.pt", weights_only=False)
    saved["extra"].pop("row_split", None)
    saved.update(state)
    torch.save(saved, latest / "training_state.pt")
    (latest / "row_split.npz").unlink(missing_ok=True)


@pytest.mark.parametrize("answers", [1, 2])
@pytest.mark.parametrize("long", [0, 100])
def test_a_run_from_before_the_change_is_resumed_with_its_own_split(tether, tmp_path, long, answers):
    """More than once, and with the other answers to its validation prompts, which it trains on."""
    size, latest = lambda n: 3800 + n % 9 if n < long else None, tmp_path / "run" / "latest"
    numbers = [n for n in range(700 // answers) for _ in range(answers)]
    batches, val = _batches_by_position(tether, numbers, size, 360)
    assert bool(set(val) & {n for batch in batches for n in batch}) == (answers > 1)
    tether.before(numbers, "run", cap=4096, size=size)
    _as_from_before_the_change(latest, global_step=4, next_batch=4)
    (latest / "training_meta.json").write_text(json.dumps({"step": 4}))

    once = tether(numbers, "run", "--resume-from", latest, cap=4096, size=size, stop_after=10)
    again = tether(numbers, "run", "--resume-from", latest, cap=4096, size=size)  # from step 12 of the resumed run
    assert once.batches == batches[4:14] and again.batches == batches[12:]
    assert once.validated == again.validated == val
    assert "chosen by position" in once.said and "chosen by position" in again.said


@pytest.mark.parametrize("long", [0, 100])
def test_a_run_without_validation_trains_as_it_did_before(tether, long):
    size = lambda n: 3800 + n % 9 if n < long else None
    run = tether(range(700), "run", "--val-size", 0, cap=4096, size=size)
    assert (run.batches, run.validated) == _batches_by_position(tether, range(700), size, 0)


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


@pytest.mark.parametrize("flags, message", [
    (["--grad-accum-steps", 2], "cannot split a step"), (["--record-split", 95], "out has no checkpoint"),
])
def test_what_needs_no_corpus_is_refused_before_it_is_read(tether, capsys, flags, message):
    with pytest.raises((ValueError, FileNotFoundError), match=message):
        tether(range(100), "out", *flags)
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


@pytest.mark.parametrize("other", ["the same rows", "different rows"])
def test_ranks_train_on_the_same_split(tether, monkeypatch, other):
    nccl = mock.MagicMock()
    group = SimpleNamespace(store=mock.MagicMock(), all_gather_obj=lambda mine: [mine, 0 if "different" in other else mine])
    for name, stand_in in {
        "utils": SimpleNamespace(StatelessProcessGroup=SimpleNamespace(create=lambda **kw: group)),
        "device_communicators.pynccl": SimpleNamespace(PyNcclCommunicator=nccl),
    }.items():
        monkeypatch.setitem(sys.modules, f"vllm.distributed.{name}", stand_in)
    ranks = ("--dp-world-size", 2, "--dp-rank", 0, "--feedback-from-slot0")
    if "same" in other:
        assert tether(range(300), "out", *ranks).batches and nccl.called
    else:
        with pytest.raises(RuntimeError, match="hold out different rows"):
            tether(range(300), "out", *ranks)
        assert not tether.now.batches and not nccl.called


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
        """rows: a list, or a list for every shard."""
        shards = rows if rows and isinstance(rows[0], list) else [rows]
        for path in self.tmp.glob("shard*.jsonl"):
            path.unlink()
        for i, shard in enumerate(shards):
            (self.tmp / f"shard{i}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in shard))
        self.monkeypatch.setattr(sys, "argv", [
            "train", "--target", "t", "--init", str(self.tmp / init), "--data", str(self.tmp / "shard*.jsonl"),
            "--out", str(self.tmp / out), "--budget", "200", *map(str, flags)])
        self.now = []
        self.capsys.readouterr()
        self.mod.main()
        validated, trained = self.now or ([], [])
        said = self.capsys.readouterr().out
        return SimpleNamespace(validated=validated, trained=trained, said=said,
                               warnings=[line for line in said.splitlines() if "Warning" in line])

    def before(self, rows, out, n=160, seed=20261220, tau=1 + 0.5 + 0.5 * 0.4):
        """What a run before 2026-12-30 validated and trained on. It shuffled its rows and held out the first n."""
        from safetensors.torch import save_file

        rows = list(rows)
        random.Random(seed).shuffle(rows)
        (self.tmp / out).mkdir()
        log = [{"step": 0, "tau": 1.0, "alpha": [0.0, 0.0]}, {"step": 10, "loss": 1.0, "gn": 1.0},
               {"step": 20, "tau": tau, "alpha": [0.5, 0.4]}]
        (self.tmp / out / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in log))
        for name in ("best", "last"):
            (self.tmp / out / name).mkdir(parents=True)
            (self.tmp / out / name / "config.json").write_text("{}")
            save_file({"w": torch.ones(1)}, self.tmp / out / name / "model.safetensors")
        numbers = [r["prompt_ids"][2] - 1000 for r in rows]
        return SimpleNamespace(validated=numbers[:n], trained=numbers[n:])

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
    third = dflash2(dflash2.singles(range(1200)), f"second/{kept}", "third", "--eval-rows", 60)
    assert set(second.validated) <= set(third.validated) and not set(third.validated) & {*first.trained, *second.trained}
    # Its own 20 rows and a share of the 620 others that are new to it.
    assert len(third.validated) == 51 and len(third.trained) == 1149 and "51 held-out rows instead of 60" in third.said


def test_dflash2_gives_every_domain_its_share_of_the_held_out_rows(dflash2):
    """A domain that the start has seen in full has none to give, and is named."""
    domains = {"math": range(300), "code": range(300, 600), "prose": range(600, 700)}
    rows = lambda *names: [row for name in names for n in domains[name] for row in dflash2.rows(n, domain=name)]
    count = lambda run: collections.Counter(name for n in run.validated for name in domains if n in domains[name])
    whole = dflash2(rows("math", "code", "prose"), "old", "whole", "--eval-rows", 70)
    assert count(whole) == {"math": 30, "code": 30, "prose": 10}
    first = dflash2(rows("math", "code"), "old", "first", "--eval-rows", 60)
    second = dflash2(rows("math", "code", "prose"), "first/best", "second", "--eval-rows", 70)
    assert count(second) == {"math": 30, "code": 30, "prose": 10} and len(second.warnings) == 1  # about "old"
    assert set(first.validated) <= set(second.validated)
    dflash2(rows("math"), "old", "all", "--eval-rows", 0)
    third = dflash2(rows("math", "code"), "all/last", "third", "--eval-rows", 60)
    assert count(third) == {"code": 30}
    named, = (line for line in third.warnings if "math" in line)
    assert "code" not in named


def test_dflash2_takes_no_share_from_a_domain_of_one_conversation(dflash2):
    rows = dflash2.singles(range(400)) + [row for n in range(400, 440) for row in dflash2.rows(n, domain=f"single{n}")]
    run = dflash2(rows, "old", "out", "--eval-rows", 40)
    assert len(run.validated) == 40 and max(run.validated) < 400 and "instead of" not in run.said
    pairs = [row for n in range(20) for row in dflash2.rows(n, domain=f"d{n % 10}")]
    dflash2(dflash2.singles(range(500, 600)), "old", "others", "--eval-rows", 10)
    for init in ("old", "others/last"):  # one without a record, and one that has seen none of these rows
        run = dflash2(pairs, init, "few", "--eval-rows", 24)
        assert len(run.validated) == len({n % 10 for n in run.trained}) == 10
        assert "10 held-out rows instead of 24: every domain keeps a conversation to train on" in run.said


def test_dflash2_warns_about_a_start_without_a_record(dflash2, tmp_path):
    first = dflash2(dflash2.singles(range(100)), "old", "first", "--eval-rows", 10)
    second = dflash2(dflash2.singles(range(100)), "first/best", "second", "--eval-rows", 10)
    old = f"{tmp_path.name}/old"
    for run, reason in ((first, f"{old} has no row_split.npz"),
                        (second, f"the row_split.npz of first/best can miss some, because {old} had no row_split.npz")):
        assert run.trained and run.validated
        warning, = run.warnings
        assert reason in warning and "If this trainer made" in warning and "--record-split" in warning


def test_dflash2_records_the_split_of_an_earlier_run(dflash2, tmp_path):
    dflash2.before(dflash2.singles(range(2000)), "run")
    dflash2.monkeypatch.delattr(dflash2.mod, "Teacher")
    said = dflash2(dflash2.singles(range(2000)), "old", "run", "--record-split", 1840).said
    assert "trained on 1840 conversations, validated on 160" in said and "has the logs of" not in said
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == ["best", "last", "train.jsonl"]
    dflash2.monkeypatch.undo()


@pytest.mark.parametrize("left", ["the log", "a receipt", "a receipt of the first kind", "nothing"])
def test_dflash2_does_not_record_a_run_that_drew_its_rows_by_domain(dflash2, tmp_path, left):
    """It held out as many rows as a run before it, but others. Its scores have a tau that is a mean over blocks."""
    dflash2.before(dflash2.singles(range(2000)), "run", tau=1.75 if "first" not in left else 1.7)
    if left != "the log":
        score = (tmp_path / "run" / "train.jsonl").read_text().splitlines()[-1]
        (tmp_path / "run" / "train.jsonl").unlink()
        if left != "nothing":
            (tmp_path / "run" / "best" / "receipt.json").write_text(score)
    record = lambda: dflash2(dflash2.singles(range(2000)), "old", "run", "--record-split", 1840)
    if "first" in left:
        assert record().said.count("wrote") == 2
        return
    with pytest.raises(ValueError, match="no train.jsonl or receipt.json" if left == "nothing" else "30 or 31 December"):
        record()
    assert not list((tmp_path / "run").glob("*/row_split.npz"))


def test_dflash2_completes_the_record_of_a_later_run(dflash2, tmp_path):
    """It started from an earlier run that had no record then."""
    old = dflash2.before(dflash2.singles(range(2000)), "run")
    second = dflash2(dflash2.singles(range(3000, 4000)), "run/best", "second")
    dflash2(dflash2.singles(range(2000)), "old", "run", "--record-split", 1840)
    records = [tmp_path / "second" / name / "row_split.npz" for name in ("best", "last")]
    with_gap = [path.read_bytes() for path in records]
    for numbers, init, trained, message in [
        (range(3000, 4000), "run/best", 839, "840 training rows"), (range(3001, 4001), "run/best", 840, "other rows"),
        (range(3000, 4000), "old", 840, "began from run/best, and this command begins from .*/old"),
    ]:
        with pytest.raises(ValueError, match=message):
            dflash2(dflash2.singles(numbers), init, "second", "--record-split", trained)
        assert [path.read_bytes() for path in records] == with_gap
    said = dflash2(dflash2.singles(range(3000, 4000)), "run/best", "second", "--record-split", 840).said
    assert said.count("wrote") == 2 and said.count(f"can be others, because {tmp_path.name}/old had no row_split.npz") == 2
    third = dflash2(dflash2.singles(range(4000)), "second/last", "third")
    assert set(second.validated) <= set(third.validated) and not set(third.validated) & {*old.trained, *second.trained}


def test_dflash2_records_a_run_only_beside_its_own_weights(dflash2, tmp_path):
    """A run that does not beat its start writes no best/, and one from an earlier run can be there."""
    dflash2.before(dflash2.singles(range(2000)), "run")
    dflash2.monkeypatch.setattr(dflash2.mod, "evaluate", lambda *a: ([0.5], 1.0, 1.0))
    dflash2(dflash2.singles(range(3000, 4000)), "old", "run")
    said = dflash2(dflash2.singles(range(3000, 4000)), "old", "run", "--record-split", 840).said
    assert "run/best is left out" in said and said.count("wrote") == 1
    assert [path.parent.name for path in (tmp_path / "run").glob("*/row_split.npz")] == ["last"]


def _receipt(directory, **score):
    (directory / "receipt.json").write_text(json.dumps({"step": 20, "tau": 1.7, "alpha": [0.5, 0.4], "tau_base": 1.0, **score}))


def test_dflash2_writes_no_record_when_the_checkpoints_are_of_two_earlier_runs(dflash2, tmp_path):
    """The second one did not beat its start, so it wrote last/ alone."""
    dflash2.before(dflash2.singles(range(2000)), "run")
    _receipt(tmp_path / "run" / "best")
    with open(tmp_path / "run" / "train.jsonl", "a") as log:
        log.write('{"step": 0, "tau": 1.8, "alpha": [0.5, 0.6]}\n{"step": 20, "tau": 1.6, "alpha": [0.5, 0.2]}\n')
    commands = {"best": range(2000), "last": range(3000, 5000)}
    for numbers in commands.values():
        with pytest.raises(ValueError, match="run/best and .*run/last are of two runs.* Move the one"):
            dflash2(dflash2.singles(numbers), "old", "run", "--record-split", 1840)
    assert not list((tmp_path / "run").glob("*/row_split.npz"))
    for name, other in (("best", "last"), ("last", "best")):
        (tmp_path / "run" / other).rename(tmp_path / other)
        assert dflash2(dflash2.singles(commands[name]), "old", "run", "--record-split", 1840).said.count("wrote") == 1
        (tmp_path / other).rename(tmp_path / "run" / other)


SECOND_RUN = '{"step": 0, "tau": 1.0, "alpha": [0.0, 0.0]}\n{"step": 20, "tau": 1.6, "alpha": [0.5, 0.2]}\n'


def _written_in_this_order(*checkpoints):
    for minutes, checkpoint in enumerate(checkpoints):
        os.utime(checkpoint / "model.safetensors", (time.time() + 60 * minutes,) * 2)


def test_dflash2_knows_the_last_of_an_earlier_run_by_its_time(dflash2, tmp_path):
    """The second run had written best/ when it was stopped. It began at the same tau."""
    dflash2.before(dflash2.singles(range(2000)), "run")
    best, last = tmp_path / "run" / "best", tmp_path / "run" / "last"
    _receipt(best)
    with open(tmp_path / "run" / "train.jsonl", "a") as log:
        log.write(SECOND_RUN)
    _written_in_this_order(last, best)
    record = lambda: dflash2(dflash2.singles(range(2000)), "old", "run", "--record-split", 1840)
    with pytest.raises(ValueError, match="run/best and .*run/last are of two runs: last/ is older.* Move the one"):
        record()
    best.rename(tmp_path / "best")
    said = record().said
    assert said.count("wrote") == 1 and re.search("scores of 2 runs.* made .*run/last, delete the row_split.npz there", said)


@pytest.mark.parametrize("after", ["", '{"step": 0, "tau": 1.9, "alpha": [0.5, 0.6]}\n'], ids=["a copy", "a later start"])
def test_dflash2_records_a_single_run(dflash2, tmp_path, after):
    """"cp -r" can write last/ first. A run that ends before its first evaluation leaves a line in the log and no checkpoint."""
    dflash2.before(dflash2.singles(range(2000)), "run")
    _receipt(tmp_path / "run" / "best")
    with open(tmp_path / "run" / "train.jsonl", "a") as log:
        log.write(after)
    _written_in_this_order(tmp_path / "run" / "last", tmp_path / "run" / "best")
    said = dflash2(dflash2.singles(range(2000)), "old", "run", "--record-split", 1840).said
    assert said.count("wrote") == 2 and ("has the scores of 2 runs" in said) == bool(after)


def test_dflash2_says_when_only_the_last_run_in_its_log_is_of_today(dflash2, tmp_path):
    dflash2.before(dflash2.singles(range(2000)), "run")
    log = tmp_path / "run" / "train.jsonl"
    first, record = log.read_text(), lambda: dflash2(dflash2.singles(range(2000)), "old", "run", "--record-split", 1840)
    log.write_text(first + '{"step": 0, "tau": 1.0, "alpha": [0, 0]}\n{"step": 20, "tau": 1.9, "alpha": [0.5, 0.6]}\n')
    with pytest.raises(ValueError, match="30 or 31 December .*If only the last lines .* delete them"):
        record()
    log.write_text(first)
    assert record().said.count("wrote") == 2


def test_dflash2_says_what_to_do_about_the_lines_of_a_run_that_left_no_checkpoint(dflash2, tmp_path):
    """It was stopped after an evaluation in which it had not beaten its start."""
    dflash2.before(dflash2.singles(range(2000)), "run")
    _receipt(tmp_path / "run" / "best")
    log = tmp_path / "run" / "train.jsonl"
    first, record = log.read_text(), lambda: dflash2(dflash2.singles(range(2000)), "old", "run", "--record-split", 1840)
    log.write_text(first + '{"step": 0, "tau": 1.8, "alpha": [0.5, 0.6]}\n{"step": 20, "tau": 1.6, "alpha": [0.5, 0.2]}\n')
    with pytest.raises(ValueError, match="If the last run in train.jsonl was stopped before it wrote last/, delete its lines"):
        record()
    log.write_text(first)
    assert record().said.count("wrote") == 2


@pytest.mark.parametrize("first", ["of today", "from before the change"])
def test_dflash2_keeps_two_runs_with_a_gap_apart(dflash2, tmp_path, first):
    """Their start had no record then. The second run did not beat it, so best/ is that of the first."""
    data = {"best": dflash2.singles(range(2000)), "last": dflash2.singles(range(3000, 5000))}
    record = lambda name: dflash2(data[name], "old", "run", "--record-split", len(runs[name].trained)).said
    runs = {"best": (dflash2 if first == "of today" else dflash2.before)(data["best"], *["old"] * (first == "of today"), "run")}
    if first != "of today":
        record("best")
    with dflash2.monkeypatch.context() as no_gain:
        no_gain.setattr(dflash2.mod, "evaluate", lambda *a: ([0.5, 0.4], 1.75, 1.0))
        runs["last"] = dflash2(data["last"], "old", "run")
    dflash2.mod.RowSplit().save(tmp_path / "old")
    for name, other in (("best", "last"), ("last", "best")):
        if name == "best":
            with pytest.raises(ValueError, match="are of two runs: their row_split.npz files differ. Move the one"):
                record(name)
        (tmp_path / "run" / other).rename(tmp_path / other)
        said = record(name)
        assert said.count("wrote") == 1 and "can be others" not in said
        (tmp_path / other).rename(tmp_path / "run" / other)


def test_dflash2_says_when_no_log_tells_whether_the_checkpoints_are_of_one_run(dflash2, tmp_path):
    dflash2.before(dflash2.singles(range(2000)), "run")
    _receipt(tmp_path / "run" / "best")
    (tmp_path / "run" / "train.jsonl").unlink()
    said = dflash2(dflash2.singles(range(2000)), "old", "run", "--record-split", 1840).said
    assert re.search("train.jsonl has the scores of no run.* made .*run/best or .*run/last, delete", said) and said.count("wrote") == 2


def test_dflash2_leaves_out_a_copy_with_another_name(dflash2, tmp_path):
    dflash2.before(dflash2.singles(range(2000)), "run")
    (tmp_path / "run" / "best").rename(tmp_path / "run" / "best_run1")
    said = dflash2(dflash2.singles(range(2000)), "old", "run", "--record-split", 1840).said
    assert re.search("run/best_run1 is left out: the trainer writes only best, last", said) and said.count("wrote") == 1


def test_dflash2_does_not_use_the_record_of_a_start_that_is_newer_than_the_run(dflash2, tmp_path):
    dflash2.before(dflash2.singles(range(2000)), "run")
    dflash2.mod.RowSplit().save(tmp_path / "old")
    os.utime(tmp_path / "old" / "model.safetensors", (time.time() + 60,) * 2)
    said = dflash2(dflash2.singles(range(2000)), "old", "run", "--record-split", 1840).said
    assert "old is newer than " in said and said.count("old was written after it") == 2


def test_dflash2_does_not_compare_a_start_with_the_checkpoint_of_another_run(dflash2, tmp_path):
    """The best/ of an earlier run is older than the start of the one that is recorded."""
    dflash2.before(dflash2.singles(range(2000)), "run")
    first = dflash2(dflash2.singles(range(3000, 4000)), "old", "first")
    with dflash2.monkeypatch.context() as no_gain:
        no_gain.setattr(dflash2.mod, "evaluate", lambda *a: ([0.5, 0.4], 1.75, 1.0))
        run = dflash2(dflash2.singles(range(5000, 6000)), "first/best", "run")
    _written_in_this_order(*(tmp_path / name for name in ("run/best", "first/best", "first/last", "run/last")))
    dflash2.mod.RowSplit().save(tmp_path / "old")
    dflash2(dflash2.singles(range(3000, 4000)), "old", "first", "--record-split", len(first.trained))
    said = dflash2(dflash2.singles(range(5000, 6000)), "first/best", "run", "--record-split", len(run.trained)).said
    assert "run/best is left out" in said and "is newer than" not in said
    assert "run/last/row_split.npz" in said and "can be others" not in said


@pytest.mark.parametrize("numbers", [range(3000), range(2000)], ids=["more data", "the same data"])
def test_dflash2_says_how_to_record_a_start_that_was_not_beaten(dflash2, tmp_path, numbers):
    """A run from the best/ in its own --out replaces that only when it gains."""
    first = dflash2.before(dflash2.singles(range(2000)), "run")
    _receipt(tmp_path / "run" / "best")
    with dflash2.monkeypatch.context() as no_gain:
        no_gain.setattr(dflash2.mod, "evaluate", lambda *a: ([0.5, 0.4], 1.75, 1.0))
        second = dflash2(dflash2.singles(numbers), "run/best", "run")
    record = lambda: dflash2(dflash2.singles(range(2000)), "old", "run", "--record-split", 1840)
    with pytest.raises(ValueError, match="run/last ") as refused:
        record()
    assert "replaced" not in str(refused.value)
    assert re.search("run/best is left out.* move .*run/last away", dflash2.capsys.readouterr().out)
    (tmp_path / "run" / "last").rename(tmp_path / "last")
    assert record().said.count("wrote") == 1
    (tmp_path / "last").rename(tmp_path / "run" / "last")
    said = dflash2(dflash2.singles(numbers), "run/best", "run", "--record-split", len(second.trained)).said
    assert said.count("wrote") == 1 and f"because {tmp_path.name}/old had no row_split.npz" in said  # and not run/best
    third = dflash2(dflash2.singles(range(4000)), "run/last", "third")
    assert not set(third.validated) & {*first.trained, *second.trained}


@pytest.mark.parametrize("left", ["its record", "nothing"])
def test_dflash2_records_a_run_after_its_start_was_deleted(dflash2, tmp_path, left):
    first = dflash2(dflash2.singles(range(3000, 4000)), "old", "first")
    dflash2.before(dflash2.singles(range(2000)), "run")
    for name in ["model.safetensors", "config.json"] + ["row_split.npz"] * (left == "nothing"):
        (tmp_path / "first" / "last" / name).unlink()
    dflash2.monkeypatch.setattr(dflash2.mod.D2Config, "from_json", mock.Mock(side_effect=FileNotFoundError))
    said = dflash2(dflash2.singles(range(2000)), "first/last", "run", "--record-split", 1840).said
    reason = "first/last" if left == "nothing" else f"{tmp_path.name}/old"
    assert first.trained and said.count("wrote") == 2 == said.count(f"can be others, because {reason} had no row_split.npz")


def test_dflash2_goes_on_from_an_earlier_run_that_was_recorded(dflash2, tmp_path):
    old = dflash2.before(dflash2.singles(range(2000)), "run")
    dflash2(dflash2.singles(range(2000)), "old", "run", "--record-split", 1840)
    record = (tmp_path / "run" / "best" / "row_split.npz").read_bytes()
    second = dflash2(dflash2.singles(range(3000)), "run/best", "second")
    assert set(old.validated) <= set(second.validated) and not set(second.validated) & set(old.trained)
    with pytest.raises(ValueError, match="run/best had other rows"):
        dflash2(dflash2.singles(range(2000)), "old", "run", "--record-split", 1840, "--seed", 5)
    assert (tmp_path / "run" / "best" / "row_split.npz").read_bytes() == record
    with pytest.raises(FileNotFoundError, match="nothing-here"):
        dflash2(dflash2.singles(range(2000)), "old", "nothing-here", "--record-split", 1840)
    assert not (tmp_path / "nothing-here").exists() and "data" not in dflash2.capsys.readouterr().out


def _rows_of_every_length(dflash2, cut, long):
    """2,000 rows, of which `cut` stopped at the regen cap and `long` do not fit in 64 tokens."""
    rows = dflash2.singles(range(2000))
    for row in rows[100:100 + cut]:
        row["finish"] = "length"
    for row in rows[1000:1000 + long]:
        row["response_ids"] = [9] * 100
    return rows


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("made", ["on 21 December", "on 27 December"])
def test_dflash2_records_the_rows_that_the_loader_of_that_day_kept(dflash2, tmp_path, made, keep):
    """Until 26 December the loader left out rows over --max-len and kept those that stopped at the regen cap."""
    rows = _rows_of_every_length(dflash2, cut=100, long=200)
    if made == "on 21 December":
        kept = [r for r in rows if len(r["response_ids"]) < 100]
    else:
        kept = [r for r in rows if keep or r["finish"] == "stop"]
    old = dflash2.before(kept, "run")
    flags = ["--max-len", 64, *(["--keep-length-cut"] if keep else [])]
    dflash2(rows, "old", "run", "--record-split", len(kept) - 160, *flags)
    digests = {r["prompt_ids"][2] - 1000: dflash2.mod.conversation(r["prompt_ids"]) for r in rows}
    for name in ("best", "last"):
        with np.load(tmp_path / "run" / name / "row_split.npz") as record:
            assert set(record["trained"].tolist()) == {digests[n] for n in old.trained}
            assert set(record["validation"].tolist()) == {digests[n] for n in old.validated}


def test_dflash2_a_record_with_the_wrong_start_can_be_written_again(dflash2, tmp_path):
    dflash2.before(dflash2.singles(range(2000)), "run")
    record = lambda init: dflash2(dflash2.singles(range(2000)), init, "run", "--record-split", 1840).said
    assert "began from start/typo" in record("start/typo")
    with pytest.raises(ValueError, match="began from start/typo, .*If this is the right command, delete .*npz"):
        record("old")
    for path in (tmp_path / "run").glob("*/row_split.npz"):
        path.unlink()
    assert "typo" not in record("old")


def test_dflash2_completes_the_record_of_an_earlier_run(dflash2, tmp_path):
    """Its start was recorded after it. Such a run drew rows, so it can have trained on one call of a session that it held
    out another call of."""
    rows = [*_sessions(dflash2, range(200)), *(r for r in _rows_of_every_length(dflash2, 100, 200) if len(r["response_ids"]) < 100)]
    dflash2.before(rows, "run")
    record = lambda: dflash2(rows, "old", "run", "--record-split", len(rows) - 160, "--max-len", 64).said
    assert record().count("can be others, because") == 2
    old = [(tmp_path / "run" / name / "row_split.npz").read_bytes() for name in ("best", "last")]
    dflash2.mod.RowSplit().save(tmp_path / "old")
    said = record()
    assert said.count("wrote") == 2 and "can be others" not in said
    for name, before in zip(("best", "last"), old, strict=True):
        was, now = (dflash2.mod.RowSplit.from_bytes(raw) for raw in (before, (tmp_path / "run" / name / "row_split.npz").read_bytes()))
        assert set(was.trained) == set(now.trained) and set(was.validation) == set(now.validation)
        assert set(was.trained) & set(was.validation)


@pytest.mark.parametrize("cut, long, trained, message", [
    (100, 200, 1739, "1740.*1640"),  # neither loader keeps that many
    (150, 150, 1690, "both"),  # both do, but not the same rows
])
def test_dflash2_refuses_to_record_a_run_that_had_other_rows(dflash2, tmp_path, cut, long, trained, message):
    rows = _rows_of_every_length(dflash2, cut, long)
    dflash2.before(rows, "run")
    with pytest.raises(ValueError, match=message):
        dflash2(rows, "old", "run", "--record-split", trained, "--max-len", 64)
    assert not list((tmp_path / "run").glob("*/row_split.npz"))


def _sessions(dflash2, numbers, side_call=None):
    """Agent sessions s0000, s0001 and so on, as every agent run numbers its own: five calls each, and one more with a
    prompt that all sessions share. In every other session that one comes first."""
    for i, n in enumerate(numbers):
        side = list(dflash2.rows(side_call, 1, "agent", f"s{i:04d}")) if side_call else []
        yield from side * (i % 2)
        yield from dflash2.rows(n, 5, "agent", f"s{i:04d}")
        yield from side * (1 - i % 2)


@pytest.mark.parametrize("side_call", [None, 999])
@pytest.mark.parametrize("held", [0, 20])
def test_dflash2_does_not_take_a_new_session_for_an_old_one_with_the_same_tag(dflash2, held, side_call):
    old, new = (list(_sessions(dflash2, numbers, side_call)) for numbers in (range(40), range(40, 80)))
    first = dflash2(old, "old", "first", "--eval-rows", held)
    second = dflash2([old, new], "first/last", "second", "--eval-rows", 40)
    main = lambda numbers: {n for n in numbers if n != side_call}
    assert set(first.validated) <= set(second.validated)
    assert any(n >= 40 for n in main(second.validated)) and not main(second.validated) & main(first.trained)
    for run in (first, second):
        assert not main(run.validated) & main(run.trained)
    if held:
        same = dflash2(old, "first/last", "same", "--eval-rows", held)
        assert same.validated == first.validated and not same.warnings[1:]


def test_dflash2_knows_a_session_whose_main_conversation_no_longer_fits(dflash2):
    """A session with a sub-agent. With a smaller --max-len only the calls of the sub-agent are left."""
    rows = [r for i in range(20) for r in [*dflash2.rows(i, 9, "agent", f"s{i:04d}"), *dflash2.rows(100 + i, 2, "agent", f"s{i:04d}")]]
    for r in rows:
        if r["prompt_ids"][2] < 1100:
            r["prompt_ids"] = [*r["prompt_ids"][:-2], *[7] * 100, *r["prompt_ids"][-2:]]
    first = dflash2(rows, "old", "first", "--eval-rows", 20)
    second = dflash2(rows, "first/best", "second", "--eval-rows", 4, "--max-len", 64)
    assert min(second.validated) >= 100 and not set(second.validated) & set(first.trained)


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
