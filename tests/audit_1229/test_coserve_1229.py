"""Audit 2026-12-29: co-serve bench, DFlash2 regeneration and training, fleet chainer.

Every test runs Myron's own code on CPU and states the correct behaviour. Only the GPU model, vLLM and the
process boundary are replaced.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import random
import runpy
import signal
import subprocess
import sys
import threading
import time
import traceback
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import myron
from myron.adapters.lora import LoRALinear
from myron.protocol import RunConfig, StageReceipt

TOOLS = Path(myron.__file__).resolve().parents[1] / "tools" / "dflash2"


# ---------------------------------------------------------------------------
# Co-serve bench: the real bench.run, Trainer, CLI and training loop. The trainer runs on a thread, the model is
# tiny, and "vllm bench serve" is a stand-in that keeps the server busy for a known time.
# ---------------------------------------------------------------------------


class _Tok:
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) % 128 for c in text]}


class _Trunk(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(128, 16)
        self.q_proj = nn.Linear(16, 16, bias=False)

    def forward(self, input_ids):
        return SimpleNamespace(last_hidden_state=self.q_proj(self.emb(input_ids)))


class _LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Trunk()
        self.lm_head = nn.Linear(16, 128, bias=False)
        self.requires_grad_(False)

    def gradient_checkpointing_enable(self, **kw):
        pass


class _CpuTorch:
    """coserve/train.py runs on "cuda"; this sends only that to the CPU."""

    cuda = SimpleNamespace(reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 0)

    def __getattr__(self, name):
        return getattr(torch, name)

    def tensor(self, data, device=None):
        return torch.tensor(data)


class _TrainerProc:
    """Popen for the trainer: the real "myron coserve train" on a thread. terminate() ends it as a signal would."""

    def __init__(self, rig, cmd):
        self.rig, self.argv, self.returncode = rig, cmd[4:], None
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.terminated = False
        self.thread.start()

    def _run(self):
        from myron.coserve import cli

        time.sleep(self.rig.boot)
        try:
            cli.main(self.argv)
            self.returncode = 0
        except SystemExit:
            self.returncode = -signal.SIGTERM
        except Exception:
            traceback.print_exc()
            self.returncode = 1

    def poll(self):
        return None if self.thread.is_alive() else self.returncode

    def wait(self, timeout=None):
        self.thread.join(timeout)
        if self.thread.is_alive():
            raise subprocess.TimeoutExpired(self.argv, timeout)
        return self.returncode

    def terminate(self):
        self.thread.terminated = True

    kill = terminate


def _spin(seconds):
    """A short time.sleep can last ten times as long under nice."""
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


class _Rig:
    """One fake GPU host. Times are in seconds; a micro-step is 16 tokens."""

    fast, slow = 0.005, 0.04  # a micro-step alone, and while the server has the GPU
    boot, startup, load, teardown = 0.0, 0.3, 0.6, 0.1

    def __init__(self, tmp_path):
        self.tmp, self.out = tmp_path, tmp_path / "out"
        self.busy, self.load_fails = False, False
        self.micro, self.windows, self.trainers, self.servers = [], [], [], []
        text = "".join(json.dumps({"text": f"the quick brown fox {i} " * 8}) + "\n" for i in range(20))
        for name in ("train.jsonl", "heldout.jsonl"):
            (tmp_path / name).write_text(text)
        rig = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                n = 4.0 if rig.busy else 0.0
                self._reply(f"vllm:num_requests_running {n}\nvllm:num_requests_waiting 0.0\n".encode())

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self._reply(b"{}")

            def _reply(self, body):
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass

        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def popen(self, cmd, **kw):
        if cmd[1] == "serve":
            self.servers.append(cmd)
            return SimpleNamespace(pid=None)
        self.trainers.append(_TrainerProc(self, cmd))
        return self.trainers[-1]

    def run(self, cmd, **kw):
        from myron.coserve import cli

        if cmd[0] == "nvidia-smi":
            raise OSError
        if cmd[1:3] == ["bench", "serve"]:
            return self._load(cmd)
        if cmd[4] == "verify":
            return SimpleNamespace(returncode=0, stdout=json.dumps({"exact": True}), stderr="")
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                cli.main(cmd[4:])
        except Exception:
            return SimpleNamespace(returncode=1, stdout=buf.getvalue(), stderr=traceback.format_exc())
        return SimpleNamespace(returncode=0, stdout=buf.getvalue(), stderr="")

    def _load(self, cmd):
        """As vLLM 0.35's bench: imports and sampling, then the traffic, then the report."""
        time.sleep(self.startup)
        start = time.perf_counter()
        self.busy = True
        time.sleep(self.load)
        self.busy = False
        end = time.perf_counter()
        time.sleep(self.teardown)
        self.windows.append((start, end))
        if self.load_fails:
            return SimpleNamespace(returncode=1, stdout="", stderr="synthetic failure")
        raw = {"completed": 2, "duration": end - start, "median_tpot_ms": 5.0}
        if "--save-detailed" in cmd:
            raw["start_times"] = [start + 0.001, start]
        path = Path(cmd[cmd.index("--result-dir") + 1]) / cmd[cmd.index("--result-filename") + 1]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(raw))
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    def bench(self, *extra):
        """Run "myron coserve bench" and return run.json."""
        from myron.coserve import cli

        cli.main(["bench", "--base", "base", "--vllm-python", "/nonexistent/python", "--out", str(self.out),
                  "--train", str(self.tmp / "train.jsonl"), "--heldout", str(self.tmp / "heldout.jsonl"),
                  "--port", str(self.http.server_address[1]), "--shapes", "chat-c1", "--swap-shape", "chat-c1",
                  "--seq", "16", "--accum", "2", "--train-only-s", "0.3", *extra])
        return json.loads((self.out / "run.json").read_text())

    def finished_in(self, window):
        """Tokens of the micro-steps that ended inside the window, from the model's side."""
        return sum(n for t, n in self.micro if window[0] <= t <= window[1])


@pytest.fixture
def rig(tmp_path, monkeypatch):
    import transformers

    from myron.coserve import bench
    from myron.coserve import train as tr

    rig = _Rig(tmp_path)
    real_loss = tr.lm_loss

    def lm_loss(model, ids, chunk=256):
        if getattr(threading.current_thread(), "terminated", False):
            raise SystemExit
        loss = real_loss(model, ids, chunk)
        if torch.is_grad_enabled():
            _spin(rig.slow if rig.busy else rig.fast)
            rig.micro.append((time.perf_counter(), ids[:, 1:].numel()))
        return loss

    def inject(model, targets, rank, alpha):
        model.model.q_proj = LoRALinear(model.model.q_proj, rank=rank, alpha=alpha)
        return 1

    # The real module needs triton and CUDA kernels; the bench and the trainer take these two names from it.
    base = types.ModuleType("myron.coserve.base")
    base.load_base = lambda path, device="cuda": (_LM(), dict(bits=4, group=128, quantized_linears=1))
    base.inject = inject
    monkeypatch.setitem(sys.modules, "myron.coserve.base", base)
    monkeypatch.setattr(tr, "torch", _CpuTorch())
    monkeypatch.setattr(tr, "lm_loss", lm_loss)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tok())
    monkeypatch.setattr(bench, "subprocess", SimpleNamespace(
        Popen=rig.popen, run=rig.run, STDOUT=subprocess.STDOUT, TimeoutExpired=subprocess.TimeoutExpired))
    monkeypatch.setattr(bench, "time", SimpleNamespace(time=time.time, sleep=lambda s: time.sleep(0.01)))
    monkeypatch.setattr(bench.Server, "wait", lambda self, timeout=0: 0.0)
    monkeypatch.setattr(bench.Server, "stop", lambda self: None)
    yield rig
    for proc in rig.trainers:
        proc.terminate()
    rig.http.shutdown()
    rig.http.server_close()
    for proc in rig.trainers:
        proc.thread.join(10)


def test_training_rate_under_load_counts_only_the_load_window(rig):
    rec = rig.bench("--modes", "greedy,idle", "--swap-every", "0")
    greedy, idle = (rec["phases"][f"chat-c1/{m}"]["training"] for m in ("greedy", "idle"))
    alone = rec["phases"]["train-only"]

    window = rig.windows[0]
    seconds = window[1] - window[0]
    want = rig.finished_in(window) / seconds
    edge = 2 * 16 / seconds  # the micro-steps that straddle the window's two edges
    assert greedy["tokens_per_s_under_load"] == pytest.approx(want, abs=edge), greedy
    # The server was busy for the whole load, so an idle-only trainer did next to nothing in it.
    assert idle["tokens_per_s_under_load"] <= edge, idle
    for training in (greedy, idle):
        share = training["tokens_per_s_under_load"] / alone["tokens_per_s_lifetime"]
        assert training["share_of_train_only"] == pytest.approx(share)
        # The rate over the trainer's whole life is another number and must not pass for the one under load.
        assert "tokens_per_s" not in training
        assert training["tokens_per_s_lifetime"] > training["tokens_per_s_under_load"]


def test_every_phase_pays_its_own_prefill(rig):
    """The phases send the same prompts (one seed), so a prefix cache would serve all but the first from memory."""
    rig.bench("--modes", "none", "--swap-every", "0", "--no-lora-reference")
    assert len(rig.servers) == 2
    assert all("--no-enable-prefix-caching" in cmd for cmd in rig.servers), rig.servers


@pytest.mark.parametrize("stale", [("READY", "STOP"), ("READY",)], ids=["finished", "failed-before-finish"])
def test_rerun_into_a_used_directory_trains_during_the_load(rig, stale):
    phase = rig.out / "phases" / "chat-c1" / "greedy"
    phase.mkdir(parents=True)
    for name in stale:
        (phase / name).write_text("left by an earlier run")
    rig.boot = rig.startup + rig.load + 0.2  # the new trainer is still loading when a bench that does not wait is over
    rec = rig.bench("--modes", "greedy", "--swap-every", "0")
    assert rec["phases"]["chat-c1/greedy"]["training"]["steps"] > 0, rec["phases"]["chat-c1/greedy"]
    assert rig.finished_in(rig.windows[0]) > 0, "the load ran with no trainer beside it"


def test_rerun_at_another_rank_serves_an_adapter_of_that_rank(rig):
    config = rig.out / "adapters" / "v0" / "adapter_config.json"
    rig.bench("--modes", "none", "--swap-every", "0", "--rank", "4")
    assert json.loads(config.read_text())["r"] == 4
    rig.bench("--modes", "none", "--swap-every", "0", "--rank", "8")
    assert json.loads(config.read_text())["r"] == 8


def test_a_failed_load_stops_the_trainer(rig):
    rig.load_fails = True
    with pytest.raises(RuntimeError, match="vllm bench failed"):
        rig.bench("--modes", "greedy", "--swap-every", "0")
    greedy = rig.trainers[-1]
    assert greedy.poll() is not None, "a greedy trainer has no end of its own and is still using the GPU"


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGHUP], ids=["SIGTERM", "SIGHUP"])
def test_a_signal_to_the_bench_stops_the_server(tmp_path, signum):
    """The server has a session of its own, so only the bench's cleanup can end it."""
    vllm = tmp_path / "bin" / "vllm"
    vllm.parent.mkdir()
    vllm.write_text(f"#!/bin/sh\necho $$ > {tmp_path}/pid.tmp\nmv {tmp_path}/pid.tmp {tmp_path}/pid\nexec sleep 120\n")
    vllm.chmod(0o755)
    child = f"""
import json, subprocess, types
from myron.coserve import bench
ok = types.SimpleNamespace(returncode=0, stdout=json.dumps(dict(exact=True)), stderr="")
bench.subprocess = types.SimpleNamespace(**{{**vars(subprocess), "run": lambda cmd, **kw: ok}})
bench.run(types.SimpleNamespace(
    base="b", vllm_python={str(vllm.parent / "python")!r}, train="t", heldout="h", out={str(tmp_path / "out")!r},
    port=1, gpu_mem=0.5, shapes="chat-c1", modes="none", train_only_s=1.0, swap_every=0, swap_shape="swap-c4",
    no_lora_reference=False, seq=16, batch=1, accum=1, rank=4, lr=1e-4))
"""
    proc = subprocess.Popen([sys.executable, "-c", child], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pid = None
    try:
        deadline = time.time() + 90
        while not (tmp_path / "pid").exists():
            assert proc.poll() is None and time.time() < deadline, "the bench never started its server"
            time.sleep(0.1)
        pid = int((tmp_path / "pid").read_text())
        time.sleep(0.5)
        proc.send_signal(signum)
        assert proc.wait(60) != 0
        time.sleep(0.5)
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
    finally:
        proc.kill()
        with contextlib.suppress(ProcessLookupError, TypeError):
            os.kill(pid, signal.SIGKILL)


# ---------------------------------------------------------------------------
# Co-serve parity: the trainer side must apply the adapter exactly as it was trained.
# ---------------------------------------------------------------------------


def test_bench_reaches_parity_at_a_rank_other_than_the_default(rig, monkeypatch):
    from myron.coserve import parity

    seen = []
    monkeypatch.setattr(parity, "parity", lambda model, *a, **k: seen.append(model.model.q_proj) or {"ran": True})
    rec = rig.bench("--modes", "none", "--swap-every", "1", "--rank", "8", "--no-lora-reference")
    assert rec["parity"] == {"ran": True}
    assert seen[0].rank == 8 and "chat-c1/no-lora-server" in rec["phases"]


@pytest.fixture
def packed_base(monkeypatch):
    """The real myron.coserve.base. Its kernels import triton, which is CUDA-only; no kernel runs here."""
    names = ("triton", "triton.language", "myron.coserve.base", "myron.quant.affine.kernels",
             "myron.quant.affine.weights")
    before = {n: sys.modules[n] for n in names if n in sys.modules}
    stubbed = importlib.util.find_spec("triton") is None
    if stubbed:
        for n in names:
            sys.modules.pop(n, None)
        lang = types.ModuleType("triton.language")
        lang.__getattr__ = lambda name: None
        tri = types.ModuleType("triton")
        tri.jit, tri.language = lambda f=None, **k: f if f is not None else (lambda g: g), lang
        sys.modules.update({"triton": tri, "triton.language": lang})
    import myron.coserve.base as base

    if stubbed:  # torch probes for the real package later
        del sys.modules["triton"], sys.modules["triton.language"]

    class Trunk(nn.Module):
        def __init__(self):
            super().__init__()
            codes, grid = torch.zeros((16, 64), dtype=torch.uint8), torch.ones((16, 4, 2), dtype=torch.float16)
            self.q_proj = base.PackedLinear(codes, grid, 8, 16)
            self.o_proj = base.PackedLinear(codes.clone(), grid.clone(), 8, 16)

    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Trunk()
            self.lm_head = nn.Linear(16, 32, bias=False)

    monkeypatch.setattr(base, "load_base", lambda path, device="cuda": (LM(), {}))
    yield base
    if stubbed:
        for n in names:
            sys.modules.pop(n, None)
        sys.modules.update(before)


@pytest.mark.parametrize("rank,alpha", [(16, 32.0), (32, 32.0), (16, 16.0), (1, 32.0)])
def test_parity_applies_the_adapter_as_trained(packed_base, tmp_path, monkeypatch, rank, alpha):
    import transformers

    from myron.coserve import cli, parity
    from myron.hf import save_peft_pretrained

    trained, _ = packed_base.load_base("b")
    packed_base.inject(trained, ["q_proj", "o_proj"], rank, alpha)
    torch.manual_seed(0)
    for m in trained.modules():
        if isinstance(m, LoRALinear):
            nn.init.normal_(m.lora_b)
    save_peft_pretrained(trained, tmp_path / "adapter", base_model_name_or_path="base")
    (tmp_path / "held.jsonl").write_text(json.dumps({"text": "a" * 2000}) + "\n")

    seen = []
    monkeypatch.setattr(parity, "parity", lambda model, *a, **k: seen.append(model) or {})
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: _Tok())
    cli.main(["parity", "b", str(tmp_path / "adapter"), "--heldout", str(tmp_path / "held.jsonl")])
    for name in ("q_proj", "o_proj"):
        want = trained.model.get_submodule(name).delta_weight()
        got = seen[0].model.get_submodule(name).delta_weight()
        assert torch.allclose(got, want), f"{name}: applied {got.norm() / want.norm():.3f}x the trained delta"


# ---------------------------------------------------------------------------
# DFlash2 trainer
# ---------------------------------------------------------------------------


@pytest.fixture
def d2(monkeypatch):
    """myron.dflash2.train with "cuda" sent to the CPU."""
    from myron.dflash2 import train

    autocast, zeros = torch.autocast, torch.zeros
    monkeypatch.setattr(torch, "autocast", lambda device, **kw: autocast("cpu", **kw))
    monkeypatch.setattr(torch, "zeros", lambda *a, device=None, **kw: zeros(*a, **kw))
    return train


@pytest.mark.parametrize("thinking", [True, False], ids=["thinking", "non-thinking"])
@pytest.mark.parametrize("teacher_rows", ["full-logits", "top-k"])
def test_teacher_target_is_the_sampler_that_serves_the_row(d2, monkeypatch, thinking, teacher_rows):
    """The provider's non-thinking sampler subtracts a presence penalty of 1.5 from every token the response already
    holds, before temperature 0.7, top_k 20 and top_p 0.8 (vLLM apply_penalties, memra Q4eSampler.filtered_with)."""
    from myron.dflash2.model import D2Config, DFlash2

    vocab, hidden, p0 = 50, 64, 4
    cfg = D2Config(hidden=hidden, layers=1, heads=4, kv_heads=2, head_dim=16, inter=96, vocab=vocab, rank=8, top_k=4,
                   conv_group=16, window=64, mask_token=vocab - 1)
    torch.manual_seed(0)
    rng = random.Random(0)
    ids = [rng.randrange(12) for _ in range(p0 + 24)]  # few distinct tokens, so the response repeats itself
    logits = torch.randint(-8, 9, (len(ids), vocab)) * 0.25  # exact in BF16
    teacher = SimpleNamespace(embed=torch.randn(vocab, hidden), head=torch.eye(vocab, hidden))
    if teacher_rows == "top-k":
        top = (logits - 1e-4 * torch.arange(vocab)).topk(32, -1)  # ties broken by id, as a sorted list
        final = (top.indices, logits.gather(-1, top.indices))
    else:
        final = F.pad(logits, (0, hidden - vocab))

    targets, real = [], d2.slot_terms

    def spy(model, head, h, prev, t_ids, t_p, *a):
        targets.append(torch.zeros(len(t_ids), vocab).scatter_add(1, t_ids, t_p.float()))
        return real(model, head, h, prev, t_ids, t_p, *a)

    monkeypatch.setattr(d2, "slot_terms", spy)
    taps = torch.randn(len(ids), len(cfg.taps) * hidden)
    d2.seq_loss(DFlash2(cfg), cfg, teacher, taps, final, ids, p0, thinking, 10**6, 7.0, rng, 1.0, 0.9, False)
    got = torch.cat(targets).reshape(-1, cfg.block - 1, vocab)

    temp, top_p, presence = (1.0, 0.95, 0.0) if thinking else (0.7, 0.8, 1.5)
    checked = 0
    for a, anchor in enumerate(range(p0 - 1, len(ids) - 1)):
        for slot in range(1, cfg.block):
            t = anchor + slot
            if t >= len(ids):
                continue
            z = logits[t - 1].clone()
            z[sorted(set(ids[p0:t]))] -= presence
            p = (z / temp).softmax(-1)
            # The k-th place can be tied, and then any of the tied tokens may be kept: compare the probabilities.
            keep = p.sort(descending=True).values[:20]
            keep = keep / keep.sum()
            keep = keep * ((keep.cumsum(0) - keep) < top_p)
            want = keep / keep.sum()
            mine = got[a, slot - 1]
            assert torch.allclose(mine.sort(descending=True).values[:20], want, atol=1e-5), (t, slot)
            on = mine > 0
            assert torch.allclose(mine[on] / mine.max(), p[on] / p.max(), atol=1e-4), (t, slot)
            checked += 1
    assert checked > 100


def test_heldout_tau_is_the_mean_number_of_tokens_a_block_commits(d2, monkeypatch):
    """Blocks are easy or hard as a whole: a product of per-slot means understates tau and can misrank drafters."""
    slots = 7

    def tau(per_row_alpha):
        rows = iter(per_row_alpha)

        def seq_loss(*a, **k):
            alpha, valid = torch.full((64, slots), next(rows)), torch.ones(64, slots, dtype=torch.bool)
            alpha[0, 3:], valid[0, 3:] = 0.0, False  # a block cut by the end of its row
            return torch.zeros(()), alpha, valid, torch.zeros(3), valid.sum()

        monkeypatch.setattr(d2, "seq_loss", seq_loss)
        teacher = SimpleNamespace(run=lambda seqs: [(None, None)] * len(seqs))
        net = SimpleNamespace(eval=lambda: None, train=lambda: None)
        args = SimpleNamespace(anchors=64, gamma=7.0, sel_coef=1.0, q_top_p=0.9, hard=False, unary_coef=0.0,
                               sel_loss="tv")
        batch = [{"ids": [1], "p0": 1, "thinking": True} for _ in per_row_alpha]
        return d2.evaluate(net, SimpleNamespace(block=slots + 1), teacher, [batch], args)[1]

    def committed(*levels):
        return sum(1 + sum(x**k for k in range(1, slots + 1)) for x in levels) / len(levels)

    assert tau([0.9, 0.3]) == pytest.approx(committed(0.9, 0.3), rel=1e-4)
    steady, spiky = tau([0.90, 0.40]), tau([0.98, 0.30])
    assert spiky == pytest.approx(committed(0.98, 0.30), rel=1e-4) and spiky > steady


IM_START, IM_END, NL, SYSTEM, USER, ASSISTANT, THINK, NL2 = 248045, 248046, 198, 8678, 846, 74455, 248068, 271


def _turn(role, body):
    return [IM_START, role, NL, *body, IM_END, NL]


def _agent_session(g, n_calls, tag=None, domain="agent"):
    """The rows of one headless agent session in the Qwen4 template: every call re-sends the history, rendered without
    the earlier reasoning, so a prompt is not an exact prefix of the next one."""
    words = lambda n: [g.randrange(1000, 200000) for _ in range(n)]
    system, history, rows = _turn(SYSTEM, [7] * 40 + words(3)), _turn(USER, words(12)), []
    for _ in range(n_calls):
        answer = words(20)
        rows.append({"sha": str(g.random()), "domain": domain, "thinking": True, "finish": "stop",
                     "prompt_ids": system + history + [IM_START, ASSISTANT, NL, THINK, NL],
                     "response_ids": answer + [IM_END], **({"session": tag} if tag else {})})
        history = history + _turn(ASSISTANT, [THINK, NL2, *answer[10:]]) + _turn(USER, words(15))
    return rows


def _split(d2, monkeypatch, tmp_path, rows, eval_rows, seed=20261220):
    """(held, train) rows as dflash2 train's main() batches them."""
    import safetensors.torch

    (tmp_path / "shard_0000.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    packed = []

    class Split(Exception):
        pass

    def pack(batch_rows, budget):
        packed.append(batch_rows)
        if len(packed) == 2:
            raise Split
        return []

    net = nn.Linear(1, 1)
    net.cuda = lambda: net
    monkeypatch.setattr(d2, "pack", pack)
    monkeypatch.setattr(d2, "Teacher", lambda *a: None)
    monkeypatch.setattr(d2, "DFlash2", lambda cfg: net)
    monkeypatch.setattr(d2, "load_export", lambda *a: None)
    monkeypatch.setattr(d2.D2Config, "from_json", lambda path: SimpleNamespace(taps=()))
    monkeypatch.setattr(safetensors.torch, "load_file", lambda path: {})
    (tmp_path / "init").mkdir(exist_ok=True)
    (tmp_path / "init" / "model.safetensors").touch()
    monkeypatch.setattr(sys, "argv", [
        "train", "--target", "t", "--init", str(tmp_path / "init"), "--data", str(tmp_path / "shard_*.jsonl"),
        "--out", str(tmp_path / "out"), "--eval-rows", str(eval_rows), "--seed", str(seed)])
    with pytest.raises(Split):
        d2.main()
    return packed


def test_heldout_rows_share_no_session_with_training_rows(d2, monkeypatch, tmp_path):
    g = random.Random(1)
    sessions = [_agent_session(g, 20) for _ in range(6)]
    # A tagged session also makes calls that do not share its opening: a sub-agent has a conversation of its own.
    sessions += [_agent_session(g, 10, tag=f"s{i}") + _agent_session(g, 10, tag=f"s{i}") for i in range(4)]
    singles = [_agent_session(g, 1) for _ in range(40)]
    owner = {tuple(r["response_ids"]): k for k, rows in enumerate(sessions + singles) for r in rows}
    held, train = _split(d2, monkeypatch, tmp_path, sum(sessions + singles, []), 60)

    where = [{owner[tuple(r["ids"][r["p0"]:])] for r in part} for part in (held, train)]
    assert not where[0] & where[1], f"{len(where[0] & where[1])} sessions have rows on both sides"
    assert len(held) >= 60 and len(held) + len(train) == 240 and train


def test_heldout_rows_keep_the_mix_of_domains(d2, monkeypatch, tmp_path):
    """A few long sessions among many single prompts: a draw over all conversations would often miss them."""
    g = random.Random(4)
    sessions = [_agent_session(g, 20) for _ in range(4)]
    prompts = [_agent_session(g, 1, domain="math") for _ in range(400)]
    rows = sum(sessions + prompts, [])
    agent = {tuple(r["response_ids"]) for r in rows if r["domain"] == "agent"}
    for seed in range(8):
        held, train = _split(d2, monkeypatch, tmp_path, rows, 30, seed)
        n = [sum(tuple(r["ids"][r["p0"]:]) in agent for r in part) for part in (held, train)]
        assert n == [20, 60] and len(held) - n[0] == 25, (seed, n, len(held))  # shares of 30 rows: 5 agent, 25 math


def test_split_keeps_a_conversation_to_train_on(d2, monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="eval-rows"):
        _split(d2, monkeypatch, tmp_path, _agent_session(random.Random(2), 30), 5)


# ---------------------------------------------------------------------------
# DFlash2 data: regeneration shards and agent rows
# ---------------------------------------------------------------------------


@pytest.fixture
def regen(monkeypatch, tmp_path):
    """Run "dflash2 regen" on prompts named by letters, one row per shard, with stand-ins for vLLM and the tokenizer."""
    import transformers

    from myron.dflash2 import regen as mod

    class LLM:
        def __init__(self, **kw):
            pass

        def generate(self, reqs, params, use_tqdm=False):
            run.while_generating()
            return [SimpleNamespace(outputs=[SimpleNamespace(token_ids=[7] * 20, finish_reason="stop")]) for _ in reqs]

    vllm = types.ModuleType("vllm")
    vllm.LLM, vllm.SamplingParams, vllm.TokensPrompt = LLM, lambda **kw: kw, lambda **kw: kw
    monkeypatch.setitem(sys.modules, "vllm", vllm)
    tok = SimpleNamespace(apply_chat_template=lambda messages, **kw: [1, 2, 3])
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: tok)
    out = tmp_path / "regen"

    def run(names):
        prompts = tmp_path / "prompts.jsonl"
        prompts.write_text("".join(json.dumps(
            {"prompt_sha256": f"{ord(n):064x}", "messages": [{"role": "user", "content": n}]}) + "\n" for n in names))
        monkeypatch.setattr(sys, "argv", ["regen", "--model", "m", "--prompts", str(prompts), "--out-dir", str(out),
                                          "--shard", "1"])
        mod.main()
        return out

    run.while_generating = lambda: None
    return run


def _shas(out):
    return sorted(json.loads(line)["sha"] for f in out.glob("shard_*.jsonl") for line in f.read_text().splitlines())


@pytest.mark.parametrize("removed", ["shard_0000.jsonl", "shard_0002.jsonl", "shard_agent.jsonl"])
def test_regen_resume_never_replaces_a_finished_shard(regen, removed):
    out = regen("abc")
    # tools/dflash2/mkagentrows.py writes this one into the same directory.
    (out / "shard_agent.jsonl").write_text(json.dumps({"sha": "agent"}) + "\n")
    regen("abcd")
    (out / removed).unlink()
    kept = {f.name: f.read_bytes() for f in out.glob("shard_*.jsonl")}
    regen("abcdefg")
    for name, data in kept.items():
        assert (out / name).read_bytes() == data, f"{name} was replaced"
    want = [f"{ord(n):064x}" for n in "abcdefg"] + ["agent"] * (removed != "shard_agent.jsonl")
    assert _shas(out) == sorted(want)


def test_two_regen_runs_on_one_directory_keep_each_others_shards(regen, tmp_path):
    def other_run_publishes():
        regen.while_generating = lambda: None
        (tmp_path / "regen" / "shard_0000.jsonl").write_text(json.dumps({"sha": "other run"}) + "\n")

    regen.while_generating = other_run_publishes
    out = regen("ab")
    assert _shas(out) == sorted([f"{ord(n):064x}" for n in "ab"] + ["other run"])


def test_agent_rows_cut_by_length_are_labelled_and_excluded(tmp_path, monkeypatch):
    """toklog_patch.py, then mkagentrows.py, then the trainer's load_rows."""
    import asyncio
    import builtins

    from myron.dflash2.train import load_rows

    # The lines the patch anchors on, as in vLLM 0.35 async_llm.py.
    engine = tmp_path / "site" / "vllm" / "v1" / "engine" / "async_llm.py"
    engine.parent.mkdir(parents=True)
    (tmp_path / "site" / "vllm" / "__init__.py").write_text("")
    engine.write_text('''STREAM_FINISHED = object()


class AsyncLLM:
    async def generate(
        self,
        outs,
        session_id: str | None = None,
    ):
        finished = False
        if True:
            while not finished:
                out = outs.pop(0)
                finished = out.finished
                if out is not STREAM_FINISHED:
                    yield out
''')
    env = {**os.environ, "PYTHONPATH": str(tmp_path / "site"), "PYTHONDONTWRITEBYTECODE": "1"}
    patch = subprocess.run([sys.executable, str(TOOLS / "toklog_patch.py")], env=env, capture_output=True, text=True)
    assert patch.stdout == "patched\n", patch.stdout + patch.stderr
    spec = importlib.util.spec_from_file_location("patched_async_llm", engine)
    patched = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(patched)

    toklog, shard = tmp_path / "toklog.jsonl", tmp_path / "shard_agent.jsonl"
    monkeypatch.setenv("VLLM_TOKLOG", str(toklog))

    async def call(i, n_prompt, out_ids, reason):
        outs = [SimpleNamespace(request_id=str(i), prompt_token_ids=[7] * n_prompt, finished=last,
                                outputs=[SimpleNamespace(token_ids=part, finish_reason=reason if last else None)])
                for part, last in ((out_ids[:10], False), (out_ids[10:], True))]
        async for _ in patched.AsyncLLM().generate(outs, session_id="s0001"):
            pass

    turns = [(20000, [11] * 500, "stop"), (60000, [12] * 5536, "length"), (20000, [13] * 32000, "length")]
    for i, turn in enumerate(turns):
        asyncio.run(call(i, *turn))
    with toklog.open("a") as f:  # a log line from before the patch recorded the reason
        f.write(json.dumps({"p": [7] * 100, "o": [14] * 100}) + "\n")

    paths = {"/data/home/agent/out/toklog.jsonl": toklog, "/data/home/d2/regen/shard_agent.jsonl": shard}
    real_open = builtins.open
    monkeypatch.setattr(builtins, "open", lambda p, *a, **k: real_open(paths.get(str(p), p), *a, **k))
    monkeypatch.setattr(sys, "argv", ["mkagentrows.py"])
    runpy.run_path(str(TOOLS / "mkagentrows.py"))
    monkeypatch.undo()

    rows, counts = load_rows(str(shard), 65536)
    assert (counts["finish_length"], counts["dropped_length_cut"], counts["kept"]) == (2, 2, 2), counts
    assert counts["finish_missing"] == 1, "an old log does not say how a turn ended, so the row must not claim it"
    sessions = [json.loads(line)["session"] for line in shard.read_text().splitlines()]
    assert sessions == ["s0001"] * 3 + [None]


# ---------------------------------------------------------------------------
# Fleet chainer
# ---------------------------------------------------------------------------


class _ChainLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb, self.head = nn.Embedding(24, 24), nn.Linear(24, 24, bias=False)
        self.q_proj = nn.Linear(24, 24, bias=False)

    def forward_hidden(self, x):
        return F.silu(self.q_proj(self.emb(x)))


def _chain_stage(root, name, *, slices=("g",), given=None, use_dora=False, **settings):
    from myron.adapters import inject_lora
    from myron.fleet import PipelineStageSpec
    from myron.recipes import SftBatch, SftPreferenceRecipe

    ids = torch.randint(0, 24, (4, 12), generator=torch.Generator().manual_seed(3))
    batch = SftBatch(input_ids=ids, labels=ids)

    def factory(prev):
        if given is not None:
            given.append((name, prev))

        def build():
            torch.manual_seed(0)
            m = _ChainLM()
            inject_lora(m, target_suffixes=("q_proj",), rank=4, alpha=8.0, use_dora=use_dora)
            if prev is not None:
                m.load_state_dict(torch.load(prev, weights_only=True))
            return m, m.forward_hidden, m.head.weight

        return SftPreferenceRecipe(
            model_builder=build, train_batches=[batch], eval_slices=dict.fromkeys(slices, [batch]), chunk_size=32
        )

    cfg = {"total_steps": 2, "eval_every": 1, "ckpt_every": 1, "lr": 1e-2} | settings
    return PipelineStageSpec(name, RunConfig(run_dir=root / name, **cfg), factory)


def test_chain_refuses_a_stage_that_would_leave_no_gated_weights(tmp_path):
    """A recipe without eval slices never writes best/, and the next stage would silently start from the base.

    Review of 30 December: the refusal came only after the stage had trained.
    """
    from myron.fleet import AutonomousStageChainer

    given = []
    chain = AutonomousStageChainer("p", tmp_path / "out")
    with pytest.raises(ValueError, match="eval slices"):
        chain.execute([_chain_stage(tmp_path, "s1", slices=(), given=given), _chain_stage(tmp_path, "s2", given=given)])
    assert given == [("s1", None)], "a later stage ran without the first one's weights"
    with pytest.raises(ValueError, match="s2.*eval_every"):
        chain.execute([_chain_stage(tmp_path, "s1", given=given), _chain_stage(tmp_path, "s2", given=given, eval_every=0)])
    assert len(given) == 1
    assert not list(tmp_path.rglob("*.pt")) and not (tmp_path / "out" / "sealed_checkpoint").exists()


@pytest.mark.parametrize("n_stages", [1, 2])
def test_a_dora_chain_seals_its_last_stage_without_the_sweep(tmp_path, n_stages):
    """Review of 30 December: DoRA adapters cannot be mixed, and the chain said so after every stage had trained."""
    from myron.fleet import AutonomousStageChainer
    from myron.protocol import SliceMetric, SliceScores

    stages = [_chain_stage(tmp_path, f"s{i}", use_dora=True) for i in range(n_stages)]
    with pytest.warns(UserWarning, match="DoRA"):
        receipt = AutonomousStageChainer("p", tmp_path / "out").execute(
            stages, lambda: {}, [{"g": 0.5}], lambda key: "g", lambda sd: SliceScores(1, 1.0, {"g": SliceMetric(1.0, 4)})
        )
    assert receipt.wise_ft_winner_alphas is None
    sealed = torch.load(tmp_path / "out/sealed_checkpoint/v1/data/weights.pt", weights_only=True)
    last = torch.load(tmp_path / f"s{n_stages - 1}/best/weights.pt", weights_only=True)
    assert sealed.keys() == last.keys() and all(torch.equal(sealed[k], last[k]) for k in last)


def test_a_chain_says_that_no_mix_can_pass_a_slice_without_a_score(tmp_path):
    from myron.fleet import AutonomousStageChainer
    from myron.protocol import SliceMetric, SliceScores

    scores, scored = SliceScores(1, 1.0, {"g": SliceMetric(1.0, 4), "empty": SliceMetric(float("nan"), 0)}), []
    with pytest.warns(UserWarning, match="no score on empty, so no mix can pass"):
        receipt = AutonomousStageChainer("p", tmp_path / "out").execute(
            [_chain_stage(tmp_path, "s1")], lambda: torch.load(tmp_path / "s1/best/weights.pt", weights_only=True),
            [{"g": 0.5}, {"g": 0.7}], lambda key: "g", lambda sd: scored.append(sd) or scores)
    assert receipt.wise_ft_winner_alphas is None and Path(receipt.sealed_manifest_path).is_file()
    assert len(scored) == 1, "it scored mixes that cannot pass"


class _BestOnlyRunner:
    def __init__(self, cfg, gate=None):
        self.cfg = cfg

    def run(self, recipe):
        (self.cfg.run_dir / "best").mkdir(parents=True, exist_ok=True)
        torch.save({"w": torch.ones(4)}, self.cfg.run_dir / "best" / "weights.pt")
        return StageReceipt(1, False, 0.0, None, None, 0.0)


def test_chain_receipt_says_when_a_check_did_not_run(tmp_path, monkeypatch):
    import myron.fleet.chainer as ch

    monkeypatch.setattr(ch, "CudaEngineRunner", _BestOnlyRunner)
    stage = ch.PipelineStageSpec("s1", RunConfig(run_dir=tmp_path / "s1"), lambda prev: None)
    rec = ch.AutonomousStageChainer("p", tmp_path / "out").execute([stage])
    assert rec.audit_passed is None and rec.final_serving_parity_passed is None
    disk = json.loads((tmp_path / "out" / "pipeline_receipt.json").read_text())
    assert disk["audit_passed"] is None and disk["final_serving_parity_passed"] is None
    readme = (tmp_path / "out" / "sealed_checkpoint" / "v1" / "README.md").read_text()
    assert "- **Audit Passed:** `not run`" in readme.splitlines(), readme


@pytest.mark.parametrize("given", ["leak_guard", "corpus_rows"])
def test_chain_refuses_half_an_audit(tmp_path, given):
    from myron.contracts.leak_guard import LeakageGuard
    from myron.fleet import AutonomousStageChainer

    guard = LeakageGuard(shingle_k=6)
    guard.register_held_out_text("Solve the integral of sin(x)^3 * cos(x)^2 from 0 to pi.")
    half = {"leak_guard": guard, "corpus_rows": [{"prompt": "Solve the integral of sin(x)^3 * cos(x)^2 from 0 to pi."}]}
    with pytest.raises(ValueError, match="corpus_rows"):
        AutonomousStageChainer("p", tmp_path / "out", **{given: half[given]})
