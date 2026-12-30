"""Regressions for the quantization probes, the Glimmer gate, the receipt checksums and the documented commands, from
the audit of 2026-12-29.

The scripts are the real ones, run on CPU. Stand-ins replace what cannot run here: the chat server, MLX, the dataset
downloads and the models.
"""

from __future__ import annotations

import importlib.machinery
import importlib.util
import json
import subprocess
import sys
import threading
import types
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import numpy as np
import pytest

import myron

ROOT = Path(myron.__file__).resolve().parents[1]
TOOLS = ROOT / "tools/quant"
RECEIPTS = ROOT / "benchmarks/receipts"


def script(name):
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def serve():
    """Start a chat server on this machine that answers its n-th request with reply(n) -> (status, body)."""
    servers = []

    def start(reply):
        asked = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                asked.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                status, body = reply(len(asked))
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        servers.append(HTTPServer(("127.0.0.1", 0), Handler))
        threading.Thread(target=servers[-1].serve_forever, args=(0.01,), daemon=True).start()
        return str(servers[-1].server_port), asked

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture
def panel(tmp_path):
    path = tmp_path / "panel.jsonl"
    rows = [{"domain": "prose", "text": f"Row {i} of the prose text. " * 5} for i in range(4)]
    path.write_text("\n".join(json.dumps(r) for r in [{"sources": {}}, *rows]) + "\n")
    return str(path)


# ---------------------------------------------------------------------------
# bench_chat.py: finished measurements survive a failure, and every task keeps an entry of its own.
# ---------------------------------------------------------------------------


def usage(n):
    return {"prompt_tokens": 1000 + n, "completion_tokens": 100 + n, "generation_duration": 10.0 + n,
            "generation_tokens_per_second": 20.0 + n, "prompt_tokens_per_second": 500.0 + n,
            "time_to_first_token": 1.0 + n, "prompt_tokens_details": {"cached_tokens": 0}}


def sized(*numbers):
    """The report's entry for a size whose counted runs were these requests."""
    middle = median(numbers)
    return {"prompt_tokens": 1000 + numbers[0], "runs": len(numbers), "prefill_tok_s": 500.0 + middle,
            "decode_tok_s": 20.0 + middle, "ttft_s": 1.0 + middle, "completion_tokens": [100 + n for n in numbers],
            "cached_tokens": [0] * len(numbers), "decode_all": [20.0 + n for n in numbers],
            "prefill_all": [500.0 + n for n in numbers]}


def tasked(*numbers):
    """The same for a task of --prompts."""
    return {"decode_tok_s": 20.0 + median(numbers), "decode_all": [20.0 + n for n in numbers],
            "completion_tokens": [100 + n for n in numbers]}


def answers(fail_at=None):
    def reply(n):
        if n == fail_at:
            return 500, b"out of memory"
        return 200, json.dumps({"usage": usage(n)}).encode()

    return reply


def tasks(tmp_path, *names):
    path = tmp_path / "tasks.jsonl"
    path.write_text("".join(json.dumps({"name": n, "prompt": f"Task {n}."}) + "\n" for n in names))
    return str(path)


def bench_chat(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["bench_chat.py", *argv])
    script("bench_chat").main()


def test_bench_chat_prints_one_report_with_the_same_keys_for_a_complete_run(serve, panel, tmp_path, monkeypatch, capsys):
    port, asked = serve(answers())
    bench_chat(monkeypatch, port, "m", panel, "--sizes", "100,300", "--runs", "3")
    out = capsys.readouterr().out
    # Request 1 and request 5 warm the kernels.
    assert out == json.dumps({"100": sized(2, 3, 4), "300": sized(6, 7, 8)}) + "\n"
    assert len(asked) == 8

    port, asked = serve(answers())
    bench_chat(monkeypatch, port, "m", panel, "--sizes", "100", "--runs", "1", "--no-warmup")
    assert capsys.readouterr().out == json.dumps({"100": sized(1)}) + "\n"

    port, asked = serve(answers())
    bench_chat(monkeypatch, port, "m", panel, "--prompts", tasks(tmp_path, "essay", "sql"), "--runs", "2")
    seconds, tokens = sum(10.0 + n for n in (2, 3, 4, 5)), sum(100 + n for n in (2, 3, 4, 5))
    assert capsys.readouterr().out == json.dumps(
        {"essay": tasked(2, 3), "sql": tasked(4, 5),
         "all": {"tokens": tokens, "decode_seconds": seconds, "decode_tok_s": round(tokens / seconds, 2)}}) + "\n"
    assert [a["messages"][0]["content"].split("\n\n")[1] for a in asked] == ["Task essay."] * 3 + ["Task sql."] * 2


def test_bench_chat_reports_the_finished_runs_when_a_request_fails(serve, panel, monkeypatch, capsys):
    port, _ = serve(answers(fail_at=7))  # the second counted run of the second size
    with pytest.raises(urllib.error.HTTPError):
        bench_chat(monkeypatch, port, "m", panel, "--sizes", "100,300", "--runs", "3")
    report = json.loads(capsys.readouterr().out)
    assert report["100"] == sized(2, 3, 4) and report["300"] == sized(6)
    assert report["incomplete"]["step"] == "300" and "500" in report["incomplete"]["error"]


def test_bench_chat_leaves_out_the_pooled_total_when_a_task_fails(serve, panel, tmp_path, monkeypatch, capsys):
    port, _ = serve(answers(fail_at=7))
    with pytest.raises(urllib.error.HTTPError):
        bench_chat(monkeypatch, port, "m", panel, "--prompts", tasks(tmp_path, "a", "b", "c"), "--runs", "2")
    report = json.loads(capsys.readouterr().out)
    assert report.pop("incomplete")["step"] == "c"
    assert report == {"a": tasked(2, 3), "b": tasked(4, 5), "c": tasked(6)}


def test_bench_chat_reports_the_finished_runs_on_ctrl_c(serve, panel, monkeypatch, capsys):
    port, asked = serve(answers())
    send = urllib.request.urlopen

    def pressed(*args, **kwargs):
        if len(asked) == 5:
            raise KeyboardInterrupt
        return send(*args, **kwargs)

    monkeypatch.setattr(urllib.request, "urlopen", pressed)
    with pytest.raises(KeyboardInterrupt):
        bench_chat(monkeypatch, port, "m", panel, "--sizes", "100,300", "--runs", "3")
    report = json.loads(capsys.readouterr().out)
    assert report == {"100": sized(2, 3, 4), "incomplete": {"step": "300", "error": "KeyboardInterrupt()"}}


def test_bench_chat_exits_with_an_error_after_an_incomplete_report(serve, panel):
    port, _ = serve(answers(fail_at=3))
    run = subprocess.run([sys.executable, str(TOOLS / "bench_chat.py"), port, "m", panel, "--sizes", "100,300", "--runs",
                          "1"], capture_output=True, text=True, timeout=60)
    assert run.returncode == 1 and "HTTP Error 500" in run.stderr
    assert json.loads(run.stdout)["100"] == sized(2)


def test_bench_chat_keeps_the_report_in_a_file_during_the_run(serve, panel, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out" / "report.json"
    out.parent.mkdir()
    seen = {}

    def reply(n):
        seen[n] = json.loads(out.read_text())
        return answers(fail_at=8)(n)

    port, _ = serve(reply)
    with pytest.raises(urllib.error.HTTPError):
        bench_chat(monkeypatch, port, "m", panel, "--sizes", "100,300", "--runs", "3", "--out", str(out))
    # A process that is killed leaves the runs it finished, marked as incomplete.
    assert seen[1] == {"incomplete": {"step": "100", "error": None}}
    assert seen[4] == {"incomplete": {"step": "100", "error": None}, "100": sized(2, 3)}
    assert seen[5] == seen[6] == {"incomplete": {"step": "300", "error": None}, "100": sized(2, 3, 4)}
    assert json.loads(out.read_text()) == json.loads(capsys.readouterr().out)

    port, _ = serve(answers())
    bench_chat(monkeypatch, port, "m", panel, "--sizes", "100", "--runs", "3", "--out", str(out))
    assert out.read_text() == capsys.readouterr().out == json.dumps({"100": sized(2, 3, 4)}) + "\n"
    assert [p.name for p in out.parent.iterdir()] == ["report.json"]


@pytest.mark.parametrize("names, shared", [(("a", "b", "all"), "all"), (("a", "b", "a"), "a"),
                                           (("a", "incomplete"), "incomplete")])
def test_bench_chat_refuses_task_names_that_would_share_an_entry(names, shared, serve, panel, tmp_path, monkeypatch, capsys):
    port, asked = serve(answers())
    with pytest.raises(SystemExit) as stop:
        bench_chat(monkeypatch, port, "m", panel, "--prompts", tasks(tmp_path, *names), "--runs", "1")
    assert stop.value.code == 2 and f'"{shared}"' in capsys.readouterr().err.splitlines()[-1]
    assert asked == []


@pytest.mark.parametrize("options", [("--sizes", "100,300,100"), ("--runs", "0"), ("--out", "missing/report.json")])
def test_bench_chat_refuses_before_the_first_request(options, serve, panel, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    port, asked = serve(answers())
    with pytest.raises((SystemExit, OSError)):
        bench_chat(monkeypatch, port, "m", panel, *options)
    assert asked == []


def test_bench_chat_reads_every_task_before_the_first_request(serve, panel, tmp_path, monkeypatch):
    path = tmp_path / "tasks.jsonl"
    path.write_text('{"name": "a", "prompt": "Task a."}\n{"name": "b"}\n')
    port, asked = serve(answers())
    with pytest.raises(KeyError, match="prompt"):
        bench_chat(monkeypatch, port, "m", panel, "--prompts", str(path), "--runs", "1")
    assert asked == []


# ---------------------------------------------------------------------------
# cache_probe.py: the next turn follows an answer of real length, and a warm first request is not called cold.
# ---------------------------------------------------------------------------


def streamed(answer="", cached=0):
    """One streamed completion: some reasoning, then the visible answer, then the usage."""
    deltas = [{"role": "assistant", "content": ""}, {"reasoning_content": "The text is about"}, {"content": answer}]
    counted = {**usage(1), "prompt_tokens_details": {} if cached is None else {"cached_tokens": cached}}
    chunks = [{"choices": [{"index": 0, "delta": d}]} for d in deltas] + [{"choices": [], "usage": counted}]
    return 200, "".join(f"data: {c}\n\n" for c in [*map(json.dumps, chunks), "[DONE]"]).encode()


def cache_probe(monkeypatch, tmp_path, port, panel, phase="first"):
    out = tmp_path / "probe.json"
    monkeypatch.setattr(sys, "argv", ["cache_probe.py", port, "m", panel, "--size", "100", "--session", "s", "--phase",
                                      phase, "--out", str(out)])
    script("cache_probe").main()
    return json.loads(out.read_text())


@pytest.mark.parametrize("answer", ["", "\n\n"])
def test_cache_probe_next_turn_follows_a_fixed_answer_when_none_was_visible(answer, serve, panel, tmp_path, monkeypatch):
    port, asked = serve(lambda n: streamed(answer))
    row = cache_probe(monkeypatch, tmp_path, port, panel)["next_turn"]
    first, reply, follow = asked[1]["messages"]
    assert [first] == asked[0]["messages"] and (reply["role"], follow["role"]) == ("assistant", "user")
    # The prompt asks for about 300 words.
    assert 270 <= len(reply["content"].split()) <= 330
    assert row["assistant"] == "fixed" and row["assistant_chars"] == len(reply["content"])

    port, again = serve(lambda n: streamed(answer))
    cache_probe(monkeypatch, tmp_path, port, panel)
    assert again == asked


def test_cache_probe_next_turn_follows_the_visible_answer(serve, panel, tmp_path, monkeypatch):
    port, asked = serve(lambda n: streamed("The text names two rivers.\n"))
    row = cache_probe(monkeypatch, tmp_path, port, panel)["next_turn"]
    assert asked[1]["messages"][1] == {"role": "assistant", "content": "The text names two rivers.\n"}
    assert row["assistant"] == "model" and row["assistant_chars"] == 27


@pytest.mark.parametrize("cached, name", [(0, "cold"), (988212, "first_cached"), (None, "cold")])
def test_cache_probe_names_the_first_row_after_what_the_server_restored(cached, name, serve, panel, tmp_path, monkeypatch):
    port, _ = serve(lambda n: streamed(cached=cached if n == 1 else 64))
    report = cache_probe(monkeypatch, tmp_path, port, panel)
    assert list(report) == ["size", "phase", name, "next_turn", "sibling_task", "repeat"]
    assert report[name]["cached_tokens"] == cached


def test_cache_probe_restart_phase_keeps_its_rows(serve, panel, tmp_path, monkeypatch):
    port, asked = serve(lambda n: streamed(cached=990))
    report = cache_probe(monkeypatch, tmp_path, port, panel, phase="restart")
    assert list(report) == ["size", "phase", "after_restart", "after_restart_repeat"]
    assert asked[0] == asked[1]


# ---------------------------------------------------------------------------
# The MLX code runs on a small NumPy module in place of mlx.core. The packages around it import as empty ones.
# ---------------------------------------------------------------------------

STAND_INS = ("mlx", "mlx_lm", "omlx", "pyarrow", "drinkme")


class Empty(types.ModuleType):
    """Any name can be imported from it. Nothing in it does anything."""

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return SimpleNamespace(__name__=name)


class StandIns:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in STAND_INS:
            return importlib.machinery.ModuleSpec(name, self, is_package=True)

    def create_module(self, spec):
        return Empty(spec.name)

    def exec_module(self, module):
        pass


def numpy_mlx(core):
    safetensors = pytest.importorskip("safetensors")
    from safetensors.numpy import save_file

    def load(path, return_metadata=False):
        with safetensors.safe_open(path, "np") as fh:
            arrays = {name: fh.get_tensor(name) for name in fh.keys()}
            return (arrays, fh.metadata() or {}) if return_metadata else arrays

    def logsumexp(x, axis, keepdims=False):
        top = x.max(axis=axis, keepdims=True)
        total = np.log(np.exp(x - top).sum(axis=axis, keepdims=True)) + top
        return total if keepdims else total.squeeze(axis)

    for name in ("float16", "float32", "exp", "expm1", "tanh", "sum", "argmax", "stack", "concatenate", "take_along_axis",
                 "isfinite", "all", "array"):
        setattr(core, name, getattr(np, name))
    core.load, core.logsumexp = load, logsumexp
    core.save_safetensors = lambda path, arrays, metadata=None: save_file(arrays, path, metadata=metadata)
    core.array_equal = lambda a, b: np.bool_(np.array_equal(a, b))
    core.eval = lambda *arrays: None
    core.clear_cache = lambda: None
    core.get_peak_memory = lambda: 0


@pytest.fixture
def mlx(monkeypatch):
    for name in [n for n in sys.modules if n.split(".")[0] in STAND_INS]:
        monkeypatch.delitem(sys.modules, name)
    known = set(sys.modules)
    monkeypatch.setattr(sys, "meta_path", [StandIns(), *sys.meta_path])
    monkeypatch.syspath_prepend(str(TOOLS))
    core = importlib.import_module("mlx.core")
    numpy_mlx(core)
    yield core
    # Nothing that was imported on top of the stand-ins may stay for the next test.
    for name in set(sys.modules) - known:
        file = getattr(sys.modules[name], "__file__", None)
        if name.split(".")[0] in STAND_INS or (file and Path(file).parent == TOOLS):
            del sys.modules[name]


# ---------------------------------------------------------------------------
# bench_w8_choices.py: the dense model has to repeat its own logits. report_w8_refit.py still reads the committed panels.
# ---------------------------------------------------------------------------


class Scored:
    """A model whose n-th forward pass draws its logits from seed(n)."""

    def __init__(self, seed):
        self.seed, self.logits = seed, []

    def __call__(self, tokens):
        rng = np.random.default_rng(self.seed(len(self.logits) + 1))
        self.logits.append((3 * rng.standard_normal((1, tokens.shape[1], 151936))).astype(np.float16))
        return self.logits[-1]


def test_choice_scores_refuse_a_teacher_that_does_not_repeat_its_logits(mlx):
    choices = importlib.import_module("bench_w8_choices")
    models = {name: Scored(lambda n: 7) for name in choices.ARMS}
    models["dense"] = Scored(lambda n: n)
    with pytest.raises(ValueError, match="teacher failed self-comparison"):
        choices.score(models, [1, 2, 3], 4, 2)
    assert [len(models[name].logits) for name in choices.ARMS[1:]] == [0] * 4  # no other model ran before the refusal


def test_choice_scores_compare_every_arm_with_the_dense_pass(mlx):
    choices = importlib.import_module("bench_w8_choices")
    models = {name: Scored(lambda n, i=i: 100 + i) for i, name in enumerate(choices.ARMS)}
    row = choices.score(models, [1, 2, 3], 4, 2)
    assert list(row) == list(choices.ARMS) and len(models["dense"].logits) == 2

    def logp(name):
        x = models[name].logits[0][0, -1].astype(np.float64)
        return x - np.log(np.exp(x).sum())

    p = logp("dense")
    for name, (kl, nll, best, values) in row.items():
        q = logp(name)
        assert kl == pytest.approx((np.exp(p) * (p - q)).sum(), rel=1e-4, abs=1e-6)
        assert nll == pytest.approx(-q[34], rel=1e-5) and best == q.argmax()
        assert values == models[name].logits[0][0, -1, 32:36].tolist()
    assert row["dense"][0] == 0


@pytest.fixture
def refit(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    module = importlib.import_module("report_w8_refit")
    monkeypatch.setattr(module, "RESAMPLES", 256)  # the intervals are not looked at here
    return module


def choice_panel(refit, split):
    folder = RECEIPTS / "quant"
    names = ("qwen3-w8-fp16-refit.json", "qwen3-w8-fp16-swiglu.json")
    run, base, validation = (json.loads((folder / n).read_bytes()) for n in (f"qwen3-w8-fp16-{split}.json", *names))
    return run, (split, base, validation, {n: refit.sha(folder / n) for n in names})


@pytest.mark.parametrize("split, questions", [("arc", 1172), ("commonsense", 1221)])
def test_choice_report_reads_the_committed_panels_and_new_ones(split, questions, refit):
    run, rest = choice_panel(refit, split)
    assert refit.choices(run, *rest)["questions"] == questions
    run["code"]["bench_w8_choices.py"] = refit.sha(TOOLS / "bench_w8_choices.py")
    assert refit.choices(run, *rest)["questions"] == questions


@pytest.mark.parametrize("name", ["bench_w8_choices.py", "w8_choice_data.py"])
def test_choice_report_refuses_a_panel_from_an_unknown_script(name, refit):
    run, rest = choice_panel(refit, "arc")
    run["code"][name] = "3" * 64
    with pytest.raises(ValueError, match="choice identity"):
        refit.choices(run, *rest)
