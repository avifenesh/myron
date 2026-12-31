"""Regressions for the quantization probes, the Glimmer gate, the receipt checksums and the documented commands, from
the audit of 2026-12-29.

The scripts are the real ones, run on CPU. Stand-ins replace what cannot run here: the chat server, MLX, the dataset
downloads and the models.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import types
import urllib.error
import urllib.request
from collections import Counter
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
    partial = tmp_path / "out" / "report.json.partial"
    out.parent.mkdir()
    seen = {}

    def reply(n):
        seen[n] = json.loads(partial.read_text())
        return answers(fail_at=8)(n)

    port, _ = serve(reply)
    with pytest.raises(urllib.error.HTTPError):
        bench_chat(monkeypatch, port, "m", panel, "--sizes", "100,300", "--runs", "3", "--out", str(out))
    # A process that is killed leaves the runs it finished, marked as incomplete.
    assert seen[1] == {"incomplete": {"step": "100", "error": None}}
    assert seen[4] == {"incomplete": {"step": "100", "error": None}, "100": sized(2, 3)}
    assert seen[5] == seen[6] == {"incomplete": {"step": "300", "error": None}, "100": sized(2, 3, 4)}
    assert json.loads(partial.read_text()) == json.loads(capsys.readouterr().out)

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
# conc_bench.py, depth_decode.py and the other probes with --out: a finished round is in the file, and a mistake in the
# command line is found before the first request.
# ---------------------------------------------------------------------------


def probe(monkeypatch, name, *argv):
    monkeypatch.setattr(sys, "argv", [f"{name}.py", *argv])
    script(name).main()


def test_conc_bench_writes_every_finished_round(serve, tmp_path, monkeypatch, capsys):
    out = tmp_path / "rounds.json"
    path = tasks(tmp_path, "a", "b")
    port, _ = serve(answers())
    probe(monkeypatch, "conc_bench", port, "m", path, "--names", "a", "--rounds", "2", "--out", str(out))
    report = json.loads(out.read_text())
    # Request 1 warms the kernels.
    assert report["each_tok_s_median"] == 22.5 and report["each_tok_s_best"] == 23.0
    assert [r["each_tok_s"] for r in report["rounds"]] == [[22.0], [23.0]]
    assert list(report) == ["sessions", "names", "rounds", "each_tok_s_median", "each_tok_s_best", "round_tok_s_median",
                            "round_tok_s_best"]

    monkeypatch.setattr(threading, "excepthook", lambda args: None)
    port, _ = serve(answers(fail_at=3))
    with pytest.raises(SystemExit, match="round 2"):
        probe(monkeypatch, "conc_bench", port, "m", path, "--names", "a", "--rounds", "3", "--out", str(out))
    report = json.loads((tmp_path / "rounds.json.partial").read_text())
    assert [r["each_tok_s"] for r in report["rounds"]] == [[22.0]] and report["incomplete"] == "1 of 3 rounds"


def test_conc_bench_refuses_two_tasks_with_one_name(serve, tmp_path, monkeypatch, capsys):
    path, out = tmp_path / "tasks.jsonl", str(tmp_path / "rounds.json")
    rows = [{"name": "a", "prompt": "Task one."}, {"name": "a", "prompt": "Task two."}, {"name": "b", "prompt": "Task b."}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    port, asked = serve(answers())
    with pytest.raises(SystemExit) as stop:
        probe(monkeypatch, "conc_bench", port, "m", str(path), "--names", "a,b", "--out", out)
    assert stop.value.code == 2 and '"a"' in capsys.readouterr().err and asked == []
    # The same row twice is one task, and one task can fill several sessions.
    path.write_text("".join(json.dumps(r) + "\n" for r in (rows[0], rows[0], rows[2])))
    probe(monkeypatch, "conc_bench", port, "m", str(path), "--names", "a,a,b", "--rounds", "1", "--out", out)
    assert len(asked) == 6


def test_depth_decode_writes_every_finished_run(serve, panel, tmp_path, monkeypatch, capsys):
    def reply(n):
        if n == fail_at:
            return 500, b"out of memory"
        return 200, json.dumps({"usage": {**usage(n), "prompt_tokens_details": {"cached_tokens": 64}}}).encode()

    out, fail_at = tmp_path / "depth.json", None
    argv = ("m", panel, "--size", "100", "--session", "s", "--out", str(out))
    port, _ = serve(reply)
    probe(monkeypatch, "depth_decode", port, *argv, "--runs", "3")
    report = json.loads(out.read_text())
    assert list(report) == ["size", "runs", "decode_tok_s_median", "decode_tok_s_best"]
    assert [r["decode_tok_s"] for r in report["runs"]] == [22.0, 23.0, 24.0]
    assert report["decode_tok_s_median"] == 23.0 and report["decode_tok_s_best"] == 24.0

    fail_at = 4
    port, _ = serve(reply)
    with pytest.raises(urllib.error.HTTPError):
        probe(monkeypatch, "depth_decode", port, *argv, "--runs", "3")
    report = json.loads((tmp_path / "depth.json.partial").read_text())
    assert [r["decode_tok_s"] for r in report["runs"]] == [22.0, 23.0] and report["incomplete"] == "2 of 3 runs"


CHAT = {"choices": [{"message": {"content": "An answer."}, "finish_reason": "stop"}]}


@pytest.mark.parametrize("name, argv, fail_at", [
    ("conc_bench", ("{tasks}", "--names", "a", "--rounds", "2"), 3),
    ("depth_decode", ("{panel}", "--size", "100", "--session", "s", "--runs", "2"), 3),
    ("cache_probe", ("{panel}", "--size", "100", "--session", "s", "--phase", "first"), 4),
    ("cache_probe", ("{panel}", "--size", "100", "--session", "s", "--phase", "restart"), 2),
    ("conc_depth", ("{panel}", "--size", "100", "--session", "s", "--sessions", "1", "--rounds", "3"), 3),
    ("bench_chat", ("{panel}", "--sizes", "100,200", "--runs", "1"), 4),
])
def test_a_rerun_that_fails_leaves_the_earlier_report(name, argv, fail_at, serve, panel, tmp_path, monkeypatch, capsys):
    def reply(n):
        if n == fail_at:
            return 500, b"out of memory"
        if name == "cache_probe":
            return streamed("An answer.", 64)
        return 200, json.dumps({**CHAT, "usage": {**usage(n), "prompt_tokens_details": {"cached_tokens": 64}}}).encode()

    def run():
        port, _ = serve(reply)
        probe(monkeypatch, name, port, "m", *(word.format(tasks=tasks(tmp_path, "a"), panel=panel) for word in argv),
              "--out", str(folder / "report.json"))

    monkeypatch.setattr(threading, "excepthook", lambda args: None)
    folder = tmp_path / "out"
    folder.mkdir()
    fail_at, failing = None, fail_at
    run()
    complete = (folder / "report.json").read_text()
    assert complete.endswith("}\n") and [p.name for p in folder.iterdir()] == ["report.json"]
    fail_at = failing
    with pytest.raises((SystemExit, urllib.error.HTTPError)) as stop:
        run()
    assert (folder / "report.json").read_text() == complete
    unfinished = json.loads((folder / "report.json.partial").read_text())
    assert len(json.dumps(unfinished)) > 100, "the finished measurements are kept beside it"
    assert name != "conc_depth" or "report.json.partial" in str(stop.value)
    fail_at = None
    run()
    assert [p.name for p in folder.iterdir()] == ["report.json"]


def test_a_recall_mismatch_is_a_finished_report(serve, panel, tmp_path, monkeypatch):
    port, _ = serve(lambda n: (200, json.dumps({**CHAT, "usage": usage(n)}).encode()))
    with pytest.raises(SystemExit, match="recall mismatch"):
        probe(monkeypatch, "conc_depth", port, "m", panel, "--size", "100", "--session", "s", "--sessions", "1", "--recall",
              "--out", str(tmp_path / "recall.json"))
    assert [e["matched"] for r in json.loads((tmp_path / "recall.json").read_text())["rounds"] for e in r["each"]] == [False] * 2


def test_a_report_goes_through_a_link_and_to_a_device(tmp_path):
    save = script("out_file").save
    (tmp_path / "real").mkdir()
    (tmp_path / "link.json").symlink_to(tmp_path / "real/report.json")
    save({"a": 1}, str(tmp_path / "link.json"), finished=False)
    assert not (tmp_path / "real/report.json").exists()
    save({"a": 2}, str(tmp_path / "link.json"))
    assert (tmp_path / "link.json").is_symlink() and [p.name for p in (tmp_path / "real").iterdir()] == ["report.json"]
    assert (tmp_path / "real/report.json").read_text() == '{\n "a": 2\n}\n'
    save({"a": 3}, "/dev/null", finished=False)
    save({"a": 3}, "/dev/null")
    save({"a": 3}, None)  # a tool that was started without --out


def test_a_report_goes_into_a_pipe_when_it_is_finished(tmp_path):
    save, pipe, got = script("out_file").save, tmp_path / "pipe", []
    os.mkfifo(pipe)
    reader = threading.Thread(target=lambda: got.append(pipe.read_text()), daemon=True)
    reader.start()
    save({"a": 1}, str(pipe), finished=False)
    save({"a": 2}, str(pipe))
    reader.join(10)
    assert got == ['{\n "a": 2\n}\n'] and [p.name for p in tmp_path.iterdir()] == ["pipe"]


@pytest.mark.skipif(not os.path.isdir("/dev/shm"), reason="Linux only")
def test_shared_memory_holds_a_report_like_any_directory():
    """It is below /dev, and an unfinished report was written nowhere."""
    save = script("out_file").save
    with tempfile.TemporaryDirectory(dir="/dev/shm") as folder:
        path = Path(folder, "report.json")
        assert save({"a": 1}, str(path), finished=False) == f"{path}.partial"
        assert [p.name for p in Path(folder).iterdir()] == ["report.json.partial"]
        save({"a": 2}, str(path))
        assert [p.name for p in Path(folder).iterdir()] == ["report.json"]


@pytest.mark.parametrize("name, argv, bad", [
    ("conc_bench", ("{tasks}", "--names", "a", "--out", "{dir}/x.json", "--rounds", "0"), "--rounds"),
    ("conc_bench", ("{tasks}", "--names", "a,c", "--out", "{dir}/x.json"), "--names"),
    ("depth_decode", ("{panel}", "--size", "100", "--session", "s", "--out", "{dir}/x.json", "--runs", "0"), "--runs"),
])
def test_probes_refuse_a_bad_command_line_before_the_first_request(name, argv, bad, serve, panel, tmp_path, monkeypatch, capsys):
    port, asked = serve(answers())
    names = {"tasks": tasks(tmp_path, "a", "b"), "panel": panel, "dir": str(tmp_path)}
    with pytest.raises(SystemExit) as stop:
        probe(monkeypatch, name, port, "m", *(word.format(**names) for word in argv))
    assert stop.value.code == 2 and f"error: {bad}" in capsys.readouterr().err
    assert asked == []


WITH_OUT = sorted(p.stem for p in TOOLS.glob("*.py") if '"--out"' in p.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", WITH_OUT)
def test_every_tool_refuses_an_out_file_that_cannot_be_written_before_it_starts(name, mlx, tmp_path, monkeypatch, capsys):
    (tmp_path / "folder").mkdir()
    for command in (("hidden",), ("compare",)) if name == "glimmer_gate" else ((),):
        for out, why in (("missing/x.json", "does not exist"), ("missing/", "does not exist"), ("folder", "is a directory"),
                         ("folder/", "is a directory")):
            with pytest.raises(SystemExit) as stop:
                probe(monkeypatch, name, *command, "--out", f"{tmp_path}/{out}")
            assert stop.value.code == 2 and re.search(rf"error: argument --out: .*{why}", capsys.readouterr().err), (command, out)
        with pytest.raises(SystemExit) as stop:  # an unset variable in a job script
            probe(monkeypatch, name, *command, "--out", "")
        assert stop.value.code == 2 and "error: argument --out" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# The MLX code runs on a small NumPy module in place of mlx.core. The packages around it import as empty ones.
# ---------------------------------------------------------------------------

STAND_INS = ("mlx", "mlx_lm", "mlx_vlm", "omlx", "pyarrow", "drinkme")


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


# ---------------------------------------------------------------------------
# glimmer_gate.py and glimmer_panel.py: a domain's windows cover every source in it, and a run says how they were cut.
# ---------------------------------------------------------------------------

LANGUAGES = ("he", "ru", "ar", "zh", "de", "ja", "fr", "es")


def write_text_panel(folder, domains, named=True):
    """A panel and its tokenizer. Every token is a word of its own, so an id tells the source and the place in it.

    domains is {domain: {source: tokens}}, in rows of 40 tokens. named=False leaves out the source, as panels did.
    Returns the paths and the (domain, source, place) of every id.
    """
    from tokenizers import Tokenizer, models, pre_tokenizers

    places = [(d, s, i) for d, sources in domains.items() for s, tokens in sources.items() for i in range(tokens)]
    tokenizer = Tokenizer(models.WordLevel({"-".join(map(str, p)): n for n, p in enumerate(places)}, unk_token="?"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(folder / "tokenizer.json"))
    lines = [json.dumps({"sources": {}})]
    for d, sources in domains.items():
        for s, tokens in sources.items():
            for lo in range(0, tokens, 40):
                words = " ".join(f"{d}-{s}-{i}" for i in range(lo, min(tokens, lo + 40)))
                lines.append(json.dumps({"domain": d, "source": s, "text": words} if named else {"domain": d, "text": words}))
    (folder / "panel.jsonl").write_text("\n".join(lines) + "\n")
    return folder / "panel.jsonl", folder / "tokenizer.json", places


def places_scored(gate, folder, domains, windows, length, named=True):
    """What panel_ids picks: {(domain, source): the places it took, in order}, and the token counts it reports."""
    panel, tokenizer, places = write_text_panel(folder, domains, named)
    ids, labels, *counts = gate.panel_ids(panel, tokenizer, windows, length)
    assert ids.shape == (windows * len(domains), length) and (ids[:, 0] == gate.BOS).all()
    assert labels == [d for d in domains for _ in range(windows)]
    taken = {(d, s): [] for d, sources in domains.items() for s in sources}
    for row, label in zip(ids[:, 1:].tolist(), labels):
        for d, s, place in map(places.__getitem__, row):
            assert d == label
            taken[d, s].append(place)
    return taken, counts


@pytest.mark.parametrize("windows, length", [(16, 512), (4, 4096), (3, 1000)])
def test_gate_gives_every_source_the_same_share_at_even_offsets(windows, length, mlx, tmp_path):
    domains = {"prose": {"wiki": 40000}, "multilingual": dict.fromkeys(LANGUAGES, 2400)}
    taken, counts = places_scored(script("glimmer_gate"), tmp_path, domains, windows, length)
    need = windows * (length - 1)
    assert {s: len(p) for (_, s), p in taken.items()} == {"wiki": need, **{
        s: pytest.approx(need / 8, abs=1) for s in LANGUAGES}}
    for (domain, source), place in taken.items():
        tokens = domains[domain][source]
        assert place == sorted(set(place))  # nothing twice, and in reading order
        # The text left out is spread around the pieces, half as much before the first and after the last.
        gaps = [b - a - 1 for a, b in zip([-1, *place], [*place, tokens]) if b - a > 1]
        assert gaps[0] == pytest.approx(gaps[-1], abs=1)
        assert all(gap == pytest.approx(2 * gaps[0], abs=1) for gap in gaps[1:-1])
    assert counts == [{d: {s: len(taken[d, s]) for s in sources} for d, sources in domains.items()}]


def test_gate_fills_up_a_short_source_from_the_others(mlx, tmp_path):
    domains = {"multilingual": {"he": 2400, "ru": 300, "ar": 2400, "zh": 1000}}
    taken, _ = places_scored(script("glimmer_gate"), tmp_path, domains, 8, 512)
    # 4,088 tokens: all 300 of ru, all 1,000 of zh, the rest in halves.
    assert {s: len(p) for (_, s), p in taken.items()} == {"he": 1394, "ru": 300, "ar": 1394, "zh": 1000}


def test_gate_reads_a_panel_whose_rows_name_no_source(mlx, tmp_path):
    domains = {"multilingual": dict.fromkeys(LANGUAGES, 2400)}
    taken, counts = places_scored(script("glimmer_gate"), tmp_path, domains, 16, 512, named=False)
    assert sum(map(len, taken.values())) == 16 * 511 and min(map(len, taken.values())) > 511
    assert counts == [{"multilingual": {"unnamed": 16 * 511}}]


@pytest.mark.parametrize("named", [True, False])
def test_gate_refuses_a_domain_with_too_few_tokens(named, mlx, tmp_path):
    panel, tokenizer, _ = write_text_panel(tmp_path, {"multilingual": {"he": 300, "ru": 200}}, named)
    with pytest.raises(ValueError, match="multilingual: only 500 tokens"):
        script("glimmer_gate").panel_ids(panel, tokenizer, 1, 512)


class NoLayers:
    """A checkpoint with an embedding, a head and nothing between them, drawn from the name of its directory."""

    def __init__(self, root):
        rng = np.random.default_rng(sum(Path(root).name.encode()))
        self.table = rng.standard_normal((97, 8)).astype(np.float32)
        self.weight = rng.standard_normal((800, 8)).astype(np.float16)

    def fill(self, module, prefix):
        return {"model.language_model.embed_tokens.": lambda ids: self.table[ids % 97],
                "model.language_model.norm.": lambda h: h, "lm_head.": self}[prefix]

    def parameters(self):
        return self.weight

    def __call__(self, h):
        return h @ self.weight.T


@pytest.fixture
def gate(mlx, monkeypatch, tmp_path):
    """Two scored runs, ref.safetensors and build.safetensors, and a function that runs the gate's command line."""
    gate = script("glimmer_gate")
    config = SimpleNamespace(vocab_size=800, hidden_size=8, rms_norm_eps=1e-5, num_hidden_layers=0, output_multiplier=1.0,
                             final_logit_softcapping=30.0)
    language = SimpleNamespace(RMSNormNoScale=lambda eps: lambda h: h)
    monkeypatch.setattr(gate, "engine", lambda: (language, SimpleNamespace(from_dict=lambda d: config)))
    monkeypatch.setattr(gate, "nn", SimpleNamespace(**dict.fromkeys(("Embedding", "RMSNorm", "Linear"), lambda *a, **k: None)))
    gate.KINDS.update(bf16=NoLayers, mlx=NoLayers)

    def run(*argv):
        monkeypatch.setattr(sys, "argv", ["glimmer_gate.py", *map(str, argv)])
        gate.main()

    panel, tokenizer, _ = write_text_panel(
        tmp_path, {"prose": {"wiki": 400}, "multilingual": {"he": 100, "ru": 100, "ar": 100, "zh": 100}})
    for name, kind in (("ref", "bf16"), ("build", "mlx")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "config.json").write_text('{"text_config": {}}')
        (tmp_path / name / "tokenizer.json").write_bytes(tokenizer.read_bytes())
        run("hidden", kind, tmp_path / name, "--panel", panel, "--windows", 2, "--length", 101, "--out",
            tmp_path / f"{name}.safetensors")
    monkeypatch.chdir(tmp_path)
    return gate, run


COMPARE = ("compare", "bf16", "ref", "ref.safetensors", "mlx", "build", "build.safetensors", "--out", "report.json")


def as_older_run(name):
    """Rewrite a run file as the gate wrote it before it recorded how the windows were chosen."""
    from safetensors import safe_open
    from safetensors.numpy import save_file

    with safe_open(name, "np") as fh:
        arrays, metadata = {k: fh.get_tensor(k) for k in fh.keys()}, fh.metadata()
    save_file(arrays, name, metadata={k: metadata[k] for k in ("domains", "kind", "dir", "batch", "seconds")})


def test_gate_report_names_the_selection_and_counts_every_source(gate, capsys):
    gate, run = gate
    run(*COMPARE)
    report = json.loads(Path("report.json").read_text())
    assert report["selection"] == gate.SELECTION != gate.FIRST_TOKENS
    assert report["sources"] == {"prose": {"wiki": 200}, "multilingual": {"he": 50, "ru": 50, "ar": 50, "zh": 50}}
    assert report["all"]["positions"] == 400 and report["all"]["kl_mean"] > 0
    assert {d: s["positions"] for d, s in report["domains"].items()} == {"prose": 200, "multilingual": 200}
    assert "warning" not in capsys.readouterr().err


def test_gate_compares_two_older_runs_with_a_warning(gate, capsys):
    gate, run = gate
    run(*COMPARE)
    new = json.loads(Path("report.json").read_text())
    as_older_run("ref.safetensors")
    as_older_run("build.safetensors")
    run(*COMPARE)
    old = json.loads(Path("report.json").read_text())
    assert old == {**new, "selection": gate.FIRST_TOKENS, "sources": None}
    assert "only the first tokens of each domain" in capsys.readouterr().err


@pytest.mark.parametrize("older", ["ref.safetensors", "build.safetensors"])
def test_gate_refuses_runs_with_different_selections_before_loading_a_head(older, gate, monkeypatch):
    gate, run = gate
    as_older_run(older)
    monkeypatch.setattr(gate, "head_of", lambda *args: pytest.fail("a head was loaded"))
    with pytest.raises(SystemExit) as stop:
        run(*COMPARE)
    assert all(word in stop.value.code for word in ("ref.safetensors", "build.safetensors", gate.SELECTION,
                                                    gate.FIRST_TOKENS, "Run hidden again"))
    assert not Path("report.json").exists()


def test_panel_rows_name_their_language_or_dataset(mlx, monkeypatch, tmp_path):
    from tokenizers import Tokenizer, models, pre_tokenizers

    class Rows:
        def __init__(self, name, config, split, revision):
            self.text = " ".join([config or name] * 40)

        def __len__(self):
            return 60200

        def __getitem__(self, index):
            return {"text": self.text, "prompt": self.text, "canonical_solution": "", "target": self.text,
                    "system": "SYSTEM: You are helpful. -" + self.text, "chat": ""}

    monkeypatch.setitem(sys.modules, "datasets", SimpleNamespace(load_dataset=Rows))
    module = script("glimmer_panel")
    monkeypatch.setattr(module, "HfApi", lambda: SimpleNamespace(dataset_info=lambda name: SimpleNamespace(sha="0" * 40)))
    monkeypatch.setattr(sys, "argv", ["glimmer_panel.py", str(tmp_path / "panel.jsonl")])
    module.main()
    header, *rows = map(json.loads, (tmp_path / "panel.jsonl").read_text().splitlines())
    assert set(header) == {"sources", "excluded_rows", "exclude"}
    assert all(set(r["text"].split()) == {r["source"]} for r in rows)
    kept = {"prose": {"wikitext-2-raw-v1": 2000}, "code": {"evalplus/humanevalplus": 164},
            "multilingual": dict.fromkeys(module.LANGS, 60), "tools": {"glaiveai/glaive-function-calling-v2": 120}}
    assert Counter((r["domain"], r["source"]) for r in rows) == {(d, s): n for d, v in kept.items() for s, n in v.items()}

    words = [s for v in kept.values() for s in v]
    tokenizer = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="?"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    ids, labels, sources = script("glimmer_gate").panel_ids(tmp_path / "panel.jsonl", tmp_path / "tokenizer.json", 8, 512)
    counts = Counter(words[i] for i in ids[:, 1:].reshape(-1).tolist())
    assert {d: {s: counts[s] for s in v} for d, v in kept.items()} == sources
    assert set(sources["multilingual"].values()) == {511}


# ---------------------------------------------------------------------------
# The checksum lists beside the receipts.
# ---------------------------------------------------------------------------


def test_receipt_checksum_lists_match_the_files_beside_them():
    lists = [p for p in sorted(RECEIPTS.rglob("*")) if p.name in ("SHA256SUMS", "files.sha256")]
    assert lists
    wrong = []
    for path in lists:
        for line in path.read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            file = path.parent / name
            if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                wrong.append(f"{path.relative_to(RECEIPTS)}: {name}")
    assert wrong == []


# ---------------------------------------------------------------------------
# The commands and links in the benchmark README and the quantization pages.
# ---------------------------------------------------------------------------

COMMAND_PAGES = ["benchmarks/README.md", *(f"docs/quant/{p.name}" for p in sorted((ROOT / "docs/quant").glob("*.md"))),
                 "docs/quant/recipes/deepseek-1214-spark/README.md"]
LINK_PAGES = ["benchmarks/README.md", *(str(p.relative_to(ROOT)) for where in ("docs/quant", "experiments")
                                        for p in sorted((ROOT / where).rglob("*.md")))]


def prose(page):
    """A page without its code blocks."""
    return re.sub(r"^```.*?^```", "", page.read_text(), flags=re.M | re.S)


def commands(page):
    """The Python and myron commands of a page as (directory, words), from its shell blocks and its inline code.

    They run from the repository root, or from where a "cd myron/..." earlier in the block went. What follows a cd into
    another checkout is left out.
    """
    lines = [(ROOT, code) for code in re.findall(r"`([^`\n]+)`", prose(page))]
    for block in re.findall(r"^```(?:bash|sh)\n(.*?)^```", page.read_text(), re.M | re.S):
        at = ROOT
        for line in block.replace("\\\n", " ").splitlines():
            if moved := re.match(r"cd (\S+)", line):
                at = ROOT / moved[1].partition("/")[2] if re.match(r"myron(/|$)", moved[1]) else None
            if at:
                lines.append((at, line))
    for at, line in lines:
        if re.match(r"\s*(\w+=\S+ )*(python3?|myron|drinkme) ", line):
            yield at, shlex.split(line, comments=True)


def program(at, words):
    """The file of this repository that a command runs, and its arguments. None when it runs something else."""
    while re.match(r"\w+=", words[0]):
        words = words[1:]
    interpreter, *words = words
    if not interpreter.startswith("python"):
        return None
    while words[0] in ("-u", "-I"):
        words = words[1:]
    if words[0] == "-m" and words[1].split(".")[0] in ("myron", "drinkme"):
        return ROOT / (words[1].replace(".", "/") + ".py"), words[2:]
    # A bare file name in the text belongs to the directory that the text is about.
    if words[0].startswith("-") or (at == ROOT and "/" not in words[0]):
        return None
    return at / words[0], words[1:]


def options(path):
    """The options a script's parsers define, and those they require, read from its source."""
    known, required = {"-h", "--help"}, []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_argument":
            names = {a.value for a in node.args if isinstance(a, ast.Constant) and str(a.value).startswith("-")}
            known |= names
            if names and any(k.arg == "required" and getattr(k.value, "value", None) is True for k in node.keywords):
                required.append(names)
    return known, required


@pytest.mark.parametrize("page", COMMAND_PAGES)
def test_documented_commands_name_files_and_options_that_exist(page):
    wrong = []
    for at, words in commands(ROOT / page):
        paths = [w.rpartition("=")[2] for before, w in zip(["", *words], words) if not before.startswith("--out")]
        missing = [p for p in paths if at == ROOT and not (ROOT / p).exists() and re.match(
            r"(benchmarks|docs|experiments|myron|recipes|results|scripts|src|tests|tools)/", p + "/")]
        file, given = program(at, words) or (None, [])
        if file and file.is_file():
            known, required = options(file)
            given = {w.partition("=")[0] for w in given if re.match(r"--?[a-z]", w)}
            missing += sorted(given - known) + [" or ".join(names) for names in required if not given & names]
        elif file:
            missing.append(str(file))
        if missing:
            wrong.append((" ".join(words), missing))
    assert wrong == []


def test_command_check_reads_the_pages():
    found = Counter(page for page in COMMAND_PAGES for _ in commands(ROOT / page))
    assert found["benchmarks/README.md"] >= 6 and found["docs/quant/README.md"] >= 4 and found["docs/quant/w8-refit.md"] >= 12


@pytest.mark.parametrize("page", LINK_PAGES)
def test_relative_links_resolve(page):
    page, broken = ROOT / page, []
    for target in re.findall(r"\]\(([^)\s]+)\)", prose(page)):
        if re.match(r"[a-z]+:", target):
            continue
        name, _, anchor = target.partition("#")
        file = page.parent / name if name else page
        if not file.exists():
            broken.append(target)
        elif anchor and file.suffix == ".md":
            titles = re.findall(r"^#+ (.+)$", prose(file), re.M)
            if anchor not in {re.sub(r"[^\w\- ]", "", t.lower()).replace(" ", "-") for t in titles}:
                broken.append(target)
    assert broken == []


@pytest.mark.parametrize("page, checker", [("execution.md", "check_expert_floors.py"),
                                           ("layer-frontier.md", "check_layer_frontier.py"),
                                           ("trellis-k4.md", "report_trellis_k4.py")])
def test_documented_old_sources_are_the_ones_the_checkers_pin(page, checker):
    def git(*words):
        return subprocess.run(["git", *words], cwd=ROOT, capture_output=True)

    if shutil.which("git") is None or git("rev-parse", "--is-shallow-repository").stdout != b"false\n":
        pytest.skip("needs a checkout with its history")
    [source] = re.findall(r"git show (\S+) >", (ROOT / "docs/quant" / page).read_text())
    shown = git("show", source)
    assert shown.returncode == 0, shown.stderr.decode()
    assert hashlib.sha256(shown.stdout).hexdigest() in (TOOLS / checker).read_text()
