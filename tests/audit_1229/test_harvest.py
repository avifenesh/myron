"""Audit 2026-12-29, area harvest: what a paid call leaves behind, what the receipt counts, and which JSONL rows load.

The real harvester, client, readers and myron harvest, with a small teacher in place of the paid API.
"""

from __future__ import annotations

import contextlib
import http.server
import io
import itertools
import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import myron
import myron.harvester as hv
from myron import cli
from myron.data import build_eval_slices, load_jsonl_rows

README = Path(myron.__file__).resolve().parents[1] / "README.md"
SOLVED = "<think>" + "a " * 30 + "</think>391"


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


def _cached(path):
    """The records of a cache, one per line feed. str.splitlines() would also split inside a text."""
    return [json.loads(line) for line in path.read_bytes().split(b"\n") if line.strip()] if path.exists() else []


def _items(n):
    return [hv.HarvestItemSpec(f"t{i}", "general", "sys", f"question {i}?") for i in range(n)]


def _is_compaction(messages):
    return messages[0]["content"].startswith("You are compacting")


def _ends_with_391(spec, text):
    return text.endswith("391"), {}


class Teacher:
    """reply(messages, cancel_event) gives the text of a call. calls has the prompt of every call made, paid of every one that came back."""

    model_cascade = ("teacher",)

    def __init__(self, reply):
        self.reply, self.calls, self.paid = reply, [], []

    def complete(self, messages, *, cancel_event=None, **_):
        self.calls.append(messages[1]["content"])
        text = self.reply(messages, cancel_event)
        self.paid.append(messages[1]["content"])
        return hv.ChatCompletionResult(
            content=text, model_used="teacher", prompt_tokens=10, completion_tokens=100, latency_ms=5.0
        )


def _harvest(reply, items=1, *, cache=None, verifier=_ends_with_391, diagnostic=lambda *a: "retry", hint=None, **policy):
    teacher = Teacher(reply)
    settings = hv.HarvestPolicyConfig(**({"max_concurrency": 1, "temperature_ladder": (0.0, 0.25)} | policy))
    run = hv.VerifiedDistillHarvester(teacher, verifier, diagnostic, policy=settings, oracle_hint_fn=hint)
    traces, receipt = run.harvest(_items(items) if isinstance(items, int) else items, cache_jsonl=cache)
    return SimpleNamespace(traces=traces, receipt=receipt, calls=teacher.calls)


# L6-3: an item whose optional step or worker raised keeps its answer and its cost.


@pytest.mark.parametrize("broken", ["call", "verifier"])
def test_l6_3_a_verified_trace_survives_a_failing_compaction(tmp_path, broken):
    def reply(messages, cancel):
        if not _is_compaction(messages):
            return SOLVED
        if broken == "call":
            raise RuntimeError("Harvest cascade exhausted (['small']); last error: HTTP 429 on small")
        return "<think>one two three four</think>391"

    def verifier(spec, text):
        if "one two" in text:
            raise TimeoutError("the sandbox timed out")
        return _ends_with_391(spec, text)

    cache = tmp_path / "cache.jsonl"
    first = _harvest(reply, 3, cache=cache, verifier=verifier, cot_max_words=20)
    r, paid = first.receipt, 3 if broken == "call" else 6
    assert (r.verified_admitted, r.deferred_by_deadline_or_budget, r.cot_compacted_count) == (3, 0, 0)
    assert (r.total_api_calls, r.total_completion_tokens, r.total_prompt_tokens) == (paid, 100 * paid, 10 * paid)
    why = "HTTP 429 on small" if broken == "call" else "TimeoutError: the sandbox timed out"
    assert all(t.response == SOLVED and why in t.failed_attempts[-1] for t in first.traces)
    assert r.step_errors == {"compaction": 3}
    assert [d["response"] for d in _cached(cache)] == [SOLVED] * 3
    # The answers are not paid for again. Only the compaction is, and each trace says why it failed last.
    again = _harvest(reply, 3, cache=cache, verifier=verifier, cot_max_words=20)
    assert len(again.calls) == 3 and all("Verified solution to compact" in c for c in again.calls)
    assert again.receipt.verified_admitted == 3 and [len(t.failed_attempts) for t in again.traces] == [1, 1, 1]
    working = _harvest(lambda *a: "<think>a short linear derivation</think>391", 3, cache=cache, cot_max_words=20)
    assert working.receipt.cot_compacted_count == 3 and working.receipt.step_errors == {}


def test_l6_3_the_ladder_goes_on_after_a_diagnostic_that_raises(tmp_path):
    turns = {}

    def reply(messages, cancel):
        prompt = messages[1]["content"]
        turns[prompt] = turns.get(prompt, 0) + 1
        return SOLVED if prompt == "question 0?" and turns[prompt] == 2 else "5"

    def diagnostic(spec, text, meta):
        return meta["expected"]

    cache = tmp_path / "cache.jsonl"
    run = _harvest(reply, 2, cache=cache, diagnostic=diagnostic)
    solved, rejected = run.traces
    assert solved.verified and solved.solved_at_turn == 2 and solved.api_calls == 2
    assert rejected.provenance == "rejected_unsolved" and rejected.failed_attempts[:2] == ("5", "5")
    assert "turn_1_diagnostic_error:KeyError: 'expected'" in rejected.failed_attempts
    r = run.receipt
    assert (r.deferred_by_deadline_or_budget, r.total_api_calls, r.total_completion_tokens) == (0, 4, 400)
    assert r.step_errors == {"diagnostic": 2}
    assert _harvest(reply, 2, cache=cache, diagnostic=diagnostic).calls == []


@pytest.mark.parametrize("reply", ["wrong", "cut"])
def test_a_rejection_stands_only_while_the_diagnostic_is_broken(tmp_path, reply):
    class Client(Teacher):
        def complete(self, messages, **kw):
            res = super().complete(messages, **kw)
            return replace(res, cutoff_reason="length") if reply == "cut" and res.content == "5" else res

    def run(diagnostic):
        client = Client(lambda messages, cancel: SOLVED if "try 17*23" in messages[-1]["content"] else "5")
        policy = hv.HarvestPolicyConfig(max_concurrency=1, temperature_ladder=(0.0, 0.25))
        harvester = hv.VerifiedDistillHarvester(client, lambda spec, text: (text == SOLVED, {"got": text}), diagnostic, policy=policy)
        (trace,), _ = harvester.harvest(_items(1), cache_jsonl=tmp_path / "cache.jsonl")
        return trace, len(client.calls)

    def broken(spec, text, meta):
        raise FileNotFoundError("objdump")

    def working(spec, text, meta):
        assert text == "5"
        return f"try 17*23 {meta['max_tokens'] if reply == 'cut' else meta['got']}"

    trace, calls = run(broken)
    assert trace.provenance == "rejected_unsolved" and calls == 2
    assert run(broken) == (trace, 0)
    trace, calls = run(working)
    assert trace.verified and trace.solved_at_turn == 2 and calls == 2


def test_l6_3_a_hint_that_raises_is_a_failed_attempt(tmp_path):
    def reply(messages, cancel):
        return SOLVED if "Verification Hint" in messages[1]["content"] else "5"

    def broken(spec):
        raise FileNotFoundError("objdump")

    def run(hint):
        return _harvest(reply, cache=tmp_path / "cache.jsonl", hint=hint, fallback_policy="oracle_guided_teacher")

    first = run(broken)
    assert first.traces[0].provenance == "rejected_unsolved" and first.receipt.total_api_calls == 2
    assert first.traces[0].failed_attempts == ("5", "5", "guided_hint_error:FileNotFoundError: objdump")
    # The same hint raises again: no call is paid for, and the cache does not stop the run.
    assert run(broken).calls == []
    solved = run(lambda spec: "17*23=391")
    assert len(solved.calls) == 3 and solved.traces[0].provenance == "oracle_guided_teacher_derivation"


def test_l6_3_a_hint_that_worked_before_stops_the_run_before_any_call(tmp_path):
    def broken(spec):
        raise FileNotFoundError("objdump")

    def run(hint):
        return _harvest(lambda *a: "5", cache=tmp_path / "cache.jsonl", hint=hint, fallback_policy="oracle_guided_teacher")

    assert run(lambda spec: "17*23=391").receipt.rejected_unsolved == 1
    with pytest.raises(RuntimeError, match="item 't0' in .*FileNotFoundError: objdump"):
        run(broken)


@pytest.mark.parametrize("step", ["turn_1", "guided"])
def test_l6_3_a_verifier_that_raises_leaves_the_reply_and_the_reason(tmp_path, step):
    def reply(messages, cancel):
        return "5" if step == "guided" and "Verification Hint" not in messages[1]["content"] else SOLVED

    def verifier(spec, text):
        if text == SOLVED:
            raise TimeoutError("the sandbox timed out")
        return False, {}

    policy = {"temperature_ladder": (0.0,), "fallback_policy": "oracle_guided_teacher"} if step == "guided" else {"temperature_ladder": (0.0,)}
    run = _harvest(reply, cache=tmp_path / "cache.jsonl", verifier=verifier, hint=lambda spec: "17*23=391", **policy)
    (trace,) = run.traces
    assert trace.provenance == "rejected_unsolved" and trace.api_calls == len(run.calls)
    assert SOLVED in trace.failed_attempts and trace.failed_attempts[-1] == f"{step}_verifier_error:TimeoutError: the sandbox timed out"
    assert run.receipt.step_errors == {"verifier": 1}


def test_l6_3_parallel_samples_survive_a_verifier_that_raises():
    def broken(spec, text):
        raise TimeoutError("the sandbox timed out")

    run = _harvest(lambda *a: SOLVED, verifier=broken, temperature_ladder=(0.0,), parallel_turn1_samples=2)
    assert run.receipt.call_failed == 0 and run.receipt.rejected_unsolved == 1
    # Both samples came back, so both are paid for.
    assert (run.traces[0].api_calls, run.traces[0].completion_tokens) == (2, 200) and run.traces[0].failed_attempts[0] == SOLVED


def test_l6_3_a_worker_error_is_recorded_with_its_cost(tmp_path):
    def run(bad):
        class Client(Teacher):
            def record_verify_outcome(self, model, passed):
                if bad and len(self.calls) == 2:
                    raise ZeroDivisionError("no rate yet")

        client = Client(lambda *a: "5" if bad else SOLVED)
        policy = hv.HarvestPolicyConfig(max_concurrency=1, temperature_ladder=(0.0, 0.25))
        harvester = hv.VerifiedDistillHarvester(client, _ends_with_391, lambda *a: "retry", policy=policy)
        (trace,), receipt = harvester.harvest(_items(1), cache_jsonl=tmp_path / "cache.jsonl")
        return trace, receipt, client.calls

    trace, receipt, _ = run(bad=True)
    assert trace.provenance == "call_failed" and trace.failed_attempts == ("5", "turn_2_error:ZeroDivisionError: no rate yet")
    assert (receipt.call_failed, receipt.deferred_by_deadline_or_budget) == (1, 0)
    assert receipt.total_completion_tokens == 200 and receipt.total_api_calls == 2
    # It gave no verdict, so the next run asks again.
    trace, receipt, calls = run(bad=False)
    assert trace.verified and len(calls) == 1


def test_l6_3_an_item_that_is_cut_reports_the_calls_it_paid_for(tmp_path):
    def reply(messages, cancel):
        if len(messages) == 2:
            return "5"
        if not cancel.wait(20):
            raise AssertionError("the call was not cancelled")
        raise InterruptedError("cancelled")

    cache = tmp_path / "cache.jsonl"
    run = _harvest(reply, cache=cache, deadline_seconds=0.6)
    r = run.receipt
    assert r.stopped_reason == "deadline" and r.deferred_by_deadline_or_budget == 1
    assert (r.total_api_calls, r.total_completion_tokens) == (1, 100) and r.session_api_calls == 1
    assert run.traces[0].provenance == "deferred_by_control_or_deadline" and _cached(cache) == []
    assert _harvest(lambda *a: SOLVED, cache=cache).receipt.verified_admitted == 1


def test_l6_3_a_rejected_recompaction_is_counted(tmp_path):
    cache = tmp_path / "cache.jsonl"
    assert _harvest(lambda *a: SOLVED, cache=cache).receipt.total_api_calls == 1
    run = _harvest(lambda *a: "<think>too short</think>5", cache=cache, cot_max_words=20)
    assert run.traces[0].response == SOLVED and not run.traces[0].cot_compacted
    assert (run.receipt.total_api_calls, run.receipt.total_completion_tokens) == (2, 200)
    # What it cost stays in the cache.
    assert _harvest(lambda *a: "5", cache=cache).receipt.total_api_calls == 2


# L6-8: an interrupt stops the calls, and every trace that was paid for and finished is in the cache.


def test_l6_8_an_interrupt_stops_the_calls_and_keeps_what_finished(tmp_path):
    interrupted_at = []

    def reply(messages, cancel):  # like a call without streaming, this one cannot be cut
        time.sleep(0.05)
        if len(teacher.calls) >= 5 and not interrupted_at:
            interrupted_at.append(len(teacher.calls))
            signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
            time.sleep(0.1)
        return SOLVED

    cache = tmp_path / "cache.jsonl"
    teacher = Teacher(reply)
    policy = hv.HarvestPolicyConfig(max_concurrency=3, live_status_path=tmp_path / "status.json")
    run = hv.VerifiedDistillHarvester(teacher, _ends_with_391, lambda *a: "retry", policy=policy)
    with pytest.raises(KeyboardInterrupt):
        run.harvest(_items(40), cache_jsonl=cache)
    assert len(teacher.calls) <= interrupted_at[0] + 2 * 3
    assert sorted(d["prompt"] for d in _cached(cache)) == sorted(teacher.paid) == sorted(teacher.calls)
    assert json.loads((tmp_path / "status.json").read_text())["state"] == "interrupted"
    # The same harvester goes on from there and asks each question once.
    assert run.harvest(_items(40), cache_jsonl=cache)[1].verified_admitted == 40
    assert sorted(teacher.calls) == sorted(i.user_prompt for i in _items(40))


@pytest.fixture
def server():
    """An API on localhost. Solve calls stream their thoughts, if any, and answer at once. Compaction calls stream for up to
    8 s, as a slow model does, unless `compacted` has an answer for them. A call that wants no stream takes `seconds`."""
    state = SimpleNamespace(solved=[], compacting=0, thoughts=[], deltas=[SOLVED], compacted=None, asked=[], seconds=0.0)
    lock = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, delta, kind="content"):
            self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {kind: delta}}]}).encode() + b"\n\n")
            self.wfile.flush()

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            messages = request["messages"]
            state.asked.append(("compact" if _is_compaction(messages) else "solve", request["model"]))
            if not request.get("stream"):
                time.sleep(state.seconds)
                reply = {"choices": [{"message": {"content": SOLVED}, "finish_reason": "stop"}],
                         "usage": {"prompt_tokens": 10, "completion_tokens": 100}}
                body = json.dumps(reply).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            try:
                if _is_compaction(messages) and state.compacted:
                    self._send(state.compacted)
                elif _is_compaction(messages):
                    with lock:
                        state.compacting += 1
                    for _ in range(160):
                        self._send("word ")
                        time.sleep(0.05)
                else:
                    for thought in state.thoughts:
                        self._send(thought, "reasoning_content")
                    for delta in state.deltas:
                        self._send(delta)
                    with lock:
                        state.solved.append(messages[1]["content"])
            except (BrokenPipeError, ConnectionResetError):
                pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    state.url = f"http://127.0.0.1:{srv.server_port}/v1"
    yield state
    srv.shutdown()
    srv.server_close()


@pytest.mark.parametrize(("signum", "codes"), [(signal.SIGINT, (130, -signal.SIGINT)), (signal.SIGTERM, (143,))])
def test_l6_8_the_command_keeps_verified_answers_when_it_is_stopped(tmp_path, server, signum, codes):
    rows = _jsonl(tmp_path / "in.jsonl", [{"id": f"t{i}", "prompt": f"question {i}?"} for i in range(10)])
    command = [
        "harvest", "--input-jsonl", str(rows), "--output-jsonl", str(tmp_path / "out.jsonl"), "--api-key-env", "AUDIT_KEY",
        "--base-url", server.url, "--concurrency", "2",
    ]
    env = os.environ | {"AUDIT_KEY": "x", "PYTHONPATH": str(README.parent)}
    with (tmp_path / "log").open("w") as log:
        process = subprocess.Popen(
            [sys.executable, "-m", "myron.cli", *command, "--cot-max-words", "20"], env=env, cwd=README.parent, stdout=log, stderr=log
        )
    try:
        until = time.monotonic() + 90
        while server.compacting < 2:
            assert process.poll() is None and time.monotonic() < until, (tmp_path / "log").read_text()
            time.sleep(0.05)
        solved = list(server.solved)
        process.send_signal(signum)
        process.wait(timeout=30)
    finally:
        process.kill()
        process.wait()
    # Two verified answers were being compacted. They are kept, and nothing else was asked.
    kept = [(d["prompt"], d["verified"], d["response"]) for d in _cached(tmp_path / "out.cache.jsonl")]
    assert len(solved) == 2 and sorted(kept) == [(p, True, SOLVED) for p in sorted(solved)]
    assert server.solved == solved and process.returncode in codes


@pytest.fixture
def silent_server():
    """A server that takes a request and never answers, as one with a long queue does."""
    with socket.create_server(("127.0.0.1", 0)) as listener:
        listener.settimeout(90)
        yield SimpleNamespace(url=f"http://127.0.0.1:{listener.getsockname()[1]}/v1", accept=listener.accept)


@pytest.mark.parametrize("client", ["silent server", "client that never looks"])
def test_the_end_of_a_harvest_does_not_wait_for_a_call(silent_server, client):
    if client == "silent server":
        teacher = hv.OpenAICompatibleHarvestClient(silent_server.url, "key", "teacher")
    else:
        teacher = Teacher(lambda *a: time.sleep(20))
    policy = hv.HarvestPolicyConfig(max_concurrency=2, deadline_seconds=0.5)
    start = time.monotonic()
    traces, receipt = hv.VerifiedDistillHarvester(teacher, _ends_with_391, lambda *a: "retry", policy=policy).harvest(_items(4))
    assert time.monotonic() - start < 8 and receipt.stopped_reason == "deadline"
    # The two calls that were out count, with their prompts.
    asked = (len("sys") + len("question 0?")) // 4
    assert receipt.deferred_by_deadline_or_budget == 4
    assert (receipt.total_api_calls, receipt.total_prompt_tokens, receipt.total_completion_tokens) == (2, 2 * asked, 0)


class _Plain(Teacher):
    """A client with the arguments that every client has, and no others."""

    def complete(self, messages, *, temperature, max_tokens, enable_thinking, top_logprobs=None):
        return super().complete(messages)


@pytest.mark.parametrize("end", ["deadline", "stop", "interrupt"])
@pytest.mark.parametrize("client", ["no cancel_event", "no streaming", "log-probabilities"])
def test_an_answer_that_comes_in_one_piece_is_waited_for(tmp_path, server, client, end):
    """It cannot be cut, and it is paid for."""
    server.seconds = 1.8
    control, cache, policy = tmp_path / "control.json", tmp_path / "cache.jsonl", {"max_concurrency": 2, "hedge_after_s": 0.0}
    if client == "no cancel_event":
        teacher = _Plain(lambda *a: time.sleep(server.seconds) or SOLVED)
        asked = teacher.calls
    else:
        teacher = hv.OpenAICompatibleHarvestClient(server.url, "key", "teacher", use_streaming=client != "no streaming")
        asked = server.asked
        policy |= {"top_logprobs": 5, "enable_teacher_thinking": False} if client == "log-probabilities" else {}
    if end == "deadline":
        policy["deadline_seconds"] = 0.4
    else:
        interrupt = lambda: signal.pthread_kill(threading.main_thread().ident, signal.SIGINT)
        threading.Timer(0.4, interrupt if end == "interrupt" else lambda: control.write_text('{"action": "stop"}')).start()

    def harvest(**policy):
        settings = hv.HarvestPolicyConfig(**policy)
        return hv.VerifiedDistillHarvester(teacher, _ends_with_391, lambda *a: "retry", policy=settings).harvest(_items(6), cache)[1]

    if end == "interrupt":
        with pytest.raises(KeyboardInterrupt):
            harvest(**policy, control_path=control)
    else:
        receipt = harvest(**policy, control_path=control)
        assert (receipt.verified_admitted, receipt.total_api_calls, receipt.total_completion_tokens) == (2, 2, 200)
    assert len(asked) == len(_cached(cache)) == 2
    server.seconds = 0.0
    assert harvest(**policy | {"deadline_seconds": 0.0}).verified_admitted == len(asked) == 6


def test_a_second_interrupt_leaves_such_an_answer(tmp_path):
    main, before = threading.main_thread().ident, set(threading.enumerate())
    for seconds in (0.4, 1.4):
        threading.Timer(seconds, signal.pthread_kill, (main, signal.SIGINT)).start()
    run = hv.VerifiedDistillHarvester(_Plain(lambda *a: time.sleep(25)), _ends_with_391, lambda *a: "retry",
                                      policy=hv.HarvestPolicyConfig(max_concurrency=2))
    start = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        run.harvest(_items(4), tmp_path / "cache.jsonl")
    assert 1.2 < time.monotonic() - start < 8
    # Python waits for the threads of a pool when it ends, so none of them may wait for the answer either.
    until = time.monotonic() + 8
    while any(not t.daemon for t in set(threading.enumerate()) - before) and time.monotonic() < until:
        time.sleep(0.05)
    assert time.monotonic() < until


@pytest.mark.parametrize("chunks", [1, 5])
def test_a_call_that_is_cut_counts_with_a_few_words_too(silent_server, chunks):
    """The server goes silent after them."""

    def serve():
        connection, _ = silent_server.accept()
        connection.recv(65536)
        connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
        for _ in range(chunks):
            connection.sendall(b"data: " + json.dumps({"choices": [{"delta": {"reasoning_content": "four"}}]}).encode() + b"\n\n")
            time.sleep(0.02)
        until.wait(30)

    until = threading.Event()
    threading.Thread(target=serve, daemon=True).start()
    teacher = hv.OpenAICompatibleHarvestClient(silent_server.url, "key", "teacher")
    policy = hv.HarvestPolicyConfig(max_concurrency=1, deadline_seconds=0.8)
    _, receipt = hv.VerifiedDistillHarvester(teacher, _ends_with_391, lambda *a: "retry", policy=policy).harvest(_items(1))
    until.set()
    assert receipt.stopped_reason == "deadline" and receipt.total_api_calls == 1 and receipt.total_completion_tokens >= 1


TOKEN = b"data: " + json.dumps({"choices": [{"delta": {"content": "391"}}]}).encode() + b"\n\n"


@pytest.mark.parametrize("line", [b": keep-alive\n\n", TOKEN], ids=["a comment", "its first token"])
def test_a_call_counts_when_the_first_line_after_the_cut_ends_it(silent_server, line):
    """The server had the prompt. Some send comments while a request is in the queue."""

    def serve():
        connection, _ = silent_server.accept()
        connection.recv(65536)
        connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
        run._stop_now_event.wait(30)
        with contextlib.suppress(OSError):
            connection.sendall(line)
        connection.close()

    threading.Thread(target=serve, daemon=True).start()
    teacher = hv.OpenAICompatibleHarvestClient(silent_server.url, "key", "teacher")
    policy = hv.HarvestPolicyConfig(max_concurrency=1, deadline_seconds=0.6)
    run = hv.VerifiedDistillHarvester(teacher, _ends_with_391, lambda *a: "retry", policy=policy)
    receipt = run.harvest(_items(1))[1]
    asked = (len("sys") + len("question 0?")) // 4
    assert (receipt.stopped_reason, receipt.total_api_calls, receipt.total_prompt_tokens) == ("deadline", 1, asked)


@pytest.mark.parametrize("answer, counts", [
    (b"", 1),
    (b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n", 1),
    (b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\n\r\n", 0),
    (None, 0),
], ids=["silence", "headers only", "an error", "no server"])
@pytest.mark.parametrize("streams", [True, False], ids=["stream", "one piece"])
def test_a_call_that_its_own_timeout_ends_counts_once_the_server_has_it(silent_server, answer, counts, streams):
    def serve():
        connection, _ = silent_server.accept()
        connection.recv(65536)
        connection.sendall(answer)
        ended.wait(30)
        connection.close()

    ended = threading.Event()
    if answer is not None:
        threading.Thread(target=serve, daemon=True).start()
    else:
        with socket.create_server(("127.0.0.1", 0)) as listener:
            silent_server.url = f"http://127.0.0.1:{listener.getsockname()[1]}/v1"
    teacher = hv.OpenAICompatibleHarvestClient(silent_server.url, "key", "teacher", timeout_s=0.5, max_http_retries=1, use_streaming=streams)
    policy = hv.HarvestPolicyConfig(max_concurrency=1, temperature_ladder=(0.0,))
    receipt = hv.VerifiedDistillHarvester(teacher, _ends_with_391, lambda *a: "retry", policy=policy).harvest(_items(1))[1]
    ended.set()
    asked = (len("sys") + len("question 0?")) // 4
    assert (receipt.call_failed, receipt.total_api_calls, receipt.total_prompt_tokens) == (1, counts, counts * asked)


@pytest.mark.parametrize("streams", [True, False], ids=["stream", "one piece"])
def test_a_call_whose_answer_breaks_off_counts(silent_server, streams):
    """As behind a proxy that drops long answers."""

    def serve():
        connection, _ = silent_server.accept()
        connection.recv(65536)
        connection.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 5000\r\n\r\ndata: {"choices": [{')
        connection.close()

    threading.Thread(target=serve, daemon=True).start()
    teacher = hv.OpenAICompatibleHarvestClient(silent_server.url, "key", "teacher", max_http_retries=1, use_streaming=streams)
    policy = hv.HarvestPolicyConfig(max_concurrency=1, temperature_ladder=(0.0,))
    receipt = hv.VerifiedDistillHarvester(teacher, _ends_with_391, lambda *a: "retry", policy=policy).harvest(_items(1))[1]
    asked = (len("sys") + len("question 0?")) // 4
    assert (receipt.call_failed, receipt.total_api_calls, receipt.total_prompt_tokens) == (1, 1, asked)


@pytest.mark.parametrize("hedge_after_s", [0.0, 0.2])
def test_a_straggler_is_cut_when_its_answer_comes_in_one_piece(tmp_path, hedge_after_s):
    """A stop waits for such an answer, but here somebody asked for the worker."""

    class Whole(Teacher):
        use_streaming = False

    def reply(messages, cancel):
        time.sleep(20 if messages[1]["content"] == "question 0?" else 0.05)
        return SOLVED

    control = tmp_path / "control.json"
    threading.Timer(1.0, lambda: control.write_text('{"action": "cancel_stragglers", "straggler_cutoff_s": 0.5}')).start()
    policy = hv.HarvestPolicyConfig(max_concurrency=2, control_path=control, hedge_after_s=hedge_after_s)
    run = hv.VerifiedDistillHarvester(Whole(reply), _ends_with_391, lambda *a: "retry", policy=policy)
    start = time.monotonic()
    receipt = run.harvest(_items(4))[1]
    assert time.monotonic() - start < 8
    assert (receipt.verified_admitted, receipt.deferred_by_deadline_or_budget, receipt.stopped_reason) == (3, 1, "completed")
    assert receipt.total_api_calls == 4 + (hedge_after_s > 0) and "n=1" in " ".join(receipt.control_events_applied)


def test_a_heartbeat_that_fails_once_does_not_switch_off_the_deadline():
    beats = itertools.count(1)

    def dashboard(status):
        if next(beats) == 2:
            raise ConnectionError("the dashboard is gone")

    def reply(messages, cancel):
        assert cancel.wait(20), "the call was not cut"
        raise InterruptedError("cancelled")

    policy = hv.HarvestPolicyConfig(max_concurrency=1, deadline_seconds=1.5)
    run = hv.VerifiedDistillHarvester(Teacher(reply), _ends_with_391, lambda *a: "retry", policy=policy, progress_callback=dashboard)
    start = time.monotonic()
    with pytest.warns(UserWarning, match="heartbeat of the harvest raised ConnectionError: the dashboard is gone"):
        _, receipt = run.harvest(_items(2))
    assert receipt.stopped_reason == "deadline" and time.monotonic() - start < 8


def test_a_hedged_harvest_has_no_more_threads_than_calls_and_workers():
    """200 workers have to fit into the 1,024 threads that a container may have."""
    before, peak = threading.active_count(), []

    def reply(messages, cancel):
        time.sleep(0.6)
        peak.append(threading.active_count())
        return SOLVED

    run = _harvest(reply, 8, max_concurrency=8, hedge_after_s=0.2)
    assert run.receipt.hedged_calls_launched == 8 and max(peak) - before <= 2 * 8 + 2 * 8 + 1


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_the_command_ends_soon_after_a_signal_when_the_server_is_silent(tmp_path, silent_server, signum):
    rows = _jsonl(tmp_path / "in.jsonl", [{"id": f"t{i}", "prompt": f"question {i}?"} for i in range(4)])
    command = [
        "harvest", "--input-jsonl", str(rows), "--output-jsonl", str(tmp_path / "out.jsonl"), "--api-key-env", "AUDIT_KEY",
        "--base-url", silent_server.url, "--concurrency", "2", "--status-file", str(tmp_path / "status.json"),
    ]
    env = os.environ | {"AUDIT_KEY": "x", "PYTHONPATH": str(README.parent)}
    process = subprocess.Popen([sys.executable, "-m", "myron.cli", *command], env=env, cwd=README.parent, stderr=subprocess.DEVNULL)
    try:
        connections = [silent_server.accept() for _ in range(2)]
        process.send_signal(signum)
        process.wait(timeout=12)
    finally:
        process.kill()
        process.wait()
    assert process.returncode in (128 + signum, -signum) and len(connections) == 2
    assert json.loads((tmp_path / "status.json").read_text())["state"] == "interrupted"


@pytest.mark.parametrize("endless", [lambda: time.sleep(60), lambda: sum(itertools.count())], ids=["sleep", "loop in C"])
def test_a_process_that_a_verifier_forks_dies_of_sigterm(endless):
    """Process.terminate() is how a grader ends an endless reply, and the reply may have a bare except."""
    before = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        with hv._ending_signals_raise():
            read, write = os.pipe()
            child = os.fork()
            if child == 0:
                try:
                    os.write(write, b"x")
                    endless()
                except BaseException:
                    pass
                os._exit(0)
            os.read(read, 1)
            time.sleep(0.1)
            os.kill(child, signal.SIGTERM)
            until, ended = time.monotonic() + 10, (0, 0)
            while not ended[0] and time.monotonic() < until:
                ended = os.waitpid(child, os.WNOHANG)
                time.sleep(0.02)
            if not ended[0]:
                os.kill(child, signal.SIGKILL)
                os.waitpid(child, 0)
            assert ended[0] and os.waitstatus_to_exitcode(ended[1]) == -signal.SIGTERM
            os.close(read)
            os.close(write)
    finally:
        signal.signal(signal.SIGTERM, before)


@pytest.mark.parametrize("policy", [{"hedge_after_s": 0.2}, {"parallel_turn1_samples": 2}], ids=["hedge", "best of two"])
def test_a_call_that_lost_counts_with_what_it_had_streamed(policy):
    class Streaming(Teacher):
        def complete(self, messages, *, cancel_event=None, progress_hook=None, **_):
            self.calls.append(messages[1]["content"])
            first = len(self.calls) == 1
            progress_hook("teacher", 0)
            if first:
                progress_hook("teacher", 120)
                assert cancel_event.wait(20)
                raise InterruptedError("cancelled")
            time.sleep(0.2)
            return hv.ChatCompletionResult(content=SOLVED, model_used="teacher", prompt_tokens=10, completion_tokens=100)

    settings = hv.HarvestPolicyConfig(max_concurrency=1, **policy)
    run = hv.VerifiedDistillHarvester(Streaming(None), _ends_with_391, lambda *a: "retry", policy=settings)
    (trace,), receipt = run.harvest(_items(1))
    asked = (len("sys") + len("question 0?")) // 4
    assert trace.verified and (trace.api_calls, trace.completion_tokens, trace.prompt_tokens) == (2, 220, 10 + asked)
    assert (receipt.total_api_calls, receipt.session_api_calls, receipt.total_completion_tokens) == (2, 2, 220)


@pytest.mark.parametrize("policy", [{"hedge_after_s": 0.2}, {"parallel_turn1_samples": 2}], ids=["hedge", "best of two"])
@pytest.mark.parametrize("sent", [True, False], ids=["sent", "waits for the rate limit"])
def test_a_call_that_lost_and_does_not_stream_counts_with_its_prompt(policy, sent):
    class Whole(Teacher):
        use_streaming = False

        def complete(self, messages, *, cancel_event=None, progress_hook=None, **_):
            self.calls.append(messages[1]["content"])
            first = len(self.calls) == 1
            if sent or not first:
                progress_hook("teacher", 0)
            time.sleep(20 if first else 0.2)
            return hv.ChatCompletionResult(content=SOLVED, model_used="teacher", prompt_tokens=10, completion_tokens=100)

    settings = hv.HarvestPolicyConfig(max_concurrency=1, **policy)
    start = time.monotonic()
    (trace,), _ = hv.VerifiedDistillHarvester(Whole(None), _ends_with_391, lambda *a: "retry", policy=settings).harvest(_items(1))
    asked = (len("sys") + len("question 0?")) // 4 * sent
    assert trace.verified and (trace.api_calls, trace.completion_tokens, trace.prompt_tokens) == (1 + sent, 100, 10 + asked)
    assert time.monotonic() - start < 8


def test_a_call_that_lost_and_comes_back_later_counts_once():
    """The client does not say when it sends a request. The first answer comes while the second one is compacted."""

    class Whole(Teacher):
        use_streaming = False

        def complete(self, messages, *, cancel_event=None, **_):
            self.calls.append(messages[1]["content"])
            time.sleep((0.9, 0.1, 1.2)[len(self.calls) - 1])
            return hv.ChatCompletionResult(content=SOLVED, model_used="teacher", prompt_tokens=10, completion_tokens=100)

    policy = hv.HarvestPolicyConfig(max_concurrency=1, hedge_after_s=0.3, cot_max_words=5)
    (trace,), _ = hv.VerifiedDistillHarvester(Whole(None), _ends_with_391, lambda *a: "retry", policy=policy).harvest(_items(1))
    assert trace.verified and (trace.api_calls, trace.prompt_tokens, trace.completion_tokens) == (3, 30, 300)


def test_replies_that_the_client_cuts_count_towards_the_token_limit(server):
    server.thoughts = ["a few words "] * 100  # 300 tokens, and the client cuts at 1.35 times the budget
    client = hv.OpenAICompatibleHarvestClient(server.url, "key", "teacher")
    policy = hv.HarvestPolicyConfig(max_concurrency=1, temperature_ladder=(0.0,), thinking_budget_tokens=100, max_total_tokens=400)
    traces, receipt = hv.VerifiedDistillHarvester(client, _ends_with_391, lambda *a: "retry", policy=policy).harvest(_items(8))
    assert receipt.stopped_reason == "token_budget" and receipt.total_api_calls == receipt.session_api_calls == len(server.asked) < 8
    assert 135 < receipt.total_completion_tokens / receipt.total_api_calls < 150 and receipt.p95_call_latency_ms == 0


def test_l6_8_the_signal_handlers_of_the_caller_stay():
    seen = []
    before = signal.signal(signal.SIGTERM, lambda *a: None)
    try:
        own = signal.getsignal(signal.SIGTERM)
        _harvest(lambda *a: seen.append(signal.getsignal(signal.SIGTERM)) or SOLVED)
        assert seen == [own]
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        _harvest(lambda *a: SOLVED)
        assert signal.getsignal(signal.SIGTERM) == signal.SIG_DFL
    finally:
        signal.signal(signal.SIGTERM, before)


def test_l6_8_a_stop_after_a_drain_cuts_a_slow_call(tmp_path):
    control = tmp_path / "control.json"

    def reply(messages, cancel):
        control.write_text('{"action": "drain"}')
        threading.Timer(1.2, control.write_text, ['{"action": "stop"}']).start()
        if cancel.wait(8):
            raise InterruptedError("cancelled")
        return SOLVED

    start = time.monotonic()
    run = _harvest(reply, control_path=control, hedge_after_s=0.6)
    assert run.receipt.stopped_reason == "control_stop" and time.monotonic() - start < 6
    assert len(run.calls) == 1 and run.receipt.deferred_by_deadline_or_budget == 1


def test_l6_8_a_cache_that_cannot_be_opened_stops_the_run_before_any_call(tmp_path):
    teacher = Teacher(lambda *a: SOLVED)
    policy = hv.HarvestPolicyConfig(max_concurrency=2)
    run = hv.VerifiedDistillHarvester(teacher, _ends_with_391, lambda *a: "retry", policy=policy)
    (tmp_path / "read_only").mkdir(mode=0o500)
    with pytest.raises(PermissionError):
        run.harvest(_items(2), cache_jsonl=tmp_path / "read_only" / "cache.jsonl")
    assert teacher.calls == []


def test_l6_8_a_cache_that_cannot_be_written_stops_the_calls(tmp_path, monkeypatch):
    fsync, cache = os.fsync, tmp_path / "cache.jsonl"

    def full(fd):
        if len(_cached(cache)) > 3:
            raise OSError(28, "No space left on device")
        fsync(fd)

    monkeypatch.setattr(os, "fsync", full)
    teacher = Teacher(lambda *a: time.sleep(0.02) or SOLVED)
    policy = hv.HarvestPolicyConfig(max_concurrency=2)
    run = hv.VerifiedDistillHarvester(teacher, _ends_with_391, lambda *a: "retry", policy=policy)
    with pytest.raises(OSError, match="No space left on device"):
        run.harvest(_items(40), cache_jsonl=cache)
    assert len(teacher.calls) <= 4 + 2 * 2


def test_a_trace_that_another_run_is_writing_is_waited_for(tmp_path, recwarn, monkeypatch):
    cache, sleep = tmp_path / "cache.jsonl", time.sleep
    assert _harvest(lambda *a: SOLVED, 3, cache=cache).receipt.verified_admitted == 3
    whole = cache.read_bytes()
    cache.write_bytes(whole[:-40])

    def meanwhile(seconds):
        if cache.stat().st_size < len(whole):
            with cache.open("ab") as f:
                f.write(whole[-40:])
        sleep(seconds)

    monkeypatch.setattr(time, "sleep", meanwhile)
    run = _harvest(lambda *a: SOLVED, 3, cache=cache)
    assert run.calls == [] and cache.read_bytes() == whole and [p.name for p in tmp_path.iterdir()] == ["cache.jsonl"]
    assert not [w for w in recwarn if "half" in str(w.message)]


@pytest.mark.parametrize("last", ["half a line", "no line feed"])
def test_l6_8_a_cache_whose_last_line_was_cut_is_resumed(tmp_path, last):
    cache = tmp_path / "cache.jsonl"
    text = "\u05e9\u05dc\u05d5\u05dd 391"
    assert _harvest(lambda *a: text, 3, cache=cache).receipt.verified_admitted == 3
    lines, cut = cache.read_bytes(), _cached(cache)[-1]["prompt"]  # the workers may finish in any order
    # The first byte of a two-byte letter, or everything but the line feed.
    cache.write_bytes(lines[: lines.rfind("\u05d5".encode()) + 1] if last == "half a line" else lines[:-1])
    if last == "half a line":
        with pytest.warns(UserWarning, match="cache.jsonl.* last line"):
            resumed = _harvest(lambda *a: text, 4, cache=cache)
    else:
        resumed = _harvest(lambda *a: text, 4, cache=cache)
    assert resumed.receipt.verified_admitted == 4
    assert sorted(resumed.calls) == ([cut, "question 3?"] if last == "half a line" else ["question 3?"])
    assert sorted(d["task_id"] for d in _cached(cache)) == ["t0", "t1", "t2", "t3"]


def test_l6_8_a_damaged_line_in_the_middle_still_stops_the_run(tmp_path):
    cache = tmp_path / "cache.jsonl"
    _harvest(lambda *a: SOLVED, 2, cache=cache)
    first, second = cache.read_text().splitlines()
    cache.write_text(first[:50] + "\n" + second + "\n")
    with pytest.raises(ValueError):
        _harvest(lambda *a: SOLVED, 2, cache=cache)


def test_l6_8_a_cancelled_call_does_not_wait_for_its_retry(monkeypatch):
    def urlopen(request, timeout=None):
        raise urllib.error.HTTPError(request.full_url, 429, "slow down", {"Retry-After": "6"}, io.BytesIO(b"rate limit"))

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    cancel = threading.Event()
    threading.Timer(0.2, cancel.set).start()
    client, start = hv.OpenAICompatibleHarvestClient("http://127.0.0.1:9", "key", "teacher"), time.monotonic()
    with pytest.raises(InterruptedError):
        client.complete([{"role": "user", "content": "x"}], temperature=0.0, max_tokens=8, enable_thinking=False, cancel_event=cancel)
    assert time.monotonic() - start < 3


# L7-3: the thinking budget the user gives is the budget.

NEEDS = 700  # reasoning tokens of a solution


@pytest.fixture
def budgeted(monkeypatch):
    """A teacher that needs NEEDS reasoning tokens and solves every third question. A smaller budget cuts its reasoning."""
    state = SimpleNamespace(budgets=[])

    class Client:
        def __init__(self, *, model=("teacher",), **_):
            self.model_cascade = tuple(model)

        def complete(self, messages, *, thinking_budget_tokens=None, cancel_event=None, **_):
            state.budgets.append(thinking_budget_tokens)
            cut = hv._budget_cutoff_reason(thinking_budget_tokens, None, "x" * 3 * NEEDS)
            answer = "391" if int(re.findall(r"\d+", messages[1]["content"])[0]) % 3 == 0 else "5"
            return hv.ChatCompletionResult(
                content=rf"\boxed{{{answer}}}", reasoning_content="x" * 3 * min(NEEDS, thinking_budget_tokens or NEEDS),
                model_used="teacher", completion_tokens=min(NEEDS, thinking_budget_tokens or NEEDS), cutoff_reason=cut,
            )

    monkeypatch.setattr(hv, "OpenAICompatibleHarvestClient", Client)
    state.client = Client
    return state


def test_l7_3_the_command_keeps_the_budget_it_was_given(tmp_path, monkeypatch, budgeted):
    monkeypatch.setenv("AUDIT_KEY", "x")
    rows = _jsonl(tmp_path / "in.jsonl", [{"id": f"t{i}", "prompt": f"question {i}?", "answer": "391"} for i in range(60)])
    assert cli.main([
        "harvest", "--input-jsonl", str(rows), "--output-jsonl", str(tmp_path / "out.jsonl"), "--api-key-env", "AUDIT_KEY",
        "--thinking-budget", "1100", "--boxed-exact", "--concurrency", "1",
    ]) == 0
    receipt = json.loads((tmp_path / "out.receipt.json").read_text())
    assert set(budgeted.budgets) == {1100} and receipt["effective_thinking_budget_final"] == 1100
    assert (receipt["verified_admitted"], receipt["length_cutoffs"], receipt["control_events_applied"]) == (20, 0, [])


def test_l7_3_a_governor_that_is_switched_on_reports_each_cut_and_spares_what_solves(budgeted):
    policy = hv.HarvestPolicyConfig(
        max_concurrency=1, temperature_ladder=(0.0,), thinking_budget_tokens=3000, min_token_yield_floor=0.5
    )
    run = hv.VerifiedDistillHarvester(
        budgeted.client(), lambda spec, text: (text.endswith(r"\boxed{391}"), {}), lambda *a: "retry", policy=policy
    )
    receipt = run.harvest(_items(60))[1]
    assert receipt.verified_admitted == 20 and receipt.length_cutoffs == 0
    steps = [tuple(map(int, re.search(r"yield_governor.*=(\d+)->(\d+)", e).groups())) for e in receipt.control_events_applied]
    assert steps and steps[0][0] == 3000 and all(old > new for old, new in steps)
    assert [new for _, new in steps[:-1]] == [old for old, _ in steps[1:]]
    assert steps[-1][1] == receipt.effective_thinking_budget_final < 1000


# L5-9: rates describe this call of harvest(), and the receipt says how much came from the cache.


def test_l5_9_rates_and_counts_of_a_resumed_harvest(tmp_path):
    def run(n):
        status = tmp_path / "status.json"
        r = _harvest(lambda *a: time.sleep(0.15) or SOLVED, n, cache=tmp_path / "cache.jsonl", live_status_path=status).receipt
        return r, json.loads(status.read_text())["pace_vs_ceiling"]

    fresh, _ = run(4)
    resumed, live = run(6)
    assert (resumed.total_items, resumed.verified_admitted, resumed.total_api_calls, resumed.total_completion_tokens) == (6, 6, 6, 600)
    assert resumed.verified_traces_per_second == pytest.approx(2 / resumed.wall_clock_seconds, rel=0.1)
    assert live["verified_traces_per_s"] == pytest.approx(resumed.verified_traces_per_second, rel=0.1)
    cached, live = run(6)
    assert cached.verified_admitted == 6 and cached.total_api_calls == 6
    assert cached.verified_traces_per_second == cached.pace_fraction_of_ceiling == live["verified_traces_per_s"] == 0
    counts = [(r.session_items, r.cached_items, r.session_api_calls) for r in (fresh, resumed, cached)]
    assert counts == [(4, 0, 4), (2, 4, 2), (0, 6, 0)]


def test_l5_9_the_ceiling_is_that_of_the_items_that_are_left(tmp_path):
    def run(n, **policy):
        teacher = Teacher(lambda *a: SOLVED)
        teacher.governor = hv.TokenBucketGovernor(rpm_limit=2)  # this teacher does not wait for it
        settings = hv.HarvestPolicyConfig(max_concurrency=2, live_status_path=tmp_path / "status.json")
        harvester = hv.VerifiedDistillHarvester(teacher, _ends_with_391, lambda *a: "retry", policy=settings)
        harvester.harvest(_items(n), cache_jsonl=tmp_path / "cache.jsonl")
        return json.loads((tmp_path / "status.json").read_text())["pace_vs_ceiling"]

    assert run(8)["ceiling_bottleneck"] == "rpm_governor"
    # One call is well within two a minute, however much is in the cache.
    assert run(9)["ceiling_bottleneck"] == "stream_concurrency"


def test_l5_9_cached_traces_of_other_items_are_not_counted(tmp_path):
    cache, status = tmp_path / "cache.jsonl", tmp_path / "status.json"
    _harvest(lambda *a: SOLVED, 5, cache=cache)
    run = _harvest(lambda *a: SOLVED, 2, cache=cache, live_status_path=status)
    live = json.loads(status.read_text())
    assert live["completed_in_cache"] == live["verified_admitted"] == live["total_items"] == 2
    assert run.receipt.kept_output_tokens_est == 2 * (len(SOLVED) // 4) and run.receipt.cached_items == 2
    assert len(_cached(cache)) == 5


# An older cache still answers its items: the lines below are what myron harvest wrote before 31 December 2026.

OLD_LINE = {
    "task_id": "t0", "task_type": "general", "prompt": "question 0?", "response": SOLVED, "verified": True, "solved_at_turn": 1,
    "provenance": "teacher_verified_turn_1", "teacher_model": "teacher", "cot_compacted": False, "cot_word_count": 30,
    "api_calls": 1, "prompt_tokens": 10, "completion_tokens": 100, "total_latency_ms": 5.0, "failed_attempts": [],
    "length_cutoffs": 0, "thinking_budgets": [None], "solve_settings": "",
}


def test_an_older_cache_is_resumed(tmp_path):
    rejected = {
        **OLD_LINE, "task_id": "t1", "prompt": "question 1?", "response": "", "verified": False, "solved_at_turn": None,
        "provenance": "rejected_unsolved", "failed_attempts": ["5", "turn_2_length_cutoff:17*23 = 3"], "thinking_budgets": [None, None],
        "api_calls": 2,
    }
    failed = {
        **rejected, "task_id": "t2", "prompt": "question 2?", "provenance": "call_failed",
        "failed_attempts": ["5", "turn_2_error:HTTP 503 on teacher"], "api_calls": 1,
    }
    older = {k: v for k, v in rejected.items() if k not in ("thinking_budgets", "solve_settings", "length_cutoffs")}
    cache = _jsonl(tmp_path / "cache.jsonl", [OLD_LINE, rejected, failed, {**older, "task_id": "t3", "prompt": "question 3?"}])
    run = _harvest(lambda *a: SOLVED, 4, cache=cache)
    assert run.calls == ["question 2?"]
    assert [t.provenance for t in run.traces] == [
        "teacher_verified_turn_1", "rejected_unsolved", "teacher_verified_turn_1", "rejected_unsolved"
    ]
    assert run.receipt.total_api_calls == 1 + 2 + 1 + 2


# L4-7: the rows an eval set lost are in the result of build_eval_slices.


class _CharTokenizer:
    """One token per character, and one for the end of a turn."""

    pad_token_id, eos_token_id = 0, 1

    def encode(self, text, add_special_tokens=False):
        ids = []
        for part in re.split(r"(<\|im_end\|>)", text):
            ids += [1] if part == "<|im_end|>" else [2 + ord(c) for c in part]
        return ids

    def decode(self, ids, skip_special_tokens=False):
        end = "" if skip_special_tokens else "<|im_end|>"
        return "".join(chr(i - 2) if i > 1 else end for i in ids)


def test_l4_7_the_eval_slices_name_the_rows_they_lost():
    long = "word " * 60
    rows = [
        {"id": "ok", "slice": "dev", "prompt": "2+2?", "response": "4"},
        {"id": "long_a", "slice": "dev", "prompt": long, "response": "4"},
        {"id": "long_b", "slice": "long_ctx", "prompt": long, "response": "4"},
        {"id": "open", "slice": "dev", "messages": [{"role": "user", "content": "2+2?"}]},
    ]
    with pytest.warns(UserWarning) as seen:
        slices = build_eval_slices(_CharTokenizer(), rows, max_length=200)
    assert {name: sum(len(b.input_ids) for b in batches) for name, batches in slices.items()} == {"dev": 1}
    assert dict(slices.skipped_rows).keys() == {"long_a", "long_b", "open"}
    reasons = dict(slices.skipped_rows)
    assert reasons["long_a"] == reasons["long_b"] and "max_length=200" in reasons["long_a"] and "no assistant turn" in reasons["open"]
    # One warning has the count of each reason.
    (text,) = [str(w.message) for w in seen if "skipped" in str(w.message)]
    assert "skipped 3/4" in text and re.search(r"\b2\b[^;]*max_length=200", text) and re.search(r"\b1\b[^;]*no assistant turn", text)


def test_l4_7_nothing_is_reported_for_a_complete_eval_set(recwarn):
    slices = build_eval_slices(_CharTokenizer(), [{"slice": "dev", "prompt": "2+2?", "response": "4"}], max_length=200)
    assert slices.skipped_rows == [] and list(slices) == ["dev"] and isinstance(slices, dict)
    assert not [w for w in recwarn if "skipped" in str(w.message)]


# L5-7: U+2028, U+2029 and U+0085 are ordinary characters inside a JSON string.

SEPARATORS = pytest.mark.parametrize("char", ["\u2028", "\u2029", "\x85"], ids=["U+2028", "U+2029", "U+0085"])


@SEPARATORS
@pytest.mark.parametrize("reader", ["training rows", "calibration", "coserve"])
def test_l5_7_a_row_is_not_split_inside_a_string(tmp_path, reader, char):
    rows = [{"text": f"first{char}still the first"}, {"text": "second"}]
    path = _jsonl(tmp_path / "rows.jsonl", rows)
    if reader == "training rows":
        assert load_jsonl_rows(path) == rows
        return
    if reader == "coserve":
        from myron.coserve.train import read_jsonl_texts as read
    else:
        from myron.quant.export.calib import read_texts as read
    assert list(read(path)) == [r["text"] for r in rows]


@pytest.mark.parametrize("char", ["\u2028", "\u2029", "\x85", "\ud83d"], ids=["U+2028", "U+2029", "U+0085", "half a pair"])
def test_l5_7_a_harvest_resumes_after_such_a_reply(tmp_path, char):
    cache, text = tmp_path / "cache.jsonl", f"17*23{char}= 391"
    assert _harvest(lambda *a: text, 2, cache=cache).receipt.verified_admitted == 2
    resumed = _harvest(lambda *a: text, 3, cache=cache)
    assert resumed.calls == ["question 2?"] and [t.response for t in resumed.traces] == [text] * 3


@pytest.mark.parametrize(
    ("deltas", "answer", "response"),
    [
        (["\\boxed{", "\ud83d", "\ude00}"], {"answer": "\U0001f600"}, "\\boxed{\U0001f600}"),
        (["four \ud83d"], {}, "four \ud83d"),
    ],
    ids=["cut into two deltas", "only half came"],
)
def test_l5_7_the_command_writes_a_reply_with_a_cut_emoji(tmp_path, monkeypatch, server, deltas, answer, response):
    server.deltas = deltas
    monkeypatch.setenv("AUDIT_KEY", "x")
    rows = _jsonl(tmp_path / "in.jsonl", [{"id": "t0", "prompt": "question 0?"} | answer])
    command = [
        "harvest", "--input-jsonl", str(rows), "--output-jsonl", str(tmp_path / "out.jsonl"), "--api-key-env", "AUDIT_KEY",
        "--base-url", server.url, "--boxed-exact", "--status-file", str(tmp_path / "status.json"),
    ]
    for _ in range(2):  # the second time from the cache
        assert cli.main(command) == 0
        assert [r["response"] for r in load_jsonl_rows(tmp_path / "out.jsonl")] == [response]
    assert server.solved == ["question 0?"] and (tmp_path / "out.receipt.json").exists()


@pytest.mark.parametrize(
    ("prompt", "answer"), [("17*23?\u2028Box it.", "\\boxed{391}"), ("17*23?", "\ud83d \\boxed{391}")], ids=["U+2028", "half a pair"]
)
def test_l5_7_the_machine_code_experiment_keeps_such_a_row(tmp_path, monkeypatch, prompt, answer):
    experiment = pytest.importorskip("experiments.qwen_machine_code.harvest_qwen_sub")
    teacher = Teacher(lambda *a: answer), ("teacher",), ("teacher",), "test"
    monkeypatch.setattr(experiment, "build_qwen_sub_or_dashscope_client", lambda: teacher)
    train = tmp_path / "datasets" / "train_pool"
    train.mkdir(parents=True)
    _jsonl(train / "train_mc_tasks.jsonl", [])
    task = {"task_id": "r0", "slice": "math", "prompt": prompt, "verifier_type": "boxed_exact", "answer": "391"}
    _jsonl(train / "train_replay_tasks.jsonl", [task])
    assert experiment.harvest_all_qwen_sub_traces(tmp_path)["replay_telemetry"]["verified_admitted"] == 1
    row, = load_jsonl_rows(tmp_path / "datasets" / "qwen4_max_distill_v2" / "replay_only_verified.jsonl")
    assert row["prompt"] == prompt and ("\ud83d" in row["response"]) == ("\ud83d" in answer)


def test_l5_7_ordinary_files_load_as_before(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_bytes(b'{"a": 1}\r\n\n  \n{"a": "\\u2028"}\n{"a": 3}')
    assert load_jsonl_rows(path) == [{"a": 1}, {"a": "\u2028"}, {"a": 3}]
    path.write_bytes(b'{"a": 1}\n\n[2]\n')
    with pytest.raises(ValueError, match=r"rows.jsonl:3: expected JSON object"):
        load_jsonl_rows(path)


# --compaction-models X was dropped without a word when X was not in --model, and the solver compacted its own traces.


@pytest.mark.parametrize("solvers", ["solver", "solver,compactor"])
def test_the_compaction_model_need_not_be_a_solver(tmp_path, monkeypatch, server, solvers):
    monkeypatch.setenv("AUDIT_KEY", "x")
    server.compacted = "<think>seventeen times twenty three is that</think>391"
    rows = _jsonl(tmp_path / "in.jsonl", [{"id": f"t{i}", "prompt": f"question {i}?"} for i in range(2)])
    status, out = tmp_path / "status.json", tmp_path / "out.jsonl"
    command = [
        "harvest", "--input-jsonl", str(rows), "--output-jsonl", str(out), "--api-key-env", "AUDIT_KEY", "--base-url", server.url,
        "--model", solvers, "--compaction-models", "compactor", "--cot-max-words", "10", "--status-file", str(status),
        "--concurrency", "1",
    ]  # fmt: skip
    assert cli.main(command) == 0
    assert [model for kind, model in server.asked if kind == "compact"] == ["compactor"] * 2
    if solvers == "solver":
        assert [model for kind, model in server.asked if kind == "solve"] == ["solver"] * 2
    assert [r["response"] for r in load_jsonl_rows(out)] == [server.compacted] * 2
    calls = {m: t["calls"] for m, t in json.loads(status.read_text())["per_model_telemetry"].items()}
    assert set(calls) == {"solver", "compactor"} and sum(calls.values()) == 4


def test_a_compaction_model_that_is_gone_leaves_the_call_to_the_solver(monkeypatch):
    client = hv.OpenAICompatibleHarvestClient("http://localhost/v1", "key", "solver")
    names = dict(enable_thinking=False, preferred_models=("compactor",))
    assert client._select_ordered_models(**names) == ["solver"]
    assert client._select_ordered_models(**names, ignore_disabled_for_preferred=True) == ["compactor", "solver"]
    client._mark_exhausted("compactor")
    assert client._select_ordered_models(**names, ignore_disabled_for_preferred=True) == ["solver"]
    assert client._select_ordered_models(enable_thinking=True) == ["solver"] and client.enabled_models == ("solver",)


def test_compaction_models_without_a_word_limit_say_so(tmp_path, monkeypatch, server, capsys):
    monkeypatch.setenv("AUDIT_KEY", "x")
    rows = _jsonl(tmp_path / "in.jsonl", [{"id": "t0", "prompt": "question 0?"}])
    command = ["harvest", "--input-jsonl", str(rows), "--output-jsonl", str(tmp_path / "out.jsonl"), "--api-key-env", "AUDIT_KEY"]
    assert cli.main([*command, "--base-url", server.url, "--compaction-models", "compactor"]) == 0
    assert "--compaction-models does nothing without --cot-max-words" in capsys.readouterr().err


# L7-5: the control file in the README is the one the harvester reads, and what it cannot use is reported.


def _harvest_section():
    text = README.read_text(encoding="utf-8")
    start = text.index("### 3. Roofline-Governed Teacher Harvesting")
    return text[start : text.index("\n### ", start + 1)]


def _controlled(tmp_path, *documents, items):
    """Harvest with one control file after the other. Each is there until the harvester has read it."""
    control, left = tmp_path / "control.json", list(documents)

    def reply(messages, cancel):
        if left:
            control.write_text(left.pop(0))
            time.sleep(1.1)  # the harvester looks every 0.45 s
        return SOLVED

    teacher = Teacher(reply)
    teacher.governor, teacher.disabled = hv.TokenBucketGovernor(), []
    teacher.set_disabled_models = teacher.disabled.append
    policy = hv.HarvestPolicyConfig(max_concurrency=1, control_path=control)
    run = hv.VerifiedDistillHarvester(teacher, _ends_with_391, lambda *a: "retry", policy=policy)
    return SimpleNamespace(receipt=run.harvest(_items(items))[1], teacher=teacher)


def test_l7_5_the_readme_shows_the_real_control_file(tmp_path):
    section = _harvest_section()
    (example,) = re.findall(r"```json\n(.*?)```", section, flags=re.DOTALL)
    schema = [f.name for f in fields(hv.HarvestRuntimeControl)]
    assert list(json.loads(example)) == schema
    for action in ("run", "pause", "drain", "stop", "cancel_stragglers"):
        assert f"`{action}`" in section
    run = _controlled(tmp_path, example, items=2)
    events = " ".join(run.receipt.control_events_applied)
    assert run.receipt.verified_admitted == 2 and "ignored" not in events
    # Every setting in it is known, and no question goes to another teacher. straggler_cutoff_s goes with its action.
    settings = json.loads(example)
    options = dict(re.findall(r"--(model|compaction-models) (\S+)", section))
    assert options["model"] == "qwen4-max" and settings["disabled_models"] == []
    assert [k for k in schema[1:-1] if f"{k}=" not in events] == [] and settings["action"] == "run"
    governor = run.teacher.governor
    assert (governor.rpm_limit, governor.tpm_limit) == (settings["rpm_limit"], settings["tpm_limit"])


@pytest.mark.parametrize(
    ("document", "named"),
    [
        ('{"abort": true}', "'abort'"),
        ('{"action": "halt"}', "'halt'"),
        ('{"max_concurrency": "many"}', "max_concurrency='many'"),
        ('{"disabled_models": "teacher"}', "disabled_models='teacher'"),
        ('["stop"]', "object"),
        ('{"action": "stop"', "JSON"),
    ],
    ids=["unknown key", "unknown action", "bad number", "bad list", "not an object", "not JSON"],
)
def test_l7_5_what_the_control_file_cannot_mean_is_reported_once(tmp_path, document, named):
    run = _controlled(tmp_path, document, items=3)
    assert run.receipt.verified_admitted == 3 and run.receipt.stopped_reason == "completed"
    ignored = [e for e in run.receipt.control_events_applied if "ignored" in e]
    assert len(ignored) == 1 and named in ignored[0]


def test_l7_5_each_change_is_reported_and_valid_keys_still_count(tmp_path):
    run = _controlled(
        tmp_path, '{"skip_task_ids": ["t5"], "thinking_budget_tokens": 400}', '{"abort": true, "thinking_budget_tokens": 500}', items=3
    )
    events = run.receipt.control_events_applied
    assert [("skip_task_ids" in e, "abort" in e) for e in events if "ignored" in e] == [(True, False), (False, True)]
    assert any("thinking_budget_tokens=400" in e for e in events) and any("thinking_budget_tokens=500" in e for e in events)
    assert run.receipt.effective_thinking_budget_final == 500


def test_each_run_can_be_stopped_with_the_same_text(tmp_path):
    control = tmp_path / "control.json"

    def reply(messages, cancel):
        if len(teacher.calls) % 2 == 0:
            control.write_text('{"action": "stop"}')
            cancel.wait(20)
        return SOLVED

    teacher = Teacher(reply)
    run = hv.VerifiedDistillHarvester(
        teacher, _ends_with_391, lambda *a: "retry", policy=hv.HarvestPolicyConfig(max_concurrency=1, control_path=control)
    )
    for calls in (2, 4):  # the second run finds the file of the first one, and writes the same text again
        receipt = run.harvest(_items(6))[1]
        assert receipt.stopped_reason == "control_stop" and "action=stop" in " ".join(receipt.control_events_applied)
        assert len(teacher.calls) == calls


@pytest.mark.parametrize("tier", ["fast_tier_models", "heavy_tier_models"])
def test_a_tier_model_that_the_client_does_not_serve_is_named(tier, recwarn):
    policy = hv.HarvestPolicyConfig(**{tier: ("teacher", "mini")})
    hv.VerifiedDistillHarvester(Teacher(None), _ends_with_391, lambda *a: "retry", policy=policy)
    assert [str(w.message) for w in recwarn] == [f"{tier}: the client serves ['teacher'], so no call goes to ['mini']"]


def test_l7_5_a_mistake_does_not_resume_a_paused_harvest(tmp_path):
    control, status = tmp_path / "control.json", tmp_path / "status.json"
    control.write_text('{"action": "pause"}')
    teacher = Teacher(lambda *a: SOLVED)
    policy = hv.HarvestPolicyConfig(max_concurrency=1, control_path=control, live_status_path=status)
    run = hv.VerifiedDistillHarvester(teacher, _ends_with_391, lambda *a: "retry", policy=policy)
    out = []
    worker = threading.Thread(target=lambda: out.append(run.harvest(_items(2))), daemon=True)
    worker.start()

    def wait_for(done):
        until = time.monotonic() + 20
        while not (status.exists() and done(json.loads(status.read_text()))):
            assert time.monotonic() < until
            time.sleep(0.05)

    wait_for(lambda s: s["state"] == "paused")
    control.write_text('{"abort": true}')
    wait_for(lambda s: any("abort" in e for e in s["control_events_applied"]))
    time.sleep(0.3)
    assert json.loads(status.read_text())["state"] == "paused" and teacher.calls == []
    # Without an action the file means run, as before.
    control.write_text("{}")
    worker.join(timeout=20)
    assert out and out[0][1].verified_admitted == 2
