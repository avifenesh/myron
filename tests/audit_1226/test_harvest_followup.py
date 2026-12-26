"""Audit 2026-12-26 follow-up, area `harvest`: thinking-budget cuts and dflash2 long-row handling."""

from __future__ import annotations

import json

import pytest


class _Resp:
    def __init__(self, body: bytes):
        self._body = body

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _reply(reasoning: str, answer: str, usage: dict) -> bytes:
    return json.dumps(
        {
            "choices": [{"message": {"content": answer, "reasoning_content": reasoning}, "finish_reason": "stop"}],
            "usage": usage,
        }
    ).encode()


def _non_empty(spec, resp):  # `myron harvest` default verifier
    return (bool(resp.strip()), {"reason": "non_empty"})


def test_harvest_sends_no_thinking_budget_by_default(monkeypatch):
    import myron.harvester as hv
    from myron.cli import build_parser

    sent = []

    def urlopen(req, timeout=None):
        sent.append(json.loads(req.data.decode()))
        return _Resp(_reply("think " * 50, "The answer is 4", {"prompt_tokens": 5, "completion_tokens": 60}))

    monkeypatch.setattr(hv.urllib.request, "urlopen", urlopen)
    client = hv.OpenAICompatibleHarvestClient("http://x/v1", "k", "teacher", use_streaming=False)
    h = hv.VerifiedDistillHarvester(client, _non_empty, lambda s, r, i: "retry", policy=hv.HarvestPolicyConfig(max_concurrency=1))
    traces, _ = h.harvest([hv.HarvestItemSpec("a", "general", "sys", "2+2?")])
    assert traces[0].verified
    assert "thinking_budget" not in sent[0], sent[0]

    hv_parser = build_parser()._subparsers._group_actions[0].choices["harvest"]
    default = next(a.default for a in hv_parser._actions if "--thinking-budget" in a.option_strings)
    assert default <= 0, f"--thinking-budget defaults to {default}"


def test_server_enforced_thinking_budget_cut_is_not_admitted(monkeypatch):
    import myron.harvester as hv

    budget = 200
    # The server stopped thinking at the budget and answered with finish_reason "stop".
    body = _reply(
        "step " * 300,
        "The answer is 4",
        {"prompt_tokens": 5, "completion_tokens": budget + 6, "completion_tokens_details": {"reasoning_tokens": budget}},
    )
    monkeypatch.setattr(hv.urllib.request, "urlopen", lambda req, timeout=None: _Resp(body))
    client = hv.OpenAICompatibleHarvestClient("http://x/v1", "k", "teacher", use_streaming=False)
    pol = hv.HarvestPolicyConfig(max_concurrency=1, temperature_ladder=(0.0,), thinking_budget_tokens=budget)
    h = hv.VerifiedDistillHarvester(client, _non_empty, lambda s, r, i: "retry", policy=pol)
    traces, rec = h.harvest([hv.HarvestItemSpec("a", "general", "sys", "2+2?")])
    assert not traces[0].verified, traces[0]
    assert traces[0].length_cutoffs == 1 and rec.length_cutoffs == 1
    assert rec.thinking_budget_cutoffs == 1


def test_server_budget_with_natural_short_reasoning_is_admitted(monkeypatch):
    import myron.harvester as hv

    body = _reply(
        "short reasoning",
        "The answer is 4",
        {"prompt_tokens": 5, "completion_tokens": 10, "completion_tokens_details": {"reasoning_tokens": 4}},
    )
    monkeypatch.setattr(hv.urllib.request, "urlopen", lambda req, timeout=None: _Resp(body))
    client = hv.OpenAICompatibleHarvestClient("http://x/v1", "k", "teacher", use_streaming=False)
    pol = hv.HarvestPolicyConfig(max_concurrency=1, temperature_ladder=(0.0,), thinking_budget_tokens=200)
    h = hv.VerifiedDistillHarvester(client, _non_empty, lambda s, r, i: "retry", policy=pol)
    traces, rec = h.harvest([hv.HarvestItemSpec("a", "general", "sys", "2+2?")])
    assert traces[0].verified and rec.length_cutoffs == 0


def test_harvest_finishes_when_every_model_fails_verification(monkeypatch):
    """The live-status snapshot used to deadlock (non-reentrant client lock) once no model had passed."""
    import threading

    import myron.harvester as hv

    body = _reply("", "wrong", {"prompt_tokens": 5, "completion_tokens": 1})
    monkeypatch.setattr(hv.urllib.request, "urlopen", lambda req, timeout=None: _Resp(body))
    client = hv.OpenAICompatibleHarvestClient("http://x/v1", "k", "teacher", use_streaming=False)
    pol = hv.HarvestPolicyConfig(max_concurrency=1, temperature_ladder=(0.0,))
    h = hv.VerifiedDistillHarvester(client, lambda s, r: (False, {"reason": "mismatch"}), lambda s, r, i: "retry", policy=pol)
    out = []
    th = threading.Thread(target=lambda: out.append(h.harvest([hv.HarvestItemSpec("a", "general", "sys", "q")])), daemon=True)
    th.start()
    th.join(timeout=30)
    assert out and not out[0][0][0].verified, "harvest did not finish"


def _shard(tmp_path, rows):
    p = tmp_path / "shard_0000.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(tmp_path / "shard_*.jsonl")


def _row(p, r, finish="stop"):
    return {"prompt_ids": list(range(p)), "response_ids": list(range(1000, 1000 + r)), "thinking": True, "finish": finish}


def test_dflash2_long_rows_are_truncated_not_dropped(tmp_path):
    from myron.dflash2.train import load_rows

    pattern = _shard(tmp_path, [
        _row(10, 100),  # long: truncated to 50 tokens, prompt kept
        _row(10, 30),  # fits
        _row(40, 100),  # prompt leaves 10 < 16 response tokens: dropped
        _row(10, 100, "length"),  # cut past the window: truncated like any long row
        _row(10, 30, "length"),  # cut inside the window: excluded by default
    ])
    rows, counts = load_rows(pattern, 50)
    assert [len(r["ids"]) for r in rows] == [50, 40, 50]
    assert all(r["p0"] == 10 and r["ids"][:10] == list(range(10)) for r in rows)
    assert rows[0]["ids"][10:] == list(range(1000, 1040))
    assert counts["truncated"] == 2 and counts["dropped_prompt_too_long"] == 1
    assert counts["dropped_length_cut"] == 1 and counts["kept"] == 3


def test_dflash2_truncated_row_has_valid_anchors_and_targets(tmp_path):
    """seq_loss places anchors in [p0-1, L-2] and masks targets >= L, so a truncated row needs no end token."""
    from myron.dflash2.train import load_rows

    rows, _ = load_rows(_shard(tmp_path, [_row(10, 500)]), 64)
    r = rows[0]
    L, p0 = len(r["ids"]), r["p0"]
    assert L == 64
    cand = list(range(max(p0 - 1, 1), L - 1))
    assert cand and all(r["ids"][a + 1] >= 1000 for a in cand)  # every anchor predicts a response token


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-q"]))
