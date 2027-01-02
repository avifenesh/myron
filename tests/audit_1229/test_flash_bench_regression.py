"""Regression tests for Flash v2 benchmark client findings (Q6-1, Q6-3, Q6-4, Q6-8, L1-9)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
RECEIPTS_DIR = ROOT / "benchmarks/receipts/quant/flash-v2"


class _Obj:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _import_bench(monkeypatch: pytest.MonkeyPatch):
    from myron.quant import flash_bench_v2 as b

    return b


def test_l1_9_imports_without_openai_or_pillow_and_declares_extra() -> None:
    """flash_bench_v2 must import cleanly when openai and PIL are absent, and pyproject.toml must declare flash-bench."""
    code = (
        "import sys\n"
        "sys.modules['openai'] = None\n"
        "sys.modules['PIL'] = None\n"
        "import myron.quant.flash_bench_v2 as b\n"
        "assert hasattr(b, 'run_suite') and hasattr(b, 'run_concurrency_bench')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env={"PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr

    try:
        import tomllib
    except ModuleNotFoundError:  # pragma: no cover
        import tomli as tomllib  # type: ignore[no-redef]
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extra = pyproject["project"]["optional-dependencies"].get("flash-bench", [])
    joined = " ".join(extra).lower()
    assert "openai" in joined and "pillow" in joined


def test_q6_1_concurrency_bench_uses_distinct_nonces_cache_salts_and_records_reuse(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Default cold concurrency trials must never repeat prefixes or cache salts across calls, and must record reuse."""
    b = _import_bench(monkeypatch)

    class FakeStream:
        def __init__(self, reused: int):
            self._reused = reused

        def __aiter__(self):
            async def gen():
                yield _Obj(
                    usage=None,
                    reused_prompt_tokens=self._reused,
                    choices=[
                        _Obj(
                            token_ids=[101, 102],
                            token_timestamps_ns=[10, 20],
                            delta=_Obj(content="385", reasoning=None, reasoning_content=None, tool_calls=None),
                        )
                    ],
                )
                yield _Obj(usage=_Obj(completion_tokens=2, prompt_tokens=1103), choices=[])

            return gen()

    class RecordingClient:
        def __init__(self):
            self.bodies: list[dict] = []
            self.chat = _Obj(completions=_Obj(create=self.create))

        async def create(self, **kwargs):
            self.bodies.append(kwargs)
            return FakeStream(reused=0)

    client = RecordingClient()
    summaries = []
    for c in (1, 2, 4, 8):
        for _ in range(3):
            summaries.append(asyncio.run(b.run_concurrency_bench(client, "m", c)))

    assert len(client.bodies) == 45
    salts = []
    nonces = []
    keys = set()
    for body in client.bodies:
        extra = body.get("extra_body") or {}
        salt = body.get("cache_salt") or extra.get("cache_salt")
        assert isinstance(salt, str) and len(salt) >= 8
        salts.append(salt)
        prompt = body["messages"][0]["content"]
        # Leading bracketed header must differ inside the nonce across all 45 requests
        header = prompt.split("]", 1)[0]
        nonces.append(header)
        keys.add(hashlib.sha256(json.dumps([salt, body["messages"]], sort_keys=True).encode()).hexdigest())

    assert len(set(salts)) == 45
    assert len(set(nonces)) == 45
    assert len(keys) == 45
    assert all(s["reused_prompt_tokens_total"] == 0 for s in summaries)

    # Warm mode keeps deterministic repeated prompts when explicitly requested by replay callers
    warm_client = RecordingClient()
    asyncio.run(b.run_concurrency_bench(warm_client, "m", 2, repeat_prefixes=True))
    asyncio.run(b.run_concurrency_bench(warm_client, "m", 2, repeat_prefixes=True))
    assert [x["messages"] for x in warm_client.bodies[:2]] == [x["messages"] for x in warm_client.bodies[2:4]]


def test_q6_3_delivery_decode_rate_excludes_opening_delivery_and_single_burst(monkeypatch: pytest.MonkeyPatch) -> None:
    """Delivery decode rate must open at the first token delivery, omit its tokens, and return None for <2 deliveries."""
    b = _import_bench(monkeypatch)

    class Clock:
        t = 0.0

        def now(self) -> float:
            return self.t

    clock = Clock()
    monkeypatch.setattr(b, "time", types.SimpleNamespace(perf_counter=clock.now, time=lambda: 0.0))

    class BurstClient:
        def __init__(self, deliveries: list[tuple[float, list[int], str]], trailing_usage_dt: float = 1e-5):
            self.deliveries = deliveries
            self.trailing_usage_dt = trailing_usage_dt
            self.last_kwargs: dict = {}
            self.chat = _Obj(completions=_Obj(create=self.create))

        async def create(self, **kwargs):
            self.last_kwargs = kwargs
            deliveries = self.deliveries
            trailing = self.trailing_usage_dt

            class S:
                def __aiter__(self_):
                    async def gen():
                        total = 0
                        for dt, ids, text in deliveries:
                            clock.t += dt
                            total += len(ids)
                            yield _Obj(
                                usage=None,
                                choices=[
                                    _Obj(
                                        token_ids=ids,
                                        token_timestamps_ns=[int(clock.t * 1e9)] * len(ids),
                                        delta=_Obj(
                                            content=text or None,
                                            reasoning=None,
                                            reasoning_content=None,
                                            tool_calls=None,
                                        ),
                                    )
                                ],
                            )
                        clock.t += trailing
                        yield _Obj(usage=_Obj(completion_tokens=total, prompt_tokens=1103), choices=[])

                    return gen()

            return S()

    # 1 control token at prefill (0.9 s), then 7 bursts of 4 tokens every T seconds -> exact 4 / T
    period = 0.063874
    events = [(0.9, [36], "")] + [(period, [200, 201, 202, 203], "xxxx") for _ in range(7)]
    client = BurstClient(events)
    res = asyncio.run(b._stream_one(client, "m", [{"role": "user", "content": "hi"}], reasoning_effort="low"))
    extra = client.last_kwargs.get("extra_body") or {}
    assert extra.get("return_token_ids") is True
    assert extra.get("return_token_timestamps") is True
    assert res["delivery_decode_tps"] == pytest.approx(4.0 / period, rel=1e-9)
    assert isinstance(res["decode_tps"], float)

    # Opening delivery itself is a 4-token burst, followed by 6 bursts of 4 tokens every T seconds -> still exact 4 / T
    clock.t = 0.0
    burst_open = [(0.9, [200, 201, 202, 203], "xxxx")] + [(period, [200, 201, 202, 203], "xxxx") for _ in range(6)]
    res_burst = asyncio.run(b._stream_one(BurstClient(burst_open), "m", [{"role": "user", "content": "hi"}]))
    assert res_burst["delivery_decode_tps"] == pytest.approx(4.0 / period, rel=1e-9)

    # Single delivery of 5 tokens + trailing usage chunk 10 us later -> no multi-delivery decode rate (None)
    clock.t = 0.0
    one_piece = [(0.3, [10, 11, 12, 13, 14], "xxxxx")]
    res_single = asyncio.run(b._stream_one(BurstClient(one_piece), "m", [{"role": "user", "content": "hi"}]))
    assert res_single["delivery_decode_tps"] is None

    summary = asyncio.run(b.run_concurrency_bench(BurstClient(one_piece), "m", 2))
    assert summary["single_delivery_replies"] == 2
    assert summary["per_user_median_delivery_decode_tps"] is None


def test_q6_4_default_1m_needle_fits_kv_and_suite_writes_incremental_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Default 1,000,000-token needle + 128 reply tokens must fit 1,048,576 KV, and partial runs must save receipts."""
    b = _import_bench(monkeypatch)

    kv_limit = 1_048_576

    def tokens_for_lines(n_lines: int) -> int:
        return 20 * n_lines + 41

    captured: list[int] = []

    async def fake_stream_one(client, model, messages, **kw):
        content = messages[0]["content"]
        text = content if isinstance(content, str) else ""
        est = tokens_for_lines(text.count("\n") - 1) if text.count("\n") > 10 else 1103
        captured.append(est + kw.get("max_tokens", 0))
        if est > 500_000 and kw.get("seed") == 9001 and getattr(fake_stream_one, "fail_last", False):
            raise RuntimeError("simulated abort on final needle")
        return {
            "prompt_tokens": est,
            "completion_tokens": 30,
            "reused_prompt_tokens": 0,
            "ttft_s": 1.0,
            "decode_s": 1.0,
            "total_s": 2.0,
            "decode_tps": 40.0,
            "delivery_decode_tps": 40.0,
            "e2e_tps": 15.0,
            "content": "Left: red rectangle. Right: blue rectangle. Label: CODE-42 SPARK-V2 COBALT-7491-SPARK",
            "reasoning_chars": 0,
            "tool_calls": [{"id": "x", "name": "get_gpu_stats", "arguments": '{"host": "spark-cb33"}'}],
        }

    class FakeOpenAI:
        def __init__(self, **kw):
            async def lst():
                return _Obj(data=[_Obj(id="NemoChonk-Flash-422B-A24B-Preview")])

            self.models = _Obj(list=lst)

    monkeypatch.setattr(b, "_stream_one", fake_stream_one)
    monkeypatch.setattr(b, "_make_test_png_b64", lambda *a, **k: "AAAA")
    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(AsyncOpenAI=FakeOpenAI))

    # 1. Default 1,000,000 needle prompt + max_tokens fits inside 1,048,576 KV tokens
    needle = asyncio.run(b.run_long_context_needle(None, "m", 1_000_000))
    assert needle["actual_prompt_tokens"] + 128 <= kv_limit
    assert 999_900 <= needle["actual_prompt_tokens"] <= 1_000_000

    # 2. Failure on the last needle preserves vision, tool_calling, concurrency, and earlier needles on disk
    fake_stream_one.fail_last = True  # type: ignore[attr-defined]
    out_file = tmp_path / "partial" / "receipt.json"
    monkeypatch.setattr(sys, "argv", ["flash_bench_v2", "--out", str(out_file)])
    with pytest.raises(RuntimeError, match="simulated abort"):
        b.main()

    assert out_file.is_file()
    saved = json.loads(out_file.read_text(encoding="utf-8"))
    assert saved["vision"]["passed"] is True
    assert saved["tool_calling"]["passed"] is True
    assert len(saved["concurrency"]) == 4
    assert [row["target_tokens"] for row in saved["long_context"]] == [65536, 262144]


def test_q6_8_vision_gate_rejects_wrong_colors_and_swapped_sides_and_passes_committed_receipts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_vision_qual must bind whole color words to left/right sides, omit 'colored' from prompt, and pass receipts."""
    b = _import_bench(monkeypatch)

    monkeypatch.setattr(b, "_make_test_png_b64", lambda *a, **k: "AAAA")
    prompts_seen: list[str] = []

    def check_pair(r1: str, r2: str) -> bool:
        replies = iter([r1, r2])

        async def fake(client, model, messages, **kw):
            for part in messages[0]["content"]:
                if part.get("type") == "text":
                    prompts_seen.append(part["text"])
            return {"content": next(replies), "ttft_s": 0.1, "decode_tps": 1.0, "prompt_tokens": 1}

        monkeypatch.setattr(b, "_stream_one", fake)
        return asyncio.run(b.run_vision_qual(None, "m"))["passed"]

    assert not check_pair(
        "The two colored rectangles are green (left) and blue (right). Label: CODE-42",
        "The two colored rectangles are green (left) and blue (right). Label: SPARK-V2",
    )
    assert not check_pair(
        "Left: blue. Right: red. Label: CODE-42",
        "Left: blue. Right: red. Label: SPARK-V2",
    )
    assert not check_pair(
        "A colored blue shape. CODE-42",
        "A colored blue shape. SPARK-V2",
    )
    assert not check_pair(
        "Left: green. Right: yellow. Label: CODE-42",
        "Left: green. Right: yellow. Label: SPARK-V2",
    )
    assert not check_pair(
        "The left rectangle isn\u2019t red; the right rectangle isn\u2019t blue. Label: CODE-42",
        "The left rectangle isn\u2019t red; the right rectangle isn\u2019t blue. Label: SPARK-V2",
    )
    assert not check_pair(
        "Left is red, though actually not, and right is blue. Label: CODE-42",
        "Left is red, though actually not, and right is blue. Label: SPARK-V2",
    )
    assert not check_pair(
        "There is a green rectangle. Left: red. Right: blue. Label: CODE-42",
        "There is a green rectangle. Left: red. Right: blue. Label: SPARK-V2",
    )
    assert check_pair(
        "On the left, the rectangle is red, and on the right, the rectangle is blue. Label: CODE-42",
        "The left rectangle is red while the right rectangle is blue. Label: SPARK-V2",
    )
    assert check_pair(
        "Left: red rectangle. Right: blue rectangle. Label: CODE-42",
        "Left: red rectangle. Right: blue rectangle. Label: SPARK-V2",
    )
    assert all("colored" not in p.lower() for p in prompts_seen)

    # All 16 committed replies across the 8 published receipts must pass
    committed_pairs = []
    for path in sorted(RECEIPTS_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        vis = data.get("vision")
        if isinstance(vis, dict) and "cases" in vis:
            committed_pairs.append((path.name, [c["reply"] for c in vis["cases"]]))
    assert len(committed_pairs) == 8
    for name, (rep_512, rep_1024) in committed_pairs:
        assert check_pair(rep_512, rep_1024), f"committed vision reply failed for {name}"
