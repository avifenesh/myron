import io
import json
from pathlib import Path

import pytest

from myron.quant import flash_longbench as bench


def events():
    return [
        (20, {"prompt_token_ids": [100] * 8192, "reused_prompt_tokens": 0, "choices": []}),
        (30, {"choices": [{"index": 0, "token_ids": [7, 35], "token_timestamps_ns": [1, 1]}]}),
        (60, {"choices": [{"index": 0, "token_ids": [80], "token_timestamps_ns": [22],
                           "delta": {"content": "Example"}, "finish_reason": "stop"}]}),
        (70, {"usage": {"prompt_tokens": 8192, "completion_tokens": 3, "total_tokens": 8195}}),
        (80, None),
    ]


def test_8k_bursts_and_natural_answer():
    sha = bench.digest(json.dumps([100] * 8192).encode())
    text, row = bench.measure(events(), sha)
    assert text == "Example" and row["finish"] == "stop"
    assert row["ttft_ns"] == 30 and row["decode_ns"] == 30 and row["elapsed_ns"] == 80
    assert row["core_decode_ns"] == 21 and row["reasoning_end_tokens"] == 2
    assert row["first_content_ms"] == 60 / 1e6
    other = dict(row, tokens=6, decode_ns=90, elapsed_ns=140)
    total = bench.summary([row, other])
    assert total["decode_tps"] == 7e9 / 120
    assert total["inclusive_tps"] == 9e9 / 220


@pytest.mark.parametrize("fault", ["cached", "length", "missing_end", "clock", "prompt", "usage", "extra"])
def test_8k_rejects_invalid_measurements(fault):
    batch = events()
    if fault == "cached":
        batch[0][1]["reused_prompt_tokens"] = 1
    elif fault == "length":
        batch[2][1]["choices"][0]["finish_reason"] = "length"
    elif fault == "missing_end":
        batch.pop()
    elif fault == "clock":
        batch[2][1]["choices"][0]["token_timestamps_ns"] = [0]
    elif fault == "prompt":
        batch[0][1]["prompt_token_ids"][1] += 1
    elif fault == "usage":
        batch[3][1]["usage"]["completion_tokens"] = 4
    elif fault == "extra":
        batch[1][1]["choices"][0]["index"] = 1
    with pytest.raises(ValueError):
        bench.measure(batch, bench.digest(json.dumps([100] * 8192).encode()))


def test_frozen_selection_and_sampling():
    file = Path(__file__).parents[2] / "benchmarks/flash-longbench-8k.json"
    assert bench.digest(file.read_bytes()) == bench.SELECTION
    data = json.loads(file.read_text())
    assert data["held_out"] and data["never_train"]
    assert len({r["id"] for r in data["cases"]}) == 12
    assert all(8192 < r["original_tokens"] <= 8516 and "answers" not in r for r in data["cases"])
    body = bench.request_body("test", 11)
    assert body["temperature"] == body["top_p"] == 1 and body["min_p"] == .005
    assert body["reasoning_effort"] == "high" and body["seed"] == 7821
    assert "ignore_eos" not in body and body["max_tokens"] == 2048


def test_official_english_normalization_and_incomplete_frame():
    assert bench.score("2wikimqa", "The old city.", ["city", "Old City"]) == 1.
    assert bench.score("multifieldqa_en", "City city!", ["the city"]) == pytest.approx(2/3)
    assert bench.score("gov_report", "", ["a nonempty report"]) == 0.
    with pytest.raises(ValueError, match="incomplete"):
        list(bench.read_stream(io.BytesIO(b"data: {}\n"), 0))


def test_bursts_cannot_borrow_each_others_timestamps():
    batch = events()
    batch[1][1]["choices"][0]["token_timestamps_ns"] = [1]
    batch[2][1]["choices"][0]["token_timestamps_ns"] = [1, 22]
    with pytest.raises(ValueError, match="burst"):
        bench.measure(batch, bench.digest(json.dumps([100] * 8192).encode()))


def metrics(finished):
    lines = [
        f"flare_requests_completed_total {int(finished)}",
        "flare_requests_failed_total 0",
        f"flare_prefill_tokens_total {8192 * finished}",
        "flare_cache_reused_tokens_total 0",
        "flare_speculative_draft_tokens 4",
    ]
    for name in ("temperature", "top_p", "min_p"):
        lines.append(f'flare_sampling_parameter_clamped_total{{parameter="{name}"}} 0')
    for outcome, values in (("offered", [5, 5, 4, 3]), ("accepted", [4, 3, 2, 0])):
        for i, count in enumerate(values, 1):
            lines.append(f'flare_speculative_drafts_total{{depth="{i}",source="mtp",outcome="{outcome}"}} '
                         f'{count * finished}')
    if finished:
        for key, value in (("rounds", 5), ("gpu_nanoseconds", 100), ("offered_drafts", 17), ("accepted_drafts", 9)):
            lines.append(f'flare_speculative_{key}_total{{batch="1",width="5"}} {value}')
    return "\n".join(lines)


def test_five_row_counters_include_the_first_graph():
    start, end = (bench.counters(metrics(done), 4) for done in (False, True))
    stats = bench.check_request(start, end, 4, 15)
    assert stats["rounds"] == 5 and stats["speculative_gpu_ns"] == 100
    assert stats["accepted_by_depth"] == [4, 3, 2, 0] and stats["offered"] == 17
    with pytest.raises(ValueError, match="missing"):
        bench.counters(metrics(False).replace('parameter="min_p"', 'parameter="unknown"'), 4)
    with pytest.raises(ValueError, match="reset"):
        bench.check_request(end, start, 4, 15)


@pytest.mark.parametrize(("original", "replacement"), [
    ('width="5"', 'width="4"'),
    ('batch="1"', 'batch="2"'),
    ('parameter="min_p"} 0', 'parameter="min_p"} 1'),
    ('outcome="accepted"} 4', 'outcome="accepted"} 1'),
    ('flare_cache_reused_tokens_total 0', 'flare_cache_reused_tokens_total 16'),
    ('flare_requests_completed_total 1', 'flare_requests_completed_total 2'),
])
def test_reject_unmatched_8k_work(original, replacement):
    start = bench.counters(metrics(False), 4)
    end = bench.counters(metrics(True).replace(original, replacement), 4)
    with pytest.raises(ValueError):
        bench.check_request(start, end, 4, 15)
