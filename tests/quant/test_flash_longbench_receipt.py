"""Verify the public Flash measurements from the frozen IDs without an archive or answer keys."""
from pathlib import Path
import json
import statistics

import pytest

from myron.quant import flash_longbench as bench


def test_measured_longbench_profiles():
    root = Path(__file__).parents[2] / "benchmarks"
    selection = root / "flash-longbench-8k.json"
    cases = json.loads(selection.read_bytes())["cases"]
    folder = root / "receipts/quant/flash"
    doc = json.loads((folder / "native-longbench-8k.json").read_bytes())
    assert doc["selection_sha256"] == bench.SELECTION == bench.digest(selection.read_bytes())
    profiles = doc["profiles"]
    assert set(profiles) == {"bf16", "mx8_auto", "mx8_a16"}
    reference = profiles["bf16"]["requests"]
    for name, profile in profiles.items():
        rows = profile["requests"]
        assert [r["rank"] for r in profile["ranks"]] == [0, 1]
        assert all(r["reader"] == doc["reader_sha256"] for r in profile["ranks"])
        assert len({r["metadata"] for r in profile["ranks"]}) == 1
        if "reference_receipt" in profile:
            link = profile["reference_receipt"]
            assert bench.digest((folder / link["file"]).read_bytes()) == link["sha256"]
        assert len(rows) == len(cases) == 12
        for index, (row, item) in enumerate(zip(rows, cases, strict=True)):
            assert not {"text", "answers", "token_ids", "input_ids", "output_ids", "prompt"} & row.keys()
            assert row["token_hash"] == item["token_sha256"]
            assert row["request_sha256"] == reference[index]["request_sha256"]
            assert (row["id"], row["task"]) == (item["id"], item["task"])
            assert row["settings"] == bench.SAMPLING and row["effort"] == "high"
            assert row["prompt_tokens"] == row["prefill_tokens"] == 8192 and row["cache_hits"] == 0
            assert row["seed"] == 7810 + index and row["depth"] == 3 and row["budget"] == bench.LIMIT
            assert 0 < row["tokens"] <= bench.LIMIT and 0 <= row["score"] <= 1
            assert row["finish"] == "stop" or (row["finish"] == "length" and row["tokens"] == bench.LIMIT)
            assert 0 < row["ttft_ns"] <= row["ttft_ns"] + row["decode_ns"] <= row["elapsed_ns"]
            assert 0 <= row["accepted"] <= row["offered"] <= 3 * row["rounds"]
        total = profile["total"]
        for field, value in bench.summary(rows).items():
            assert total[field] == pytest.approx(value)
        for task, metrics in profile["tasks"].items():
            subset = [r for r in rows if r["task"] == task]
            assert len(subset) == 4
            assert metrics["percent"] == pytest.approx(100 * statistics.mean(r["score"] for r in subset))
            for field, value in bench.summary(subset).items():
                assert metrics[field] == pytest.approx(value)
        for field in ("rounds", "accepted", "offered", "speculative_gpu_ns"):
            assert total[field] == sum(r[field] for r in rows)
        if name != "bf16":
            pair = doc["against_bf16"][name]
            baseline = profiles["bf16"]["total"]
            assert pair["decode_ratio"] == pytest.approx(total["decode_tps"] / baseline["decode_tps"])
            assert pair["elapsed_ratio"] == pytest.approx(total["elapsed_s"] / baseline["elapsed_s"])
            assert pair["faster_end_to_end_requests"] == sum(
                r["elapsed_ns"] < b["elapsed_ns"] for r, b in zip(rows, reference, strict=True)
            )
