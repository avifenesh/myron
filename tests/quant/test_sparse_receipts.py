"""Check the intervention separately from the outer receipt digest."""

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/quant"))
try:
    import report_sparse_suffix as audit
finally:
    sys.path.pop(0)


def inputs():
    return [audit.read(ROOT / f"benchmarks/receipts/quant/qwen4-oq4e-{k}.json") for k in ("sparse", "decode")]


@pytest.mark.parametrize("fault", [
    "module", "prefix", "tokens", "repeat", "truncated", "missing_mask", "causal", "index", "state",
    "continuation", "before_attention", "sets", "counts", "positions", "top1", "values", "order", "warmup",
    "timed_logit", "timed_cache", "duration",
])
def test_reject_wrong_experiment(fault):
    run, parent = inputs()
    rows = run["windows"]
    row, events = rows[7], rows[3]["timings"]
    diff = row["fixed_width_delta"]
    if fault == "module":
        run["identity"]["module"] = parent["identity"]["program"]["mlx_decode.py"]
    elif fault == "prefix":
        row["prefix"] += 1
    elif fault == "tokens":
        row["tokens"] = rows[2]["tokens"]
    elif fault == "repeat":
        row["base"] = rows[6]["base"]
    elif fault == "truncated":
        rows.pop()
    elif fault == "missing_mask":
        for arm in audit.ARMS:
            row[arm]["visible"].pop()
    elif fault == "causal":
        for arm in audit.ARMS:
            rows[0][arm]["visible"] = rows[4][arm]["visible"]
    elif fault == "index":
        row["batched"]["visible"] = row["fixed_width"]["visible"]
    elif fault == "state":
        row["batched"]["cache"][7] = row["fixed_width"]["cache"][7]
    elif fault == "continuation":
        rows[2]["fixed_width"]["continuation"] = row["serial"]["continuation"]
    elif fault == "before_attention":
        row["fixed_width"]["cache"][3] = rows[4]["fixed_width"]["cache"][3]
    elif fault == "sets":
        diff["changed_sets"][15] = diff["changed_routes"][15] + 1
    elif fault == "counts":
        diff["changed_routes"][11] = diff["changed_sets"][11] = 0
    elif fault == "positions":
        diff["changed_rows"].append(63)
    elif fault == "top1":
        rows[0]["fixed_width_delta"]["changed_top1"] = [0]
    elif fault == "values":
        diff["changed_values"] = 0
    elif fault == "order":
        events[4:6] = reversed(events[4:6])
    elif fault == "warmup":
        events.pop(0)
    elif fault == "timed_logit":
        events[3][3] = row["serial"]["logits"]
    elif fault == "timed_cache":
        events[1][4] = row["base"]
    else:
        events[-1][2] = 0
    with pytest.raises(ValueError):
        audit.validate(run, parent)


def test_fresh_timing_keeps_all_numerical_controls(tmp_path):
    run, parent = inputs()
    recorded, _ = inputs()
    run["identity"]["module"] = audit.sha(ROOT / "myron/quant/mlx_decode.py")
    run["peak_bytes"] += 4096
    times = run["windows"][3]["timings"]
    times[3][2] += 1

    def save():
        for i, window in enumerate(run["windows"]):
            (tmp_path / f"window-{i}.json").write_text(json.dumps(window))
        (tmp_path / "timing.json").write_text(json.dumps(times))
        (tmp_path / "progress.json").write_text(json.dumps({k: run[k] for k in ("identity", "windows")}))

    save()
    audit.validate(run, parent, archived=False)
    audit.check_run(tmp_path, run, recorded)
    times[5][2] += 1
    with pytest.raises(ValueError, match="journals"):
        audit.check_run(tmp_path, run, recorded)
    for arm in audit.ARMS:
        run["windows"][1][arm]["logits"] = "1" * 64
    save()
    with pytest.raises(ValueError, match="numerical"):
        audit.check_run(tmp_path, run, recorded)
