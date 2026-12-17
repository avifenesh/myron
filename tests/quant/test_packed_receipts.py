"""Check experimental controls independently of the outer file hash."""

from pathlib import Path
import sys

import pytest

pytest.importorskip("numpy")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/quant"))
try:
    import report_packed_suffix as audit
finally:
    sys.path.pop(0)


@pytest.mark.parametrize("fault", [
    "head", "program", "generation", "cache", "vocab", "missing", "slot", "late", "order", "warmup",
    "timed", "dense", "nll", "score", "argmax", "duplicate", "continuation", "truncated", "nan",
])
def test_corrupt_controls(fault):
    source, dense, run = (audit.read(ROOT / f"benchmarks/receipts/quant/qwen4-{k}.json")
                          for k in ("oq4e-source", "bf16-decode", "oq4e-decode"))
    pins, rows, screen = run["identity"], run["windows"], run["screen"]
    row, events = rows[8], screen["timings"]
    if fault == "head":
        pins["census"]["QuantizedLinear:6:64"] = 0
    elif fault == "program":
        pins["program"]["mlx_decode.py"] = dense["identity"]["module_sha256"]
    elif fault == "generation":
        pins["prefix"] -= 1
    elif fault == "cache":
        row["batched"]["cache"][1][2] = "0" * 64
    elif fault == "vocab":
        row["batched"]["logits"] = row["ordinary"]["logits"]
    elif fault == "missing":
        rows.pop()
    elif fault == "slot":
        for arm in audit.ARMS:
            row[arm]["cache"][3].pop()
    elif fault == "late":
        events[-1][-1]["cache"] = "0" * 64
    elif fault == "order":
        events[4:7] = reversed(events[4:7])
    elif fault == "warmup":
        events.pop(0)
    elif fault == "timed":
        screen["controls"]["serial"]["logits"] = row["serial"]["logits"]
    elif fault == "dense":
        row["dense"] = rows[0]["dense"]
    elif fault == "nll":
        row["ordinary_from_serial"][1][2] += 1
    elif fault == "score":
        row["against_dense"]["batched"][63][0] += .001
    elif fault == "argmax":
        for arm in audit.ARMS:
            row["against_dense"][arm][0][1] = 1
        row["ordinary_from_serial"][0][1] = 0
    elif fault == "duplicate":
        for arm in audit.ARMS:
            row[arm]["logits"] = rows[2][arm]["logits"]
    elif fault == "continuation":
        row["batched"]["continuation"] = row["ordinary"]["continuation"]
    elif fault == "truncated":
        for window in rows:
            window["ordinary_from_serial"].pop()
    else:
        row["ordinary_from_serial"][0][0] = float("nan")
    with pytest.raises(ValueError):
        audit.validate(run, source, dense)
