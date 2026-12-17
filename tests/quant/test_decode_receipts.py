"""The fast suffix must match ordered IDs, residuals, cache and complete logits."""

import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/quant"))
try:
    import report_qwen4_decode as audit
finally:
    sys.path.pop(0)


def read(name):
    return json.loads((ROOT / f"benchmarks/receipts/quant/qwen4-bf16-{name}.json").read_bytes())


@pytest.fixture(scope="module")
def parent():
    return read("phase")


@pytest.mark.parametrize("fault", [
    "module", "prefix", "window", "direction", "residual", "ids", "ple", "state", "timing",
    "order", "missing", "repeat", "logits", "label",
])
def test_reject_mismatched_decode_controls(parent, fault):
    run = read("decode")
    layers = run["layers"]
    rows = run["windows"]
    if fault == "module":
        run["identity"]["module_sha256"] = "0" * 64
    elif fault == "prefix":
        run["identity"]["prefix"] -= 1
    elif fault == "window":
        layers[0]["timing"]["window"] = 1
    elif fault == "direction":
        layers[0]["tail_sha256"] = parent["layers"][0]["paths"]["ww"]["tail_sha256"]
    elif fault == "residual":
        layers[-1]["residual_sha256"] = layers[0]["residual_sha256"]
    elif fault == "ids":
        layers[0]["ordered_sha256"] = layers[0]["tail_sha256"]
    elif fault == "ple":
        layers[1]["ple"]["rows"] -= 1
    elif fault == "state":
        layers[3]["timing"]["matched_sha256"].pop()
    elif fault == "timing":
        layers[4]["timing"]["times_ns"][7][2] = 0
    elif fault == "order":
        layers[5]["timing"]["times_ns"].reverse()
    elif fault == "missing":
        layers.pop()
    elif fault == "repeat":
        rows[2] = {**rows[1], "index": 2}
    elif fault == "logits":
        rows[3]["batched_sha256"] = rows[4]["serial_sha256"]
    else:
        rows[4]["nll"][2] += 1e-5
    with pytest.raises(ValueError):
        audit.verify(run, parent)


def test_fresh_timing_does_not_authorize_a_different_cache(tmp_path):
    control, measured = read("decode"), read("decode")
    measured["identity"]["module_sha256"] = audit.sha(ROOT / "myron/quant/mlx_decode.py")
    measured["layers"][5]["timing"]["times_ns"][2][2] += 1000
    measured["layers"][5]["timing"]["matched_sha256"][-1] = "a" * 64
    (tmp_path / "results.json").write_text(json.dumps(measured))
    with pytest.raises(ValueError, match="changed dense layer or cache"):
        audit.state(tmp_path, control)
