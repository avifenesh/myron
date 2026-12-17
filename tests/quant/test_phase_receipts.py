"""Invalidate the controls behind the dense execution-shape comparison."""

import json
from pathlib import Path
import sys

import pytest

pytest.importorskip("numpy")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/quant"))
try:
    import report_qwen4_phase as audit
finally:
    sys.path.pop(0)


def read(name):
    path = ROOT / "benchmarks/receipts/quant" / f"qwen4-{name}.json"
    return json.loads(path.read_bytes(), object_pairs_hook=audit.unique)


@pytest.fixture(scope="module")
def reference():
    return read("w8-reference"), read("w8-refit")


@pytest.mark.parametrize("fault", [
    "sites", "prefix", "route", "ple", "order", "counts", "qsa", "local", "terminal",
    "incomplete", "label", "argmax", "direction", "negative", "nonfinite",
])
def test_phase_comparison_rejects_broken_controls(reference, fault):
    run = read("bf16-phase")
    layer = run["layers"][0]
    row = run["windows"][0]
    if fault == "sites":
        run["identity"]["sites"][0][1] -= 1
    elif fault == "prefix":
        stat = run["layers"][39]["paths"]["cc"]["residual"]["prefix"]
        stat.update(changed_rows=1, changed_values=3)
    elif fault == "route":
        layer["paths"]["cc"]["tail_sha256"] = layer["paths"]["ww"]["tail_sha256"]
    elif fault == "ple":
        run["layers"][1]["ple"] = reference[1]["layers"][1]["ple"]
    elif fault == "order":
        layer["paths"]["ww_cached_ids"]["ordered_sha256"] = layer["paths"]["ww"]["ordered_sha256"]
    elif fault == "counts":
        layer["paths"]["cw"]["residual"]["tail"]["changed_values"] = 1
    elif fault == "qsa":
        run["layers"][2]["paths"]["qsa"] = layer["paths"]["cw"]
    elif fault == "local":
        layer["local"]["mlp_changed_tail"] = 1
    elif fault == "terminal":
        run["layers"][-1]["paths"]["cc"]["residual_sha256"] = "a" * 64
    elif fault == "incomplete":
        row["ww"]["qsa"].pop()
    elif fault == "label":
        row["ww"]["wc"][17][2] += .01
    elif fault == "argmax":
        row["ww"]["wc"][0][1] = 1
        row["cc"]["wc"][0][1] = 1 - row["ww"]["cc"][0][1]
    elif fault == "direction":
        row["ww"]["cc"][0][0] += .01
    elif fault == "negative":
        row["cc"]["cw"][0][0] = -1
    else:
        row["cc"]["gdn"][0][2] = float("inf")
    with pytest.raises(ValueError):
        audit.analyze(run, *reference)


@pytest.mark.parametrize("fault", [
    "script", "control", "shards", "axis", "stage", "count", "carry", "margin", "expert", "position", "residual",
])
def test_first_layer_requires_matched_stages_and_valid_margins(fault):
    run = read("bf16-first")
    w = run["windows"][3]
    if fault == "script":
        run["code_sha256"] = "1" * 64
    elif fault == "control":
        run["controls"]["ww"]["ordered_sha256"] = run["controls"]["cc"]["ordered_sha256"]
    elif fault == "shards":
        run["shards"].pop()
    elif fault == "axis":
        del w["attention"]["except_scan"]
    elif fault == "stage":
        del w["mlp"]["routed"]["weights"]
    elif fault == "count":
        w["attention"]["scan"]["qkv"][1] = 1
    elif fault == "carry":
        w["carries"]["conv"]["state"] = 32 * 128 * 128 + 1
    elif fault == "margin":
        w["flips"][0]["boundary"][1].reverse()
    elif fault == "expert":
        w["flips"][0]["wide"][1] = w["flips"][0]["wide"][0]
    elif fault == "position":
        w["flips"][0]["position"] -= 1
    else:
        w["mlp"]["all"]["residual"][2] += 1
    with pytest.raises(ValueError):
        audit.first_layer(run, read("bf16-phase"))


def test_phase_state_audit_binds_journal_to_file(tmp_path):
    run = read("bf16-phase")
    progress = {k: run[k] for k in ("identity", "layers", "state_sha256")}
    (tmp_path / "progress.json").write_text(json.dumps(progress))
    header = json.dumps(dict(__metadata__=dict(history_sha256="0" * 64))).encode()
    (tmp_path / "state-40.safetensors").write_bytes(len(header).to_bytes(8, "little") + header)
    with pytest.raises(ValueError, match="state identity"):
        audit.verify_state(tmp_path, run)
    progress["layers"] = progress["layers"][:-1]
    (tmp_path / "progress.json").write_text(json.dumps(progress))
    with pytest.raises(ValueError, match="stale progress"):
        audit.verify_state(tmp_path, run)
