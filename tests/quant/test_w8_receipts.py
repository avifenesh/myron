"""Corrupt the archived experiments, independent of the top-level file manifest."""

import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

pytest.importorskip("numpy")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools/quant"))
try:
    import report_w8
    import report_w8_refit as audit
finally:
    sys.path.pop(0)
RESULTS = ROOT / "benchmarks/receipts/quant"
BASE = "qwen3-w8-fp16-refit.json"
STARTS = "qwen3-w8-fp16-starts.json"
VALIDATION = "qwen3-w8-fp16-swiglu.json"


def read(name):
    return json.loads((RESULTS / name).read_bytes())


def test_frozen_nmse_uses_correctly_rounded_sums_on_all_python_versions():
    cpu = read("qwen4-w8-cpu.json")
    measured = report_w8.frozen(read("qwen4-w8-experts.json"), cpu)
    for layer, data in cpu["layers"].items():
        experts = data["experts"]
        energy = sum(Fraction(x["test"]["energy"]) for x in experts)
        for name in experts[0]["arms"]:
            error = sum(Fraction(x["arms"][name]["test"]) for x in experts)
            assert measured[layer]["cpu_contribution_nmse"][name] == float(error) / float(energy)


def hashes():
    return {k: audit.sha(RESULTS / k) for k in (BASE, STARTS, VALIDATION)}


@pytest.mark.parametrize("field", ["encoder", "model", "ties", "groups", "bytes", "projection", "swapped"])
def test_refit_rejects_corrupt_controls(field):
    trial = read(BASE)
    if field == "encoder":
        trial["encoder"] = "0" * 64
    elif field == "model":
        trial["source"]["qwen3-0.6b/model.safetensors"] = "0" * 64
    elif field == "ties":
        trial["groups"]["ties_changed"] += 1
    elif field == "groups":
        trial["groups"]["improved"] -= 1
    elif field == "bytes":
        trial["packs"]["refit"]["safetensors_bytes"] += 1
    elif field == "projection":
        del trial["errors"]["refit"]["mlp"]
    else:
        rows = trial["results"]["prefill"]
        rows["refit"], rows["oqfit"] = rows["oqfit"], rows["refit"]
    with pytest.raises(ValueError):
        audit.refit_results(trial, read("qwen3-w8-fp16-ablation.json"))


@pytest.mark.parametrize("field", ["first", "tail", "shape", "parent"])
def test_position_controls_reproduce_each_window(field):
    trial = read("qwen3-w8-fp16-positions.json")
    if field == "first":
        trial["rows"]["refit"][0][0][0] += 1e-4
    elif field == "tail":
        trial["rows"]["oqfit"][3][-1][0] *= 2
    elif field == "shape":
        trial["rows"]["refit.swap_mlp"].pop()
    else:
        trial["parent_sha256"] = "a" * 64
    with pytest.raises(ValueError):
        audit.positions(trial, read(BASE), hashes()[BASE])


@pytest.mark.parametrize("field", ["overlap", "missing", "row_hash"])
def test_interventions_must_use_the_complete_training_sweep(field):
    trial = read(STARTS)
    if field == "overlap":
        trial["rows"]["offsets"][0] = 0
    elif field == "missing":
        del trial["swaps"]["4.down_proj.dense"]
    else:
        trial["rows"]["rows_sha256"] = "1" * 64
    with pytest.raises(ValueError):
        audit.train_swaps(trial, read(BASE), hashes()[BASE])


@pytest.fixture(scope="module")
def best():
    return audit.train_swaps(read(STARTS), read(BASE), hashes()[BASE])


@pytest.mark.parametrize("field", ["choice", "sweep", "offset", "split", "rows", "count", "first", "tail"])
def test_gate_intervention_binds_selection_and_evaluation(field, best):
    trial = read(VALIDATION)
    if field == "choice":
        trial["layer"] -= 1
    elif field == "sweep":
        trial["sweep_sha256"] = "2" * 64
    elif field == "offset":
        trial["validation"]["offsets"][1] += 1
    elif field == "split":
        trial["validation"]["ids_sha256"] = read(BASE)["train"]["ids_sha256"]
    elif field == "rows":
        trial["observation"]["concentrated_rows"] = 1
    elif field == "count":
        trial["results"]["decode"]["anchor"].pop()
    elif field == "first":
        trial["results"]["first"]["conditional"][0][0] += 1
    else:
        trial["results"]["tail"]["conditional"][0][0] += 5
    with pytest.raises(ValueError):
        audit.swiglu(trial, read(BASE), best, hashes())


@pytest.mark.parametrize("field", ["context", "layout", "calibration", "group", "bank", "code"])
def test_transfer_rejects_leakage_and_missing_calibration(field):
    run = read("smol-w8-fp16-transfer.json")
    if field == "context":
        run["validation"]["contexts"][0] = run["train"]["contexts"][2]
    elif field == "layout":
        run["model"]["layout"][0] -= 1
    elif field == "calibration":
        run["layers"][7]["moment_sha256"] = run["layers"][6]["moment_sha256"]
    elif field == "group":
        run["layers"][0]["concentrated"] += 101
    elif field == "bank":
        run["packs"]["conditional"]["payload_bytes"] += 8
    else:
        run["code"]["bench_w8_transfer.py"] = "3" * 64
    with pytest.raises(ValueError):
        audit.transfer(run, audit.SOURCES["smol"], read(BASE))


@pytest.mark.parametrize("field", ["tensor", "gold", "argmax", "options", "score"])
def test_choice_panels_require_exact_prompts_and_valid_scores(field):
    run = read("qwen3-w8-fp16-arc.json")
    meta, values = run["rows"][0]
    if field == "tensor":
        run["tensors_sha256"]["conditional"] = run["tensors_sha256"]["refit"]
    elif field == "gold":
        meta[4] = (meta[4] + 1) % meta[3]
    elif field == "argmax":
        logits = values["dense"][3]
        values["dense"][2] = 32 + (logits.index(max(logits)) + 1) % len(logits)
    elif field == "options":
        values["dense"][3].pop()
    else:
        values["dense"][1] = -1
    with pytest.raises(ValueError):
        audit.choices(run, "arc", read(BASE), read(VALIDATION), hashes())


@pytest.mark.parametrize("field", ["moments", "trace", "route", "reuse", "coverage", "score", "state", "bytes", "tail"])
def test_qwen4_rejects_corrupt_bank_route_or_residual(field):
    run = read("qwen4-w8-refit.json")
    state = read("qwen4-w8-refit-states.json")["residual_sha256"]
    layer = run["layers"][6]
    if field == "moments":
        layer["calibration"]["counts"][0] += 1
    elif field == "trace":
        layer["moment64"]["prefill"]["route_sha256"] = "0" * 64
    elif field == "route":
        layer["refit64"]["decode"]["shared_slots"] = 0
    elif field == "reuse":
        layer["refit64"]["sha256"] = layer["stock64"]["sha256"]
    elif field == "coverage":
        run["layers"].pop()
    elif field == "score":
        run["results"]["decode"]["stock64"]["windows"].reverse()
    elif field == "state":
        state["bf16.prefill"] = "5" * 64
    elif field == "tail":
        run["results"]["tail"]["refit64"][1][0] += 1
    else:
        layer["refit64"]["file_bytes"] += 1
    with pytest.raises(ValueError):
        audit.routed(run, read("qwen4-w8-stream.json"), state,
                     read("qwen4-w8-states.json")["stream"]["residual_sha256"])


@pytest.mark.parametrize("field", ["history_sha256", "state_sha256", "receipt_sha256"])
def test_qwen4_final_state_is_bound_to_the_entire_run(field):
    state = read("qwen4-w8-refit-states.json")
    state[field] = "0" * 64
    with pytest.raises(ValueError, match="state provenance"):
        audit.state_hashes(read("qwen4-w8-refit.json"), RESULTS / "qwen4-w8-refit.json", state)


@pytest.mark.parametrize("fault", ["provenance", "precision", "factor", "missing", "labels", "prefill", "cached"])
def test_frozen_readout_checks_every_control_and_crossed_cell(fault):
    run = read("qwen4-w8-readout.json")
    rows = run["windows"][1]
    if fault == "provenance":
        run["audit"]["state_sha256"] = "0" * 64
    elif fault == "precision":
        run["code_sha256"] = "1" * 64
    elif fault == "factor":
        del rows["decode.wide"]
    elif fault == "missing":
        rows["prefill.single"]["grid64"].pop()
    elif fault == "labels":
        run["inputs"]["offsets"][1] += 1
    elif fault == "prefill":
        rows["prefill.wide"]["oqfit64"][24][2] += .25
    else:
        rows["decode.single"]["refit64"][24][0] = rows["decode.wide"]["refit64"][24][0]
    with pytest.raises(ValueError):
        audit.readout(run, read("qwen4-w8-refit.json"), read("qwen4-w8-refit-states.json"))


@pytest.mark.parametrize("fault", ["parent", "arithmetic", "provenance", "missing", "phase", "truncated",
                                   "negative", "nll", "within", "asymmetric", "triangle", "nan"])
def test_reference_cross_checks_conditional_identities(fault):
    run = read("qwen4-w8-reference.json")
    prior = read("qwen4-w8-readout.json")
    sample = run["windows"][1]
    row = sample["cross"]["refit64"]["prefill.decode"][24]
    if fault == "parent":
        run["readout_sha256"] = "0" * 64
    elif fault == "arithmetic":
        run["readout"] = "wide"
    elif fault == "provenance":
        run["audit"]["residual_sha256"]["refit64.decode"] = "a" * 64
    elif fault == "missing":
        del sample["within"]["oqfit64"]
    elif fault == "phase":
        del sample["cross"]["bf16"]["decode.prefill"]
    elif fault == "truncated":
        sample["within"]["stock64"]["decode.prefill"].pop()
    elif fault == "negative":
        row[0] = -1
    elif fault == "nll":
        row[2] += .1
    elif fault == "within":
        sample["within"]["refit64"]["decode.prefill"][24][2] += .1
    elif fault == "asymmetric":
        sample["within"]["oqfit64"]["prefill.decode"][24][1] = 1
    elif fault == "triangle":
        # At this position the dense argmax is unchanged, and neither
        # quantized trajectory agrees with it.
        row[1] = 1
    else:
        row[0] = float("nan")
    with pytest.raises(ValueError):
        audit.reference_cross(run, prior, audit.sha(RESULTS / "qwen4-w8-readout.json"))
