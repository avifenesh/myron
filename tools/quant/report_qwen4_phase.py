"""Verify and summarize the dense Qwen4 phase interventions without model weights."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from check_w8_states import history, unique
from report_w8 import COLUMNS, RESAMPLES, SEED, comparison, digest, require, sha
from report_w8_refit import mean_intervals


ROOT = Path(__file__).resolve().parents[2]
ARMS = ("ww", "cc", "cw", "wc", "gdn", "qsa", "cc_wide_ids", "ww_cached_ids")
SITES = [[1, 216], [7, 237]]
PARENT = "c7a43dad4dbd99e371055190b06e2e8aa7d8b82668b3afea6dfb7a3f6e6ad40f"
PHASE = "13e08404265247eda171fab84fc93a61dab3e6142fe901c10526e572de52cbef"
FIRST = "ca2f7363855317fd5195985ac30f560f80b2b0a9bd369a3bbba7606142fe445c"


def count(value, limit):
    require(type(value) is int and 0 <= value <= limit, "invalid count")


def check_diff(row):
    require(set(row) == {"prefix", "tail", "sites"} and len(row["sites"]) == 2, "residual regions")
    for name, n in (("prefix", 3072), ("tail", 1024)):
        block = row[name]
        count(block["changed_rows"], n)
        count(block["changed_values"], block["changed_rows"] * 8192)
        require(block["changed_values"] >= block["changed_rows"], "too few changed values")
    for stat in (row["prefix"], row["tail"], *row["sites"]):
        require(0 <= stat["nmse"] < math.inf and (stat["nmse"] == 0 or stat["changed_values"] > 0),
                "invalid residual error")
    for point in row["sites"]:
        count(point["changed_values"], 8192)
    require(sum(v["changed_values"] for v in row["sites"]) <= row["tail"]["changed_values"],
            "changed values outside tail")


def check_layers(layers, original, audit):
    require(len(layers) == len(original) == 40, "missing layers")
    for i, (layer, control) in enumerate(zip(layers, original, strict=True)):
        require(layer["index"] == control["index"] == i and layer["full"] is (i % 4 == 3)
                and layer["self_lock_windows"] == {"ww": 16, "cc": 1}, "layer order or self-lock")
        require(("ple" in layer) == (i == 1), "unexpected PLE")
        if i == 1:
            ple = layer["ple"]
            require(ple == dict(addressed_shards=128, rows=54460,
                    rows_sha256="807b32cc70a68afc5829d2bd71eac57014c627251fb45742d9eaa924902a282e",
                    payload_sha256="83f673d2a1e3c72e1822f2fe946f3de3ddbb1c454fc4fafd1daea20ca8e890f6"),
                    "unexpected test-only PLE gather")
        paths = layer["paths"]
        require(set(paths) == set(ARMS), "missing intervention")
        require(paths["ww"]["route_sha256"] == control["bf16"]["prefill"]["route_sha256"]
                and paths["cc"]["tail_sha256"] == control["bf16"]["decode"]["route_sha256"], "changed reference routes")
        for name in ARMS:
            arm = paths[name]
            for key in ("route_sha256", "tail_sha256", "ordered_sha256", "residual_sha256"):
                require(digest(arm[key]), "invalid layer digest")
            count(arm["changed_prefix"], 3072)
            count(arm["changed_tail"], 1024)
            require(len(arm["sites"]) == 2 and all(type(v) is bool for v in arm["sites"])
                    and sum(arm["sites"]) <= arm["changed_tail"], "bad site selection")
            same = arm["changed_prefix"] + arm["changed_tail"] == 0
            require(same == (arm["route_sha256"] == paths["ww"]["route_sha256"])
                    and (arm["changed_tail"] == 0) == (arm["tail_sha256"] == paths["ww"]["tail_sha256"]),
                    "route count contradicts digest")
            check_diff(arm["residual"])
            require(not arm["changed_prefix"] and not arm["residual"]["prefix"]["changed_rows"],
                    "different 192-row prefix")
            equal = not any(arm["residual"][region]["changed_rows"] for region in ("prefix", "tail"))
            require(equal == (arm["residual_sha256"] == paths["ww"]["residual_sha256"]),
                    "residual count contradicts digest")
        for arm, ref in (("cc_wide_ids", "ww"), ("ww_cached_ids", "cc")):
            require(all(paths[arm][k] == paths[ref][k] for k in paths[ref]
                        if k not in ("residual", "residual_sha256")), "wrong forced routes")
        # No QSA before layer 3. The GDN-only path and the all-attention
        # intervention must therefore be bit-identical through layer 2.
        if i < 3:
            require(paths["qsa"] == paths["ww"] and paths["gdn"] == paths["cw"], "early QSA change")
        local = layer["local"]
        count(local["mlp_changed_prefix"], 3072)
        count(local["mlp_changed_tail"], 1024)
        for field in ("attention", "mlp"):
            check_diff(local[field])
            require(not local[field]["prefix"]["changed_rows"] and not local["mlp_changed_prefix"],
                    "local prefix changed")
        if not i:
            require(paths["wc"]["residual"] == local["mlp"]
                    and paths["wc"]["changed_tail"] == local["mlp_changed_tail"]
                    and paths["wc"]["changed_prefix"] == local["mlp_changed_prefix"], "different input at layer zero")
    for arm, mode in (("ww", "prefill"), ("cc", "decode")):
        require(layers[-1]["paths"][arm]["residual_sha256"] == audit["residual_sha256"][f"bf16.{mode}"],
                "different parent residual")


def layer_summary(layers):
    result = {}
    for arm in ARMS:
        rows = [l["paths"][arm] for l in layers]
        result[arm] = {
            region: dict(first_changed_route=next((i for i, r in enumerate(rows) if r["changed_" + region]), None),
                         changed_routes=sum(r["changed_" + region] for r in rows),
                         first_changed_residual=next((i for i, r in enumerate(rows)
                                                      if r["residual"][region]["changed_rows"]), None),
                         final_nmse=rows[-1]["residual"][region]["nmse"])
            for region in ("prefix", "tail")
        }
        result[arm]["sites"] = [
            dict(first_route=next((i for i, row in enumerate(rows) if row["sites"][n]), None),
                 changed_routes=sum(row["sites"][n] for row in rows),
                 final_nmse=rows[-1]["residual"]["sites"][n]["nmse"])
            for n in range(2)
        ]
    local = {}
    for name in ("gdn", "qsa", "mlp"):
        indices = [i for i, l in enumerate(layers) if name == "mlp" or l["full"] == (name == "qsa")]
        part = "mlp" if name == "mlp" else "attention"
        local[name] = {}
        for region in ("prefix", "tail"):
            values = {i: layers[i]["local"][part][region] for i in indices}
            local[name][region] = dict(layers=len(indices),
                                       first_changed=next((i for i, r in values.items() if r["changed_rows"]), None),
                                       changed_rows=sum(r["changed_rows"] for r in values.values()),
                                       maximum_nmse=max(r["nmse"] for r in values.values()))
    local["mlp_route_changes"] = {s: sum(l["local"]["mlp_changed_" + s] for l in layers)
                                  for s in ("prefix", "tail")}
    local["mlp_changed_layers"] = [l["index"] for l in layers if l["local"]["mlp_changed_tail"]]
    return dict(paths=result, matched_input=local)


def analyze(run, ref, original):
    ident = original["identity"]
    require(run["identity"] == dict(parent_sha256=PARENT, inputs=ref["inputs"], arms=list(ARMS),
            sites=SITES, readout="single", columns=COLUMNS, mlx=ident["mlx"], device=ident["device"],
            revision=ident["revision"], code_sha256=sha(ROOT / "tools/quant/ablate_qwen4_phase.py"),
            projection_sha256=sha(ROOT / "tools/quant/inspect_w8_readout.py"))
            and run["text_tensors"] == original["text_tensors"] == 1102 and digest(run["state_sha256"])
            and run["peak_bytes"] > 0, "phase identity")
    check_layers(run["layers"], original["layers"], ref["audit"])
    windows = run["windows"]
    require(len(windows) == 16 and all(set(w) == {"ww", "cc"} and all(set(z) == set(ARMS) for z in w.values())
                                       for w in windows), "missing score rows")
    scores = {}
    summary = layer_summary(run["layers"])
    summary["against"] = {}
    for key, other, direction in (("ww", "cc", "prefill.decode"), ("cc", "ww", "decode.prefill")):
        values = {}
        for arm in ARMS:
            z = np.asarray([w[key][arm] for w in windows])
            require(z.shape == (16, 64, 3) and z.dtype.kind in "iuf" and (z >= 0).all()
                    and np.isfinite(z).all() and np.isin(z[..., 1], [0, 1]).all(), "phase score")
            scores[key, arm] = z
            vals = z.mean(axis=1)
            values[arm] = dict(kl=float(vals[:, 0].mean()), agreement=int(z[..., 1].sum()),
                               nll=float(vals[:, 2].mean()), sites=[z[i, j - 192].tolist() for i, j in SITES],
                               kl_ci95=mean_intervals(vals[:, :1], ["kl"])["kl"]["ci95"])
        require(np.array_equal(scores[key, other], [w["cross"]["bf16"][direction] for w in ref["windows"]])
                and (scores[key, key][..., 0] == 0).all() and (scores[key, key][..., 1] == 1).all(),
                "changed dense controls")
        summary["against"][key] = values
    same = scores["ww", "cc"][..., 1]
    for arm in ARMS:
        a, b = scores["ww", arm], scores["cc", arm]
        require(np.array_equal(a[..., 2], b[..., 2]) and not np.any(same + a[..., 1] + b[..., 1] == 2),
                "inconsistent labels or argmax")
    summary["reduction_vs_opposite"] = {}
    for key, other in (("ww", "cc"), ("cc", "ww")):
        baseline = scores[key, other][..., 0].mean(axis=1)
        results = summary["reduction_vs_opposite"][key] = {}
        for k in ARMS:
            if k in (key, other):
                continue
            trial = scores[key, k][..., 0].mean(axis=1)
            results[k] = comparison(baseline, trial)
            loo = 100 * (1 - (trial.sum() - trial) / (baseline.sum() - baseline))
            results[k]["leave_one_window_out_pct"] = [float(loo.min()), float(loo.max())]
    delta = scores["ww", "cc"][..., 2] - scores["ww", "ww"][..., 2]
    summary["cached_minus_wide_nll"] = mean_intervals(delta.mean(axis=1)[:, None], ["nll"])["nll"]
    return summary


def first_layer(first, run):
    """The substage trace reconstructs four paths in a separate process."""
    layers = run["layers"][0]["paths"]
    require(first["phase_sha256"] == PHASE and first["code_sha256"] == sha(ROOT / "tools/quant/trace_qwen4_first.py")
            and first["shards"] == [f"model-{n:05}-of-00033.safetensors" for n in (11, 12, 31, 32, 33)]
            and first["columns"] == ["prefix_rows", "tail_rows", "tail_values"]
            and first["controls"] == {k: {name: layers[k][name] for name in ("ordered_sha256", "residual_sha256")}
                                      for k in ("ww", "cc", "cw", "wc")}, "first layer controls")
    windows = first["windows"]
    require(len(windows) == 16, "first layer window count")
    widths = {
        "attention": dict(mix=2048, inject=4, qkv=8192, z=4096, a=32, b=32, q=2048, k=2048, v=4096,
                          scan=4096, norm=4096, output=2048, residual=8192),
        "mlp": dict(mix=2048, inject=4, logits=256, ids=8, weights=8, routed=8 * 2048, combined=2048,
                    shared=2048, residual=8192),
    }
    report = {}
    for group, axes in (("attention", ("mix", "input", "conv", "scan", "norm", "output")),
                        ("mlp", ("mix", "router", "routed", "shared"))):
        names = ["all", *axes, *("except_" + axis for axis in axes)]
        if group == "mlp":
            names += ["wide_unsorted", "narrow_sorted"]
        for w in windows:
            require(set(w[group]) == set(names), "missing width intervention")
            if group == "attention":
                require(set(w["routes"]) == set(w["carries"]) == set(names), "missing carry or route")
            for k in names:
                require(w[group][k].keys() == widths[group].keys(), "missing first layer stage")
                for field, width in widths[group].items():
                    prefix, tail, elements = w[group][k][field]
                    count(prefix, 192 if k == "wide_unsorted" else 0)
                    count(tail, 64)
                    count(elements, width * tail)
                    require(elements >= tail, "tail bit count")
                if group == "attention":
                    carry, positions = w["carries"][k], w["routes"][k]
                    count(carry["state"], 32 * 128 * 128)
                    count(carry["conv"], 3 * 8192)
                    require(positions == sorted(set(positions)) and all(type(t) is int and 192 <= t < 256
                            for t in positions) and len(positions) <= w[group][k]["residual"][1], "route offsets")
        report[group] = {k: {field: [sum(w[group][k][field][j] for w in windows) for j in range(3)]
                             for field in widths[group]} for k in names}
        local = run["layers"][0]["local"][group]["tail"]
        require(report[group]["all"]["residual"] == [0, local["changed_rows"], local["changed_values"]],
                "different matched-input residuals")
    report["columns"] = first["columns"]
    report["carries"] = {k: {c: sum(w["carries"][k][c] for w in windows) for c in ("state", "conv")}
                         for k in report["attention"]}
    report["routes"] = {k: [[i, t] for i, w in enumerate(windows) for t in w["routes"][k]]
                        for k in report["attention"]}
    require(len(report["routes"]["all"]) == layers["cw"]["changed_tail"]
            and layers["cw"]["tail_sha256"] == layers["cc"]["tail_sha256"]
            and layers["wc"]["ordered_sha256"] == layers["ww"]["ordered_sha256"], "first layer route mismatch")
    flips = []
    for i, w in enumerate(windows):
        require([f["position"] for f in w["flips"]] == w["routes"]["all"], "missing margin record")
        for f in w["flips"]:
            a, b = f["wide"], f["cached_attention"]
            require(f["window"] == i and len(a) == len(set(a)) == len(b) == len(set(b)) == 8
                    and len(set(a) & set(b)) == 7 and all(type(t) is int and 0 <= t < 256 for t in a + b),
                    "changed expert set")
            z = np.asarray(f["boundary"])
            require(z.shape == (2, 2) and np.isfinite(z).all() and (z[:, 0] >= z[:, 1]).all(), "logit margin")
            flips.append(dict(window=i, position=f["position"], margins=(z[:, 0] - z[:, 1]).tolist(),
                              removed=sorted(set(a) - set(b)), added=sorted(set(b) - set(a))))
    report["flips"] = flips
    return report


def verify_state(folder, run):
    """Optional independent byte audit of all eight terminal BF16 tensors."""
    progress = json.loads((folder / "progress.json").read_bytes(), object_pairs_hook=unique)
    require(progress == {k: run[k] for k in ("identity", "layers", "state_sha256")}, "stale progress")
    complete = hashlib.sha256()
    with (folder / "state-40.safetensors").open("rb") as f:
        n = f.read(8)
        size = int.from_bytes(n, "little")
        require(len(n) == 8 and 0 < size <= 2**20, "state header")
        header = f.read(size)
        complete.update(n + header)
        meta = json.loads(header, object_pairs_hook=unique)
        require(meta.pop("__metadata__")["history_sha256"] == history(run) and set(meta) == set(ARMS),
                "state identity")
        offset = 0
        for k, entry in sorted(meta.items(), key=lambda item: item[1]["data_offsets"][0]):
            end = offset + 16 * 256 * 8192 * 2
            require(entry == dict(dtype="BF16", shape=[16, 256, 8192], data_offsets=[offset, end]),
                    "wrong tensor layout")
            tensor = hashlib.sha256()
            while offset < end:
                raw = f.read(min(2**20, end - offset))
                require(raw, "short residual")
                complete.update(raw)
                tensor.update(raw)
                offset += len(raw)
            require(tensor.hexdigest() == run["layers"][-1]["paths"][k]["residual_sha256"], "tensor mismatch")
        require(not f.read(1) and complete.hexdigest() == run["state_sha256"], "changed full state")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--state-dir", type=Path, help="also verify the terminal state file and progress journal")
    args = p.parse_args()
    ref_path = args.results / "qwen4-w8-reference.json"
    dense = args.results / "qwen4-w8-refit.json"
    data = args.results / "qwen4-bf16-phase.json"
    ref = json.loads(ref_path.read_bytes(), object_pairs_hook=unique)
    require(sha(ref_path) == PARENT and sha(dense) == ref["audit"]["receipt_sha256"], "changed parent")
    detail = args.results / "qwen4-bf16-first.json"
    require(sha(data) == PHASE and sha(detail) == FIRST, "changed phase or first layer receipt")
    run = json.loads(data.read_bytes(), object_pairs_hook=unique)
    report = analyze(run, ref, json.loads(dense.read_bytes(), object_pairs_hook=unique))
    report["first"] = first_layer(json.loads(detail.read_bytes(), object_pairs_hook=unique), run)
    if args.state_dir:
        verify_state(args.state_dir, run)
    print(json.dumps(dict(receipt_sha256=PHASE, first_sha256=FIRST, seed=SEED, draws=RESAMPLES, **report),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
