"""Replay matched W8 refit and context-length comparisons with NumPy only."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from check_w8_states import unique
from report_w8 import (
    COLUMNS,
    OQ,
    RESAMPLES,
    SEED,
    SPLITS,
    STREAM_SHA,
    bank_size,
    comparison,
    digest,
    offsets,
    qwen3,
    require,
    scores_for,
    sha,
    state_hashes,
    stream,
    summarize,
)
from w8_transfer_sources import ARMS as TRANSFER_ARMS
from w8_transfer_sources import SCRIPTS, SOURCES, VARIANTS, payload
import w8_choice_data as tasks

ROOT = Path(__file__).resolve().parents[2]
CONTROLS = ("dense", "stock64", "moment", "oqfit")
ARMS = {*CONTROLS, "refit"}
REGIONS = ("mlp", "self_attn", "tied")
WIDTHS = {"first": 1, "rest": 255, "prefill": 256, "tail": 64, "decode": 64}
PINS = {
    "utils": "3a847a0d3bb8d29ff52367f00715d11a7f748aaac80c79a49f18f3cb139d58c7",
    "cache": "cd154b304a8e5ccc09ca7459cdf40c95ea0eaaf536dd4c7efb3fb5402c7ef016",
    "qwen3": "7e29b7055d8e526a0ede6e2740a3038ad24d0cef6a1abb446c411d3fbd0efa2d",
    "oq": OQ,
}
# The bench_w8_choices.py that wrote the two committed panels. It compared the dense prefill with itself, so their
# zero dense KL does not show that a second prefill gives the same logits. The current file checks that.
CHOICES_ONE_PREFILL = "5b7f761cb42c3f504bf31189985e53fb162f065c29cfc020c1af56b657438417"


def mean_intervals(delta, names):
    """Bound memory while resampling paired differences on full question sets."""
    rng = np.random.default_rng(SEED)
    draws = []
    for start in range(0, RESAMPLES, 256):
        draw = rng.integers(0, len(delta), (min(256, RESAMPLES - start), len(delta)))
        draws.append(delta[draw].mean(axis=1))
    ci = np.quantile(np.concatenate(draws), [0.025, 0.975], axis=0)
    return {key: {"mean": delta[:, i].mean(), "ci95": ci[:, i].tolist()}
            for i, key in enumerate(names)}


def paired_metrics(a, b):
    """Mean differences over paired windows, in percentage points and nats."""
    delta = np.asarray(b, dtype=float)[:, 1:] - np.asarray(a, dtype=float)[:, 1:]
    delta[:, 0] *= 100
    return mean_intervals(delta, ("top1_pp", "nll"))


def panel(rows, arms, count, width, dense="dense", refit="refit", baselines=("moment", "oqfit")):
    require(set(rows) == set(arms), "arm coverage")
    for k, values in rows.items():
        v = np.asarray(values)
        require(v.shape == (count, 3) and v.dtype.kind in "iuf" and np.isfinite(v).all() and (v >= 0).all()
                and (v[:, 1] <= 1).all() and (np.rint(v[:, 1] * width) == v[:, 1] * width).all(),
                f"invalid {k} window scores")
    summary = summarize(rows, dense, [(k, refit) for k in baselines])
    summary["paired_delta"] = {k: paired_metrics(rows[k], rows[refit]) for k in baselines}
    return summary


def paired_positions(phases, arms):
    """Check the full sum and constrain the matched final 64 to its parent window."""
    require(set(phases) == set(WIDTHS) and all(set(v) == set(arms) for v in phases.values()), "validation coverage")
    for arm in arms:
        first, rest, full, tail = (np.asarray(phases[k][arm]) for k in ("first", "rest", "prefill", "tail"))
        require(first.shape == rest.shape == full.shape == tail.shape == (32, 3)
                and np.allclose((first + 255 * rest) / 256, full, rtol=1e-13, atol=0),
                "first + rest do not match prefill")
        check_tail(rest, tail, 255)


def check_tail(full, tail, width):
    """A reported tail leaves a valid prefix for KL, top-1 count and NLL."""
    prefix = width * np.asarray(full) - 64 * np.asarray(tail)
    require((prefix >= -1e-12).all() and (prefix[:, 1] <= width - 64).all(), "tail outside prefill")


def refit_results(run, prior):
    require(run["pins"] == PINS and run["encoder"] == sha(ROOT / "myron/quant/mlx_affine.py"),
            "wrong encoder or dependency")
    require(all(run[k] == prior[k] for k in ("dtype", "device", "mlx", "source", "train", "test"))
            and run["columns"] == COLUMNS and digest(run["moments_sha256"])
            and offsets(run["train"]["offsets"], 8, 256) and offsets(run["test"]["offsets"], 32, 257)
            and run["train"]["ids_sha256"] != run["test"]["ids_sha256"]
            and 0 < run["calibration_s"] < math.inf, "calibration or source mismatch")
    groups = run["groups"]
    require(set(groups) == {"improved", "tied", "worse", "ties_changed"}
            and all(type(v) is int and v >= 0 for v in groups.values())
            and groups["improved"] + groups["tied"] == 595_984_384 // 64
            and groups["worse"] == groups["ties_changed"] == 0, "reloaded group loss")
    require(set(run["packs"]) == ARMS and set(run["errors"]) == ARMS - {"dense"}
            and set(run["results"]) == {"prefill", "decode", "tail"}, "missing refit measurements")
    for name, pack in run["packs"].items():
        require(pack["payload_bytes"] == (1_192_099_840 if name == "dense" else 633_364_480)
                and 0 < pack["encode_s"] < math.inf and pack["safetensors_bytes"] > pack["payload_bytes"]
                and digest(pack["weights_sha256"]) and digest(pack["tensors_sha256"]), f"{name} pack")
        if name != "dense":
            require(pack["safetensors_bytes"] == run["packs"]["stock64"]["safetensors_bytes"], "file size")
            require(set(run["errors"][name]) == set(REGIONS), "missing projection family")
            for values in run["errors"][name].values():
                require(set(values) == {"nmse", "weighted_nmse", "dc_share", "exact", "zero_distance_in_steps"}
                        and all(math.isfinite(v) and v >= 0 for v in values.values()), "weight statistics")
        if name in CONTROLS:
            require(pack["weights_sha256"] == prior["packs"][name]["weights_sha256"]
                    and run["errors"].get(name) == prior["errors"].get(name)
                    and all(run["results"][phase][name][:n] == prior["results"][phase][name]
                            for phase, n in (("prefill", 32), ("decode", 8))), f"changed control {name}")
        if name in ("dense", "stock64"):
            require(pack["safetensors_bytes"] == prior["packs"][name]["safetensors_bytes"],
                    "changed serialized control size")
    for field in ("weights_sha256", "tensors_sha256"):
        require(len({v[field] for v in run["packs"].values()}) == len(ARMS), "repeated pack")
    for arm in ARMS:
        check_tail(run["results"]["prefill"][arm], run["results"]["tail"][arm], 256)
    weighted = {key: {reg: values[reg]["weighted_nmse"] for reg in REGIONS}
                for key, values in run["errors"].items()}
    return {
        "groups": groups, "weighted_nmse": weighted, "calibration_s": run["calibration_s"],
        "encode_s": {k: v["encode_s"] for k, v in run["packs"].items() if k != "dense"},
        "phases": {mode: panel(rows, ARMS, 32, 256 if mode == "prefill" else 64)
                   for mode, rows in run["results"].items()},
    }


def positions(run, base, parent):
    require(run["parent_sha256"] == parent and run["columns"] == COLUMNS
            and run["edges"] == [0, 1, 2, 4, 8, 16, 32, 64, 128, 192, 256], "position identity")
    widths = np.diff(run["edges"])
    arms = {"dense", "refit", "oqfit"} | {f"{k}.swap_{part}" for k in ("refit", "oqfit") for part in REGIONS}
    rows = {k: np.asarray(v, dtype=float) for k, v in run["rows"].items()}
    require(set(rows) == arms, "incomplete substitutions")
    for k, arr in rows.items():
        require(arr.shape == (32, len(widths), 3) and np.isfinite(arr).all() and (arr >= 0).all()
                and (arr[:, :, 1] <= 1).all() and (arr[:, :, 1] * widths % 1 == 0).all(), k)
        if k in base["packs"]:
            require(np.array_equal(arr[:, -1], base["results"]["tail"][k]) and np.allclose(
                np.average(arr, axis=1, weights=widths), base["results"]["prefill"][k], rtol=1e-13, atol=0),
                f"unreproduced projection control: {k}")
    result = {}
    for key, start, end in (("first", 0, 1), ("rest", 1, len(widths)), ("all", 0, len(widths))):
        hits = {k: np.average(v[:, start:end], axis=1, weights=widths[start:end]) for k, v in rows.items()}
        summary = panel(hits, arms, 32, sum(widths[start:end]), baselines=("oqfit",))
        summary["substitutions"] = {k: comparison(hits[k.split(".")[0]][:, 0], v[:, 0])
                                    for k, v in hits.items() if ".swap_" in k}
        result[key] = summary
    return result


def train_swaps(run, base, parent):
    meta = run["rows"]
    n = base["train"]["offsets"][-1] + 256
    offsets = [i * (n // 64) + n // 128 for i in range(64)]
    require(run["parent_sha256"] == parent and run["columns"] == COLUMNS
            and meta["offsets"] == offsets and meta["rows_sha256"] ==
            "225ca23ea0051600a6980b3ec2f365751da9bb8ae6255a1c52cdf8a6ef272337"
            and 0 < meta["distinct_inputs"] <= len(offsets)
            and min(abs(i - j) for i in offsets for j in base["train"]["offsets"]) > 256, "start rows")
    controls = run["controls"]
    require(set(controls) == {"dense", "refit", "oqfit"}, "missing start controls")
    expected = {f"{i}.{p}.{k}" for i in range(28) for p in ("gate_proj", "up_proj", "down_proj")
                for k in ("dense", "oqfit")}
    require(set(run["swaps"]) == expected, "missing start intervention")
    rows = {**controls, **run["swaps"]}
    scores = panel(rows, set(controls) | expected, 64, 1, baselines=("oqfit",))
    kl = np.asarray(controls["refit"])[:, 0]
    best = {}
    for source in ("dense", "oqfit"):
        names = sorted((k for k in expected if k.endswith("." + source)), key=lambda k: scores["means"][k]["kl"])
        first, second = names[:2]
        best[source] = {"first": first, "second": second, "first_kl": scores["means"][first]["kl"],
                        "second_kl": scores["means"][second]["kl"],
                        "effect": comparison(kl, np.asarray(rows[first])[:, 0])}
    return {"distinct_inputs": meta["distinct_inputs"], "controls": {k: scores["means"][k] for k in controls},
            "best_swaps": best}


def swiglu(run, base, starts, hashes):
    require(run["parent_sha256"] == hashes["qwen3-w8-fp16-refit.json"]
            and run["sweep_sha256"] == hashes["qwen3-w8-fp16-starts.json"]
            and run["source_sha256"] == sha(ROOT / "myron/quant/mlx_swiglu.py")
            and all(v["first"] == f"{run['layer']}.up_proj.{k}" for k, v in starts["best_swaps"].items()),
            "unbound layer choice")
    validation = run["validation"]
    require(run["columns"] == COLUMNS and validation["source_sha256"] == SPLITS["validation"]
            and validation["offsets"] == np.linspace(0, 262080, 32, dtype=int).tolist()
            and validation["rows_sha256"] == "007dc1d4435569a1970f24bc5c6f820e14bade00946771c2b16f39509e9601b7"
            and validation["ids_sha256"] == "5589175bd3ba8ced31b19b38ddd60715ea7779fdd8b3653f73eb973ee44dc76a"
            and all(validation["ids_sha256"] != base[k]["ids_sha256"] for k in ("train", "test")),
            "validation windows")
    obs = run["observation"]
    require(digest(obs["input_sha256"]) and digest(obs["importance_sha256"]) and obs["start_count"] == 8
            and 0 < obs["concentrated_rows"] <= 3072 and 0 <= obs["channel"] < 3072 and 0 <= obs["axis"] < 1024
            and 0 <= obs["ordinary_share"] <= 1 and 0 <= obs["conditional_share"] <= 1
            and 0 <= obs["gate_energy_at_start"] <= 1, "invalid training capture")
    changes = {"conditional", "anchor", "concentrated"}
    arms = {"dense", "refit", "oqfit"} | changes
    require(set(run["packs"]) == changes and set(run["diagnostics"]) == arms, "projection coverage")
    for k, v in run["packs"].items():
        require(v["payload_bytes"] == 633_364_480 and v["safetensors_bytes"] ==
                base["packs"]["refit"]["safetensors_bytes"] and 0 < v["extra_encode_s"] < math.inf
                and digest(v["weights_sha256"]) and digest(v["tensors_sha256"]), "changed layout")
        d = run["diagnostics"][k]
        limit = (obs["concentrated_rows"] if k == "concentrated" else 3072) * 16
        require(type(d["groups_better"]) is int and type(d["groups_worse"]) is int
                and 0 <= d["groups_better"] <= limit and d["groups_worse"] == 0
                and 0 <= d["start_sse"] <= d["sse"], "invalid conditional reconstruction")
    diag = run["diagnostics"]
    require(diag["anchor"]["groups_better"] >= max(diag[k]["groups_better"] for k in ("conditional", "concentrated"))
            and diag["dense"]["sse"] == diag["dense"]["start_sse"] == 0
            and diag["refit"]["groups_better"] == diag["refit"]["groups_worse"] == 0, "conditional controls")
    for field in ("tensors_sha256", "weights_sha256"):
        require(len({v[field] for v in [*run["packs"].values(), base["packs"]["refit"]]}) == 4,
                "missing distinct conditional packs")
    phases = run["results"]
    paired_positions(phases, arms)
    return {"layer": run["layer"], "observation": obs, "diagnostics": run["diagnostics"],
            "phases": {k: panel(v, arms, 32, WIDTHS[k], refit="conditional",
                                baselines=("refit", "oqfit", "anchor", "concentrated")) for k, v in phases.items()}}


def transfer(run, pin, reference):
    """No validation choices: same full-layer protocol and threshold for every model and precision."""
    files = [*(ROOT / "tools/quant" / name for name in SCRIPTS),
             ROOT / "myron/quant/mlx_affine.py", ROOT / "myron/quant/mlx_swiglu.py"]
    require(run["model"] == pin and run["columns"] == COLUMNS
            and run["code"] == {f.name: sha(f) for f in files}
            and all(run[k] == reference[k] for k in ("dtype", "mlx", "device")), "transfer identity")
    n_layers, width, hidden, total, _ = pin["layout"]
    contexts = []
    for split, n, size in (("train", 8, 256), ("validation", 32, 257)):
        info = run[split]
        require(info["source_sha256"] == SPLITS[split] and offsets(info["offsets"], n, size)
                and digest(info["ids_sha256"]) and len(info["contexts"]) == n
                and all(map(digest, info["contexts"])), "transfer context coverage")
        contexts.extend(info["contexts"])
    require(run["train"]["ids_sha256"] != run["validation"]["ids_sha256"] and len(set(contexts)) == 40,
            "train/validation overlap")
    require(digest(run["moments_sha256"]) and [v["index"] for v in run["layers"]] == list(range(n_layers)),
            "transfer layer coverage")
    for suffix in ("capture_sha256", "moment_sha256"):
        hashes = {v[suffix] for v in run["layers"]}
        require(len(hashes) == n_layers and all(map(digest, hashes)), "transfer calibration")
    for row in run["layers"]:
        require(all(type(row[k]) is int for k in ("selected", *VARIANTS))
                and 0 <= row["selected"] <= hidden
                and 0 <= row["conditional"] <= row["anchor"] <= hidden * width // 64
                and 0 <= row["concentrated"] <= min(row["anchor"], row["selected"] * width // 64),
                "transfer group coverage")
    groups = {k: sum(v[k] for v in run["layers"]) for k in ("selected", *VARIANTS)}
    require(set(run["encode_s"]) == {"stock64", "oqfit", "refit"}
            and all(0 < v < math.inf for v in [*run["encode_s"].values(), run["intervention_s"]]),
            "transfer timing")
    packs = run["packs"]
    require(set(packs) == set(TRANSFER_ARMS), "transfer pack coverage")
    for tag, blob in packs.items():
        require(blob["payload_bytes"] == (total * 2 if tag == "dense" else payload(pin))
                and blob["safetensors_bytes"] > blob["payload_bytes"]
                and (tag == "dense" or blob["safetensors_bytes"] == packs["refit"]["safetensors_bytes"])
                and digest(blob["weights_sha256"]) and digest(blob["tensors_sha256"]), "transfer serialization")
    for field in ("weights_sha256", "tensors_sha256"):
        require(len({packs[k][field] for k in TRANSFER_ARMS[:4]}) == 4, "transfer control weights")
        for tag in VARIANTS:
            require((packs[tag][field] == packs["refit"][field]) == (groups[tag] == 0), "transfer no-op")
    phases = run["results"]
    paired_positions(phases, TRANSFER_ARMS)
    result = {}
    for mode, rows in phases.items():
        for tag in VARIANTS:
            require(groups[tag] or rows[tag] == rows["refit"], "identical weights with different scores")
        scores = panel(rows, TRANSFER_ARMS, 32, WIDTHS[mode], refit="conditional",
                       baselines=("refit", "oqfit", "anchor", "concentrated"))
        for k in ("oqfit", "anchor", "concentrated"):
            scores["paired_kl"][f"{k}_vs_refit"] = comparison(np.asarray(rows["refit"])[:, 0],
                                                              np.asarray(rows[k])[:, 0])
        result[mode] = scores
    return {"groups": groups, "payload": payload(pin), "phases": result}


def choice_delta(incumbent, trial):
    """Exact two-sided McNemar test, only on discordant correct/incorrect pairs."""
    wins = int(np.sum(~incumbent & trial))
    losses = int(np.sum(incumbent & ~trial))
    n = wins + losses
    tail = sum(math.comb(n, k) for k in range(min(wins, losses) + 1))
    return {"wins": wins, "losses": losses, "delta_pp": 100 * (wins - losses) / len(trial),
            "p_two_sided": min(1., (2 * tail) / (1 << n))}


def choices(run, name, base, conditional, hashes):
    code = {f: sha(ROOT / "tools/quant" / f) for f in ("bench_w8_choices.py", "w8_choice_data.py")}
    require(run["split"] == name and run["source_sha256"] == tasks.SPLITS[name][0]
            and run["template_sha256"] == tasks.TEMPLATE and run["columns"] == tasks.COLS
            and run["code"] in (code, {**code, "bench_w8_choices.py": CHOICES_ONE_PREFILL})
            and run["parent_sha256"] == hashes["qwen3-w8-fp16-refit.json"]
            and run["validation_sha256"] == hashes["qwen3-w8-fp16-swiglu.json"]
            and all(run[k] == base[k] for k in ("device", "mlx", "dtype")), "choice identity")
    arms = tasks.ARMS
    packs = {**base["packs"], **conditional["packs"]}
    require(run["tensors_sha256"] == {k: packs[k]["tensors_sha256"] for k in arms}, "choice weights")
    rows = run["rows"]
    require(len(rows) == tasks.SPLITS[name][1] and len({r[0][1] for r in rows}) == len(rows)
            and tasks.fingerprint([r[0] for r in rows]) == run["inputs_sha256"] == tasks.INPUTS[name],
            "choice inputs or answers")
    forced, unforced, tied = {}, {}, {}
    summary, contrasts = {}, {}
    gold = np.array([r[0][4] for r in rows])
    for k in arms:
        best = []
        ties = []
        for meta, values in rows:
            require(set(values) == set(arms), "choice coverage")
            kl, nll, top, logits = values[k]
            require(0 <= kl < math.inf and 0 <= nll < math.inf and (k != "dense" or kl == 0)
                    and type(top) is int and 0 <= top < 151936 and len(logits) == meta[3]
                    and all(math.isfinite(z) for z in logits), "choice scores")
            idx = logits.index(max(logits))
            require(not 32 <= top < 32 + meta[3] or top == 32 + idx, "inconsistent answer argmax")
            require(nll + 1e-5 >= math.log(sum(math.exp(z - max(logits)) for z in logits))
                    + max(logits) - logits[meta[4]], "impossible answer NLL")
            best.append(idx)
            ties.append(logits.count(logits[idx]) > 1)
        forced[k] = np.array(best)
        tied[k] = np.asarray(ties)
        unforced[k] = np.array([v[k][2] for _, v in rows])
        summary[k] = {
            "correct": int((forced[k] == gold).sum()), "ties": int(tied[k].sum()),
            "unrestricted_correct": int((unforced[k] == 32 + gold).sum()),
            "matched_dense": int((forced[k] == forced["dense"]).sum()),
            "full_argmax_matches": int((unforced[k] == unforced["dense"]).sum()),
            "kl": math.fsum(v[k][0] for _, v in rows) / len(rows),
            "gold_nll": math.fsum(v[k][1] for _, v in rows) / len(rows),
        }
    for k in arms[:-1]:
        unique = ~(tied[k] | tied["conditional"])
        contrasts[k] = {
            **choice_delta(forced[k] == gold, forced["conditional"] == gold),
            "changed_letters": int((forced[k] != forced["conditional"]).sum()),
            "untied_questions": int(unique.sum()),
            "untied_changes": int(((forced[k] != forced["conditional"]) & unique).sum()),
            "unrestricted": choice_delta(unforced[k] == 32 + gold, unforced["conditional"] == 32 + gold),
        }
        # Bootstrap paired prompt-level means, including the KL delta in nats.
        diffs = np.array([[v["conditional"][j] - v[k][j] for j in (0, 1)] for _, v in rows])
        contrasts[k].update(mean_intervals(diffs, ("kl", "gold_nll")))
    return {"questions": len(rows), "scores": summary, "conditional_vs": contrasts}


def routed(run, parent, current, prior):
    """Compare the extended cached panel without mixing eight and sixteen windows."""
    raw, base = run["identity"], parent["identity"]
    arms = ["bf16", "stock64", "grid64", "moment64", "oqfit64", "refit64"]
    require(raw["arms"] == arms and raw["cached_windows"] == 16 and len(run["layers"]) == 40
            and run["text_tensors"] == 1102 and set(run["results"]) == {"prefill", "decode", "tail"}
            and {k: v for k, v in raw.items() if k not in ("arms", "source", "cached_windows")} ==
            {k: v for k, v in base.items() if k not in ("arms", "source", "cached_windows")}, "stack identity")
    sources = dict(base["source"])
    for f in ("bench_qwen4_experts.py", "bench_qwen4_stream.py", "../../myron/quant/mlx_affine.py"):
        file = ROOT / "tools/quant" / f
        sources[file.name] = sha(file)
    require(raw["source"] == sources, "different Qwen4 execution or encoder code")
    require(len(set(current.values())) == 13 and current["calibration"] == prior["calibration"] and all(
        current[f"{a}.prefill"] == prior[f"{a}.prefill"] for a in arms[:-1]), "control residuals")
    require(len({l[a]["sha256"] for l in run["layers"] for a in arms[1:]}) == 200, "reused bank")
    for i, (layer, old) in enumerate(zip(run["layers"], parent["layers"], strict=True)):
        require(layer["index"] == i and layer["calibration"] == old["calibration"]
                and layer.get("ple") == old.get("ple") and layer["seconds"] > 0 and layer["peak"] > 0,
                "layer inputs")
        for a in arms:
            item = layer[a]
            require(item["payload"] == bank_size(a), "projection size")
            if a != "bf16":
                require(digest(item["sha256"]) and item["file_bytes"] == old["stock64"]["file_bytes"]
                        and item["encode_s"] > 0, "serialization")
            if a != "refit64":
                require(all(item.get(k) == old[a].get(k) for k in ("sha256", "payload", "prefill", "file_bytes")),
                        "control bank or route changed")
            for mode, size in (("prefill", 4096), ("decode", 1024)):
                v = item[mode]
                require(all(type(v[k]) is int for k in ("positions", "same_set", "shared_slots"))
                        and v["positions"] == size and 0 <= v["same_set"] <= size
                        and 8 * v["same_set"] <= v["shared_slots"] <= 7 * size + v["same_set"]
                        and digest(v["route_sha256"]) and (v["same_set"] == size) ==
                        (v["route_sha256"] == layer["bf16"][mode]["route_sha256"])
                        and (i > 0 or v["same_set"] == size), "wrong top-8 trace")
    phases = {}
    for mode, width in (("prefill", 256), ("decode", 64), ("tail", 64)):
        measured = run["results"][mode]
        rows = measured if mode == "tail" else {k: scores_for(v, 16, width) for k, v in measured.items()}
        if mode == "tail":
            for a in arms:
                check_tail(run["results"]["prefill"][a]["windows"], rows[a], 256)
        else:
            for a in arms[:-1]:
                old = parent["results"][mode][a]["windows"]
                require(rows[a][:len(old)] == old, "prior scores changed")
        phases[mode] = panel(rows, arms, 16, width, dense="bf16", refit="refit64",
                             baselines=("stock64", "grid64", "moment64", "oqfit64"))
    banks = {}
    for a in arms:
        values = [l[a] for l in run["layers"]]
        banks[a] = {"payload": sum(v["payload"] for v in values),
                    "encode_s": sum(v.get("encode_s", 0) for v in values),
                    "changed_sets": {k: 1 - sum(v[k]["same_set"] for v in values) /
                                     sum(v[k]["positions"] for v in values) for k in ("prefill", "decode")}}
    cached = run["results"]["decode"]
    values = {a: np.asarray(cached[a]["windows"])[:, 0] for a in arms}
    gap = values["refit64"] - values["oqfit64"]
    largest = int(np.argmax(gap))
    influence = {
        "max_gap_window": largest, "offset": raw["inputs"]["offsets"][largest],
        "fraction_of_net_gap": float(gap[largest] / gap.sum()) if gap.sum() else None,
        "halves": {k: [float(v[:8].mean()), float(v[8:].mean())] for k, v in values.items()},
    }
    return {"banks": banks, "phases": phases, "cached_influence": influence,
            "peak_bytes": max(l["peak"] for l in run["layers"]),
            "seen_experts": [l["calibration"]["seen"] for l in run["layers"]]}


def readout(run, parent, audit):
    """Verify the two diagonal cells, then compare both readouts on each residual stream."""
    require(run["code_sha256"] == sha(ROOT / "tools/quant/inspect_w8_readout.py")
            and run["audit"] == audit and run["inputs"] == parent["identity"]["inputs"]
            and run["columns"] == COLUMNS, "readout provenance")
    arms = parent["identity"]["arms"]
    cells = ("prefill.wide", "prefill.single", "decode.wide", "decode.single")
    windows = run["windows"]
    require(len(windows) == 16 and all(set(w) == set(cells) and all(set(w[c]) == set(arms) for c in cells)
                                      for w in windows), "incomplete factorial")
    summaries = {}
    scores = {}
    for cell in cells:
        values = {}
        for a in arms:
            rows = np.asarray([w[cell][a] for w in windows])
            require(rows.shape == (16, 64, 3) and rows.dtype.kind in "iuf" and np.isfinite(rows).all()
                    and (rows >= 0).all() and np.isin(rows[:, :, 1], (0, 1)).all(), "invalid readout rows")
            if a == "bf16":
                require((rows[:, :, 0] == 0).all() and (rows[:, :, 1] == 1).all(), "readout self score")
            values[a] = rows.mean(axis=1)
            if cell in ("prefill.wide", "decode.single"):
                old = (parent["results"]["tail"][a] if cell == "prefill.wide"
                       else parent["results"]["decode"][a]["windows"])
                require(np.array_equal(values[a], old), "readout does not reproduce parent")
        scores[cell] = {k: v[:, 0] for k, v in values.items()}
        summaries[cell] = panel(values, arms, 16, 64, dense="bf16", refit="refit64",
                                baselines=("grid64", "oqfit64"))
    differences = {}
    for a in ("refit64", "oqfit64", "grid64", "stock64", "moment64"):
        pw, ps, dw, ds = [scores[c][a] for c in cells]
        differences[a] = mean_intervals(np.stack((ps - pw, ds - dw, dw - pw, ds - ps,
                                                  (ds - dw) - (ps - pw)), axis=1),
                                        ("readout_on_prefill", "readout_on_decode", "state_wide", "state_single",
                                         "interaction"))
    gap = scores["decode.single"]["refit64"] - scores["decode.single"]["oqfit64"]
    index = int(gap.argmax())
    detail = {}
    for cell in cells:
        rows = windows[index][cell]
        delta = np.asarray(rows["refit64"])[:, 0] - np.asarray(rows["oqfit64"])[:, 0]
        peak = int(delta.argmax())
        total = 64 * (scores[cell]["refit64"] - scores[cell]["oqfit64"]).sum()
        detail[cell] = dict(peak_input_position=192 + peak, max_gap=float(delta[peak]),
                            fraction_of_window_gap=float(delta[peak] / delta.sum()) if delta.sum() else None,
                            fraction_of_panel_gap=float(delta[peak] / total) if total else None,
                            peak_kl={k: v[peak][0] for k, v in rows.items()},
                            mean_kl={k: float(v[index]) for k, v in scores[cell].items()})
    return {"phases": summaries, "paired_kl_delta": differences, "diagnostic_window": index, "detail": detail}


def reference_cross(run, readouts, readout_hash):
    """Hold the head fixed; compare dense-reference and candidate trajectory changes in both orders."""
    phases = ("prefill", "decode")
    arms = ["bf16", "stock64", "grid64", "moment64", "oqfit64", "refit64"]
    rows = run["windows"]
    require(run["readout_sha256"] == readout_hash and run["audit"] == readouts["audit"]
            and run["inputs"] == readouts["inputs"] and run["columns"] == readouts["columns"] == COLUMNS
            and run["code_sha256"] == sha(ROOT / "tools/quant/cross_w8_reference.py") and run["readout"] == "single"
            and run["arms"] == arms and run["phases"] == list(phases), "reference provenance")
    directions = {"prefill.decode", "decode.prefill"}
    require(len(rows) == len(readouts["windows"]) == 16 and all(
        set(w) == {"cross", "within"} and set(w["cross"]) == set(arms) and set(w["within"]) == set(arms[1:])
        and all(set(pair) == directions for group in w.values() for pair in group.values()) for w in rows),
        "incomplete reference cross")

    def validated(values):
        z = np.asarray(values)
        require(z.shape == (16, 64, 3) and z.dtype.kind in "iuf" and np.isfinite(z).all() and (z >= 0).all()
                and np.isin(z[..., 1], (0, 1)).all(), "reference score")
        return z

    aligned = {(k, a): validated([w[f"{a}.single"][k] for w in readouts["windows"]])
               for k in arms for a in phases}
    cross, within = {}, {}
    for k in arms:
        for a, b in (phases, phases[::-1]):
            direction = f"{a}.{b}"
            cross[k, a, b] = validated([w["cross"][k][direction] for w in rows])
            within[k, a, b] = (cross[k, a, b] if k == "bf16" else
                                validated([w["within"][k][direction] for w in rows]))
            # NLL uses only the candidate and label. Exactly two agreements
            # in a triangle of three argmaxes would violate transitivity.
            for z in (cross[k, a, b], within[k, a, b]):
                require(np.array_equal(z[..., 2], aligned[k, b][..., 2]), "changed candidate NLL")
            for x, y in ((aligned[k, b], within["bf16", a, b]), (aligned[k, a], within[k, a, b])):
                require(not np.any(cross[k, a, b][..., 1] + x[..., 1] + y[..., 1] == 2),
                        "impossible argmax agreement")
        require(np.array_equal(within[k, "prefill", "decode"][..., 1], within[k, "decode", "prefill"][..., 1]),
                "asymmetric argmax agreement")

    def stats(z):
        return dict(mean_kl=float(z[..., 0].mean()), top1=int(z[..., 1].sum()), nll=float(z[..., 2].mean()))

    cells = {}
    gaps = {}
    for a in phases:
        for b in phases:
            values = {k: aligned[k, a] if a == b else cross[k, a, b] for k in arms}
            key = f"{a}.{b}"
            cells[key] = {k: stats(z) for k, z in values.items()}
            gaps[key] = values["refit64"] - values["oqfit64"]
    pp, pd, dp, dd = [v[..., 0] for v in gaps.values()]
    changes = dict(total=dd - pp, candidate_first=pd - pp, candidate_last=dd - dp,
                   reference_first=dp - pp, reference_last=dd - pd, interaction=dd - dp - pd + pp,
                   candidate_midpoint=((pd - pp) + (dd - dp)) / 2,
                   reference_midpoint=((dp - pp) + (dd - pd)) / 2)
    require(np.allclose(changes["total"], changes["candidate_midpoint"] + changes["reference_midpoint"],
                        rtol=0, atol=1e-12), "non-additive midpoint decomposition")
    # Reuse the parent diagnostic selected by the largest net window gap,
    # then the largest offending token inside that window.
    i = int(dd.sum(axis=1).argmax())
    j = int(dd[i].argmax())
    delta = changes["total"]
    influence = {"window": i, "offset": run["inputs"]["offsets"][i], "input_position": j + 192,
                 "gap": {key: z[i, j].tolist() for key, z in gaps.items()},
                 "change": {key: float(z[i, j]) for key, z in changes.items()},
                 "fraction_of_total_shift": float(delta[i, j] / delta.sum()) if delta.sum() else None,
                 "without_position": {k: float((z.sum() - z[i, j]) / (z.size - 1)) for k, z in changes.items()}}
    shifts = {}
    for k in arms:
        shifts[k] = {}
        for a, b in (phases, phases[::-1]):
            z = within[k, a, b]
            shifts[k][f"{a}.{b}"] = dict(**stats(z), peak_position=z[i, j].tolist(),
                                         ci95_kl=mean_intervals(z.mean(axis=1)[:, :1], ["kl"])["kl"]["ci95"])
    return dict(cells=cells, positions=dd.size, shifted=shifts, diagnostic=influence,
                refit_minus_oqfit={k: mean_intervals(v.mean(axis=1), COLUMNS) for k, v in gaps.items()},
                gap_change=mean_intervals(np.stack([x.mean(axis=1) for x in changes.values()], axis=1), changes))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--qwen4", action="store_true", help="include the 40-layer reloaded routed comparison")
    p.add_argument("--readout", action="store_true", help="also check the frozen Qwen4 residual/readout cross")
    p.add_argument("--reference", action="store_true", help="cross both dense and quantized Qwen4 trajectories")
    p.add_argument("--transfer", action="store_true", help="include the SmolLM2 and Qwen2.5 transfer panel")
    p.add_argument("--choices", action="store_true", help="include the two Qwen3 FP16 chat-template choice tasks")
    p.add_argument("--manifest", type=Path, help="require exact archived receipt hashes, including timing fields")
    args = p.parse_args()
    hashes = {}

    def read(name):
        path = args.results / name
        hashes[name] = sha(path)
        obj = json.loads(path.read_bytes(), object_pairs_hook=unique)
        json.dumps(obj, allow_nan=False)
        return obj

    out = {"seed": SEED, "draws": RESAMPLES, "source_sha256": hashes}
    refs = {}
    for tag, dtype in (("bf16", "bfloat16"), ("fp16", "float16")):
        original = read(f"qwen3-w8-{tag}-ablation.json")
        qwen3(read(f"qwen3-w8-{tag}.json"), original, dtype)
        refs[tag] = read(f"qwen3-w8-{tag}-refit.json")
        out[tag] = refit_results(refs[tag], original)
    require(all(refs["bf16"][k] == refs["fp16"][k] for k in ("source", "test", "train", "device", "mlx", "numpy"))
            and refs["bf16"]["moments_sha256"] != refs["fp16"]["moments_sha256"], "unmatched precision")
    out["positions"] = positions(read("qwen3-w8-fp16-positions.json"), refs["fp16"],
                                 hashes["qwen3-w8-fp16-refit.json"])
    out["starts"] = train_swaps(read("qwen3-w8-fp16-starts.json"), refs["fp16"],
                                hashes["qwen3-w8-fp16-refit.json"])
    conditional = read("qwen3-w8-fp16-swiglu.json")
    out["swiglu"] = swiglu(conditional, refs["fp16"], out["starts"], hashes)
    if args.choices:
        out["choices"] = {k: choices(read(f"qwen3-w8-fp16-{k}.json"), k, refs["fp16"], conditional, hashes)
                          for k in tasks.SPLITS}
    if args.transfer:
        out["transfer"] = {}
        for model, pin in SOURCES.items():
            runs = {k: read(f"{model}-w8-{k}-transfer.json") for k in refs}
            require(all(runs["fp16"][k] == runs["bf16"][k] for k in ("train", "validation"))
                    and runs["fp16"]["moments_sha256"] != runs["bf16"]["moments_sha256"], "unpaired transfer")
            out["transfer"][model] = {k: transfer(v, pin, refs[k]) for k, v in runs.items()}
    if args.qwen4 or args.readout or args.reference:
        parent = read("qwen4-w8-stream.json")
        require(hashes["qwen4-w8-stream.json"] == STREAM_SHA, "different parent run")
        stream(parent, STREAM_SHA)
        current = read("qwen4-w8-refit.json")
        old_audit = read("qwen4-w8-states.json")["stream"]
        audit = read("qwen4-w8-refit-states.json")
        prior = state_hashes(parent, args.results / "qwen4-w8-stream.json", old_audit)
        state = state_hashes(current, args.results / "qwen4-w8-refit.json", audit)
        out["qwen4"] = routed(current, parent, state, prior)
        if args.readout or args.reference:
            readouts = read("qwen4-w8-readout.json")
            out["readout"] = readout(readouts, current, audit)
        if args.reference:
            out["reference"] = reference_cross(read("qwen4-w8-reference.json"), readouts,
                                               hashes["qwen4-w8-readout.json"])
    if args.manifest:
        require(hashes == json.loads(args.manifest.read_bytes(), object_pairs_hook=unique), "changed receipt manifest")
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
