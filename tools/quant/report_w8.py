"""Check paired W8 measurements and summarize their uncertainty (NumPy, no GPU)."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from check_w8_states import history, unique


SEED = 314159
RESAMPLES = 20_000
Q4_REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
Q4_TOKENIZER = "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e"
OQ = "8b71f607aa7d4ff52aad0220260c7368b8d3aec3598d9d126271c37c29201c3a"
# The archived 10-arm run predates stored refitting. Keep the complete
# receipt bound to its original sources (drinkme 17808ae), including in
# source distributions without Git. Fresh runs must match the local files.
STREAM_SHA = "63dc0974ae8f9d2716d94f15270331fb572be8dc01a86c8e402cd0dda92f2ba4"
STREAM_CODE = {
    "bench_qwen4_stream.py": "189f5e7ffb46a7a0a8ad5f7e1adb4b849203ba038ce1b9e3650ea0e3318b1c60",
    "bench_qwen4_experts.py": "83f3adad5561fdd31d4f4f6cb22243f369edf50ec96336e09023d105422f3ccc",
    "capture_qwen4_mlx.py": "f73222d4e590aaff9beaf0c2d6ef67bf86f8def41f56e13a527536b0d3adabed",
    "mlx_affine.py": "2b6ece5beeb787564c0c211dc2182f06bb9e9802e01b4f2d165113de52f3ed3f",
}
SPLITS = {
    "train": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    "validation": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
    "test": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
}
PACKS = ("stock64", "assign64", "grid64")
FROZEN = {"bf16", *PACKS, "stock128", "grid128", "mxfp8"}
STREAM = FROZEN | {"moment64", "moment128", "oqfit64"}
INTERVENTIONS = ("live", "ids", "weights", "expanded", "expanded_ids")
MODES = {"prefill": (16, 256), "decode": (8, 64)}
COLUMNS = ["kl", "top1", "nll"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def digest(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def offsets(rows, count, width):
    return (len(rows) == count and rows[0] == 0 and all(type(x) is int for x in rows)
            and min(np.diff(rows)) >= width)


def window_source(meta, split, n, width):
    require(meta["split"] == split and meta["source_sha256"] == SPLITS[split]
            and offsets(meta["offsets"], n, width) and digest(meta["tokens_sha256"]), split)


def scores_for(record, n, width):
    rows = np.array(record["windows"], dtype=np.float64)
    require(rows.shape == (n, 3) and record["positions"] == n * width
            and np.all(rows[:, 1] * width == np.rint(rows[:, 1] * width))
            and np.allclose(rows.mean(axis=0), [record[k] for k in COLUMNS], rtol=1e-10, atol=1e-14)
            and 0 <= record["p99_kl"] < math.inf, "inconsistent window scores")
    return record["windows"]


def bank_size(arm):
    bpw = 16 if arm == "bf16" else 8.5 if arm.endswith("64") else 8.25
    return int(3 * 2048 * 512 * 256 * bpw / 8)


def comparison(ref, trial):
    """Resample entire paired windows. Aggregate errors before dividing."""
    base, new = np.asarray(ref, dtype=np.float64), np.asarray(trial, dtype=np.float64)
    require(base.ndim == 1 and base.size > 0 and new.shape == base.shape, "unpaired samples")
    require(np.all(np.isfinite([base, new])) and np.all(base > 0) and np.all(new >= 0), "invalid error")
    ids = np.random.default_rng(SEED).integers(0, base.size, (RESAMPLES, base.size))
    boot = 100 * (1 - new[ids].sum(axis=1) / base[ids].sum(axis=1))
    return dict(reduction_pct=100 * (1 - new.sum() / base.sum()),
                ci95_pct=np.quantile(boot, [0.025, 0.975]).tolist(),
                wins=int((new < base).sum()), ties=int((new == base).sum()), windows=len(base))


def summarize(rows, baseline, extra_pairs=()):
    scores = {k: np.asarray(v, dtype=np.float64) for k, v in rows.items()}
    for k, v in scores.items():
        require(v.ndim == 2 and v.shape == scores[baseline].shape and v.shape[1] == 3, k)
        require(np.all(np.isfinite(v)) and np.all(v >= 0) and np.all(v[:, 1] <= 1), k)
    require(np.all(scores[baseline][:, 0] == 0) and np.all(scores[baseline][:, 1] == 1), "self mismatch")
    pairs = [("stock64", name) for name in scores if "stock64" in scores and name not in ("stock64", baseline)]
    entries = {}
    for ref, name in [*pairs, *extra_pairs]:
        entries[f"{name}_vs_{ref}"] = comparison(scores[ref][:, 0], scores[name][:, 0])
    return dict(means={k: dict(zip(("kl", "top1", "nll"), v.mean(axis=0), strict=True))
                       for k, v in scores.items()}, paired_kl=entries)


def qwen3(main, ablation, dtype):
    require(main["dtype"] == ablation["dtype"] == "mlx.core." + dtype
            and main["versions"]["mlx"] == ablation["mlx"]
            and main["device"] == ablation["device"], "different Qwen3 arithmetic")
    require(main["model"] == "Qwen/Qwen3-0.6B@c1899de289a04d12100db370d81485cdf75e47ca"
            and main["source"]["qwen3-0.6b/model.safetensors"] ==
            "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b"
            and main["source"]["wt2-test.parquet"] == SPLITS["test"]
            and ablation["source"] == {**main["source"], "wt2-train.parquet": SPLITS["train"]}
            and ablation["oq_primitive_sha256"] == OQ, "source mismatch")
    require(ablation["test"] == {k: main[k] for k in ("offsets", "ids_sha256")}, "test inputs changed")
    require(ablation["train"]["ids_sha256"] != main["ids_sha256"] and digest(main["ids_sha256"])
            and digest(ablation["train"]["ids_sha256"]), "calibration leakage")
    require(main["window_metrics"] == ablation["order"] == COLUMNS, "column mismatch")
    require(offsets(main["offsets"], 32, 257) and offsets(ablation["train"]["offsets"], 8, 256),
            "Qwen3 windows")
    packs = {"dense", *PACKS, "zero", "moment", "oqfit"}
    require(set(main["arms"]) == {"dense", *PACKS, "stock32", "grid128"}
            and set(ablation["packs"]) == packs and set(ablation["errors"]) == packs - {"dense"}
            and set(ablation["results"]) == MODES.keys(), "missing Qwen3 controls")
    require(main["prefill_tokens"] == 256 and main["decode_steps"] == 64, "timing lengths")
    for name, arm in {**ablation["packs"], **main["arms"]}.items():
        payload = {"dense": 1_192_099_840, "stock32": 670_613_504, "grid128": 614_739_968}.get(name, 633_364_480)
        require(arm["payload_bytes"] == payload and digest(arm["weights_sha256"]), f"{name} size or hash")
        if name in ablation["packs"]:
            require(ablation["packs"][name]["payload_bytes"] == payload, "ablation payload")
        if name not in main["arms"]:
            continue
        require(arm["params"] == 596_049_920 and arm["packed"] == (0 if name == "dense" else 595_984_384)
                and arm["safetensors_bytes"] > payload and arm["whole_bpw"] == 8 * payload / arm["params"]
                and len(arm["timing"]) == 8 and 0 < arm["encode_s"] < math.inf, "Qwen3 layout")
        for mode, width in (("prefill", 256), ("decode", 64)):
            times = [t[mode + "_s"] for t in arm["timing"]]
            require(all(0 < t < math.inf for t in times) and math.isclose(
                arm[mode + "_tps"], width * len(times) / sum(times), rel_tol=1e-12), "timing aggregate")
    result = {}
    for mode, n, width in (("prefill", 32, 256), ("decode", 8, 64)):
        rows = ablation["results"][mode].copy()
        require(set(rows) == packs | {"stock64.expanded", "grid64.expanded", "grid_only.tied",
                                     "grid_only.self_attn", "grid_only.mlp"}, "missing Qwen3 interventions")
        for name, arm in main["arms"].items():
            tests = scores_for(arm["quality"][mode], n, width)
            if name in rows:
                require(arm["weights_sha256"] == ablation["packs"][name]["weights_sha256"]
                        and tests == rows[name], f"unreproduced {mode} {name}")
            rows[name] = tests
        result[mode] = summarize(rows, "dense", [("oqfit", "moment"), ("grid64", "moment"),
                                                ("stock64.expanded", "grid64.expanded")])
    return result


def frozen(mac, cpu):
    require(mac["revision"] == Q4_REV and mac["shard_sha256"] ==
            "29ff0d4b9865f8f3eb8f9b880838d694784f2d30e073ce9778db59d221be74bb"
            and mac["routes"]["source"]["tokenizer.json"] == Q4_TOKENIZER
            and cpu["device"] == "cpu" and mac["layers"].keys() == cpu["layers"].keys() == {"11", "12"},
            "wrong frozen prefix, shard or layers")
    windows = mac["routes"]["windows"]
    for meta, split in zip(windows, SPLITS, strict=True):
        window_source(meta, split, 16 if split == "test" else 8, 256)
        require(digest(meta["capture_sha256"]), "missing capture")
    for key in ("capture_sha256", "tokens_sha256"):
        require(len({m[key] for m in windows}) == 3, "reused split")
    result = {}
    for layer, entry in mac["layers"].items():
        controls = cpu["layers"][layer]
        experts, arms = controls["experts"], entry["arms"]
        require(set(arms) == FROZEN and [r["expert"] for r in experts] == entry["cpu_experts"]
                and len(set(entry["cpu_experts"])) == len(experts) == 4
                and all(0 <= e < 256 for e in entry["cpu_experts"])
                and controls["calibration"] == [e for e in range(8) if e not in entry["cpu_experts"]][:4],
                "expert selection")
        for name, arm in arms.items():
            require(arm["payload_bytes"] == bank_size(name) and arm["bpw"] == bank_size(name) / 100_663_296
                    and (name == "bf16" or digest(arm["sample_sha256"])), "bank size or sample hash")
            for split, n in (("validation", 8), ("test", 16)):
                v = arm[split]
                require(v["energy"] == arms["bf16"][split]["energy"] and len(v["sse"]) == len(v["energy"]) == n
                        and all(0 < x < math.inf for x in v["energy"]) and all(0 <= x < math.inf for x in v["sse"])
                        and (name != "bf16" or not any(v["sse"]))
                        and math.isclose(sum(v["sse"]) / sum(v["energy"]), v["nmse"], rel_tol=1e-10),
                        "wrong energy or aggregation")
        for r in experts:
            require(set(r["arms"]) == {*PACKS, "stock128", "grid128", "signed32", "lut32"}, "CPU controls")
            for name, arm in r["arms"].items():
                size = {"signed32": 3_342_336, "lut32": 3_343_872}.get(name, bank_size(name) // 256)
                require(arm["bytes"] == size and arm["bpw"] == 8 * size / (3 * 2048 * 512)
                        and all(0 <= arm[k] < math.inf for k in ("validation", "test", "sse")), "CPU payload or SSE")
                if name in ("assign64", "grid64", "grid128"):
                    require(arm["worse_groups"] == 0, "non-monotone stored reconstruction")
            for split, n in (("validation", 8), ("test", 16)):
                require(0 < r[split]["energy"] < math.inf and 0 < r[split]["routes"] <= n * 256, "CPU coverage")
        # Python 3.12 changed float sum(). Round the two totals consistently
        # before dividing so the same raw receipts replay on 3.10 as well.
        den = math.fsum(r["test"]["energy"] for r in experts)
        result[layer] = dict(
            paired_nmse={name: comparison(arms["stock64"]["test"]["sse"], arms[name]["test"]["sse"])
                         for name in arms if name not in ("stock64", "bf16")},
            cpu_routes=sum(r["test"]["routes"] for r in experts),
            cpu_contribution_nmse={name: math.fsum(r["arms"][name]["test"] for r in experts) / den
                                   for name in experts[0]["arms"]})
    return result


def stack(run, expected, ple_rows):
    ident, layers = run["identity"], run["layers"]
    require([l["index"] for l in layers] == list(range(40)) and run["text_tensors"] == 1102
            and digest(run["state_sha256"]) and all(l["peak"] > 0 and 0 < l["seconds"] < math.inf
                                                    for l in layers), "incomplete text stack")
    require(ident["revision"] == Q4_REV and ident["vocab"] == 248320 and ident["columns"] == COLUMNS
            and ident["cached_windows"] == 8 and run["results"].keys() == MODES.keys(), "scoring")
    arms = ident["arms"]
    require(arms[0] == "bf16" and len(arms) == len(expected) and set(arms) == expected
            and all(set(r) == expected for r in run["results"].values()), "incomplete or duplicated arms")
    window_source(ident["inputs"], "test", 16, 257)
    ple = layers[1]["ple"]
    require([l["index"] for l in layers if "ple" in l] == [1] and ple["addressed_shards"] == 128
            and ple["rows"] == ple_rows and digest(ple["rows_sha256"]) and digest(ple["payload_sha256"]),
            "incomplete PLE probe")


def stream(run, receipt_sha=None):
    stack(run, STREAM, 81291)
    identity = run["identity"]
    layers, arms = run["layers"], identity["arms"]
    require(identity["model"] == "Qwen/Qwen4-35B-A3B" and identity["tokenizer"] == Q4_TOKENIZER
            and identity["lock"]["source.sha256"] ==
            "b1ced9a2c47167db782018981ee5b6c7087dca76652d4e32c81673abc766f07e", "different Qwen4 source")
    files = identity["source"]
    require(files["oq.py"] == OQ and files["qwen4_exp.py"] ==
            "78273eb38ba4d1be065086b555417222ec2a5aafef48436134b31401a94cb669"
            and all(digest(files[k + ".py"]) for k in ("base", "cache", "switch_layers", "gated_delta",
                                                       "activations")), "missing execution provenance")
    here = Path(__file__).resolve().parent
    for f in (here / "bench_qwen4_stream.py", here / "bench_qwen4_experts.py", here / "capture_qwen4_mlx.py",
              here.parent / "myron/quant/mlx_affine.py"):
        expected = STREAM_CODE[f.name] if receipt_sha == STREAM_SHA else sha(f)
        require(expected == files[f.name], f"changed experiment source: {f.name}")
    window_source(identity["calibration"], "train", 8, 256)
    require(identity["calibration"]["tokens_sha256"] != identity["inputs"]["tokens_sha256"],
            "reused calibration")
    for layer in layers:
        c = layer["calibration"]
        counts = c["counts"]
        require(c["assignments"] == sum(counts) == 8 * 256 * 8 and len(counts) == 256
                and all(type(x) is int and 0 <= x <= 2048 for x in counts)
                and c["seen"] == sum(x > 0 for x in counts) and c["prior"] == 16
                and digest(c["moments_sha256"]), "bad moment coverage")
    require(len({l["calibration"]["moments_sha256"] for l in layers}) == 40, "reused moments")
    require(len({l[k]["sha256"] for l in layers for k in arms[1:]}) == 360, "reused bank")
    report = dict(banks={}, peak_bytes=max(l["peak"] for l in layers),
                  seen_experts=[l["calibration"]["seen"] for l in layers])
    for arm in arms:
        rows = [l[arm] for l in layers]
        weights = 40 * 3 * 2048 * 512 * 256
        payload = sum(r["payload"] for r in rows)
        bpw = 8 * payload / weights
        require(all(r["payload"] == bank_size(arm) for r in rows), "bank sizes")
        info = dict(payload_bytes=payload, bpw=bpw)
        if arm != "bf16":
            require(all(digest(r["sha256"]) and r["file_bytes"] > r["payload"] and 0 < r["encode_s"] < math.inf
                        for r in rows), "packed banks")
            info.update(file_bytes=sum(r["file_bytes"] for r in rows), encode_s=sum(r["encode_s"] for r in rows))
        report["banks"][arm] = info
    for mode, (n, width) in MODES.items():
        measured = run["results"][mode]
        rows = {}
        for arm in arms:
            rows[arm] = scores_for(measured[arm], n, width)
            routes = [l[arm][mode] for l in layers]
            require(routes[0]["route_sha256"] == layers[0]["bf16"][mode]["route_sha256"], "first route")
            require(all(r["positions"] == n * width and 0 <= r["same_set"] <= r["positions"]
                        and 8 * r["same_set"] <= r["shared_slots"] <= 7 * r["positions"] + r["same_set"]
                        and digest(r["route_sha256"]) and (r["same_set"] == r["positions"]) ==
                        (r["route_sha256"] == l["bf16"][mode]["route_sha256"])
                        for l, r in zip(layers, routes, strict=True)), "impossible route overlap")
            total = sum(r["positions"] for r in routes)
            report["banks"][arm][mode] = dict(
                layer_positions=total, changed_set_fraction=1 - sum(r["same_set"] for r in routes) / total,
                changed_slot_fraction=1 - sum(r["shared_slots"] for r in routes) / (8 * total))
        report[mode] = summarize(rows, "bf16", [("oqfit64", "moment64"), ("grid64", "moment64"),
                                                ("stock128", "moment128"), ("grid128", "moment128"),
                                                ("moment64", "moment128"), ("oqfit64", "moment128")])
    return report


def state_hashes(run, path, audit):
    names = {f"{arm}.{mode}" for arm in run["identity"]["arms"] for mode in MODES}
    if "calibration" in run["identity"]:
        names.add("calibration")
    hashes = audit["residual_sha256"]
    require(audit["receipt_sha256"] == sha(path) and audit["state_sha256"] == run["state_sha256"]
            and audit["history_sha256"] == history(run) and set(hashes) == names
            and all(digest(x) for x in hashes.values()), "state provenance or geometry")
    return hashes


def routes(run, parent, state, previous):
    """Validate the counterfactuals separately from deployable live-routing encoders."""
    expected = {"bf16"} | {f"{pack}.{step}" for pack in PACKS for step in INTERVENTIONS}
    stack(run, expected, 54460)
    ident = run["identity"]
    require(all(ident[key] == parent["identity"][key] for key in ("device", "mlx", "inputs", "revision"))
            and ident["ablation_sha256"] == sha(Path(__file__).with_name("ablate_qwen4_routes.py")),
            "different intervention arithmetic, rows or source")
    for l, ref in zip(run["layers"], parent["layers"], strict=True):
        require(set(l["packs"]) == set(PACKS) and l["modes"].keys() == MODES.keys(), "ablation layout")
        for pack, bank in l["packs"].items():
            require(all(bank[k] == ref[pack][k] for k in ("sha256", "payload", "file_bytes")),
                    "intervention changed a bank")
        for mode, data in l["modes"].items():
            dense = ref["bf16"][mode]["route_sha256"]
            count = ref["bf16"][mode]["positions"]
            require(set(data) == expected and data["bf16"]["route_sha256"] == dense
                    and data["bf16"]["residual_nmse"] == 0, "BF16 trace changed")
            for pack in PACKS:
                for step in INTERVENTIONS:
                    r = data[f"{pack}.{step}"]
                    require(digest(r["route_sha256"]) and 0 <= r["same_set"] <= count
                            and (r["same_set"] == count) == (r["route_sha256"] == dense)
                            and 0 <= r["residual_nmse"] < math.inf, "invalid route trace")
                    if step == "live":
                        require(all(r[k] == ref[pack][mode][k] for k in ("route_sha256", "same_set")),
                                "live routing changed")
                    elif step != "expanded":
                        require(r["route_sha256"] == dense, "forced route changed")
                    if l["index"] == 0:
                        control = "expanded" if step.startswith("expanded") else "live"
                        require(r == data[f"{pack}.{control}"], "first-layer intervention changed the result")
    result = {}
    for mode, (n, width) in MODES.items():
        measured = run["results"][mode]
        rows = {arm: scores_for(record, n, width) for arm, record in measured.items()}
        for name in ("bf16", *PACKS):
            live = name if name == "bf16" else name + ".live"
            require(measured[live] == parent["results"][mode][name]
                    and state[f"{live}.{mode}"] == previous[f"{name}.{mode}"], "parent result changed")
        pairs = [(f"stock64.{step}", f"{pack}.{step}") for step in INTERVENTIONS for pack in PACKS[1:]]
        expanded = {}
        for pack in PACKS:
            pairs.extend((f"{pack}.{a}", f"{pack}.{b}") for a, b in (
                ("live", "ids"), ("ids", "weights"), ("live", "expanded"), ("ids", "expanded_ids")))
            for a, b in (("live", "expanded"), ("ids", "expanded_ids")):
                left, right = f"{pack}.{a}", f"{pack}.{b}"
                same = state[f"{left}.{mode}"] == state[f"{right}.{mode}"]
                diffs = [l["index"] for l in run["layers"] if
                         l["modes"][mode][left]["route_sha256"] != l["modes"][mode][right]["route_sha256"]]
                require(not same or measured[left] == measured[right], "identical state, different score")
                expanded[left] = dict(same_final_residual=same, first_route_change=next(iter(diffs), None))
        result[mode] = dict(**summarize(rows, "bf16", pairs), packed_vs_expanded=expanded)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--stream", type=Path, help="optional complete bench_qwen4_stream.py receipt")
    parser.add_argument("--routes", type=Path, help="route ablation; requires --stream and the state audit")
    parser.add_argument("--states", type=Path, help="check_w8_states.py output (default: results/qwen4-w8-states.json)")
    args = parser.parse_args()
    if (args.routes and not args.stream) or (args.states and not args.routes):
        parser.error("--routes requires --stream; --states requires --routes")
    summary = dict(seed=SEED, paired_window_resamples=RESAMPLES, source_sha256={})

    def read(path):
        summary["source_sha256"][path.name] = sha(path)
        data = json.loads(path.read_bytes(), object_pairs_hook=unique)
        json.dumps(data, allow_nan=False)
        return data

    arithmetic = []
    for tag, dtype in (("bf16", "bfloat16"), ("fp16", "float16")):
        primary = read(args.results / f"qwen3-w8-{tag}.json")
        ablation = read(args.results / f"qwen3-w8-{tag}-ablation.json")
        summary[f"qwen3_{tag}"] = qwen3(primary, ablation, dtype)
        arithmetic.append([primary[k] for k in ("versions", "device", "source", "eval")] +
                          [ablation["train"], ablation["test"]])
    require(arithmetic[0] == arithmetic[1], "unpaired Qwen3 precision comparison")
    bank = args.results / "qwen4-w8-experts.json"
    cpu = read(args.results / "qwen4-w8-cpu.json")
    require(cpu["packed_manifest_sha256"] == sha(bank), "different CPU fixture")
    captured = read(bank)
    summary["qwen4_frozen"] = frozen(captured, cpu)
    if args.stream:
        parent = read(args.stream)
        summary["qwen4_stream"] = stream(parent, summary["source_sha256"][args.stream.name])
        train = captured["routes"]["windows"][0]
        require(all(train[k] == v for k, v in parent["identity"]["calibration"].items()), "train mismatch")
        if args.routes:
            experiment = read(args.routes)
            require(experiment["identity"]["parent_sha256"] == sha(args.stream), "different parent")
            audit = read(args.states or args.results / "qwen4-w8-states.json")
            previous = state_hashes(parent, args.stream, audit["stream"])
            state = state_hashes(experiment, args.routes, audit["routes"])
            summary["qwen4_routes"] = routes(experiment, parent, state, previous)
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
