"""Check the 64-row MLX decode replay, timing pairs and optional terminal state on CPU."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from statistics import median

from check_w8_states import history, require, unique


ROOT = Path(__file__).resolve().parents[2]
PARENT = "13e08404265247eda171fab84fc93a61dab3e6142fe901c10526e572de52cbef"
RECORDED = "888303f017ee259481d4a75050249f0eb3abcfe99576cbf6ca35aa121d6d8b7b"
ORIGINAL_MODULE = "c33ab6f159599c6e3a23229be0a0859ff3dea2785c30f1019b41cb59ae9482db"


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def valid(v):
    return isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) is not None


def times(timing, index):
    order = []
    for rep in range(-1, 5):
        pair = ("serial", "batched") if (rep + index) % 2 == 0 else ("batched", "serial")
        order.extend((rep, arm) for arm in pair)
    events = timing["times_ns"]
    require(timing["window"] == 0 and [(rep, arm) for rep, arm, ns in events] == order
            and all(type(ns) is int and ns > 0 for _, _, ns in events), "partial or unbalanced timing")
    hashes = timing["matched_sha256"]
    require(len(hashes) == (6 if index == 1 or index % 4 == 3 else 4) and all(map(valid, hashes)),
            "incomplete suffix or cache evidence")
    return {arm: [ns for rep, tag, ns in events if rep >= 0 and tag == arm] for arm in ("serial", "batched")}


def summarize(rows):
    sums = {arm: [sum(values) / 1e6 for values in zip(*(r[arm] for r in rows), strict=True)]
            for arm in ("serial", "batched")}
    med = {k: median(v) for k, v in sums.items()}
    ratios = [a / b for a, b in zip(*sums.values(), strict=True)]
    wins = sum(a > b for row in rows for a, b in zip(row["serial"], row["batched"], strict=True))
    return dict(layers=len(rows), measured_pairs=len(rows) * 5, batched_wins=wins,
                summed_ms=sums, median_summed_ms=med, ratio=med["serial"] / med["batched"],
                paired_range=[min(ratios), max(ratios)])


def verify(run, parent, *, archived=True):
    pins = parent["identity"]
    require(run["identity"] == dict(parent_sha256=PARENT, inputs=pins["inputs"],
            script_sha256=sha(ROOT / "tools/quant/check_qwen4_decode.py"),
            module_sha256=ORIGINAL_MODULE if archived else sha(ROOT / "myron/quant/mlx_decode.py"), mlx=pins["mlx"],
            device=pins["device"], revision=pins["revision"], prefix=192, suffix=64, vocab=248320),
            "different evaluation program or rows")
    require(run["text_tensors"] == 1102 and valid(run["state_sha256"]) and
            type(run["peak_bytes"]) is int and run["peak_bytes"] > 0, "incomplete model or storage record")
    require(len(run["layers"]) == 40 and len(run["windows"]) == 16, "incomplete measurement")
    rows = []
    for i, (row, control) in enumerate(zip(run["layers"], parent["layers"], strict=True)):
        require(row["index"] == control["index"] == i and row["full"] is control["full"]
                and row.get("ple") == control.get("ple"), "different layer or PLE input")
        require(all(row[k] == control["paths"]["cc"][k] for k in (
            "ordered_sha256", "tail_sha256", "residual_sha256")), "different serial execution")
        rows.append(times(row["timing"], i))
    seen, values = set(), []
    for i, (output, control) in enumerate(zip(run["windows"], parent["windows"], strict=True)):
        h = output["batched_sha256"]
        require(output["index"] == i and h == output["serial_sha256"] and valid(h) and h not in seen,
                "different or repeated vocabulary rows")
        seen.add(h)
        require(len(output["nll"]) == 64 and output["nll"] == [v[2] for v in control["cc"]["cc"]],
                "changed label likelihood")
        values.extend(output["nll"])
    return dict(layers=len(rows), positions=len(values), logits=len(values) * 248320,
                label_nll=math.fsum(values) / len(values), cache_arrays=sum(
                    len(row["timing"]["matched_sha256"]) - 2 for row in run["layers"]),
                state_sha256=run["state_sha256"], history_sha256=history(run), peak_bytes=run["peak_bytes"],
                first_window=dict(all=summarize(rows),
                                  gdn=summarize([r for i, r in enumerate(rows) if i % 4 != 3]),
                                  qsa=summarize(rows[3::4]), ple=summarize(rows[1:2])))


def state(root, run):
    # The packed comparison supplies the archived control. A new dense
    # measurement has its own timings, history, and therefore file hash.
    # Accept that file only after matching every numerical observation.
    if (root / "results.json").is_file():
        measured = json.loads((root / "results.json").read_bytes(), object_pairs_hook=unique)
        if measured != run:
            require(measured["identity"] == {**run["identity"],
                    "module_sha256": sha(ROOT / "myron/quant/mlx_decode.py")}
                    and measured["windows"] == run["windows"] and measured["text_tensors"] == run["text_tensors"]
                    and len(measured["layers"]) == len(run["layers"]) == 40, "different dense measurement")
            for i, (row, control) in enumerate(zip(measured["layers"], run["layers"], strict=True)):
                times(row["timing"], i)
                require({**row, "timing": control["timing"]} == control and
                        row["timing"]["matched_sha256"] == control["timing"]["matched_sha256"],
                        "changed dense layer or cache")
            run = measured
    progress = json.loads((root / "progress.json").read_bytes(), object_pairs_hook=unique)
    require(progress == {k: run[k] for k in ("layers", "identity", "state_sha256")}, "wrong progress journal")
    path = root / "state-40.safetensors"
    require(sha(path) == run["state_sha256"], "changed state file")
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        require(0 < n < 65536, "header length")
        header = json.loads(f.read(n), object_pairs_hook=unique)
        require(header == {"__metadata__": {"history_sha256": history(run)},
                           "decode": {"shape": [16, 256, 8192], "dtype": "BF16",
                                      "data_offsets": [0, 67108864]}}, "wrong history or tensor layout")
        data = f.read()
        require(len(data) == 67108864 and sha256(data).hexdigest() == run["layers"][-1]["residual_sha256"],
                "changed residuals")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--run", type=Path, help="check a fresh results.json and terminal state in this directory")
    args = p.parse_args()
    phase = args.results / "qwen4-bf16-phase.json"
    path = args.run / "results.json" if args.run else args.results / "qwen4-bf16-decode.json"
    archived = sha(path) == RECORDED
    require(sha(phase) == PARENT and (args.run or archived), "changed archived receipts")
    run = json.loads(path.read_bytes(), object_pairs_hook=unique)
    report = verify(run, json.loads(phase.read_bytes(), object_pairs_hook=unique), archived=archived)
    if args.run:
        state(args.run, run)
    print(json.dumps(dict(receipt_sha256=sha(path), **report), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
