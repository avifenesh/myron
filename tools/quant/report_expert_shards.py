"""Replay the fixed-batch experiment and the pre-search diagnostics without a GPU."""

import argparse
import csv
import hashlib
import json
import math
import re
import statistics
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path

from report_trellis_k4 import (
    ANCHOR_SOURCE, ANCHOR_WHEEL, GROUPED_SOURCE, GROUPED_WHEEL, PAIRED_SOURCE, PAIRED_WHEEL,
    TRANSPOSE_SOURCE, TRANSPOSE_WHEEL, digest, require, source_digest,
)

ROOT = Path(__file__).resolve().parents[2]
RESTART = ("part", "retry", "reload")
CASES = ("geometry", "trace", "small", "full", "profile", *RESTART)
PROJS = ("w1", "w2", "w3")


def fingerprint(value, *, newline=False):
    body = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256((body + ("\n" if newline else "")).encode()).hexdigest()


def valid(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value) is not None


def signatures(rows, count):
    require(len(rows) == count and all(set(r) == set(PROJS) and all(map(valid, r.values())) for r in rows),
            "incomplete projection digests")


def geometry(rows, control):
    require(len(rows) == 8, "missing geometry run")
    result = []
    for offset, h, n in ((0, 256, 128), (4, 4608, 2304)):
        base = rows[offset]["signature"]
        require(h != 4608 or base == control, "different B4 baseline")
        for r, b in zip(rows[offset:offset + 4], (4, 2, 1, 4), strict=True):
            require((r["kind"], r["hidden"], r["intermediate"], r["batch"], r["seed"], r["routed"]) ==
                    ("geometry", h, n, b, 1316, [0, 39, 243, 891]), "different numerical batch")
            signatures(r["signature"], 4)
            require(fingerprint(r["signature"]) == r["aggregate"], "changed aggregate")
            changed = {f"{i}.{p}" for i, item in enumerate(r["signature"]) for p in PROJS if item[p] != base[i][p]}
            delta = r["changed_elements"]
            require(changed == {k.rsplit(".", 1)[0] for k in delta} and (not changed) == (b == 4),
                    "inconsistent geometry control")
            words = h * n // 4
            for k, count in delta.items():
                _, p, field = k.split(".")
                sizes = {"suh": n if p == "w2" else h, "svh": h if p == "w2" else n, "trellis": words}
                require(type(count) is int and 0 < count <= sizes[field], "impossible change count")
            result.append(dict(hidden=h, batch=b, changed_projections=len(changed), total_words=12 * words,
                               changed_words=sum(v for k, v in delta.items() if k.endswith(".trellis"))))
    return result


def trace(rows):
    require(len(rows) == 8, "incomplete pre-search trace")
    result = []
    for offset, expert, tokens in ((0, 0, 0), (4, 3, 891)):
        base = rows[offset]
        hashes = base["sha256"]
        require(base["kind"] == "reference" and base["expert"] == expert and len(hashes) == 36
                and all(map(valid, hashes.values())), "missing reference tensor")
        for r, b in zip(rows[offset + 1:offset + 4], (2, 1, 4), strict=True):
            require((r["kind"], r["expert"], r["routed_rows"], r["batch"]) == ("trace", expert, tokens, b),
                    "unexpected expert trace")
            delta = r["delta"]
            require(not delta if b == 4 else bool(delta), "bad trace control")
            for k, item in delta.items():
                require(k in hashes and valid(item["sha256"]) and item["sha256"] != hashes[k]
                        and 0 < item["changed"] <= item["elements"] and 0 < item["max_abs"] < math.inf,
                        "bad tensor delta")
            for p in ("w1", "w3"):
                stages = {k.split(".")[1]: v for k, v in delta.items() if k.startswith(p + ".")}
                require(not stages.keys() & {"weights", "input_moment", "input_signs", "output_signs"},
                        "different inputs or seeds")
                if b != 4:
                    require(("output_moment" in stages) == (b == 1)
                            and {"weight_column_ms", "wavefront_input", "left_factor", "right_factor"} <= stages.keys(),
                            "different first divergence")
                    result.append(dict(expert=expert, batch=b, projection=p, max_abs={
                        k: stages[k]["max_abs"] for k in ("output_moment", "weight_column_ms", "wavefront_input")
                        if k in stages}))
    return result


def workers(cfg, rows, control):
    full, plan = cfg["full"], cfg["plan"]
    e, b, h, n, gu = (16, 4, 4608, 2304, 4) if full else (13, 3, 256, 128, 3.5)
    require(cfg["compare"] and cfg["pinned"] == full and not cfg["part"] and not cfg["verify"]
            and [plan[k] for k in ("experts", "batch_size", "hidden", "intermediate", "k_gu", "k_down", "seed", "layer")]
            == [e, b, h, n, gu, 4, 1316, 0] and plan["encoder_sha256"] == fingerprint(cfg["sources"])
            and all(valid(plan[f"{k}_sha256"]) for k in ("source", "plan", "prefix", "calibration")), "worker inputs")
    identity = fingerprint({"format": "drinkme-exl3-layer-v1", **plan}, newline=True)
    payload = int(h * n * (2 * gu + 4) / 8) + 3 * (2 * (h + n) + 4)
    count = math.ceil(e / b)
    it = iter(rows)
    reference = None
    retries = 0
    for workers_, sequence in ((1, ["0/1"]), (2, ["1/2", "0/2"]), (4, ["3/4", "2/4", "1/2", "1/4", "0/4"])):
        committed = {}
        for part in sequence:
            r = next(it)
            rank, total = map(int, part.split("/"))
            slots = range(rank * count // total, (rank + 1) * count // total)
            require(r["kind"] == "worker" and r["part"] == part and 0 < r["seconds"] < math.inf
                    and len(r["events"]) == len(slots), "worker partition coverage")
            calls = tiles = 0
            for event, j in zip(r["events"], slots, strict=True):
                start, stop = j * b, min(e, (j + 1) * b)
                record = {k: v for k, v in event.items() if k != "status"}
                require(record["layer_sha256"] == identity and record["first"] == start and record["end"] == stop
                        and record["seed"] == 1316 + 3 * start and record["file_bytes"] > record["payload_bytes"]
                        == payload * (stop - start) and valid(record["sha256"]), "batch provenance")
                if j in committed:
                    require(workers_ == 4 and part == "1/2" and event["status"] == "reused" and record == committed[j],
                            "changed or recomputed retry")
                    retries += 1
                else:
                    require(event["status"] == "encoded", "missing encoder call")
                    committed[j] = record
                    calls += 579 if full else 10
                    tiles += 594864 if full else (stop - start) * 668
            require((r["calls"], r["tiles"]) == (calls, tiles), "wrong K4 work or retry")
        reload = next(it)
        ordered = [committed[j] for j in range(count)]
        expected = dict(layer_sha256=identity, ordered_sha256=fingerprint(ordered, newline=True), batches=ordered)
        require(reload["kind"] == "reload" and reload["workers"] == workers_ and reload["seal"] == expected,
                "incomplete or reordered seal")
        outputs = reload["reconstructed"]
        signatures(reload["signature"], e)
        require(not full or reload["signature"][:4] == control, "failed independent B4 control")
        require([v["expert"] for v in outputs] == list(range(e)) and all(
            valid(v["output"]) and 0 < v["nmse"] < 0.5 for v in outputs), "invalid decoded outputs")
        current = (expected, reload["signature"], outputs)
        if reference is None:
            reference = current
        require(current == reference, "worker count changed packed or decoded bytes")
    require(next(it, None) is None and retries == (count + 1) // 2, "extra work or missing retry")
    errors = [v["nmse"] for v in outputs]
    return dict(experts=e, projections=3 * e, batches=count, payload_bytes=e * payload, reused=retries,
                file_bytes=sum(v["file_bytes"] for v in ordered), ordered_sha256=expected["ordered_sha256"],
                nmse_range=[min(errors), max(errors)])


def profile(rows, control):
    require(len(rows) == 6 and all(r["rep"] == i and r["kind"] == ("control" if i % 2 else "profile")
            and r["aggregate"] == fingerprint(control) for i, r in enumerate(rows, -1)), "profile controls")
    result = []
    for r in rows[1::2]:
        t = r["exclusive_ms"]
        total = r["cuda_ms"]
        require(math.isclose(sum(t.values()), total) and min(t.values()) >= 0 and total > 0
                and r["tiles"] == {"quantize_tiles:scales": 97200, "quantize_tiles:wavefront": 331776,
                                   "quantize_tiles:ldlq": 165888}
                and sum(r["calls"][key] for key in r["tiles"]) == 579, "stage coverage")
        search = sum(t[k] for k in r["tiles"])
        refits, factors = [sum(v for k, v in r["inclusive_ms"].items() if k.startswith(label))
                           for label in ("refit_", "_factor:")]
        require(search + refits + factors <= total, "overlapping stages")
        result.append(dict(search_pct=100 * search / total, refit_pct=100 * refits / total,
                           factors_pct=100 * factors / total, packing_ms=t["pack_trellis"]))
    summary = {}
    for key in result[0]:
        values = [row[key] for row in result]
        summary[key] = [min(values), statistics.median(values), max(values)]
    return summary


def restart(records, small):
    cfg, worker, reference = small[:3]
    expected = worker["events"]
    for name, part in zip(RESTART, ("1/2", "0/1", None), strict=True):
        config, event = records[name]
        require(config == {**cfg, "part": part, "compare": False, "verify": part is None},
                "restart identity changed")
        if part is None:
            require(event == {k: v for k, v in reference.items() if k != "workers"}, "restart reload changed")
        else:
            reused = [{**v, "status": "reused"} for v in expected[2:]]
            require(event["kind"] == "worker" and event["part"] == part and 0 < event["seconds"] < math.inf
                    and event["events"] == (expected[2:] if name == "part" else expected[:2] + reused)
                    and (event["calls"], event["tiles"]) == ((30, 4676) if name == "part" else (20, 4008)),
                    "incorrect cross-process retry")
    return dict(processes=3, missing=2, reused=3, ordered_sha256=reference["seal"]["ordered_sha256"])


def telemetry(folder):
    def stamp(name):
        raw = (folder / name).read_text().strip()
        # GNU date writes nanoseconds; fromisoformat in Python 3.10 accepts microseconds.
        return datetime.fromisoformat(re.sub(r",(\d{6})\d{3}", r".\1", raw))

    with (folder / "gpu.csv").open() as f:
        rows = list(csv.reader(f))[1:]
    times = [stamp("start.txt"), *(datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
                                   for r in rows), stamp("end.txt")]
    temps = [float(row[1]) for row in rows]
    require(len(temps) > 1 and all(math.isfinite(t) for t in temps)
            and all(0 < (b - a).total_seconds() < 0.5 for a, b in pairwise(times)), "telemetry gaps")
    return {"temperature_c": [min(temps), max(temps)], "samples": len(temps),
            "run_seconds": (times[-1] - times[0]).total_seconds()}


def upgraded_workers(folder, original, control):
    """The library changes the plan ID. The actual files and output hashes must match."""
    files = {"device.csv", "raw.jsonl", "start.txt", "end.txt", "gpu.csv", "exit.txt"}
    manifest = folder / "files.sha256"
    expected, wheel_hash, kernel = {
        "grouped": ("6605a12c5a4aa8ceb571be7af71190d19915ed7a4b0eb11f0d991d2dc8cd26d9", GROUPED_WHEEL, GROUPED_SOURCE),
        "paired": ("08913b61d4ad27ce77d7e3e9a52084b6140461067a52000cbc49dc52d825dcfb", PAIRED_WHEEL, PAIRED_SOURCE),
        "transpose": ("b406506a869cbe0fb6b543f6c2c149fc172ff4667bed695752bcb05ffe39e0ca",
                      TRANSPOSE_WHEEL, TRANSPOSE_SOURCE),
        "anchor": ("99d62d2f1be5ab9c2553f572f106df4d7b484b81f4479e76a3d1ec2b5027779c",
                   ANCHOR_WHEEL, ANCHOR_SOURCE),
    }[folder.name]
    require(digest(manifest) == expected, "different worker archive")
    for line in manifest.read_text().splitlines():
        h, name = line.split("  ")
        require(name in files and digest(folder / name) == h, "changed worker receipt")
        files.remove(name)
    require(not files and (folder / "exit.txt").read_text().strip() == "0", "partial worker run")
    rows = [json.loads(s) for s in (folder / "raw.jsonl").read_text().splitlines()]
    require(rows[-1] == original[-1] == {"kind": "complete"}, "incomplete worker run")
    current = ROOT / "benchmarks/receipts/quant/trellis-k4" / folder.name / "wheel/raw.jsonl"
    wheel = json.loads(current.read_text().splitlines()[0])
    require(digest(current) == wheel_hash and wheel["source"]["trellis_k4.cu"] == kernel
            and wheel["library"] != original[0]["sources"]["library"], "wrong worker kernel")
    source = {**original[0]["sources"], "library": wheel["library"]}
    plan = {**original[0]["plan"], "encoder_sha256": fingerprint(source)}
    require(rows[0] == {**original[0], "plan": plan, "sources": source}, "different worker fixture")
    summary = workers(rows[0], rows[1:-1], control)
    for old, new in zip(original, rows, strict=True):
        if old["kind"] == "reload":
            require(all(old[k] == new[k] for k in ("signature", "reconstructed", "workers")),
                    "projection or decoded output changed")
            for a, b in zip(old["seal"]["batches"], new["seal"]["batches"], strict=True):
                require({**a, "layer_sha256": b["layer_sha256"]} == b, "packed file changed")
    return summary


def report(root, *, paired=False, transpose=False, anchor=False):
    files = {f"{name}/{leaf}" for name in CASES for leaf in
             ("raw.jsonl", "start.txt", "end.txt", "gpu.csv", "device.csv", "exit.txt")}
    for text in (root / "files.sha256").read_text().splitlines():
        value, path = text.split("  ")
        require(path in files and value == digest(root / path), f"changed archive entry: {path}")
        files.remove(path)
    require(not files, "missing archive entry")
    prior = ROOT / "benchmarks/receipts/quant/trellis-k4"
    historical = digest(root / "files.sha256") == "6a6bd76d7d466e7d49d1b65e0b3eaac17d0f2a235eec492bd284c5d5b715edff"
    for text in (prior / "files.sha256").read_text().splitlines():
        value, path = text.split("  ")
        if path in ("baseline/raw.jsonl", "wheel/raw.jsonl"):
            require(value == digest(prior / path), "changed independent control")
    ref = json.loads((prior / "wheel/raw.jsonl").read_text().splitlines()[0])
    baseline = [r["hashes"] for s in (prior / "baseline/raw.jsonl").read_text().splitlines()
                if (r := json.loads(s))["kind"] == "batch"]
    require(len(baseline) >= 4 and all(r == baseline[0] for r in baseline), "unstable baseline")
    summaries, samples, processes = {}, {}, {}
    for case in CASES:
        folder = root / case
        rows = [json.loads(s) for s in (folder / "raw.jsonl").read_text().splitlines()]
        cfg, body = rows[0], rows[1:-1]
        require(cfg["kind"] == "config" and rows[-1] == {"kind": "complete"}
                and (folder / "exit.txt").read_text().strip() == "0", "incomplete run")
        src = cfg["sources"] if case in ("small", "full", *RESTART) else cfg
        require(src["gpu"] == ref["name"] and src["library"] == ref["library"]
                and src["torch"] == ref["torch"] and src.get("upstream", ref["upstream"]) == ref["upstream"],
                "different execution environment")
        code = src.get("files") or src.get("source") or src["sources"]
        require(code["quantize.py"] == ref["source"]["quantize.py"], "different upstream quantizer")
        for k, v in code.items():
            if k not in ("quantize.py", "exl3.py"):
                local = ROOT / ("tools/quant" if k.startswith(("profile_", "bench_", "probe_", "trace_"))
                                else "myron/quant") / k
                expected = source_digest(local, v)
                if historical and k == "trellis_k4.cu":
                    # This profile is for the pre-grouping search. Bind it to
                    # the original source and binary, including in the sdist.
                    expected = "7bfada8d20ae3167b63e5b1fed2e3e8524ab5765d59fce8ff797ee312b5dd179"
                    require(src["library"] == "e88421f07cc622961d38ea3d7072bb889d99f6ec53671f8e2bd8c8e30af53ed2",
                            "changed profile binary")
                require(local.name == k and expected == v, f"source mismatch: {k}")
        samples[case] = telemetry(folder)
        if case == "trace":
            summaries[case] = trace(body)
        elif case == "geometry":
            summaries[case] = geometry(body, baseline[0])
        elif case == "profile":
            summaries[case] = profile(body, baseline[0])
        elif case in RESTART:
            require(len(body) == 1, "unexpected process events")
            processes[case] = (cfg, body[0])
        else:
            require(cfg["full"] == (case == "full"), "wrong worker case")
            summaries[case] = workers(cfg, body, baseline[0])
            if case == "small":
                small = rows
            else:
                full = rows
    summaries["restart"] = restart(processes, small)
    kernels = ["grouped"]
    if paired or transpose or anchor:
        kernels.append("paired")
    if transpose or anchor:
        kernels.append("transpose")
    if anchor:
        kernels.append("anchor")
    for kernel in kernels:
        summaries[kernel] = upgraded_workers(root / kernel, full, baseline[0])
        samples[kernel] = telemetry(root / kernel)
    return dict(telemetry=samples, **summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", default=ROOT / "benchmarks/receipts/quant/expert-shards")
    parser.add_argument("--paired", action="store_true", help="also check the paired-step wheel and decoded outputs")
    parser.add_argument("--transpose", action="store_true", help="also check the paired and transpose wheels")
    parser.add_argument("--anchor", action="store_true", help="include direct initialization and all previous wheels")
    args = parser.parse_args()
    print(json.dumps(report(args.archive, paired=args.paired, transpose=args.transpose, anchor=args.anchor),
                     indent=2, allow_nan=False))
