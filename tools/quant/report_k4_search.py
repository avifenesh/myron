"""Replay the two direct K4 comparisons and verify the earlier control without CUDA."""

import argparse
import csv
import json
import math
import statistics as st
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path

from report_trellis_k4 import digest, report, require

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/trellis-k4"


def read(path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    require(records[0]["kind"] == "config" and records[-1] == {"kind": "complete"}, "partial experiment")
    return records


def stats(times):
    med = {k: st.median(t) for k, t in times.items()}
    spread = {k: (max(t) - min(t)) / med[k] for k, t in times.items()}
    return med, spread, med["control"] / med["candidate"]


def compare(records, samples, old, new, *, batch):
    cfg = records[0]
    require(cfg["batch"] is batch and cfg["pinned"] is batch and cfg["gpu"] == new[0]["name"]
            and all(cfg[k] == new[0][k] == old[0][k] for k in ("sms", "torch", "triton", "cuda", "upstream"))
            and cfg["library"] == dict(control=old[0]["library"], candidate=new[0]["library"])
            and cfg["library"]["control"] != cfg["library"]["candidate"], "changed build or environment")
    require(cfg["files"] == {**new[0]["source"], "compare_k4_search.py":
            digest(ROOT / "scripts/compare_k4_search.py")}, "different source")
    gates = [r for r in old if r["kind"] in ("exact", "mixed", "guards")]
    require(gates == [r for r in new if r["kind"] in ("exact", "mixed", "guards")]
            == records[1:1 + len(gates)], "upstream reconstruction, mixed dispatch or edge case changed")
    it = iter(records[1 + len(gates):-1])
    prior_end = 0
    out = {}
    for stage in (("search", "batch") if batch else ("search",)):
        signature = next(v["signature"] for v in new if v["kind"] == stage)
        require(all(v["signature"] == signature for v in old if v["kind"] == stage), "changed reference")
        calls, tiles = (1, 41472) if stage == "search" else (579, 594864)
        times = {"control": [], "candidate": []}
        temperatures = []
        peak = 0
        for rep in range(-1, 5):
            for k in reversed(times) if rep % 2 else times:
                r = next(it)
                require((r["kind"], r["rep"], r["arm"]) == (stage, rep, k), "missing or reordered pair")
                require(r["signature"] == signature and (r["calls"], r["tiles"]) == (calls, tiles),
                        "different projection, tile or work count")
                ms = r["wall_ms"]
                start = r["start_ns"] / 1e9
                require(samples[0][0] <= start <= samples[-1][0] and start > prior_end
                        and 0 < r["cuda_ms"] <= ms + 2 and 0 < ms < math.inf
                        and r["peak_bytes"] > 0, "clock or memory")
                prior_end = start + ms / 1000
                require(prior_end <= samples[-1][0] + .5, "measurement past telemetry")
                if rep >= 0:
                    times[k].append(ms)
                    peak = max(peak, r["peak_bytes"])
                    covered = [temp for stamp, temp in samples if start <= stamp <= prior_end]
                    require(covered, "missing timed samples")
                    temperatures.extend(covered)
            if rep == 2:
                med, spread, ratio = stats(times)
                extend = max(spread.values()) > .005 or abs(ratio - 1) <= 2 * sum(spread.values())
                require(next(it) == dict(kind="decision", stage=stage, ratio=ratio, spread=spread, extend=extend),
                        "wrong extension decision")
                if not extend:
                    break
        med, spread, ratio = stats(times)
        pairs = [a / b for a, b in zip(*times.values(), strict=True)]
        require(next(it) == dict(kind="summary", stage=stage, repeats=len(pairs), medians=med, ratio=ratio,
                                 spread=spread, pairs=pairs), "summary mismatch")
        require(temperatures, "no thermal samples")
        out[stage] = dict(repeats=len(pairs), median_ms=med, ratio=ratio, pair_range=[min(pairs), max(pairs)],
                          spread=spread, peak_bytes=peak, temperature_c=[min(temperatures), max(temperatures)])
    require(next(it, None) is None, "extra rows")
    return out


def replay(root):
    manifest = root / "files.sha256"
    files = {f"{folder}/{leaf}" for folder in ("search", "batch", "wheel")
             for leaf in ("raw.jsonl", "gpu.csv", "device.csv", "start.txt", "end.txt", "exit.txt")} | {"nvcc.log"}
    for line in manifest.read_text().splitlines():
        h, name = line.split("  ")
        require(name in files and digest(root / name) == h, f"invalid archive entry: {name}")
        files.remove(name)
    require(not files and all((root / tag / "exit.txt").read_text().strip() == "0"
                              for tag in ("search", "batch", "wheel")), "incomplete receipts")
    baseline = ARCHIVE / "baseline/raw.jsonl"
    prev = ARCHIVE / "wheel"
    old = read(prev / "raw.jsonl")
    new = read(root / "wheel/raw.jsonl")
    previous = report(prev / "raw.jsonl", prev / "gpu.csv", baseline)
    wheel = report(root / "wheel/raw.jsonl", root / "wheel/gpu.csv", baseline)
    result = {"previous_vs_upstream": previous, "grouped_vs_upstream": wheel}
    for stage in ("search", "batch"):
        with (root / stage / "gpu.csv").open() as f:
            samples = [(datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp(),
                        float(r[1])) for r in list(csv.reader(f))[1:]]
        require(len(samples) > 1 and all(0 < b[0] - a[0] < 0.5 for a, b in pairwise(samples))
                and all(math.isfinite(t) for _, t in samples), "invalid telemetry")
        rows = read(root / stage / "raw.jsonl")
        result["screen" if stage == "search" else "grouped_vs_previous"] = compare(
            rows, samples, old, new, batch=stage == "batch")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", nargs="?", type=Path, default=ARCHIVE / "grouped")
    print(json.dumps(replay(p.parse_args().directory), indent=2, allow_nan=False))
