"""Replay K4 A/B runs and check earlier controls without CUDA."""

import argparse
import csv
import json
import math
import re
import statistics as st
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path

from report_trellis_k4 import (
    ANCHOR_SOURCE, ANCHOR_WHEEL, GROUPED_WHEEL, PAIRED_SOURCE, PAIRED_WHEEL, TRACE_SOURCE, TRACE_WHEEL,
    TRANSPOSE_SOURCE, TRANSPOSE_WHEEL, digest, report, require,
)

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "benchmarks/receipts/quant/trellis-k4"


def read(path):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    require(records[0]["kind"] == "config" and records[-1] == {"kind": "complete"}, "partial experiment")
    return records


def stats(times):
    med = {k: st.median(t) for k, t in times.items()}
    spread = {k: (max(t) - min(t)) / med[k] for k, t in times.items()}
    return med, spread, med["control"] / med["candidate"]


def compare(records, samples, old, new, *, batch, screen=None):
    cfg = records[0]
    source = new[0]["source"].copy()
    library = new[0]["library"]
    if screen is not None:
        source["trellis_k4.cu"] = digest(screen / "trellis_k4.cu")
        library = {
            "staged": "d1b7629a848ec5715f38cbde9320f99aa521f796c40083ffdd2025045e9a6f53",
            "layout": "a0cf6d7df2a10c57023e5352afd9024930b33890eced45f47d4cd7dfb87ce374",
            "unsigned": "e6e4dd5b46caf0c6034052ce2aefb49d0d3f292c6c89d0c6f544ea533a076b0b",
            "plain": "ed3b96c2798b0c13bb6a502fa7c4d6089141e7f736d5dec3d656f195b0b6f6ed",
            "swizzle": "45e1fc022434e417aef8ae3cad9b2beb16faf395e8b6b12a711801f0301f2ff5",
        }[screen.name]
    require(cfg["batch"] is batch and cfg["pinned"] is batch and cfg["gpu"] == new[0]["name"]
            and all(cfg[k] == new[0][k] == old[0][k] for k in ("sms", "torch", "triton", "cuda", "upstream"))
            and cfg["library"] == dict(control=old[0]["library"], candidate=library)
            and cfg["library"]["control"] != cfg["library"]["candidate"], "changed build or environment")
    require(cfg["files"] == {**source, "compare_k4_search.py":
            digest(ROOT / "tools/quant/compare_k4_search.py")}, "different source")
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


def replay(root, *, trace=False, paired=False, transpose=False, anchor=False):
    require(sum((trace, paired, transpose, anchor)) <= 1, "select one K4 study")
    manifest = root / "files.sha256"
    screens = (("plain", "swizzle") if anchor else ("unsigned",) if transpose else
               ("layout",) if paired else ("staged",) if trace else ())
    folders = ("search", "batch", "wheel") + screens
    files = {f"{folder}/{leaf}" for folder in folders
             for leaf in ("raw.jsonl", "gpu.csv", "device.csv", "start.txt", "end.txt", "exit.txt")} | {"nvcc.log"}
    if screens:
        files.update(f"{screen}/{leaf}" for screen in screens for leaf in ("trellis_k4.cu", "nvcc.log"))
        expected = {
            "plain": "4e8cd3b713323c2f274c5b929fe9cf6ab6f61de3b588a7e44d3da54f2dd4e155",
            "unsigned": "49c608c4ce70ca2843ef548d32dc1ca98f73762fdb54c8ede13833223f5bf280",
            "layout": "6c04b4fd91c28a2127f187d819b23c379591f2401e978169bb6ef38b2723b9e0",
            "staged": "de461526e5c6ae6c9b7f1429f50767be35a71a97dce1cc60f78f45a3e3e969ab",
        }[screens[0]]
        require(digest(manifest) == expected, "different K4 archive")
    for line in manifest.read_text().splitlines():
        h, name = line.split("  ")
        require(name in files and digest(root / name) == h, f"invalid archive entry: {name}")
        files.remove(name)
    require(not files and all((root / tag / "exit.txt").read_text().strip() == "0"
                              for tag in folders), "incomplete receipts")
    baseline = ARCHIVE / "baseline/raw.jsonl"
    prev = ARCHIVE / ("transpose/wheel" if anchor else "paired/wheel" if transpose else
                      "trace/wheel" if paired else "grouped/wheel" if trace else "wheel")
    old = read(prev / "raw.jsonl")
    new = read(root / "wheel/raw.jsonl")
    previous = report(prev / "raw.jsonl", prev / "gpu.csv", baseline, sample_ms=100 if paired or transpose or anchor else 250)
    wheel = report(root / "wheel/raw.jsonl", root / "wheel/gpu.csv", baseline, sample_ms=100 if screens else 250)
    if anchor:
        require(previous["raw_sha256"] == TRANSPOSE_WHEEL and new[0]["pinned"] is True
                and new[0]["library"] == "1dea2aff7320155ea25fc3000d8d2d4e7b428847d457f7ab82096611c043e5f2"
                and new[0]["source"]["trellis_k4.cu"] == ANCHOR_SOURCE and wheel["raw_sha256"] == ANCHOR_WHEEL,
                "different anchor kernel")
        require("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in (root / "nvcc.log").read_text()
                and all("100 bytes spill stores, 180 bytes spill loads" in (root / name / "nvcc.log").read_text()
                        for name in screens), "unexpected compiler report")
        result = {"transpose_vs_upstream": previous, "anchor_vs_upstream": wheel}
    elif transpose:
        require(previous["raw_sha256"] == PAIRED_WHEEL and new[0]["pinned"] is True
                and new[0]["library"] == "60198c4ec20f7022b496976c084b3956f23a85ab09229290391d85ea0e0dd3b4"
                and new[0]["source"]["trellis_k4.cu"] == TRANSPOSE_SOURCE and wheel["raw_sha256"] == TRANSPOSE_WHEEL,
                "different transpose kernel")
        require("120 bytes spill stores, 192 bytes spill loads" in (root / "nvcc.log").read_text()
                and "4 bytes spill stores, 4 bytes spill loads" in (root / "unsigned/nvcc.log").read_text(),
                "unexpected compiler report")
        result = {"paired_vs_upstream": previous, "transpose_vs_upstream": wheel}
    elif paired:
        require(previous["raw_sha256"] == TRACE_WHEEL and new[0]["pinned"] is True
                and new[0]["library"] == "f2a2d5330443f49e08caaaccfaa47acb0f802ee2b0014c905b7b0c5fd15bb957"
                and new[0]["source"]["trellis_k4.cu"] == PAIRED_SOURCE and wheel["raw_sha256"] == PAIRED_WHEEL,
                "different paired kernel")
        require("4 bytes spill stores, 4 bytes spill loads" in (root / "nvcc.log").read_text()
                and "12 bytes spill stores, 12 bytes spill loads" in (root / "layout/nvcc.log").read_text(),
                "unexpected compiler report")
        result = {"trace_vs_upstream": previous, "paired_vs_upstream": wheel}
    elif trace:
        require(previous["raw_sha256"] == GROUPED_WHEEL and new[0]["pinned"] is True
                and new[0]["library"] == "0ac441ddd0125741c67b000b2897ad585d7940122d271bfc6a60b4049b0c4a85"
                and new[0]["source"]["trellis_k4.cu"] == TRACE_SOURCE and wheel["raw_sha256"] == TRACE_WHEEL,
                "different trace kernel")
        require("0 bytes spill stores, 0 bytes spill loads" in (root / "nvcc.log").read_text()
                and "72 bytes spill stores, 72 bytes spill loads" in (root / "staged/nvcc.log").read_text(),
                "unexpected compiler report")
        result = {"grouped_vs_upstream": previous, "trace_vs_upstream": wheel}
    else:
        result = {"previous_vs_upstream": previous, "grouped_vs_upstream": wheel}
    for stage in folders:
        if stage == "wheel" and not screens:
            continue
        with (root / stage / "gpu.csv").open() as f:
            samples = [(datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp(),
                        float(r[1])) for r in list(csv.reader(f))[1:]]
        require(len(samples) > 1 and all(0 < b[0] - a[0] < 0.5 for a, b in pairwise(samples))
                and all(math.isfinite(t) for _, t in samples), "invalid telemetry")
        if screens:
            stamps = [datetime.fromisoformat(re.sub(r",(\d{6})\d{3}", r".\1",
                      (root / stage / file).read_text().strip())).timestamp()
                      for file in ("start.txt", "end.txt")]
            require(0 <= samples[0][0] - stamps[0] < .5 and 0 <= stamps[1] - samples[-1][0] < .5
                    and all(.09 < b[0] - a[0] < .2 for a, b in pairwise(samples)), "K4 telemetry coverage")
        if stage == "wheel":
            continue
        rows = read(root / stage / "raw.jsonl")
        if stage == "search":
            key = "screen"
        elif stage in screens:
            key = f"{stage}_screen"
        else:
            key = ("anchor_vs_transpose" if anchor else "transpose_vs_paired" if transpose else "paired_vs_trace" if paired else
                   "trace_vs_grouped" if trace else "grouped_vs_previous")
        result[key] = compare(rows, samples, old, new, batch=stage == "batch",
                              screen=root / stage if stage in screens else None)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", nargs="?", type=Path)
    study = p.add_mutually_exclusive_group()
    study.add_argument("--trace", action="store_true", help="Replay the cooperative traceback study")
    study.add_argument("--paired", action="store_true", help="Replay paired steps and the rejected cost layout")
    study.add_argument("--transpose", action="store_true", help="Replay the transposed shared state and unsigned screen")
    study.add_argument("--anchor", action="store_true", help="Replay direct initialization and both traceback screens")
    args = p.parse_args()
    root = args.directory or ARCHIVE / ("anchor" if args.anchor else "transpose" if args.transpose else "paired" if args.paired else
                                        "trace" if args.trace else "grouped")
    print(json.dumps(replay(root, trace=args.trace, paired=args.paired, transpose=args.transpose, anchor=args.anchor),
                     indent=2, allow_nan=False))
