"""Recompute the direct-start K4 stage breakdown on CPU using the frozen B4 control."""

import csv
from datetime import datetime, timezone
from itertools import pairwise
import json
import math
import re
import statistics as st

from report_expert_shards import fingerprint, profile
from report_k4_search import ARCHIVE, ROOT, read
from report_trellis_k4 import ANCHOR_WHEEL, digest, require, source_digest


MANIFEST = "743b0246f4676a4d3774b51d19380d617c0461ee7faa17aab26c23ddf881be5d"
CALLS = {
    "_regularize": 2, "scales": 2, "quantize_tiles:scales": 4,
    "_factor:4608": 1, "_factor:2304": 2, "cholesky:4608": 3, "cholesky:2304": 7, "inv:16": 3,
    "wavefront": 1, "quantize_tiles:wavefront": 431, "pack_trellis": 2,
    "refit_two_sided": 1, "_refit_solve:2304": 4, "_refit_solve:4608": 2, "cholesky_solve": 7,
    "ldlq": 1, "quantize_tiles:ldlq": 144, "refit_cross_w2": 1,
}


def samples(folder):
    def stamp(name):
        text = (folder / name).read_text().strip()
        return datetime.fromisoformat(re.sub(r",(\d{6})\d{3}", r".\1", text))

    start, end = stamp("start.txt"), stamp("end.txt")
    with (folder / "gpu.csv").open() as file:
        reader = csv.reader(file, skipinitialspace=True)
        require(next(reader)[0] == "timestamp", "missing telemetry header")
        data = [(datetime.strptime(t, "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc), float(c))
                for t, c, *_ in reader]
    # This profile starts the monitor after checksumming the installed files.
    require(len(data) > 1 and 0 <= (data[0][0] - start).total_seconds() < 1
            and 0 <= (end - data[-1][0]).total_seconds() < .25
            and all(.09 < (b[0] - a[0]).total_seconds() < .2 for a, b in pairwise(data)), "telemetry coverage")
    temps = [c for _, c in data]
    require(all(math.isfinite(c) for c in temps), "invalid temperature")
    return dict(samples=len(data), temperature_c=[min(temps), max(temps)], run_seconds=(end - start).total_seconds())


def breakdown(row):
    t, inc, ex = row["cuda_ms"], row["inclusive_ms"], row["exclusive_ms"]
    require(row["calls"] == CALLS and inc.keys() == CALLS.keys() and ex.keys() == CALLS.keys() | {"outside"},
            "stage coverage")
    require(all(0 <= ex[k] <= inc[k] < t for k in inc) and ex["outside"] >= 0
            and math.isclose(math.fsum(ex.values()), t, abs_tol=1e-6, rel_tol=0), "invalid stage times")
    for key in ("wavefront", "ldlq", "scales"):
        child = "quantize_tiles:" + key
        require(ex[child] == inc[child] and math.isclose(inc[key] - ex[key], ex[child]), "nested tile time")
    require(math.isclose(inc["_regularize"] - ex["_regularize"], inc["scales"]), "scale selection time")
    refit = ("refit_two_sided", "refit_cross_w2")
    require(math.isclose(sum(inc[k] - ex[k] for k in refit),
                         inc["_refit_solve:2304"] + inc["_refit_solve:4608"]), "nested refit solves")
    search = {k: ex["quantize_tiles:" + k] for k in ("scales", "wavefront", "ldlq")}
    stages = dict(search=sum(search.values()), refits=sum(inc[k] for k in refit),
                  factors=inc["_factor:2304"] + inc["_factor:4608"], feedback=ex["wavefront"] + ex["ldlq"],
                  packing=ex["pack_trellis"])
    stages["other"] = t - math.fsum(stages.values())
    require(stages["other"] >= ex["_regularize"] + ex["scales"], "overlapping stages")
    pct = {k: v * 100 / t for k, v in stages.items()}
    return dict(rep=row["rep"], cuda_ms=t, search_ms=search, stage_ms=stages, stage_pct=pct,
                half_search_time_ratio=t / (t - .5 * stages["search"]),
                zero_search_time_ratio=t / (t - stages["search"]))


def replay(folder):
    manifest = folder / "files.sha256"
    require(digest(manifest) == MANIFEST, "different profile manifest")
    for line in manifest.read_text().splitlines():
        h, name = line.split("  ")
        require(digest(folder / name) == h, "changed receipt: " + name)
    baseline = ARCHIVE / "baseline/raw.jsonl"
    wheel = ARCHIVE / "anchor/wheel/raw.jsonl"
    require(digest(baseline) == "9b138f6d2552b5dbec65844d1ce0344aeed48206a2ec6a8a4d808b19e7702b2b"
            and digest(wheel) == ANCHOR_WHEEL, "different packed controls")
    original = [json.loads(line) for line in baseline.read_bytes().splitlines()]
    require(original[-1]["kind"] == "complete" and original[-1]["repetitions"] == 5, "partial baseline")
    reference = [r["hashes"] for r in original if r["kind"] == "batch"]
    previous = read(wheel)
    require(len(reference) == 6 and all(x == reference[0] for x in reference)
            and all(r["signature"] == reference[0] for r in previous if r["kind"] == "batch"),
            "different upstream projection")
    cfg, *body, _ = read(folder / "raw.jsonl")
    program = previous[0]
    source = dict(program["source"])
    del source["compare_trellis_k4.py"]
    source["profile_expert_k4.py"] = digest(ROOT / "tools/quant/profile_expert_k4.py")
    for name, h in source.items():
        if name != "quantize.py":
            sub = "tools/quant" if name.startswith(("profile_", "bench_")) else "myron/quant"
            require(source_digest(ROOT / sub / name, h) == h, "source mismatch: " + name)
    require(cfg["source"] == source and cfg["gpu"] == program["name"] and cfg["pinned"] is True
            and all(cfg[k] == program[k] for k in ("torch", "triton", "library", "upstream"))
            and (folder / "exit.txt").read_text().strip() == "0", "program mismatch")
    sensor = samples(folder)
    require(all(0 < r["cuda_ms"] <= r["wall_ms"] + .1 and abs(r["cuda_ms"] - r["wall_ms"]) < 1
                and r["peak_bytes"] > 0 for r in body) and sum(r["wall_ms"] for r in body) < sensor["run_seconds"] * 1000,
            "clock or allocation mismatch")
    summary = profile(body, reference[0])
    spans = [breakdown(r) for r in body if r["kind"] == "profile"]
    return dict(aggregate=fingerprint(reference[0]), telemetry=sensor, ranges=summary,
                warmup_ms=body[0]["wall_ms"], controls_ms=[r["wall_ms"] for r in body[2::2]],
                peak_bytes=max(r["peak_bytes"] for r in body), profiles=spans,
                median_stage_ms={k: st.median(p["stage_ms"][k] for p in spans) for k in spans[0]["stage_ms"]})


if __name__ == "__main__":
    print(json.dumps(replay(ARCHIVE / "stages"), indent=2, allow_nan=False))
