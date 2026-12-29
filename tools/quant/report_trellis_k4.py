"""Recompute the synthetic K4 A/B from the raw event log, without CUDA or torch."""

import argparse
import csv
import hashlib
import itertools
import json
import math
import statistics as st
from datetime import datetime, timezone
from pathlib import Path

# Only these exact wheel records may use an older CUDA source.
GROUPED_WHEEL = "0c73a2b715a0a88f50542c99b28ef559cbdbb4b8b9b94a0dfe71a274687e8e4e"
GROUPED_SOURCE = "996080e966096bf6e5e44eebac73aac173479720af3f6cb5f9ce90e9b606eb4b"
TRACE_WHEEL = "af185441e5609b133c7acfbbd7fa1513cb23c53ab04730b251e3b2f8b735b85a"
TRACE_SOURCE = "1854946b8454f1269aec3e2084738f049d692233ef35017c0e9d8e0437c23e7d"
PAIRED_WHEEL = "47fed1ee893b1ce5045adfb559099944379203d3106adb470da3af645452933e"
PAIRED_SOURCE = "222e8679bea3bb04baa97c553c21ae5c0b01864f60f8da0bc002dfd205be7e29"
TRANSPOSE_WHEEL = "0b5e4afcf3c23a8bbe049d98de6d44b12c99f567e31549891043853d0b37d835"
TRANSPOSE_SOURCE = "8034937dc2b69e1d30f76a6e1abbc83a2b4994e0a28bde27f02491ee9b2a1383"
ANCHOR_WHEEL = "b30c30836668a37ac081476b6ce1c56b46e72a32b88703d1b34708c02b80f4f6"
ANCHOR_SOURCE = "1371be80bdb194a59a901cee9e0e69883306201bf1d4e864a62a02e257d87bdd"
ARCHIVED_KERNELS = {
    "6c7f1c988a0b99044b5d79f9e0a1d8b0b37665f8966ef7b166e414d38c3fe17b":
        "7bfada8d20ae3167b63e5b1fed2e3e8524ab5765d59fce8ff797ee312b5dd179",
    GROUPED_WHEEL: GROUPED_SOURCE,
    TRACE_WHEEL: TRACE_SOURCE,
    PAIRED_WHEEL: PAIRED_SOURCE,
    TRANSPOSE_WHEEL: TRANSPOSE_SOURCE,
}
# The archived runs used this sauce_wavefront.py. Its tensor offsets were int32,
# which holds every offset at the recorded sizes of four experts or fewer per batch.
ARCHIVED_WAVEFRONT = "70e91a0afa2ef8b82406a7ac548630c5f1692419ddc6c6201417ea40a9441a0e"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_digest(path, recorded):
    """Digest a receipt must name for a source: the current file or the archived wavefront."""
    if path.name == "sauce_wavefront.py" and recorded == ARCHIVED_WAVEFRONT:
        return recorded
    return digest(path)


def report(raw, telemetry=None, baseline=None, *, sample_ms=250):
    records = [json.loads(line) for line in raw.read_text().splitlines()]
    cfg = records[0]
    raw_hash = digest(raw)
    require(cfg["kind"] == "config" and records[-1] == {"kind": "complete"}, "incomplete run")
    require(
        all(
            r["kind"]
            in {"exact", "fractional_control", "mixed", "guards", "search", "batch", "decision", "summary"}
            for r in records[1:-1]
        ),
        "unexpected event",
    )
    sms = cfg["sms"]
    require(cfg["history_bytes"] == sms * 256 * 2048, "history shape")
    require(cfg["upstream_launch"] == [True, sms], "unexpected control launch")
    roots = Path(__file__).resolve().parents[2]
    for file in (
        "bench_exl3_encoder.py",
        "compare_trellis_k4.py",
        "sauce_batch.py",
        "sauce_encoder.py",
        "sauce_wavefront.py",
        "trellis_k4.py",
        "trellis_k4.cu",
    ):
        folder = "tools/quant" if file.startswith(("bench_", "compare_")) else "myron/quant"
        expected = source_digest(roots / folder / file, cfg["source"][file])
        if file == "trellis_k4.cu":
            expected = ARCHIVED_KERNELS.get(raw_hash, expected)
        require(cfg["source"][file] == expected, f"source mismatch: {file}")
    exact = [row for row in records if row["kind"] == "exact"]
    counts = [1, 16, sms - 1, sms, sms + 1, 257, 576, 4099, 41472]
    require(
        [(r["count"], r["seed"]) for r in exact]
        == [(n, 1216) for n in counts] + [(4099, seed) for seed in (10, 2718, 65537)] + [(1152, 1216)],
        "missing edge cases",
    )
    for r in exact:
        require(
            r["rate"] == 4
            and r["bytes"] == 128 * r["count"]
            and 0 <= r["mse"] < 1
            and len(bytes.fromhex(r["sha256"])) == 32,
            "tile proof",
        )
    (fractional,) = (r for r in records if r["kind"] == "fractional_control")
    require(
        (fractional["count"], fractional["rate"], fractional["bytes"]) == (257, 3.5, 28784),
        "fractional control",
    )
    require(
        [(r["gate_up"], r["down"], r["tiles"]) for r in records if r["kind"] == "mixed"]
        == [(3.5, 4, 1336), (4, 3.5, 2672), (3.5, 3.5, 0)],
        "mixed dispatch",
    )
    require(
        [r for r in records if r["kind"] == "guards"]
        == [{"kind": "guards", "invalid_inputs": 6, "invalid_costs": 2, "stream_isolation": True}],
        "guard coverage",
    )
    result = {"raw_sha256": raw_hash, "exact_cases": len(exact)}
    gpu = []
    if telemetry:
        with telemetry.open() as f:
            reader = csv.reader(f, skipinitialspace=True)
            require(next(reader)[0] == "timestamp", "telemetry header")
            for stamp, *row in reader:
                at = datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=timezone.utc)
                gpu.append((int(at.timestamp() * 1e9), *map(float, row)))
        gaps = [(b[0] - a[0]) / 1e6 for a, b in itertools.pairwise(gpu)]
        require(min(gaps) > 0 and max(gaps) < 2 * sample_ms
                and sample_ms - 5 <= st.median(gaps) <= sample_ms + 15, "telemetry gaps")
        result["telemetry"] = {
            "samples": len(gpu),
            "sha256": digest(telemetry),
            "max_c": max(r[1] for r in gpu),
        }
    reference = None
    if baseline:
        control = [json.loads(line) for line in baseline.read_text().splitlines()]
        require(control[-1]["kind"] == "complete" and control[0]["seed"] == 1216, "prior control")
        require(
            cfg["upstream"] in control[0]["files"].values()
            and control[0]["files"]["quantize.py"] == cfg["source"]["quantize.py"],
            "upstream mismatch",
        )
        batches = [r["hashes"] for r in control if r["kind"] == "batch"]
        reference = batches[0]
        require(len(batches) >= 4 and all(v == reference for v in batches), "prior batch mismatch")
        profiles = [r for r in control if r["kind"] == "profile"]
        require(len(profiles) == 3, "prior profiles")
        for r in profiles:
            require(
                r["tiles"]
                == {
                    "quantize_tiles:g_scale_search_batch": 97200,
                    "quantize_tiles:wavefront": 331776,
                    "quantize_tiles:ldlq_batched": 165888,
                },
                "tile accounting",
            )
            require(math.isclose(sum(r["exclusive_ms"].values()), r["cuda_ms"]), "CUDA accounting")
        for r in control:
            if r["kind"] == "tiles":
                expected = fractional if r["rate"] == 3.5 else exact[8]
                require(
                    all(r[k] == expected[k] for k in ("count", "rate", "sha256", "mse", "bytes")),
                    "prior tile mismatch",
                )
        result["profile"] = {
            "sha256": digest(baseline),
            "search_fraction": [
                sum(v for k, v in r["exclusive_ms"].items() if k.startswith("quantize_tiles:")) / r["cuda_ms"]
                for r in profiles
            ],
        }

    last = 0
    stages = ["search"]
    if any(r["kind"] == "batch" or r.get("stage") == "batch" for r in records) or cfg["pinned"]:
        stages.append("batch")
    for stage in stages:
        rows = [r for r in records if r["kind"] == stage]
        (decision,) = (r for r in records if r["kind"] == "decision" and r["stage"] == stage)
        (summary,) = (r for r in records if r["kind"] == "summary" and r["stage"] == stage)
        n = summary["repeats"]
        require(n in (3, 5), "invalid repetition count")
        order = [
            (i, arm)
            for i in range(-1, n)
            for arm in (("candidate", "control") if i % 2 else ("control", "candidate"))
        ]
        require([(r["rep"], r["arm"]) for r in rows] == order, "incomplete or unbalanced pairs")
        expected = {k: exact[8][k] for k in ("sha256", "mse", "bytes")} if stage == "search" else reference
        if expected is None:
            expected = rows[0]["signature"]
        if stage == "batch":
            require(
                len(expected) == 4
                and all(set(r) == {"w1", "w2", "w3"} for r in expected)
                and all(len(bytes.fromhex(v)) == 32 for item in expected for v in item.values()),
                "missing projection",
            )
            if cfg["pinned"]:
                signature = json.dumps(expected, sort_keys=True, separators=(",", ":")).encode()
                require(
                    hashlib.sha256(signature).hexdigest()
                    == "d9abf6ed15c428e86b52b61749d01b300c333fe51d6226c8bd65307f2e043797",
                    "wrong pinned projection digests",
                )
        arms = {"control": [], "candidate": []}
        for r in rows:
            require(r["signature"] == expected, f"{stage} changed bytes")
            counts = (1, 41472) if stage == "search" else (579, 594864)
            require((r["calls"], r["tiles"]) == (counts if r["arm"] == "candidate" else (0, 0)), "dispatch")
            require(
                last < r["start_ns"] < r["end_ns"]
                and r["peak_bytes"] > 0
                and 0 < r["cuda_ms"] <= r["wall_ms"] + 2
                and abs((r["end_ns"] - r["start_ns"]) / 1e6 - r["wall_ms"]) < 20,
                "clock",
            )
            last = r["end_ns"]
            if r["rep"] >= 0:
                arms[r["arm"]].append(r)
        times = {k: [r["wall_ms"] for r in v] for k, v in arms.items()}
        for receipt, length in ((decision, 3), (summary, n)):
            med = {k: st.median(values[:length]) for k, values in times.items()}
            spread = {k: (max(v[:length]) - min(v[:length])) / med[k] for k, v in times.items()}
            delta = med["control"] / med["candidate"] - 1
            require(spread == receipt["spreads"] and delta == receipt["delta"], "reported spread or ratio")
        reasons = []
        if max(decision["spreads"].values()) > 0.005:
            reasons.append("spread")
        if abs(decision["delta"]) <= 2 * sum(decision["spreads"].values()):
            reasons.append("gap")
        require(decision["extend"] == reasons and n == (5 if reasons else 3), "escalation")
        ratios = [x / y for x, y in zip(*times.values(), strict=True)]
        require(summary["medians"] == med and summary["paired"] == [x - 1 for x in ratios], "paired times")
        result[stage] = {
            "repeats": n,
            "median_ms": med,
            "ratio": 1 + delta,
            "pair_range": [min(ratios), max(ratios)],
            "spread": spread,
            "peak_bytes": max(r["peak_bytes"] for r in rows),
        }
        if gpu:
            samples = [
                [z for z in gpu if r["start_ns"] <= z[0] <= r["end_ns"]] for r in rows if r["rep"] >= 0
            ]
            require(all(samples), "missing telemetry for timed run")
            temps = [z[1] for group in samples for z in group]
            result[stage]["temperature_c"] = [min(temps), max(temps)]
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--telemetry", type=Path)
    parser.add_argument("--sample-ms", type=int, choices=(100, 250), default=250)
    parser.add_argument("--baseline", type=Path)
    print(json.dumps(report(**vars(parser.parse_args())), indent=2, allow_nan=False))
