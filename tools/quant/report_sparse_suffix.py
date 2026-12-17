"""Replay packed Qwen4 sparse suffix observations, including the fixed-width intervention."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from check_w8_states import require, unique
from report_qwen4_decode import ROOT, sha, valid


PARENT = "c54e0491a3618aa094f921acc600e8150c00e9ae86abd1631d181bc6f2b0c331"
ARCHIVE = "b5cc6015997245d5906ee62c098ef51b26cd43c63299717424719fecdb99dec5"
ORIGINAL_MODULE = "337e5d4bd51c9afeaef3766bb2cd37b575b24fc119ecbbe988ef0b5fb2bdf253"
PREFIXES = (1001, 2017, 4089, 8163, 1019, 2047, 4096, 8190)
ROWS = (
    "5052ee57c10b4104a8622069a29b1f8221299342d81004a93c6e84959c64f6dd",
    "cb159799f02bdad41e149afa4d6fe4bc487a92e03c7eaa4b171cd8ed6b29af88",
    "fde53c8cc30caabb5258a1d3c9e991dcf72758d4f5463dfbbfdde451cc398d84",
    "ee484d1111579dd252d31f482bf68b704b0a76d3df7bdd09b19cba0f906ee5dd",
    "21cf23bf53e4e1a1c838c91916adec244cb5cd3233c10faf6c870e65de71b2fd",
    "31137737b685c770b90c86138e527ebf9ed7f979532c1d547358b79a29619e9f",
    "c23cee15151fad5f374cab7d622d97fde51848954ddfca59fad6ba20815f74e8",
    "5165a97d6e53db36606de1a75c4617c595cd097af676c4424ffad85caeb91d4a",
)
ARMS = ("serial", "batched", "fixed_width")


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def check_trace(trace):
    require(set(trace) == {"logits", "cache", "continuation", "ordered", "visible"}
            and valid(trace["logits"]) and valid(trace["continuation"])
            and trace["logits"] != trace["continuation"], "vocabulary identity")
    require(len(trace["cache"]) == len(trace["ordered"]) == 40 and len(trace["visible"]) == 10
            and all(map(valid, trace["visible"] + trace["ordered"])), "incomplete layer observations")
    for l, slots in enumerate(trace["cache"]):
        require(len(slots) == (4 if l == 1 or l % 4 == 3 else 2) and all(map(valid, slots)), "cache coverage")


def delta(row, arm):
    control, trial = row["serial"], row[arm]
    # Only the attention reduction changes. The first three recurrent
    # layers and the first attention's projected keys precede that change.
    require(control["cache"][:4] == trial["cache"][:4] and control["ordered"][:3] == trial["ordered"][:3]
            and control["visible"][0] == trial["visible"][0], "different input to first attention")
    diff = row[arm + "_delta"]
    routes, sets = diff["changed_routes"], diff["changed_sets"]
    require(len(routes) == len(sets) == 40, "missing route counts")
    for l, (n, changed) in enumerate(zip(routes, sets, strict=True)):
        require(type(n) is type(changed) is int and 0 <= changed <= n <= 64 and
                (n == 0) == (control["ordered"][l] == trial["ordered"][l]), "ordered IDs or sets")
    rows, top = diff["changed_rows"], diff["changed_top1"]
    require(all(type(x) is int and 0 <= x < 64 for x in rows + top)
            and rows == sorted(set(rows)) and top == sorted(set(top)) and set(top) <= set(rows),
            "invalid affected positions")
    values = diff["changed_values"]
    require(type(values) is int and len(rows) <= values <= len(rows) * 248320 and
            (values == 0) == (control["logits"] == trial["logits"]), "logit count contradicts hash")
    cache = sum(x != y for a, b in zip(control["cache"], trial["cache"], strict=True)
                for x, y in zip(a, b, strict=True))
    masks = sum(x != y for x, y in zip(control["visible"], trial["visible"], strict=True))
    require(cache or control["continuation"] == trial["continuation"], "same state, different follow-up")
    return dict(changed_values=values, changed_rows=len(rows), first_row=rows[0] if rows else None,
                changed_top1=len(top), changed_routes=sum(routes), changed_sets=sum(sets),
                changed_cache_arrays=cache, changed_mask_layers=masks,
                changed_followup=control["continuation"] != trial["continuation"])


def causal_digest(prefix):
    """Independent reference for queries whose entire prefix fits."""
    width = prefix + 64
    bits = 0
    for n in range(prefix + 1, width + 1):
        bits = (bits << width) | (((1 << n) - 1) << (width - n))
    return sha256(bits.to_bytes(width * 8, "big")).hexdigest()


def timing(row):
    events, control = row["timings"], row["serial"]
    order = [(i, arm) for i in range(-1, 5) for arm in (reversed(ARMS[:2]) if i % 2 else ARMS[:2])]
    h = sha256(json.dumps(control["cache"], separators=(",", ":")).encode()).hexdigest()
    times = {arm: [] for arm in ARMS[:2]}
    require(len(order) == len(events), "incomplete timing")
    for (rep, arm, ns, logits, cache), pair in zip(events, order, strict=True):
        require((rep, arm) == pair and type(ns) is int and ns > 0 and logits == control["logits"] and cache == h,
                "invalid timer, arm order or output")
        if rep >= 0:
            times[arm].append(ns)
    ratios = [s / b for s, b in zip(times["serial"], times["batched"], strict=True)]
    return dict(prefix=row["prefix"], median_ms={k: median(v) / 1e6 for k, v in times.items()},
                serial_over_batched=median(times["serial"]) / median(times["batched"]),
                paired_range=[min(ratios), max(ratios)], batched_wins=sum(r > 1 for r in ratios))


def validate(run, parent, *, archived=True):
    pins = parent["identity"]
    inputs = dict(split="test", source_sha256=pins["inputs"]["source_sha256"],
                  offsets=[0, 41276, 82553, 123829, 165106, 206382, 247659, 288936],
                  tokens_sha256="3735735b4ded1c8a96e167919bbc82302a8909feb94b2e9bddbf19c1335945be")
    require(run["identity"] == dict(parent=PARENT, model=pins["source_sha256"], device=pins["device"],
            mlx=pins["mlx"], text_bytes=pins["text_bytes"], inputs=inputs, prefixes=list(PREFIXES),
            suffix=64, prefill_chunk=512, vocab=248320, arms=list(ARMS),
            script=sha(ROOT / "tools/quant/check_sparse_suffix.py"),
            module=ORIGINAL_MODULE if archived else sha(ROOT / "myron/quant/mlx_decode.py")),
            "unexpected execution or input identity")
    rows = run["windows"]
    require(len(rows) == 8 and len({r["base"] for r in rows}) == len({r["serial"]["logits"] for r in rows}) == 8
            and type(run["peak_bytes"]) is int and run["peak_bytes"] >= pins["text_bytes"], "partial or repeated run")
    fixed = []
    for i, row in enumerate(rows):
        require((row["index"], row["prefix"], row["tokens"]) == (i, PREFIXES[i], ROWS[i])
                and valid(row["base"]) and ("timings" in row) == (i == 3), "different window")
        for arm in ARMS:
            check_trace(row[arm])
            if PREFIXES[i] + 64 <= 2048:
                require(row[arm]["visible"] == [causal_digest(PREFIXES[i])] * 10, "incorrect causal prefix")
        require(row["batched"] == row["serial"], "batched output, routes, visibility or cache changed")
        delta(row, "batched")
        fixed.append(dict(prefix=PREFIXES[i], **delta(row, "fixed_width")))
    return dict(windows=8, positions=512, logits=512 * 248320, followup_logits=8 * 248320,
                ordered_routes=512 * 40, visibility_rows=512 * 10, cache_arrays=8 * 102,
                peak_bytes=run["peak_bytes"], timing=timing(rows[3]), fixed_width=fixed)


def check_run(folder, run, recorded):
    require(read(folder / "progress.json") == {k: run[k] for k in ("identity", "windows")}
            and read(folder / "timing.json") == run["windows"][3]["timings"]
            and all(read(folder / f"window-{i}.json") == r for i, r in enumerate(run["windows"])),
            "inconsistent journals")
    for row, control in zip(run["windows"], recorded["windows"], strict=True):
        require({k: v for k, v in row.items() if k != "timings"} ==
                {k: v for k, v in control.items() if k != "timings"}, "different numerical evidence")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--run", type=Path, help="verify local timing and per-window journals as well")
    args = p.parse_args()
    source = args.results / "qwen4-oq4e-decode.json"
    archive = args.results / "qwen4-oq4e-sparse.json"
    path = args.run / "results.json" if args.run else archive
    require(sha(source) == PARENT and sha(archive) == ARCHIVE, "different archived input")
    run = read(path)
    report = validate(run, read(source), archived=sha(path) == ARCHIVE)
    if args.run:
        check_run(args.run, run, read(archive))
    print(json.dumps(dict(receipt_sha256=sha(path), **report), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
