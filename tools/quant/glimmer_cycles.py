"""Summarize oMLX's MTP completion lines alongside end-to-end Glimmer timings.

Each row in a multi-request verify sees the same cycle. Count the emitted
drafts, bonuses and corrections separately from the nominal yield. A final
cycle can end before the bonus or correction reaches the client.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from out_file import out_file, save

MTP = re.compile(
    r"MTP\[(\d+)\] finish=([^ ]+) tokens=(\d+) cycles=(\d+) tok/cycle=[^ ]+ "
    r"accept=(\d+)/(\d+)"
)
EMITS = re.compile(r"emits\[init=(\d+),draft=(\d+),bonus=(\d+),verify=(\d+)\]")
DEPTH = re.compile(r"d(\d+)=(\d+)/(\d+)")
RESTORE = re.compile(r"cached=(\d+) suffix=(\d+) blocks=(\d+).*?reconstruct=([0-9.]+)ms")
PREFETCH = re.compile(r"SSD prefetch for .*? done: (\d+)/(\d+) blocks, ([0-9.]+) GB in ([0-9.]+)s")


def summarize(lines):
    stages = []
    restores = []
    prefetches = []
    for line in lines:
        if any(text in line for text in (" - ERROR - ", "GPU Timeout", "Aborted", "Traceback")):
            raise ValueError("Server error or abort in log")
        hit = PREFETCH.search(line)
        if hit:
            read, expected, gib, seconds = hit.groups()
            prefetches.append({"blocks": int(read), "planned": int(expected), "gib": float(gib), "elapsed_s": float(seconds)})
        hit = RESTORE.search(line)
        if hit:
            cached, suffix, blocks, ms = hit.groups()
            restores.append({"cached": int(cached), "suffix": int(suffix), "blocks": int(blocks), "ms": float(ms)})
        match = MTP.search(line)
        if match:
            uid, reason, tokens, cycles, accepted, proposed = match.groups()
            emits = EMITS.search(line)
            if not emits:
                raise ValueError("Incomplete MTP summary: missing emits")
            init, draft, bonus, verify = map(int, emits.groups())
            if init + draft + bonus + verify != int(tokens):
                raise ValueError("MTP emitted tokens do not match the total")
            stages.append({
                "uid": int(uid), "reason": reason, "tokens": int(tokens), "cycles": int(cycles),
                "accepted": int(accepted), "proposed": int(proposed),
                "emits": {"init": init, "draft": draft, "bonus": bonus, "verify": verify},
                "depth": {int(d): [int(n), int(total)] for d, n, total in DEPTH.findall(line)},
            })
    cycles = sum(row["cycles"] for row in stages)
    if not cycles:
        raise ValueError("No speculative cycles found")
    accepted = sum(row["accepted"] for row in stages)
    emitted = sum(row["tokens"] - row["emits"]["init"] for row in stages)
    return {
        "row_cycles": cycles, "tokens_per_row_cycle_excluding_init": emitted / cycles,
        "nominal_tokens_per_row_cycle": 1 + accepted / cycles,
        "stages": stages, "restores": restores, "prefetches": prefetches,
    }


def stage_medians(lines):
    """Group instrumented cycles by the actual forward dimensions."""
    cases = defaultdict(list)
    for line in lines:
        row = json.loads(line)
        if len(row["forwards"]) != 1 or row["forwards"][0][0] != row["batch"]:
            continue
        if any(name not in row for name in ("target_ms", "draft_ms", "sampling_ms")):
            continue
        row["other_ms"] = row["total_ms"] - row["target_ms"] - row["draft_ms"] - row["sampling_ms"]
        cases[tuple(row["forwards"][0])].append(row)
    if not cases:
        raise ValueError("No complete sampled cycles")
    return [
        {"batch": batch, "width": width, "cycles": len(rows),
         **{key: round(median(row[key] for row in rows), 3)
            for key in ("total_ms", "target_ms", "draft_ms", "sampling_ms", "other_ms")}}
        for (batch, width), rows in sorted(cases.items())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--stages", action="store_true", help="Summarize a glimmer_stage_profile.py trace instead")
    parser.add_argument("--out", type=out_file, required=True)
    args = parser.parse_args()
    with args.log.open() as stream:
        result = stage_medians(stream) if args.stages else summarize(stream)
    save(result, args.out)
    if not args.stages:
        print(f"{result['row_cycles']} row cycles, {result['tokens_per_row_cycle_excluding_init']:.3f} tokens per cycle")


if __name__ == "__main__":
    main()
