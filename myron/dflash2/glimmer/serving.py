"""Attribute elapsed time on matched multi-turn oMLX MTP sessions."""

from __future__ import annotations

import hashlib
import json
import math
import re
from statistics import median

_HASHES = ("input_sha", "request_sha", "output_sha")
_WORK = (*_HASHES, "prompt_tokens", "decoded", "restore")
_CLOCKS = ("first", "decode", "wall")


def _check(row, turn):
    where = f"turn {turn}"
    if not isinstance(row, dict) or any(
        type(row.get(k)) is not int
        for k in (
            "turn",
            "prompt_tokens",
            "decoded",
            "restore",
            "pressure",
            "cycles",
            "log_tokens",
        )
    ):
        raise ValueError(f"{where}: missing or invalid MTP counters")
    if row["turn"] != turn or row.get("finish") != "stop" or row["pressure"]:
        raise ValueError(f"{where}: incomplete, out of order or under pressure")
    for name in _HASHES:
        value = row.get(name)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError(f"{where}: invalid {name}")
    # Client counts completion tokens after the first. The MTP log counts
    # both the first token and the stop token.
    if not (
        row["prompt_tokens"] > 0
        and 0 <= row["restore"] <= row["prompt_tokens"]
        and row["decoded"] > 0
        and row["log_tokens"] == row["decoded"] + 2
        and 0 < row["cycles"] <= row["log_tokens"]
    ):
        raise ValueError(f"{where}: invalid prefix, token or cycle count")
    for k in _CLOCKS:
        v = row.get(k)
        if type(v) not in (int, float) or v < 0 or not math.isfinite(v):
            raise ValueError(f"{where}: invalid {k}")
    if not row["decode"] or not math.isclose(row["first"] + row["decode"], row["wall"]):
        raise ValueError(f"{where}: inconsistent times")


def _measure(path, n, seen):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    if len(rows) != n:
        raise ValueError(f"expected a turn count of {n}, found {len(rows)}")
    for turn, row in enumerate(rows, 1):
        _check(row, turn)
    work = tuple(tuple(r[k] for k in _WORK) for r in rows)
    for request, row in zip(work, rows, strict=True):
        evidence = (request, row["first"], row["decode"], row["cycles"])
        if evidence in seen:
            raise ValueError(f"reused measurements at turn {row['turn']}")
        seen.add(evidence)

    def total(k, start=0):
        return sum(row[k] for row in rows[start:])

    return work, {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "decoded": total("decoded"),
        "cycles": total("cycles"),
        "decode_s": total("decode"),
        "first_s": total("first"),
        "wall_s": total("wall"),
        "tps": total("decoded") / total("decode"),
        "follow_tps": total("decoded", 1) / total("decode", 1) if n > 1 else None,
    }


def _difference(a, b):
    # Price the candidate's cycle count at the stock session's average cost.
    # Together these terms explain the paired wall change, even if fewer
    # cycles do not improve the total elapsed time.
    counterfactual = b["cycles"] * (a["decode_s"] / a["cycles"])
    return {
        "cycles": counterfactual - a["decode_s"],
        "per_cycle": b["decode_s"] - counterfactual,
        "wait": b["first_s"] - a["first_s"],
        "wall": b["wall_s"] - a["wall_s"],
    }


def compare_sessions(pairs, turns):
    """One task at a time. Keep variable outputs and instrumented runs out."""
    if turns < 1 or not pairs:
        raise ValueError("expected at least one pair and one turn")
    reference = None
    seen = set()
    trials = []
    for stock, candidate in pairs:
        x, a = _measure(stock, turns, seen)
        y, b = _measure(candidate, turns, seen)
        for i, (left, right) in enumerate(zip(x, y, strict=True), 1):
            for field, lval, rval in zip(_WORK, left, right, strict=True):
                if lval != rval:
                    raise ValueError(f"turn {i}: {field} mismatch")
        if reference is not None and reference != x:
            raise ValueError("repeat changed work")
        reference = x
        trials.append({"stock": a, "candidate": b, "delta_s": _difference(a, b)})
    medians = {
        arm: {
            k: median(t[arm][k] for t in trials)
            for k in ("tps", "follow_tps", "wall_s", "cycles")
            if trials[0][arm][k] is not None
        }
        for arm in ("stock", "candidate")
    }
    return {
        "paired_turns": len(trials) * turns,
        "decode_wins": sum(t["candidate"]["tps"] > t["stock"]["tps"] for t in trials),
        "wall_wins": sum(
            t["candidate"]["wall_s"] < t["stock"]["wall_s"] for t in trials
        ),
        "median": medians,
        "wall_delta_s": {
            "difference_of_medians": medians["candidate"]["wall_s"]
            - medians["stock"]["wall_s"],
            "median_of_differences": median(t["delta_s"]["wall"] for t in trials),
        },
        "trials": trials,
    }
