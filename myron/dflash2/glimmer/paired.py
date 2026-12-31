"""Paired replay differences. The resampling unit is the conversation group."""

from __future__ import annotations

import numpy as np


def _summary(rows, width, seed):
    # Counts are additive over anchors, including multiple replies from one
    # conversation. Avoid the bias of averaging per-turn means.
    groups = sorted({r["group"] for r in rows})
    lookup = {g: i for i, g in enumerate(groups)}
    metrics = [
        "prefix",
        "survival_2_5",
        "fixed_first_2_5",
        "fixed_top3_2_5",
        "fixed_hit_2_5",
    ]
    counts = np.zeros((len(groups), 3, len(metrics)))
    for row in rows:
        a, b = row["before"][width], row["after"][width]
        if a["valid"] != b["valid"] or a["anchors"] != b["anchors"]:
            raise ValueError("paired replay changed anchors")
        n, valid = a["anchors"], sum(a["valid"][1:5])
        group = counts[lookup[row["group"]]]
        group[0] += (n, 4 * n, valid, valid, valid)
        for dst, value in zip(group[1:], (a, b), strict=True):
            dst += (
                sum(value["accepted"]),
                sum(value["accepted"][1:5]),
                *(
                    sum(value[k][1:5])
                    for k in ("fixed_first", "fixed_top3", "fixed_hit")
                ),
            )
    # Reuse the same draws at every width and in every independent arm.
    # Bound temporary memory even on an evaluation with many thousands of groups.
    rng = np.random.default_rng(seed % (1 << 64))
    samples = []
    if len(groups) > 1:
        by_group = counts.reshape(len(groups), -1)
        batch = max(1, (1 << 20) // len(groups))
        for start in range(0, 10000, batch):
            weights = rng.multinomial(
                len(groups),
                np.full(len(groups), 1 / len(groups)),
                size=min(batch, 10000 - start),
            )
            totals = (weights @ by_group).reshape(len(weights), 3, -1)
            samples.append(
                np.divide(
                    totals[:, 2] - totals[:, 1],
                    totals[:, 0],
                    out=np.full_like(totals[:, 0], np.nan),
                    where=totals[:, 0] > 0,
                )
            )
    totals = counts.sum(0)
    report = {"groups": len(groups), "turns": len(rows), "anchors": int(totals[0, 0])}
    draws = np.concatenate(samples) if samples else None
    for i, name in enumerate(metrics):
        n, a, b = totals[:, i]
        ci = None
        if draws is not None and np.count_nonzero(counts[:, 0, i]) >= 2:
            ci = np.nanquantile(draws[:, i], [0.025, 0.975]).tolist()
        report[name] = (
            {
                "before": float(a / n),
                "after": float(b / n),
                "delta": float((b - a) / n),
                "ci95": ci,
            }
            if n
            else None
        )
    return report


def paired_summary(rows, *, seed):
    """95% descriptive intervals over 10,000 paired cluster replicates.

    Survival uses all anchors. Fixed ranks use positions with a known label.
    Empty strata and one-group intervals have no uncertainty estimate.
    """
    strata = {
        "all": rows,
        "short": [r for r in rows if r["prompt"] < 32768],
        "long": [r for r in rows if r["prompt"] >= 32768],
        "long_followup": [r for r in rows if r["prompt"] >= 32768 and r["turn"] > 0],
    }
    return {
        k: {w: _summary(subset, w, seed) for w in subset[0]["before"]}
        for k, subset in strata.items()
        if subset
    }
