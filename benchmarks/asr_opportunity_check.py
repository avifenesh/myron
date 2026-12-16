"""Integer list feasibility and recording support on generated CPU inputs.

PYTHONPATH=. python benchmarks/asr_opportunity_check.py

Both paths consume the same prevalidated, immutable rows. Timings exclude
data generation, speech models and scoring. Counts are reference bounds.
No model-score or word-error guarantee follows from this benchmark.
"""

from __future__ import annotations

import json
import platform
import random
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import asdict

from myron.recipes.asr_opportunity import OpportunityRow, summarize_opportunities

SEED = 70419


def generate():
    rng = random.Random(SEED)
    for i in range(4096):
        k = rng.randint(1, 12)
        primary = tuple(rng.randrange(9) for _ in range(k))
        target = tuple(rng.randrange(3) for _ in range(k))
        masks = {
            "all": (True,) * k,
            "even": tuple(j % 2 == 0 for j in range(k)),
            "subset": (True,) + tuple(rng.getrandbits(1) != 0 for _ in range(k - 1)),
        }
        yield OpportunityRow(str(i), str(i // 4), primary, target, masks)


def reference(rows):
    """A separate, view-by-view scan using explicit sets of winners."""
    result = {}
    if len({r.key for r in rows}) != len(rows) or not rows:
        raise ValueError("expected distinct rows")
    views = rows[0].masks.keys()
    if any(row.masks.keys() != views for row in rows):
        raise ValueError("inconsistent views")
    for name in views:
        totals = Counter()
        counts = Counter()
        groups = defaultdict(set)
        for row in rows:
            primary, secondary = row.edits, row.target_edits
            keep = [j for j, bit in enumerate(row.masks[name]) if bit]
            cost = min(primary[j] for j in keep)
            winners = {j for j in keep if primary[j] == cost}
            changes = {j for j in keep if bool(secondary[j]) != bool(secondary[0])}
            totals["eligible_paths"] += len(keep)
            totals["first_edits"] += primary[0]
            totals["min_edits"] += cost
            totals["first_target_edits"] += secondary[0]
            totals["min_target_edits"] += min(secondary[j] for j in keep)
            direction = "repairs" if secondary[0] else "risks"
            flags = {
                "population": True,
                "first_exact": secondary[0] == 0,
                "target_contrast": len({secondary[j] for j in keep}) > 1,
                (direction, "available"): bool(changes),
                (direction, "better"): any(primary[j] < primary[0] for j in changes),
                (direction, "forced"): winners <= changes,
                (direction, "tied"): bool(winners & changes and winners - changes),
            }
            for event, matches in flags.items():
                if matches:
                    counts[event] += 1
                    groups[event].add(row.group)

        def support(key, counts=counts, groups=groups):
            return {"rows": counts[key], "groups": len(groups[key])}

        info = dict(totals)
        for key in ("population", "first_exact", "target_contrast"):
            info[key] = support(key)
        for direction in ("repairs", "risks"):
            info[direction] = {
                key: support((direction, key))
                for key in ("available", "better", "forced", "tied")
            }
        result[name] = info
    return result


def measure():
    rows = tuple(generate())
    expected = reference(rows)

    def actual(rows):
        return {k: asdict(v) for k, v in summarize_opportunities(rows).items()}

    if actual(rows) != expected:
        raise AssertionError("summary differs from reference")
    methods = {"reference": reference, "summary": actual}
    samples = {key: [] for key in methods}
    for i in range(8):
        for key in reversed(methods) if i % 2 else methods:
            start = time.perf_counter_ns()
            value = methods[key](rows)
            elapsed = time.perf_counter_ns() - start
            if value != expected:
                raise AssertionError("measurement changed counts")
            samples[key].append(round(elapsed / 1e6, 5))
    return {
        "scope": "Synthetic CPU integer list feasibility and distinct group support. No model or WER guarantee.",
        "method": "Single thread, prevalidated costs, one warmup per method, alternating timed order. Includes result conversion.",
        "seed": SEED,
        "rows": len(rows),
        "max_width": max(len(r.edits) for r in rows),
        "environment": {
            "python": platform.python_version(),
            "system": platform.system(),
            "machine": platform.machine(),
        },
        "samples_ms": samples,
        "median_ms": {k: statistics.median(v) for k, v in samples.items()},
        "counts": expected,
    }


if __name__ == "__main__":
    print(json.dumps(measure(), sort_keys=True, indent=2))
