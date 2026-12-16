"""Verify partial-reference intervals on generated paired ASR outputs.

Run PYTHONPATH=. python benchmarks/asr_pair_bounds_check.py
Only summary data is emitted. The disagreement rate is set by construction.
Times exclude fixture creation, labeling, model calls and tokenization.
"""

from __future__ import annotations

import json
import platform
import random
import statistics
import time
import tracemalloc
from collections import defaultdict
from dataclasses import asdict, replace
from itertools import product

from myron.recipes.asr_pair_bounds import TranscriptPair, paired_error_bounds

SEED = 26053
N = 4096


def oracle(x, y):
    """Independent two-dimensional, suffix-first edit recurrence."""
    n, m = len(x), len(y)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][m] = n - i
    for j in range(m + 1):
        d[n][j] = m - j
    for i in reversed(range(n)):
        for j in reversed(range(m)):
            d[i][j] = min(
                1 + d[i + 1][j], 1 + d[i][j + 1], int(x[i] != y[j]) + d[i + 1][j + 1]
            )
    return d[0][0]


def mismatch(x, y):
    return int(x != y)


def exhaustive():
    words = [w for n in range(4) for w in product(("א", "a"), repeat=n)]
    checked = 0
    for metric in ("word_edits", "mismatch"):
        loss = oracle if metric == "word_edits" else mismatch

        for a, b in product(words, repeat=2):
            p = TranscriptPair("i", "g", a, b)
            u = paired_error_bounds([p], metric=metric).total
            actual = []
            for r in words:
                truth = loss(a, r) - loss(b, r)
                fixed = paired_error_bounds(
                    [replace(p, reference=r)], metric=metric
                ).total
                if (fixed.lower, fixed.upper) != (truth, truth):
                    raise AssertionError("labeled comparison disagrees")
                actual.append(truth)
                checked += 1
            if (u.lower, u.upper) != (min(actual), max(actual)):
                raise AssertionError("unattained endpoint")
    return checked


def panels():
    rng = random.Random(SEED)
    full = []
    vocab = ("a", "b", "c", "א", "ב", "ג", "בx", "5")
    for i in range(N):
        a = tuple(rng.choices(vocab, k=rng.randrange(22)))
        b = a
        if i % 16 < 4:
            b = a[: len(a) // 2] + ("new",) * (i % 4 + 1) + a[len(a) // 2 + 1 :]
        r = rng.choice((a, b, (), a + ("extra",), b[:-1]))
        full.append(TranscriptPair(str(i), str(i // 8), a, b, r))
    modes = {"complete": full}
    for label, k in [("none", 0), ("partial", 2), ("changes", 4)]:
        modes[label] = [
            p if i % 16 < k else replace(p, reference=None) for i, p in enumerate(full)
        ]
    return modes


def check(modes):
    out = {}
    for metric in ("word_edits", "mismatch"):
        loss = oracle if metric == "word_edits" else mismatch

        truth = defaultdict(int)
        for p in modes["complete"]:
            truth[p.group_id] += loss(p.reference, p.baseline) - loss(
                p.reference, p.trial
            )
        out[metric] = {}
        for key, pairs in modes.items():
            report = paired_error_bounds(pairs, metric=metric)
            if set(dict(report.groups)) != set(truth) or len(report.groups) != N // 8:
                raise AssertionError("changed group coverage")
            if report.total.rows != N or report.total.agreements != 3 * N // 4:
                raise AssertionError("changed row coverage")
            for g, v in report.groups:
                if v.rows != 8 or not v.lower <= truth[g] <= v.upper:
                    raise AssertionError("recording total outside bounds")
            t = report.total
            if not t.lower <= sum(truth.values()) <= t.upper:
                raise AssertionError("panel total outside bounds")
            if key in ("complete", "changes") and (t.unresolved or t.radius):
                raise AssertionError("completed bounds have nonzero width")
            out[metric][key] = dict(asdict(t), lower=t.lower, upper=t.upper)
    return out


def measure(modes):
    samples = {k: [] for k in modes}
    peaks = {}
    expected = {k: paired_error_bounds(v) for k, v in modes.items()}
    order = list(modes)
    for _ in range(2 * len(order)):
        order = order[1:] + order[:1]
        for name in order:
            start = time.perf_counter_ns()
            obs = paired_error_bounds(modes[name])
            samples[name].append(round((time.perf_counter_ns() - start) / 1e6, 4))
            if obs != expected[name]:
                raise AssertionError("timed interval changed")
    for name, rows in modes.items():
        tracemalloc.start()
        try:
            obs = paired_error_bounds(rows)
            peaks[name] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        if obs != expected[name]:
            raise AssertionError("allocation run changed")
    return {
        "samples_ms": samples,
        "median_ms": {k: round(statistics.median(v), 4) for k, v in samples.items()},
        "peak_bytes": peaks,
    }


def main():
    modes = panels()
    print(
        json.dumps(
            dict(
                data="synthetic",
                machine=platform.machine(),
                os=platform.system(),
                python=platform.python_version(),
                seed=SEED,
                rows=N,
                groups=N // 8,
                exact_completions_checked=exhaustive(),
                counts=check(modes),
                measurement="CPU word edits on prebuilt pairs. Separate Python peak allocation pass. Differences designed, no labeling time or WER.",
                **measure(modes),
            ),
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
