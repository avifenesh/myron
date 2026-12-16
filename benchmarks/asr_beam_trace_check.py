"""Compare a single-slot audit with full path reconstruction on CPU.

Run PYTHONPATH=. python benchmarks/asr_beam_trace_check.py
Both methods use the same prebuilt immutable synthetic traces. No decoder,
data preparation, device transfers or trace collection in the measurement.
"""

from __future__ import annotations

import json
import platform
import random
import statistics
import time
import tracemalloc
from collections import Counter

from myron.recipes.asr_beam_trace import BeamStep, PrefixResult, trace_reference

SEED = 71356
EOT = 0
WIDTH = 5
STEPS = 190


def fixture(rng):
    """Shuffle slots throughout. An ended anchor is displaced near the end."""
    steps = []
    before = [()]
    for t in range(STEPS):
        rows = []
        retained = []
        for p, seq in enumerate(before):
            if seq and seq[-1] == EOT:
                row = (EOT,)
            else:
                ids = rng.sample(range(1, 50000), WIDTH)
                if t == 0 or (t == STEPS - 1 and p == 0):
                    ids[0] = EOT
                row = tuple(ids)
            rows.append(row)
            if t == 0:
                retained.extend((p, i) for i in range(WIDTH))
            elif t == STEPS - 2:
                if row != (EOT,):
                    retained.append((p, 1))
                    if len(retained) == 1:
                        retained.append((p, 2))
            else:
                retained.append(
                    (p, rng.randrange(len(row)) if t != STEPS - 1 or p else 0)
                )
        if t == STEPS // 2:
            i = next(p for p, row in enumerate(rows) if len(row) > 1)
            missing = before[i] + (50001, EOT)
            j = next(j for j in range(WIDTH) if (i, j) not in retained)
            pruned = before[i] + (rows[i][j], EOT)
        rng.shuffle(retained)
        steps.append(BeamStep(tuple(rows), tuple(retained)))
        before = [before[p] + (rows[p][j],) for p, j in retained]

    survivor = next(s for s in before if s[-1] == EOT)
    live = next(s for s in before if s[-1] != EOT)
    frozen = tuple(steps)
    return [(frozen, g) for g in (missing, pruned, (EOT,), live + (EOT,), survivor)]


def reconstruct(steps, target):
    """Replay all retained sequences and inspect proposals at the first miss."""
    paths = [()]
    loss = None
    expected = ()
    for t, s in enumerate(steps):
        after = [paths[p] + (s.shortlists[p][j],) for p, j in s.retained]
        expected = expected + (target[t] if t < len(target) else EOT,)
        if loss is None and expected not in after:
            if t >= len(target):
                loss = PrefixResult("post_eot", len(target), t, None)
            else:
                offered = any(
                    path + (token,) == expected
                    for path, row in zip(paths, s.shortlists, strict=True)
                    for token in row
                )
                state = "pruned" if offered else "not_shortlisted"
                loss = PrefixResult(state, t, t, None)
        paths = after
    if loss is not None:
        return loss
    state = "survived" if len(target) <= len(steps) else "horizon"
    return PrefixResult(
        state,
        len(target) if state == "survived" else len(steps),
        None,
        paths.index(expected),
    )


def audit(steps, target):
    return trace_reference(steps, target, eot=EOT)


def main():
    rng = random.Random(SEED)
    cases = [pair for _ in range(10) for pair in fixture(rng)]

    def run(fn):
        return [fn(s, g) for s, g in cases]

    expected = run(reconstruct)
    counts = Counter(x.outcome for x in expected)
    if run(audit) != expected or counts != dict.fromkeys(
        ["not_shortlisted", "pruned", "post_eot", "horizon", "survived"], 10
    ):
        raise AssertionError("incomplete outcome coverage or audit disagreement")
    methods = [reconstruct, audit]
    samples = {fn.__name__: [] for fn in methods}
    peaks = {}
    for _ in range(8):
        methods.reverse()
        for fn in methods:
            start = time.perf_counter_ns()
            output = run(fn)
            samples[fn.__name__].append(
                round((time.perf_counter_ns() - start) / 1e6, 4)
            )
            if output != expected:
                raise AssertionError("timed result changed")
    for fn in methods:
        tracemalloc.start()
        try:
            output = run(fn)
            peaks[fn.__name__] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        if output != expected:
            raise AssertionError("allocation probe disagrees")
    print(
        json.dumps(
            {
                "data": "synthetic",
                "machine": platform.machine(),
                "os": platform.system(),
                "python": platform.python_version(),
                "seed": SEED,
                "beam_width": WIDTH,
                "steps": STEPS,
                "cases": len(cases),
                "outcomes": counts,
                "disagreements": 0,
                "measurement": "All cases on CPU, prebuilt steps excluded, Python peak traced separately",
                "samples_ms": samples,
                "median_ms": {
                    k: round(statistics.median(v), 4) for k, v in samples.items()
                },
                "peak_bytes": peaks,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
