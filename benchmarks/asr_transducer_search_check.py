"""Paired CPU candidate search checks. No model weights or speech required."""

import hashlib
import json
import math
import platform
import statistics
import time
import tracemalloc

import numpy as np

from myron.asr_transducer_search import (
    TransducerBeam,
    TransducerHypothesis,
    asr_transducer_beam_search,
)


def _cut(scores, width):
    ordered = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    return dict(ordered[:width]), float(
        np.logaddexp.reduce([x[1] for x in ordered[width:]], initial=-math.inf)
    )


def _sort(x, parents, width):
    """Fully sort the flattened matrix, resolving boundary ties by tokens."""
    flat = x.reshape(-1)
    order = np.argsort(-flat, kind="quicksort")
    picked = order[:width]
    if width < len(order) and flat[order[width]] == flat[order[width - 1]]:
        picked = np.flatnonzero(flat >= flat[order[width]])

    def item(i):
        r, y = divmod(int(i), x.shape[1])
        return parents[r] + (y,), float(flat[i]), i

    values = sorted(
        (item(i) for i in picked if np.isfinite(flat[i])), key=lambda v: (-v[1], v[0])
    )[:width]
    for _, _, j in values:
        flat[j] = -np.inf
    peak = float(flat.max())
    dropped = (
        peak if peak == -math.inf else peak + math.log(float(np.exp(flat - peak).sum()))
    )
    return {p: s for p, s, _ in values}, dropped


def _reference(fn, n, k, width, blank, scalar):
    prev = {(): 0.0}
    counts = rows = merges = 0
    dropped = -math.inf
    for t in range(n):
        arrivals = {}
        for step in range(k):
            if not prev:
                break
            parents = tuple(prev)
            counts += 1
            rows += len(parents)
            x = fn(t, parents).astype(np.float64)
            x -= x.max(axis=1, keepdims=True)
            x -= np.log(np.exp(x).sum(axis=1, keepdims=True))
            x += np.array(list(prev.values()))[:, None]

            def add(key, val, dest=arrivals):
                nonlocal merges
                if key in dest:
                    val = float(np.logaddexp(val, dest[key]))
                    merges += 1
                dest[key] = val

            if scalar:
                work = {}
                for i, p in enumerate(parents):
                    for y, z in enumerate(x[i].tolist()):
                        if z == -math.inf:
                            continue
                        if y == blank:
                            add(p, z)
                        elif step + 1 == k:
                            add(p + (y,), z)
                        else:
                            work[p + (y,)] = z
                prev, lost = _cut(work, width)
            else:
                for i, p in enumerate(parents):
                    if np.isfinite(x[i, blank]):
                        add(p, float(x[i, blank]))
                x[:, blank] = -math.inf
                if step + 1 == k:
                    for p in list(arrivals):
                        if p and p[:-1] in prev:
                            row = parents.index(p[:-1])
                            if x[row, p[-1]] != -math.inf:
                                add(p, float(x[row, p[-1]]))
                                x[row, p[-1]] = -math.inf
                prev, lost = _sort(x, parents, width)
                if step + 1 == k:
                    arrivals.update(prev)
            dropped = float(np.logaddexp(dropped, lost))
        prev, lost = _cut(arrivals, width)
        dropped = float(np.logaddexp(dropped, lost))
    return TransducerBeam(
        tuple(TransducerHypothesis(p, v) for p, v in prev.items()),
        dropped,
        counts,
        rows,
        merges,
    )


def _diff(a, b):
    assert (a.joint_rows, a.calls, a.merges) == (b.joint_rows, b.calls, b.merges)
    gaps = []

    def check(x, y):
        gaps.append(0.0 if x == y else abs(x - y))

    check(a.omitted_logprob, b.omitted_logprob)
    for x, y in zip(a.hypotheses, b.hypotheses, strict=True):
        assert x.tokens == y.tokens
        check(x.pruned_logprob, y.pruned_logprob)
    assert max(gaps) < 2e-8
    return max(gaps)


def _fixture(vocab, blank, tied):
    if tied:
        a = np.array(
            [[0.0, 0.0, -np.inf, -np.inf], [-np.inf, -np.inf, 0.0, 0.0]],
            dtype=np.float32,
        )
        return lambda t, ps: a[[t] * len(ps)]
    rng = np.random.default_rng(161226)
    table = rng.integers(-(2**22), 2**22, size=(97, vocab), dtype=np.int32).astype(
        np.float32
    ) / np.float32(2**20)
    table[:, blank] += np.float32(10.0 if vocab > 1024 else 2.0)

    def logits(t, ps):
        keys = [(t * 7 + len(p) * 11 + sum(p[-4:]) * 5) % len(table) for p in ps]
        return table[keys]

    return logits


def _run(n, v, b, k, w, tied=False, scalar=True):
    fn = _fixture(v, b, tied)
    methods = {
        "beam": lambda: asr_transducer_beam_search(
            n, fn, blank_id=b, beam_size=w, max_symbols_per_frame=k
        ),
        "sort": lambda: _reference(fn, n, k, w, b, False),
    }
    if scalar:
        methods["all_children"] = lambda: _reference(fn, n, k, w, b, True)
    warm = {name: f() for name, f in methods.items()}
    y = warm["beam"]
    worst = max(_diff(y, ref) for ref in warm.values())
    mass = math.exp(y.omitted_logprob) + math.fsum(
        math.exp(h.pruned_logprob) for h in y.hypotheses
    )
    assert abs(mass - 1) < 2e-10
    if tied:
        assert tuple(h.tokens for h in y.hypotheses) == ((0, 2), (0, 3))
    times = {name: [] for name in methods}
    for i in range(4):
        for name in list(methods)[:: 1 if i % 2 == 0 else -1]:
            start = time.perf_counter_ns()
            check = methods[name]()
            dt = time.perf_counter_ns() - start
            assert check == warm[name]
            times[name].append(dt * 1e-6)
    traced = {}
    for name, f in methods.items():
        tracemalloc.start()
        try:
            again = f()
            traced[name] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert again == warm[name]
    med = {name: statistics.median(series) for name, series in times.items()}
    return {
        "frames": n,
        "vocabulary": v,
        "blank": b,
        "width": w,
        "cap": k,
        "tied": tied,
        "token_sha256": hashlib.sha256(
            json.dumps([q.tokens for q in y.hypotheses]).encode()
        ).hexdigest(),
        "scores": [q.pruned_logprob for q in y.hypotheses],
        "omitted_logprob": y.omitted_logprob,
        "joint_rows": y.joint_rows,
        "calls": y.calls,
        "merges": y.merges,
        "worst_abs": worst,
        "mass_error": abs(1.0 - mass),
        "median_ms": med,
        "elapsed_ms": times,
        "traced_peak_bytes": traced,
    }


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable verification")
    cases = [
        _run(2, 4, 1, 1, 2, tied=True),
        _run(5, 29, 0, 3, 3),
        _run(2, 13088, 13087, 1, 2),
        _run(20, 13088, 13087, 10, 4, scalar=False),
    ]
    report = {
        "device": "cpu",
        "hardware": platform.machine(),
        "numpy": np.__version__,
        "cases": cases,
    }
    print(json.dumps(report, sort_keys=True, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
