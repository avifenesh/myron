"""Measure NumPy transcript scores against scalar forward sums on artificial transitions."""

from __future__ import annotations

import json
import math
import platform
import statistics
import time
import tracemalloc

import numpy as np

from myron.asr_transducer_scores import asr_transducer_logprob

ORDER = ("scalar", "numpy", "numpy", "scalar", "numpy", "scalar", "scalar", "numpy")


def logadd(a, b):
    if a < b:
        a, b = b, a
    return a if b == -math.inf else a + math.log1p(math.exp(b - a))


def scalar(blanks, labels, cap):
    n = len(labels[0])
    incoming = [0.0] + [-math.inf] * n
    for b, y in zip(blanks, labels, strict=True):
        if cap is None:
            for j, p in enumerate(y):
                incoming[j + 1] = logadd(incoming[j + 1], incoming[j] + p)
            incoming = [a + p for a, p in zip(incoming, b, strict=True)]
            continue
        # Group paths by the prefix length on arrival at this frame.
        out = [-math.inf] * (n + 1)
        for u, weight in enumerate(incoming):
            out[u] = logadd(out[u], weight + b[u])
            for v in range(u + 1, min(u + cap, n) + 1):
                weight += y[v - 1]
                end = weight if v == u + cap else weight + b[v]
                out[v] = logadd(out[v], end)
        incoming = out
    return incoming[n]


def controls():
    b = np.log([[0.2, 0.8], [0.7, 0.4]])
    y = np.log([[0.5], [0.2]])
    paths = {}
    for name, cap, p in (
        ("ordinary", None, 0.5 * 0.8 * 0.4 + 0.2 * 0.2 * 0.4),
        ("forced", 1, 0.5 * 0.4 + 0.2 * 0.2),
    ):
        value = asr_transducer_logprob(b, y, max_symbols_per_frame=cap)
        assert abs(math.log(p) - value) < 2e-12
        paths[name] = value
    b = np.log([[0.25, 0.1]])
    y = np.log([[0.75]])
    assert (
        asr_transducer_logprob(b, y)
        < math.log(0.25)
        < asr_transducer_logprob(b, y, max_symbols_per_frame=1)
    )
    return paths


def measure(b, y, cap):
    blank = b.tolist()
    label = y.tolist()

    def interpreted():
        return scalar(blank, label, cap)

    def vectorized():
        return asr_transducer_logprob(b, y, max_symbols_per_frame=cap)

    methods = {"scalar": interpreted, "numpy": vectorized}
    initial = {k: f() for k, f in methods.items()}
    error = abs(initial["numpy"] - initial["scalar"])
    assert error < 2e-8
    samples = {k: [] for k in methods}
    for name in ORDER:
        start = time.perf_counter_ns()
        value = methods[name]()
        elapsed = (time.perf_counter_ns() - start) * 1e-6
        assert elapsed > 0 and value == initial[name]
        samples[name].append(elapsed)
    traced = {}
    assert not tracemalloc.is_tracing()
    for name, f in methods.items():
        tracemalloc.start()
        try:
            assert f() == initial[name]
            traced[name] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert traced[name] > 0
    med = {k: statistics.median(row) for k, row in samples.items()}
    if y.shape == (256, 316):
        assert med["numpy"] < med["scalar"]
    return {
        "frames": len(y),
        "targets": y.shape[1],
        "cap": cap,
        "logprob": initial,
        "absolute_error": error,
        "elapsed_ms": samples,
        "median_ms": med,
        "traced_peak_bytes": traced,
    }


def benchmark():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    rng = np.random.default_rng(4653)
    cases = []
    for t, u in ((5, 0), (73, 32), (256, 316)):
        b = np.log(rng.uniform(0.02, 0.7, size=(t, u + 1)))
        y = np.log(rng.uniform(0.01, 0.29, size=(t, u)))
        b.flags.writeable = y.flags.writeable = False
        for cap in (None, 10):
            cases.append(measure(b, y, cap))
    return {
        "python": platform.python_version(),
        "hardware": platform.machine(),
        "numpy": np.__version__,
        "device": "cpu",
        "controls": controls(),
        "order": ORDER,
        "cases": cases,
        "memory_scope": "One untimed tracemalloc call per method, inputs allocated beforehand",
    }


if __name__ == "__main__":
    print(json.dumps(benchmark(), sort_keys=True, indent=2, allow_nan=False))
