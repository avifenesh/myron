"""Compare full-depth and certified frame stops on generated CPU logits.

Run with the local myron package on PYTHONPATH. Timings include the
array callback and search, and exclude table setup and neural inference.
A null omitted_logprob represents zero omitted mass.
"""

import hashlib
import json
import math
import platform
import statistics
import time
import tracemalloc

import numpy as np

from myron.asr_transducer_search import asr_transducer_beam_search


def _fixture(case, vocab, blank):
    if case == "masked_ties":
        table = np.array(
            [[0.0, 0.0, -np.inf, -np.inf], [-np.inf, -np.inf, 0.0, 0.0]],
            dtype=np.float32,
        )
        return lambda t, ps: table[[t] * len(ps)]
    if case == "flat":
        return lambda t, ps: np.zeros((len(ps), vocab), dtype=np.float32)

    # Same dense table and deterministic prefix keys as the search benchmark.
    rng = np.random.default_rng(161226)
    table = rng.integers(-(2**22), 2**22, size=(97, vocab), dtype=np.int32).astype(
        np.float32
    ) / np.float32(2**20)
    table[:, blank] += np.float32(10.0 if vocab > 1024 else 2.0)
    if case == "competing_label":
        rows = np.arange(0, len(table), 3)
        table[rows, (rows * 113 + 7) % (vocab - 1)] += np.float32(13.0)
    if case == "forced_only":
        table[:, blank] = -np.inf

    def logits(t, ps):
        keys = [(t * 7 + len(p) * 11 + sum(p[-4:]) * 5) % len(table) for p in ps]
        return table[keys]

    return logits


def _run(case, n, v, b, k, width):
    fn = _fixture(case, v, b)

    def decode(early, trace=None):
        def callback(t, ps):
            trace[t].append(ps)
            return fn(t, ps)

        return asr_transducer_beam_search(
            n,
            fn if trace is None else callback,
            blank_id=b,
            beam_size=width,
            max_symbols_per_frame=k,
            early_stop=early,
        )

    modes = {"full": False, "early": True}
    paths = {m: [[] for _ in range(n)] for m in modes}
    warm = {m: decode(flag, paths[m]) for m, flag in modes.items()}
    full, early = warm["full"], warm["early"]
    for a, c in zip(paths["full"], paths["early"], strict=True):
        assert c and c == a[: len(c)]
    assert early.hypotheses == full.hypotheses and early.merges == full.merges
    assert all(
        a.pruned_logprob.hex() == c.pruned_logprob.hex()
        for a, c in zip(full.hypotheses, early.hypotheses, strict=True)
    )
    gap = (
        0.0
        if early.omitted_logprob == full.omitted_logprob
        else abs(early.omitted_logprob - full.omitted_logprob)
    )
    assert gap < 2e-8
    if case == "forced_only" or k == 1:
        assert early == full
    retained = math.fsum(math.exp(h.pruned_logprob) for h in full.hypotheses)
    errors = {
        m: abs(retained + math.exp(r.omitted_logprob) - 1.0) for m, r in warm.items()
    }
    assert max(errors.values()) < 2e-10
    if case == "dense":
        assert early.joint_rows < full.joint_rows and early.calls < full.calls
    elapsed = {key: [] for key in modes}
    for i in range(6):
        for name in list(modes)[:: 1 if i % 2 == 0 else -1]:
            start = time.perf_counter_ns()
            result = decode(modes[name])
            dt = time.perf_counter_ns() - start
            assert result == warm[name]
            elapsed[name].append(dt * 1e-6)
    peak = {}
    for mode, flag in modes.items():
        tracemalloc.start()
        try:
            again = decode(flag)
            peak[mode] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert again == warm[mode]

    return {
        "case": case,
        "frames": n,
        "vocabulary": v,
        "blank": b,
        "width": width,
        "cap": k,
        "token_sha256": hashlib.sha256(
            json.dumps([h.tokens for h in full.hypotheses]).encode()
        ).hexdigest(),
        "scores": [h.pruned_logprob for h in full.hypotheses],
        "omitted_logprob": {
            m: None if z.omitted_logprob == -math.inf else z.omitted_logprob
            for m, z in warm.items()
        },
        "merges": full.merges,
        "joint_rows": {m: r.joint_rows for m, r in warm.items()},
        "calls": {m: r.calls for m, r in warm.items()},
        "frames_shortened": sum(
            len(b) < len(a) for a, b in zip(paths["full"], paths["early"], strict=True)
        ),
        "mass_error": errors,
        "omitted_abs_gap": gap,
        "median_ms": {m: statistics.median(t) for m, t in elapsed.items()},
        "elapsed_ms": elapsed,
        "traced_peak_bytes": peak,
    }


def main():
    if not __debug__:
        raise RuntimeError("Run without -O to enable verification")
    cases = [
        _run("masked_ties", 2, 4, 1, 1, 2),
        _run("flat", 6, 4, 0, 10, 4),
        _run("forced_only", 5, 29, 0, 10, 4),
        _run("dense", 20, 13088, 13087, 10, 4),
        _run("competing_label", 20, 13088, 13087, 10, 4),
    ]
    print(
        json.dumps(
            {
                "device": "cpu",
                "hardware": platform.machine(),
                "numpy": np.__version__,
                "cases": cases,
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
