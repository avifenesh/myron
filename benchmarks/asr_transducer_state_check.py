"""CPU cost and state isolation on generated, deterministic transducer inputs.

Run with the local myron package on PYTHONPATH. Includes predictor, joint
and search time. Excludes table creation, trace verification and model I/O.
The integer recurrence is a synthetic control, not a neural benchmark.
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
from myron.asr_transducer_state import TransducerStateScorer

_MODES = ("replay", "hand_cache", "scalar", "batch", "checked_batch")


def _initial():
    return np.arange(64, dtype=np.int32)


def _step(i, p):
    return (p * 17 + i) % 65521


def _batch(ids, parents):
    return tuple(_step(np.array(ids, dtype=np.int32)[:, None], np.stack(parents)))


def _fingerprint(p):
    assert p.dtype == np.int32 and p.shape == (64,)
    return p.tobytes()


class _Baseline:
    def __init__(self, joint, cache):
        self.joint = joint
        self.cache = {} if cache else None
        self.frame = -1
        self.predictor_rows = self.cache_hits = self.peak_states = 0

    def __call__(self, t, ps):
        rows = []
        if self.cache is None:
            for p in ps:
                state = _initial()
                for i in p:
                    state = _step(i, state)
                self.predictor_rows += 1 + len(p)
                rows.append(state)
        else:
            if t != self.frame:
                keep = set(ps) | {p[:-1] for p in ps if p}
                self.cache = {p: v for p, v in self.cache.items() if p in keep}
                self.frame = t
            for p in ps:
                if p not in self.cache:
                    self.cache[p] = (
                        _step(p[-1], self.cache[p[:-1]]) if p else _initial()
                    )
                    self.predictor_rows += 1
                else:
                    self.cache_hits += 1
                rows.append(self.cache[p])
            self.peak_states = max(self.peak_states, len(self.cache))
        return self.joint(t, tuple(rows))


def _case(name, n, v, k, early):
    b = 4
    blank = v - 1
    table = np.random.default_rng(161226).integers(
        -128, 128, size=(97, v), dtype=np.int32
    ).astype(np.float32) / np.float32(32)
    if name == "forced":
        table[:, blank] = -np.inf
    elif name == "blank":
        table[:, :blank] = -np.inf
    elif name == "ties":
        table.fill(0)
    else:
        table[:, blank] += np.float32(10)
        rows = np.arange(0, 97, 3)
        table[rows, (rows * 113 + 7) % blank] += np.float32(13)

    def decode(mode, trace=None):
        def joint(t, states):
            keys = [(t * 7 + int(p[0]) + int(p[-1]) * 3) % 97 for p in states]
            logits = table[keys]
            if trace is not None:
                for state in states:
                    trace.update(_fingerprint(state))
                trace.update(logits.tobytes())
            return logits

        if mode in ("replay", "hand_cache"):
            cb = _Baseline(joint, mode == "hand_cache")
        else:
            cb = TransducerStateScorer(
                _initial,
                _step,
                joint,
                batch_step=_batch if mode != "scalar" else None,
                fingerprint=_fingerprint if mode == "checked_batch" else None,
            )

        def inspect(t, ps):
            trace.update(repr((t, ps)).encode())
            return cb(t, ps)

        result = asr_transducer_beam_search(
            n,
            inspect if trace is not None else cb,
            blank_id=blank,
            beam_size=b,
            max_symbols_per_frame=k,
            early_stop=early,
        )
        counters = (cb.predictor_rows, cb.cache_hits, cb.peak_states)
        if mode != "replay":
            assert sum(counters[:2]) == result.joint_rows and cb.peak_states <= b * (
                k + 1
            )
        return result, counters, getattr(cb, "batch_calls", 0)

    signatures = {}
    warm = {}
    for m in _MODES:
        sig = hashlib.sha256()
        warm[m] = decode(m, sig)
        signatures[m] = sig.hexdigest()
    assert len(set(signatures.values())) == 1
    result = warm["replay"][0]
    assert all(warm[m][0] == result for m in _MODES)
    assert all(warm[m][1] == warm["hand_cache"][1] for m in _MODES[2:])
    assert warm["batch"][2] == warm["checked_batch"][2]
    assert warm["hand_cache"][1][0] < warm["replay"][1][0]
    mass = math.fsum(
        [
            math.exp(result.omitted_logprob),
            *(math.exp(h.pruned_logprob) for h in result.hypotheses),
        ]
    )
    assert abs(mass - 1) < 2e-10

    elapsed = {m: [] for m in _MODES}
    for run in range(6):
        for mode in _MODES[:: 1 if run % 2 == 0 else -1]:
            start = time.perf_counter_ns()
            got = decode(mode)
            dt = time.perf_counter_ns() - start
            assert got == warm[mode]
            elapsed[mode].append(dt * 1e-6)

    peak = {}
    for mode in _MODES:
        tracemalloc.start()
        try:
            checked = decode(mode)
            peak[mode] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert checked == warm[mode]
    return {
        "case": name,
        "frames": n,
        "vocabulary": v,
        "blank": blank,
        "cap": k,
        "width": b,
        "early": early,
        "trace_sha256": signatures["replay"],
        "token_sha256": hashlib.sha256(
            json.dumps([h.tokens for h in result.hypotheses]).encode()
        ).hexdigest(),
        "scores": [h.pruned_logprob for h in result.hypotheses],
        "omitted_logprob": None
        if result.omitted_logprob == -math.inf
        else result.omitted_logprob,
        "calls": result.calls,
        "joint_rows": result.joint_rows,
        "merges": result.merges,
        "replay_rows": warm["replay"][1][0],
        "predictor_rows": warm["scalar"][1][0],
        "cache_hits": warm["scalar"][1][1],
        "peak_states": warm["scalar"][1][2],
        "batch_calls": warm["batch"][2],
        "extra_scalar_checks": warm["checked_batch"][1][0] - 1,
        "elapsed_ms": elapsed,
        "median_ms": {m: statistics.median(values) for m, values in elapsed.items()},
        "traced_peak_bytes": peak,
    }


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    cases = [
        _case("blank", 12, 8, 10, True),
        _case("forced", 24, 29, 1, False),
        _case("ties", 8, 4, 6, False),
        _case("dense", 20, 13088, 10, False),
        _case("dense", 20, 13088, 10, True),
    ]
    assert cases[-1]["joint_rows"] < cases[-2]["joint_rows"]
    print(
        json.dumps(
            {
                "device": "cpu",
                "hardware": platform.machine(),
                "numpy": np.__version__,
                "cases": cases,
            },
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
