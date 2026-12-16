"""Cost of exact joint checks on generated CPU transducer logits.

Run with the local myron package on PYTHONPATH and NumPy on one thread.
The table isolates host protocol overhead. It is not a model throughput
or speech accuracy measurement. All modes include the same beam search.
"""

from __future__ import annotations

import hashlib
import json
import platform
import statistics
import time
from itertools import permutations

import numpy as np

from myron.asr_transducer_joint import TransducerJoint
from myron.asr_transducer_search import asr_transducer_beam_search as search
from myron.asr_transducer_state import TransducerStateScorer

_MODES = ("manual", "scalar", "checked")


def _step(label, parent):
    return (parent * 17 + label) % 32


def _table(vocab, dtype):
    # Dyadic logits make the data independent of math library rounding.
    x = np.arange(32 * vocab, dtype=np.int32).reshape(32, vocab)
    table = ((x % 61 - 320) / 16).astype(dtype)
    table[:, 0] = 0.0
    table[:, 1:5] = -(x[:, 1:5] % 21 + 23) / 16
    table[:, -1] = -np.inf
    return table


def _detect(table):
    def one(t, s):
        return table[s]

    def changed(t, states):
        z = table[list(states)]
        previous = z.copy()
        z[-1, 1] = np.nextafter(z[-1, 1], table.dtype.type(0.0))
        assert z[-1, 1] != previous[-1, 1]
        assert np.array_equal(previous.argmax(axis=1), z.argmax(axis=1))
        return z

    joint = TransducerJoint(one, batch_joint=changed)
    try:
        joint(0, (1, 8, 3, 0))
    except ValueError as exc:
        assert "logits differ" in str(exc)
        return {
            "rows": joint.scalar_rows,
            "batches": joint.batch_calls,
            "ulp": 1,
            "changed_winners": 0,
        }
    raise AssertionError("Accepted drift")


def _case(vocab, dtype, cap, early, frames):
    table = _table(vocab, dtype)

    def one(t, s):
        return table[(t + s) % len(table)]

    def manual(t, states):
        out = np.empty((len(states), vocab), dtype=dtype)
        for i, s in enumerate(states):
            out[i] = one(t, s)
        return out

    def many(t, states):
        return table[[(t + s) % len(table) for s in states]]

    def run(mode, audit=False):
        if mode == "manual":
            fn = manual
        else:
            fn = TransducerJoint(one, batch_joint=many if mode == "checked" else None)
        h = hashlib.sha256()

        def record(t, states):
            z = fn(t, states)
            h.update(repr((t, states, z.shape, z.dtype.str)).encode())
            h.update(z.tobytes())
            return z

        scorer = TransducerStateScorer(int, _step, joint=record if audit else fn)
        out = search(
            frames,
            scorer,
            beam_size=4,
            blank_id=0,
            max_symbols_per_frame=cap,
            early_stop=early,
        )
        assert scorer.predictor_rows + scorer.cache_hits == out.joint_rows
        if mode != "manual":
            assert fn.scalar_rows == out.joint_rows
            assert fn.batch_calls == (out.calls if mode == "checked" else 0)
        scorer.close()
        return out, h.hexdigest()

    result, digest = run("manual", True)
    for mode in _MODES:
        assert run(mode, True) == (result, digest)
    times = {mode: [] for mode in _MODES}
    for order in permutations(_MODES):
        for mode in order:
            start = time.perf_counter_ns()
            observed, _ = run(mode)
            times[mode].append((time.perf_counter_ns() - start) / 1e6)
            assert observed == result

    return {
        "vocab": vocab,
        "dtype": table.dtype.name,
        "frames": frames,
        "beam_size": 4,
        "max_symbols_per_frame": cap,
        "early_stop": early,
        "calls": result.calls,
        "scalar_rows": result.joint_rows,
        "checked_batch_calls": result.calls,
        "trace_sha256": digest,
        "negative_control": _detect(table),
        "elapsed_ms": times,
        "median_ms": {m: statistics.median(v) for m, v in times.items()},
    }


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    cases = [
        _case(32, np.float16, 1, False, 48),
        _case(256, np.float64, 5, False, 32),
        _case(13088, np.float32, 10, False, 16),
        _case(13088, np.float32, 10, True, 16),
    ]
    assert cases[-1]["scalar_rows"] < cases[-2]["scalar_rows"]
    print(
        json.dumps(
            {
                "device": "cpu",
                "hardware": platform.machine(),
                "numpy": np.__version__,
                "python": platform.python_version(),
                "inputs": "generated table",
                "order": "all six permutations",
                "cases": cases,
            },
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
