"""Three CPU word-cost definitions on the same generated compound spellings.

PYTHONPATH=. python benchmarks/asr_exact_alternatives_check.py
The receipt measures ten hypotheses per call with prebuilt graphs.
"""

from __future__ import annotations

import json
import platform
import statistics
import time
from itertools import chain, permutations

from myron.asr_word_alternatives import WordAlternatives, WordReference


def _case(n):
    pairs = [(f"left{i}", f"right{i}") for i in range(n)]
    words = list(chain.from_iterable(pairs))
    joined = [f"word{i}" for i in range(n)]
    spans = [WordAlternatives(2 * i, 2 * i + 2, [[w]]) for i, w in enumerate(joined)]
    graph = WordReference(words, spans)
    strict = WordReference(words)
    unknown = ["?"] * n
    # Every original token is unique. Neither compounds nor unknown words
    # match any of them. Missing a compound leaves two canonical words.
    hyps = [
        words,
        joined,
        [],
        unknown,
        ["?"],
        joined + ["!"],
        ["!"] + joined,
        joined[:-1] + ["?"],
        ["?"] + joined[1:],
        joined + ["!", "!"],
    ]
    modes = {
        "literal": strict.edit_count,
        "network": graph.edit_count,
        "exact": lambda h: graph.edit_count(h, exact_alternatives=True),
    }
    expected = {
        "literal": [
            0,
            2 * n,
            2 * n,
            2 * n,
            2 * n,
            2 * n,
            2 * n,
            2 * n,
            2 * n,
            max(n + 2, 2 * n),
        ],
        "network": [0, 0, n, n, n, 1, 1, 1, 1, 2],
        "exact": [0, 0, 2 * n, 2 * n, 2 * n, 1, 1, 2, 2, 2],
    }

    def run(mode):
        return [modes[mode](h) for h in hyps]

    for mode in modes:
        assert run(mode) == expected[mode]
    elapsed = {k: [] for k in modes}
    for order in permutations(modes):
        for mode in order:
            start = time.perf_counter_ns()
            out = run(mode)
            duration = time.perf_counter_ns() - start
            assert out == expected[mode]
            elapsed[mode].append(duration / 1e6)
    return {
        "spans": n,
        "reference_words": len(words),
        "paths": 2**n,
        "hypothesis_words": list(map(len, hyps)),
        "edits": expected,
        "elapsed_ms": elapsed,
        "median_ms": {k: statistics.median(v) for k, v in elapsed.items()},
    }


def main():
    if not __debug__:
        raise RuntimeError("enable assertion checks")
    print(
        json.dumps(
            {
                "task": "ten generated hypotheses per CPU measurement, two-word compounds",
                "python": platform.python_version(),
                "platform": platform.platform(),
                "order": "warm-up then all six permutations, networks prebuilt",
                "cases": [_case(k) for k in (1, 4, 9, 48)],
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
