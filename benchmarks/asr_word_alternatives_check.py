"""CPU cost of exact reference spellings on generated word sequences.

Run from a checkout with PYTHONPATH=. and the torch extra. The reference
network itself needs only Python. Small exhaustive baselines use Myron's
strict word_edit_count on pre-expanded paths, excluding enumeration setup.
"""

from __future__ import annotations

import json
import platform
import statistics
import time
from itertools import chain, permutations, product

import torch

from myron.asr_word_alternatives import WordAlternatives, WordReference
from myron.recipes.audio_mm import word_edit_count


def _example(n):
    # Binary readings with a word before and after each variable-length span.
    blocks = [(("begin",),)]
    ref = ["begin"]
    spans = []
    for i in range(n):
        word = f"item{i}"
        alternative = ("part", f"end{i}")
        spans.append(WordAlternatives(len(ref), len(ref) + 1, [alternative]))
        ref.extend([word, "then"])
        blocks.extend([((word,), alternative), (("then",),)])
    hyps = []
    for selector in (0, 1, 2, 3):
        path = tuple(
            chain.from_iterable(
                variants[0]
                if len(variants) == 1
                else variants[(selector >> ((j // 2) % 2)) & 1]
                for j, variants in enumerate(blocks)
            )
        )
        # The extra symbols occur in no legal path, so the lower bound is tight.
        hyps.extend((path, ("extra",) + path + ("extra",)))
    hyps.extend(((), tuple(ref[:-1])))
    expected = [0, 2] * 4 + [len(ref), 1]
    return ref, spans, blocks, hyps, expected


def _case(n):
    ref, spans, blocks, hyps, expected = _example(n)
    network = WordReference(ref, spans)

    def score(graph):
        return [graph.edit_count(h) for h in hyps]

    modes = {
        "reuse": lambda: score(network),
        "build_and_score": lambda: score(WordReference(ref, spans)),
    }
    if n <= 9:
        paths = [tuple(chain.from_iterable(parts)) for parts in product(*blocks)]
        assert len(paths) == 2**n
        modes["expanded"] = lambda: [
            min(word_edit_count(p, h) for p in paths) for h in hyps
        ]
    for run in modes.values():
        assert run() == expected

    elapsed = {k: [] for k in modes}
    orders = list(permutations(modes))
    for order in orders * (6 // len(orders)):
        for name in order:
            start = time.perf_counter_ns()
            actual = modes[name]()
            duration = time.perf_counter_ns() - start
            assert actual == expected
            elapsed[name].append(duration / 1e6)
    return {
        "spans": n,
        "paths": 2**n,
        "graph_words": sum(len(path) for block in blocks for path in block),
        "canonical_words": len(ref),
        "hypothesis_words": list(map(len, hyps)),
        "edits": expected,
        "elapsed_ms": elapsed,
        "median_ms": {k: statistics.median(v) for k, v in elapsed.items()},
    }


def main():
    if not __debug__:
        raise RuntimeError("correctness checks require Python assertions")
    print(
        json.dumps(
            {
                "task": "generated reference spelling costs on CPU, ten hypotheses per timing",
                "python": platform.python_version(),
                "platform": platform.platform(),
                "torch": str(torch.__version__),
                "order": "warm-up then six balanced orders per case",
                "expanded": "precomputed paths scored with strict word_edit_count, through nine spans only",
                "cases": [_case(n) for n in (1, 4, 9, 48)],
            },
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
