"""Aggregate opportunity in generated, prepacked N-best lists on one CPU thread.

PYTHONPATH=. python benchmarks/asr_nbest_supervision_check.py

The independent scalar baseline includes the same recipe checks. Timings exclude
fixture creation, text processing, model calls and the derivative checks.
"""

from __future__ import annotations

import json
import platform
import statistics
import time
from dataclasses import asdict, replace
from itertools import permutations, product

import torch

from myron.recipes.asr_nbest import (
    AsrNBestRecipe,
    NBestBatch,
    NBestInputs,
    NBestSupervision,
    expected_word_edit_loss,
    summarize_nbest_supervision,
)


def _example(costs, valid):
    b, k = costs.shape
    idx = torch.arange(b * k).view(b, k)
    scores = -torch.arange(k, dtype=torch.float32).expand(b, -1) / k
    features = torch.stack([idx % p for p in (2, 3, 5, 7)], dim=2).float()
    inputs = NBestInputs(features, scores, valid)
    return NBestBatch(inputs, costs, torch.arange(b) % 23)


def _reference(pairs):
    """Check each prepared input and count with exact scalar first-path differences."""
    total = [0] * 10
    for left, right in pairs:
        AsrNBestRecipe([left, right], {})
        a, b = left.inputs, right.inputs
        m = a.valid
        assert torch.equal(m, b.valid) and torch.equal(left.words, right.words)
        assert torch.equal(a.features[m], b.features[m]) and torch.equal(
            a.scores[m], b.scores[m]
        )
        for x, y, keep, n in zip(
            left.edits.tolist(),
            right.edits.tolist(),
            m.tolist(),
            left.words.tolist(),
            strict=True,
        ):
            u = [cost for cost, take in zip(x, keep, strict=True) if take]
            v = [cost for cost, take in zip(y, keep, strict=True) if take]
            diff = {before - after for before, after in zip(u, v, strict=True)}
            total[0] += 1
            total[1] += n
            total[2] += len(u)
            total[3] += len(u) > 1
            total[4] += len(set(u)) > 1
            total[5] += min(u) < u[0]
            total[6] += u[0]
            total[7] += min(u)
            total[8] += diff != {0}
            total[9] += len(diff) > 1
    return NBestSupervision(*total)


def _exhaustive():
    cases = list(product(range(3), repeat=3))
    grid = list(product(cases, cases, product((True, False), repeat=2)))
    a = _example(
        torch.tensor([old for old, _, _ in grid]),
        torch.tensor([[True, *m] for _, _, m in grid]),
    )
    b = replace(a, edits=torch.tensor([new for _, new, _ in grid]))
    stats = summarize_nbest_supervision([a], compare_to=[b])
    assert stats == _reference([(a, b)])
    scores = a.inputs.scores.double().clone().requires_grad_()

    def gradient(x):
        loss = expected_word_edit_loss(scores, x.edits, x.inputs.valid)
        return torch.autograd.grad(loss, scores)[0]

    g, h = gradient(a), gradient(b)
    assert (g[~a.inputs.valid] == 0).all() and (h[~a.inputs.valid] == 0).all()
    assert int((g.abs().amax(1) > 1e-12).sum()) == stats.varying_rows
    assert int(((g - h).abs().amax(1) > 1e-12).sum()) == stats.changed_relative_rows
    return asdict(stats)


def _case(batches, rows, paths):
    pairs = []
    for offset in range(batches):
        i = torch.arange(rows)[:, None] + offset * rows
        j = torch.arange(paths)[None, :]
        mask = (j == 0) | ((i % 5 != 0) & ((j + i) % 4 != 0))
        x = (2 * i + j * 3) % 11
        x = torch.where(i % 3 == 0, i % 7, x)
        a = _example(x.masked_fill(~mask, -9), mask)
        y = x + (i % 7 == 1).long() + ((i % 7 == 2) & (j == 0)).long()
        b = replace(a, edits=y.masked_fill(~mask, 0))
        pairs.append((a, b))
    left, right = zip(*pairs, strict=True)
    methods = {
        "scalar_pair": lambda: _reference(pairs),
        "tensor_pair": lambda: summarize_nbest_supervision(left, compare_to=right),
        "tensor_single": lambda: summarize_nbest_supervision(left),
    }
    target = _reference(pairs)
    single = replace(target, changed_cost_rows=None, changed_relative_rows=None)
    for name, run in methods.items():
        assert run() == (single if name == "tensor_single" else target)
    elapsed = {k: [] for k in methods}
    for order in permutations(methods):
        for name in order:
            start = time.perf_counter_ns()
            result = methods[name]()
            duration = time.perf_counter_ns() - start
            assert result == (single if name == "tensor_single" else target)
            elapsed[name].append(duration / 1e6)
    return {
        "batches": batches,
        "rows_per_batch": rows,
        "paths": paths,
        "counts": asdict(target),
        "elapsed_ms": elapsed,
        "median_ms": {k: statistics.median(v) for k, v in elapsed.items()},
    }


def main():
    if not __debug__:
        raise RuntimeError("enable assertion checks")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(
        json.dumps(
            {
                "task": "generated eligible edit counts on prepacked CPU batches",
                "python": platform.python_version(),
                "platform": platform.platform(),
                "torch": str(torch.__version__),
                "threads": torch.get_num_threads(),
                "device": "cpu",
                "order": "one warm-up followed by all six permutations",
                "exhaustive_gradient_check": _exhaustive(),
                "cases": [
                    _case(*dims) for dims in [(1, 64, 5), (32, 128, 5), (32, 128, 32)]
                ],
            },
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
