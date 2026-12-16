"""Independent stopping bounds and counterexamples for capped transducer search."""

import math
from itertools import combinations, product

import numpy as np
import pytest

from myron.asr_transducer_search import _can_stop
from myron.asr_transducer_search import asr_transducer_beam_search as search


def _compare(logits, *, frames=1, blank=0, width=2, cap=10):
    def run(**options):
        calls = []

        def score(t, ps):
            calls.append((t, ps))
            return logits(t, ps)

        out = search(
            frames,
            score,
            blank_id=blank,
            beam_size=width,
            max_symbols_per_frame=cap,
            **options,
        )
        assert out.calls == len(calls)
        assert out.joint_rows == sum(len(h) for _, h in calls)
        return out, calls

    full, queries = run()
    assert run(early_stop=False) == (full, queries)
    short, actual = run(early_stop=True)
    for t in range(frames):
        a = [p for i, p in queries if t == i]
        b = [p for i, p in actual if t == i]
        assert b and b == a[: len(b)]
    assert full.hypotheses == short.hypotheses
    assert [h.pruned_logprob.hex() for h in full.hypotheses] == [
        h.pruned_logprob.hex() for h in short.hypotheses
    ]
    assert full.merges == short.merges
    assert math.isclose(
        full.omitted_logprob, short.omitted_logprob, abs_tol=2e-10, rel_tol=0
    )
    assert math.fsum(
        [
            math.exp(short.omitted_logprob),
            *(math.exp(h.pruned_logprob) for h in short.hypotheses),
        ]
    ) == pytest.approx(1.0, abs=1e-11)
    return full, short


def test_structural_bound_against_all_prefix_pairs():
    # Independent Cartesian check, including improper prefixes and nested live sets.
    tokens = [p for n in range(3) for p in product((1, 2), repeat=n)]
    for active_size in (1, 2, 3):
        for roots in combinations(tokens, active_size):
            live = dict.fromkeys(roots, -4.0)
            for ends in combinations(tokens, 3):
                arrived = dict.fromkeys(ends, -1.0)
                arrived[ends[-1]] = -6.0
                collisions = any(
                    q[: len(p)] == p
                    for p in live
                    for q in ends + roots
                    if q != p or q in arrived
                )
                assert _can_stop(live, arrived, 2) == (not collisions)
                assert not _can_stop(live, arrived, 3)


def test_strict_cut_and_lower_arrivals():
    a = {(1,): -2.0}
    assert not _can_stop(a, {(): -1.0}, 2)
    assert not _can_stop(a, {(): -1.0, (3,): -2.0}, 2)
    assert not _can_stop(a, {(): -1.0, (3,): -1.5, (1, 2): -9.0}, 2)
    assert not _can_stop({(1,): -2.0, (1, 1): -3.0}, {(): -1.0, (3,): -1.5}, 2)
    # An old ancestor, unlike a descendant, cannot absorb new suffixes.
    assert _can_stop({(1, 2): -2.0}, {(): -1.0, (1,): -1.5}, 2)


def test_equal_live_prefix_can_flip_the_first_choice():
    def logits(t, ps):
        def row(p):
            if t == 0:
                return (0.6, 0.4) if not p else (1.0, 0.0)
            return {(): (0.7, 0.3), (1,): (0.9, 0.1)}.get(p, (1.0, 0.0))

        with np.errstate(divide="ignore"):
            return np.log([row(p) for p in ps])

    full, short = _compare(logits, frames=2, cap=2)
    # At frame 1, blank arrivals weigh .42 and .36, both above .18.
    # The latter path can still emit a blank into the second arrival.
    assert full.calls == short.calls == 4
    assert [h.tokens for h in short.hypotheses] == [(1,), ()]
    assert math.exp(short.hypotheses[0].pruned_logprob) == pytest.approx(
        0.36 + 0.18 * 0.9
    )
    assert math.exp(short.omitted_logprob) == pytest.approx(0.04 + 0.18 * 0.1)


@pytest.mark.parametrize("cap", [1, 2, 3, 10])
@pytest.mark.parametrize("blank", [0, 1])
def test_single_frame_against_every_capped_alignment(blank, cap):
    # One nonblank means no internal width pruning. A final label needs no blank.
    prob = [0.75, 0.25] if blank == 0 else [0.25, 0.75]

    def logits(t, ps):
        return np.log([prob] * len(ps))

    full, short = _compare(logits, blank=blank, width=1, cap=cap)
    assert short.calls == 1 and full.calls == cap
    mass = [0.25**k * (0.75 if k < cap else 1.0) for k in range(cap + 1)]
    assert short.hypotheses[0].tokens == ()
    assert math.exp(short.hypotheses[0].pruned_logprob) == pytest.approx(mass[0])
    assert math.exp(short.omitted_logprob) == pytest.approx(math.fsum(mass[1:]))


def test_skipped_rows_are_not_requested():
    def callback(t, ps):
        assert ps == ((),)
        return np.array([[0.0, -10000.0, -20000.0]])

    opts = {"blank_id": 0, "beam_size": 1, "max_symbols_per_frame": 10}
    with pytest.raises(AssertionError):
        search(3, callback, **opts)
    with np.errstate(all="raise"):
        out = search(3, callback, **opts, early_stop=True)
    assert out.calls == out.joint_rows == 3
    assert out.omitted_logprob == pytest.approx(math.log(3) - 10000, abs=1e-9, rel=0)


def test_ties_masks_and_validation():
    full, short = _compare(lambda t, ps: np.zeros((len(ps), 2)), width=1, cap=2)
    assert short.calls == full.calls == 2
    _, short = _compare(lambda t, ps: np.zeros((len(ps), 1)), frames=3)
    assert short.omitted_logprob == -math.inf
    with pytest.raises(ValueError, match="finite logit"):
        search(
            1,
            lambda t, ps: np.array([[np.nan]]),
            blank_id=0,
            beam_size=1,
            max_symbols_per_frame=2,
            early_stop=True,
        )


@pytest.mark.parametrize("bad", [None, 0, 1, 1.0, np.bool_(True), "false"])
def test_flag_type(bad):
    with pytest.raises(TypeError, match="early_stop"):
        search(
            1,
            lambda *_: None,
            blank_id=0,
            beam_size=1,
            max_symbols_per_frame=2,
            early_stop=bad,
        )


@pytest.mark.parametrize("width", [1, 2, 4])
@pytest.mark.parametrize("limit", [1, 2, 5, 10])
@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_branching_suffixes(width, limit, dtype):
    def logits(t, ps):
        def row(p):
            rng = np.random.default_rng([729, t, len(p), *p])
            v = rng.normal(size=7)
            v[3] += 4.5 if t % 2 == 0 else 1.0
            if (t + len(p)) % 3 == 1:
                v[0] = -np.inf
            return v

        return np.asarray([row(p) for p in ps], dtype=dtype)

    full, short = _compare(logits, frames=6, width=width, blank=3, cap=limit)
    if limit == 10:
        assert short.calls < full.calls
    if limit == 1:
        assert full == short
