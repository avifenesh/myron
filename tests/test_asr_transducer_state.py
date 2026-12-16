"""Ordered predictor state, forced arrivals, and backend isolation."""

from __future__ import annotations

import gc
import weakref
from itertools import product

import numpy as np
import pytest

from myron.asr_transducer_search import asr_transducer_beam_search as search
from myron.asr_transducer_state import TransducerStateScorer


def _step(i, p):
    return p + (i,)


def _batch(ids, ps):
    return tuple(_step(i, p) for i, p in zip(ids, ps, strict=True))


def _key(p):
    return repr(p).encode()


def _joint(t, states):
    return np.array(
        [[float(t % 2), float(len(p) % 3), float(sum(p) % 3)] for p in states]
    )


def _make(**opts):
    return TransducerStateScorer(tuple, _step, _joint, **opts)


@pytest.mark.parametrize(
    "cap,short,batch,check",
    list(product([1, 2, 5], [False, True], [False, True], [False, True])),
)
def test_ordered_logits_match_independent_replay(cap, short, batch, check):
    # Blank can arrive at any depth. A shorter prefix can produce an
    # already cached longer one in the very next callback.
    def run(fn):
        return search(
            8, fn, blank_id=1, beam_size=5, max_symbols_per_frame=cap, early_stop=short
        )

    trace = []

    def reference(t, ps):
        trace.append((t, ps))
        return _joint(t, ps)

    expected = run(reference)
    observed = []

    def joint(t, states):
        observed.append((t, states))
        return _joint(t, states)

    seen = []

    def group(ids, ps):
        seen.extend(_batch(ids, ps))
        return _batch(ids, ps)

    def one(i, p):
        seen.append(p + (i,))
        return _step(i, p)

    scorer = TransducerStateScorer(
        tuple,
        _step if batch else one,
        joint,
        batch_step=group if batch else None,
        fingerprint=_key if check else None,
    )
    assert run(scorer) == expected
    assert observed == trace and expected.merges > 0
    assert scorer.cache_hits + scorer.predictor_rows == expected.joint_rows
    assert scorer.cache_hits > 0 and scorer.predictor_rows == 1 + len(seen)
    assert bool(scorer.batch_calls) == batch
    assert scorer.peak_states <= 5 * (cap + 1)
    with pytest.raises(ValueError, match="consecutive"):
        run(scorer)


def test_one_label_cap_retains_unscored_child_parent_and_repeated_tokens():
    states = []

    def advance(t, ps):
        states.append(ps)
        return np.tile([[-np.inf, 0.0]], (len(ps), 1))

    scorer = TransducerStateScorer(
        tuple, _step, advance, batch_step=_batch, fingerprint=_key
    )
    b = search(
        15, scorer, blank_id=0, beam_size=1, max_symbols_per_frame=1, early_stop=True
    )
    assert states == [((1,) * i,) for i in range(15)]
    # The very last forced label has no subsequent request.
    assert b.hypotheses[0].tokens == (1,) * 15
    assert (
        scorer.predictor_rows,
        scorer.cache_hits,
        scorer.batch_calls,
        scorer.peak_states,
    ) == (15, 0, 14, 2)


def test_first_and_last_depth_arrivals_with_siblings():
    batches = []

    def group(ids, ps):
        batches.append((ids, ps))
        return _batch(ids, ps)

    ordered = []

    def joint(t, ps):
        ordered.append((t, ps))
        return _joint(t, ps)

    scorer = TransducerStateScorer(
        tuple, _step, joint, batch_step=group, fingerprint=_key
    )
    queries = [
        (0, ((),)),
        (0, ((2,), (1,))),
        (1, ((1, 2), (), (2, 2), (1,))),
        (1, ((1, 2, 2), (1,), (1, 2), (2, 2, 2))),
    ]
    for t, ps in queries:
        scorer(t, ps)
    assert ordered == queries
    assert batches == [
        ((2, 1), ((), ())),
        ((2, 2), ((1,), (2,))),
        ((2, 2), ((1, 2), (2, 2))),
    ]
    assert scorer.cache_hits == 4
    assert scorer.predictor_rows == 7


def test_exact_early_stop_and_blank_only_skip_predictor():
    def unreachable(*args):
        pytest.fail("No predictor transition requested")

    for token in (-np.inf, -1.0):
        scorer = TransducerStateScorer(
            tuple,
            unreachable,
            lambda t, ps, z=token: [[0.0, z]],
            batch_step=unreachable,
        )
        out = search(
            11,
            scorer,
            blank_id=0,
            beam_size=1,
            max_symbols_per_frame=8,
            early_stop=True,
        )
        assert (out.calls, out.joint_rows, out.hypotheses[0].tokens) == (11, 11, ())
        assert (scorer.predictor_rows, scorer.cache_hits, scorer.peak_states) == (
            1,
            10,
            1,
        )


@pytest.mark.parametrize("how", ["reverse", "duplicate", "mix", "broadcast"])
def test_same_projection_different_recurrent_states_rejected(how):
    def step(i, p):
        return (0, p[1] * 5 + i)

    def wrong(ids, ps):
        rows = tuple(step(i, p) for i, p in zip(ids, ps, strict=True))
        if how == "reverse":
            return rows[::-1]
        if how == "duplicate":
            return (rows[0],) * len(rows)
        if how == "mix":
            return tuple((0, x[1] + rows[-1][1]) for x in rows)
        return ((0, (rows[0][1], rows[-1][1])),) * len(rows)

    scorer = TransducerStateScorer(
        lambda: (0, 0), step, _joint, batch_step=wrong, fingerprint=_key
    )
    scorer(0, ((),))
    with pytest.raises(ValueError, match="Batched state"):
        scorer(0, ((1,), (2,)))
    with pytest.raises(RuntimeError, match="closed"):
        scorer(0, ((),))


@pytest.mark.parametrize("bad", [(), ((),), [(), ()], ((), (), ()), None])
def test_wrong_row_count_or_container(bad):
    scorer = _make(batch_step=lambda ids, ps: bad)
    scorer(0, ((),))
    with pytest.raises(ValueError, match="one state"):
        scorer(1, ((1,), (2,)))


@pytest.mark.parametrize("kind", ["scalar", "reference", "batch", "joint", "later"])
def test_input_mutation_is_detected(kind):
    original = []

    def scalar(i, p):
        if kind in ("scalar", "reference"):
            p.append(9)
        return p + [i]

    def group(ids, ps):
        if kind == "batch":
            ps[0].append(8)
        return ([ids[0]],)

    def joint(t, ps):
        if kind == "joint" and t:
            ps[0].append(7)
        return _joint(t, ps)

    scorer = TransducerStateScorer(
        lambda: original,
        scalar,
        joint,
        batch_step=None if kind == "scalar" else group,
        fingerprint=_key,
    )
    scorer(0, ((),))
    if kind == "later":
        original.append(5)
    with pytest.raises(ValueError, match="mutated"):
        scorer(1, ((1,),))


@pytest.mark.parametrize("bad", [b"", 0, None, "key", bytearray(b"key")])
def test_fingerprint_contract(bad):
    with pytest.raises(TypeError, match="nonempty bytes"):
        _make(fingerprint=lambda p: bad)(0, ((),))


@pytest.mark.parametrize(
    "field", ["initial", "step", "joint", "batch_step", "fingerprint"]
)
def test_callables(field):
    args = dict(initial=tuple, step=_step, joint=_joint)
    args[field] = 7
    with pytest.raises(TypeError, match=field):
        TransducerStateScorer(**args)


@pytest.mark.parametrize(
    "t,ps",
    [
        (False, ((),)),
        (-1, ((),)),
        (1, ((),)),
        (0, ((2,),)),
        (0, ()),
        (0, [()]),
        (0, ([],)),
        (0, ((), ())),
        (0, ((True,),)),
        (0, ((-1,),)),
        (0, ((1.0,),)),
    ],
)
def test_malformed_start(t, ps):
    with pytest.raises(ValueError):
        _make()(t, ps)


@pytest.mark.parametrize(
    "t,ps",
    [
        (2, ((1,),)),
        (0, ((),)),
        (0, ((1, 2),)),
        (1, ((2, 1),)),
        (1, ((2,), (2,))),
        (0, ((False,),)),
    ],
)
def test_invalid_continuation_poisons_scorer(t, ps):
    scorer = _make()
    scorer(0, ((),))
    with pytest.raises(ValueError):
        scorer(t, ps)
    with pytest.raises(RuntimeError):
        scorer(1, ((),))


def test_an_old_cached_parent_is_not_a_new_arrival():
    scorer = _make()
    scorer(0, ((),))
    scorer(1, ((1,),))
    with pytest.raises(ValueError, match="Missing parent"):
        scorer(2, ((),))


def test_callbacks_cannot_reenter_or_close():
    def initial():
        with pytest.raises(RuntimeError):
            scorer.close()
        scorer(0, ((),))

    scorer = TransducerStateScorer(initial, _step, _joint)
    with pytest.raises(RuntimeError, match="busy"):
        scorer(0, ((),))
    with pytest.raises(RuntimeError, match="closed"):
        scorer(0, ((),))


def test_close_releases_states_even_when_joint_failed():
    refs = []

    def state():
        p = np.zeros(2)
        refs.append(weakref.ref(p))
        return p

    def fail(t, ps):
        raise ArithmeticError

    scorer = TransducerStateScorer(state, _step, fail)
    with pytest.raises(ArithmeticError):
        scorer(0, ((),))
    gc.collect()
    assert refs[0]() is None
    scorer.close()
    with pytest.raises(RuntimeError):
        scorer(0, ((),))


def test_explicit_close_and_independent_utterances():
    a, b = _make(), _make()
    for t in range(6):
        a(t, ((2,) * t,))
        b(t, ((),))
    assert (a.predictor_rows, b.predictor_rows) == (6, 1)
    a.close()
    a.close()
    with pytest.raises(RuntimeError):
        a(6, ((2,) * 6,))
    b(6, ((),))
    assert b.cache_hits == 6
