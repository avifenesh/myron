"""Independent logits, per-request validation and end-to-end search equality."""

from __future__ import annotations

import gc
import weakref
from itertools import product

import numpy as np
import pytest

from myron.asr_transducer_joint import TransducerJoint
from myron.asr_transducer_search import asr_transducer_beam_search as search
from myron.asr_transducer_state import TransducerStateScorer

_DTYPES = [np.float16, np.float32, np.float64, np.dtype(">f4"), np.dtype("<f8")]


def _row(t, p):
    return np.array(
        [2.0 + t % 2, -1.0, -sum(p), float(len(p) % 3), -np.inf], dtype=np.float32
    )


def _matrix(t, ps):
    return np.stack([_row(t, p) for p in ps])


def _step(label, p):
    return p + (label,)


def _batch(labels, ps):
    return tuple(_step(y, p) for y, p in zip(labels, ps, strict=True))


def _key(p):
    return repr(p).encode()


@pytest.mark.parametrize(
    "cap,early,batch_step,check",
    list(product([1, 3, 7], [False, True], [False, True], [False, True])),
)
def test_actual_search_repeats_only_requested_rows(cap, early, batch_step, check):
    def run(call):
        return search(
            7,
            call,
            blank_id=0,
            beam_size=4,
            max_symbols_per_frame=cap,
            early_stop=early,
        )

    queries = []

    def reference(t, ps):
        queries.append((t, ps))
        return _matrix(t, ps)

    expected = run(reference)
    requested = []
    groups = []
    buf = np.empty(5, dtype=np.float32)

    def one(t, p):
        requested.append((t, p))
        buf[:] = _row(t, p)
        return buf

    def many(t, ps):
        groups.append((t, ps))
        return _matrix(t, ps)

    joint = TransducerJoint(one, batch_joint=many if check else None)
    scorer = TransducerStateScorer(
        tuple,
        _step,
        joint=joint,
        batch_step=_batch if batch_step else None,
        fingerprint=_key,
    )
    assert run(scorer) == expected
    assert (
        expected.joint_rows
        == joint.scalar_rows
        == scorer.predictor_rows + scorer.cache_hits
    )
    assert requested == [(t, p) for t, ps in queries for p in ps]
    assert groups == (queries if check else [])
    assert joint.batch_calls == len(groups) == (expected.calls if check else 0)
    scorer.close()


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("check", [False, True])
def test_ordered_ownership_with_shared_scratch_and_strides(dtype, check):
    storage = np.empty((3, 8), dtype=dtype)
    view = storage[:, ::-2]
    states = (3, 1, 3)

    def row(t, x):
        return [t, x, -0.0, -np.inf]

    def one(t, x):
        storage.fill(77)
        view[0] = row(t, x)
        return view[0]

    def many(t, xs):
        view[:] = [row(t, x) for x in xs]
        assert not view.flags.c_contiguous
        return view

    fn = TransducerJoint(one, batch_joint=many if check else None)
    first = fn(5, states)
    assert first.flags.owndata and first.flags.c_contiguous
    assert not np.shares_memory(first, storage)
    second = fn(8, states)
    storage.fill(0.0)
    for t, z in [(5, first), (8, second)]:
        assert z.dtype == np.dtype(dtype)
        assert (
            z.tobytes() == np.array([row(t, x) for x in states], dtype=dtype).tobytes()
        )
    assert (fn.scalar_rows, fn.batch_calls) == (6, 2 * int(check))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize(
    "kind", ["ulp", "subnormal", "zero", "winner", "swap", "duplicate", "mask"]
)
def test_native_format_mismatches_even_with_correct_winners(dtype, kind):
    def scalar(t, x):
        return np.array([1.0, x / 4.0, 0.0, -np.inf], dtype=dtype)

    def batch(t, xs):
        z = np.array([scalar(t, x) for x in xs], dtype=dtype, order="F")
        if kind == "ulp":
            z[-1, 1] = np.nextafter(z[-1, 1], np.dtype(dtype).type(1.0))
        elif kind == "subnormal":
            z[-1, 2] = np.nextafter(z[-1, 2], np.dtype(dtype).type(1.0))
        elif kind == "zero":
            z[-1, 2] = -0.0
            assert np.array_equal(z[-1], scalar(t, xs[-1]))
        elif kind == "winner":
            z[-1, 1] = 2.0
        elif kind == "swap":
            z = z[::-1]
        elif kind == "duplicate":
            z[-1] = z[0]
        else:
            z[-1, -1] = -100.0
        if kind != "winner":
            assert (z.argmax(axis=1) == 0).all()
        return z

    joint = TransducerJoint(scalar, batch_joint=batch)
    with pytest.raises(ValueError, match="logits differ"):
        joint(0, (1, 2))
    assert (joint.scalar_rows, joint.batch_calls) == (2, 1)


def test_detection_precedes_search_and_closes_state_scorer():
    def drift(t, ps):
        z = _matrix(t, ps)
        if len(ps) > 1:
            z[:, 1] = np.nextafter(z[:, 1], np.float32(0))
            assert np.allclose(z, _matrix(t, ps))
        return z

    fn = TransducerJoint(_row, batch_joint=drift)
    scorer = TransducerStateScorer(tuple, _step, joint=fn, fingerprint=_key)
    with pytest.raises(ValueError, match="logits differ"):
        search(3, scorer, blank_id=0, beam_size=4, max_symbols_per_frame=5)
    assert fn.batch_calls == 2 and fn.scalar_rows == 4
    with pytest.raises(RuntimeError, match="closed"):
        scorer(0, ((),))


def test_singleton_mask_and_last_column():
    def batch(t, ps):
        return np.array([[0.0, -np.inf if t == 0 else -1.0]])

    fn = TransducerJoint(lambda t, p: np.array([0.0, -np.inf]), batch_joint=batch)
    assert np.isneginf(fn(0, (None,))[0, 1])
    with pytest.raises(ValueError, match="logits differ"):
        fn(1, (None,))
    assert (fn.scalar_rows, fn.batch_calls) == (2, 2)


@pytest.mark.parametrize("side", ["scalar", "batch_joint"])
@pytest.mark.parametrize(
    "bad",
    [
        np.array([1, 2]),
        np.array([True, False]),
        np.array([1.0 + 0.0j, 2.0]),
        np.array([1.0, 2.0], dtype=object),
        np.ma.array([1.0, 2.0]),
        [1.0, 2.0],
        None,
    ],
)
def test_explicit_floating_array_boundary(side, bad):
    opts = dict(scalar=lambda t, p: np.array([1.0, 2.0]))
    opts[side] = lambda *_: bad
    with pytest.raises(TypeError, match=side):
        TransducerJoint(**opts)(0, (1,))


@pytest.mark.parametrize("side", ["scalar", "batch_joint"])
@pytest.mark.parametrize("bad", [[0.0, np.nan], [np.inf, -np.inf], [-np.inf, -np.inf]])
def test_invalid_values_on_later_row(side, bad):
    def scalar(t, p):
        return np.array(bad if p and side == "scalar" else [0.0, -np.inf])

    def batch(t, ps):
        assert side == "batch_joint"
        return np.array([[0.0, -np.inf], bad])

    fn = TransducerJoint(scalar, batch_joint=batch)
    with pytest.raises(ValueError, match=side + " needs a finite"):
        fn(0, (False, True))
    assert (fn.scalar_rows, fn.batch_calls) == (2, int(side == "batch_joint"))


@pytest.mark.parametrize("bad", [(), (0,), (1, 2), (2, 1), (1, 1, 2)])
def test_scalar_rank_or_empty(bad):
    with pytest.raises(ValueError, match="scalar shape"):
        TransducerJoint(lambda t, p: np.zeros(bad))(0, (1,))


@pytest.mark.parametrize(
    "shape", [(), (2,), (1, 2), (2, 1), (2, 3), (3, 2), (0, 2), (2, 1, 2)]
)
def test_no_broadcast_or_repaired_cardinality(shape):
    fn = TransducerJoint(
        lambda t, p: np.zeros(2), batch_joint=lambda t, ps: np.zeros(shape)
    )
    with pytest.raises(ValueError, match="batch_joint shape"):
        fn(0, (1, 2))


@pytest.mark.parametrize("location", ["batch", "next_row", "next_frame"])
@pytest.mark.parametrize("change", ["dtype", "endian", "width"])
def test_signature_stays_fixed_no_implicit_casts(location, change):
    def wrong():
        if change == "width":
            return np.zeros(1, dtype=np.float32)
        return np.zeros(
            2,
            dtype=np.float64 if change == "dtype" else np.dtype("f4").newbyteorder("S"),
        )

    def one(t, p):
        if (location == "next_row" and p) or (location == "next_frame" and t):
            return wrong()
        return np.zeros(2, dtype=np.float32)

    def many(t, ps):
        if location == "batch" and len(ps) > 1:
            return np.array([wrong() for p in ps], dtype=wrong().dtype)
        return np.zeros((len(ps), 2), dtype=np.float32)

    fn = TransducerJoint(one, batch_joint=many)
    fn(0, (0,))
    with pytest.raises(
        ValueError if change == "width" else TypeError,
        match="shape" if change == "width" else "dtype",
    ):
        fn(1, (0, 1))


@pytest.mark.parametrize(
    "t,ps",
    [
        (None, (1,)),
        (False, (1,)),
        (-1, (1,)),
        (1.0, (1,)),
        (1, ()),
        (0, None),
        (0, [1]),
    ],
)
def test_bad_request_does_not_call_backend(t, ps):
    fn = TransducerJoint(_row)
    with pytest.raises(ValueError):
        fn(t, ps)
    assert (fn.scalar_rows, fn.batch_calls) == (0, 0)


@pytest.mark.parametrize("key", ["scalar", "batch_joint"])
def test_callable_validation(key):
    opts = dict(scalar=_row)
    opts[key] = False
    with pytest.raises(TypeError, match=key):
        TransducerJoint(**opts)


def test_original_state_checks_still_apply():
    def bad(t, ps):
        ps[0].append(1)
        return np.array([[0.0]])

    fn = TransducerJoint(lambda t, p: np.array([0.0]), batch_joint=bad)
    scorer = TransducerStateScorer(list, _step, fn, fingerprint=_key)
    with pytest.raises(ValueError, match="mutated"):
        scorer(0, ((),))


def test_counter_semantics_reentry_and_no_retained_outputs():
    refs = []

    def one(t, p):
        if t == 0:
            return fn(t, (p,))
        row = np.zeros(2)
        refs.append(weakref.ref(row))
        return row

    def many(t, ps):
        if t == 1:
            raise ArithmeticError
        rows = np.zeros((len(ps), 2))
        refs.append(weakref.ref(rows))
        return rows

    fn = TransducerJoint(one, batch_joint=many)
    with pytest.raises(RuntimeError, match="reenter"):
        fn(0, (None,))
    with pytest.raises(ArithmeticError):
        fn(1, (None,))
    answer = fn(2, (None, None))
    refs.append(weakref.ref(answer))
    del answer
    gc.collect()
    assert all(ref() is None for ref in refs)
    assert (fn.scalar_rows, fn.batch_calls) == (4, 2)
