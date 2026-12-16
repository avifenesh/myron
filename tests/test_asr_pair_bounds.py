from dataclasses import FrozenInstanceError, replace
from functools import lru_cache
from itertools import product

import pytest

from myron.recipes.asr_pair_bounds import (
    ErrorInterval,
    TranscriptPair,
    paired_error_bounds,
)


@lru_cache(None)
def distance(a, b):
    if not a or not b:
        return len(a) + len(b)
    return min(
        1 + distance(a[1:], b),
        1 + distance(a, b[1:]),
        int(a[0] != b[0]) + distance(a[1:], b[1:]),
    )


def row(a=(), b=(), r=None, i="item", g="recording"):
    return TranscriptPair(i, g, a, b, r)


def test_grouping_keeps_agreements_and_mixed_reference_states():
    pairs = [
        row(("א",), ("א",), ("ב",), "1", "b"),
        row(("x",), ("x",), None, "2", "b"),
        row(("א", "b"), (), (), "3", "a"),
        row((), ("a", "b", "c"), None, "4", "a"),
        row((), ("a",), (), "5", "z"),
    ]
    report = paired_error_bounds(iter(pairs))
    assert report.metric == "word_edits"
    assert report.groups == (
        ("a", ErrorInterval(2, 0, 1, 1, 2, 3)),
        ("b", ErrorInterval(2, 2, 1, 0, 0, 0)),
        ("z", ErrorInterval(1, 0, 1, 0, -1, 0)),
    )
    assert report.total == ErrorInterval(5, 2, 3, 1, 1, 3)
    assert (report.total.lower, report.total.upper) == (-2, 4)
    assert report == paired_error_bounds(reversed(pairs))
    exact = paired_error_bounds(pairs, metric="mismatch")
    assert exact.total == ErrorInterval(5, 2, 3, 1, 0, 1)
    assert (exact.total.lower, exact.total.upper) == (-1, 1)


@pytest.mark.parametrize("metric", ["word_edits", "mismatch"])
def test_vanishing_width_does_not_imply_correctness(metric):
    a = ("miss",)
    b = ("other",)
    p = row(a, a)
    assert paired_error_bounds([p], metric=metric).total == ErrorInterval(
        1, 1, 0, 0, 0, 0
    )
    for r in (a, b, ()):
        info = paired_error_bounds([replace(p, reference=r)], metric=metric).total
        assert info == ErrorInterval(1, 1, 1, 0, 0, 0)
    assert paired_error_bounds(
        [row(a, b, ("third",))], metric=metric
    ).total == ErrorInterval(1, 0, 1, 0, 0, 0)


@pytest.mark.parametrize("metric", ["word_edits", "mismatch"])
def test_uncapped_silence_and_unknown_are_distinct(metric):
    noise = ("one",) * 19
    expected = 19 if metric == "word_edits" else 1

    def interval(a, b, r):
        v = paired_error_bounds([row(a, b, r)], metric=metric).total
        return (v.lower, v.upper)

    assert interval((), noise, None) == (-expected, expected)
    assert interval((), noise, ()) == (-expected, -expected)
    assert interval(noise, (), ()) == (expected, expected)
    assert interval((), (), ()) == (0, 0)


@pytest.mark.parametrize(
    "a,b,edits",
    [
        (("בדיקה", "בAPI"), ("בדיקה", "ב", "API"), 2),
        (("ABC",), ("abc",), 1),
        (("e\u0301",), ("é",), 1),
        (("7", "7", "7"), ("7",), 2),
        (("a", "b"), ("b", "a"), 2),
        (("🙂",), ("🙂",), 0),
    ],
)
def test_literal_tokens(a, b, edits):
    assert paired_error_bounds([row(a, b)]).total.radius == edits
    assert paired_error_bounds([row(a, b, b)]).total.known_saved == edits
    assert paired_error_bounds([row(a, b, a)]).total.known_saved == -edits


@pytest.mark.parametrize("metric", ["word_edits", "mismatch"])
def test_all_tiny_completions_tight_and_monotone(metric):
    alphabet = ("x", "א")
    seqs = [p for n in range(3) for p in product(alphabet, repeat=n)]
    cost = distance if metric == "word_edits" else lambda x, y: int(x != y)
    for a, b in product(seqs, repeat=2):
        first = row(a, b)
        second = row((), ("א", "x"), i="second", g="other")
        bounds = paired_error_bounds([first, second], metric=metric).total
        values = []
        for r in seqs:
            fixed = replace(first, reference=r)
            part = paired_error_bounds([fixed, second], metric=metric).total
            assert bounds.lower <= part.lower <= part.upper <= bounds.upper
            for s in seqs:
                v = (
                    cost(r, a)
                    - cost(r, b)
                    + cost(s, second.baseline)
                    - cost(s, second.trial)
                )
                done = paired_error_bounds(
                    [fixed, replace(second, reference=s)], metric=metric
                ).total
                assert done.lower == done.upper == v
                assert part.lower <= v <= part.upper
                values.append(v)
        assert (min(values), max(values)) == (bounds.lower, bounds.upper)


def test_positive_lower_bound_with_missing_references():
    rows = [row(("x",) * 5, (), ()), row(("b",), (), None, "later")]
    v = paired_error_bounds(rows).total
    assert (v.lower, v.upper) == (4, 6)
    inverse = paired_error_bounds(
        [replace(p, baseline=p.trial, trial=p.baseline) for p in rows]
    ).total
    assert (inverse.lower, inverse.upper) == (-6, -4)


@pytest.mark.parametrize("value", [None, True, 1, b"id", "", " ", " x", "x\n"])
@pytest.mark.parametrize("key", ["row_id", "group_id"])
def test_invalid_ids(key, value):
    with pytest.raises(ValueError, match="IDs"):
        replace(row(), **{key: value})


@pytest.mark.parametrize(
    "value",
    [
        "ab",
        b"ab",
        ["a"],
        (1,),
        ("",),
        (" ",),
        ("a\tb",),
        ("a\u2003b",),
        (None,),
        ("x", b"u"),
    ],
)
@pytest.mark.parametrize("key", ["baseline", "trial", "reference"])
def test_invalid_tokens(key, value):
    with pytest.raises(ValueError, match="tokens"):
        replace(row(), **{key: value})


@pytest.mark.parametrize("key", ["baseline", "trial"])
def test_missing_output_is_not_silence(key):
    with pytest.raises(ValueError):
        replace(row(), **{key: None})


@pytest.mark.parametrize("metric", ["edits", "wer", "", None, 3, []])
def test_invalid_metric(metric):
    with pytest.raises(ValueError, match="word_edits"):
        paired_error_bounds([row()], metric=metric)


def test_require_identity_and_population():
    with pytest.raises(ValueError, match="at least one"):
        paired_error_bounds(iter(()))
    with pytest.raises(TypeError, match="TranscriptPair"):
        paired_error_bounds([row(), None])
    for group in ["recording", "changed"]:
        with pytest.raises(ValueError, match="duplicate"):
            paired_error_bounds([row(), row(g=group)])


def test_immutable_and_no_content_in_diagnostics():
    marker = "do-not-log-me"
    pair = row((marker,), (), (), marker, marker)
    report = paired_error_bounds([pair])
    assert marker not in repr(pair) + repr(report)
    assert report.groups[0][0] == marker
    for obj, key in [(pair, "row_id"), (report, "metric"), (report.total, "rows")]:
        with pytest.raises(FrozenInstanceError):
            setattr(obj, key, "override")
    with pytest.raises(ValueError) as error:
        paired_error_bounds([pair, pair])
    assert marker not in str(error.value)
    with pytest.raises(ValueError) as error:
        replace(pair, reference=(marker + " ",))
    assert marker not in str(error.value)
