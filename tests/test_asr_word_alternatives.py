"""Position-specific reference choices, exact raw costs and supervision isolation."""

from __future__ import annotations

import itertools
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from myron.asr_word_alternatives import WordAlternatives, WordReference
from myron.recipes.asr_nbest import (
    AsrNBestRecipe,
    NBestHypothesis,
    expected_word_edit_loss,
    prepare_nbest_batch,
)
from myron.recipes.audio_mm import word_edit_count


def test_no_torch_dependency():
    root = Path(__file__).resolve().parents[1]
    code = """
from pathlib import Path
import sys
class NoTorch:
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] == "torch":
            raise ModuleNotFoundError("torch blocked", name="torch")
sys.meta_path.insert(0, NoTorch())
sys.path.insert(0, str(Path.cwd()))
from myron import asr_word_alternatives as w
assert Path(w.__file__).resolve() == Path.cwd() / "myron/asr_word_alternatives.py"
ref = w.WordReference(["a"], [w.WordAlternatives(0, 1, [["b", "c"]])])
assert ref.edit_count(["b", "c"]) == 0
assert "torch" not in sys.modules
"""
    subprocess.run([sys.executable, "-IB", "-c", code], cwd=root, check=True)


@pytest.mark.parametrize(
    "bad", ["abc", "", b"abc", bytearray(b"abc"), None, 2, {"abc"}, iter([])]
)
def test_no_strings_bytes_or_non_sequences(bad):
    with pytest.raises(TypeError):
        WordReference(bad)
    with pytest.raises(TypeError):
        WordReference([]).edit_count(bad)
    with pytest.raises(TypeError):
        WordReference(["a"], bad)
    with pytest.raises(TypeError):
        WordAlternatives(0, 1, bad)
    with pytest.raises(TypeError):
        WordAlternatives(0, 1, [bad])
    if bad is None:  # Top-level None requests literal scoring.
        assert (
            prepare_nbest_batch(
                [_row("א")], ["א"], reference_alternatives=None
            ).edits.item()
            == 0
        )
    else:
        with pytest.raises(TypeError):
            prepare_nbest_batch([_row("א")], ["א"], reference_alternatives=bad)


@pytest.mark.parametrize("bad", ["", "  ", "\t", 3, [], b"word", None])
def test_reject_invalid_tokens(bad):
    with pytest.raises(ValueError):
        WordReference([bad])
    with pytest.raises(ValueError):
        WordReference([]).edit_count([bad])
    with pytest.raises(ValueError):
        WordAlternatives(0, 1, [["ok"], [bad]])


@pytest.mark.parametrize("start,end", [(-1, 1), (0, 0), (1, 1), (2, 1)])
def test_reject_bad_span(start, end):
    with pytest.raises(ValueError):
        WordAlternatives(start, end, [["x"]])


@pytest.mark.parametrize("start,end", [(False, 1), (0, True), (0, 1.0), ("0", 1)])
def test_endpoints_are_integer_positions(start, end):
    with pytest.raises(TypeError):
        WordAlternatives(start, end, [["x"]])


@pytest.mark.parametrize("variants", [[], [[]], [["a"], []]])
def test_no_optional_deletions(variants):
    with pytest.raises(ValueError):
        WordAlternatives(0, 1, variants)


@pytest.mark.parametrize(
    "spans", [[(0, 4)], [(0, 1), (0, 1)], [(0, 2), (1, 3)], [(1, 2), (0, 1)]]
)
def test_reject_outside_overlapping_and_unsorted(spans):
    choices = [WordAlternatives(i, j, [["x"]]) for i, j in spans]
    with pytest.raises(ValueError):
        WordReference(["a", "b", "c"], choices)


def test_require_a_row_per_reference_and_spans_per_row():
    for bad in ([], [[], []]):
        with pytest.raises(ValueError):
            prepare_nbest_batch([_row("א")], ["א"], reference_alternatives=bad)
    for bad in ([""], [b""], [[("x", "y")]], [None]):
        with pytest.raises(TypeError):
            prepare_nbest_batch([_row("א")], ["א"], reference_alternatives=bad)
    with pytest.raises(TypeError):
        prepare_nbest_batch(
            [_row("א")], ["א"], tokenize=lambda x: x, reference_alternatives=[[]]
        )
    with pytest.raises(ValueError):
        prepare_nbest_batch(
            [_row("א")],
            [""],
            reference_alternatives=[[WordAlternatives(0, 1, [["x"]])]],
        )


def test_fork_only_at_complete_phrases_and_snapshot_inputs():
    words = ["a", "b", "c"]
    variants = [["d", "e"], ["x"], ["x"], ["a", "b"]]
    span = WordAlternatives(0, 2, variants)
    variants[0][1] = "b"
    choices = [span]
    graph = WordReference(words, choices)
    choices.clear()
    words.clear()
    for hyp in ("a b c", "d e c", "x c"):
        assert graph.edit_count(hyp.split()) == 0
    for hyp in ("d b c", "a e c", "d c", "e c", "c"):
        assert graph.edit_count(hyp.split()) == 1
    assert graph.edit_count([]) == 2
    assert graph.edit_count(["x"] * 12) == 11


def test_exact_minimum_across_adjacent_and_separated_spans():
    graph = WordReference(
        "p א b c d א".split(),
        [
            WordAlternatives(1, 2, [["b", "c"], ["c"]]),
            WordAlternatives(2, 4, [["א"]]),
            WordAlternatives(5, 6, [["א", "b"]]),
        ],
    )
    paths = [
        ("p", *a, *b, "d", *c)
        for a, b, c in itertools.product(
            [("א",), ("b", "c"), ("c",)], [("b", "c"), ("א",)], [("א",), ("א", "b")]
        )
    ]
    for size in range(5):
        for hyp in itertools.product(("p", "א", "b", "c", "d"), repeat=size):
            assert graph.edit_count(hyp) == min(
                word_edit_count(path, hyp) for path in paths
            )
    for path in paths:
        assert graph.edit_count(path) == 0


def test_many_independent_choices_and_uncapped_insertions():
    words = [str(i) for i in range(60)]
    choices = [WordAlternatives(i, i + 1, [[w, "+"]]) for i, w in enumerate(words)]
    graph = WordReference(words, choices)
    hyp = [part for i, w in enumerate(words) for part in ([w] if i % 2 else [w, "+"])]
    assert graph.edit_count(hyp) == 0
    assert graph.edit_count(["!"] + hyp + ["?", "?"]) == 3
    assert graph.edit_count(words) == 0
    assert graph.edit_count([]) == 60
    assert WordReference([]).edit_count(words) == 60


def _row(*texts):
    return [NBestHypothesis(t, -float(i), (float(i),)) for i, t in enumerate(texts)]


def test_a_split_spelling_is_not_global_and_costs_enter_resume_identity():
    lists = [_row("שער שער", "שער כניסה שער", "שער שער כניסה")]
    refs = ["שער שער"]
    plain = prepare_nbest_batch(lists, refs)
    empty = prepare_nbest_batch(lists, refs, reference_alternatives=[[]])
    annotated = prepare_nbest_batch(
        lists,
        refs,
        reference_alternatives=[[WordAlternatives(0, 1, [["שער", "כניסה"]])]],
    )
    assert annotated.inputs.valid.all()
    assert plain.edits.tolist() == empty.edits.tolist() == [[0, 1, 1]]
    assert annotated.edits.tolist() == [[0, 0, 1]]
    assert annotated.words.tolist() == [2]

    def identity(batch):
        return AsrNBestRecipe([batch], {"dev": [batch]}).resume_identity()

    assert identity(plain) == identity(empty) != identity(annotated)


def test_exact_custom_tokenization_and_literal_case():
    lists = [_row("a+b"), _row("foo"), _row("FOO")]
    batch = prepare_nbest_batch(
        lists,
        ["z+y", "A", "A"],
        tokenize=lambda s: s.split("+"),
        reference_alternatives=[
            [WordAlternatives(0, 2, [["a", "b"]])],
            [WordAlternatives(0, 1, [["foo"]])],
            [WordAlternatives(0, 1, [["foo"]])],
        ],
    )
    assert batch.words.tolist() == [2, 1, 1]
    assert batch.edits.tolist() == [[0], [0], [1]]


def test_reference_cannot_admit_protected_incomplete_duplicate_or_padded_choices():
    lists = [_row("שם ב", "שם א", "שם X", "שם א", "שם ג"), _row("א ב ג ד"), _row("")]
    lists[0][-1] = NBestHypothesis("שם ג", -4.0, (4.0,), complete=False)
    refs = ["שם X", "", ""]
    plain = prepare_nbest_batch(lists, refs)
    batch = prepare_nbest_batch(
        lists, refs, reference_alternatives=[[WordAlternatives(1, 2, [["א"]])], [], []]
    )
    for field in ("features", "scores", "valid"):
        assert torch.equal(getattr(plain.inputs, field), getattr(batch.inputs, field))
    assert batch.inputs.valid.tolist() == [
        [True, True, False, False, False],
        [True, False, False, False, False],
        [True, False, False, False, False],
    ]
    assert batch.edits.tolist() == [[1, 0, 0, 0, 1], [4, 0, 0, 0, 0], [0, 0, 0, 0, 0]]
    assert torch.equal(batch.words, plain.words)
    scores = (
        batch.inputs.scores.double()
        .masked_fill(~batch.inputs.valid, torch.nan)
        .requires_grad_()
    )
    loss = expected_word_edit_loss(
        scores, batch.edits, batch.inputs.valid, temperature=0.7
    )
    oracle = (scores[0, :2] / 0.7).softmax(0)[0] / 3
    torch.testing.assert_close(loss, oracle, rtol=1e-14, atol=1e-15)
    actual = torch.autograd.grad(loss, scores)[0]
    expected = torch.autograd.grad(oracle, scores)[0]
    torch.testing.assert_close(actual, expected, rtol=1e-14, atol=1e-15)
    assert actual[~batch.inputs.valid].eq(0).all()
