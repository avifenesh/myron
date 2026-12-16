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
assert ref.edit_count(["b", "c"], exact_alternatives=True) == 0
assert ref.edit_count(["b", "z"], exact_alternatives=True) == 2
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


def _constrained_oracle(words, spans, hyp):
    """Enumerate ordered placements. Use strict distance only in between."""

    def visit(start, offset, remaining):
        best = word_edit_count(words[start:], hyp[offset:])
        for i, span in enumerate(remaining):
            for variant in span.variants:
                for pos in range(offset, len(hyp) - len(variant) + 1):
                    end = pos + len(variant)
                    if tuple(hyp[pos:end]) == variant:
                        cost = word_edit_count(
                            words[start : span.start], hyp[offset:pos]
                        )
                        best = min(
                            best, cost + visit(span.end, end, remaining[i + 1 :])
                        )
        return best

    return visit(0, 0, spans)


@pytest.mark.parametrize("bad", [None, 0, 1, "yes", [], 0.0])
def test_exact_alternatives_is_a_strict_bool(bad):
    with pytest.raises(TypeError, match="exact_alternatives"):
        WordReference([]).edit_count([], exact_alternatives=bad)
    with pytest.raises(TypeError, match="exact_alternatives"):
        prepare_nbest_batch([_row("א")], ["א"], exact_alternatives=bad)


@pytest.mark.parametrize(
    "text,unrestricted,exact",
    [
        ("", 1, 2),
        ("cheese", 1, 2),
        ("ice", 1, 1),
        ("cream", 1, 1),
        ("icecream", 0, 0),
        ("ice cream", 0, 0),
        ("icecream !", 1, 1),
        ("icecream ! ?", 2, 2),
        ("! icecream ? ?", 3, 3),
        ("icecream icecream", 1, 1),
        ("Icecream", 1, 2),
    ],
)
def test_shorthand_requires_full_match_and_allows_terminal_insertions(
    text, unrestricted, exact
):
    graph = WordReference(
        ["ice", "cream"], [WordAlternatives(0, 2, [["icecream"], ["gelato"]])]
    )
    hyp = text.split()
    assert (
        graph.edit_count(hyp)
        == graph.edit_count(hyp, exact_alternatives=False)
        == unrestricted
    )
    assert graph.edit_count(hyp, exact_alternatives=True) == exact


def test_no_partial_credit_or_splicing_inside_a_reading():
    graph = WordReference(
        ["cupcake"], [WordAlternatives(0, 1, [["cup", "cake"], ["tea", "time"]])]
    )
    for x in ("cup time", "tea cake", "cup plate", "cup x cake"):
        hyp = x.split()
        assert graph.edit_count(hyp) == 1
        assert graph.edit_count(hyp, exact_alternatives=True) == len(hyp)
    assert (
        graph.edit_count(["cup", "cake", "tea", "time"], exact_alternatives=True) == 2
    )
    assert (
        graph.edit_count(["cup", "cake", "cup", "cake"], exact_alternatives=True) == 2
    )


def test_exact_against_enumerated_whole_match_placements():
    words = ("a", "b", "a", "b", "a")
    spans = [
        WordAlternatives(0, 2, [["x"], ["b", "b"]]),
        WordAlternatives(2, 3, [["x", "b"], ["a", "b"]]),
        WordAlternatives(4, 5, [["b", "x"], ["x"]]),
    ]
    graph = WordReference(words, spans)
    # Exercise canonical edits, adjacent jumps, a fixed gap, repeated tokens,
    # multiple ways to position the same phrase, and terminal insertions.
    for size in range(7):
        for hyp in itertools.product(("a", "b", "x"), repeat=size):
            expected = _constrained_oracle(words, spans, hyp)
            exact = graph.edit_count(hyp, exact_alternatives=True)
            assert graph.edit_count(hyp) <= exact <= word_edit_count(words, hyp)
            assert exact == expected


def test_exact_many_choices_and_empty_controls():
    words = tuple(str(i) for i in range(96))
    spans = [
        WordAlternatives(i, i + 2, [[str(i) + "x"]]) for i in range(0, len(words), 2)
    ]
    graph = WordReference(words, spans)
    compressed = [str(i) + "x" for i in range(0, len(words), 2)]
    assert graph.edit_count(compressed + ["!"], exact_alternatives=True) == 1
    assert graph.edit_count([], exact_alternatives=True) == len(words)
    assert graph.edit_count(["!"] * 48, exact_alternatives=True) == len(words)
    assert WordReference([]).edit_count(["a"], exact_alternatives=True) == 1
    assert WordReference(["a"]).edit_count([], exact_alternatives=True) == 1
    assert (
        WordReference(["a"], [WordAlternatives(0, 1, [["a"]])]).edit_count(
            ["a"], exact_alternatives=True
        )
        == 0
    )


def test_whole_match_costs_change_gradients_without_changing_input_policy():
    lists = [_row("ג", "ד", "א ב", "X"), _row("א")]
    refs = ["א ב", ""]
    marks = [[WordAlternatives(0, 2, [["ד"], ["X"]])], []]
    old = prepare_nbest_batch(lists, refs, reference_alternatives=marks)
    exact = prepare_nbest_batch(
        lists, refs, reference_alternatives=marks, exact_alternatives=True
    )
    plain = prepare_nbest_batch(lists, refs, exact_alternatives=True)
    assert plain.edits.tolist() == [[2, 2, 0, 2], [1, 0, 0, 0]]
    assert old.edits.tolist() == [[1, 0, 0, 0], [1, 0, 0, 0]]
    assert exact.edits.tolist() == [[2, 0, 0, 0], [1, 0, 0, 0]]
    assert exact.words.tolist() == old.words.tolist() == [2, 0]
    for attr in ("scores", "features", "valid"):
        assert torch.equal(getattr(old.inputs, attr), getattr(exact.inputs, attr))
        assert torch.equal(getattr(plain.inputs, attr), getattr(exact.inputs, attr))
    assert exact.inputs.valid.tolist() == [
        [True, True, True, False],
        [True, False, False, False],
    ]
    assert (
        AsrNBestRecipe([old], {}).resume_identity()
        != AsrNBestRecipe([exact], {}).resume_identity()
    )
    scores = (
        exact.inputs.scores.double()
        .masked_fill(~exact.inputs.valid, torch.nan)
        .requires_grad_()
    )
    loss = expected_word_edit_loss(scores, exact.edits, exact.inputs.valid)
    prob = scores[0, :3].softmax(0)
    want = torch.zeros_like(scores)
    want[0, :3] = prob[0] * (scores.new_tensor([1.0, 0.0, 0.0]) - prob)
    torch.testing.assert_close(loss, prob[0], rtol=1e-14, atol=1e-15)
    torch.testing.assert_close(
        torch.autograd.grad(loss, scores)[0], want, rtol=1e-14, atol=1e-15
    )
