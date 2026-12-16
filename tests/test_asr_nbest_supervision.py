"""Check eligible word-risk opportunities separately from realized gradients."""

from dataclasses import replace
from itertools import product

import pytest
import torch

from myron.asr_word_alternatives import WordAlternatives
from myron.recipes.asr_nbest import (
    AsrNBestRecipe,
    NBestBatch,
    NBestHypothesis,
    NBestInputs,
    NBestRescorer,
    NBestSupervision,
    expected_word_edit_loss,
    prepare_nbest_batch,
    summarize_nbest_supervision,
)


def batch(edits, valid=None):
    counts = torch.tensor(edits, dtype=torch.int64)
    mask = (
        torch.ones_like(counts, dtype=torch.bool)
        if valid is None
        else torch.tensor(valid, dtype=torch.bool)
    )
    scores = torch.zeros_like(counts, dtype=torch.float32)
    features = torch.arange(counts.numel(), dtype=torch.float32).view(*counts.shape, 1)
    return NBestBatch(
        NBestInputs(features, scores, mask),
        counts,
        torch.arange(1, counts.shape[0] + 1),
    )


def test_eligible_counts_and_singleton_offsets():
    a = batch(
        [[4, 0, 1], [1, 1, 2], [1, 6, 0], [3, 3, 3]],
        [[1, 0, 1], [1, 1, 0], [1, 1, 0], [1, 0, 0]],
    )
    b = replace(a, edits=torch.tensor([[6, -9, 3], [2, 2, 2], [1, 7, 0], [0, 0, 0]]))
    want = NBestSupervision(4, 10, 7, 3, 2, 1, 9, 6, 4, 1)
    assert summarize_nbest_supervision([a], compare_to=[b]) == want
    assert summarize_nbest_supervision([a]) == replace(
        want, changed_cost_rows=None, changed_relative_rows=None
    )
    assert summarize_nbest_supervision([a], compare_to=[a]) == replace(
        want, changed_cost_rows=0, changed_relative_rows=0
    )
    assert summarize_nbest_supervision([b], compare_to=[a]) == want


def test_stream_once_variable_width_and_no_input_mutation():
    a = batch([[4, 1, 2], [2, 2, 1]])
    b = batch([[0]])
    b = replace(b, words=torch.zeros_like(b.words))
    recipe = AsrNBestRecipe([a, b], {})
    old = recipe.resume_identity()
    expected = NBestSupervision(3, 3, 7, 2, 2, 2, 6, 2, 0, 0)
    assert (
        summarize_nbest_supervision(iter([a, b]), compare_to=iter([a, b])) == expected
    )
    assert recipe.resume_identity() == old
    joined = batch(
        [[4, 1, 2], [2, 2, 1], [0, -1, -1]], [[1, 1, 1], [1, 1, 1], [1, 0, 0]]
    )
    joined = replace(joined, words=torch.tensor([1, 2, 0]))
    assert summarize_nbest_supervision([joined], compare_to=[joined]) == expected


def test_silence_counts_without_a_word_rate():
    a = batch([[0], [2]])
    a = replace(a, words=torch.zeros_like(a.words))
    assert summarize_nbest_supervision([a]) == NBestSupervision(
        2, 0, 2, 0, 0, 0, 2, 2, None, None
    )


def test_real_builder_excludes_protected_incomplete_and_duplicate_alternatives():
    def h(text, complete=True):
        return NBestHypothesis(text, -1.0, (0.0,), complete)

    rows = [[h("תומר"), h("תמר"), h("תמר"), h("תמיר", False), h("Tamar")], [h("")]]
    refs = ["Tamar", ""]
    old = prepare_nbest_batch(rows, refs)
    assert old.inputs.valid.tolist() == [
        [True, True, False, False, False],
        [True, False, False, False, False],
    ]
    marks = [[WordAlternatives(0, 1, [("תמר",)])], []]
    new = prepare_nbest_batch(
        rows, refs, reference_alternatives=marks, exact_alternatives=True
    )
    assert summarize_nbest_supervision([old], compare_to=[new]) == NBestSupervision(
        2, 1, 3, 1, 0, 0, 1, 1, 1, 1
    )
    assert summarize_nbest_supervision([new]).improvable_rows == 1
    assert summarize_nbest_supervision([new]).oracle_edits == 0


def test_ignores_padding_and_invalid_cost_changes():
    a = batch([[7, 1, 0], [6, -1, 5]], [[1, 1, 0], [1, 0, 1]])
    inactive = ~a.inputs.valid

    def noise(value):
        return replace(
            a,
            inputs=replace(
                a.inputs,
                scores=a.inputs.scores.masked_fill(inactive, value),
                features=a.inputs.features.masked_fill(inactive.unsqueeze(-1), value),
            ),
            edits=a.edits.masked_fill(inactive, -5),
        )

    left, right = noise(float("nan")), noise(float("inf"))
    expected = NBestSupervision(2, 3, 4, 2, 2, 2, 13, 6, 0, 0)
    assert summarize_nbest_supervision([left], compare_to=[right]) == expected
    assert summarize_nbest_supervision([a], compare_to=[right]) == expected


def test_exact_above_float_and_corpus_integer_ranges():
    big = torch.iinfo(torch.int64).max
    a = batch([[big, big - 1], [big, big - 1]])
    a = replace(a, words=torch.tensor([big, big]))
    b = replace(a, edits=torch.tensor([[1, 0], [2, 0]], dtype=torch.int32))
    assert summarize_nbest_supervision([a], compare_to=[b]) == NBestSupervision(
        2, 2 * big, 4, 2, 2, 2, 2 * big, 2 * (big - 1), 2, 1
    )
    assert summarize_nbest_supervision([b], compare_to=[a]).changed_relative_rows == 1


def test_exhaustive_two_and_three_member_lists_vs_actual_gradient():
    costs = list(product(range(3), repeat=3))
    cases = list(product(costs, costs, [(1, 0, 1), (1, 1, 1)]))
    a = batch([x for x, y, m in cases], [m for x, y, m in cases])
    b = replace(a, edits=torch.tensor([y for x, y, m in cases]))
    report = summarize_nbest_supervision([a], compare_to=[b])
    delta = [
        {u - v for u, v, take in zip(x, y, m, strict=True) if take} for x, y, m in cases
    ]
    assert report.changed_cost_rows == sum(z != {0} for z in delta)
    assert report.changed_relative_rows == sum(len(z) > 1 for z in delta)
    assert report.oracle_edits == sum(
        min(u for u, take in zip(x, m, strict=True) if take) for x, _, m in cases
    )
    scores = (
        torch.tensor([0.0, -0.25, -1.25], dtype=torch.float64)
        .repeat(len(cases), 1)
        .requires_grad_()
    )
    for temperature in (0.7, 1.0, 3.0):

        def grad(data, temp=temperature):
            loss = expected_word_edit_loss(
                scores, data.edits, data.inputs.valid, temperature=temp
            )
            return torch.autograd.grad(loss, scores)[0]

        left, right = grad(a), grad(b)
        assert (left[~a.inputs.valid] == 0).all()
        assert (left.abs().amax(1) > 1e-12).sum() == report.varying_rows
        assert ((left - right).abs().amax(1) > 1e-12).tolist() == [
            len(z) > 1 for z in delta
        ]


def test_identical_features_do_not_guarantee_learning():
    a = batch([[1, 0]])
    a = replace(a, inputs=replace(a.inputs, features=torch.ones((1, 2, 1))))
    report = summarize_nbest_supervision([a])
    assert report.varying_rows == report.improvable_rows == 1
    head = NBestRescorer(1)
    loss = expected_word_edit_loss(head(a.inputs), a.edits, a.inputs.valid)
    assert torch.autograd.grad(loss, head.residual.weight)[0].eq(0).all()


@pytest.mark.parametrize(
    "field", ["scores", "features", "valid", "words", "beam", "rows"]
)
def test_two_labelings_reject_misalignment(field):
    a = batch([[1, 0], [1, 1]])
    b = batch([[1, 0], [1, 1]])
    if field == "scores":
        b.inputs.scores[0, 1] = -1
    elif field == "features":
        b.inputs.features[0, 1, 0] += 1
    elif field == "valid":
        b.inputs.valid[1, 1] = False
    elif field == "words":
        b.words[0] += 1
    elif field == "beam":
        b = batch([[1], [1]])
    else:
        b = batch([[1, 0]])
    with pytest.raises(ValueError, match="aligned"):
        summarize_nbest_supervision([a], compare_to=[b])


@pytest.mark.parametrize(
    "field",
    [
        "mask",
        "negative",
        "words",
        "edits",
        "shape",
        "features",
        "nan",
        "winner",
        "cpu",
        "gradient",
    ],
)
def test_input_contract(field):
    a = batch([[2, 1]])
    b = a.inputs
    if field == "mask":
        b.valid[0, 0] = False
    elif field == "negative":
        a.edits[0, 0] = -1
    elif field == "words":
        a.words[0] = -1
    elif field == "edits":
        a = replace(a, edits=a.edits.float())
    elif field == "shape":
        a = replace(a, edits=a.edits[0])
    elif field == "features":
        a = replace(a, inputs=replace(b, features=b.features[:, :, :0]))
    elif field == "nan":
        b.features[0, 1, 0] = torch.nan
    elif field == "winner":
        b.scores[0, 1] = 1
    elif field == "cpu":
        a = replace(a, inputs=replace(b, valid=b.valid.to("meta")))
    else:
        b.scores.requires_grad_()
    with pytest.raises(ValueError):
        summarize_nbest_supervision([a])
    with pytest.raises(ValueError):
        summarize_nbest_supervision([batch([[2, 1]])], compare_to=[a])


def test_mismatched_streams_and_feature_width():
    a = batch([[2, 1]])
    with pytest.raises(ValueError, match="empty"):
        summarize_nbest_supervision([])
    for left, right in (([], [a]), ([a], []), ([a, a], [a])):
        with pytest.raises(ValueError):
            summarize_nbest_supervision(iter(left), compare_to=iter(right))
    with pytest.raises(TypeError):
        summarize_nbest_supervision([a], compare_to=[None])
    wider = replace(
        a, inputs=replace(a.inputs, features=a.inputs.features.repeat(1, 1, 2))
    )
    with pytest.raises(ValueError):
        summarize_nbest_supervision([a, wider])
