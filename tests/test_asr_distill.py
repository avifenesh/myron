"""Independent dense supervision and safeguards for the speech decoder."""

from dataclasses import replace

import pytest
import torch

from myron.recipes.asr_distill import asr_distillation_loss, asr_teacher_topk


def inputs():
    gen = torch.Generator().manual_seed(1215)
    student = torch.randn(3, 6, 13, generator=gen).requires_grad_()
    teacher = torch.randn(3, 6, 13, generator=gen)
    weight = torch.randn(23, 13, generator=gen) * 0.3
    labels = torch.tensor(
        [[2, -100, 17, 13, 7, -100], [4, -100, 2, 3, -100, -100], [8] + [-100] * 5]
    )
    controls = torch.zeros_like(labels, dtype=torch.bool)
    controls[:, 0] = True
    mass = torch.tensor([0.58, 0.4, 0.4])
    return student, teacher, weight, labels, controls, mass


def batch():
    student, teacher, weight, labels, control, mass = inputs()
    sparse = asr_teacher_topk(teacher, weight, labels, k=8, chunk_size=3)
    return {
        "hidden": student,
        "weight": weight,
        "targets": labels,
        "teacher": sparse,
        "control": control,
        "teacher_mass": mass,
    }


def dense_ref(x, scale=0.1):
    h, w, labels, teaching = x["hidden"], x["weight"], x["targets"], x["teacher"]
    keep = labels != -100
    switches = x["control"][keep]
    logits = (h[keep] @ w.T).float()
    gold = labels[keep]
    top_p = teaching.log_probs[keep].exp()
    soften = x["teacher_mass"][:, None].expand_as(labels)[keep]
    soft = torch.zeros_like(logits)
    soft.scatter_add_(1, teaching.ids[keep], soften[:, None] * top_p)
    soft[torch.arange(len(gold)), gold] += 1 - soften * top_p.sum(1).clamp_max(1)
    row_loss = -(soft * logits.log_softmax(-1)).sum(1)
    return (
        row_loss[~switches].sum() / max(int((~switches).sum()), 1)
        + scale * row_loss[switches].mean()
    )


def compare(x, control_weight=0.1):
    ref = dense_ref(x, control_weight)
    loss = asr_distillation_loss(**x, control_weight=control_weight, chunk_size=3)
    torch.testing.assert_close(loss, ref, rtol=0, atol=2e-5)
    (grad,) = torch.autograd.grad(-1.73 * loss, x["hidden"])
    (exact,) = torch.autograd.grad(-1.73 * ref, x["hidden"])
    assert not grad[x["targets"] == -100].count_nonzero()
    assert torch.isfinite(grad).all()
    torch.testing.assert_close(grad, exact, atol=2e-6, rtol=2e-5)


def test_aligned_teacher_and_no_second_shift():
    _, teacher, weight, labels, _, _ = inputs()
    keep = labels != -100
    teacher[~keep] = torch.nan
    item = asr_teacher_topk(teacher, weight, labels, k=8, chunk_size=3)
    pp, ii = (teacher[keep] @ weight.T).log_softmax(-1).topk(8)
    assert torch.equal(item.ids[keep], ii)
    torch.testing.assert_close(item.log_probs[keep], pp)
    assert (item.ids[~keep] == -1).all()
    assert not item.log_probs.requires_grad


@pytest.mark.parametrize("control_weight", [0.0, 0.1, 1.0])
def test_sparse_reference_matches_dense_nonuniform_mixture(control_weight):
    x = batch()
    x["hidden"].data[x["targets"] == -100] = torch.nan
    x["targets"][0, 2] = x["teacher"].ids[0, 2, 4]
    x["targets"][1, 3] = x["teacher"].ids[1, 3, 0]
    compare(x, control_weight)


@pytest.mark.parametrize("mass", [0.0, 0.4, 1.0])
def test_full_support_with_sharp_teacher_and_roundoff(mass):
    x = batch()
    x["teacher_mass"].fill_(mass)
    teacher = inputs()[1] * 300
    v = len(x["weight"])
    x["teacher"] = asr_teacher_topk(teacher, x["weight"], x["targets"], k=v)
    # Rounding at the boundary of unit mass must respect the clamped hard term.
    x["teacher"].log_probs[..., 0].add_(8e-7)
    compare(x)


@pytest.mark.parametrize("scale", [0.0, 0.1])
def test_controls_only_preserve_original_normalization(scale):
    x = batch()
    x["targets"] = x["targets"][:, :1]
    x["control"] = x["control"][:, :1]
    x["hidden"] = x["hidden"][:, :1]
    x["teacher"] = asr_teacher_topk(inputs()[1][:, :1], x["weight"], x["targets"], k=1)
    compare(x, scale)


def test_tied_support_preserves_mass_without_index_assumptions():
    x = batch()
    x["teacher"] = asr_teacher_topk(inputs()[1] * 0, x["weight"], x["targets"])
    assert torch.allclose(
        x["teacher"].log_probs[x["targets"] != -100].exp(), torch.tensor(1 / 23.0)
    )
    compare(x)


@pytest.mark.parametrize(
    "field",
    [
        "duplicate",
        "high_id",
        "low_id",
        "overfull",
        "nan",
        "underflow",
        "unaligned",
        "fractional",
        "support_grad",
        "unmasked",
    ],
)
def test_invalid_support(field):
    x = batch()
    item = x["teacher"]
    if field == "duplicate":
        item.ids[0, 0, 1] = item.ids[0, 0, 0]
    elif field == "high_id":
        item.ids[0, 0, 2] = 23
    elif field == "low_id":
        item.ids[0, 0, 2] = -1
    elif field == "nan":
        item.log_probs[1, 2, 0] = torch.nan
    elif field == "overfull":
        item.log_probs[1, 2] = -0.1
    elif field == "underflow":
        item.log_probs[0, 0] = -200.0
    elif field == "fractional":
        x["teacher"] = replace(item, ids=item.ids.float())
    elif field == "unaligned":
        x["teacher"] = replace(item, ids=item.ids[:, 1:])
    elif field == "unmasked":
        x["targets"][0, 1] = 10
    else:
        item.log_probs.requires_grad_()
    with pytest.raises((ValueError, TypeError)):
        asr_distillation_loss(**x)


@pytest.mark.parametrize(
    "field",
    [
        "ctrl_duplicate",
        "ctrl_missing",
        "ctrl_ignored",
        "ctrl_dtype",
        "frozen",
        "hidden",
        "mass",
        "mass_grad",
        "mix",
        "gold",
        "rank",
        "control_weight",
        "tile",
        "nan",
    ],
)
def test_invalid_batch(field):
    x = batch()
    if field == "ctrl_duplicate":
        x["control"][0, 2] = True
    elif field == "ctrl_missing":
        x["control"][0, 0] = False
    elif field == "ctrl_ignored":
        x["control"][0, 1] = True
    elif field == "ctrl_dtype":
        x["control"] = x["control"].long()
    elif field == "frozen":
        x["weight"].requires_grad_()
    elif field == "hidden":
        x["hidden"] = x["hidden"][..., :-1]
    elif field == "mass":
        x["teacher_mass"][1] = -1.0
    elif field == "mass_grad":
        x["teacher_mass"].requires_grad_()
    elif field == "mix":
        x["teacher_mass"] = x["teacher_mass"][:, None]
    elif field == "gold":
        x["targets"][0, 0] = -3
    elif field == "rank":
        x["targets"] = x["targets"][0]
    elif field == "control_weight":
        x["control_weight"] = float("inf")
    elif field == "tile":
        x["chunk_size"] = 0
    else:
        x["hidden"].data[0, 0, 0] = torch.nan
    with pytest.raises((ValueError, TypeError)):
        asr_distillation_loss(**x)


@pytest.mark.parametrize(
    "failure", ["attached", "too_many", "tile", "bad_target", "nonfinite"]
)
def test_bad_teacher(failure):
    _, teacher, weight, labels, _, _ = inputs()
    if failure == "attached":
        teacher.requires_grad_()
    elif failure == "bad_target":
        labels[0, 0] = 23
    elif failure == "nonfinite":
        teacher[0, 0] = torch.nan
    with pytest.raises((ValueError, TypeError)):
        asr_teacher_topk(
            teacher,
            weight,
            labels,
            k=24 if failure == "too_many" else 1,
            chunk_size=-1 if failure == "tile" else 128,
        )
