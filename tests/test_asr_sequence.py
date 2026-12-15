"""Aligned log probabilities and sparse, grouped speech preferences."""

import pytest
import torch
import torch.nn.functional as F

from myron.recipes.asr_sequence import asr_sequence_logprobs, asr_sequence_loss


def aligned():
    g = torch.Generator().manual_seed(60)
    y = torch.tensor(
        [[-100, -100, 2, 7, -100], [-100, -100, 7, -100, -100], [-100, -100, 0, 3, 7]]
    )
    h = torch.randn(3, 5, 11, generator=g)
    h[y == -100] = float("nan")
    w = torch.randn(19, 11, generator=g)
    w[8:] = float("nan")
    return {
        "hidden": h.requires_grad_(),
        "weight": w,
        "targets": y,
        "eot_id": 7,
        "prompt_length": 2,
        "chunk_size": 2,
    }


def candidates():
    # First and third utterances have choices, second is empty, final is a singleton.
    return {
        "logprobs": torch.tensor(
            [-4.0, -5.0, -8.0, -3.0, -7.0, -4.0, -2.0], requires_grad=True
        ),
        "word_edits": torch.tensor([4, 8, 11, 4, 9, 10, 2]),
        "owners": torch.tensor([2, 0, 0, 2, 0, 2, 3]),
        "slots": torch.tensor([1, 3, 2, 4, 0, 3, 0]),
        "shape": (4, 5),
        "edit_cap": 3,
    }


def preference(mode):
    if mode == "risk":
        return {"criterion": mode, "temperature": 1.3}
    args = {
        "criterion": mode,
        "anchor_logprobs": torch.tensor([-5.0, -5.0, -4.0, -3.0, -3.0, -4.0, -2.0]),
        "beta": 0.6,
    }
    if mode == "evidence":
        args.update(
            teacher_scores=torch.tensor([-4.0, -6.0, -7.0, -3.0, -3.0, -5.0, -3.0]),
            support_floor=0.06,
        )
    return args


def direct(x):
    # Independent enumeration. Include singletons and tied rows in the nonempty denominator.
    scores = x["logprobs"].double()
    blocks = []
    for owner in sorted(set(x["owners"].tolist())):
        index = torch.where(x["owners"] == owner)[0]
        cost = x["word_edits"][index].double()
        cost = (cost - cost.min()).clamp_max(x["edit_cap"])
        if x["criterion"] == "risk":
            blocks.append(
                (torch.softmax(scores[index] / x["temperature"], 0) * cost).sum()
            )
            continue
        q = scores - x["anchor_logprobs"].double()
        terms = []
        for i, a in enumerate(index):
            for j, b in enumerate(index):
                if cost[i] >= cost[j]:
                    continue
                weight = cost[j] - cost[i]
                if x["criterion"] == "evidence":
                    t = x["teacher_scores"].double()
                    w = x["support_floor"]
                    weight = weight * (w + (2 - 2 * w) * torch.sigmoid(t[a] - t[b]))
                terms.append(weight * F.softplus(-x["beta"] * (q[a] - q[b])))
        blocks.append(sum(terms, scores[index].sum() * 0) / max(1, len(terms)))
    return torch.stack(blocks).mean()


def test_aligned_projection_excludes_nonlexical_logits_and_padding():
    x = aligned()
    z = asr_sequence_logprobs(**x)
    target = x["targets"]
    ref = []
    for h, t in zip(x["hidden"], target):
        valid = t != -100
        ref.append(
            -F.cross_entropy(h[valid] @ x["weight"][:8].T, t[valid], reduction="sum")
        )
    torch.testing.assert_close(z, torch.stack(ref), atol=2e-6, rtol=1e-6)
    seed = torch.tensor([0.5, -4.0, 0.0])
    (a,) = torch.autograd.grad(z, x["hidden"], seed)
    (b,) = torch.autograd.grad(torch.stack(ref), x["hidden"], seed)
    assert a[target == -100].count_nonzero() == 0 and a[2].count_nonzero() == 0
    torch.testing.assert_close(a, b, atol=2e-6, rtol=1e-6)


@pytest.mark.parametrize("mode", ["risk", "relative", "evidence"])
@pytest.mark.parametrize("order", [list(range(7)), [3, 0, 6, 4, 5, 1, 2]])
def test_matches_sparse_group_enumeration(mode, order):
    inputs = {**candidates(), **preference(mode)}
    x = {k: v[order] if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
    actual = asr_sequence_loss(**x)
    ref = direct(x)
    torch.testing.assert_close(actual, ref.float(), atol=3e-7, rtol=1e-6)
    (left,) = torch.autograd.grad(actual * -2.5, x["logprobs"])
    (right,) = torch.autograd.grad(ref * -2.5, x["logprobs"])
    torch.testing.assert_close(left, right, atol=4e-7, rtol=1e-6)
    assert left[x["owners"] == 3].count_nonzero() == 0


@pytest.mark.parametrize("mode", ["risk", "relative", "evidence"])
def test_all_empty_lists_and_zero_sized_batch(mode):
    x = {**candidates(), **preference(mode)}
    for rows in (0, 5):
        h = torch.empty(0, 3, 4, requires_grad=True)
        p = asr_sequence_logprobs(
            h, torch.zeros(8, 4), torch.empty(0, 3, dtype=torch.long), eot_id=6
        )
        z = {k: v[:0] if isinstance(v, torch.Tensor) else v for k, v in x.items()}
        z.update(logprobs=p, shape=(rows, 5))
        loss = asr_sequence_loss(**z)
        (g,) = torch.autograd.grad(loss, h)
        assert loss.item() == 0 and g.shape == h.shape


@pytest.mark.parametrize("mode", ["risk", "relative", "evidence"])
def test_equal_costs_and_saturated_gaps(mode):
    x = {**candidates(), **preference(mode)}
    x["logprobs"] = torch.tensor(
        [-65000.0, -40000.0, -3.0, -50000.0, 0.0, -8.0, -4.0],
        dtype=torch.float16,
        requires_grad=True,
    )
    x["word_edits"].fill_(9)
    y = asr_sequence_loss(**x)
    assert y.item() == 0
    (g,) = torch.autograd.grad(y, x["logprobs"])
    assert g.count_nonzero() == 0


@pytest.mark.parametrize(
    "where",
    [
        "negative",
        "outside",
        "nonfinal",
        "early_eot",
        "hole",
        "prefix",
        "empty",
        "target_dtype",
        "shape",
        "head",
        "trainable",
        "nan",
        "tile",
        "negative_prefix",
        "bound",
    ],
)
def test_reject_malformed_sequences(where):
    x = aligned()
    if where == "negative":
        x["targets"][0, 2] = -1
    if where == "outside":
        x["targets"][0, 2] = 8
    if where == "nonfinal":
        x["targets"][0, 3] = 2
    if where == "early_eot":
        x["targets"][0, 2] = 7
    if where == "hole":
        x["targets"][2, 3] = -100
    if where == "prefix":
        x["targets"][1, 1] = 2
    if where == "empty":
        x["targets"][1, 2] = -100
    if where == "target_dtype":
        x["targets"] = x["targets"].int()
    if where == "shape":
        x["targets"] = x["targets"][:2]
    if where == "head":
        x["weight"] = x["weight"][:, :10]
    if where == "trainable":
        x["weight"].requires_grad_()
    if where == "nan":
        x["weight"][1, 3] = float("nan")
    if where == "tile":
        x["chunk_size"] = 0
    if where == "negative_prefix":
        x["prompt_length"] = -1
    if where == "bound":
        x["eot_id"] = 19
    with pytest.raises((ValueError, TypeError)):
        asr_sequence_logprobs(**x)


@pytest.mark.parametrize(
    "what",
    [
        "duplicate",
        "owner",
        "slot",
        "shape",
        "score_shape",
        "owner_type",
        "constant",
        "edit",
        "negative",
        "cap",
        "method",
        "grad_ref",
        "no_ref",
        "evidence",
        "nan_ref",
        "nan_score",
        "floor",
        "beta",
        "wrong_mode",
        "temperature",
    ],
)
def test_reject_malformed_training_list(what):
    x = {**candidates(), **preference("evidence")}
    if what == "duplicate":
        x["slots"][0] = 4
    if what == "owner":
        x["owners"][0] = -1
    if what == "slot":
        x["slots"][0] = 5
    if what == "shape":
        x["shape"] = (4, 0)
    if what == "score_shape":
        x["word_edits"] = x["word_edits"][1:]
    if what == "owner_type":
        x["owners"] = x["owners"].float()
    if what == "constant":
        x["teacher_scores"].requires_grad_()
    if what == "edit":
        x["word_edits"] = x["word_edits"].float() + 0.5
    if what == "negative":
        x["word_edits"][0] = -1
    if what == "cap":
        x["edit_cap"] = 0
    if what == "method":
        x["criterion"] = "unknown"
    if what == "grad_ref":
        x["anchor_logprobs"].requires_grad_()
    if what == "no_ref":
        x["anchor_logprobs"] = None
    if what == "evidence":
        x["teacher_scores"] = None
    if what == "nan_ref":
        x["anchor_logprobs"][0] = float("nan")
    if what == "nan_score":
        x["logprobs"] = x["logprobs"].detach().fill_(float("-inf"))
    if what == "floor":
        x["support_floor"] = 1.1
    if what == "beta":
        x["beta"] = 0.0
    if what == "wrong_mode":
        x["criterion"] = "relative"
    if what == "temperature":
        x = {**candidates(), **preference("risk"), "temperature": 0.0}
    with pytest.raises((ValueError, TypeError)):
        asr_sequence_loss(**x)


def test_sequence_gradient_reaches_shared_decoder_alongside_speech_teacher():
    from myron.recipes.asr_distill import asr_distillation_loss, asr_teacher_topk

    gen = torch.Generator().manual_seed(70)
    w = torch.randn(18, 6, generator=gen) / 3
    seq_in = torch.randn(3, 4, 6, generator=gen)
    ref_in = torch.randn(1, 4, 6, generator=gen)
    theta = torch.randn(6, 6, generator=gen, requires_grad=True)
    y = torch.tensor([[-100, 1, 2, 10], [-100, 3, 10, -100], [-100, 6, 2, 10]])
    gold = torch.tensor([[12, 1, 2, 10]])
    controls = torch.tensor([[True, False, False, False]])
    teacher = asr_teacher_topk(ref_in, w, gold, k=3, chunk_size=2)
    h = seq_in @ theta
    control_h = ref_in @ theta
    lp = asr_sequence_logprobs(h, w, y, eot_id=10, prompt_length=1, chunk_size=3)
    rank = asr_sequence_loss(
        lp,
        torch.tensor([3, 4, 6]),
        torch.zeros(3, dtype=torch.long),
        torch.tensor([2, 0, 1]),
        shape=(1, 3),
        criterion="risk",
        temperature=1.3,
    )
    supervision = asr_distillation_loss(
        control_h, w, gold, teacher, controls, torch.tensor([0.4]), chunk_size=2
    )
    reference = (
        (h @ w[:11].T)
        .log_softmax(-1)
        .gather(2, y.clamp_min(0).unsqueeze(-1))
        .squeeze(-1)
    )
    risk = (
        torch.softmax(reference.masked_fill(y == -100, 0).sum(1) / 1.3, 0)
        * torch.tensor([0.0, 1.0, 3.0])
    ).sum()
    gold_logp = (control_h @ w.T).log_softmax(-1)
    hard = -gold_logp.gather(2, gold.unsqueeze(-1)).squeeze(-1)
    prob = teacher.log_probs.exp()
    soft = -(gold_logp.gather(2, teacher.ids) * prob).sum(2)
    z = hard + 0.4 * (soft - hard * prob.sum(2).clamp_max(1))
    dense = z[~controls].mean() + 0.1 * z[controls].mean() + 0.075 * risk
    joint = supervision + 0.075 * rank
    torch.testing.assert_close(joint, dense, atol=2e-6, rtol=1e-6)
    (left,) = torch.autograd.grad(joint, theta, retain_graph=True)
    (right,) = torch.autograd.grad(dense, theta)
    torch.testing.assert_close(left, right, atol=4e-6, rtol=2e-6)


def test_uncapped_costs_preserve_float64_differences():
    x = {**candidates(), **preference("relative")}
    x["edit_cap"] = None
    x["logprobs"] = x["logprobs"].double().detach().requires_grad_()
    x["word_edits"][2] = 14
    target = direct({**x, "edit_cap": 1000})
    value = asr_sequence_loss(**x)
    torch.testing.assert_close(value, target, atol=1e-12, rtol=1e-12)
    torch.autograd.gradcheck(
        lambda v: asr_sequence_loss(**{**x, "logprobs": v}), x["logprobs"]
    )
