import pytest
import torch

from myron.tether.flash_distill import (
    calibrate_head, eligible_first, first_proposal_loss, fit, objective, overlap, shortlist_targets, soft_targets,
    split_rows,
)


def test_first_proposal_loss_matches_probability_intersection_and_window_weighting():
    logits = torch.tensor([[[.7, .3], [.9, .1]], [[.7, .3], [.5, .5]]]).log().requires_grad_()
    targets = torch.tensor([[[.2, .55], [.6, .4]], [[.2, .55], [.2, .8]]])
    first = torch.tensor([True, False])
    loss = first_proposal_loss(logits, targets, first)
    expected = -.25 * (.2 * logits[0, 0, 0] + .55 * logits[0, 0, 1]) - .5
    torch.testing.assert_close(loss, expected)
    loss.backward()
    torch.testing.assert_close(logits.grad[0, 0], 2 * logits.grad[1, 0])
    assert logits.grad[0, 0, 0] > 0 and logits.grad[:, 1].count_nonzero() == 0
    assert first_proposal_loss(logits.detach() - logits.grad, targets, first) < loss


def test_first_proposal_gate_requires_both_windows_and_preserves_later_positions(tmp_path):
    baseline = dict(first_overlap=.45, early_overlap=.31, prefix_mass=1.72)
    candidate = dict(first_overlap=.47, early_overlap=.33, prefix_mass=1.72)
    assert eligible_first(candidate, baseline)
    for changes in (dict(first_overlap=.459), dict(early_overlap=.319), dict(prefix_mass=1.719)):
        assert not eligible_first(dict(candidate, **changes), baseline)
    with pytest.raises(ValueError, match="separate output"):
        fit(tmp_path / "base", tmp_path, verify=False, epochs=1, single_from=tmp_path)


def test_temperature_trials_use_the_stored_head_and_preserve_every_parameter():
    from myron.tether.flash import FlashTether

    model = FlashTether(torch.arange(3), hidden=4, width=6).bfloat16()
    before = {k: w.clone() for k, w in model.state_dict().items()}
    temps = (1., .7, .5, 1.3)
    trials = iter(zip(temps, [.4, .43, .45, .41], [1.6, 1.61, 1.59, 1.62], strict=True))

    def evaluate():
        t, overlap_score, mass = next(trials)
        assert torch.equal(model.head.weight, (before["head.weight"].float() / t).bfloat16())
        return dict(first_overlap=overlap_score, prefix_mass=mass)

    result = calibrate_head(model, evaluate, temps)
    assert result["passed"] and result["selected"] == .7
    assert all(torch.equal(before[k], w) for k, w in model.state_dict().items())
    with pytest.raises(ValueError, match="development"):
        fit(None, None, verify=True, epochs=0, calibrate=True)


def test_temperature_rejects_small_gains_and_restores_on_failure():
    from myron.tether.flash import FlashTether

    model = FlashTether(torch.arange(3), hidden=4, width=6).bfloat16()
    source = model.head.weight.detach().clone()
    scores = iter([.4, .405, .4, float("nan")])

    def evaluate():
        return dict(first_overlap=next(scores), prefix_mass=1.5)

    assert not calibrate_head(model, evaluate, (1., .8))["passed"]
    with pytest.raises(ValueError, match="metric"):
        calibrate_head(model, evaluate, (1., .5))
    assert torch.equal(model.head.weight, source)
    for temps in ((.8,), (1., 0.), (1., float("nan"))):
        with pytest.raises(ValueError, match="temperature"):
            calibrate_head(model, evaluate, temps)


def test_min_p_before_truncation_preserves_missing_mass():
    logits = torch.tensor([[1., .5, .25, .001]]).log()
    ids, p = soft_targets(logits, keep=2)
    assert ids.tolist() == [[0, 1]]
    torch.testing.assert_close(p, torch.tensor([[4/7, 2/7]]))
    assert p.sum() < 1
    _, full = soft_targets(logits, keep=4)
    torch.testing.assert_close(full.sum(), torch.tensor(1.))


def test_overlap_credits_only_accepted_replay_prefixes():
    logits = torch.tensor([[[.6, .4], [.25, .75], [.5, .5]]]).log()
    ids = torch.tensor([[[1, 2], [0, 1], [1, 0]]], dtype=torch.int32)
    p = torch.tensor([[[.8, .2], [.4, .6], [.7, .3]]])
    observed = torch.tensor([[1, 0, 0]])
    inverse = torch.tensor([0, 1, -1])
    alpha, progress = overlap(logits, ids, p, observed, inverse, serving=True)
    torch.testing.assert_close(alpha, torch.tensor([[.4, .85, .8]]))
    torch.testing.assert_close(progress, torch.tensor([1+.4+.4*.85+.4*.25*.8]))
    observed[0, 0] = 2
    _, shorter = overlap(logits, ids, p, observed, inverse)
    torch.testing.assert_close(shorter, torch.tensor([1.4]))
    scores = logits.clone().requires_grad_()
    objective(scores, ids, p, observed, inverse).backward()
    assert scores.grad.isfinite().all() and scores.grad[0, 0].abs().sum() > 0
    observed[0, 0] = 0
    scores.grad = None
    objective(scores, ids, p, observed, inverse).backward()
    assert scores.grad[0, 1:].count_nonzero() == 0


def test_serving_cutoff_ties_and_missing_vocabulary():
    logits = torch.zeros(1, 1, 70)
    inverse = torch.cat((torch.arange(70), torch.tensor([-1])))
    ids = torch.tensor([[[0, 63, 64, 70]]])
    labels = torch.tensor([[[.2, .3, .4, .1]]])
    seen = torch.tensor([[0]])
    alpha, _ = overlap(logits, ids, labels, seen, inverse, serving=True)
    torch.testing.assert_close(alpha, torch.tensor([[2/64]]))
    logits[0, 0, 0] = 10.
    alpha, _ = overlap(logits, ids, labels, seen, inverse, serving=True)
    torch.testing.assert_close(alpha, torch.tensor([[.2]]))


def test_selection_uses_disjoint_prompt_rows():
    rows = torch.arange(512).repeat_interleave(3)
    meta = dict(dev_rows=48, test_rows=48, train_rows=416)
    train, dev, test = [set(rows[split_rows(rows, meta, k)].tolist()) for k in ("train", "dev", "verify")]
    assert train == set(range(96, 512))
    assert dev == set(range(48))
    assert test == set(range(48, 96))


def test_soft_objective_moves_mass_toward_teacher_without_training_on_absent_ids():
    scores = torch.zeros(3, 1, 5, requires_grad=True)
    ids = torch.tensor([[[3, 4, 5]], [[3, 1, 5]], [[3, 1, 5]]])
    target = torch.tensor([[[.78, .17, .05]]]).expand(3, -1, -1)
    inverse = torch.tensor([0, 1, 2, 3, 4, -1])
    observed = torch.full((3, 1), 3)
    before = objective(scores, ids, target, observed, inverse)
    before.backward()
    assert (scores.grad[:, :, 3] < 0).all()
    assert (scores.grad[:, :, 0] > 0).all()
    after = objective(scores.detach() - scores.grad, ids, target, observed, inverse)
    assert after < before


def test_sparse_overlap_agrees_with_dense_probability_intersection():
    g = torch.Generator().manual_seed(1220)
    target = torch.randn(11, 3, 113, generator=g)
    draft = torch.randn(11, 3, 87, generator=g)
    vocab = torch.randperm(113, generator=g)[:87].sort().values
    inverse = torch.full((113,), -1)
    inverse[vocab] = torch.arange(87)
    actual = torch.randint(0, 113, (11, 3), generator=g)
    ids, p = soft_targets(target, keep=113)
    alpha, progress = overlap(draft, ids, p, actual, inverse, serving=True)
    dense_p = target.softmax(-1)
    dense_p[dense_p < .005 * dense_p.amax(-1, keepdim=True)] = 0.
    dense_p /= dense_p.sum(-1, keepdim=True)
    q = torch.zeros_like(dense_p)
    q[:, :, vocab] = draft.softmax(-1)
    q[q < q.topk(64, dim=-1).values[..., -1:]] = 0.
    q[q < .005 * q.amax(-1, keepdim=True)] = 0.
    q /= q.sum(-1, keepdim=True)
    shared = torch.minimum(q, dense_p)
    torch.testing.assert_close(alpha, shared.sum(-1))
    step = shared.gather(-1, actual[..., None]).squeeze(-1)
    torch.testing.assert_close(progress, 1 + alpha[:, 0] + step[:, 0] * (alpha[:, 1] + step[:, 1] * alpha[:, 2]))


def test_complete_shortlist_recovers_tail_and_matches_sparse_gradients():
    g = torch.Generator().manual_seed(96)
    teacher = torch.randn(7, 3, 109, generator=g)
    teacher[:, 0, 0] = 30.
    vocab = torch.arange(0, 109, 2)
    inverse = torch.full((109,), -1)
    inverse[vocab] = torch.arange(len(vocab))
    ids, p = soft_targets(teacher, keep=8)
    full_ids, full = soft_targets(teacher, keep=109)
    saturated = p[..., -1] > 0
    assert saturated.any() and not saturated.all()
    expected = torch.zeros_like(teacher).scatter_(-1, full_ids.long(), full)[..., vocab]
    dense = shortlist_targets(ids, p, inverse, len(vocab), saturated, expected[saturated])
    torch.testing.assert_close(dense, expected)
    logits = torch.randn(dense.shape, generator=g, requires_grad=True)
    observed = torch.randint(0, 109, (7, 3), generator=g)
    for serving in (True, False):
        torch.testing.assert_close(overlap(logits, None, dense, observed, inverse, serving=serving),
                                   overlap(logits, full_ids, full, observed, inverse, serving=serving))
    ref = objective(logits, full_ids, full, observed, inverse)
    actual = objective(logits, None, dense, observed, inverse)
    torch.testing.assert_close(actual, ref)
    torch.testing.assert_close(torch.autograd.grad(actual, logits), torch.autograd.grad(ref, logits))
