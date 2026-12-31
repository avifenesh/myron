import pytest
import torch

from myron.dflash2.glimmer.objective import (
    Vocabulary,
    prefix,
    select_anchors,
    target_distribution,
    terms,
)


def test_vocabulary_replays_recent_scripts_or_falls_back_to_whole_head():
    v = Vocabulary(
        torch.tensor([0, 0, 1, 1, 1, 2, 2, -1, 3]), [0, 3], recent=2, limit=5
    )
    ids = torch.tensor([2, 3, 6, 0, 7, 1, 0, 8, 7])
    mask = v.allowed(ids, torch.tensor([3, 4, 6, 7]), p0=2)
    assert v.allowed(ids, torch.tensor([3]), p0=3)[0].nonzero().flatten().tolist() == [
        0,
        1,
        8,
    ]
    assert mask[0].nonzero().flatten().tolist() == [0, 1, 5, 6, 8]
    assert mask[1].all()  # uncovered
    assert mask[2].nonzero().flatten().tolist() == [0, 1, 8]
    assert mask[3].equal(mask[2])
    assert v.allowed(ids, torch.tensor([1]), p0=0).all()  # too many rows
    ids[5:] = 3
    assert v.allowed(ids, torch.tensor([3]), p0=2)[0].equal(mask[0])


def test_cutoff_ties_follow_scored_row_order_and_full_fallback():
    from myron.dflash2.glimmer.objective import ordered_topk

    # The standalone argpartition and oMLX's ordered selector chose
    # different tokens at the BF16 cutoff in the same 15-proposal block.
    scores = torch.tensor([[2.0, 1.0, 1.0, 1.0, -0.0, 0.0, -0.1, -1.0]]).repeat(2, 1)
    assert ordered_topk(scores, 3).tolist() == [[0, 1, 2], [0, 1, 2]]
    priority = torch.tensor([1, 2, 3, 0, 5, 4, 7, 6])
    allow = torch.ones_like(scores, dtype=torch.bool)
    allow[0, -1] = False
    assert ordered_topk(scores, 3, allow, priority).tolist() == [[0, 3, 1], [0, 1, 2]]
    assert ordered_topk(scores, 6, allow, priority).tolist()[0] == [0, 3, 1, 2, 5, 4]
    with pytest.raises(ValueError, match="fewer"):
        ordered_topk(scores, 8, allow, priority)
    x = torch.randn(8, 256).bfloat16().float()
    assert torch.equal(
        ordered_topk(x, 16), x.argsort(dim=-1, descending=True, stable=True)[:, :16]
    )
    v = Vocabulary(torch.tensor([1, 1, 2, 0, 2, 1, 2, -1]), [0, 1], recent=1, limit=5)
    assert v.order.argsort().tolist() == [7, 3, 0, 1, 5, 2, 4, 6]


def test_anchor_is_first_reply_or_later_never_prompt_or_last_row():
    import random

    assert select_anchors(11, 8, 30, random.Random(5)) == [8, 9]
    assert select_anchors(9, 8, 30, random.Random(5)) == []


def test_greedy_prefix_stops_after_the_rejection_and_at_history_divergence():
    hit = torch.tensor([[True, False, True, True], [True, True, True, True]])
    valid = torch.tensor([[True, True, True, False], [True, True, True, True]])
    faithful = torch.tensor([[True, True, True, True], [False, True, True, True]])
    reach, committed = prefix(hit.float(), valid, faithful)
    assert reach.tolist() == [[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]
    assert committed.sum(-1).tolist() == [1.0, 1.0]


def test_sampled_prefix_is_per_block_and_conditions_on_replayed_tokens():
    prob = torch.tensor([[0.2, 0.9, 0.3], [0.9, 0.2, 0.1]])
    reach, accept = prefix(
        prob, torch.ones_like(prob).bool(), torch.ones_like(prob).bool()
    )
    torch.testing.assert_close(accept, prob.cumprod(-1))
    assert not torch.allclose(accept.mean(0), prob.mean(0).cumprod(-1))
    torch.testing.assert_close(reach[:, 1:], accept[:, :-1])


def test_sampled_tv_keeps_missing_mass_and_uses_proposal_nucleus():
    unary = torch.tensor([[0.0, 1.0, 2.0, 3.0]], requires_grad=True)
    logits = torch.tensor([[2.0, 0.0]], requires_grad=True)
    cand = torch.tensor([[2, 3]])
    teach = torch.tensor([[1, 2, 3]])
    p = torch.tensor([[0.7, 0.1, 0.2]])
    gold = torch.tensor([2])
    u, s, d = terms(unary, logits, cand, teach, p, gold, policy="sampled", loss="tv")
    torch.testing.assert_close(d["overlap"], torch.tensor([0.1 + 0.119202922]))
    torch.testing.assert_close(d["mass"], torch.tensor([0.3]))
    torch.testing.assert_close(s, -d["overlap"])
    torch.testing.assert_close(d["accept"], torch.ones(1))
    torch.testing.assert_close(u, -(p * unary.log_softmax(-1)[:, 1:]).sum(-1))
    (u + s).backward()
    assert torch.isfinite(logits.grad).all() and logits.grad.abs().sum() > 0
    _, _, d = terms(
        unary,
        torch.tensor([[8.0, 0.0]]),
        cand,
        teach,
        p,
        gold,
        policy="sampled",
        loss="tv",
    )
    torch.testing.assert_close(d["overlap"], torch.tensor([0.1]))


def test_no_oracle_injection_on_missing_candidates():
    unary = torch.tensor([[4.0, 3.0, 1.0, 2.0]], requires_grad=True)
    sc = torch.tensor([[1.0, 2.0]], requires_grad=True)
    ti, p = target_distribution(torch.tensor([[0.0, 0.0, 0.0, 99.0]]), "greedy")
    u, s, d = terms(
        unary,
        sc,
        torch.tensor([[0, 1]]),
        ti,
        p,
        torch.tensor([3]),
        policy="greedy",
        loss="ce",
    )
    assert u.item() > 0 and s.item() == d["hit"].item() == d["accept"].item() == 0
    (u + s).backward()
    assert sc.grad.count_nonzero() == 0
    assert unary.grad[0, 3] < 0


def test_q24_teacher_nucleus_uses_full_mass_before_top64():
    # The first 64 account for 64%, so all 64 survive the 95% filter.
    i, p = target_distribution(torch.zeros(1, 100), "sampled")
    assert int(p.count_nonzero()) == 64
    assert torch.equal(i[0], torch.arange(64))
    torch.testing.assert_close(p, torch.full_like(p, 1 / 64))


def test_q24_teacher_uses_point_95_and_greedy_uses_one():
    t = torch.linspace(1.0, 5.0, 80).unsqueeze(0)
    i, p = target_distribution(t, "sampled")
    assert p.shape == i.shape == (1, 64)
    assert int(i[0, 0]) == 79 and 0 < int(p.count_nonzero()) < 64
    sorted_p = t.softmax(-1).flip(-1)
    assert int(p.count_nonzero()) == int(
        ((sorted_p.cumsum(-1) - sorted_p) < 0.95).sum()
    )
    torch.testing.assert_close(p.sum(-1), torch.ones(1))
    i, p = target_distribution(t, "greedy")
    assert i.item() == 79 and p.item() == 1
    with pytest.raises(ValueError):
        target_distribution(t, "invalid")
