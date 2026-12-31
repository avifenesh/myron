"""Independent single-parent reference for greedy tree exposure."""

import math
import random

import pytest
import torch
from test_dflash2_glimmer_train import fixture, rows


def reference(selector, gate, cand, unary, anchor):
    # Maximize joint reach across the whole frontier, including old siblings.
    todo = []
    nodes = [(anchor, -1, 0, 1.0)]
    for i in range(len(cand)):
        pred, _, level, chance = nodes[i]
        left = 1.0
        edge = selector.predecessor_codebook[pred].float() * gate[level].float()
        edge = (selector.successor_codebook[cand[level]].float() * edge).sum(-1)
        scores = unary[level].float() + edge
        probs = scores.softmax(-1).tolist()
        for idx, offset in zip(
            sorted(range(len(probs)), key=lambda x: -probs[x]), (0.15, -0.8, -1.2)
        ):
            q = min(max(probs[idx], 1e-6), 1.0 - 1e-6)
            p = min(left, 1 / (1 + math.exp(-0.55 * math.log(q / (1 - q)) - offset)))
            left = max(1e-6, left - p)
            todo.append((cand[level, idx].item(), i, level + 1, chance * p))
        nodes.append(todo.pop(max(range(len(todo)), key=lambda j: todo[j][-1])))
    return nodes


@pytest.mark.parametrize("steps", [7, 15])
def test_greedy_tree_uses_all_predecessors_without_labels(steps):
    from myron.dflash2.glimmer.tree import accepted, grow

    m, _, _ = fixture()
    # The reference sees the exported BF16 codebooks. Training keeps FP32
    # masters and casts each selected row before evaluating an edge.
    import copy

    sel = m.candidate_selector
    exported = copy.deepcopy(sel).bfloat16()
    torch.manual_seed(95)
    gate = torch.randn(4, steps, m.cfg.rank).bfloat16()
    cand = torch.rand(4, steps, m.cfg.vocab).topk(16).indices
    unary = torch.randn(*cand.shape)
    anchor = torch.tensor([13, 20, 5, 13])
    ids, parents, prob = grow(sel, gate, cand, unary, anchor)
    assert not prob.requires_grad
    for i in range(4):
        nodes = reference(exported, gate[i], cand[i], unary[i], anchor[i])
        assert ids[i].tolist() == [n[0] for n in nodes]
        assert parents[i].tolist() == [n[1] for n in nodes]
        assert prob[i].tolist() == pytest.approx([n[-1] for n in nodes], rel=1e-5)
    # At least one sibling was retained. A traversal can take it instead
    # of the top-1 child, but it must not splice two different branches.
    ids = torch.tensor([[0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5]])
    parents = torch.tensor([[-1, 0, 0, 1, 2, 4]]).expand(2, -1)
    gold = torch.tensor([[2, 4, 5, 0, 0], [2, 3, 5, 0, 0]])
    ok = accepted(ids, parents, gold)
    assert ok.int().tolist() == [[1, 1, 1, 0, 0], [1, 0, 0, 0, 0]]


def test_tree_training_counts_reachable_proposals_in_both_widths():
    from myron.dflash2.glimmer.engine import Recipe, example_loss

    m, teacher, params = fixture("projection")
    with pytest.raises(ValueError, match="greedy"):
        Recipe(policy="sampled", path="tree")
    rng = random.Random(9)
    state = rng.getstate()
    chain = example_loss(m, teacher, rows()[0], Recipe(), rng)
    rng.setstate(state)
    tree = example_loss(m, teacher, rows()[0], Recipe(path="tree", head_chunk=5), rng)
    for w in (8, 16):
        assert torch.equal(chain.stats[w]["valid"], tree.stats[w]["valid"])
        assert tree.stats[w]["accepted"][0] >= chain.stats[w]["accepted"][0]
        assert (tree.stats[w]["accepted"] <= tree.stats[w]["top3"]).all()
    tree.total.backward()
    assert all(
        x.grad is not None and torch.isfinite(x.grad).all() for x in params.values()
    )


def test_reordering_siblings_can_preserve_paths_but_changing_a_parent_cannot():
    from myron.dflash2.glimmer.parity import _paths

    paths = _paths(torch.tensor([9, 4, 7, 5]), torch.tensor([-1, 0, 0, 1]))
    assert paths == {(9, 4), (9, 7), (9, 4, 5)}
    assert _paths(torch.tensor([9, 7, 4, 5]), torch.tensor([-1, 0, 0, 2])) == paths
    assert (
        len(paths & _paths(torch.tensor([9, 7, 4, 5]), torch.tensor([-1, 0, 0, 1])))
        == 2
    )
    with pytest.raises(ValueError, match="parent"):
        _paths(torch.tensor([9, 7]), torch.tensor([-1, 1]))
