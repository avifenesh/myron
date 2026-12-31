"""Replay oMLX's greedy three-child search with a fixed verification budget.

Each depth has its own DFlash2 candidate IDs and hidden state. The predecessor
changes the scores, including for siblings off the reference path. Never feed
a label into proposal generation. The live scheduler can prune this tree.
"""

import torch


def corrected(selector, gate, prev, candidates, unary):
    # oMLX's fused selector accumulates the three-factor product in FP32.
    # Round both codebooks to their deployed precision before multiplying.
    pred = selector.predecessor_codebook[prev].to(gate.dtype)
    succ = selector.successor_codebook[candidates].to(gate.dtype)
    return unary.float() + ((gate.float() * pred.float())[:, None] * succ.float()).sum(
        -1
    )


@torch.no_grad()
def grow(selector, gate, candidates, unary, anchor):
    """Return tokens, parents and reaches in priority order, including the root.

    Use the greedy selector calibration from oMLX speculative/dflash/kernels.py.
    An older child wins an exact tie. Batching stays on the training device.
    """
    batch, steps, _ = candidates.shape
    index = torch.arange(batch, device=anchor.device)
    parent = torch.full_like(anchor, -1)
    prob = torch.ones_like(anchor, dtype=torch.float32)
    level = torch.zeros_like(anchor)
    token = anchor
    ids, parents, chances = [anchor], [parent], [prob]
    offsets = prob.new_tensor([0.15, -0.8, -1.2])
    priority = prob.new_full((batch, steps * 3), -1)
    choices = anchor.new_empty((batch, steps * 3))
    depths = anchor.new_zeros((batch, steps + 1))

    for i in range(steps):
        at = (index, level)
        scores = corrected(selector, gate[at], token, candidates[at], unary[at])
        order = scores.argsort(dim=-1, descending=True, stable=True)[:, :3]
        q = scores.softmax(-1).gather(1, order).clamp(1e-6, 1 - 1e-6)
        hit = torch.sigmoid(0.55 * torch.logit(q) + offsets)
        left = torch.ones_like(prob)
        for j in range(3):
            hit[:, j] = torch.minimum(left, hit[:, j])
            left = (left - hit[:, j]).clamp_min(1e-6)
        new = slice(3 * i, 3 * i + 3)
        priority[:, new] = hit * prob[:, None]
        choices[:, new] = candidates[at].gather(1, order)
        prob, pick = priority.max(-1)
        priority[index, pick] = -1
        token = choices[index, pick]
        parent = pick // 3
        level = depths[index, parent] + 1
        depths[:, i + 1] = level
        ids.append(token)
        parents.append(parent)
        chances.append(prob)
    return torch.stack(ids, 1), torch.stack(parents, 1), torch.stack(chances, 1)


@torch.no_grad()
def accepted(ids, parents, target):
    """Take only the first connected path in the already generated tree."""
    parent = torch.zeros_like(target[:, 0])
    nodes = torch.arange(1, ids.shape[1], device=target.device)
    hits = []
    for value in target.unbind(1):
        found = (parents[:, 1:] == parent[:, None]) & (ids[:, 1:] == value[:, None])
        parent = (found * nodes).amax(-1)
        hits.append(parent > 0)
        parent.masked_fill_(parent == 0, -1)
    return torch.stack(hits, dim=-1)
