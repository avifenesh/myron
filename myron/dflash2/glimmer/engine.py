"""Replay each target history once for both deployment widths."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .objective import (
    check_support,
    prefix,
    rank_supported,
    select_anchors,
    target_distribution,
    terms,
)
from .tree import accepted as accepted_path
from .tree import corrected, grow


@dataclass(frozen=True)
class Recipe:
    widths: tuple[int, ...] = (8, 16)
    anchors: int = 16
    head_chunk: int = 64
    policy: str = "greedy"
    loss: str = "ce"
    unary: float = 1.0
    path: str = "chain"

    def __post_init__(self):
        if (
            not self.widths
            or not set(self.widths) <= {8, 16}
            or len(set(self.widths)) != len(self.widths)
        ):
            raise ValueError("use each deployed width at most once")
        if self.policy not in ("greedy", "sampled") or self.loss not in ("ce", "tv"):
            raise ValueError("invalid policy or objective")
        if self.path not in ("chain", "tree") or (
            self.path == "tree" and self.policy != "greedy"
        ):
            raise ValueError("tree replay requires the greedy policy")
        if self.anchors < 1 or self.head_chunk < 1 or self.unary < 0:
            raise ValueError(
                "invalid anchor count, projection chunk, or unary coefficient"
            )


@dataclass
class Batch:
    total: torch.Tensor
    weight: torch.Tensor
    stats: dict


def _head(model, head, recipe, states, prev, recorded, target, probs, allowed, order):
    # CE for unary misses uses the full head. Segment filtering affects only
    # proposal construction, including the selector's normalization support.
    unary = (states @ head.T).float()
    cand = rank_supported(unary, model.cfg.top_k, allowed, order)
    sel = model.candidate_selector
    # Cast just the looked-up codes. Optimizer states and master weights stay FP32.
    gate = F.linear(states, sel.hidden_projection.weight.to(states.dtype))
    candidate_unary = unary.gather(-1, cand)
    scores = corrected(sel, gate, prev, cand, candidate_unary)
    u, s, info = terms(
        unary,
        scores,
        cand,
        target,
        probs,
        recorded,
        policy=recipe.policy,
        loss=recipe.loss,
    )
    if allowed is None:
        info["available"] = torch.ones_like(info["hit"])
    else:
        info["available"] = allowed.gather(1, target[:, :1]).squeeze(1)
    if recipe.path == "tree":
        info.update(gate=gate.detach(), candidates=cand, raw=candidate_unary.detach())
    return u, s, info


def example_loss(model, teacher, row, recipe, rng, vocabulary=None, *, decoded=False):
    """Anchors never cross a reply boundary. Right padding has zero weight."""
    if decoded and recipe.policy != "greedy":
        raise ValueError("only fresh greedy continuations carry exact labels")
    cfg = model.cfg
    dev = teacher.embed.device
    anchors = select_anchors(len(row.ids), row.p0, recipe.anchors, rng)
    if not anchors:
        raise ValueError("reply needs an anchor and at least one proposal target")
    ids = torch.from_numpy(row.ids).long()
    a = torch.tensor(anchors)
    masks = None
    if vocabulary is not None:
        masks = vocabulary.allowed(ids, a, row.p0)
        check_support(masks, cfg.top_k)
        masks = masks.to(dev)
    start = max(0, anchors[0] - cfg.window + 1)
    order = vocabulary.order.to(dev) if vocabulary is not None else None
    # Slot j scores y[a+j] using the final teacher state at a+j-1.
    positions = a[:, None] + torch.arange(max(recipe.widths) - 1)
    valid = positions + 1 < len(ids)
    positions = positions.clamp_max(len(ids) - 2)
    distinct, inverse = positions.unique(sorted=True, return_inverse=True)
    positions, valid, inverse = positions.to(dev), valid.to(dev), inverse.to(dev)
    ids, a = ids.to(dev), a.to(dev)
    reference = teacher.replay(ids, start=start, end=anchors[-1], positions=distinct)
    with torch.no_grad():
        targets = [
            target_distribution(teacher.logits(x), recipe.policy)
            for x in reference.final.split(recipe.head_chunk)
        ]
        ti = torch.cat([pair[0] for pair in targets])
        tp = torch.cat([pair[1] for pair in targets])
        if decoded:
            # A one-token decode and a batched replay may round differently.
            # Score the actual decode. Track replay drift independently.
            label = ids[distinct.to(dev) + 1, None]
            replay_agrees = (ti == label).squeeze(1)
            ti = label
    total = torch.zeros((), device=dev)
    weight = torch.zeros_like(total)
    stats = {}
    with torch.autocast(
        dev.type, dtype=torch.bfloat16, enabled=teacher.embed.dtype == torch.bfloat16
    ):
        ctx = model.context(reference.taps)
    for width in recipe.widths:
        blk = ids.new_full((len(a), width), cfg.mask_token)
        blk[:, 0] = ids[a]
        # Each width needs its own bidirectional forward. A sliced wide block
        # is not what the shorter serving block sees.
        with torch.autocast(
            dev.type,
            dtype=torch.bfloat16,
            enabled=teacher.embed.dtype == torch.bfloat16,
        ):
            hidden = model(ctx, teacher.embed[blk], a, start)[:, 1:].reshape(
                -1, cfg.hidden
            )
        pos = positions[:, : width - 1].reshape(-1)
        inv = inverse[:, : width - 1].reshape(-1)
        inputs = (hidden, ids[pos], ids[pos + 1], ti[inv], tp[inv])
        us, ss, logs = [], [], []
        for offset in range(0, len(pos), recipe.head_chunk):
            sl = slice(offset, offset + recipe.head_chunk)
            allow = None
            if masks is not None:
                idx = torch.arange(
                    offset, min(offset + recipe.head_chunk, len(pos)), device=dev
                )
                allow = masks[idx // (width - 1)]
            args = (model, teacher.head, recipe, *(x[sl] for x in inputs), allow, order)
            if hidden.requires_grad:
                u, s, info = checkpoint(
                    _head, *args, use_reentrant=False, preserve_rng_state=False
                )
            else:
                u, s, info = _head(*args)
            us.append(u)
            ss.append(s)
            logs.append(info)
        live = valid[:, : width - 1]
        info = {k: torch.cat([log[k] for log in logs]) for k in logs[0]}
        if recipe.path == "tree":
            gate, candidates, raw = (
                info.pop(k).view(*live.shape, -1) for k in ("gate", "candidates", "raw")
            )
            nodes, parents, _ = grow(
                model.candidate_selector, gate, candidates, raw, ids[a]
            )
            info["accept"] = accepted_path(
                nodes, parents, ti[inv, 0].view_as(live)
            ).float()
        info = {k: v.view_as(live) for k, v in info.items()}
        reach, accepted = prefix(info["accept"], live, info["faithful"])
        unary = torch.cat(us).view_as(live)
        selector = torch.cat(ss).view_as(live)
        total = total + ((recipe.unary * unary + selector) * reach).sum()
        weight = weight + reach.sum()
        # Sums permit recombining sequences without averaging averages.
        stats[width] = {
            "valid": live.sum(0),
            "reached": reach.sum(0),
            "accepted": accepted.sum(0),
            **{
                "fixed_" + k: (info[k] * live).sum(0)
                for k in ("first", "top3", "hit", "available")
            },
            **{k: (v * reach).sum(0) for k, v in info.items() if k != "accept"},
            "unary_ce": (unary.detach() * reach).sum(0),
            "selector": (selector.detach() * reach).sum(0),
        }
        if decoded:
            stats[width]["fixed_replay_agrees"] = (
                replay_agrees[inv].view_as(live) & live
            ).sum(0)
    return Batch(total, weight, stats)


def summarize(batches):
    report = {}
    for width in batches[0]:
        totals = {
            k: torch.stack([b[width][k] for b in batches]).sum(0).tolist()
            for k in batches[0][width]
        }
        slots = []
        for i, n in enumerate(totals["reached"]):
            slots.append(
                {
                    k: v[i]
                    if k in ("valid", "reached", "accepted")
                    else (v[i] / totals["valid"][i] if totals["valid"][i] else None)
                    if k.startswith("fixed_")
                    else (v[i] / n if n else None)
                    for k, v in totals.items()
                }
            )
            slots[-1]["prefix_survival"] = totals["accepted"][i] / totals["valid"][0]
        count = totals["valid"][0]
        report[width] = {
            "anchors": count,
            "slots": slots,
            "replay_prefix": sum(totals["accepted"]) / count,
            "reachable": sum(totals["reached"]) / count,
        }
    return report


def update(
    model, teacher, params, opt, rows, recipe, rng, *, max_norm, vocabulary=None
):
    """Pooled microbatch gradient, single global clipping and one AdamW step."""
    opt.zero_grad(set_to_none=True)
    sums, weights, stats = [], [], []
    for row in rows:
        batch = example_loss(model, teacher, row, recipe, rng, vocabulary)
        batch.total.backward()
        sums.append(batch.total.detach())
        weights.append(batch.weight)
        stats.append(batch.stats)
    denominator = torch.stack(weights).sum()
    loss = torch.stack(sums).sum() / denominator
    if not torch.isfinite(loss) or denominator <= 0:
        raise FloatingPointError("invalid pooled objective")
    for p in params.values():
        if p.grad is None:
            raise RuntimeError("trainable parameter has no gradient")
        p.grad.div_(denominator)
    norm = torch.nn.utils.clip_grad_norm_(
        list(params.values()), max_norm, error_if_nonfinite=True
    )
    opt.step()
    return {
        "loss": float(loss),
        "grad_norm": float(norm),
        "weight": float(denominator),
        "tokens": sum(len(x.ids) for x in rows),
        "rows": len(rows),
        "blocks": summarize(stats),
    }
