"""Q24 policy targets and rollout accounting on the real proposal support."""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from safetensors import safe_open

from ..train import nucleus


class Vocabulary:
    """oMLX's segment assignments. Applied only to the drafter, never to target logits."""

    def __init__(self, segment, always, *, recent, limit):
        self.segment = segment.cpu().long()
        self.recent = int(recent)
        self.limit = int(limit)
        self.always = torch.as_tensor(always, dtype=torch.long)
        if self.recent <= 0 or not 0 < self.limit <= len(self.segment):
            raise ValueError("invalid segment limits")
        if (
            self.segment.ndim != 1
            or self.segment.min() < -1
            or self.segment.max() >= len(self.segment)
            or self.always.min() < 0
            or self.always.max() > self.segment.max()
        ):
            raise ValueError("invalid segment IDs")
        self.sizes = torch.bincount(
            self.segment.clamp_min(0), weights=(self.segment >= 0).long()
        ).long()
        # The serving head concatenates segments in ID order, then ascending
        # token IDs within each segment. Full fallback uses original IDs.
        self.order = self.segment.argsort(stable=True).argsort()

    @classmethod
    def from_oracle(cls, source, tokenizer, vocab):
        with safe_open(source, framework="pt", device="cpu") as f:
            digest = bytes(f.get_tensor("vocab.tokenizer").tolist())
            if digest != hashlib.sha256(Path(tokenizer).read_bytes()).digest():
                raise ValueError("proposal segments were built for another tokenizer")
            recent, limit = f.get_tensor("vocab.limits").tolist()
            segment = f.get_tensor("vocab.segment")
            if segment.numel() != vocab:
                raise ValueError("proposal and target vocabulary mismatch")
            return cls(
                segment, f.get_tensor("vocab.always"), recent=recent, limit=limit
            )

    def allowed(self, ids, anchors, p0):
        # Only committed reply tokens through the anchor, never the suffix.
        # A live predraft can lag that history by one verification cycle.
        if ids.device.type != "cpu" or anchors.device.type != "cpu":
            raise ValueError("build proposal sets before transferring IDs")
        pos = anchors[:, None] - torch.arange(self.recent)
        segment = self.segment[ids[pos.clamp_min(0)]]
        valid = pos >= p0
        used = torch.zeros((len(anchors), len(self.sizes)), dtype=torch.bool)
        used[:, self.always] = True
        valid_hit = valid & (segment >= 0)
        row = torch.arange(len(anchors))[:, None].expand_as(pos)
        used[row[valid_hit], segment[valid_hit]] = True
        full = (
            ~valid.any(-1)
            | (valid & (segment < 0)).any(-1)
            | ((used * self.sizes).sum(-1) > self.limit)
        )
        return full[:, None] | (used[:, self.segment] & (self.segment >= 0))


def check_support(allowed, k):
    if allowed.dtype != torch.bool or (allowed.sum(-1) < k).any():
        raise ValueError("proposal mask permits fewer than k candidates")


def ordered_topk(logits, k, allowed=None, priority=None):
    if allowed is not None:
        check_support(allowed, k)
    return rank_supported(logits, k, allowed, priority)


@torch.no_grad()
def rank_supported(logits, k, allowed, priority):
    """Prefer the earlier scored row on exact ties without a full vocabulary sort.

    A lexicographic integer key keeps every FP32 score bit, including the
    difference between adjacent floats. Negative scores reverse mantissa
    order. Normalize both signs of zero before appending the row rank.
    Callers check support before moving masks to the accelerator so the head
    never has to synchronize the GPU once per projection chunk.
    """
    n = logits.shape[-1]
    values = logits.float().contiguous()
    rank = torch.arange(n, device=values.device)
    if allowed is not None:
        if priority is None:
            raise ValueError("missing packed vocabulary order")
        values = values.masked_fill(~allowed, -torch.inf)
        rank = torch.where(allowed.all(-1, keepdim=True), rank, priority)
    bits = (values + 0.0).view(torch.int32)
    key = bits ^ ((bits >> 31) & 0x7FFFFFFF)
    return (key.long() * n - rank).topk(k, -1).indices


def select_anchors(length, p0, count, rng):
    # Serving first obtains a real reply token from the target. The anchor is
    # that token (or a later reply token), never the final user/prompt token.
    choices = range(p0, length - 1)
    return sorted(rng.sample(choices, min(count, len(choices))))


@torch.no_grad()
def target_distribution(logits, policy):
    if policy == "greedy":
        ids = logits.argmax(-1, keepdim=True)
        return ids, torch.ones_like(ids, dtype=torch.float32)
    if policy == "sampled":
        # oMLX's sparse verifier tests the cumulative mass under the
        # original distribution. Only then renormalize the surviving top 64.
        ids = ordered_topk(logits, min(64, logits.shape[-1]))
        top = logits.float().gather(-1, ids)
        p = (top - logits.float().logsumexp(-1, keepdim=True)).exp()
        masked = top.masked_fill(p.cumsum(-1) - p >= 0.95, -torch.inf)
        return ids, masked.softmax(-1)
    raise ValueError(f"unknown policy {policy}")


def prefix(accept, valid, faithful):
    """The first miss is a training example. Rows beyond it are unreachable.

    Never score later predictions as a greedy rollout if the archived
    predecessor differs from the target, even when the proposal was right.
    """
    continuation = (accept * valid * faithful).detach()
    reached = (
        torch.cat(
            (torch.ones_like(continuation[:, :1]), continuation[:, :-1].cumprod(-1)), -1
        )
        * valid
    )
    return reached, reached * accept


def terms(unary, scores, candidates, teach_ids, teach_p, recorded, *, policy, loss):
    """Return per-slot losses, never normalized per microbatch or per sequence.

    For a replay of target samples, reaching the next row has probability
    min(1, q(recorded) / p(recorded)). A token absent under the replayed
    teacher cannot certify its suffix. Also measure unconditional overlap at
    the current history. Its mass outside the proposal support stays missing.
    """
    logp = unary.float().log_softmax(-1)
    unary_ce = -(teach_p * logp.gather(-1, teach_ids)).sum(-1)
    aligned = candidates[:, :, None] == teach_ids[:, None, :]
    p = (aligned * teach_p[:, None, :]).sum(-1)
    logq = scores.float().log_softmax(-1)
    q = nucleus(logq.exp(), 0.95) if policy == "sampled" else logq.exp()
    overlap = torch.minimum(p, q).sum(-1)
    if loss == "tv":
        selector = -overlap
    elif loss == "ce":
        selector = -(p * logq).sum(-1)
    else:
        raise ValueError(f"unknown selector loss {loss}")
    with torch.no_grad():
        target = teach_ids[:, 0]
        ordered = candidates.gather(
            1, scores.argsort(dim=-1, descending=True, stable=True)
        )
        first = ordered[:, 0] == target
        recorded_p = (teach_p * (teach_ids == recorded[:, None])).sum(-1)
        if policy == "sampled":
            recorded_q = (q * (candidates == recorded[:, None])).sum(-1)
            accept = torch.where(
                recorded_p > 0,
                (recorded_q / recorded_p.clamp_min(1e-30)).clamp_max(1),
                0.0,
            )
        else:
            accept = first.float()
        diagnostics = {
            "mass": p.sum(-1),
            "overlap": overlap.detach(),
            "accept": accept,
            "hit": (candidates == target[:, None]).any(-1),
            "first": first,
            "top3": (ordered[:, :3] == target[:, None]).any(-1),
            "faithful": recorded_p > 0,
        }
    return unary_ce, selector, diagnostics
