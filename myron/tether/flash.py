"""Tether for the Mistral 5 Flash committed readout and one pending token."""
from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class FlashTether(nn.Module):
    """A zero-KV block predictor with a shared shortlist and causal slot mixing."""

    def __init__(self, vocabulary, *, hidden=5632, width=768, slots=3):
        super().__init__()
        if vocabulary.ndim != 1 or vocabulary.unique().numel() != len(vocabulary) or not len(vocabulary):
            raise ValueError("expected distinct draft token IDs")
        self.register_buffer("vocabulary", vocabulary.long())
        self.anchor = nn.Linear(2 * hidden, width, bias=False)
        self.gate = nn.Linear(width, 2 * width, bias=False)
        self.mix = nn.Linear(width, width * slots, bias=False)
        self.slot = nn.Parameter(torch.randn(slots, width) * .02)
        self.refine = nn.Linear(width, width, bias=False)
        self.head = nn.Linear(width, len(vocabulary), bias=False)

    def forward(self, previous, pending_embedding):
        x = torch.cat([F.rms_norm(t, (t.shape[-1],), eps=1e-6)
                       for t in (previous, pending_embedding)], -1)
        h = self.anchor(x)
        gate, value = self.gate(h).chunk(2, -1)
        h = h + F.silu(gate) * value
        slots = self.mix(h).unflatten(-1, self.slot.shape) + self.slot + h.unsqueeze(-2)
        slots = slots + self.refine(F.silu(slots)).cumsum(-2)
        return self.head(F.rms_norm(slots, (slots.shape[-1],), eps=1e-6))


def anchors(tokens, teacher, mask, slots):
    """A pending token at position p can read only h[p-1]. h[p] predicts the first proposal."""
    if tokens.shape != teacher.shape or tokens.shape != mask.shape or tokens.ndim != 2:
        raise ValueError("expected aligned [sequences, tokens] tensors")
    rows, prev = mask[:, 1:].unfold(1, slots + 1, 1).all(-1).nonzero(as_tuple=True)
    index = prev[:, None] + torch.arange(1, slots + 1, device=tokens.device)
    targets = teacher[rows[:, None], index]
    observed = tokens[rows[:, None], index + 1]
    return rows, prev, targets, observed


def prefix_yield(proposals, expected, observed):
    """Count first disagreement; later teacher positions are valid only along the replay path."""
    equal = proposals == expected
    on_path = torch.cat((torch.ones_like(equal[:, :1]), expected[:, :-1] == observed[:, :-1]), -1)
    return 1 + (equal & on_path).long().cumprod(-1).sum(-1)


def loss(logits, targets, observed, inverse):
    """Use the next-token mode until the first off-policy transition."""
    labels = inverse[targets]
    ce = F.cross_entropy(logits.float().flatten(0, 1), labels.flatten(), ignore_index=-1,
                         reduction="none").view_as(labels)
    continuing = (targets == observed)[:, :-1]
    available = torch.cat((torch.ones_like(labels[:, :1]), continuing.long().cumprod(-1)), -1)
    decay = .7 ** torch.arange(labels.shape[-1], device=labels.device)
    weights = (labels >= 0) * available * decay
    return (ce * weights).sum() / weights.sum().clamp_min(1)
