"""A replay update is normalized once, after the last microbatch."""

import copy
import random

import numpy as np
import pytest
import torch

from myron.dflash2.glimmer.data import Example
from myron.dflash2.glimmer.engine import Recipe, example_loss, summarize, update
from myron.dflash2.glimmer.teacher import Features
from myron.dflash2.glimmer.weights import trainable
from myron.dflash2.model import D2Config, DFlash2


class Probe:
    def __init__(self):
        self.calls = []
        self.embed = torch.randn(96, 32)
        self.head = torch.randn(96, 32) * 0.1
        self.ctx = torch.randn(96, 64)

    def replay(self, ids, *, start, end, positions):
        self.calls.append((start, end, positions.tolist()))
        # This deterministic teacher predicts the next larger token.
        return Features(self.ctx[ids[start:end]], ids[positions, None] + 1)

    def logits(self, final):
        return torch.nn.functional.one_hot(final.squeeze(-1), 96).float() * 5


def fixture(mode="joint"):
    torch.manual_seed(4)
    m = DFlash2(
        D2Config(
            hidden=32,
            layers=1,
            heads=4,
            kv_heads=2,
            head_dim=8,
            inter=64,
            window=12,
            block=16,
            taps=(0, 2),
            mask_token=92,
            conv_group=8,
            top_k=16,
            rank=8,
            vocab=96,
            causal=False,
        )
    )
    with torch.no_grad():
        m.candidate_selector.predecessor_codebook.normal_()
        m.candidate_selector.successor_codebook.normal_()
    return m, Probe(), trainable(m, mode)


def rows():
    return [
        Example(
            f"k{n}", f"g{n}", np.arange(1, n + 1, dtype=np.int32), p0, "test", "low", 1
        )
        for n, p0 in [(34, 25), (18, 15), (29, 17)]
    ]


def test_short_segment_plan_fails_before_teacher_prefill():
    from myron.dflash2.glimmer.objective import Vocabulary

    model, teacher, _ = fixture()
    mask = Vocabulary(torch.arange(96), [0], recent=1, limit=10)
    with pytest.raises(ValueError, match="fewer"):
        example_loss(model, teacher, rows()[0], Recipe(), random.Random(2), mask)
    assert teacher.calls == []


def test_target_positions_context_and_no_gold_in_draft():
    m, teacher, params = fixture()
    batches = []
    m.register_forward_pre_hook(lambda mod, args: batches.append(args[1].detach()))
    r = Recipe(widths=(8, 16), anchors=20, policy="greedy", head_chunk=8)
    batch = example_loss(m, teacher, rows()[0], r, random.Random(25))
    assert teacher.calls == [(14, 32, list(range(25, 33)))]
    assert [tuple(t.shape) for t in batches] == [(8, 8, 32), (8, 16, 32)]
    for b in batches:
        assert torch.equal(b[:, 0], teacher.embed[26:34])
        assert torch.equal(b[:, 1:], teacher.embed[92].expand_as(b[:, 1:]))
    assert batch.weight >= 16
    assert set(batch.stats) == {8, 16}
    report = summarize([batch.stats])
    assert report[8]["anchors"] == 8 and report[16]["slots"][0]["reached"] == 8
    assert report[16]["slots"][-1]["valid"] == 0
    batch.total.backward()
    for p in params.values():
        assert p.grad is not None and torch.isfinite(p.grad).all()
    assert m.fc.weight.grad is None


@pytest.mark.parametrize("policy", ["greedy", "sampled"])
def test_pooled_gradient_including_partial_window_and_one_global_clip(policy):
    m, teacher, params = fixture()
    model2 = copy.deepcopy(m)
    params2 = trainable(model2, "joint")
    r = Recipe(widths=(8, 16), anchors=7, policy=policy, head_chunk=13)
    rng = random.Random(17)
    batch = [example_loss(m, teacher, row, r, rng) for row in rows()]
    loss = sum(b.total for b in batch) / sum(b.weight for b in batch)
    loss.backward()
    ref_norm = torch.nn.utils.clip_grad_norm_(params.values(), 0.03)
    opt = torch.optim.SGD(params2.values(), lr=0.1)
    ref = {k: p - 0.1 * p.grad for k, p in params.items()}
    measured = update(
        model2, teacher, params2, opt, rows(), r, random.Random(17), max_norm=0.03
    )
    assert measured["loss"] == pytest.approx(loss.item(), rel=3e-6)
    assert measured["grad_norm"] == pytest.approx(ref_norm.item(), rel=3e-6)
    for k, p in params2.items():
        torch.testing.assert_close(ref[k], p, atol=2e-7, rtol=1e-5)


def test_projection_only_does_not_train_vocab_or_block():
    m, teacher, params = fixture("projection")
    # Give the true next token positive probability on the actual shortlist.
    r = Recipe(widths=(8,), anchors=9, policy="sampled", head_chunk=7, loss="ce")
    before = {k: p.clone() for k, p in m.named_parameters()}
    opt = torch.optim.AdamW(params.values(), lr=1e-3, weight_decay=0)
    result = update(
        m, teacher, params, opt, rows(), r, random.Random(122), max_norm=1.0
    )
    assert result["grad_norm"] > 0
    assert {k for k, p in m.named_parameters() if not torch.equal(p, before[k])} == set(
        params
    )


def test_mixed_precision_joint_keeps_deployed_activation_precision():
    m, teacher, _ = fixture()
    m.bfloat16()
    params = trainable(m, "joint")
    for name in ("embed", "head", "ctx"):
        setattr(teacher, name, getattr(teacher, name).bfloat16())
    result = []
    m.register_forward_hook(lambda mod, args, output: result.append(output.dtype))
    opt = torch.optim.AdamW(params.values(), lr=1e-5, weight_decay=0.0)
    report = update(
        m, teacher, params, opt, rows()[:1], Recipe(), random.Random(122), max_norm=1.0
    )
    assert result == [torch.bfloat16] * 2
    assert report["grad_norm"] > 0


def test_generated_targets_survive_batched_head_disagreement():
    m, teacher, _ = fixture()
    r = Recipe(widths=(8,), anchors=9)
    row = rows()[0]
    # Teacher decodes 26,27,...,34. Batched replay has another argmax.
    teacher.logits = lambda x: torch.nn.functional.one_hot(
        x.squeeze(-1) + 1, 96
    ).float()
    archived = example_loss(m, teacher, row, r, random.Random(25))
    decoded = example_loss(m, teacher, row, r, random.Random(25), decoded=True)
    assert archived.stats[8]["faithful"][0] == 0
    assert decoded.stats[8]["faithful"][0] == 8
    assert decoded.stats[8]["fixed_replay_agrees"][0] == 0
    with pytest.raises(ValueError, match="greedy"):
        example_loss(
            m, teacher, row, Recipe(policy="sampled"), random.Random(25), decoded=True
        )
