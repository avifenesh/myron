"""PR 14 follow-up, group `distill`: eval-slice metric of the distillation recipes, SFT/preference
micro-batch weighting, and the frozen reference / teacher under a full fine-tune."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from myron.backends.torch_cuda.runner import TorchTrainState
from myron.contracts.val_delta import ValDeltaGate
from myron.protocol import SliceMetric, SliceScores
from myron.recipes.sft_pref import SftBatch

DEV = "cpu"


def _toy_eval_state(vocab: int = 32, dim: int = 8, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    emb = torch.randn(vocab, dim, generator=g)
    head = torch.randn(vocab, dim, generator=g)

    def backbone_fn(ids, attention_mask=None):
        return emb[ids]

    state = TorchTrainState(model=nn.Identity(), extra={"backbone_fn": backbone_fn, "lm_head_weight": head})
    return state, emb, head


def _sft_batch(rows: list[list[int]], supervised: bool = True) -> SftBatch:
    L = max(len(r) for r in rows)
    ids = torch.zeros((len(rows), L), dtype=torch.long)
    lbl = torch.full((len(rows), L), -100, dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, : len(r)] = torch.tensor(r)
        if supervised:
            lbl[i, 1 : len(r)] = torch.tensor(r[1:])
    return SftBatch(input_ids=ids, labels=lbl)


def _token_weighted_ref(emb, head, batches) -> float:
    tot, n = 0.0, 0
    for b in batches:
        logits = emb[b.input_ids[:, :-1]] @ head.T
        tgt = b.labels[:, 1:]
        tot += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100, reduction="sum"))
        n += int((tgt != -100).sum())
    return -tot / n


def _distill_recipe_eval(kind: str):
    if kind == "offline":
        from myron.recipes.distill_offline import OfflineTopKDistillRecipe

        return OfflineTopKDistillRecipe.evaluate_slice, SimpleNamespace(slice_evaluator=None, chunk_size=16)
    from myron.recipes.distill_online import OnlineOnPolicyDistillRecipe

    return OnlineOnPolicyDistillRecipe.evaluate_slice, SimpleNamespace(chunk_size=16)


# Item 3: evaluate_slice of the distillation recipes averaged per-batch means and faked count = 16 * n_batches.
@pytest.mark.parametrize("kind", ["offline", "online"])
def test_pr14_distill_eval_slice_is_token_weighted(kind: str) -> None:
    state, emb, head = _toy_eval_state()
    short = _sft_batch([[5, 6]])  # 1 target token
    long = _sft_batch([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]] * 4)  # 44 target tokens
    fn, fake_self = _distill_recipe_eval(kind)
    m = fn(fake_self, state, "val", [short, long])
    ref = _token_weighted_ref(emb, head, [short, long])
    per_batch_mean = 0.5 * (_token_weighted_ref(emb, head, [short]) + _token_weighted_ref(emb, head, [long]))
    assert abs(ref - per_batch_mean) > 1e-2  # the two forms differ on this slice
    assert m.score == pytest.approx(ref, abs=1e-4), f"score={m.score} token-weighted={ref} batch-mean={per_batch_mean}"
    assert m.count == 5  # examples, the unit of ValDeltaGate's small-slice cutoff


@pytest.mark.parametrize("kind", ["offline", "online"])
def test_pr14_distill_eval_slice_without_targets_is_not_a_pass(kind: str) -> None:
    state, _, _ = _toy_eval_state()
    empty = [_sft_batch([[1, 2, 3, 4]] * 2, supervised=False)]
    fn, fake_self = _distill_recipe_eval(kind)
    m = fn(fake_self, state, "val", empty)
    assert math.isnan(m.score), f"a slice with no supervised token scored {m.score}"
    gate = ValDeltaGate(higher_is_better=True)
    gate.evaluate(SliceScores(step=0, primary=0.0, slices={"val": SliceMetric(score=-2.0, count=2)}))
    decision = gate.evaluate(SliceScores(step=1, primary=0.0, slices={"val": m}))
    assert decision.breaches, "an unsupervised slice passed the val-delta gate"
