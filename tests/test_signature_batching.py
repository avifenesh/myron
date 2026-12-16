"""Activation, gradient and training-trajectory contracts for signature batching."""

from __future__ import annotations

import copy
import itertools
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from myron.backends.torch_cuda.runner import TorchTrainState
from myron.recipes.orthogonal_signature import (
    OrthogonalSignatureClassifier,
    OrthogonalSignatureRecipe,
    SignatureBatch,
    compute_orthogonal_signature_loss,
)
from myron.recipes.signature_batching import SignatureBatching, plan_signature_chunks


def mask_for(lengths: list[int], width: int = 32) -> torch.Tensor:
    return (torch.arange(width)[None, :] < torch.tensor(lengths)[:, None]).long()


class Tiny(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(71, 16)
        self.lin = nn.Linear(16, 16)
        self.seen: list[tuple[int, int, torch.dtype]] = []

    def forward(self, input_ids, attention_mask, **_opts):
        x = self.embed(input_ids)
        # Attention across tokens within a row, with masked padding.
        sim = (x @ x.transpose(-1, -2)).float() * 0.25
        context = torch.softmax(sim.masked_fill(attention_mask[:, None] == 0, -1e4), -1) @ x
        y = self.lin(x + context)
        self.seen.append((*input_ids.shape, y.dtype))
        return SimpleNamespace(hidden_states=(x, y, torch.tanh(y)))


def model(policy=None, dropout=0.0):
    return OrthogonalSignatureClassifier(
        Tiny(),
        hidden_size=16,
        depths=(1, 2),
        n_target_classes=4,
        sig_dim=12,
        prompt_dim=8,
        sub_centers=2,
        dropout=dropout,
        training_batching=policy,
    )


def sample():
    return SignatureBatch(
        input_ids=torch.randint(0, 71, (8, 32)),
        attention_mask=mask_for([1, 32, 4, 26, 3, 29, 2, 30]),
        labels=torch.tensor([0, 1, 2, 3, 1, 0, 3, 2]),
        family_ids=torch.tensor([0, 0, 1, 1, 0, 0, 1, 1]),
        prompt_group_ids=torch.tensor([0, 0, 1, 1, 2, 2, 3, 3]),
    )


@pytest.mark.parametrize("dtype", [torch.bool, torch.long, torch.float32])
def test_optimal_plan_and_alignment(dtype):
    lengths = [10, 31, 5, 20, 4, 22, 30, 7, 11]
    mask = mask_for(lengths).to(dtype)
    policy = SignatureBatching(max_chunks=3, min_rows=2, alignment=4, min_saved_fraction=0.01)
    chunks = plan_signature_chunks(mask, policy)
    assert 1 < len(chunks) <= 3
    assert sorted(i for c in chunks for i in c.rows) == list(range(len(lengths)))
    assert all(
        c.width % 4 == 0 and len(c.rows) >= 2 and not mask[list(c.rows), c.width :].any() for c in chunks
    )
    # Exhaust all legal cut points for this small non-monotone batch.
    sorted_lengths = sorted(lengths)
    best = len(lengths) * 32
    for k in range(3):
        for cut in itertools.combinations(range(1, len(lengths)), k):
            boundaries = (0, *cut, len(lengths))
            pairs = list(itertools.pairwise(boundaries))
            if min(b - a for a, b in pairs) >= 2:
                best = min(best, sum((b - a) * ((sorted_lengths[b - 1] + 3) // 4) * 4 for a, b in pairs))
    assert sum(c.width * len(c.rows) for c in chunks) == best


@pytest.mark.parametrize(
    "bad",
    [
        {"max_chunks": 0},
        {"max_chunks": True},
        {"min_rows": 1.5},
        {"min_rows": 0},
        {"alignment": -1},
        {"backbone_bf16": 1},
        {"min_saved_fraction": float("nan")},
        {"min_saved_fraction": 1.0},
        {"min_saved_fraction": False},
    ],
)
def test_bad_policy(bad):
    with pytest.raises(ValueError):
        SignatureBatching(**bad)


def test_invalid_padding_and_low_gain_use_dense_path():
    p = SignatureBatching(max_chunks=3, min_rows=2)
    a = sample().attention_mask
    for masked in (a.flip(1), a * 2, a[0], a[:2], torch.ones_like(a), mask_for([29, 30, 31, 32])):
        assert not plan_signature_chunks(masked, p)
    hole = a.clone()
    hole[1, 2] = 0
    empty = a.clone()
    empty[0].zero_()
    for mask in (hole, empty):
        assert not plan_signature_chunks(mask, p)
    assert not plan_signature_chunks(a, SignatureBatching())
    assert not plan_signature_chunks(a, SignatureBatching(max_chunks=2, min_saved_fraction=0.9))
    with pytest.raises(TypeError, match="SignatureBatching"):
        model(True)


@pytest.mark.parametrize("dropout", [0.0, 0.25])
def test_full_pairwise_loss_and_gradients_after_row_restoration(dropout):
    torch.manual_seed(193)
    a = model(dropout=dropout).train()
    b = copy.deepcopy(a)
    b.training_batching = SignatureBatching(max_chunks=2, alignment=1)
    batch = sample()
    torch.manual_seed(31)
    out0 = a(batch.input_ids, batch.attention_mask)
    torch.manual_seed(31)
    out1 = b(batch.input_ids, batch.attention_mask)
    assert a.backbone.seen == [(8, 32, torch.float32)]
    assert b.backbone.seen == [(4, 4, torch.float32), (4, 32, torch.float32)]
    for x, y in zip(out0, out1, strict=True):
        torch.testing.assert_close(x, y, atol=2.0e-6, rtol=1.0e-5)
    torch.manual_seed(92)
    l0, metrics0 = compute_orthogonal_signature_loss(a, batch)
    torch.manual_seed(92)
    l1, metrics1 = compute_orthogonal_signature_loss(b, batch)
    torch.testing.assert_close(l0, l1, atol=3e-6, rtol=1e-5)
    assert metrics0.keys() == metrics1.keys()
    l0.backward()
    l1.backward()
    for (kx, x), (ky, y) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        assert kx == ky and x.grad is not None and y.grad is not None
        torch.testing.assert_close(x.grad, y.grad, atol=2.0e-5, rtol=3.0e-5)
    assert set(a.state_dict()) == set(b.state_dict())


@pytest.mark.parametrize("chunks", [1, 2])
def test_bf16_backbone_fp32_head_and_master_params(chunks):
    torch.manual_seed(596)
    batch = sample()
    m = model(SignatureBatching(max_chunks=chunks, backbone_bf16=True)).train()
    assert all(v.dtype == torch.float32 for v in m.parameters())
    outputs = m(batch.input_ids, batch.attention_mask)
    assert all(t.dtype == torch.float32 for t in outputs)
    assert len(m.backbone.seen) == chunks and all(item[-1] == torch.bfloat16 for item in m.backbone.seen)
    loss, _ = compute_orthogonal_signature_loss(m, batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(
        p.grad is not None and p.grad.dtype == torch.float32 and torch.isfinite(p.grad).all()
        for p in m.parameters()
    )
    m.eval()
    m(batch.input_ids, batch.attention_mask)
    assert m.backbone.seen[-1] == (8, 32, torch.float32)
    with pytest.raises(ValueError, match="matching attention mask"):
        m.train()(batch.input_ids[:, :8], batch.attention_mask)


def test_opt_in_changes_resume_identity_only_after_state_creation():
    policies = [
        None,
        SignatureBatching(max_chunks=2),
        SignatureBatching(max_chunks=3),
        SignatureBatching(max_chunks=2, backbone_bf16=True),
    ]
    keys = []
    for p in policies:
        recipe = OrthogonalSignatureRecipe(
            state_builder=lambda cfg, policy=p: TorchTrainState(model=model(policy)),
            data_builder=lambda cfg: ([], {}),
            stream_id="signature-input",
        )
        recipe.build_state(None)
        keys.append(recipe.resume_identity())
    assert keys[0] == "signature-input" and len(set(keys)) == len(policies)
