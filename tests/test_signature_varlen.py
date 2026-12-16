"""Packed sequence isolation, gradient, dispatch and restoration checks."""

from __future__ import annotations

import copy
import itertools

import pytest
import torch
from torch.nn import functional as F

from myron.recipes import signature_varlen
from myron.recipes.orthogonal_signature import OrthogonalSignatureClassifier
from myron.recipes.signature_batching import SignatureBatching


def reference_attention(q, k, v, offsets, maximum, scale):
    bounds = offsets.tolist()
    assert bounds == [0, 5, 6, 17, 20] and maximum == 11
    outputs = []
    for a, b in itertools.pairwise(bounds):
        qs, ks, vs = (t[a:b].transpose(0, 1).unsqueeze(0) for t in (q, k, v))
        repeats = qs.shape[1] // ks.shape[1]
        out = F.scaled_dot_product_attention(
            qs,
            ks.repeat_interleave(repeats, dim=1),
            vs.repeat_interleave(repeats, dim=1),
            is_causal=True,
            scale=scale,
        )
        outputs.append(out.squeeze(0).transpose(0, 1))
    return torch.cat(outputs)


def make_models(lora=False):
    hf = pytest.importorskip("transformers", minversion="5.0.0")
    torch.manual_seed(1)
    cfg = hf.Qwen3Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=80,
        head_dim=8,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        attention_dropout=0.0,
        use_cache=False,
    )
    base = hf.Qwen3Model(cfg)
    if lora:
        peft = pytest.importorskip("peft")
        base = peft.get_peft_model(base, peft.LoraConfig(r=4, target_modules="all-linear"))
    dense = OrthogonalSignatureClassifier(base, 32, [1, 3], 5, sig_dim=8, prompt_dim=8, dropout=0.0).train()
    packed = copy.deepcopy(dense)
    packed.training_batching = SignatureBatching(packed_qwen3=True)
    ids = torch.randint(0, 256, (4, 11))
    mask = (torch.arange(11)[None, :] < torch.tensor([5, 1, 11, 3])[:, None]).long()
    return dense, packed, ids, mask


@pytest.mark.parametrize("lora", [False, True])
def test_varlen_gradient_and_row_isolation(monkeypatch, lora):
    monkeypatch.setattr(signature_varlen, "_kernel", reference_attention)
    dense, packed, ids, mask = make_models(lora)
    before = dense(ids, mask)
    after = packed(ids, mask)
    for x, y in zip(before, after, strict=True):
        torch.testing.assert_close(x, y, atol=3e-6, rtol=3e-5)
    sum(t.sum() for t in before).backward()
    sum(t.sum() for t in after).backward()
    for (k, p), (k2, q) in zip(dense.named_parameters(), packed.named_parameters(), strict=True):
        assert k == k2
        torch.testing.assert_close(p.grad, q.grad, atol=5e-5, rtol=2e-4)
    changed = ids.clone()
    changed[0] = (changed[0] + 37) % 256
    for original, new in zip(after, packed(changed, mask), strict=True):
        assert torch.equal(original[1:], new[1:])
        assert not torch.equal(original[0], new[0])


def test_restores_dispatch_on_failure_and_bypasses_dense_and_eval(monkeypatch):
    _, model, ids, mask = make_models()
    from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS

    original = set(ALL_ATTENTION_FUNCTIONS)

    def failure(*args):
        raise RuntimeError("kernel failure")

    monkeypatch.setattr(signature_varlen, "_kernel", failure)
    with pytest.raises(RuntimeError, match="kernel failure"):
        model(ids, mask)
    assert original == set(ALL_ATTENTION_FUNCTIONS)
    assert all(layer.self_attn.config is model.backbone.config for layer in model.backbone.layers)
    model(ids, torch.ones_like(mask))
    model.eval()(ids, mask)
    model.train()
    with pytest.raises(ValueError, match="right-padded"):
        model(ids, mask.flip(1))
    if hasattr(model.backbone, "activation_checkpointing_enable"):
        model.backbone.activation_checkpointing_enable()
    else:
        model.backbone.gradient_checkpointing_enable()
    with pytest.raises(ValueError, match="checkpointing"):
        model(ids, mask)


def test_packed_policy_is_unambiguous():
    with pytest.raises(ValueError, match="packed_qwen3"):
        SignatureBatching(packed_qwen3=True, max_chunks=2)
    with pytest.raises(ValueError, match="packed_qwen3"):
        SignatureBatching(packed_qwen3=1)
    assert SignatureBatching(packed_qwen3=True).identity() != SignatureBatching().identity()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA varlen kernel")
def test_real_packed_qwen3_cuda():
    pytest.importorskip("torch.nn.attention.varlen")
    if not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 kernel")
    a, b, ids, mask = make_models()
    for model in (a, b):
        model.backbone.to(dtype=torch.bfloat16)
        model.cuda()
    ids, mask = ids.cuda(), mask.cuda()
    x, y = a(ids, mask), b(ids, mask)
    for v, w in zip(x, y, strict=True):
        torch.testing.assert_close(v, w, atol=0.025, rtol=0.08)
    y[0].sum().backward()
    assert torch.isfinite(b.backbone.embed_tokens.weight.grad).all()
