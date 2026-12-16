from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

from myron.backends.torch_cuda.runner import TorchTrainState
from myron.protocol import RunConfig
from myron.recipes.routed_mtp import (
    RoutedAuthorMTP,
    RoutedMTPBatch,
    RoutedMTPRecipe,
    cluster_mtp_confidence_logprobs,
    compute_routed_mtp_loss,
)


@dataclass
class _TrunkOut:
    last_hidden_state: torch.Tensor
    hidden_states: tuple[torch.Tensor, ...]


class _TinyFrozenCausalTrunk(nn.Module):
    def __init__(self, vocab_size: int = 96, hidden_size: int = 32) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.l1 = nn.Linear(hidden_size, hidden_size, bias=False)
        self.l2 = nn.Linear(hidden_size, hidden_size, bias=False)
        self.l3 = nn.Linear(hidden_size, hidden_size, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def forward(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor, **kwargs) -> _TrunkOut:
        h1 = inputs_embeds + torch.tanh(self.l1(inputs_embeds))
        h2 = h1 + torch.tanh(self.l2(h1))
        h3 = h2 + torch.tanh(self.l3(h2))
        return _TrunkOut(last_hidden_state=h3, hidden_states=(inputs_embeds, h1, h2, h3))


class _TinyFrozenCausalLM(nn.Module):
    def __init__(self, vocab_size: int = 96, hidden_size: int = 32) -> None:
        super().__init__()
        self.model = _TinyFrozenCausalTrunk(vocab_size, hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.model.embed


def test_routed_mtp_no_future_leakage_and_grad_flow(tmp_path) -> None:
    torch.manual_seed(7)
    base = _TinyFrozenCausalLM(vocab_size=96, hidden_size=32)
    mtp_model = RoutedAuthorMTP(
        base,
        n_authors=6,
        horizons=4,
        n_heads=4,
        intermediate_size=64,
        rank=4,
        alpha=8.0,
        vocab_tile_tokens=32,
    )

    # Trunk + lm_head must be 100% frozen; MTP drafter + depth fusion must be trainable
    for p in mtp_model.trunk.parameters():
        assert not p.requires_grad
    for p in mtp_model.lm_head.parameters():
        assert not p.requires_grad
    trainable = [n for n, p in mtp_model.named_parameters() if p.requires_grad]
    assert any("mtp_block" in n for n in trainable)
    assert any("depth_fusion" in n for n in trainable)

    ids = torch.randint(1, 96, (4, 16))
    mask = torch.ones_like(ids)
    cands = torch.tensor([[0, 1, 2], [1, 0, 3], [2, 4, 5], [3, 1, 2]], dtype=torch.long)
    ws = torch.ones_like(ids, dtype=torch.float32)
    batch = RoutedMTPBatch(input_ids=ids, attention_mask=mask, candidate_authors=cands, word_start_mask=ws)

    loss, metrics = compute_routed_mtp_loss(mtp_model, batch)
    assert torch.isfinite(loss)
    loss.backward()
    assert mtp_model.mtp_block.eh_proj.lora_b.grad is not None
    assert float(mtp_model.mtp_block.eh_proj.lora_b.grad.norm().item()) > 0.0
    assert mtp_model.mtp_block.o_proj.base.weight.grad is not None
    assert "mtp_k2_win" in metrics and "mtp_k3_win" in metrics and "mtp_k4_win" in metrics

    # Strict causal anti-leakage test: mutating future token t=12 must NEVER alter MTP predictions
    # for targets strictly before t=12 (e.g. horizon k=2 at slot t=8 predicting target t=10)!
    mtp_model.eval()
    ids_b = ids.clone()
    ids_b[:, 12] = (ids_b[:, 12] + 17) % 95 + 1
    with torch.no_grad():
        hs_a, emb_a = mtp_model.encode_trunk(ids, mask)
        # Note: _TinyFrozenCausalTrunk is position-wise, so trunk[:12] is identical; verify MTP causal attention!
        out_a = mtp_model.score_candidates_from_trunk(mtp_model.fuse_trunk(hs_a), emb_a, ids, mask, cands)
        hs_b, emb_b = mtp_model.encode_trunk(ids_b, mask)
        out_b = mtp_model.score_candidates_from_trunk(mtp_model.fuse_trunk(hs_b), emb_b, ids_b, mask, cands)
        # At horizon k=2 (index 1), slot t=8 predicts target t=10 using inputs up to t=9 (< 12)
        assert torch.allclose(out_a["logprobs"][1][:, :, :9], out_b["logprobs"][1][:, :, :9], atol=1e-5)
        # At horizon k=3 (index 2), slot t=8 predicts target t=11 using inputs up to t=10 (< 12)
        assert torch.allclose(out_a["logprobs"][2][:, :, :9], out_b["logprobs"][2][:, :, :9], atol=1e-5)

    # Verify evaluate_slice and cluster_mtp_confidence_logprobs
    recipe = RoutedMTPRecipe(
        state_builder=lambda cfg: TorchTrainState(model=mtp_model),
        data_builder=lambda cfg: ([batch], {"val": [batch]}),
    )
    pr = recipe.parity_gate(TorchTrainState(model=mtp_model))
    assert pr.passed
    sm = recipe.evaluate_slice(TorchTrainState(model=mtp_model), "val", [batch])
    assert 0.0 <= sm.score <= 1.0
    assert "ba_speculative_tau" in sm.aux

    # Mixed-precision bfloat16 trunk test: verify FP32 master LoRA weights & zero dtype mismatch
    bf16_base = _TinyFrozenCausalLM(vocab_size=96, hidden_size=32).to(dtype=torch.bfloat16)
    bf16_mtp = RoutedAuthorMTP(bf16_base, n_authors=4, horizons=3, n_heads=4, intermediate_size=64, rank=4, alpha=8.0)
    assert bf16_mtp.mtp_block.eh_proj.lora_a.weight.dtype == torch.float32
    assert bf16_mtp.mtp_block.eh_proj.lora_b.dtype == torch.float32
    assert bf16_mtp.mtp_block.eh_proj.base.weight.dtype == torch.bfloat16
    loss_bf16, _ = bf16_recipe_loss = compute_routed_mtp_loss(
        bf16_mtp,
        RoutedMTPBatch(
            input_ids=ids,
            attention_mask=mask,
            candidate_authors=torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]], dtype=torch.long),
            word_start_mask=ws,
        ),
    )
    assert torch.isfinite(loss_bf16)
    loss_bf16.backward()

    base_lp = np.random.default_rng(0).normal(size=(6, 6))
    mtp_lp = np.random.default_rng(1).normal(size=(6, 6))
    fused = cluster_mtp_confidence_logprobs(base_lp, mtp_lp, ["g0", "g0", "g1", "g1", "g2", "g3"])
    assert fused.shape == (6, 6)
    assert np.allclose(np.exp(fused).sum(axis=1), 1.0, atol=1e-6)


def test_mtp_chunked_logps_match_dense_gradients_without_saving_logits() -> None:
    torch.manual_seed(32)
    model = RoutedAuthorMTP(_TinyFrozenCausalLM(97, 32), n_heads=4, vocab_tile_tokens=5)
    targets = torch.randint(0, 97, (4, 11))[:, 2:]
    mask = torch.tensor([9, 4, 0, 5])[:, None] > torch.arange(9)
    upstream = torch.randn(4, 9)
    for valid in (None, mask, torch.zeros_like(mask)):
        h = torch.randn(4, 11, 32)[:, 2:].requires_grad_()
        expected = model.lm_head(h).log_softmax(-1).gather(2, targets[..., None]).squeeze(2)
        if valid is not None:
            expected = expected * valid
        grad_ref = torch.autograd.grad(expected, h, upstream)[0]
        saved = []

        def pack(t: torch.Tensor) -> torch.Tensor:
            saved.append(t.shape)
            return t

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
            lp, top, prob = model._tiled_token_stats(h, targets, valid_mask=valid)
        assert top is None and prob is None
        assert all(len(shape) == 0 or shape[-1] != 97 for shape in saved)
        torch.testing.assert_close(lp, expected)
        torch.testing.assert_close(torch.autograd.grad(lp, h, upstream)[0], grad_ref)
    assert model.lm_head.weight.grad is None


def test_mtp_biased_head_and_acceptance_match_dense() -> None:
    torch.manual_seed(91)
    for bias in (False, True):
        base = _TinyFrozenCausalLM(97, 32)
        if bias:
            base.lm_head = nn.Linear(32, 97, bias=True)
        model = RoutedAuthorMTP(base, n_heads=4, vocab_tile_tokens=5)
        h = torch.randn(2, 7, 32, requires_grad=True)
        targets = torch.randint(0, 97, (2, 7))
        scores = model.lm_head(h)
        expected = scores.log_softmax(-1).gather(2, targets[..., None]).squeeze(2)
        lp, top, prob = model._tiled_token_stats(h, targets, need_accept_stats=True)
        torch.testing.assert_close(lp, expected)
        torch.testing.assert_close(top, (scores.argmax(-1) == targets).float())
        torch.testing.assert_close(prob, expected.exp())
        train_lp = model._tiled_token_stats(h, targets)[0]
        torch.testing.assert_close(train_lp, expected)
        torch.testing.assert_close(
            torch.autograd.grad(train_lp.sum(), h)[0], torch.autograd.grad(expected.sum(), h)[0]
        )
