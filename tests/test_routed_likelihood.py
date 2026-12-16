"""Unit and gradient tests for RoutedAuthorCausalLM & RoutedLikelihoodRecipe (18-Voice Token Likelihood)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from myron.backends.torch_cuda.runner import CudaEngineRunner, TorchTrainState
from myron.protocol import RunConfig
from myron.recipes.routed_likelihood import (
    RoutedAuthorCausalLM,
    RoutedLikelihoodBatch,
    RoutedLikelihoodRecipe,
    compute_routed_likelihood_loss,
)


@dataclass
class _CausalTrunkOut:
    last_hidden_state: torch.Tensor


class _TinyTrunk(nn.Module):
    def __init__(self, vocab: int = 96, hidden: int = 32) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, hidden, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed_tokens

    def forward(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor, **kwargs) -> _CausalTrunkOut:
        def _blk(x: torch.Tensor) -> torch.Tensor:
            return x + torch.tanh(self.down_proj(self.q_proj(x)))

        if self.training and inputs_embeds.requires_grad:
            h = torch.utils.checkpoint.checkpoint(_blk, inputs_embeds, use_reentrant=False)
        else:
            h = _blk(inputs_embeds)
        return _CausalTrunkOut(last_hidden_state=h)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab: int = 96, hidden: int = 32) -> None:
        super().__init__()
        self.model = _TinyTrunk(vocab=vocab, hidden=hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)


def test_routed_author_causal_lm_learns_sibling_likelihood_separation(tmp_path: Path) -> None:
    torch.manual_seed(19)
    # Author 0 prefers token 11; Author 1 prefers token 22
    seq0 = torch.full((4, 10), 11, dtype=torch.long)
    seq1 = torch.full((4, 10), 22, dtype=torch.long)
    ids = torch.cat([seq0, seq1], dim=0)
    att = torch.ones_like(ids)
    true_a = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
    neg_a = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0], dtype=torch.long)
    batch = RoutedLikelihoodBatch(input_ids=ids, attention_mask=att, true_authors=true_a, neg_authors=neg_a)

    def build_state(_cfg: RunConfig) -> TorchTrainState:
        base = _TinyCausalLM(vocab=64, hidden=24)
        routed = RoutedAuthorCausalLM(base, n_authors=4, n_prefix_tokens=4, rank=8, alpha=16.0, vocab_tile_tokens=32)
        return TorchTrainState(model=routed)

    def build_data(_cfg: RunConfig):
        def stream():
            while True:
                yield batch

        return stream(), {"val_pair": [batch]}

    recipe = RoutedLikelihoodRecipe(state_builder=build_state, data_builder=build_data)
    cfg = RunConfig(
        run_dir=tmp_path / "run_routed",
        total_steps=20,
        warmup_steps=2,
        lr=2e-2,
        eval_every=10,
        ckpt_every=20,
        primary_metric="val_pair",
        higher_is_better=True,
    )
    receipt = CudaEngineRunner(cfg).run(recipe)
    assert receipt.completed_steps == 20
    assert receipt.best_primary is not None and receipt.best_primary >= 0.99


@pytest.mark.parametrize("head",["recompute","precompute"])
@pytest.mark.parametrize("dtype",[torch.float32,torch.bfloat16])
def test_bounded_head_matches_loss_and_all_gradients(head,dtype):
    def build(mode):
        torch.manual_seed(84)
        net=RoutedAuthorCausalLM(_TinyCausalLM().to(dtype), n_authors=4,n_prefix_tokens=3,
            rank=3,alpha=6.,vocab_tile_tokens=7,training_head=mode)
        with torch.no_grad():
            for layer in net.routed_layers:
                layer.lora_b.normal_(0.,.025)
        return net

    a, b = build("standard"), build(head)
    assert set(a.state_dict()) == set(b.state_dict())
    batch = RoutedLikelihoodBatch(
        torch.randint(0, 96, (4, 11)),
        (torch.arange(11) < torch.tensor([[11], [3], [8], [2]])).long(),
        torch.tensor([0, 1, 2, 3]),
        torch.tensor([3, 0, 1, 2]),
    )
    torch.manual_seed(44)
    before, _ = compute_routed_likelihood_loss(a, batch)
    before.backward()
    torch.manual_seed(44)
    after, _ = compute_routed_likelihood_loss(b, batch)
    after.backward()
    torch.testing.assert_close(before, after, atol=1e-6, rtol=1e-6)
    for (ka, x), (kb, y) in zip(a.named_parameters(), b.named_parameters(), strict=True):
        assert ka == kb
        if x.requires_grad:
            assert x.grad is not None and y.grad is not None
            if dtype == torch.float32:
                torch.testing.assert_close(x.grad, y.grad, atol=2e-6, rtol=1e-5)
            else:
                error = (x.grad - y.grad).norm() / x.grad.norm().clamp_min(1e-9)
                assert error < 0.04, (ka, error)


@pytest.mark.parametrize("has_bias", [False, True])
def test_frozen_head_nonuniform_upstream_and_saved_state(has_bias):
    from myron.recipes.routed_likelihood import _FrozenHeadLogprobs

    torch.manual_seed(4)
    h = torch.randn(23, 16, requires_grad=True)
    weight = torch.randn(101, 16)
    bias = torch.randn(101) if has_bias else None
    ids = torch.randint(0, 101, (23,))
    upstream = torch.linspace(-1.5, 2.25, 23)
    expected = nn.functional.linear(h, weight, bias).log_softmax(-1).gather(1, ids[:, None]).squeeze(-1)
    saved = []

    def remember(t):
        saved.append(t.shape)
        return t

    with torch.autograd.graph.saved_tensors_hooks(remember, lambda t: t):
        actual = _FrozenHeadLogprobs.apply(h, weight, bias, ids, 7)
    assert saved == [h.shape]
    torch.testing.assert_close(expected, actual, atol=4e-6, rtol=2e-6)
    dx = torch.autograd.grad(actual, h, upstream)[0]
    ref = torch.autograd.grad(expected, h, upstream)[0]
    torch.testing.assert_close(dx, ref, atol=5e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="frozen"):
        _FrozenHeadLogprobs.apply(h, weight.requires_grad_(), bias, ids, 7)


def test_bf16_adapters_preserve_masters_and_eval_and_resume_key():
    keys = []
    nets = []
    for policy in ({}, {"training_head": "precompute"}, {"adapter_bf16": True}, {"training_head": "recompute"}):
        torch.manual_seed(10)
        net = RoutedAuthorCausalLM(_TinyCausalLM(), n_authors=4, rank=4, **policy)
        with torch.no_grad():
            for layer in net.routed_layers:
                layer.lora_b.normal_(0.0, 0.025)
        recipe = RoutedLikelihoodRecipe(
            state_builder=lambda cfg, m=net: TorchTrainState(model=m),
            data_builder=lambda cfg: ([], {}),
            stream_id="probe",
        )
        recipe.build_state(None)
        keys.append(recipe.resume_identity())
        nets.append(net)
    assert len(set(keys)) == 4 and keys[0] == "probe"
    ids = torch.randint(0, 96, (3, 7))
    mask = torch.ones_like(ids)
    routes = torch.arange(3)
    with torch.no_grad():
        ref = nets[0].eval().sequence_mean_logprobs(ids, mask, routes)[0]
        for net in nets[1:]:
            assert torch.equal(ref, net.eval().sequence_mean_logprobs(ids, mask, routes)[0])
    model = nets[2].train()
    model.sequence_mean_logprobs(ids, mask, routes)[0].sum().backward()
    for p in model.parameters():
        if p.requires_grad:
            assert p.dtype == torch.float32 and p.grad is not None and torch.isfinite(p.grad).all()


def test_bounded_head_fails_closed():
    for bad in (0, False, -3, 1.5):
        with pytest.raises(ValueError, match="vocab_tile_tokens"):
            RoutedAuthorCausalLM(_TinyCausalLM(), vocab_tile_tokens=bad)
    with pytest.raises(ValueError, match="training_head"):
        RoutedAuthorCausalLM(_TinyCausalLM(), training_head="unknown")
    with pytest.raises(TypeError, match="adapter_bf16"):
        RoutedAuthorCausalLM(_TinyCausalLM(), adapter_bf16=1)
    net = _TinyCausalLM()
    net.lm_head = nn.Linear(32, 96, bias=True)
    with pytest.raises(ValueError, match="bias-free"):
        RoutedAuthorCausalLM(net, training_head="recompute")
