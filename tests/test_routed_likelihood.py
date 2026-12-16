"""Unit and gradient tests for RoutedAuthorCausalLM & RoutedLikelihoodRecipe (18-Voice Token Likelihood)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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
