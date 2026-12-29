"""Audit 2026-12-29, group `routed`: routed MTP, routed likelihood and the Qwen style recipe."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from myron.backends.torch_cuda.runner import CudaEngineRunner, TorchTrainState
from myron.protocol import RunConfig
from myron.recipes.routed_mtp import (
    RoutedAuthorMTP,
    RoutedMTPBatch,
    RoutedMTPRecipe,
    compute_routed_mtp_loss,
)

VOCAB, HIDDEN = 96, 64


class _Trunk(nn.Module):
    """Three residual layers, each row and position on its own, that expose every hidden state."""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, HIDDEN)
        self.q_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.v_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.o_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def forward(self, inputs_embeds: torch.Tensor, **kwargs) -> SimpleNamespace:
        states = [inputs_embeds]
        for layer in (self.q_proj, self.v_proj, self.o_proj):
            states.append(states[-1] + torch.tanh(layer(states[-1])))
        return SimpleNamespace(last_hidden_state=states[-1], hidden_states=tuple(states))


class _CausalLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = _Trunk()
        self.lm_head = nn.Linear(HIDDEN, VOCAB, bias=False)


# ---------------------------------------------------------------------------
# L3-1 and RC5-1: RoutedAuthorMTP stepped its drafter block, norms and depth fusion in the
# trunk's BF16 or FP16, so small AdamW updates rounded away (BF16) or became NaN (FP16).
# ---------------------------------------------------------------------------


def _mtp(dtype: torch.dtype) -> RoutedAuthorMTP:
    torch.manual_seed(3)
    return RoutedAuthorMTP(_CausalLM().to(dtype), n_authors=4, horizons=3, n_heads=4, rank=4, alpha=8.0)


def _mtp_batch() -> RoutedMTPBatch:
    ids = torch.randint(1, VOCAB, (4, 12), generator=torch.Generator().manual_seed(5))
    # Every author is a candidate of some row, so every routed tensor gets a gradient.
    authors = torch.tensor([[0, 1, 2], [1, 2, 3], [2, 3, 0], [3, 0, 1]])
    return RoutedMTPBatch(input_ids=ids, attention_mask=torch.ones_like(ids), candidate_authors=authors)


def _mtp_recipe(model: RoutedAuthorMTP) -> RoutedMTPRecipe:
    return RoutedMTPRecipe(lambda cfg: TorchTrainState(model=model), lambda cfg: ([_mtp_batch()], {}))


def _train_mtp(model: RoutedAuthorMTP, run_dir: Path, steps: int) -> None:
    """The runner's AdamW at the default learning rate, held at its peak."""
    cfg = RunConfig(run_dir=run_dir, total_steps=steps, warmup_steps=0, min_lr_ratio=1.0, eval_every=0, ckpt_every=0)
    assert CudaEngineRunner(cfg).run(_mtp_recipe(model)).completed_steps == steps


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mtp_trains_fp32_weights_and_computes_in_the_trunk_dtype(dtype) -> None:
    model = _mtp(dtype)
    low = {k: p.dtype for k, p in model.named_parameters() if p.requires_grad and p.dtype != torch.float32}
    assert not low, f"{len(low)} trainable tensors are not FP32: {low}"
    assert {p.dtype for p in model.parameters() if not p.requires_grad} == {dtype}
    # The rotary frequencies must not pass through the trunk dtype either.
    assert torch.equal(model.mtp_block.inv_freq, _mtp(torch.float32).mtp_block.inv_freq)

    batch = _mtp_batch()
    states, embedded = model.encode_trunk(batch.input_ids, batch.attention_mask)
    fused = model.fuse_trunk(states)
    drafted = model.mtp_block(fused, embedded, batch.attention_mask, torch.arange(4), horizon_idx=1)
    assert fused.dtype == drafted.dtype == dtype


def test_mtp_on_a_bf16_trunk_keeps_every_small_adamw_update(tmp_path) -> None:
    model = _mtp(torch.bfloat16)
    start = {k: p.detach().clone() for k, p in model.named_parameters() if p.requires_grad}
    _train_mtp(model, tmp_path, steps=20)
    after = dict(model.named_parameters())
    moved = {k: (after[k].detach() != before).float().mean().item() for k, before in start.items()}
    stuck = {k: round(share, 3) for k, share in moved.items() if share < 0.99}
    assert not stuck, f"share of entries that changed in 20 steps: {stuck}"


def test_mtp_on_an_fp16_trunk_stays_finite(tmp_path) -> None:
    model = _mtp(torch.float16)
    _train_mtp(model, tmp_path, steps=1)
    broken = [k for k, p in model.named_parameters() if p.requires_grad and not torch.isfinite(p).all()]
    assert not broken, f"NaN or inf after one optimizer step: {broken}"
    assert _mtp_recipe(model).parity_gate(TorchTrainState(model=model)).passed
    assert torch.isfinite(compute_routed_mtp_loss(model, _mtp_batch())[0])


def test_mtp_run_stops_when_the_whole_model_was_cast_below_fp32(tmp_path) -> None:
    model = _mtp(torch.bfloat16).to(torch.bfloat16)
    with pytest.raises(RuntimeError, match="below FP32"):
        _train_mtp(model, tmp_path, steps=1)
