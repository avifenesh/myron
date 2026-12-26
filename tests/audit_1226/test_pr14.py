"""PR 14 follow-up, group rl: full fine-tune KL reference, replay with flat groups, RL slice eval."""

from __future__ import annotations

import math

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from myron.adapters import inject_lora
from myron.adapters.lora import disable_adapters
from myron.recipes import GrpoGroupPromptBatch, OnlineGrpoRecipe, compute_group_advantages
from myron.recipes.rl_grpo import RolloutTrajectoryGroup
from myron.recipes.sft_pref import SftBatch


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 16, d_model: int = 24) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def backbone(self, ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        e = self.emb(ids)
        steps = torch.arange(1, ids.shape[1] + 1, dtype=e.dtype).view(1, -1, 1)
        return self.q_proj(e + e.cumsum(dim=1) / steps)


def _lora_builder(seed: int = 5):
    def build():
        torch.manual_seed(seed)
        m = _TinyLM()
        inject_lora(m, target_suffixes=("q_proj",), rank=4, alpha=8.0)
        with torch.no_grad():
            for mod in m.modules():
                if hasattr(mod, "lora_b"):
                    mod.lora_b.normal_(0.0, 0.3)
        return m, m.backbone, m.head.weight

    return build


def _token_lp(bb, w, full: torch.Tensor, labels: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    logits = F.linear(bb(full[:, :-1]), w).float() / temperature
    tgt = labels[:, 1:]
    lp = torch.log_softmax(logits, dim=-1).gather(-1, tgt.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    return torch.where(tgt != -100, lp, torch.zeros_like(lp))


# --------------------------------------------------------------------------------------------
# 1. Full fine-tune reference with a builder that returns the same model object every call
# --------------------------------------------------------------------------------------------


def _wrapped_qwen(tie: bool):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    from myron.hf import wrap_hf_causal_lm

    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, head_dim=8, max_position_embeddings=64, attn_implementation="eager",
        tie_word_embeddings=tie,
    )
    model = Qwen3ForCausalLM(cfg).float()
    w = wrap_hf_causal_lm(
        model, lora_r=4, dtype=torch.float32, device="cpu", attn_implementation=None,
        gradient_checkpointing=False, load_tokenizer=False,
    )
    w.model.model.norm.weight.requires_grad_(True)  # a trainable weight outside the adapters
    return w


@pytest.mark.parametrize("tie", [False, True])
def test_pr14_rl_full_finetune_reference_with_as_builder(tie: bool) -> None:
    """WrappedCausalLM.as_builder() returns the same model on every call. 8e4658e built the reference with
    a second builder call, so ref_model was the policy and requires_grad_(False) froze the policy."""
    w = _wrapped_qwen(tie)
    build = w.as_builder()
    recipe = OnlineGrpoRecipe(
        model_builder=build,
        prompt_batches=[GrpoGroupPromptBatch(prompt_ids=torch.tensor([[1, 2]]), prompt_meta=(0,))],
        eval_slices={}, reward_verifier=lambda c, m: 0.0, group_size=2, gen_len=6, rollout_temperature=1.0,
        mode="grpo", kl_beta=0.1, chunk_size=16,
    )
    state = recipe.build_state(None)  # type: ignore[arg-type]
    policy = state.model
    trainable = [n for n, p in policy.named_parameters() if p.requires_grad]
    assert "model.norm.weight" in trainable and any("lora" in n for n in trainable)
    ref = state.extra["ref_model"]
    assert ref is not policy
    assert not any(p.requires_grad for p in ref.parameters())

    g = torch.Generator().manual_seed(3)
    full = torch.randint(0, 64, (2, 9), generator=g)
    labels = full.clone()
    labels[:, :3] = -100
    valid = labels[:, 1:] != -100
    with torch.no_grad():
        init_lp = _token_lp(w.backbone_fn, w.lm_head_weight, full, labels)
    traj = RolloutTrajectoryGroup(full, labels, init_lp.clone(), torch.tensor([[1.0, 0.0]]))
    recipe._generate_group_rollouts = lambda st, b, **k: traj  # type: ignore[method-assign]

    with torch.no_grad():
        for p in policy.parameters():
            if p.requires_grad:
                p.add_(0.3 * torch.randn_like(p))
    _, met = recipe.forward_and_loss(state, recipe._prompt_pool[0])
    assert met["kl_div"] > 1e-4

    with torch.no_grad():
        ref_lp = recipe._score(state, traj, labels[:, 1:], prefix="ref_")
        pol_lp = recipe._score(state, traj, labels[:, 1:])
        moved_lp = _token_lp(w.backbone_fn, w.lm_head_weight, full, labels)
    torch.testing.assert_close(ref_lp[valid], init_lp[valid])
    # Scoring the reference leaves the policy's own (moved) weights in place.
    torch.testing.assert_close(pol_lp[valid], moved_lp[valid])
    assert (pol_lp[valid] - init_lp[valid]).abs().max() > 1e-3
    assert all(p.requires_grad for n, p in policy.named_parameters() if n in trainable)


