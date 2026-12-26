"""Audit 2026-12-26, area `rl`: online RL (GRPO / DAPO / Dr.GRPO / GSPO) and DPO/SMPO losses.

References written out in this file:
- TRL 1.20 `GRPOTrainer._compute_loss` (loss_type grpo / dr_grpo / dapo, importance_sampling_level
  token / sequence, beta * k3 added per token BEFORE the loss_type aggregation).
- TRL 1.20 advantage: (r - mean) / (nanstd(r) + 1e-4), nanstd with Bessel correction.
- TRL 1.20 `selective_log_softmax(logits / temperature)` for policy / old / ref logprobs.
- DAPO (Yu et al. 2025) eq. for token-level loss over the whole batch and dynamic sampling.
- TRL 1.20 `DPOTrainer` sigmoid loss on summed completion logprobs, DPOConfig beta=0.1, no NLL term.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from myron.adapters import inject_lora
from myron.adapters.lora import disable_adapters
from myron.backends.torch_cuda.runner import TorchTrainState
from myron.recipes import (
    GrpoGroupPromptBatch,
    OnlineGrpoRecipe,
    apply_dapo_overlong_penalty,
    compute_group_advantages,
    compute_rl_policy_loss,
    compute_smpo_loss,
    mask_post_eos_labels,
)
from myron.recipes.rl_grpo import RolloutTrajectoryGroup
from myron.recipes.sft_pref import PreferenceBatch, SftPreferenceRecipe


# --------------------------------------------------------------------------------------------
# Reference implementations
# --------------------------------------------------------------------------------------------


def trl_grpo_loss(
    new_lp: torch.Tensor,
    old_lp: torch.Tensor,
    ref_lp: torch.Tensor | None,
    mask: torch.Tensor,
    adv: torch.Tensor,
    *,
    loss_type: str,
    eps_low: float,
    eps_high: float,
    beta: float,
    max_completion_length: int,
    level: str = "token",
    num_items_in_batch: float | None = None,
) -> torch.Tensor:
    """TRL 1.20 GRPOTrainer._compute_loss, single process, no grad accumulation."""
    mask_f = mask.float()
    adv2 = adv.reshape(-1, 1)
    log_ratio = new_lp - old_lp
    if level == "token":
        log_w = log_ratio
    else:
        log_w = ((log_ratio * mask_f).sum(-1) / mask_f.sum(-1).clamp(min=1.0)).unsqueeze(-1)
    coef_1 = torch.exp(log_w)
    coef_2 = torch.clamp(coef_1, 1 - eps_low, 1 + eps_high)
    per_token_loss = -torch.min(coef_1 * adv2, coef_2 * adv2)
    if beta != 0.0:
        per_token_kl = torch.exp(ref_lp - new_lp) - (ref_lp - new_lp) - 1
        per_token_loss = per_token_loss + beta * per_token_kl
    if loss_type == "grpo":
        return ((per_token_loss * mask_f).sum(-1) / mask_f.sum(-1).clamp(min=1.0)).mean()
    if loss_type == "dr_grpo":
        return (per_token_loss * mask_f).sum() / (per_token_loss.size(0) * max_completion_length)
    if loss_type == "dapo":
        n = mask_f.sum() if num_items_in_batch is None else torch.tensor(float(num_items_in_batch))
        return (per_token_loss * mask_f).sum() / n.clamp(min=1.0)
    raise ValueError(loss_type)


def _ragged_mask(lengths: list[int], width: int, prompt: int = 0) -> torch.Tensor:
    m = torch.zeros((len(lengths), width), dtype=torch.bool)
    for i, n in enumerate(lengths):
        m[i, prompt : prompt + n] = True
    return m


class TinyLM(nn.Module):
    def __init__(self, vocab: int = 16, d_model: int = 24) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def backbone(self, ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        e = self.emb(ids)
        steps = torch.arange(1, ids.shape[1] + 1, dtype=e.dtype).view(1, -1, 1)
        return self.q_proj(e + e.cumsum(dim=1) / steps)


def _tiny_builder(seed: int = 5, lora: bool = True):
    def build():
        torch.manual_seed(seed)
        m = TinyLM()
        if lora:
            inject_lora(m, target_suffixes=("q_proj",), rank=4, alpha=8.0)
            with torch.no_grad():
                for mod in m.modules():
                    if hasattr(mod, "lora_b"):
                        mod.lora_b.normal_(0.0, 0.3)  # policy != reference
        return m, m.backbone, m.head.weight

    return build


def _state(recipe: OnlineGrpoRecipe) -> TorchTrainState:
    return recipe.build_state(None)  # type: ignore[arg-type]


# --------------------------------------------------------------------------------------------
# rl01: training / old / ref logprobs ignore the rollout sampling temperature
# --------------------------------------------------------------------------------------------


def test_rl01_old_logprobs_use_sampling_temperature() -> None:
    """Rollouts are drawn from softmax(logits / T); TRL scores them with log_softmax(logits / T).

    Myron samples at `rollout_temperature` (default 0.85; experiments use 0.55-0.65) but computes
    old / new / ref logprobs at T=1, so the policy gradient is taken for a different policy than
    the one that generated the data.
    """
    temp = 0.5
    recipe = OnlineGrpoRecipe(
        model_builder=_tiny_builder(),
        prompt_batches=[GrpoGroupPromptBatch(prompt_ids=torch.tensor([[1, 2, 3]]), prompt_meta=(0,))],
        eval_slices={},
        reward_verifier=lambda c, m: 0.0,
        group_size=4,
        gen_len=5,
        rollout_temperature=temp,
        kl_beta=0.0,
        chunk_size=8,
    )
    state = _state(recipe)
    torch.manual_seed(0)
    traj = recipe._generate_group_rollouts(state, recipe._prompt_pool[0])
    bb, w = state.extra["backbone_fn"], state.extra["lm_head_weight"]
    with torch.no_grad():
        logits = F.linear(bb(traj.full_ids[:, :-1]), w).float() / temp
        lab = traj.response_labels[:, 1:]
        ref = F.log_softmax(logits, -1).gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    valid = lab != -100
    torch.testing.assert_close(traj.old_token_logprobs[valid], ref[valid], atol=1e-5, rtol=1e-5)


# --------------------------------------------------------------------------------------------
# rl02: KL term aggregated as a global token mean regardless of loss mode
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["grpo", "dr_grpo"])
def test_rl02_kl_aggregated_like_policy_term(mode: str) -> None:
    """TRL adds beta * k3 per token, then applies the loss_type aggregation to the sum.

    Myron always divides the KL by the total active tokens: in `grpo` mode this re-weights the KL
    by sequence length, in `dr_grpo` mode it is (B * L_max / active_tokens) times stronger than TRL.
    """
    torch.manual_seed(1)
    b, width, gen_len = 4, 16, 16
    mask = _ragged_mask([2, 5, 12, 16], width)
    new = torch.randn(b, width).requires_grad_(True)
    old = new.detach()
    ref = new.detach() + 0.3 * torch.randn(b, width)
    adv = torch.randn(b)
    eps = (0.2, 0.2) if mode == "grpo" else (0.2, 0.28)
    loss_m, _ = compute_rl_policy_loss(
        new, old, ref, mask, adv, mode=mode, eps_low=eps[0], eps_high=eps[1], kl_beta=0.1,
        dr_grpo_length_cap=gen_len,
    )
    loss_t = trl_grpo_loss(
        new, old, ref, mask, adv, loss_type=mode, eps_low=eps[0], eps_high=eps[1], beta=0.1,
        max_completion_length=gen_len,
    )
    torch.testing.assert_close(loss_m, loss_t, atol=1e-6, rtol=1e-5)


# --------------------------------------------------------------------------------------------
# rl03: DAPO token-level normalisation is per micro-batch, not per accumulated batch
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["dapo", "gspo"])
def test_rl03_dapo_token_mean_across_grad_accum(mode: str) -> None:
    """DAPO eq. (token-level): 1 / sum_i |o_i| over the whole batch; TRL uses num_items_in_batch
    across the accumulation window. CudaEngineRunner called forward_and_loss grad_accum times and
    backpropped loss / grad_accum, so each micro-batch was normalised by its own tokens.

    Fix-round note: the original body compared `la / accum + lb / accum` of compute_rl_policy_loss with
    the TRL big-batch loss, i.e. it hard-coded the old runner's 1/G scaling, which no recipe-side change
    can satisfy. The lead's shared contract replaces that scaling: the runner sums
    `recipe.loss_item_count` over the G micro-batches (N) and backprops loss_i * n_i / N, while
    forward_and_loss returns the mean over its own items. This test drives the recipe exactly that way
    and compares the gradient with one TRL big batch.
    """
    torch.manual_seed(2)
    build = _tiny_builder()
    batches = [
        GrpoGroupPromptBatch(prompt_ids=torch.tensor([[1, 2]]), prompt_meta=(0,)),
        GrpoGroupPromptBatch(prompt_ids=torch.tensor([[3, 4]]), prompt_meta=(1,)),
    ]
    recipe = OnlineGrpoRecipe(
        model_builder=build, prompt_batches=batches, eval_slices={}, reward_verifier=lambda c, m: 0.0,
        group_size=2, gen_len=10, rollout_temperature=1.0, mode=mode, kl_beta=0.1, chunk_size=8,
    )
    state = _state(recipe)
    model, bb, w = state.model, state.extra["backbone_fn"], state.extra["lm_head_weight"]
    from myron.backends.torch_cuda.kernels import chunked_token_logprobs

    width = 12
    trajs = {}
    for b, lens, rew in ((batches[0], [2, 3], [1.0, 0.0]), (batches[1], [10, 9], [0.0, 1.0])):
        full = torch.randint(0, 16, (2, width))
        labels = full.clone()
        labels[:, :2] = -100
        for i, n in enumerate(lens):
            labels[i, 2 + n :] = -100
        with torch.no_grad():
            old = chunked_token_logprobs(bb(full[:, :-1]), w, labels[:, 1:], chunk_size=8) - 0.05
        trajs[id(b)] = RolloutTrajectoryGroup(full, labels, old, torch.tensor([rew]))
    recipe._generate_group_rollouts = lambda st, b, **k: trajs[id(b)]  # type: ignore[method-assign]

    params = [p for p in model.parameters() if p.requires_grad]
    counts = [recipe.loss_item_count(state, b) for b in batches]
    total = sum(counts)
    for b, n in zip(batches, counts):
        loss, _ = recipe.forward_and_loss(state, b)
        (loss * (n / total)).backward()
    g_m = [p.grad.clone() for p in params]
    for p in params:
        p.grad = None

    full = torch.cat([trajs[id(b)].full_ids for b in batches])
    labels = torch.cat([trajs[id(b)].response_labels for b in batches])
    old = torch.cat([trajs[id(b)].old_token_logprobs for b in batches])
    adv = torch.cat([compute_group_advantages(trajs[id(b)].rewards)[0].reshape(-1) for b in batches])
    mask = labels[:, 1:] != -100
    with torch.no_grad(), disable_adapters(model):
        ref = chunked_token_logprobs(bb(full[:, :-1]), w, labels[:, 1:], chunk_size=8)
    new = chunked_token_logprobs(bb(full[:, :-1]), w, labels[:, 1:], chunk_size=8)
    ref_loss = trl_grpo_loss(
        new, old, ref, mask, adv, loss_type="grpo" if mode == "gspo" else mode, eps_low=0.2,
        eps_high=0.28, beta=0.1, max_completion_length=width, level="sequence" if mode == "gspo" else "token",
    )
    ref_loss.backward()
    for gm, p in zip(g_m, params):
        torch.testing.assert_close(gm, p.grad, atol=1e-6, rtol=1e-5)


# --------------------------------------------------------------------------------------------
# rl04: filter_zero_variance_groups does not filter: flat groups stay in the normaliser
# --------------------------------------------------------------------------------------------


def test_rl04_dynamic_sampling_drops_flat_groups_from_normaliser() -> None:
    """DAPO dynamic sampling keeps only groups with 0 < acc < 1, so the token-level denominator
    counts only their tokens. With `filter_zero_variance_groups=True` Myron keeps the flat groups'
    tokens in `total_active_tokens` (and resamples only if EVERY group is flat), shrinking the
    gradient by the active-token fraction.
    """
    build = _tiny_builder()
    recipe = OnlineGrpoRecipe(
        model_builder=build,
        prompt_batches=[GrpoGroupPromptBatch(prompt_ids=torch.tensor([[1, 2], [3, 4]]), prompt_meta=(0, 1))],
        eval_slices={},
        reward_verifier=lambda c, m: 0.0,
        group_size=4,
        gen_len=6,
        rollout_temperature=1.0,  # fix-round plumbing: the reference below scores at T=1 (rl01)
        mode="dapo",
        kl_beta=0.0,
        chunk_size=8,
        filter_zero_variance_groups=True,
    )
    state = _state(recipe)
    bb, w = state.extra["backbone_fn"], state.extra["lm_head_weight"]
    torch.manual_seed(3)
    full = torch.randint(0, 16, (8, 8))
    labels = full.clone()
    labels[:, :2] = -100
    lens = [1, 3, 5, 6, 6, 6, 6, 6]  # group 0 (active) ragged, group 1 (flat) full length
    for i, n in enumerate(lens):
        labels[i, 2 + n :] = -100
    from myron.backends.torch_cuda.kernels import chunked_token_logprobs

    with torch.no_grad():
        old = chunked_token_logprobs(bb(full[:, :-1]), w, labels[:, 1:], chunk_size=8)
    rewards = torch.tensor([[1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]])
    traj = RolloutTrajectoryGroup(full_ids=full, response_labels=labels, old_token_logprobs=old, rewards=rewards)
    recipe._generate_group_rollouts = lambda *a, **k: traj  # type: ignore[method-assign]
    loss, _ = recipe.forward_and_loss(state, recipe._prompt_pool[0])

    adv, active = compute_group_advantages(rewards)
    keep = active.repeat_interleave(4)
    mask = labels[:, 1:] != -100
    new = chunked_token_logprobs(bb(full[:, :-1]), w, labels[:, 1:], chunk_size=8)
    ref = trl_grpo_loss(
        new[keep], old[keep], None, mask[keep], adv.reshape(-1)[keep],
        loss_type="dapo", eps_low=0.2, eps_high=0.28, beta=0.0, max_completion_length=6,
    )
    torch.testing.assert_close(loss, ref, atol=1e-6, rtol=1e-5)


# --------------------------------------------------------------------------------------------
# rl05: group std without Bessel correction (TRL uses unbiased nanstd and eps 1e-4)
# --------------------------------------------------------------------------------------------


def test_rl05_group_advantage_std_matches_trl() -> None:
    rewards = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.2, 0.9, 0.4, 0.4]])
    adv, _ = compute_group_advantages(rewards, normalize_by_std=True)
    mean = rewards.mean(-1, keepdim=True)
    std = rewards.std(-1, unbiased=True, keepdim=True)
    ref = (rewards - mean) / (std + 1e-4)
    torch.testing.assert_close(adv, ref, atol=1e-5, rtol=1e-5)


# --------------------------------------------------------------------------------------------
# rl06: left-padded prompts are scored without attention mask / position ids
# --------------------------------------------------------------------------------------------


def test_rl06_left_padded_prompt_logprobs_match_unpadded() -> None:
    """`make_hf_kv_rollout_generator` samples with attention_mask = (prompt != pad), so a padded
    prompt conditions only on its real tokens. `_generate_group_rollouts` / `forward_and_loss`
    call `backbone_fn(full_ids[:, :-1])` with no mask, so pad tokens are attended and positions
    shift: the logprobs of a left-padded row differ from the same prompt unpadded.
    """
    transformers = pytest.importorskip("transformers")
    cfg = transformers.Qwen3Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    torch.manual_seed(4)
    model = transformers.Qwen3ForCausalLM(cfg).eval()

    def backbone_fn(ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        return model.model(input_ids=ids, attention_mask=attention_mask, use_cache=False).last_hidden_state

    comp = torch.tensor([[20, 21, 22]])

    def stub_gen(_bb, _w, prompts, gen_len):
        return comp.repeat(prompts.shape[0], 1)

    pad = 0
    prompts = torch.tensor([[pad, pad, 5, 6, 7], [8, 9, 10, 11, 12]])
    recipe = OnlineGrpoRecipe(
        model_builder=lambda: (model, backbone_fn, model.lm_head.weight),
        prompt_batches=[GrpoGroupPromptBatch(prompt_ids=prompts, prompt_meta=(0, 0))],
        eval_slices={},
        reward_verifier=lambda c, m: 0.0,
        rollout_generator=stub_gen,
        rollout_temperature=1.0,  # fix-round plumbing: an opaque generator must state its temperature
        pad_token_id=pad,  # fix-round plumbing: the recipe needs the pad id to mask left padding
        group_size=1,
        gen_len=3,
        kl_beta=0.0,
        chunk_size=8,
    )
    state = _state(recipe)
    traj = recipe._generate_group_rollouts(state, recipe._prompt_pool[0])
    with torch.no_grad():
        unpadded = torch.tensor([[5, 6, 7, 20, 21, 22]])
        logits = model.lm_head(backbone_fn(unpadded[:, :-1])).float()
        ref = F.log_softmax(logits, -1).gather(-1, unpadded[:, 1:].unsqueeze(-1)).squeeze(-1)[0, -3:]
        full1 = torch.tensor([[8, 9, 10, 11, 12, 20, 21, 22]])
        lg1 = model.lm_head(backbone_fn(full1[:, :-1])).float()
        ref1 = F.log_softmax(lg1, -1).gather(-1, full1[:, 1:].unsqueeze(-1)).squeeze(-1)[0, -3:]
    # sanity: the unpadded row matches, so any gap on row 0 comes from the padding
    torch.testing.assert_close(traj.old_token_logprobs[1, -3:], ref1, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(traj.old_token_logprobs[0, -3:], ref, atol=1e-4, rtol=1e-4)


# --------------------------------------------------------------------------------------------
# rl07: `dpo` mode is not DPO: mean (length-normalised) logprobs, beta=2.0, +0.1 SFT NLL
# --------------------------------------------------------------------------------------------


def _pref_batch() -> PreferenceBatch:
    torch.manual_seed(6)
    chosen = torch.randint(1, 16, (2, 10))
    rejected = torch.randint(1, 16, (2, 10))
    cl, rl = chosen.clone(), rejected.clone()
    cl[:, :3] = -100
    rl[:, :3] = -100
    cl[0, 6:] = -100  # chosen row 0 short (3 completion tokens)
    rl[1, 5:] = -100  # rejected row 1 short (2 completion tokens)
    return PreferenceBatch(chosen_ids=chosen, chosen_labels=cl, rejected_ids=rejected, rejected_labels=rl)


def _sum_logps(bb, w, ids, labels) -> torch.Tensor:
    logits = F.linear(bb(ids[:, :-1]), w).float()
    lab = labels[:, 1:]
    lp = F.log_softmax(logits, -1).gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return (lp * (lab != -100)).sum(-1)


def _trl_dpo_sigmoid(model, bb, w, batch: PreferenceBatch, beta: float) -> torch.Tensor:
    pc = _sum_logps(bb, w, batch.chosen_ids, batch.chosen_labels)
    pr = _sum_logps(bb, w, batch.rejected_ids, batch.rejected_labels)
    with torch.no_grad(), disable_adapters(model):
        rc = _sum_logps(bb, w, batch.chosen_ids, batch.chosen_labels)
        rr = _sum_logps(bb, w, batch.rejected_ids, batch.rejected_labels)
    return -F.logsigmoid(beta * ((pc - rc) - (pr - rr))).mean()


def test_rl07_ref_dpo_uses_summed_completion_logprobs() -> None:
    model, bb, w = _tiny_builder(seed=8)()
    batch = _pref_batch()
    loss_m, met = compute_smpo_loss(
        bb, w, batch, beta=0.1, sft_anchor_weight=0.0, model_for_ref_dpo=model, chunk_size=8
    )
    loss_t = _trl_dpo_sigmoid(model, bb, w, batch, beta=0.1)
    torch.testing.assert_close(loss_m, loss_t, atol=1e-5, rtol=1e-5)


def test_rl07b_cli_dpo_mode_defaults_match_trl_dpo() -> None:
    """`myron train --mode dpo` -> SftPreferenceRecipe(use_ref_dpo=True) -> compute_smpo_loss with the
    SMPO defaults beta=2.0 and sft_anchor_weight=0.10. TRL DPOConfig: beta=0.1, rpo_alpha=None."""
    build = _tiny_builder(seed=8)
    recipe = SftPreferenceRecipe(model_builder=build, train_batches=[], eval_slices={}, chunk_size=8, use_ref_dpo=True)
    state = recipe.build_state(None)  # type: ignore[arg-type]
    batch = _pref_batch()
    loss_m, _ = recipe.forward_and_loss(state, batch)
    loss_t = _trl_dpo_sigmoid(state.model, state.extra["backbone_fn"], state.extra["lm_head_weight"], batch, beta=0.1)
    torch.testing.assert_close(loss_m, loss_t, atol=1e-5, rtol=1e-5)


# ============================================================================================
# coverage: correct  (behaviour checked against the references and found matching)
# ============================================================================================


@pytest.mark.parametrize("mode", ["grpo", "dr_grpo", "dapo", "gspo"])
def test_cov_policy_term_matches_trl_off_policy(mode: str) -> None:
    # coverage: correct -- pg term (beta=0) with ratio != 1 and active clipping, values and grads,
    # single micro-batch; gspo == TRL importance_sampling_level="sequence" + loss_type="grpo".
    torch.manual_seed(10)
    b, width = 6, 10
    mask = _ragged_mask([1, 4, 7, 10, 3, 9], width)
    old = torch.randn(b, width)
    new = (old + 0.4 * torch.randn(b, width)).requires_grad_(True)
    adv = torch.randn(b)
    eps_low, eps_high = 0.2, (0.2 if mode == "grpo" else 0.28)
    loss_m, met = compute_rl_policy_loss(
        new, old, None, mask, adv, mode=mode, eps_low=eps_low, eps_high=0.28, kl_beta=0.0,
        dr_grpo_length_cap=width,
    )
    g_m = torch.autograd.grad(loss_m, new)[0]
    loss_t = trl_grpo_loss(
        new, old, None, mask, adv,
        loss_type="grpo" if mode == "gspo" else mode,
        eps_low=eps_low, eps_high=eps_high, beta=0.0, max_completion_length=width,
        level="sequence" if mode == "gspo" else "token",
    )
    g_t = torch.autograd.grad(loss_t, new)[0]
    assert met["clip_frac"] > 0.0
    torch.testing.assert_close(loss_m, loss_t, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(g_m * mask, g_t * mask, atol=1e-6, rtol=1e-5)


def test_cov_dapo_with_kl_matches_trl_single_microbatch() -> None:
    # coverage: correct -- dapo + k3 KL (per-token add then sum / num_items) for one micro-batch.
    torch.manual_seed(11)
    mask = _ragged_mask([2, 6, 9], 9)
    new = torch.randn(3, 9).requires_grad_(True)
    ref = new.detach() + 0.2 * torch.randn(3, 9)
    adv = torch.randn(3)
    lm, _ = compute_rl_policy_loss(new, new.detach(), ref, mask, adv, mode="dapo", kl_beta=0.05)
    lt = trl_grpo_loss(new, new.detach(), ref, mask, adv, loss_type="dapo", eps_low=0.2, eps_high=0.28,
                       beta=0.05, max_completion_length=9)
    torch.testing.assert_close(lm, lt, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("mode", ["grpo", "gspo"])
def test_cov_on_policy_gradient_equals_reinforce(mode: str) -> None:
    # coverage: correct -- old == new.detach(): ratio == 1, no clipping, gradient = REINFORCE
    # (per-sequence 1/|o_i| weights, as in GRPO / GSPO).
    torch.manual_seed(12)
    mask = _ragged_mask([3, 8, 5], 8)
    new = torch.randn(3, 8).requires_grad_(True)
    adv = torch.tensor([0.5, -1.2, 0.7])
    loss, met = compute_rl_policy_loss(new, new.detach(), None, mask, adv, mode=mode, kl_beta=0.0)
    g = torch.autograd.grad(loss, new)[0]
    lens = mask.float().sum(-1, keepdim=True)
    expected = -(adv.unsqueeze(1) / lens) * mask.float() / 3
    assert met["mean_ratio"] == pytest.approx(1.0) and met["clip_frac"] == 0.0
    torch.testing.assert_close(g, expected, atol=1e-6, rtol=1e-5)


def test_cov_negative_advantage_clip_side() -> None:
    # coverage: correct -- A<0: ratio below 1-eps is clipped (zero grad), ratio above 1+eps is not.
    old = torch.zeros(1, 2)
    new = torch.log(torch.tensor([[0.5, 1.6]])).requires_grad_(True)
    mask = torch.ones(1, 2, dtype=torch.bool)
    loss, _ = compute_rl_policy_loss(new, old, None, mask, torch.tensor([-1.0]), mode="dapo", kl_beta=0.0)
    g = torch.autograd.grad(loss, new)[0]
    assert g[0, 0].item() == 0.0 and g[0, 1].item() > 0.0


def test_cov_dr_grpo_advantage_no_std() -> None:
    # coverage: correct -- Dr.GRPO: centred rewards only.
    r = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    adv, _ = compute_group_advantages(r, normalize_by_std=False)
    torch.testing.assert_close(adv, r - r.mean(-1, keepdim=True))


def test_cov_post_eos_mask_and_overlong_penalty() -> None:
    # coverage: correct -- first EOS kept, tokens after masked; DAPO soft overlong punishment
    # R = (L_max - L_cache - |y|) / L_cache in (L_max - L_cache, L_max], -1 when truncated.
    comp = torch.tensor([[5, 2, 7, 7], [5, 6, 7, 8]])
    masked, hit, lens = mask_post_eos_labels(comp, 2)
    assert masked.tolist() == [[5, 2, -100, -100], [5, 6, 7, 8]]
    assert hit == [True, False] and lens == [2, 4]
    lmax, lcache = 100, 20
    for n in (50, 80, 81, 90, 100):
        exp = 0.0 if n <= lmax - lcache else (lmax - lcache - n) / lcache
        got = apply_dapo_overlong_penalty(0.0, n, True, lmax, overlong_buffer=lcache, max_penalty=1.0)
        assert got == pytest.approx(exp)
    assert apply_dapo_overlong_penalty(0.0, 100, False, lmax, overlong_buffer=lcache, max_penalty=1.0) == -1.0


def test_cov_simpo_margin_convention() -> None:
    # coverage: correct -- reference-free branch = SimPO with gamma_margin == gamma / beta
    # (TRL CPOTrainer loss_type="simpo": -logsigmoid(beta * (avg_w - avg_l) - simpo_gamma)).
    model, bb, w = _tiny_builder(seed=9)()
    batch = _pref_batch()
    beta, gamma = 2.0, 1.0
    loss_m, _ = compute_smpo_loss(bb, w, batch, beta=beta, gamma_margin=gamma / beta, sft_anchor_weight=0.0, chunk_size=8)

    def avg(ids, labels):
        lab = labels[:, 1:]
        return _sum_logps(bb, w, ids, labels) / (lab != -100).sum(-1)

    ref = -F.logsigmoid(beta * (avg(batch.chosen_ids, batch.chosen_labels) - avg(batch.rejected_ids, batch.rejected_labels)) - gamma).mean()
    torch.testing.assert_close(loss_m, ref, atol=1e-5, rtol=1e-5)


# ============================================================================================
# fix round 2 (review of the rl fixes)
# ============================================================================================


def test_rl08_hf_rollout_generator_ignores_model_generation_config() -> None:
    """The recipe scores the full softmax(logits / T). `make_hf_kv_rollout_generator` must not let
    `model.generation_config` defaults (Qwen3 ships top_k=20) truncate or reshape the sampling
    distribution: TRL passes top_k / min_p / repetition_penalty explicitly."""
    transformers = pytest.importorskip("transformers")
    from myron.recipes.rl_grpo import make_hf_kv_rollout_generator

    vocab, temp = 64, 0.7
    cfg = transformers.Qwen3Config(
        vocab_size=vocab, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    torch.manual_seed(7)
    model = transformers.Qwen3ForCausalLM(cfg).eval()
    gc = model.generation_config
    gc.do_sample, gc.temperature, gc.top_p, gc.top_k = True, 0.6, 0.95, 20
    gc.min_p, gc.typical_p, gc.repetition_penalty = 0.3, 0.5, 1.5
    gc.no_repeat_ngram_size, gc.min_new_tokens = 2, 3

    captured: dict[str, object] = {}
    real_generate = model.generate

    def spy(**kw):
        out = real_generate(**kw, output_scores=True, return_dict_in_generate=True)
        captured["scores"] = out.scores
        return out.sequences

    model.generate = spy  # type: ignore[method-assign]
    gen = make_hf_kv_rollout_generator(model, pad_token_id=0, eos_token_ids=[63], temperature=temp, top_p=1.0)
    assert (gen.top_k, gen.min_p, gen.temperature) == (0, None, temp)
    prompt = torch.tensor([[5, 6, 7, 5], [8, 9, 8, 9]])
    torch.manual_seed(0)
    gen(None, None, prompt, 4)
    scores = captured["scores"]
    for step, s in enumerate(scores):  # every token stays a candidate at every step
        assert int(torch.isfinite(s).sum(-1).min()) == vocab, f"step {step}: filtered candidates"
    with torch.no_grad():
        first = model(input_ids=prompt).logits[:, -1].float() / temp
    torch.testing.assert_close(scores[0].float(), first, atol=1e-4, rtol=1e-4)


class _BackboneMethodLM(nn.Module):
    """Custom model exposing `.backbone()` and `.head` (the `trunk is model` branch of wrap_hf_causal_lm)."""

    def __init__(self, takes_mask: bool) -> None:
        super().__init__()
        self.emb = nn.Embedding(16, 8)
        self.q_proj = nn.Linear(8, 8)
        self.head = nn.Linear(8, 16, bias=False)
        self.seen_masks: list[torch.Tensor | None] = []
        if takes_mask:
            self.backbone = self._backbone_masked  # type: ignore[method-assign]
        else:
            self.backbone = self._backbone_plain  # type: ignore[method-assign]

    def _backbone_masked(self, ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        self.seen_masks.append(attention_mask)
        return self.q_proj(self.emb(ids))

    def _backbone_plain(self, ids: torch.Tensor) -> torch.Tensor:
        return self.q_proj(self.emb(ids))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(ids))


def test_rl09_hf_backbone_method_passes_or_rejects_attention_mask() -> None:
    """wrap_hf_causal_lm's backbone_fn accepted attention_mask and dropped it for `.backbone()` models,
    so the RL recipe believed left padding was masked when it was not."""
    from myron.hf import wrap_hf_causal_lm

    ids = torch.tensor([[1, 2, 3, 4]])
    padded = torch.tensor([[0, 1, 1, 1]])

    m = _BackboneMethodLM(takes_mask=True)
    w = wrap_hf_causal_lm(m, lora_r=4, lora_targets=("q_proj",), device="cpu", gradient_checkpointing=False,
                          load_tokenizer=False)
    m.seen_masks.clear()
    w.backbone_fn(ids, attention_mask=padded)
    assert len(m.seen_masks) == 1 and torch.equal(m.seen_masks[0], padded)

    m2 = _BackboneMethodLM(takes_mask=False)
    w2 = wrap_hf_causal_lm(m2, lora_r=4, lora_targets=("q_proj",), device="cpu", gradient_checkpointing=False,
                           load_tokenizer=False)
    w2.backbone_fn(ids, attention_mask=torch.ones_like(ids))  # nothing padded: fine
    with pytest.raises(ValueError, match="attention_mask"):
        w2.backbone_fn(ids, attention_mask=padded)


def _counting_recipe(calls: list[int]) -> tuple[OnlineGrpoRecipe, GrpoGroupPromptBatch]:
    batch = GrpoGroupPromptBatch(prompt_ids=torch.tensor([[1, 2]]), prompt_meta=(0,))
    recipe = OnlineGrpoRecipe(
        model_builder=_tiny_builder(), prompt_batches=[batch], eval_slices={}, reward_verifier=lambda c, m: 0.0,
        group_size=2, gen_len=4, rollout_temperature=1.0, mode="dapo", kl_beta=0.0, chunk_size=8,
    )
    real = recipe._generate_group_rollouts

    def counted(state, b, **k):
        calls.append(1)
        traj = real(state, b, **k)
        return RolloutTrajectoryGroup(
            traj.full_ids, traj.response_labels, traj.old_token_logprobs, torch.tensor([[1.0, 0.0]]),
            traj.attention_mask,
        )

    recipe._generate_group_rollouts = counted  # type: ignore[method-assign]
    return recipe, batch


def test_rl10_cached_rollouts_from_an_older_policy_are_not_reused() -> None:
    """Rollouts cached by loss_item_count must come from the current policy: after an optimizer step
    forward_and_loss regenerates instead of training on rollouts of the previous parameters."""
    calls: list[int] = []
    recipe, batch = _counting_recipe(calls)
    state = _state(recipe)
    state.optimizer = torch.optim.SGD([p for p in state.model.parameters() if p.requires_grad], lr=0.5)

    recipe.loss_item_count(state, batch)
    loss, _ = recipe.forward_and_loss(state, batch)
    assert len(calls) == 1  # normal path: the cached rollouts are used
    loss.backward()

    recipe.loss_item_count(state, batch)  # cached, then the policy moves before the forward
    state.optimizer.step()
    state.optimizer.zero_grad(set_to_none=True)
    recipe.forward_and_loss(state, batch)
    assert len(calls) == 3


def test_rl10b_runner_uses_cached_rollouts(tmp_path) -> None:
    """CudaEngineRunner calls loss_item_count then forward_and_loss each step: one generation per micro-batch."""
    from myron.backends.torch_cuda.runner import CudaEngineRunner
    from myron.protocol import RunConfig

    calls: list[int] = []
    recipe, _ = _counting_recipe(calls)
    cfg = RunConfig(run_dir=tmp_path / "run", total_steps=2, lr=1e-2, warmup_steps=0, grad_accum=2,
                    eval_every=0, ckpt_every=0)
    CudaEngineRunner(cfg).run(recipe)
    assert len(calls) == 4
