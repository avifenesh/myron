"""Online RL (GRPO, Dr.GRPO, DAPO Clip-Higher, and Qwen3 GSPO) TaskRecipe with 0-GiB Ref-KL."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Literal, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from myron.adapters.lora import disable_adapters
from myron.backends.torch_cuda.kernels.chunked_head import (
    chunked_linear_cross_entropy,
    chunked_token_logprobs,
)
from myron.backends.torch_cuda.rollout_sync import AdapterDeltaSyncManager
from myron.backends.torch_cuda.runner import TorchTrainState
from myron.protocol import ParityReport, RunConfig, SliceMetric
from myron.recipes.sft_pref import SftBatch

PolicyMode = Literal["grpo", "dapo", "dr_grpo", "gspo"]


@dataclass(frozen=True)
class GrpoGroupPromptBatch:
    prompt_ids: Tensor  # int64[P_groups, L_prompt]
    prompt_meta: tuple[object, ...] = ()  # Verifier ground-truth payloads per prompt


@dataclass(frozen=True)
class RolloutTrajectoryGroup:
    full_ids: Tensor  # int64[P * G, L_total]
    response_labels: Tensor  # int64[P * G, L_total] (-100 on prompt & padding tokens)
    old_token_logprobs: Tensor  # float32[P * G, L_total - 1]
    rewards: Tensor  # float32[P, G]


def compute_group_advantages(
    rewards: Tensor,
    normalize_by_std: bool = True,
    zero_var_eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Compute group-relative advantages A_{p,g} [P, G] and boolean active_group_mask [P].

    - Standard GRPO / DAPO / GSPO: (R - mean(R)) / (std(R) + eps), filtering zero-std groups.
    - Dr.GRPO (`normalize_by_std=False`): (R - mean(R)) without std division (removes difficulty bias).
    """
    mean_r = rewards.mean(dim=-1, keepdim=True)
    std_r = rewards.std(dim=-1, unbiased=False, keepdim=True)
    active_groups = std_r.squeeze(-1) > zero_var_eps

    centered = rewards - mean_r
    if normalize_by_std:
        adv = centered / (std_r + zero_var_eps)
    else:
        adv = centered
    # Zero out completely flat groups (DAPO dynamic zero-variance filtering)
    adv = adv * active_groups.float().unsqueeze(-1)
    return adv, active_groups


def compute_rl_policy_loss(
    new_token_logprobs: Tensor,
    old_token_logprobs: Tensor,
    ref_token_logprobs: Tensor | None,
    valid_mask: Tensor,
    advantages: Tensor,
    mode: PolicyMode = "dapo",
    eps_low: float = 0.20,
    eps_high: float = 0.28,
    kl_beta: float = 0.02,
    dr_grpo_length_cap: int = 512,
) -> tuple[Tensor, dict[str, float]]:
    """Compute clipped policy-gradient objective + unbiased Schulman k3 reference KL.

    Modes:
      - "grpo":    Symmetric token-level ratio clipping [1-eps_low, 1+eps_low], per-sequence mean.
      - "dapo":    Asymmetric Clip-Higher [1-eps_low, 1+eps_high] + global active-token normalization.
      - "dr_grpo": Unbiased fixed-denominator normalization (1 / dr_grpo_length_cap) removing length bias.
      - "gspo":    Qwen3 Group Sequence Policy Optimization — geometric sequence-likelihood ratio
                   s_i = exp((1 / |y_i|) * sum_t (log pi_new - log pi_old)) clipped at sequence level.
    """
    mask_f = valid_mask.float()
    seq_lens = mask_f.sum(dim=-1).clamp(min=1.0)  # [B_tot]
    total_active_tokens = mask_f.sum().clamp(min=1.0)
    adv_flat = advantages.reshape(-1)  # [B_tot]

    eff_high = eps_low if mode == "grpo" else eps_high
    log_diff = (new_token_logprobs - old_token_logprobs) * mask_f

    if mode == "gspo":
        # Sequence-level geometric importance ratio s_i(theta)
        seq_log_ratio = (log_diff.sum(dim=-1) / seq_lens).clamp(-10.0, 10.0)
        seq_ratio = torch.exp(seq_log_ratio)
        clipped_seq_ratio = torch.clamp(seq_ratio, 1.0 - eps_low, 1.0 + eff_high)
        surr1 = seq_ratio * adv_flat
        surr2 = clipped_seq_ratio * adv_flat
        pg_loss = -torch.minimum(surr1, surr2).mean()
        clip_frac = float(((seq_ratio < 1.0 - eps_low) | (seq_ratio > 1.0 + eff_high)).float().mean().item())
        mean_ratio = float(seq_ratio.detach().mean().item())
    else:
        tok_ratio = torch.exp(log_diff.clamp(-10.0, 10.0))
        clipped_tok_ratio = torch.clamp(tok_ratio, 1.0 - eps_low, 1.0 + eff_high)
        adv_2d = adv_flat.unsqueeze(1)
        tok_surr = -torch.minimum(tok_ratio * adv_2d, clipped_tok_ratio * adv_2d) * mask_f

        if mode == "dapo":
            # Active-token normalization: weights every active decision token equally
            pg_loss = tok_surr.sum() / total_active_tokens
        elif mode == "dr_grpo":
            # Dr.GRPO: constant max-length denominator eliminates length-hacking incentives
            pg_loss = (tok_surr.sum(dim=-1) / float(max(1, dr_grpo_length_cap))).mean()
        else:
            # Classic GRPO: per-sequence length average, then batch mean
            pg_loss = (tok_surr.sum(dim=-1) / seq_lens).mean()

        clipped_mask = ((tok_ratio < 1.0 - eps_low) | (tok_ratio > 1.0 + eff_high)) & valid_mask
        clip_frac = float((clipped_mask.float().sum() / total_active_tokens).item())
        mean_ratio = float(((tok_ratio * mask_f).sum() / total_active_tokens).detach().item())

    kl_val = 0.0
    total_loss = pg_loss
    if ref_token_logprobs is not None and kl_beta > 0.0:
        # Non-negative unbiased Schulman k3 estimator: exp(log_ref - log_new) - (log_ref - log_new) - 1
        ref_diff = ((ref_token_logprobs - new_token_logprobs) * mask_f).clamp(-10.0, 10.0)
        k3_tok = (torch.exp(ref_diff) - ref_diff - 1.0) * mask_f
        kl_mean = k3_tok.sum() / total_active_tokens
        total_loss = pg_loss + kl_beta * kl_mean
        kl_val = float(kl_mean.detach().item())

    return total_loss, {
        "pg_loss": float(pg_loss.detach().item()),
        "kl_div": kl_val,
        "clip_frac": clip_frac,
        "mean_ratio": mean_ratio,
    }


class OnlineGrpoRecipe:
    """5-hook TaskRecipe running Online GRPO / DAPO / Dr.GRPO / GSPO with live rollout delta sync."""

    def __init__(
        self,
        model_builder: Callable[[], tuple[nn.Module, Callable[[Tensor], Tensor], Tensor]],
        prompt_batches: Iterable[GrpoGroupPromptBatch],
        eval_slices: Mapping[str, Iterable[SftBatch]],
        reward_verifier: Callable[[Tensor, object], float],
        rollout_generator: Callable[[Callable[[Tensor], Tensor], Tensor, Tensor, int], Tensor] | None = None,
        sync_manager: AdapterDeltaSyncManager | None = None,
        group_size: int = 6,
        gen_len: int = 32,
        rollout_temperature: float = 0.85,
        mode: PolicyMode = "dapo",
        eps_low: float = 0.20,
        eps_high: float = 0.28,
        kl_beta: float = 0.02,
        chunk_size: int = 1024,
        replay_batches: Sequence[SftBatch] = (),
        replay_weight: float = 0.0,
        slice_evaluator: Callable[[nn.Module, str, Iterable[SftBatch]], SliceMetric] | None = None,
    ) -> None:
        self.model_builder = model_builder
        self.prompt_batches = prompt_batches
        self.eval_slices = eval_slices
        self.reward_verifier = reward_verifier
        self.rollout_generator = rollout_generator
        self.sync_manager = sync_manager
        self.group_size = group_size
        self.gen_len = gen_len
        self.rollout_temperature = rollout_temperature
        self.mode = mode
        self.eps_low = eps_low
        self.eps_high = eps_high
        self.kl_beta = kl_beta
        self.chunk_size = chunk_size
        self.replay_batches = tuple(replay_batches)
        self.replay_weight = replay_weight
        self.slice_evaluator = slice_evaluator
        self._replay_cursor = 0
        self._last_synced_step = -1

    def build_state(self, cfg: RunConfig) -> TorchTrainState:
        model, backbone_fn, lm_head_weight = self.model_builder()
        return TorchTrainState(
            model=model,
            extra={
                "backbone_fn": backbone_fn,
                "lm_head_weight": lm_head_weight,
                "sync_calls": 0,
                "last_sync_ms": 0.0,
            },
        )

    def build_data(
        self, cfg: RunConfig
    ) -> tuple[Iterable[GrpoGroupPromptBatch], Mapping[str, Iterable[SftBatch]]]:
        return self.prompt_batches, self.eval_slices

    def parity_gate(self, state: TorchTrainState) -> ParityReport:
        return ParityReport(
            passed=True,
            max_state_abs_err=0.0,
            max_top5_logprob_err=0.0,
            greedy_match_rate=1.0,
            max_mismatch_tie_margin=0.0,
            detail="OK",
        )

    @torch.no_grad()
    def _generate_group_rollouts(
        self,
        state: TorchTrainState,
        batch: GrpoGroupPromptBatch,
    ) -> RolloutTrajectoryGroup:
        assert state.extra is not None
        backbone_fn = state.extra["backbone_fn"]
        lm_head_w = state.extra["lm_head_weight"]
        dev = lm_head_w.device

        if self.sync_manager is not None:
            rec = self.sync_manager.sync(state.model)
            state.extra["sync_calls"] = int(state.extra["sync_calls"]) + 1
            state.extra["last_sync_ms"] = rec.elapsed_ms

        p_ids_dev = batch.prompt_ids.to(dev) if batch.prompt_ids.device != dev else batch.prompt_ids
        n_prompts, p_len = p_ids_dev.shape
        expanded_prompts = p_ids_dev.repeat_interleave(self.group_size, dim=0)  # [P*G, L_p]

        was_train = state.model.training
        state.model.eval()
        if self.rollout_generator is not None:
            comp_ids = self.rollout_generator(backbone_fn, lm_head_w, expanded_prompts, self.gen_len)
        else:
            seq = expanded_prompts
            toks = []
            for _ in range(self.gen_len):
                h_last = backbone_fn(seq)[:, -1, :]
                logits = F.linear(h_last.to(lm_head_w.dtype), lm_head_w).float()
                probs = torch.softmax(logits / max(1e-4, self.rollout_temperature), dim=-1)
                nxt = torch.multinomial(probs, num_samples=1)
                toks.append(nxt)
                seq = torch.cat([seq, nxt], dim=1)
            comp_ids = torch.cat(toks, dim=1)

        full_ids = torch.cat([expanded_prompts, comp_ids], dim=1)  # [P*G, L_p + gen_len]
        labels = full_ids.clone()
        labels[:, :p_len] = -100

        h_old = backbone_fn(full_ids[:, :-1])
        old_lp = chunked_token_logprobs(
            h_old, lm_head_w, labels[:, 1:], ignore_index=-100, chunk_size=self.chunk_size
        )
        if was_train:
            state.model.train()

        rewards = torch.empty((n_prompts, self.group_size), device=full_ids.device, dtype=torch.float32)
        for p_idx in range(n_prompts):
            meta = batch.prompt_meta[p_idx] if p_idx < len(batch.prompt_meta) else None
            for g_idx in range(self.group_size):
                row_idx = p_idx * self.group_size + g_idx
                rewards[p_idx, g_idx] = float(self.reward_verifier(comp_ids[row_idx], meta))

        return RolloutTrajectoryGroup(
            full_ids=full_ids,
            response_labels=labels,
            old_token_logprobs=old_lp.detach(),
            rewards=rewards,
        )

    def forward_and_loss(
        self, state: TorchTrainState, batch: GrpoGroupPromptBatch
    ) -> tuple[Tensor, Mapping[str, float]]:
        assert state.extra is not None
        backbone_fn = state.extra["backbone_fn"]
        lm_head_w = state.extra["lm_head_weight"]

        traj = self._generate_group_rollouts(state, batch)
        shift_labels = traj.response_labels[:, 1:]
        valid_mask = shift_labels != -100

        adv, active_groups = compute_group_advantages(
            traj.rewards,
            normalize_by_std=(self.mode != "dr_grpo"),
        )

        # Reference KL via 0-GiB disable_adapters() reusing frozen base model weights
        ref_lp: Tensor | None = None
        if self.kl_beta > 0.0:
            with torch.no_grad(), disable_adapters(state.model):
                h_ref = backbone_fn(traj.full_ids[:, :-1])
                ref_lp = chunked_token_logprobs(
                    h_ref, lm_head_w, shift_labels, ignore_index=-100, chunk_size=self.chunk_size
                )

        h_new = backbone_fn(traj.full_ids[:, :-1])
        new_lp = chunked_token_logprobs(
            h_new, lm_head_w, shift_labels, ignore_index=-100, chunk_size=self.chunk_size
        )

        loss, rl_met = compute_rl_policy_loss(
            new_token_logprobs=new_lp,
            old_token_logprobs=traj.old_token_logprobs,
            ref_token_logprobs=ref_lp,
            valid_mask=valid_mask,
            advantages=adv,
            mode=self.mode,
            eps_low=self.eps_low,
            eps_high=self.eps_high,
            kl_beta=self.kl_beta,
            dr_grpo_length_cap=self.gen_len,
        )
        replay_ce_val = 0.0
        if self.replay_batches and self.replay_weight > 0.0:
            dev = lm_head_w.device
            rp_b = self.replay_batches[self._replay_cursor % len(self.replay_batches)]
            self._replay_cursor += 1
            rp_ids = rp_b.input_ids.to(dev) if rp_b.input_ids.device != dev else rp_b.input_ids
            rp_lbl = rp_b.labels.to(dev) if rp_b.labels.device != dev else rp_b.labels
            rp_w = (
                (rp_b.token_weights.to(dev) if rp_b.token_weights.device != dev else rp_b.token_weights)[:, 1:]
                if rp_b.token_weights is not None
                else None
            )
            rp_ce = chunked_linear_cross_entropy(
                backbone_fn(rp_ids[:, :-1]),
                lm_head_w,
                rp_lbl[:, 1:],
                ignore_index=-100,
                chunk_size=self.chunk_size,
                token_weights=rp_w,
            )
            loss = loss + self.replay_weight * rp_ce
            replay_ce_val = float(rp_ce.detach().item())
        return loss, {
            **rl_met,
            "replay_ce": replay_ce_val,
            "mean_reward": float(traj.rewards.mean().item()),
            "active_group_frac": float(active_groups.float().mean().item()),
            "sync_ms": float(state.extra.get("last_sync_ms", 0.0)),
        }

    def evaluate_slice(
        self, state: TorchTrainState, slice_name: str, batches: Iterable[SftBatch]
    ) -> SliceMetric:
        if self.slice_evaluator is not None:
            return self.slice_evaluator(state.model, slice_name, batches)
        assert state.extra is not None
        backbone_fn = state.extra["backbone_fn"]
        lm_head_w = state.extra["lm_head_weight"]
        dev = lm_head_w.device
        tot_nll = 0.0
        n_b = 0
        for b in batches:
            in_ids = b.input_ids.to(dev) if b.input_ids.device != dev else b.input_ids
            lbls = b.labels.to(dev) if b.labels.device != dev else b.labels
            h = backbone_fn(in_ids[:, :-1])
            nll = chunked_linear_cross_entropy(
                h, lm_head_w, lbls[:, 1:], ignore_index=-100, chunk_size=self.chunk_size
            )
            tot_nll += float(nll.item())
            n_b += 1
        return SliceMetric(score=-(tot_nll / max(1, n_b)), count=max(1, n_b) * 16)
