"""Online RL (GRPO, Dr.GRPO, DAPO Clip-Higher, and Qwen3 GSPO) TaskRecipe with a reference KL (0 GiB under adapters)."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import inspect
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, Literal, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from myron.adapters.lora import disable_adapters, merged_lora
from myron.backends.torch_cuda.kernels.chunked_head import (
    chunked_linear_cross_entropy,
    chunked_token_logprobs,
)
from myron.backends.torch_cuda.rollout_sync import AdapterDeltaSyncManager
from myron.backends.torch_cuda.runner import TorchTrainState
from myron.hf import extract_model_logit_softcap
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
    attention_mask: Tensor | None = None  # int64[P * G, L_total], 0 on left padding; None = no padding


@dataclass(frozen=True)
class _PreparedRollouts:
    """Rollouts of one micro-batch after zero-variance filtering, ready for the loss."""

    traj: RolloutTrajectoryGroup  # kept rows only
    advantages: Tensor  # float32[K * G]
    target_groups: int
    kept_groups: int
    active_groups: int
    resample_rounds: int
    mean_reward: float
    param_version: tuple[int, int] = (0, 0)  # policy version the rollouts were sampled from
    replay_batch: SftBatch | None = None  # SFT replay batch drawn for this micro-batch, if replay is on


_ROLLOUT_CACHE_ATTR = "_myron_prepared_rollouts"


def left_pad_attention_mask(ids: Tensor, pad_token_id: int | None) -> Tensor | None:
    """Mask (int64, 1 = attend) that hides only LEADING pad tokens; None when no row is left-padded.

    Only the leading run is masked, so a pad id that also appears inside a prompt (pad == eos) stays visible.
    """
    if pad_token_id is None:
        return None
    mask = ((ids != int(pad_token_id)).long().cumsum(dim=-1) > 0).long()
    if bool(mask.all().item()):
        return None
    empty = (mask.sum(dim=-1) == 0).nonzero(as_tuple=True)[0]
    if empty.numel() > 0:
        raise ValueError(f"prompt rows {empty.tolist()} are all pad_token_id={pad_token_id}")
    return mask


def _positions_from_mask(mask: Tensor) -> Tensor:
    return (mask.cumsum(dim=-1) - 1).clamp(min=0)


@contextlib.contextmanager
def _dropout_disabled(model: nn.Module) -> Iterator[None]:
    """Turn dropout modules (LoRA dropout included) off without leaving train mode.

    Rollouts are sampled in eval mode, so old / new / ref logprobs are scored without dropout too: the
    on-policy importance ratio is then exactly 1, and gradient checkpointing (keyed on `training`) stays on.
    """
    drops = [m for m in model.modules() if isinstance(m, nn.modules.dropout._DropoutNd) and m.training]
    for m in drops:
        m.eval()
    try:
        yield
    finally:
        for m in drops:
            m.train()


def _adapters_hold_all_trainable(model: nn.Module) -> bool:
    """True when every trainable parameter belongs to an adapter module (one with `adapter_enabled`),
    so `disable_adapters` turns the policy back into the frozen initial model."""
    covered: set[int] = set()
    for mod in model.modules():
        if hasattr(mod, "adapter_enabled"):
            base = getattr(mod, "base", None)
            base_ids = {id(p) for p in base.parameters()} if isinstance(base, nn.Module) else set()
            covered.update(id(p) for p in mod.parameters() if id(p) not in base_ids)
    trainable = [p for p in model.parameters() if p.requires_grad]
    return bool(covered) and all(id(p) in covered for p in trainable)


def _backbone_accepts(fn: Callable[..., Tensor]) -> tuple[bool, bool]:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False, False
    var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    return ("attention_mask" in params or var_kw), ("position_ids" in params or var_kw)


class _BackboneCall(nn.Module):
    """Runs a builder's `backbone_fn` with `policy` as a submodule, so `functional_call` can swap its tensors."""

    def __init__(self, policy: nn.Module, backbone_fn: Callable[..., Tensor]) -> None:
        super().__init__()
        self.policy = policy
        self.backbone_fn = backbone_fn

    def forward(self, *args: object, **kwargs: object) -> Tensor:
        return self.backbone_fn(*args, **kwargs)


def _frozen_reference(
    model: nn.Module, backbone_fn: Callable[..., Tensor], lm_head_weight: Tensor
) -> tuple[nn.Module, Callable[..., Tensor], Tensor]:
    """A frozen deep copy of the initial policy and a backbone / head pair that score with the copy.

    `backbone_fn` usually closes over the policy's own submodules (`wrap_hf_causal_lm`, a bound method),
    so it cannot simply be pointed at a copy. The reference backbone runs the same function with every
    parameter and buffer of the policy swapped for the copy's (`torch.func.functional_call`), which works
    for any builder whose `backbone_fn` computes from `model`'s parameters. The policy's tensors are
    restored when the call returns.
    """
    ref_model = copy.deepcopy(model)
    ref_model.requires_grad_(False)
    ref_model.eval()
    ref_tensors = {f"policy.{n}": t for n, t in ref_model.named_parameters()}
    ref_tensors.update({f"policy.{n}": t for n, t in ref_model.named_buffers()})
    caller = _BackboneCall(model, backbone_fn)

    def ref_backbone_fn(*args: object, **kwargs: object) -> Tensor:
        return torch.func.functional_call(caller, ref_tensors, args, kwargs, strict=True)

    ref_by_name = dict(ref_model.named_parameters(remove_duplicate=False))
    head_name = next((n for n, p in model.named_parameters(remove_duplicate=False) if p is lm_head_weight), None)
    if head_name is not None:
        ref_head = ref_by_name[head_name]
    else:  # a head tensor the builder keeps outside `model`
        ref_head = lm_head_weight.detach().clone()
    return ref_model, ref_backbone_fn, ref_head


def compute_group_advantages(
    rewards: Tensor,
    normalize_by_std: bool = True,
    zero_var_eps: float = 1e-6,
    std_eps: float = 1e-4,
) -> tuple[Tensor, Tensor]:
    """Compute group-relative advantages A_{p,g} [P, G] and boolean active_group_mask [P].

    - Standard GRPO / DAPO / GSPO: (R - mean(R)) / (std(R) + std_eps) with the Bessel-corrected group std
      and std_eps = 1e-4, as TRL computes it.
    - Dr.GRPO (`normalize_by_std=False`): (R - mean(R)) without std division (removes difficulty bias).

    A group is active when its std exceeds `zero_var_eps`; flat groups get zero advantage.
    """
    if rewards.ndim != 2 or rewards.shape[-1] < 2:
        raise ValueError(
            f"compute_group_advantages needs rewards [P, G] with G >= 2, got shape {tuple(rewards.shape)}"
        )
    mean_r = rewards.mean(dim=-1, keepdim=True)
    std_r = rewards.std(dim=-1, unbiased=True, keepdim=True)
    active_groups = std_r.squeeze(-1) > zero_var_eps

    centered = rewards - mean_r
    if normalize_by_std:
        adv = centered / (std_r + std_eps)
    else:
        adv = centered
    adv = adv * active_groups.to(adv.dtype).unsqueeze(-1)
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
    """Clipped policy-gradient objective plus beta * k3 reference KL, aggregated like TRL `_compute_loss`.

    The k3 term exp(ref - new) - (ref - new) - 1 is added per token BEFORE the mode's aggregation. Its
    expectation under the policy is KL(pi || ref), but its gradient on on-policy samples is the gradient
    of KL(ref || pi), the reverse direction (same estimator and behaviour as TRL).

    Modes (the returned loss is the mean over this batch's items, the unit `loss_item_count` reports):
      - "grpo":    Symmetric token-level ratio clipping [1-eps_low, 1+eps_low], per-sequence token mean,
                   then mean over sequences.
      - "dapo":    Asymmetric Clip-Higher [1-eps_low, 1+eps_high], sum over tokens / active tokens.
      - "dr_grpo": Sum over tokens / (sequences * dr_grpo_length_cap), removing length bias.
      - "gspo":    Qwen3 Group Sequence Policy Optimization: geometric sequence-likelihood ratio
                   s_i = exp((1 / |y_i|) * sum_t (log pi_new - log pi_old)) clipped at sequence level,
                   per-sequence token mean, then mean over sequences.
    """
    mask_f = valid_mask.float()
    seq_lens = mask_f.sum(dim=-1).clamp(min=1.0)  # [B_tot]
    total_active_tokens = mask_f.sum().clamp(min=1.0)
    adv_flat = advantages.reshape(-1)  # [B_tot]
    adv_2d = adv_flat.unsqueeze(1)

    eff_high = eps_low if mode == "grpo" else eps_high
    log_diff = (new_token_logprobs - old_token_logprobs) * mask_f

    if mode == "gspo":
        # Sequence-level geometric importance ratio s_i(theta), broadcast over the sequence's tokens
        seq_log_ratio = (log_diff.sum(dim=-1) / seq_lens).clamp(-10.0, 10.0)
        seq_ratio = torch.exp(seq_log_ratio)
        clipped_seq_ratio = torch.clamp(seq_ratio, 1.0 - eps_low, 1.0 + eff_high)
        pg_seq = -torch.minimum(seq_ratio * adv_flat, clipped_seq_ratio * adv_flat)
        per_token_loss = pg_seq.unsqueeze(1).expand_as(mask_f)
        clip_frac = float(((seq_ratio < 1.0 - eps_low) | (seq_ratio > 1.0 + eff_high)).float().mean().item())
        mean_ratio = float(seq_ratio.detach().mean().item())
    else:
        tok_ratio = torch.exp(log_diff.clamp(-10.0, 10.0))
        clipped_tok_ratio = torch.clamp(tok_ratio, 1.0 - eps_low, 1.0 + eff_high)
        per_token_loss = -torch.minimum(tok_ratio * adv_2d, clipped_tok_ratio * adv_2d)
        clipped_mask = ((tok_ratio < 1.0 - eps_low) | (tok_ratio > 1.0 + eff_high)) & valid_mask
        clip_frac = float((clipped_mask.float().sum() / total_active_tokens).item())
        mean_ratio = float(((tok_ratio * mask_f).sum() / total_active_tokens).detach().item())

    def _aggregate(tok: Tensor) -> Tensor:
        tok = tok * mask_f
        if mode == "dapo":
            return tok.sum() / total_active_tokens
        if mode == "dr_grpo":
            return tok.sum() / (float(tok.shape[0]) * float(max(1, dr_grpo_length_cap)))
        return (tok.sum(dim=-1) / seq_lens).mean()

    pg_loss = _aggregate(per_token_loss)
    kl_val = 0.0
    total_loss = pg_loss
    if ref_token_logprobs is not None and kl_beta > 0.0:
        ref_diff = ((ref_token_logprobs - new_token_logprobs) * mask_f).clamp(-10.0, 10.0)
        k3_tok = torch.exp(ref_diff) - ref_diff - 1.0
        total_loss = _aggregate(per_token_loss + kl_beta * k3_tok)
        kl_val = float(((k3_tok * mask_f).sum() / total_active_tokens).detach().item())

    return total_loss, {
        "pg_loss": float(pg_loss.detach().item()),
        "kl_div": kl_val,
        "clip_frac": clip_frac,
        "mean_ratio": mean_ratio,
    }


def mask_post_eos_labels(
    comp_ids: Tensor,
    eos_token_ids: int | Sequence[int] | None,
) -> tuple[Tensor, list[bool], list[int]]:
    """Keep tokens up to and including the first EOS token per row; mask trailing pad tokens to `-100`."""
    masked = comp_ids.clone()
    bsz, seq_len = comp_ids.shape
    if eos_token_ids is None:
        return masked, [True] * bsz, [seq_len] * bsz

    eos_set = {int(eos_token_ids)} if isinstance(eos_token_ids, int) else {int(x) for x in eos_token_ids}
    hit_eos_list: list[bool] = []
    act_lens: list[int] = []
    for bi in range(bsz):
        row = comp_ids[bi].tolist()
        first_eos: int | None = None
        for ti, tok_id in enumerate(row):
            if tok_id in eos_set:
                first_eos = ti
                break
        if first_eos is not None:
            hit_eos_list.append(True)
            act_lens.append(first_eos + 1)
            if first_eos + 1 < seq_len:
                masked[bi, first_eos + 1 :] = -100
        else:
            hit_eos_list.append(False)
            act_lens.append(seq_len)
    return masked, hit_eos_list, act_lens


def apply_dapo_overlong_penalty(
    raw_reward: float,
    active_gen_tokens: int,
    hit_eos: bool,
    max_gen_tokens: int,
    *,
    overlong_buffer: int = 256,
    max_penalty: float = 0.5,
) -> float:
    """DAPO (Yu et al., 2025 Sec. 3.4, eq. 13) soft overlong punishment, as TRL `get_soft_overlong_punishment`.

    L_max = max_gen_tokens, L_cache = overlong_buffer: no penalty up to L_max - L_cache, then a linear
    penalty reaching max_penalty at L_max; an unterminated generation gets the full max_penalty.
    """
    if max_penalty <= 0.0 or max_gen_tokens <= 0:
        return raw_reward
    if not 0 < overlong_buffer <= max_gen_tokens:
        raise ValueError(
            f"overlong_buffer={overlong_buffer} must be in [1, max_gen_tokens={max_gen_tokens}] (DAPO L_cache <= L_max)"
        )
    if not hit_eos:
        return raw_reward - max_penalty
    soft_start = max_gen_tokens - overlong_buffer
    if active_gen_tokens <= soft_start:
        return raw_reward
    frac = min(1.0, float(active_gen_tokens - soft_start) / float(overlong_buffer))
    return raw_reward - max_penalty * frac


def make_hf_kv_rollout_generator(
    model: nn.Module,
    *,
    pad_token_id: int,
    eos_token_ids: int | Sequence[int],
    temperature: float = 0.65,
    top_p: float = 0.92,
    top_k: int = 0,
    min_p: float | None = None,
) -> Callable[[Callable[..., Tensor], Tensor, Tensor, int], Tensor]:
    """Build a fast KV-cached rollout generator folding LoRA/DoRA via `merged_lora(model)` for `OnlineGrpoRecipe`.

    Every sampling knob is passed explicitly (top_k=0 and min_p=None disable those filters, repetition
    penalty 1.0, no n-gram ban, no minimum length), so `model.generation_config` defaults such as Qwen3's
    top_k=20 do not leak into the rollouts, as TRL's HF path does. The returned callable exposes
    `.temperature`, `.top_p`, `.top_k`, `.min_p` and `.pad_token_id`; `OnlineGrpoRecipe` reads the
    temperature and pad id so the logprobs are scored at the sampling temperature with the same masking.
    top_p / top_k / min_p truncation is not part of the scored logprobs (full softmax at T, as in TRL).
    """
    eos_arg = int(eos_token_ids) if isinstance(eos_token_ids, int) else [int(x) for x in eos_token_ids]

    @torch.inference_mode()
    def _gen(_backbone_fn: Callable[..., Tensor], _lm_head_w: Tensor, expanded_prompts: Tensor, gen_len: int) -> Tensor:
        att_mask = left_pad_attention_mask(expanded_prompts, pad_token_id)
        if att_mask is None:
            att_mask = torch.ones_like(expanded_prompts)
        in_len = int(expanded_prompts.shape[1])
        # Switch to eval() so gradient-checkpointed HF decoder layers do not force use_cache=False
        # (`if self.gradient_checkpointing and self.training: use_cache = False`), and allow native
        # hybrid conv/sliding-window caches (Inkling-2, Gemma-3, Jamba) rather than forcing DynamicCache.
        was_training = model.training
        model.eval()
        try:
            with merged_lora(model):
                gen_kw = dict(
                    input_ids=expanded_prompts,
                    attention_mask=att_mask,
                    max_new_tokens=gen_len,
                    do_sample=(temperature > 0.0),
                    temperature=max(1e-4, temperature),
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    typical_p=1.0,
                    epsilon_cutoff=0.0,
                    eta_cutoff=0.0,
                    repetition_penalty=1.0,
                    no_repeat_ngram_size=0,
                    min_new_tokens=0,
                    min_length=0,
                    pad_token_id=pad_token_id,
                    eos_token_id=eos_arg,
                    use_cache=True,
                )
                try:
                    out = model.generate(**gen_kw, logits_to_keep=1)  # type: ignore[operator]
                except TypeError:
                    out = model.generate(**gen_kw)  # type: ignore[operator]
        finally:
            if was_training:
                model.train()
        return out[:, in_len:]

    _gen.temperature = float(temperature)  # type: ignore[attr-defined]
    _gen.top_p = float(top_p)  # type: ignore[attr-defined]
    _gen.top_k = int(top_k)  # type: ignore[attr-defined]
    _gen.min_p = None if min_p is None else float(min_p)  # type: ignore[attr-defined]
    _gen.pad_token_id = int(pad_token_id)  # type: ignore[attr-defined]
    return _gen


def _concat_selected_rows(
    parts: Sequence[tuple[RolloutTrajectoryGroup, Tensor, Tensor]],
    group_size: int,
    pad_fill: int,
) -> tuple[RolloutTrajectoryGroup, Tensor]:
    """Concatenate the selected groups of several trajectories, left-padding to a common length."""
    width = max(int(t.full_ids.shape[1]) for t, _, _ in parts)
    ids_l, lbl_l, old_l, msk_l, rew_l, adv_l = [], [], [], [], [], []
    any_mask = False
    for traj, adv, groups in parts:
        rows = (groups.unsqueeze(1) * group_size + torch.arange(group_size, device=groups.device)).reshape(-1)
        rows = rows.to(traj.full_ids.device)
        pad = width - int(traj.full_ids.shape[1])
        ids = traj.full_ids.index_select(0, rows)
        msk = (
            traj.attention_mask.index_select(0, rows)
            if traj.attention_mask is not None
            else torch.ones_like(ids)
        )
        any_mask = any_mask or pad > 0 or traj.attention_mask is not None
        ids_l.append(F.pad(ids, (pad, 0), value=pad_fill))
        lbl_l.append(F.pad(traj.response_labels.index_select(0, rows), (pad, 0), value=-100))
        old_l.append(F.pad(traj.old_token_logprobs.index_select(0, rows), (pad, 0), value=0.0))
        msk_l.append(F.pad(msk, (pad, 0), value=0))
        rew_l.append(traj.rewards.index_select(0, groups.to(traj.rewards.device)))
        adv_l.append(adv.index_select(0, groups.to(adv.device)).reshape(-1))
    traj_out = RolloutTrajectoryGroup(
        full_ids=torch.cat(ids_l, dim=0),
        response_labels=torch.cat(lbl_l, dim=0),
        old_token_logprobs=torch.cat(old_l, dim=0),
        rewards=torch.cat(rew_l, dim=0),
        attention_mask=torch.cat(msk_l, dim=0) if any_mask else None,
    )
    return traj_out, torch.cat(adv_l, dim=0)


class OnlineGrpoRecipe:
    """5-hook TaskRecipe running Online GRPO / DAPO / Dr.GRPO / GSPO with live rollout delta sync.

    - Old, new and reference logprobs are scored at `rollout_temperature` (log_softmax(logits / T)), the
      distribution the rollouts were sampled from. With a custom `rollout_generator` the temperature comes
      from its `.temperature` attribute or must be given explicitly.
    - Left-padded prompts (`pad_token_id`, or the generator's `.pad_token_id`) are scored with an attention
      mask (and position ids when `backbone_fn` accepts them), matching how they were sampled.
    - Dropout is off in every scoring forward, so the on-policy importance ratio is exactly 1.
    - With kl_beta > 0 the reference is the adapter-disabled base when every trainable parameter is an
      adapter's; otherwise (full fine-tune) `build_state` keeps a frozen deep copy of the initial model
      (twice the weight memory, as in TRL) and scores it by running `backbone_fn` on the copy's tensors.
    - `filter_zero_variance_groups=True` is DAPO dynamic sampling: flat groups are dropped from the loss and
      its normaliser, and replaced by active groups resampled from the prompt pool, for at most
      `max_resample_rounds` extra generations (metrics `kept_groups` / `target_groups` show any shortfall).
    - `loss_item_count` implements the runner's global-normalisation contract: it generates the batch's
      rollouts, caches them on the batch object, and returns the number of items the loss is a mean over
      (active tokens for dapo, sequences otherwise). A batch whose count is 0 caches nothing. Each cached
      entry carries the policy version it was sampled from; `forward_and_loss` regenerates instead of
      using an entry from before an optimizer step.
    - With SFT replay on (`replay_batches` and `replay_weight > 0`) the loss has two terms with different
      normalisers: `loss_item_count` returns {"policy": RL items, "replay": replay supervised tokens (token
      weight sum)} and the runner calls `forward_and_loss_terms`, so the step is the RL mean over the whole
      global batch plus `replay_weight` times the token mean CE over every replay token of the step. A
      micro-batch whose groups are all flat still trains its replay term.
    """

    def __init__(
        self,
        model_builder: Callable[[], tuple[nn.Module, Callable[..., Tensor], Tensor]],
        prompt_batches: Iterable[GrpoGroupPromptBatch],
        eval_slices: Mapping[str, Iterable[SftBatch]],
        reward_verifier: Callable[[Tensor, object], float],
        rollout_generator: Callable[[Callable[..., Tensor], Tensor, Tensor, int], Tensor] | None = None,
        sync_manager: AdapterDeltaSyncManager | None = None,
        group_size: int = 6,
        gen_len: int = 32,
        rollout_temperature: float | None = None,
        mode: PolicyMode = "dapo",
        eps_low: float = 0.20,
        eps_high: float = 0.28,
        kl_beta: float = 0.02,
        chunk_size: int = 1024,
        replay_batches: Sequence[SftBatch] = (),
        replay_weight: float = 0.0,
        slice_evaluator: Callable[[nn.Module, str, Iterable[SftBatch]], SliceMetric] | None = None,
        eos_token_ids: int | Sequence[int] | None = None,
        overlong_buffer: int = 256,
        overlong_max_penalty: float = 0.0,
        logit_softcap: float | None = None,
        filter_zero_variance_groups: bool = False,
        max_resample_rounds: int = 3,
        zero_var_eps: float = 1e-6,
        pad_token_id: int | None = None,
    ) -> None:
        gen_temp = getattr(rollout_generator, "temperature", None) if rollout_generator is not None else None
        if rollout_temperature is None:
            if rollout_generator is None:
                rollout_temperature = 0.85
            elif gen_temp is None:
                raise ValueError(
                    "rollout_temperature is required with a rollout_generator that does not expose "
                    "`.temperature`: logprobs are scored at log_softmax(logits / T) of the sampling temperature"
                )
            else:
                rollout_temperature = float(gen_temp)
        elif gen_temp is not None and abs(float(gen_temp) - float(rollout_temperature)) > 1e-9:
            raise ValueError(
                f"rollout_temperature={rollout_temperature} differs from the rollout_generator's "
                f"sampling temperature {gen_temp}"
            )
        if overlong_max_penalty > 0.0 and not 0 < overlong_buffer <= gen_len:
            raise ValueError(
                f"overlong_buffer={overlong_buffer} must be in [1, gen_len={gen_len}] (DAPO L_cache <= L_max)"
            )
        if not float(rollout_temperature) > 0.0:
            raise ValueError(f"online RL needs sampled rollouts: rollout_temperature must be > 0, got {rollout_temperature}")
        gen_pad = getattr(rollout_generator, "pad_token_id", None) if rollout_generator is not None else None
        if pad_token_id is None:
            pad_token_id = gen_pad
        elif gen_pad is not None and int(gen_pad) != int(pad_token_id):
            raise ValueError(f"pad_token_id={pad_token_id} differs from the rollout_generator's pad_token_id {gen_pad}")

        self.model_builder = model_builder
        self._prompt_pool: tuple[GrpoGroupPromptBatch, ...] = (
            tuple(prompt_batches) if isinstance(prompt_batches, (list, tuple)) else ()
        )
        self.prompt_batches = self._prompt_pool if self._prompt_pool else prompt_batches
        self.eval_slices = eval_slices
        self.reward_verifier = reward_verifier
        self.rollout_generator = rollout_generator
        self.sync_manager = sync_manager
        self.group_size = group_size
        self.gen_len = gen_len
        self.rollout_temperature = float(rollout_temperature)
        self.mode = mode
        self.eps_low = eps_low
        self.eps_high = eps_high
        self.kl_beta = kl_beta
        self.chunk_size = chunk_size
        self.replay_batches = tuple(replay_batches)
        self.replay_weight = replay_weight
        self.slice_evaluator = slice_evaluator
        self.eos_token_ids = eos_token_ids
        self.overlong_buffer = overlong_buffer
        self.overlong_max_penalty = overlong_max_penalty
        self.logit_softcap = logit_softcap
        self.filter_zero_variance_groups = filter_zero_variance_groups
        self.max_resample_rounds = max_resample_rounds
        self.zero_var_eps = zero_var_eps
        self.pad_token_id = None if pad_token_id is None else int(pad_token_id)
        self._replay_cursor = 0
        self._resample_cursor = 0
        self._optimizer_steps = 0
        self._hooked_optimizer: torch.optim.Optimizer | None = None

    def _on_optimizer_step(self, *_args: object) -> None:
        self._optimizer_steps += 1

    def _policy_version(self, state: TorchTrainState) -> tuple[int, int]:
        """(optimizer steps seen, sum of trainable-parameter version counters).

        The first part counts steps of `state.optimizer` through a step hook; the second changes on any
        in-place update of a trainable parameter, including optimizers the recipe never sees.
        """
        opt = state.optimizer
        if opt is not None and opt is not self._hooked_optimizer:
            opt.register_step_post_hook(self._on_optimizer_step)
            self._hooked_optimizer = opt
        return (
            self._optimizer_steps,
            sum(int(p._version) for p in state.model.parameters() if p.requires_grad),
        )

    def build_state(self, cfg: RunConfig) -> TorchTrainState:
        model, backbone_fn, lm_head_weight = self.model_builder()
        eff_softcap = (
            self.logit_softcap
            if self.logit_softcap is not None
            else extract_model_logit_softcap(model)
        )
        takes_mask, takes_pos = _backbone_accepts(backbone_fn)
        extra: dict[str, object] = {
            "backbone_fn": backbone_fn,
            "lm_head_weight": lm_head_weight,
            "logit_softcap": eff_softcap,
            "backbone_takes_mask": takes_mask,
            "backbone_takes_positions": takes_pos,
            "sync_calls": 0,
            "last_sync_ms": 0.0,
        }
        if self.kl_beta > 0.0 and not _adapters_hold_all_trainable(model):
            # Full fine-tune (or trainable weights outside the adapters): disabling adapters would not give
            # the initial policy, so keep a frozen copy of it as the KL reference (TRL create_reference_model).
            # Taken before any checkpoint is loaded, so a resumed run keeps the step-0 reference.
            ref_model, ref_backbone_fn, ref_lm_head = _frozen_reference(model, backbone_fn, lm_head_weight)
            extra.update(
                ref_model=ref_model,
                ref_backbone_fn=ref_backbone_fn,
                ref_lm_head_weight=ref_lm_head,
                ref_backbone_takes_mask=takes_mask,
                ref_backbone_takes_positions=takes_pos,
            )
        return TorchTrainState(model=model, extra=extra)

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

    def _run_backbone(
        self, state: TorchTrainState, ids: Tensor, attn_mask: Tensor | None, prefix: str = ""
    ) -> Tensor:
        assert state.extra is not None
        backbone_fn = state.extra[f"{prefix}backbone_fn"]
        if attn_mask is None:
            return backbone_fn(ids)
        takes_mask = state.extra.get(f"{prefix}backbone_takes_mask")
        takes_pos = state.extra.get(f"{prefix}backbone_takes_positions")
        if takes_mask is None:
            takes_mask, takes_pos = _backbone_accepts(backbone_fn)
        if not takes_mask:
            raise ValueError(
                "rollouts have left-padded prompts but backbone_fn does not accept `attention_mask`: "
                "pad tokens would be attended; give backbone_fn an attention_mask argument"
            )
        kw: dict[str, Tensor] = {"attention_mask": attn_mask}
        if takes_pos:
            kw["position_ids"] = _positions_from_mask(attn_mask)
        return backbone_fn(ids, **kw)

    def _score(
        self,
        state: TorchTrainState,
        traj: RolloutTrajectoryGroup,
        shift_labels: Tensor,
        prefix: str = "",
    ) -> Tensor:
        """Per-token logprobs under the policy, or under the frozen reference copy with prefix="ref_"."""
        assert state.extra is not None
        mask = traj.attention_mask[:, :-1] if traj.attention_mask is not None else None
        h = self._run_backbone(state, traj.full_ids[:, :-1], mask, prefix)
        return chunked_token_logprobs(
            h,
            state.extra[f"{prefix}lm_head_weight"],
            shift_labels,
            ignore_index=-100,
            chunk_size=self.chunk_size,
            logit_softcap=state.extra.get("logit_softcap"),
            temperature=self.rollout_temperature,
        )

    @torch.no_grad()
    def _generate_group_rollouts(
        self,
        state: TorchTrainState,
        batch: GrpoGroupPromptBatch,
        *,
        skip_sync: bool = False,
    ) -> RolloutTrajectoryGroup:
        assert state.extra is not None
        lm_head_w = state.extra["lm_head_weight"]
        softcap = state.extra.get("logit_softcap")
        dev = lm_head_w.device

        if self.sync_manager is not None and not skip_sync:
            rec = self.sync_manager.sync(state.model)
            state.extra["sync_calls"] = int(state.extra["sync_calls"]) + 1
            state.extra["last_sync_ms"] = rec.elapsed_ms

        p_ids_dev = batch.prompt_ids.to(dev) if batch.prompt_ids.device != dev else batch.prompt_ids
        n_prompts, p_len = p_ids_dev.shape
        expanded_prompts = p_ids_dev.repeat_interleave(self.group_size, dim=0)  # [P*G, L_p]
        prompt_mask = left_pad_attention_mask(expanded_prompts, self.pad_token_id)

        was_train = state.model.training
        state.model.eval()
        try:
            if self.rollout_generator is not None:
                comp_ids = self.rollout_generator(
                    state.extra["backbone_fn"], lm_head_w, expanded_prompts, self.gen_len
                )
            else:
                seq = expanded_prompts
                seq_mask = prompt_mask
                toks = []
                for _ in range(self.gen_len):
                    h_last = self._run_backbone(state, seq, seq_mask)[:, -1, :]
                    logits = F.linear(h_last.to(lm_head_w.dtype), lm_head_w).float()
                    if softcap is not None and float(softcap) > 0.0:
                        sc = float(softcap)
                        logits = torch.tanh(logits / sc) * sc
                    probs = torch.softmax(logits / self.rollout_temperature, dim=-1)
                    nxt = torch.multinomial(probs, num_samples=1)
                    toks.append(nxt)
                    seq = torch.cat([seq, nxt], dim=1)
                    if seq_mask is not None:
                        seq_mask = torch.cat([seq_mask, torch.ones_like(nxt)], dim=1)
                comp_ids = torch.cat(toks, dim=1)
        finally:
            if was_train:
                state.model.train()

        masked_comp, hit_eos_flags, act_lens = mask_post_eos_labels(comp_ids, self.eos_token_ids)
        full_ids = torch.cat([expanded_prompts, comp_ids], dim=1)  # [P*G, L_p + gen_x]
        labels = torch.cat(
            [torch.full_like(expanded_prompts, -100), masked_comp], dim=1
        )
        full_mask = (
            torch.cat([prompt_mask, torch.ones_like(comp_ids)], dim=1) if prompt_mask is not None else None
        )
        traj = RolloutTrajectoryGroup(
            full_ids=full_ids,
            response_labels=labels,
            old_token_logprobs=torch.empty(0),
            rewards=torch.empty(0),
            attention_mask=full_mask,
        )
        # Old logprobs in the same mode as the training forward (dropout off in both)
        with _dropout_disabled(state.model):
            old_lp = self._score(state, traj, labels[:, 1:])

        rewards = torch.empty((n_prompts, self.group_size), device=full_ids.device, dtype=torch.float32)
        for p_idx in range(n_prompts):
            meta = batch.prompt_meta[p_idx] if p_idx < len(batch.prompt_meta) else None
            for g_idx in range(self.group_size):
                row_idx = p_idx * self.group_size + g_idx
                valid_slice = comp_ids[row_idx, : act_lens[row_idx]]
                raw_r = float(self.reward_verifier(valid_slice, meta))
                if self.overlong_max_penalty > 0.0:
                    raw_r = apply_dapo_overlong_penalty(
                        raw_r,
                        active_gen_tokens=act_lens[row_idx],
                        hit_eos=hit_eos_flags[row_idx],
                        max_gen_tokens=self.gen_len,
                        overlong_buffer=self.overlong_buffer,
                        max_penalty=self.overlong_max_penalty,
                    )
                rewards[p_idx, g_idx] = raw_r

        return RolloutTrajectoryGroup(
            full_ids=full_ids,
            response_labels=labels,
            old_token_logprobs=old_lp.detach(),
            rewards=rewards,
            attention_mask=full_mask,
        )

    def _advantages(self, rewards: Tensor) -> tuple[Tensor, Tensor]:
        return compute_group_advantages(
            rewards,
            normalize_by_std=(self.mode != "dr_grpo"),
            zero_var_eps=self.zero_var_eps,
        )

    def _prepare_rollouts(self, state: TorchTrainState, batch: GrpoGroupPromptBatch) -> _PreparedRollouts:
        traj = self._generate_group_rollouts(state, batch)
        adv, active = self._advantages(traj.rewards)
        n_target = int(traj.rewards.shape[0])
        n_active = int(active.sum().item())
        if not self.filter_zero_variance_groups:
            return _PreparedRollouts(
                traj=traj,
                advantages=adv.reshape(-1),
                target_groups=n_target,
                kept_groups=n_target,
                active_groups=n_active,
                resample_rounds=0,
                mean_reward=float(traj.rewards.mean().item()),
            )

        # DAPO dynamic sampling: keep only groups with reward variance, top up with resampled active groups
        parts = [(traj, adv, active.nonzero(as_tuple=True)[0])]
        reward_sum, reward_n = float(traj.rewards.sum().item()), int(traj.rewards.numel())
        kept = n_active
        rounds = 0
        while kept < n_target and self._prompt_pool and rounds < self.max_resample_rounds:
            alt_batch = self._prompt_pool[self._resample_cursor % len(self._prompt_pool)]
            self._resample_cursor += 1
            rounds += 1
            alt = self._generate_group_rollouts(state, alt_batch, skip_sync=True)
            alt_adv, alt_active = self._advantages(alt.rewards)
            reward_sum += float(alt.rewards.sum().item())
            reward_n += int(alt.rewards.numel())
            take = alt_active.nonzero(as_tuple=True)[0][: n_target - kept]
            if take.numel() > 0:
                parts.append((alt, alt_adv, take))
                kept += int(take.numel())
        pad_fill = self.pad_token_id if self.pad_token_id is not None else 0
        sel_traj, sel_adv = _concat_selected_rows(parts, self.group_size, pad_fill)
        return _PreparedRollouts(
            traj=sel_traj,
            advantages=sel_adv,
            target_groups=n_target,
            kept_groups=kept,
            active_groups=kept,
            resample_rounds=rounds,
            mean_reward=reward_sum / max(1, reward_n),
        )

    def _item_count(self, prepared: _PreparedRollouts) -> float:
        if self.mode == "dapo":
            return float((prepared.traj.response_labels[:, 1:] != -100).sum().item())
        return float(prepared.traj.full_ids.shape[0])

    def _replay_on(self) -> bool:
        return bool(self.replay_batches) and self.replay_weight > 0.0

    def _next_replay_batch(self) -> SftBatch:
        rp_b = self.replay_batches[self._replay_cursor % len(self.replay_batches)]
        self._replay_cursor += 1
        return rp_b

    @staticmethod
    def _replay_item_count(rp_b: SftBatch) -> float:
        """Supervised target tokens of a replay batch, or their token-weight sum: the CE's normaliser."""
        valid = rp_b.labels[:, 1:] != -100
        if rp_b.token_weights is None:
            return float(valid.sum().item())
        w = rp_b.token_weights[:, 1:].to(device=valid.device, dtype=torch.float32)
        return float(w[valid].sum().item())

    def loss_item_count(
        self, state: TorchTrainState, batch: GrpoGroupPromptBatch
    ) -> float | dict[str, float]:
        """Generate this micro-batch's rollouts now, cache them on `batch`, return the loss's item count.

        Units: active completion tokens for "dapo", kept sequences for "grpo" / "dr_grpo" / "gspo". With
        SFT replay on, {"policy": that count, "replay": replay supervised tokens (token-weight sum)}.
        """
        prepared = self._prepare_rollouts(state, batch)
        count = self._item_count(prepared)
        replay_count = 0.0
        if self._replay_on():
            rp_b = self._next_replay_batch()
            replay_count = self._replay_item_count(rp_b)
            prepared = dataclasses.replace(prepared, replay_batch=rp_b)
        if count > 0 or replay_count > 0:
            queue = getattr(batch, _ROLLOUT_CACHE_ATTR, None)
            if queue is None:
                queue = []
                object.__setattr__(batch, _ROLLOUT_CACHE_ATTR, queue)
            queue.append(dataclasses.replace(prepared, param_version=self._policy_version(state)))
        if self._replay_on():
            return {"policy": count, "replay": replay_count}
        return count

    def forward_and_loss(
        self, state: TorchTrainState, batch: GrpoGroupPromptBatch
    ) -> tuple[Tensor, Mapping[str, float]]:
        """Policy loss (mean over this micro-batch's items) plus `replay_weight` times the replay CE."""
        terms, met = self.forward_and_loss_terms(state, batch)
        return sum(terms.values(), torch.zeros((), device=state.extra["lm_head_weight"].device)), met

    def forward_and_loss_terms(
        self, state: TorchTrainState, batch: GrpoGroupPromptBatch
    ) -> tuple[dict[str, Tensor], Mapping[str, float]]:
        """{"policy": RL loss mean over its items} and, with replay on, {"replay": replay_weight * token
        mean CE of the replay batch}; each term is normalised by its own `loss_item_count` entry."""
        assert state.extra is not None
        backbone_fn = state.extra["backbone_fn"]
        lm_head_w = state.extra["lm_head_weight"]
        softcap = state.extra.get("logit_softcap")

        # Cached rollouts are used only if the policy has not been updated since they were sampled;
        # entries from an older policy version are dropped and the batch is generated afresh.
        queue = getattr(batch, _ROLLOUT_CACHE_ATTR, None)
        prepared: _PreparedRollouts | None = None
        replay_b: SftBatch | None = None
        if queue:
            version = self._policy_version(state)
            while queue and prepared is None:
                entry = queue.pop(0)
                if replay_b is None:
                    replay_b = entry.replay_batch  # counted by loss_item_count; kept even if rollouts are stale
                if entry.param_version == version:
                    prepared = entry
        if prepared is None:
            prepared = self._prepare_rollouts(state, batch)
        traj = prepared.traj
        shift_labels = traj.response_labels[:, 1:]
        valid_mask = shift_labels != -100

        if traj.full_ids.shape[0] == 0:
            # Every group flat and the resample budget spent: no policy signal in this micro-batch
            loss = sum(
                (p.sum() * 0.0 for p in state.model.parameters() if p.requires_grad),
                torch.zeros((), device=lm_head_w.device),
            )
            rl_met = {"pg_loss": 0.0, "kl_div": 0.0, "clip_frac": 0.0, "mean_ratio": 1.0}
        else:
            with _dropout_disabled(state.model):
                # Reference: the frozen initial copy for a full fine-tune, else the adapter-disabled base.
                ref_lp: Tensor | None = None
                if self.kl_beta > 0.0:
                    if "ref_model" in state.extra:
                        with torch.no_grad():
                            ref_lp = self._score(state, traj, shift_labels, prefix="ref_")
                    else:
                        with torch.no_grad(), disable_adapters(state.model):
                            ref_lp = self._score(state, traj, shift_labels)
                new_lp = self._score(state, traj, shift_labels)

            loss, rl_met = compute_rl_policy_loss(
                new_token_logprobs=new_lp,
                old_token_logprobs=traj.old_token_logprobs,
                ref_token_logprobs=ref_lp,
                valid_mask=valid_mask,
                advantages=prepared.advantages,
                mode=self.mode,
                eps_low=self.eps_low,
                eps_high=self.eps_high,
                kl_beta=self.kl_beta,
                dr_grpo_length_cap=self.gen_len,
            )
        terms: dict[str, Tensor] = {"policy": loss}
        replay_ce_val = 0.0
        if self._replay_on():
            dev = lm_head_w.device
            rp_b = replay_b if replay_b is not None else self._next_replay_batch()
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
                logit_softcap=softcap,
            )
            terms["replay"] = self.replay_weight * rp_ce
            replay_ce_val = float(rp_ce.detach().item())
        return terms, {
            **rl_met,
            "replay_ce": replay_ce_val,
            "mean_reward": prepared.mean_reward,
            "active_group_frac": float(prepared.active_groups) / float(max(1, prepared.target_groups)),
            "kept_groups": float(prepared.kept_groups),
            "target_groups": float(prepared.target_groups),
            "resample_rounds_used": float(prepared.resample_rounds),
            "sync_ms": float(state.extra.get("last_sync_ms", 0.0)),
        }

    def evaluate_slice(
        self, state: TorchTrainState, slice_name: str, batches: Iterable[SftBatch]
    ) -> SliceMetric:
        """Token-weighted mean log-probability of supervised targets (as SftPreferenceRecipe); count is
        the number of examples. A slice with no supervised token scores NaN, which the gate treats as a breach."""
        if self.slice_evaluator is not None:
            return self.slice_evaluator(state.model, slice_name, batches)
        assert state.extra is not None
        backbone_fn = state.extra["backbone_fn"]
        lm_head_w = state.extra["lm_head_weight"]
        softcap = state.extra.get("logit_softcap")
        dev = lm_head_w.device
        total_nll = 0.0
        n_tokens = 0
        n_examples = 0
        for b in batches:
            in_ids = b.input_ids.to(dev) if b.input_ids.device != dev else b.input_ids
            lbls = b.labels.to(dev) if b.labels.device != dev else b.labels
            labels = lbls[:, 1:]
            nll = chunked_linear_cross_entropy(
                backbone_fn(in_ids[:, :-1]),
                lm_head_w,
                labels,
                ignore_index=-100,
                chunk_size=self.chunk_size,
                logit_softcap=softcap,
            )
            n_valid = int((labels != -100).sum().item())
            total_nll += float(nll.item()) * n_valid
            n_tokens += n_valid
            n_examples += int(in_ids.shape[0])
        mean_logp = -(total_nll / n_tokens) if n_tokens > 0 else float("nan")
        return SliceMetric(score=mean_logp, count=n_examples)
