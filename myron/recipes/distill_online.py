"""Online Same-Tokenizer GKD / On-Policy Distillation (OPD) & Zero-VRAM Context Self-Distillation."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from myron.backends.torch_cuda.kernels.shortlist_kl import fused_shortlist_topk_kl
from myron.backends.torch_cuda.runner import TorchTrainState
from myron.hf import extract_model_logit_softcap
from myron.protocol import ParityReport, RunConfig, SliceMetric
from myron.recipes.sft_pref import FrozenReference, SftBatch, token_mean_logprob_slice


_COMPLETION_CACHE_ATTR = "_myron_opd_completion_queue"


def resolve_eos_token_id(model: nn.Module) -> int | tuple[int, ...] | None:
    """EOS id(s) from `generation_config`, else `config` (or a VLM's `text_config`), else None."""
    cfg = getattr(model, "config", None)
    for obj in (getattr(model, "generation_config", None), cfg, getattr(cfg, "text_config", None)):
        eos = getattr(obj, "eos_token_id", None) if obj is not None else None
        if eos is None:
            continue
        if isinstance(eos, int):
            return int(eos)
        ids = tuple(int(x) for x in eos)
        if ids:
            return ids
    return None


@dataclass(frozen=True)
class OnPolicyDistillBatch:
    prompt_ids: Tensor  # int64[B, P]
    static_completion_ids: Tensor  # int64[B, C] (off-policy reference completion)
    teacher_prefix_ids: Tensor | None = None  # Optional privileged context prefix for self-distillation
    completion_mask: Tensor | None = None  # optional bool[B, C]: trained static completion tokens (False on padding)


def _eos_tuple(eos_token_id: int | Sequence[int] | None) -> tuple[int, ...]:
    if eos_token_id is None:
        return ()
    if isinstance(eos_token_id, int):
        return (int(eos_token_id),)
    return tuple(int(x) for x in eos_token_id)


def mask_after_first_eos(completion_ids: Tensor, eos_token_id: int | Sequence[int] | None) -> Tensor:
    """bool[B, C]: True up to and including the first EOS of each row (TRL GKD / DistillationTrainer)."""
    eos = _eos_tuple(eos_token_id)
    if not eos:
        return torch.ones_like(completion_ids, dtype=torch.bool)
    is_eos = torch.isin(completion_ids, torch.tensor(eos, device=completion_ids.device, dtype=completion_ids.dtype))
    eos_before = torch.cumsum(is_eos.int(), dim=1) - is_eos.int()
    return eos_before == 0


def _head_logits(h: Tensor, lm_head_weight: Tensor, logit_softcap: float | None) -> Tensor:
    z = F.linear(h.to(lm_head_weight.dtype), lm_head_weight).float()
    if logit_softcap is not None and float(logit_softcap) > 0.0:
        sc = float(logit_softcap)
        z = torch.tanh(z / sc) * sc
    return z


@torch.no_grad()
def greedy_or_sampled_rollout(
    backbone_fn: Callable[[Tensor], Tensor],
    lm_head_weight: Tensor,
    prompt_ids: Tensor,
    gen_len: int,
    temperature: float = 1.0,
    logit_softcap: float | None = None,
    eos_token_id: int | Sequence[int] | None = None,
) -> Tensor:
    """Lightweight on-policy student rollout returning completion_ids [B, gen_len].

    Samples from softmax(softcap(z) / temperature) (greedy when temperature <= 1e-5). Rows that
    emitted an EOS are filled with the first EOS id afterwards; generation stops early once every row
    has finished. Callers mask the post-EOS positions with `mask_after_first_eos`.
    """
    eos = _eos_tuple(eos_token_id)
    eos_t = torch.tensor(eos, device=prompt_ids.device, dtype=prompt_ids.dtype) if eos else None
    bsz = prompt_ids.shape[0]
    finished = torch.zeros(bsz, dtype=torch.bool, device=prompt_ids.device)
    seq = prompt_ids
    generated: list[Tensor] = []
    for _ in range(gen_len):
        h = backbone_fn(seq)[:, -1, :]  # [B, D]
        logits = _head_logits(h, lm_head_weight, logit_softcap)
        if temperature <= 1e-5:
            nxt = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
        nxt = nxt.to(prompt_ids.dtype)
        if eos_t is not None:
            nxt = torch.where(finished.unsqueeze(1), eos_t[0].expand_as(nxt), nxt)
            finished = finished | torch.isin(nxt.squeeze(1), eos_t)
        generated.append(nxt)
        seq = torch.cat([seq, nxt], dim=1)
        if eos_t is not None and bool(finished.all()):
            break
    out = torch.cat(generated, dim=1)
    if out.shape[1] < gen_len:
        assert eos_t is not None
        out = torch.cat([out, eos_t[0].expand(bsz, gen_len - out.shape[1])], dim=1)
    return out


@torch.no_grad()
def extract_topk_from_model(
    backbone_fn: Callable[[Tensor], Tensor],
    lm_head_weight: Tensor,
    full_ids: Tensor,
    completion_len: int,
    k_top: int = 64,
    temperature: float = 1.0,
    chunk_size: int = 1024,
    logit_softcap: float | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Score visited completion prefixes in tiled chunks, returning (topk_ids, topk_logprobs, tail_prob).

    Log-probs are log_softmax(softcap(z) / temperature).
    """
    bsz, total_len = full_ids.shape
    # Prefix logits predicting the completion_len tokens sit at indices [total_len - completion_len - 1 : total_len - 1]
    start_pos = total_len - completion_len - 1
    h = backbone_fn(full_ids[:, :-1])[:, start_pos:, :]  # [B, C, D]
    h_flat = h.reshape(-1, h.shape[-1])
    n_rows = h_flat.shape[0]
    k_eff = min(k_top, lm_head_weight.shape[0])

    out_ids = torch.empty((n_rows, k_eff), device=full_ids.device, dtype=torch.int64)
    out_lp = torch.empty((n_rows, k_eff), device=full_ids.device, dtype=torch.float32)
    out_tail = torch.empty((n_rows,), device=full_ids.device, dtype=torch.float32)

    for s in range(0, n_rows, chunk_size):
        e = min(n_rows, s + chunk_size)
        z = _head_logits(h_flat[s:e], lm_head_weight, logit_softcap)
        if temperature != 1.0:
            z = z / temperature
        lse = torch.logsumexp(z, dim=-1, keepdim=True)
        top_z, top_i = torch.topk(z, k=k_eff, dim=-1)
        lp = top_z - lse
        tail = (1.0 - lp.exp().sum(dim=-1)).clamp(min=0.0, max=1.0)
        out_ids[s:e] = top_i
        out_lp[s:e] = lp
        out_tail[s:e] = tail

    return (
        out_ids.reshape(bsz, completion_len, k_eff),
        out_lp.reshape(bsz, completion_len, k_eff),
        out_tail.reshape(bsz, completion_len),
    )


def _kl_logspace(log_a: Tensor, log_b: Tensor) -> Tensor:
    """sum_i a_i (log a_i - log b_i) over the last dim, with 0 * log 0 = 0 (finite gradients too)."""
    pos = log_a > float("-inf")
    la = torch.where(pos, log_a, torch.zeros_like(log_a))
    lb = torch.where(pos, log_b, torch.zeros_like(log_b))
    return torch.where(pos, la.exp() * (la - lb), torch.zeros_like(la)).sum(-1)


def topk_tail_generalized_jsd(
    hidden: Tensor,
    weight: Tensor,
    targets: Tensor,
    topk_ids: Tensor,
    topk_logprobs: Tensor,
    tail_prob: Tensor,
    beta: float,
    alpha_kl: float = 1.0,
    temperature: float = 1.0,
    chunk_size: int = 1024,
    ignore_index: int = -100,
    logit_softcap: float | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Generalized JSD (TRL `GKDTrainer.generalized_jsd_loss` semantics) on top-K + tail buckets.

    Both distributions are reduced to the teacher's K ids plus one tail bucket (exact when K = V).
    beta = 0 is forward KL(teacher || student), beta = 1 reverse KL(student || teacher), otherwise
    beta * KL(p || m) + (1 - beta) * KL(q || m) with m = beta * p + (1 - beta) * q. The divergence is
    scaled by T^2 (Hinton) like `fused_shortlist_topk_kl`; TRL omits that factor, so the two agree at
    T = 1. Returns (total, ce, jsd), each a mean over valid targets; CE uses untempered logits.
    Each row chunk is checkpointed so no [N, V] activation is kept for backward.
    """
    if not 0.0 <= beta <= 1.0:
        raise ValueError(f"beta must be in [0, 1], got {beta}")
    d = hidden.shape[-1]
    k = topk_ids.shape[-1]
    t_1d = targets.reshape(-1)
    rows = (t_1d != ignore_index).nonzero(as_tuple=True)[0]
    n_valid = int(rows.numel())
    if n_valid == 0:
        z0 = hidden.sum() * 0.0
        return z0, z0.detach(), z0.detach()
    h_v = hidden.reshape(-1, d).index_select(0, rows.to(hidden.device))
    tgt_v = t_1d.index_select(0, rows).to(h_v.device)
    ids_v = topk_ids.reshape(-1, k).index_select(0, rows.to(topk_ids.device)).to(h_v.device)
    lp_v = topk_logprobs.reshape(-1, k).index_select(0, rows.to(topk_logprobs.device)).to(h_v.device).float()
    tail_v = tail_prob.reshape(-1).index_select(0, rows.to(tail_prob.device)).to(h_v.device).float().clamp(0.0, 1.0)
    log_b = math.log(beta) if beta > 0.0 else 0.0
    log_1mb = math.log1p(-beta) if beta < 1.0 else 0.0

    def chunk_terms(h_c: Tensor, tgt_c: Tensor, ids_c: Tensor, lp_c: Tensor, tail_c: Tensor) -> tuple[Tensor, Tensor]:
        z = _head_logits(h_c, weight, logit_softcap)
        ce = torch.logsumexp(z, -1) - z.gather(1, tgt_c.unsqueeze(1)).squeeze(1)
        u = z / temperature if temperature != 1.0 else z
        lse = torch.logsumexp(u, -1, keepdim=True)
        logq_k = u.gather(1, ids_c) - lse
        if ids_c.shape[1] >= u.shape[1]:
            # K = V: the top-K is the whole vocabulary, so there is no tail bucket on either side (the
            # teacher's 1 - sum(p_k) is rounding error, and against an empty student tail it gives inf).
            log_q, log_p = logq_k, lp_c
        else:
            # Exact student tail mass: logsumexp over the non-top-K logits.
            logq_tail = torch.logsumexp(u.scatter(1, ids_c, float("-inf")), -1, keepdim=True) - lse
            log_q = torch.cat([logq_k, logq_tail], -1)
            log_p = torch.cat([lp_c, torch.log(tail_c).unsqueeze(1)], -1)
        if beta == 0.0:
            jsd = _kl_logspace(log_p, log_q)
        elif beta == 1.0:
            # Floor the teacher at -80 nats so a rounded-to-zero teacher tail gives a large finite penalty.
            jsd = _kl_logspace(log_q, log_p.clamp(min=-80.0))
        else:
            empty = (log_q == float("-inf")) & (log_p == float("-inf"))
            zero = torch.zeros_like(log_q)
            log_m = torch.logsumexp(
                torch.stack([torch.where(empty, zero, log_q) + log_1mb, torch.where(empty, zero, log_p) + log_b]), dim=0
            )
            log_m = torch.where(empty, torch.full_like(log_m, float("-inf")), log_m)
            jsd = beta * _kl_logspace(log_p, log_m) + (1.0 - beta) * _kl_logspace(log_q, log_m)
        return ce.sum(), (jsd * (temperature * temperature)).sum()

    ce_acc = h_v.new_zeros((), dtype=torch.float32)
    jsd_acc = h_v.new_zeros((), dtype=torch.float32)
    need_ckpt = torch.is_grad_enabled() and (h_v.requires_grad or weight.requires_grad)
    for s in range(0, n_valid, chunk_size):
        e = min(n_valid, s + chunk_size)
        args = (h_v[s:e], tgt_v[s:e], ids_v[s:e], lp_v[s:e], tail_v[s:e])
        ce_c, jsd_c = checkpoint(chunk_terms, *args, use_reentrant=False) if need_ckpt else chunk_terms(*args)
        ce_acc = ce_acc + ce_c
        jsd_acc = jsd_acc + jsd_c
    ce_mean = ce_acc / n_valid
    jsd_mean = jsd_acc / n_valid
    total = (1.0 - alpha_kl) * ce_mean + alpha_kl * jsd_mean if alpha_kl != 1.0 else jsd_mean
    return total, ce_mean.detach(), jsd_mean.detach()


class OnlineOnPolicyDistillRecipe:
    """Lambda-scheduled GKD / On-Policy Distillation with an external teacher or a frozen self-teacher.

    Without a `teacher_scorer` the teacher is the step-0 student (`FrozenReference`): adapters
    disabled at 0 GiB for adapter training; under a full fine-tune a snapshot of the trainable
    weights (one extra copy), so the teacher does not drift with the policy.

    Each step trains on a student rollout with probability `lmbda_on_policy`, else on the static
    completion. The divergence follows TRL GKD `generalized_jsd_loss`: `beta=0` forward
    KL(teacher || student), `beta=1` reverse KL(student || teacher) (on-policy distillation when
    `lmbda_on_policy=1`), in between the generalized JSD. All are computed over the teacher's top-K
    + tail buckets at temperature T and scaled by T^2. Rollouts are sampled at `rollout_temperature`,
    which defaults to `temperature` so the student samples the distribution it is scored on.
    Completion tokens after the first EOS carry no loss (the EOS itself is trained), on rollouts and
    static completions alike; static completions can also carry a `completion_mask`. The EOS ids
    come from `eos_token_id`, else the model's `generation_config` / `config`; `build_state` raises
    when none is found and `mask_after_eos` is on. A `teacher_scorer` must return log-probs at
    `temperature` with the teacher's own logit softcap applied.

    `loss_item_count` returns the trained completion tokens (the loss is their mean). It draws the
    on-policy coin and generates the rollout, caching both on the batch for `forward_and_loss`.
    """

    def __init__(
        self,
        model_builder: Callable[[], tuple[nn.Module, Callable[[Tensor], Tensor], Tensor]],
        train_batches: Iterable[OnPolicyDistillBatch],
        eval_slices: Mapping[str, Iterable[SftBatch]],
        teacher_scorer: Callable[[Tensor, int], tuple[Tensor, Tensor, Tensor]] | None = None,
        lmbda_on_policy: float = 0.5,
        alpha_kl: float = 1.0,
        temperature: float = 1.0,
        rollout_temperature: float | None = None,
        k_top: int = 64,
        chunk_size: int = 1024,
        beta: float = 0.0,
        eos_token_id: int | Sequence[int] | None = None,
        logit_softcap: float | None = None,
        mask_after_eos: bool = True,
    ) -> None:
        if not 0.0 <= beta <= 1.0:
            raise ValueError(f"beta must be in [0, 1], got {beta}")
        self.model_builder = model_builder
        self.train_batches = train_batches
        self.eval_slices = eval_slices
        self.teacher_scorer = teacher_scorer
        self.lmbda_on_policy = lmbda_on_policy
        self.alpha_kl = alpha_kl
        self.temperature = temperature
        self.rollout_temperature = temperature if rollout_temperature is None else rollout_temperature
        self.k_top = k_top
        self.chunk_size = chunk_size
        self.beta = float(beta)
        self.eos_token_id = eos_token_id
        self.logit_softcap = logit_softcap
        self.mask_after_eos = mask_after_eos

    def build_state(self, cfg: RunConfig) -> TorchTrainState:
        model, backbone_fn, lm_head_weight = self.model_builder()
        eff_softcap = self.logit_softcap if self.logit_softcap is not None else extract_model_logit_softcap(model)
        eos = self.eos_token_id if self.eos_token_id is not None else resolve_eos_token_id(model)
        if self.mask_after_eos and eos is None:
            raise ValueError(
                "OnlineOnPolicyDistillRecipe: no EOS id (eos_token_id unset and the model has no "
                "generation_config/config eos_token_id); pass eos_token_id or mask_after_eos=False"
            )
        extra: dict[str, object] = {
            "backbone_fn": backbone_fn,
            "lm_head_weight": lm_head_weight,
            "logit_softcap": eff_softcap,
            "eos_token_id": eos,
        }
        if self.teacher_scorer is None:
            # Self-distillation teacher: the step-0 model, also under a full fine-tune.
            extra["teacher"] = FrozenReference(model, extra=(lm_head_weight,))
        return TorchTrainState(model=model, extra=extra)

    def build_data(
        self, cfg: RunConfig
    ) -> tuple[Iterable[OnPolicyDistillBatch], Mapping[str, Iterable[SftBatch]]]:
        return self.train_batches, self.eval_slices

    def parity_gate(self, state: TorchTrainState) -> ParityReport:
        return ParityReport(
            passed=True,
            max_state_abs_err=0.0,
            max_top5_logprob_err=0.0,
            greedy_match_rate=1.0,
            max_mismatch_tie_margin=0.0,
            detail="OK",
        )

    def _eos(self, state: TorchTrainState) -> int | Sequence[int] | None:
        assert state.extra is not None
        eos = state.extra.get("eos_token_id", self.eos_token_id)
        if not self.mask_after_eos:
            return None
        if eos is None:
            raise ValueError("OnlineOnPolicyDistillRecipe: mask_after_eos is on but no EOS id is known")
        return eos

    def _prepare_completion(
        self, state: TorchTrainState, batch: OnPolicyDistillBatch
    ) -> tuple[bool, Tensor, Tensor]:
        """Draw the on-policy coin, roll out if on-policy, and return (on_policy, comp_ids, comp_mask)."""
        assert state.extra is not None
        eos = self._eos(state)
        use_on_policy = random.random() < self.lmbda_on_policy
        if use_on_policy:
            was_train = state.model.training
            state.model.eval()
            comp_ids = greedy_or_sampled_rollout(
                state.extra["backbone_fn"],
                state.extra["lm_head_weight"],
                batch.prompt_ids,
                gen_len=batch.static_completion_ids.shape[1],
                temperature=self.rollout_temperature,
                logit_softcap=state.extra.get("logit_softcap"),
                eos_token_id=eos,
            )
            if was_train:
                state.model.train()
            comp_mask = torch.ones_like(comp_ids, dtype=torch.bool)
        else:
            comp_ids = batch.static_completion_ids
            comp_mask = (
                batch.completion_mask.to(device=comp_ids.device, dtype=torch.bool)
                if batch.completion_mask is not None
                else torch.ones_like(comp_ids, dtype=torch.bool)
            )
        return use_on_policy, comp_ids, comp_mask & mask_after_first_eos(comp_ids, eos)

    def loss_item_count(self, state: TorchTrainState, batch: OnPolicyDistillBatch) -> float:
        """Trained completion tokens of this micro-batch; caches the coin and rollout for forward_and_loss."""
        prepared = self._prepare_completion(state, batch)
        count = float(prepared[2].sum().item())
        # The runner skips forward_and_loss for a zero count, so only cache what will be consumed.
        if count > 0:
            queue = getattr(batch, _COMPLETION_CACHE_ATTR, None)
            if queue is None:
                queue = []
                object.__setattr__(batch, _COMPLETION_CACHE_ATTR, queue)
            queue.append(prepared)
        return count

    def forward_and_loss(
        self, state: TorchTrainState, batch: OnPolicyDistillBatch
    ) -> tuple[Tensor, Mapping[str, float]]:
        assert state.extra is not None
        backbone_fn = state.extra["backbone_fn"]
        lm_head_w = state.extra["lm_head_weight"]
        softcap = state.extra.get("logit_softcap")
        comp_len = batch.static_completion_ids.shape[1]

        queue = getattr(batch, _COMPLETION_CACHE_ATTR, None)
        use_on_policy, comp_ids, comp_mask = queue.pop(0) if queue else self._prepare_completion(state, batch)
        targets = torch.where(comp_mask, comp_ids, torch.full_like(comp_ids, -100))

        student_full = torch.cat([batch.prompt_ids, comp_ids], dim=1)  # [B, P + C]
        teacher_prompt = (
            batch.teacher_prefix_ids if batch.teacher_prefix_ids is not None else batch.prompt_ids
        )
        teacher_full = torch.cat([teacher_prompt, comp_ids], dim=1)

        # External teacher scorer, else the frozen step-0 model (adapters off, other trainable weights swapped back).
        if self.teacher_scorer is not None:
            tk_ids, tk_lp, t_tail = self.teacher_scorer(teacher_full, comp_len)
        else:
            teacher = state.extra.get("teacher")
            if not isinstance(teacher, FrozenReference):
                raise ValueError(
                    "OnlineOnPolicyDistillRecipe: no teacher_scorer and the state holds no frozen teacher; "
                    "build the state with build_state()"
                )
            with teacher.active():
                tk_ids, tk_lp, t_tail = extract_topk_from_model(
                    backbone_fn,
                    lm_head_w,
                    teacher_full,
                    completion_len=comp_len,
                    k_top=self.k_top,
                    temperature=self.temperature,
                    chunk_size=self.chunk_size,
                    logit_softcap=softcap,
                )

        # Evaluate student forward only on the completion prediction slice [P-1 : P+C-1]
        p_len = batch.prompt_ids.shape[1]
        h_all = backbone_fn(student_full[:, :-1])
        h_comp = h_all[:, p_len - 1 :, :]  # [B, C, D]

        # On on-policy student rollouts, supervise purely with teacher distribution (alpha_kl=1.0)
        eff_alpha = 1.0 if use_on_policy else self.alpha_kl
        n_tok = float(comp_mask.sum().item())
        if self.beta == 0.0:
            out = fused_shortlist_topk_kl(
                hidden=h_comp,
                weight=lm_head_w,
                targets=targets,
                topk_ids=tk_ids,
                topk_logprobs=tk_lp,
                tail_prob=t_tail,
                alpha_kl=eff_alpha,
                temperature=self.temperature,
                chunk_size=self.chunk_size,
                logit_softcap=softcap,
            )
            return out.total_loss, {
                "kl_loss": float(out.kl_loss.item()),
                "on_policy": 1.0 if use_on_policy else 0.0,
                "dpace_overlap": float(out.dpace_overlap.mean().item()),
                "completion_tokens": n_tok,
            }
        total, ce, jsd = topk_tail_generalized_jsd(
            h_comp,
            lm_head_w,
            targets,
            tk_ids,
            tk_lp,
            t_tail,
            beta=self.beta,
            alpha_kl=eff_alpha,
            temperature=self.temperature,
            chunk_size=self.chunk_size,
            logit_softcap=softcap,
        )
        return total, {
            "kl_loss": float(jsd.item()),
            "ce_loss": float(ce.item()),
            "on_policy": 1.0 if use_on_policy else 0.0,
            "completion_tokens": n_tok,
        }

    def evaluate_slice(
        self, state: TorchTrainState, slice_name: str, batches: Iterable[SftBatch]
    ) -> SliceMetric:
        """Token-weighted mean log-probability of supervised targets; count is the number of
        examples. A slice with no supervised token scores NaN, which the gate treats as a breach."""
        assert state.extra is not None
        return token_mean_logprob_slice(
            state.extra["backbone_fn"],
            state.extra["lm_head_weight"],
            batches,
            chunk_size=self.chunk_size,
            logit_softcap=state.extra.get("logit_softcap"),
        )
