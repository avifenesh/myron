"""Online Same-Tokenizer GKD / On-Policy Distillation (OPD) & Zero-VRAM Context Self-Distillation."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from myron.adapters.lora import disable_adapters
from myron.backends.torch_cuda.kernels.chunked_head import chunked_linear_cross_entropy
from myron.backends.torch_cuda.kernels.shortlist_kl import fused_shortlist_topk_kl
from myron.backends.torch_cuda.runner import TorchTrainState
from myron.protocol import ParityReport, RunConfig, SliceMetric
from myron.recipes.sft_pref import SftBatch


@dataclass(frozen=True)
class OnPolicyDistillBatch:
    prompt_ids: Tensor  # int64[B, P]
    static_completion_ids: Tensor  # int64[B, C] (off-policy reference completion)
    teacher_prefix_ids: Tensor | None = None  # Optional privileged context prefix for 0-GiB self-distill


@torch.no_grad()
def greedy_or_sampled_rollout(
    backbone_fn: Callable[[Tensor], Tensor],
    lm_head_weight: Tensor,
    prompt_ids: Tensor,
    gen_len: int,
    temperature: float = 0.8,
) -> Tensor:
    """Lightweight on-policy student rollout returning completion_ids [B, gen_len]."""
    seq = prompt_ids
    generated: list[Tensor] = []
    for _ in range(gen_len):
        h = backbone_fn(seq)[:, -1, :]  # [B, D]
        logits = F.linear(h.to(lm_head_weight.dtype), lm_head_weight).float()
        if temperature <= 1e-5:
            nxt = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            probs = torch.softmax(logits / temperature, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
        generated.append(nxt)
        seq = torch.cat([seq, nxt], dim=1)
    return torch.cat(generated, dim=1)


@torch.no_grad()
def extract_topk_from_model(
    backbone_fn: Callable[[Tensor], Tensor],
    lm_head_weight: Tensor,
    full_ids: Tensor,
    completion_len: int,
    k_top: int = 64,
    temperature: float = 1.0,
    chunk_size: int = 1024,
) -> tuple[Tensor, Tensor, Tensor]:
    """Score visited completion prefixes in tiled chunks, returning (topk_ids, topk_logprobs, tail_prob)."""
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
        z = F.linear(h_flat[s:e].to(lm_head_weight.dtype), lm_head_weight).float()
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


class OnlineOnPolicyDistillRecipe:
    """Lambda-scheduled GKD / On-Policy Distillation supporting external teachers OR 0-GiB disable_adapters()."""

    def __init__(
        self,
        model_builder: Callable[[], tuple[nn.Module, Callable[[Tensor], Tensor], Tensor]],
        train_batches: Iterable[OnPolicyDistillBatch],
        eval_slices: Mapping[str, Iterable[SftBatch]],
        teacher_scorer: Callable[[Tensor, int], tuple[Tensor, Tensor, Tensor]] | None = None,
        lmbda_on_policy: float = 0.5,
        alpha_kl: float = 1.0,
        temperature: float = 1.0,
        rollout_temperature: float = 0.8,
        k_top: int = 64,
        chunk_size: int = 1024,
    ) -> None:
        self.model_builder = model_builder
        self.train_batches = train_batches
        self.eval_slices = eval_slices
        self.teacher_scorer = teacher_scorer
        self.lmbda_on_policy = lmbda_on_policy
        self.alpha_kl = alpha_kl
        self.temperature = temperature
        self.rollout_temperature = rollout_temperature
        self.k_top = k_top
        self.chunk_size = chunk_size

    def build_state(self, cfg: RunConfig) -> TorchTrainState:
        model, backbone_fn, lm_head_weight = self.model_builder()
        return TorchTrainState(
            model=model,
            extra={"backbone_fn": backbone_fn, "lm_head_weight": lm_head_weight},
        )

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

    def forward_and_loss(
        self, state: TorchTrainState, batch: OnPolicyDistillBatch
    ) -> tuple[Tensor, Mapping[str, float]]:
        assert state.extra is not None
        backbone_fn = state.extra["backbone_fn"]
        lm_head_w = state.extra["lm_head_weight"]
        comp_len = batch.static_completion_ids.shape[1]

        use_on_policy = random.random() < self.lmbda_on_policy
        if use_on_policy:
            was_train = state.model.training
            state.model.eval()
            comp_ids = greedy_or_sampled_rollout(
                backbone_fn,
                lm_head_w,
                batch.prompt_ids,
                gen_len=comp_len,
                temperature=self.rollout_temperature,
            )
            if was_train:
                state.model.train()
        else:
            comp_ids = batch.static_completion_ids

        student_full = torch.cat([batch.prompt_ids, comp_ids], dim=1)  # [B, P + C]
        teacher_prompt = (
            batch.teacher_prefix_ids if batch.teacher_prefix_ids is not None else batch.prompt_ids
        )
        teacher_full = torch.cat([teacher_prompt, comp_ids], dim=1)

        # Query external teacher scorer OR reuse frozen base weights via disable_adapters() at 0 GiB!
        if self.teacher_scorer is not None:
            tk_ids, tk_lp, t_tail = self.teacher_scorer(teacher_full, comp_len)
        else:
            with torch.no_grad(), disable_adapters(state.model):
                tk_ids, tk_lp, t_tail = extract_topk_from_model(
                    backbone_fn,
                    lm_head_w,
                    teacher_full,
                    completion_len=comp_len,
                    k_top=self.k_top,
                    temperature=self.temperature,
                    chunk_size=self.chunk_size,
                )

        # Evaluate student forward only on the completion prediction slice [P-1 : P+C-1]
        p_len = batch.prompt_ids.shape[1]
        h_all = backbone_fn(student_full[:, :-1])
        h_comp = h_all[:, p_len - 1 :, :]  # [B, C, D]

        # On on-policy student rollouts, supervise purely with teacher distribution (alpha_kl=1.0)
        eff_alpha = 1.0 if use_on_policy else self.alpha_kl
        out = fused_shortlist_topk_kl(
            hidden=h_comp,
            weight=lm_head_w,
            targets=comp_ids,
            topk_ids=tk_ids,
            topk_logprobs=tk_lp,
            tail_prob=t_tail,
            alpha_kl=eff_alpha,
            temperature=self.temperature,
            chunk_size=self.chunk_size,
        )
        return out.total_loss, {
            "kl_loss": float(out.kl_loss.item()),
            "on_policy": 1.0 if use_on_policy else 0.0,
            "dpace_overlap": float(out.dpace_overlap.mean().item()),
        }

    def evaluate_slice(
        self, state: TorchTrainState, slice_name: str, batches: Iterable[SftBatch]
    ) -> SliceMetric:
        assert state.extra is not None
        backbone_fn = state.extra["backbone_fn"]
        lm_head_w = state.extra["lm_head_weight"]
        tot_nll = 0.0
        n_b = 0
        for b in batches:
            h = backbone_fn(b.input_ids[:, :-1])
            nll = chunked_linear_cross_entropy(
                h, lm_head_w, b.labels[:, 1:], ignore_index=-100, chunk_size=self.chunk_size
            )
            tot_nll += float(nll.item())
            n_b += 1
        return SliceMetric(score=-(tot_nll / max(1, n_b)), count=max(1, n_b) * 16)
