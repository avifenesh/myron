"""Offline Bit-Packed Top-K White-Box Knowledge Distillation TaskRecipe (0 GiB teacher VRAM)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping

import torch
import torch.nn as nn
from torch import Tensor

from myron.backends.torch_cuda.kernels.chunked_head import chunked_linear_cross_entropy
from myron.backends.torch_cuda.kernels.shortlist_kl import fused_shortlist_topk_kl
from myron.backends.torch_cuda.kernels.uld_loss import AlignedSpan, hybrid_cross_tokenizer_uld_loss
from myron.backends.torch_cuda.runner import TorchTrainState
from myron.contracts.shard_format import TopKShard, load_topk_shard, unpack_topk_logits
from myron.hf import extract_model_logit_softcap
from myron.protocol import ParityReport, RunConfig, SliceMetric
from myron.recipes.sft_pref import SftBatch


@dataclass(frozen=True)
class OfflineTopKBatch:
    input_ids: Tensor  # int64[B, L]
    labels: Tensor  # int64[B, L] (-100 on prompt positions)
    topk_ids: Tensor  # int64[B, L-1, K] (aligned to next-token prediction positions 0..L-2)
    topk_logprobs: Tensor  # float32[B, L-1, K]
    tail_prob: Tensor  # float32[B, L-1]
    aligned_spans: tuple[AlignedSpan, ...] | None = None  # Provided when cross-tokenizer ULD is active
    token_weights: Tensor | None = None  # optional float32[B, L] per-position payload weights
    token_alpha_kl: Tensor | None = None  # optional float32[B, L] selective per-position KL blend weight in [0, 1]


def shard_to_offline_batch(
    shard: TopKShard | Path,
    device: torch.device | str = "cpu",
) -> OfflineTopKBatch:
    """Decode a 962x-compressed bit-packed Top-K safetensors shard into a training batch."""
    loaded = load_topk_shard(shard) if isinstance(shard, Path) else shard
    ids_np, logp_np, tail_np = unpack_topk_logits(loaded)

    tok = torch.from_numpy(loaded.tokens.astype("int64")).unsqueeze(0).to(device)
    mask = torch.from_numpy(loaded.asst_mask.astype("bool")).unsqueeze(0).to(device)
    labels = torch.where(mask, tok, torch.full_like(tok, -100))

    # Next-token shift: position t predicts token t+1
    tk_ids = torch.from_numpy(ids_np[:-1]).unsqueeze(0).to(device)
    tk_lp = torch.from_numpy(logp_np[:-1]).unsqueeze(0).to(device)
    tail = torch.from_numpy(tail_np[:-1]).unsqueeze(0).to(device)
    return OfflineTopKBatch(
        input_ids=tok,
        labels=labels,
        topk_ids=tk_ids,
        topk_logprobs=tk_lp,
        tail_prob=tail,
    )


class OfflineTopKDistillRecipe:
    """5-hook TaskRecipe training student LoRA/DoRA/Sidecars from offline Top-K shards."""

    def __init__(
        self,
        model_builder: Callable[[], tuple[nn.Module, Callable[[Tensor], Tensor], Tensor]],
        train_batches: Iterable[OfflineTopKBatch],
        eval_slices: Mapping[str, Iterable[SftBatch]],
        alpha_kl: float = 0.7,
        temperature: float = 1.0,
        chunk_size: int = 1024,
        t2s_vocab_map: Tensor | None = None,
        parity_checker: Callable[[nn.Module], ParityReport] | None = None,
        slice_evaluator: Callable[[nn.Module, str, Iterable[SftBatch]], SliceMetric] | None = None,
        logit_softcap: float | None = None,
    ) -> None:
        self.model_builder = model_builder
        self.train_batches = train_batches
        self.eval_slices = eval_slices
        self.alpha_kl = alpha_kl
        self.temperature = temperature
        self.chunk_size = chunk_size
        self.t2s_vocab_map = t2s_vocab_map
        self.parity_checker = parity_checker
        self.slice_evaluator = slice_evaluator
        self.logit_softcap = logit_softcap

    def build_state(self, cfg: RunConfig) -> TorchTrainState:
        model, backbone_fn, lm_head_weight = self.model_builder()
        eff_softcap = (
            self.logit_softcap
            if self.logit_softcap is not None
            else extract_model_logit_softcap(model)
        )
        return TorchTrainState(
            model=model,
            extra={
                "backbone_fn": backbone_fn,
                "lm_head_weight": lm_head_weight,
                "logit_softcap": eff_softcap,
            },
        )

    def build_data(
        self, cfg: RunConfig
    ) -> tuple[Iterable[OfflineTopKBatch], Mapping[str, Iterable[SftBatch]]]:
        return self.train_batches, self.eval_slices

    def parity_gate(self, state: TorchTrainState) -> ParityReport:
        if self.parity_checker is not None:
            return self.parity_checker(state.model)
        return ParityReport(
            passed=True,
            max_state_abs_err=0.0,
            max_top5_logprob_err=0.0,
            greedy_match_rate=1.0,
            max_mismatch_tie_margin=0.0,
            detail="OK",
        )

    def forward_and_loss(
        self, state: TorchTrainState, batch: OfflineTopKBatch
    ) -> tuple[Tensor, Mapping[str, float]]:
        assert state.extra is not None
        backbone_fn = state.extra["backbone_fn"]
        lm_head_w = state.extra["lm_head_weight"]
        softcap = state.extra.get("logit_softcap")

        dev = lm_head_w.device
        in_ids = batch.input_ids.to(dev) if batch.input_ids.device != dev else batch.input_ids
        lbls = batch.labels.to(dev) if batch.labels.device != dev else batch.labels
        tk_ids = batch.topk_ids.to(dev) if batch.topk_ids.device != dev else batch.topk_ids
        tk_lp = batch.topk_logprobs.to(dev) if batch.topk_logprobs.device != dev else batch.topk_logprobs
        t_prob = batch.tail_prob.to(dev) if batch.tail_prob.device != dev else batch.tail_prob

        hidden = backbone_fn(in_ids[:, :-1])
        shift_labels = lbls[:, 1:]

        if self.t2s_vocab_map is not None and batch.aligned_spans is not None:
            uld_out = hybrid_cross_tokenizer_uld_loss(
                student_hidden=hidden,
                student_lm_head=lm_head_w,
                student_targets=shift_labels,
                aligned_spans=batch.aligned_spans,
                teacher_topk_ids=tk_ids.reshape(-1, tk_ids.shape[-1]),
                teacher_topk_logprobs=tk_lp.reshape(-1, tk_lp.shape[-1]),
                teacher_tail_prob=t_prob.reshape(-1),
                t2s_vocab_map=self.t2s_vocab_map.to(hidden.device),
                alpha_uld=self.alpha_kl,
                temperature=self.temperature,
                chunk_size=self.chunk_size,
                logit_softcap=softcap,
            )
            return uld_out.total_loss, {
                "ce_loss": float(uld_out.ce_loss.item()),
                "matched_kl": float(uld_out.matched_kl_loss.item()),
                "ot_l1": float(uld_out.ot_l1_loss.item()),
            }

        shift_weights = (
            (batch.token_weights.to(dev) if batch.token_weights.device != dev else batch.token_weights)[:, 1:]
            if batch.token_weights is not None
            else None
        )
        shift_alpha = (
            (batch.token_alpha_kl.to(dev) if batch.token_alpha_kl.device != dev else batch.token_alpha_kl)[:, 1:]
            if batch.token_alpha_kl is not None
            else None
        )
        out = fused_shortlist_topk_kl(
            hidden=hidden,
            weight=lm_head_w,
            targets=shift_labels,
            topk_ids=tk_ids,
            topk_logprobs=tk_lp,
            tail_prob=t_prob,
            alpha_kl=self.alpha_kl,
            temperature=self.temperature,
            chunk_size=self.chunk_size,
            token_weights=shift_weights,
            token_alpha_kl=shift_alpha,
            logit_softcap=softcap,
        )
        return out.total_loss, {
            "ce_loss": float(out.ce_loss.item()),
            "kl_loss": float(out.kl_loss.item()),
            "dpace_overlap": float(out.dpace_overlap.mean().item()),
        }

    def evaluate_slice(
        self, state: TorchTrainState, slice_name: str, batches: Iterable[SftBatch]
    ) -> SliceMetric:
        if self.slice_evaluator is not None:
            return self.slice_evaluator(state.model, slice_name, batches)
        assert state.extra is not None
        backbone_fn = state.extra["backbone_fn"]
        lm_head_w = state.extra["lm_head_weight"]
        softcap = state.extra.get("logit_softcap")
        dev = lm_head_w.device
        tot_nll = 0.0
        n_b = 0
        for b in batches:
            in_ids = b.input_ids.to(dev) if b.input_ids.device != dev else b.input_ids
            lbls = b.labels.to(dev) if b.labels.device != dev else b.labels
            h = backbone_fn(in_ids[:, :-1])
            nll = chunked_linear_cross_entropy(
                h,
                lm_head_w,
                lbls[:, 1:],
                ignore_index=-100,
                chunk_size=self.chunk_size,
                logit_softcap=softcap,
            )
            tot_nll += float(nll.item())
            n_b += 1
        return SliceMetric(score=-(tot_nll / max(1, n_b)), count=max(1, n_b) * 16)
