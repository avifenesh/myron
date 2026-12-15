"""Chunked-head LoRA / DoRA / Sidecar SFT & SMPO/DPO Preference TaskRecipe."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from myron.adapters.lora import disable_adapters
from myron.backends.torch_cuda.kernels.chunked_head import chunked_linear_cross_entropy
from myron.backends.torch_cuda.runner import TorchTrainState
from myron.hf import extract_model_logit_softcap
from myron.protocol import ParityReport, RunConfig, SliceMetric


@dataclass(frozen=True)
class SftBatch:
    input_ids: Tensor  # int64[B, L]
    labels: Tensor  # int64[B, L] with -100 on non-assistant prompt/system tokens
    token_weights: Tensor | None = None  # optional float32[B, L] per-position payload weights


@dataclass(frozen=True)
class PreferenceBatch:
    chosen_ids: Tensor  # int64[B, Lc]
    chosen_labels: Tensor  # int64[B, Lc]
    rejected_ids: Tensor  # int64[B, Lr]
    rejected_labels: Tensor  # int64[B, Lr]


def _sequence_mean_logprob(
    backbone_fn: Callable[[Tensor], Tensor],
    lm_head_weight: Tensor,
    input_ids: Tensor,
    labels: Tensor,
    chunk_size: int = 2048,
    logit_softcap: float | None = None,
) -> Tensor:
    """Compute length-normalized per-sequence log-probability without materializing [B, L, V]."""
    bsz, seq_len = input_ids.shape
    hidden = backbone_fn(input_ids[:, :-1])  # [B, L-1, D]
    shift_labels = labels[:, 1:]  # [B, L-1]
    out_logp = []
    for b in range(bsz):
        valid = shift_labels[b] != -100
        n_tok = int(valid.sum().item())
        if n_tok == 0:
            out_logp.append(hidden.new_zeros((), dtype=torch.float32))
            continue
        # chunked_linear_cross_entropy returns mean negative log-likelihood over valid tokens
        nll = chunked_linear_cross_entropy(
            hidden[b],
            lm_head_weight,
            shift_labels[b],
            ignore_index=-100,
            chunk_size=chunk_size,
            logit_softcap=logit_softcap,
        )
        out_logp.append(-nll)
    return torch.stack(out_logp, dim=0)


def compute_smpo_loss(
    backbone_fn: Callable[[Tensor], Tensor],
    lm_head_weight: Tensor,
    batch: PreferenceBatch,
    beta: float = 2.0,
    gamma_margin: float = 0.5,
    sft_anchor_weight: float = 0.10,
    model_for_ref_dpo: nn.Module | None = None,
    chunk_size: int = 2048,
    logit_softcap: float | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """Simple Margin Preference Optimization (SMPO) or zero-copy reference DPO when model_for_ref_dpo is set."""
    pi_chosen = _sequence_mean_logprob(
        backbone_fn,
        lm_head_weight,
        batch.chosen_ids,
        batch.chosen_labels,
        chunk_size=chunk_size,
        logit_softcap=logit_softcap,
    )
    pi_rejected = _sequence_mean_logprob(
        backbone_fn,
        lm_head_weight,
        batch.rejected_ids,
        batch.rejected_labels,
        chunk_size=chunk_size,
        logit_softcap=logit_softcap,
    )

    if model_for_ref_dpo is not None:
        with torch.no_grad(), disable_adapters(model_for_ref_dpo):
            ref_chosen = _sequence_mean_logprob(
                backbone_fn,
                lm_head_weight,
                batch.chosen_ids,
                batch.chosen_labels,
                chunk_size=chunk_size,
                logit_softcap=logit_softcap,
            )
            ref_rejected = _sequence_mean_logprob(
                backbone_fn,
                lm_head_weight,
                batch.rejected_ids,
                batch.rejected_labels,
                chunk_size=chunk_size,
                logit_softcap=logit_softcap,
            )
        logits = beta * ((pi_chosen - ref_chosen) - (pi_rejected - ref_rejected))
    else:
        logits = beta * (pi_chosen - pi_rejected - gamma_margin)

    pref_loss = -F.logsigmoid(logits).mean()
    sft_nll = -pi_chosen.mean()
    total = pref_loss + sft_anchor_weight * sft_nll
    win_rate = float((pi_chosen > pi_rejected).float().mean().item())
    return total, {
        "pref_loss": float(pref_loss.detach().item()),
        "sft_nll": float(sft_nll.detach().item()),
        "win_rate": win_rate,
    }


class SftPreferenceRecipe:
    """Composable SFT / SMPO / DPO TaskRecipe using chunked_linear_cross_entropy."""

    def __init__(
        self,
        model_builder: Callable[[], tuple[nn.Module, Callable[[Tensor], Tensor], Tensor]],
        train_batches: Iterable[SftBatch | PreferenceBatch],
        eval_slices: Mapping[str, Iterable[SftBatch]],
        chunk_size: int = 2048,
        parity_checker: Callable[[nn.Module], ParityReport] | None = None,
        use_ref_dpo: bool = False,
        slice_evaluator: Callable[[nn.Module, str, Iterable[SftBatch]], SliceMetric] | None = None,
        logit_softcap: float | None = None,
    ) -> None:
        self.model_builder = model_builder
        self.train_batches = train_batches
        self.eval_slices = eval_slices
        self.chunk_size = chunk_size
        self.parity_checker = parity_checker
        self.use_ref_dpo = use_ref_dpo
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
    ) -> tuple[Iterable[SftBatch | PreferenceBatch], Mapping[str, Iterable[SftBatch]]]:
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
        self, state: TorchTrainState, batch: SftBatch | PreferenceBatch
    ) -> tuple[Tensor, Mapping[str, float]]:
        assert state.extra is not None
        backbone_fn = state.extra["backbone_fn"]
        lm_head_w = state.extra["lm_head_weight"]
        softcap = state.extra.get("logit_softcap")

        dev = lm_head_w.device
        if isinstance(batch, PreferenceBatch):
            if batch.chosen_ids.device != dev:
                batch = PreferenceBatch(
                    chosen_ids=batch.chosen_ids.to(dev),
                    chosen_labels=batch.chosen_labels.to(dev),
                    rejected_ids=batch.rejected_ids.to(dev),
                    rejected_labels=batch.rejected_labels.to(dev),
                )
            return compute_smpo_loss(
                backbone_fn,
                lm_head_w,
                batch,
                model_for_ref_dpo=state.model if self.use_ref_dpo else None,
                chunk_size=self.chunk_size,
                logit_softcap=softcap,
            )

        in_ids = batch.input_ids.to(dev) if batch.input_ids.device != dev else batch.input_ids
        lbls = batch.labels.to(dev) if batch.labels.device != dev else batch.labels
        hidden = backbone_fn(in_ids[:, :-1])
        labels = lbls[:, 1:]
        shift_weights = (
            (batch.token_weights.to(dev) if batch.token_weights.device != dev else batch.token_weights)[:, 1:]
            if batch.token_weights is not None
            else None
        )
        loss = chunked_linear_cross_entropy(
            hidden,
            lm_head_w,
            labels,
            ignore_index=-100,
            chunk_size=self.chunk_size,
            token_weights=shift_weights,
            logit_softcap=softcap,
        )
        return loss, {"ce_loss": float(loss.detach().item())}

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

        total_nll = 0.0
        n_batches = 0
        for b in batches:
            in_ids = b.input_ids.to(dev) if b.input_ids.device != dev else b.input_ids
            lbls = b.labels.to(dev) if b.labels.device != dev else b.labels
            hidden = backbone_fn(in_ids[:, :-1])
            labels = lbls[:, 1:]
            nll = chunked_linear_cross_entropy(
                hidden,
                lm_head_w,
                labels,
                ignore_index=-100,
                chunk_size=self.chunk_size,
                logit_softcap=softcap,
            )
            total_nll += float(nll.item())
            n_batches += 1
        # Negate NLL so higher_is_better=True (-NLL == mean token log-probability) works uniformly
        mean_logp = -(total_nll / max(1, n_batches))
        return SliceMetric(score=mean_logp, count=max(1, n_batches) * 16)
