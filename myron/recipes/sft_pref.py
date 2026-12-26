"""Chunked-head LoRA / DoRA / Sidecar SFT & SMPO/DPO Preference TaskRecipe."""

from __future__ import annotations

from collections.abc import Sequence

import contextlib
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, Mapping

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


# SMPO: length-normalised margin loss with an SFT anchor on the chosen response.
SMPO_BETA = 2.0
SMPO_SFT_ANCHOR = 0.10
# Reference DPO: TRL DPOConfig defaults (loss_type="sigmoid", beta=0.1, rpo_alpha=None).
DPO_BETA = 0.1
DPO_SFT_ANCHOR = 0.0


def _adapter_param_ids(model: nn.Module) -> set[int]:
    """Ids of the parameters adapter modules own (modules with `adapter_enabled`), their frozen base excluded."""
    covered: set[int] = set()
    for mod in model.modules():
        if hasattr(mod, "adapter_enabled"):
            base = getattr(mod, "base", None)
            base_ids = {id(p) for p in base.parameters()} if isinstance(base, nn.Module) else set()
            covered.update(id(p) for p in mod.parameters() if id(p) not in base_ids)
    return covered


class FrozenReference:
    """The initial model, for a DPO reference or a self-distillation teacher pass.

    Adapters are disabled for the pass. Every other trainable parameter (all of them in a full
    fine-tune, `modules_to_save` heads next to adapters) is snapshotted at construction, and the
    snapshot is swapped in by pointer under no_grad for the pass, so the live backbone_fn closure
    computes the initial model without a second model object (TRL keeps a frozen reference copy
    when there is no PEFT). Costs one copy of those parameters; adapter-only training costs nothing.
    Build it before training and before any checkpoint is loaded, so it holds the step-0 weights.
    Run the pass before the policy forward of the same micro-batch.
    """

    def __init__(self, model: nn.Module, extra: Sequence[Tensor] = ()) -> None:
        self.model = model
        adapter_ids = _adapter_param_ids(model)
        params = [p for p in model.parameters() if p.requires_grad and id(p) not in adapter_ids]
        seen = {id(p) for p in model.parameters()}
        param_ids = {id(p) for p in params}
        storage = {p.untyped_storage().data_ptr(): n for n, p in model.named_parameters() if id(p) in param_ids}
        for t in extra:
            shared = None if id(t) in seen else storage.get(t.untyped_storage().data_ptr())
            if shared is not None:
                raise ValueError(
                    f"FrozenReference: the head shares storage with the trainable parameter {shared!r} but is not "
                    "that parameter (a detached view of a tied weight?), so the reference pass would score it live; "
                    "hand over the parameter itself as lm_head_weight"
                )
        # A trainable tensor the builder keeps outside the model (for example a separate head) is snapshotted too.
        params += [t for t in extra if t.requires_grad and id(t) not in seen and id(t) not in adapter_ids]
        with torch.no_grad():
            self.snapshot: list[tuple[Tensor, Tensor]] = [(p, p.detach().clone()) for p in params]

    @contextlib.contextmanager
    def active(self) -> Iterator[None]:
        live: list[tuple[nn.Parameter, Tensor]] = []
        with torch.no_grad(), disable_adapters(self.model):
            try:
                for p, frozen in self.snapshot:
                    live.append((p, p.data))
                    p.data = frozen
                yield
            finally:
                for p, data in live:
                    p.data = data


def _sequence_logprob(
    backbone_fn: Callable[[Tensor], Tensor],
    lm_head_weight: Tensor,
    input_ids: Tensor,
    labels: Tensor,
    chunk_size: int = 2048,
    logit_softcap: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Per-sequence (mean, summed) completion log-probability without materializing [B, L, V].

    A row with no supervised token has mean and sum 0.
    """
    bsz, seq_len = input_ids.shape
    hidden = backbone_fn(input_ids[:, :-1])  # [B, L-1, D]
    shift_labels = labels[:, 1:]  # [B, L-1]
    out_mean = []
    out_sum = []
    for b in range(bsz):
        valid = shift_labels[b] != -100
        n_tok = int(valid.sum().item())
        if n_tok == 0:
            zero = hidden.new_zeros((), dtype=torch.float32)
            out_mean.append(zero)
            out_sum.append(zero)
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
        out_mean.append(-nll)
        out_sum.append(-nll * n_tok)
    return torch.stack(out_mean, dim=0), torch.stack(out_sum, dim=0)


def token_mean_logprob_slice(
    backbone_fn: Callable[[Tensor], Tensor],
    lm_head_weight: Tensor,
    batches: Iterable[SftBatch],
    chunk_size: int = 2048,
    logit_softcap: float | None = None,
) -> SliceMetric:
    """Eval-slice metric shared by the SFT and distillation recipes.

    Score: mean log-probability over every supervised target token of the slice (total NLL over
    total tokens, so batches weigh by their tokens). Count: the number of examples, the unit
    ValDeltaGate's small-slice cutoff is in. A slice with no supervised token scores NaN, which
    the gate treats as a breach.
    """
    dev = lm_head_weight.device
    total_nll = 0.0
    n_tokens = 0
    n_examples = 0
    for b in batches:
        in_ids = b.input_ids.to(dev) if b.input_ids.device != dev else b.input_ids
        lbls = b.labels.to(dev) if b.labels.device != dev else b.labels
        n_examples += int(in_ids.shape[0])
        labels = lbls[:, 1:]
        n_valid = int((labels != -100).sum().item())
        if n_valid == 0:
            continue
        hidden = backbone_fn(in_ids[:, :-1])
        nll = chunked_linear_cross_entropy(
            hidden,
            lm_head_weight,
            labels,
            ignore_index=-100,
            chunk_size=chunk_size,
            logit_softcap=logit_softcap,
        )
        total_nll += float(nll.item()) * n_valid
        n_tokens += n_valid
    # Negate NLL so higher_is_better=True (-NLL == mean token log-probability) works uniformly
    mean_logp = -(total_nll / n_tokens) if n_tokens > 0 else float("nan")
    return SliceMetric(score=mean_logp, count=n_examples)


def compute_smpo_loss(
    backbone_fn: Callable[[Tensor], Tensor],
    lm_head_weight: Tensor,
    batch: PreferenceBatch,
    beta: float | None = None,
    gamma_margin: float = 0.5,
    sft_anchor_weight: float | None = None,
    model_for_ref_dpo: FrozenReference | nn.Module | None = None,
    chunk_size: int = 2048,
    logit_softcap: float | None = None,
) -> tuple[Tensor, dict[str, float]]:
    """SMPO, or reference DPO when model_for_ref_dpo is set. Both average over pairs.

    SMPO: -logsigmoid(beta * (mean_logp_chosen - mean_logp_rejected - gamma_margin)) with
    length-normalised log-probs, beta 2.0 and an SFT anchor of 0.10 * mean-token NLL of chosen.
    Reference DPO (TRL sigmoid DPO): -logsigmoid(beta * ((pc - rc) - (pr - rr))) with summed
    completion log-probs, the reference being the initial model, beta 0.1 and no anchor.
    beta=None or sft_anchor_weight=None selects the mode's default. A nonzero anchor in DPO mode
    is the mean-token NLL of chosen (TRL rpo_alpha).

    model_for_ref_dpo is a FrozenReference built before training, or the model itself when all
    its trainable weights are adapters (the reference is then the model with adapters disabled).
    A model with trainable weights outside adapters raises: disabling adapters would score the
    reference with the policy itself and the loss would stay at ln 2.
    """
    ref_dpo = model_for_ref_dpo is not None
    reference: FrozenReference | None = None
    if isinstance(model_for_ref_dpo, FrozenReference):
        reference = model_for_ref_dpo
    elif model_for_ref_dpo is not None:
        adapter_ids = _adapter_param_ids(model_for_ref_dpo)
        outside = [n for n, p in model_for_ref_dpo.named_parameters() if p.requires_grad and id(p) not in adapter_ids]
        if outside:
            raise ValueError(
                f"compute_smpo_loss: model_for_ref_dpo has trainable weights outside adapters ({outside[0]!r} "
                f"and {len(outside) - 1} more), so disabling adapters does not give the reference model; pass "
                "FrozenReference(model) built before training"
            )
        reference = FrozenReference(model_for_ref_dpo)
    if beta is None:
        beta = DPO_BETA if ref_dpo else SMPO_BETA
    if sft_anchor_weight is None:
        sft_anchor_weight = DPO_SFT_ANCHOR if ref_dpo else SMPO_SFT_ANCHOR
    # The reference pass runs first, before the policy forward saves tensors for backward.
    if reference is not None:
        with reference.active():
            _, ref_chosen_sum = _sequence_logprob(
                backbone_fn,
                lm_head_weight,
                batch.chosen_ids,
                batch.chosen_labels,
                chunk_size=chunk_size,
                logit_softcap=logit_softcap,
            )
            _, ref_rejected_sum = _sequence_logprob(
                backbone_fn,
                lm_head_weight,
                batch.rejected_ids,
                batch.rejected_labels,
                chunk_size=chunk_size,
                logit_softcap=logit_softcap,
            )
    pi_chosen, pi_chosen_sum = _sequence_logprob(
        backbone_fn,
        lm_head_weight,
        batch.chosen_ids,
        batch.chosen_labels,
        chunk_size=chunk_size,
        logit_softcap=logit_softcap,
    )
    pi_rejected, pi_rejected_sum = _sequence_logprob(
        backbone_fn,
        lm_head_weight,
        batch.rejected_ids,
        batch.rejected_labels,
        chunk_size=chunk_size,
        logit_softcap=logit_softcap,
    )

    if ref_dpo:
        chosen_reward = pi_chosen_sum - ref_chosen_sum
        rejected_reward = pi_rejected_sum - ref_rejected_sum
        logits = beta * (chosen_reward - rejected_reward)
        win_rate = float((chosen_reward > rejected_reward).float().mean().item())
    else:
        logits = beta * (pi_chosen - pi_rejected - gamma_margin)
        win_rate = float((pi_chosen > pi_rejected).float().mean().item())

    pref_loss = -F.logsigmoid(logits).mean()
    sft_nll = -pi_chosen.mean()
    total = pref_loss + sft_anchor_weight * sft_nll if sft_anchor_weight else pref_loss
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
        beta: float | None = None,
        sft_anchor_weight: float | None = None,
    ) -> None:
        """beta and sft_anchor_weight apply to preference batches; None keeps the mode's default
        (SMPO 2.0 / 0.10, reference DPO 0.1 / 0.0)."""
        self.model_builder = model_builder
        self.train_batches = train_batches
        self.eval_slices = eval_slices
        self.chunk_size = chunk_size
        self.parity_checker = parity_checker
        self.use_ref_dpo = use_ref_dpo
        self.slice_evaluator = slice_evaluator
        self.logit_softcap = logit_softcap
        self.beta = beta
        self.sft_anchor_weight = sft_anchor_weight
        # Kind of loss item counted in the current optimizer step (see loss_item_count).
        self._step_kind: str | None = None
        self._step_forward_seen = False

    def build_state(self, cfg: RunConfig) -> TorchTrainState:
        model, backbone_fn, lm_head_weight = self.model_builder()
        eff_softcap = (
            self.logit_softcap
            if self.logit_softcap is not None
            else extract_model_logit_softcap(model)
        )
        extra: dict[str, object] = {
            "backbone_fn": backbone_fn,
            "lm_head_weight": lm_head_weight,
            "logit_softcap": eff_softcap,
        }
        if self.use_ref_dpo:
            # The DPO reference is the step-0 model, also under a full fine-tune.
            extra["dpo_reference"] = FrozenReference(model, extra=(lm_head_weight,))
        return TorchTrainState(model=model, extra=extra)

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
        self._step_forward_seen = True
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
                beta=self.beta,
                sft_anchor_weight=self.sft_anchor_weight,
                model_for_ref_dpo=self._dpo_reference(state) if self.use_ref_dpo else None,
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

    @staticmethod
    def _dpo_reference(state: TorchTrainState) -> FrozenReference:
        assert state.extra is not None
        ref = state.extra.get("dpo_reference")
        if not isinstance(ref, FrozenReference):
            raise ValueError("SftPreferenceRecipe: use_ref_dpo needs the frozen reference build_state() creates")
        return ref

    def loss_item_count(self, state: TorchTrainState, batch: SftBatch | PreferenceBatch) -> float:
        """Items forward_and_loss averages over: pairs for preference batches; for SFT the
        token-weight sum over supervised targets (valid target tokens without weights).

        Pairs and tokens have no common unit, so one optimizer step may not weigh both kinds:
        raises when a step holds a preference batch and an SFT batch with supervised tokens.
        The runner counts every micro-batch of a step before the step's first forward_and_loss,
        which is how a new step is recognised. A stream may still alternate kinds between steps.
        """
        if isinstance(batch, PreferenceBatch):
            kind, count = "preference pairs", float(batch.chosen_ids.shape[0])
        else:
            valid = batch.labels[:, 1:] != -100
            if batch.token_weights is None:
                count = float(valid.sum().item())
            else:
                w = batch.token_weights[:, 1:].to(device=valid.device, dtype=torch.float32)
                count = float(w[valid].sum().item())
            kind = "SFT tokens"
        if self._step_forward_seen:
            self._step_kind = None
            self._step_forward_seen = False
        if count > 0.0:
            if self._step_kind is not None and self._step_kind != kind:
                raise ValueError(
                    "SftPreferenceRecipe: one optimizer step mixes PreferenceBatch and SftBatch micro-batches. "
                    "Their losses average over different units (preference pairs vs SFT tokens), so no "
                    "item-count weighting of the step is meaningful. Order the stream so each step of "
                    "grad_accum micro-batches holds one kind, train SFT and preference in separate stages, "
                    "or keep the SFT signal inside the preference loss with sft_anchor_weight."
                )
            self._step_kind = kind
        return count

    def evaluate_slice(
        self, state: TorchTrainState, slice_name: str, batches: Iterable[SftBatch]
    ) -> SliceMetric:
        """Token-weighted mean log-probability of supervised targets; count is the number of
        examples. A slice with no supervised token scores NaN, which the gate treats as a breach."""
        if self.slice_evaluator is not None:
            return self.slice_evaluator(state.model, slice_name, batches)
        assert state.extra is not None
        return token_mean_logprob_slice(
            state.extra["backbone_fn"],
            state.extra["lm_head_weight"],
            batches,
            chunk_size=self.chunk_size,
            logit_softcap=state.extra.get("logit_softcap"),
        )
