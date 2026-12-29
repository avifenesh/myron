"""Parameter-group Layer-Wise WiSE-FT interpolation and Pareto sweep."""

from __future__ import annotations

import re
from typing import Callable, Iterable, Mapping

import torch
from torch import Tensor

from myron.contracts.val_delta import ValDeltaGate
from myron.protocol import GateDecision, SliceScores

# The two factors of a LoRA update s * B @ A, in every naming Myron and PEFT use:
#   lora_a, lora_b                             LoRALinear; RoutedLoRALinear has its A under lora_a.weight
#   gate_up_lora_b, down_lora_b                MoeExpertsLoRA banks, one pair per expert
#   lora_A, lora_B                             healed_drafter.Quant4BitLinear
#   lora_B.weight, lora_B.<adapter>.weight     PEFT, saved and in memory, with a .bias under lora_bias
#   lora_embedding_B, lora_embedding_B.<adapter>
_LORA_KEY = re.compile(r"(?:^|\.)(?:\w+_)?lora_(?:embedding_)?(?P<factor>[abAB])(?:\.[^.]+)?(?:\.(?:weight|bias))?$")
_LORA_NAME = re.compile(r"(?:^|[._])lora", re.IGNORECASE)
_DORA_MAGNITUDE_KEY = re.compile(r"(^|\.)(dora_m|lora_magnitude_vector)(\.|$)")


def _lora_factor(key: str) -> str | None:
    """Return "A" or "B" for a LoRA factor and None for any other tensor. Refuse adapters with no exact merge here."""
    if _DORA_MAGNITUDE_KEY.search(key):
        raise ValueError(
            f"Cannot merge DoRA adapters (magnitude key {key!r}): W_DoRA is not linear in its tensors, so no mix of "
            "them gives (1 - alpha) W_0 + alpha W_DoRA. Use myron.hf.merge_peft_wise_ft(..., base=<base model>)."
        )
    match = _LORA_KEY.search(key)
    if match is not None:
        return match["factor"].upper()
    if _LORA_NAME.search(key):
        raise ValueError(f"Cannot merge {key!r}: it is named like a LoRA tensor but is no known lora_A or lora_B")
    return None


def _group_alpha(key: str, group_alphas: Mapping[str, float], group_classifier: Callable[[str], str]) -> float:
    grp = group_classifier(key)
    if grp not in group_alphas:
        raise KeyError(f"No WiSE-FT alpha provided for parameter group '{grp}' (key '{key}')")
    return float(group_alphas[grp])


@torch.no_grad()
def layerwise_wise_ft(
    base_sd: Mapping[str, Tensor],
    soup_sd: Mapping[str, Tensor],
    group_alphas: Mapping[str, float],
    group_classifier: Callable[[str], str],
    out_dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    """Compute theta_merged[k] = (1 - alpha_g) * theta_base[k] + alpha_g * theta_soup[k] in fp32."""
    if set(base_sd.keys()) != set(soup_sd.keys()):
        raise ValueError("base_sd and soup_sd keys must match for WiSE-FT")

    merged: dict[str, Tensor] = {}
    for k, v_soup in soup_sd.items():
        v_base = base_sd[k]
        if not v_soup.is_floating_point():
            merged[k] = v_soup.detach().cpu().clone()
            continue
        alpha = _group_alpha(k, group_alphas, group_classifier)
        b_f = v_base.detach().to(device="cpu", dtype=torch.float32)
        s_f = v_soup.detach().to(device="cpu", dtype=torch.float32)
        m_f = (1.0 - alpha) * b_f + alpha * s_f
        dt = out_dtype if out_dtype is not None else v_soup.dtype
        merged[k] = m_f.to(dtype=dt)
    return merged


@torch.no_grad()
def lora_wise_ft(
    lora_sd: Mapping[str, Tensor],
    group_alphas: Mapping[str, float],
    group_classifier: Callable[[str], str],
    out_dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    """Exact linear WiSE-FT in effective weight space `(1 - alpha) W_0 + alpha (W_0 + s B A) = W_0 + s (alpha B) A`.

    Scales only `lora_B` (and its `lora_bias`), keeping `lora_A` unscaled, to avoid the quadratic `alpha^2`
    attenuation of interpolating both factors toward zero. Full tensors pass through: they need the base to interpolate
    with (`layerwise_wise_ft`). LoRA tensors of an unknown name are refused, and so are DoRA state dicts: their
    interpolation is not linear in `B` and needs the base weights (`myron.hf.merge_peft_wise_ft(..., base=...)`).
    """
    merged: dict[str, Tensor] = {}
    for k, v in lora_sd.items():
        if not v.is_floating_point():
            merged[k] = v.detach().cpu().clone()
            continue
        dt = out_dtype if out_dtype is not None else v.dtype
        v_f = v.detach().to(device="cpu", dtype=torch.float32)
        if _lora_factor(k) == "B":
            merged[k] = (_group_alpha(k, group_alphas, group_classifier) * v_f).to(dtype=dt)
        else:
            merged[k] = v_f.to(dtype=dt)
    return merged


def sweep_layerwise_wise_ft(
    base_sd: Mapping[str, Tensor],
    soup_sd: Mapping[str, Tensor],
    candidate_grids: Iterable[Mapping[str, float]],
    group_classifier: Callable[[str], str],
    evaluator: Callable[[dict[str, Tensor]], SliceScores],
    gate: ValDeltaGate,
    out_dtype: torch.dtype | None = None,
) -> tuple[Mapping[str, float] | None, dict[str, Tensor] | None, list[tuple[Mapping[str, float], GateDecision]]]:
    """Evaluate a grid of decoupled group alphas and select the non-regressing Pareto winner."""
    history: list[tuple[Mapping[str, float], GateDecision]] = []
    winner_alphas: Mapping[str, float] | None = None
    winner_sd: dict[str, Tensor] | None = None

    for alphas in candidate_grids:
        cand_sd = layerwise_wise_ft(base_sd, soup_sd, alphas, group_classifier, out_dtype=out_dtype)
        scores = evaluator(cand_sd)
        decision = gate.evaluate(scores)
        history.append((dict(alphas), decision))
        if decision.promote_best:
            winner_alphas = dict(alphas)
            winner_sd = cand_sd

    return winner_alphas, winner_sd, history
