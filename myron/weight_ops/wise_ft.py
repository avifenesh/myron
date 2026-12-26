"""Parameter-group Layer-Wise WiSE-FT interpolation and Pareto sweep."""

from __future__ import annotations

import re
from typing import Callable, Iterable, Mapping

import torch
from torch import Tensor

from myron.contracts.val_delta import ValDeltaGate
from myron.protocol import GateDecision, SliceScores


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
        grp = group_classifier(k)
        if grp not in group_alphas:
            raise KeyError(f"No WiSE-FT alpha provided for parameter group '{grp}' (key '{k}')")
        alpha = float(group_alphas[grp])
        b_f = v_base.detach().to(device="cpu", dtype=torch.float32)
        s_f = v_soup.detach().to(device="cpu", dtype=torch.float32)
        m_f = (1.0 - alpha) * b_f + alpha * s_f
        dt = out_dtype if out_dtype is not None else v_soup.dtype
        merged[k] = m_f.to(dtype=dt)
    return merged


# lora_B in every naming Myron and PEFT use: Myron `...lora_b`, PEFT saved `...lora_B.weight` / `...lora_B.bias`
# (lora_bias) and PEFT in-memory `...lora_B.<adapter>.weight` / `.bias`.
_LORA_B_KEY = re.compile(r"(^|\.)(lora_b|lora_B(\.[^.]+)?\.(weight|bias))$")
_DORA_MAGNITUDE_KEY = re.compile(r"(^|\.)(dora_m|lora_magnitude_vector)(\.|$)")


@torch.no_grad()
def lora_wise_ft(
    lora_sd: Mapping[str, Tensor],
    group_alphas: Mapping[str, float],
    group_classifier: Callable[[str], str],
    out_dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    """Exact linear WiSE-FT in effective weight space `(1 - alpha) W_0 + alpha (W_0 + s B A) = W_0 + s (alpha B) A`.

    Scales only `lora_B` (and its `lora_bias`), keeping `lora_A` unscaled, to avoid the quadratic `alpha^2`
    attenuation of interpolating both factors toward zero. DoRA state dicts are refused: their interpolation is
    not linear in `B` and needs the base weights (`myron.hf.merge_peft_wise_ft(..., base=...)`).
    """
    dora_keys = [k for k in lora_sd if _DORA_MAGNITUDE_KEY.search(k)]
    if dora_keys:
        raise ValueError(
            f"lora_wise_ft cannot interpolate DoRA adapters (magnitude key {dora_keys[0]!r}): scaling lora_B does "
            "not give (1 - alpha) W_0 + alpha W_DoRA. Use myron.hf.merge_peft_wise_ft(..., base=<base model>)."
        )
    merged: dict[str, Tensor] = {}
    for k, v in lora_sd.items():
        if not v.is_floating_point():
            merged[k] = v.detach().cpu().clone()
            continue
        dt = out_dtype if out_dtype is not None else v.dtype
        v_f = v.detach().to(device="cpu", dtype=torch.float32)
        if _LORA_B_KEY.search(k):
            grp = group_classifier(k)
            if grp not in group_alphas:
                raise KeyError(f"No WiSE-FT alpha provided for parameter group '{grp}' (key '{k}')")
            alpha = float(group_alphas[grp])
            merged[k] = (alpha * v_f).to(dtype=dt)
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
