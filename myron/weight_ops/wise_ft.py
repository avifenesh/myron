"""Parameter-group Layer-Wise WiSE-FT interpolation and Pareto sweep."""

from __future__ import annotations

import re
import warnings
from typing import Callable, Iterable, Mapping, Sequence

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
# A tensor that is itself named like LoRA: lora_up.weight, lora.up.weight, lora.0.weight, lora_E.<adapter>,
# lora_x.default.weight. In lora_head.base.weight only a module on the path is.
_LORA_NAME = re.compile(
    r"(?:^|[._])lora[^.]*(?:\.[^.]+|\.(?:default|up|down|\d+)\.(?:weight|bias))?$", re.IGNORECASE
)
_DORA_MAGNITUDE_KEY = re.compile(r"(^|\.)(dora_m|lora_magnitude_vector)(\.|$)")


def has_dora(state_dict: Iterable[str]) -> bool:
    """Tell if any of these keys is a DoRA magnitude."""
    return any(_DORA_MAGNITUDE_KEY.search(key) for key in state_dict)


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


def _lora_pairs(state_dict: Mapping[str, Tensor]) -> dict[str, str]:
    """Map each lora_B key to its lora_A key.

    A lora_B bias, and a lora_B saved without the frozen lora_A it shares, is linear on its own and has no pair.
    """
    pairs: dict[str, str] = {}
    for key, value in state_dict.items():
        if not value.is_floating_point() or _lora_factor(key) != "B" or key.endswith(".bias"):
            continue
        at = _LORA_KEY.search(key).start("factor")
        key_a = key[:at] + ("a" if key[at] == "b" else "A") + key[at + 1 :]
        for candidate in (key_a, f"{key_a}.weight"):
            if candidate in state_dict:
                pairs[key] = candidate
                break
    return pairs


def _sum_lora(terms: Sequence[tuple[float, Tensor, Tensor]]) -> tuple[Tensor, Tensor, float]:
    """Factors (B, A) of sum_j c_j B_j A_j at the rank of the inputs, and the share of its energy they keep.

    A term with c = 0 or B = 0 adds nothing, and terms with the same A add up in B: both are exact. Any other sum can
    have a higher rank; the result is then its closest rank-r product, as in myron.hf.merge_peft_wise_ft.
    """
    from myron.hf import _thin_qr_svd_project_lora  # not at the top: myron.hf is a layer above this one

    used = [(c, b, a) for c, b, a in terms if c != 0.0 and bool(b.count_nonzero())]
    if not used:
        return torch.zeros_like(terms[0][1]), terms[0][2], 1.0
    _, b0, a0 = used[0]
    if all(torch.equal(a, a0) for _, _, a in used[1:]):
        return sum(c * b.double() for c, b, _ in used).float(), a0, 1.0
    if b0.ndim == 3 and a0.ndim == 3:  # [E, out, r] and [E, r, in]: one pair per expert
        experts = [_sum_lora([(c, b[e], a[e]) for c, b, a in used]) for e in range(b0.shape[0])]
        b, a, kept = zip(*experts)
        return torch.stack(b), torch.stack(a), min(kept)
    if b0.ndim == 3 and a0.ndim == 2:  # [C, r, out] and [r, in]: C routes share one A
        b, a, kept = _sum_lora([(c, b.mT.flatten(0, 1), a) for c, b, a in used])
        return b.unflatten(0, (b0.shape[0], b0.shape[2])).mT.contiguous(), a, kept
    if b0.ndim != 2 or a0.ndim != 2:
        raise ValueError(f"Cannot merge LoRA factors of shape {tuple(b0.shape)} and {tuple(a0.shape)}")
    return _thin_qr_svd_project_lora(used, rank_out=b0.shape[1], out_dtype=torch.float32)


def merge_lora_pairs(
    state_dicts: Sequence[Mapping[str, Tensor]], coefs: Callable[[str], Sequence[float]]
) -> dict[str, Tensor]:
    """Both fp32 factors of every LoRA pair in sum_j c_j W_j, where W_j are the effective weights of state_dicts[j].

    coefs(lora_B key) gives the c_j. The product of a mixed lora_B and a mixed lora_A is not the mix of the products.
    Warns when the sum has a higher rank than the adapters, so that its closest factors lose part of it.
    """
    merged: dict[str, Tensor] = {}
    kept, worst = 1.0, ""
    for key_b, key_a in _lora_pairs(state_dicts[0]).items():
        keys = (key_b, key_a)
        factors = [tuple(sd[k].detach().to(device="cpu", dtype=torch.float32) for k in keys) for sd in state_dicts]
        for idx, pair in enumerate(factors):
            for k, factor in zip(keys, pair):
                if not factor.isfinite().all():
                    raise ValueError(f"Cannot merge {k!r}: it has NaN or infinite values in state dict {idx}")
        merged[key_b], merged[key_a], share = _sum_lora([(c, *f) for c, f in zip(coefs(key_b), factors, strict=True)])
        if share < kept:
            kept, worst = share, key_b
    if kept < 1.0 - 1e-6:  # more than 0.1% of the norm
        warnings.warn(
            f"The merged LoRA update has a higher rank than its adapters. The closest factors keep {kept:.3%} of its "
            f"energy at worst ({worst}).",
            stacklevel=4,  # past the public function and its no_grad wrapper
        )
    return merged


def _group_alpha(key: str, group_alphas: Mapping[str, float], group_classifier: Callable[[str], str]) -> float:
    grp = group_classifier(key)
    if grp not in group_alphas:
        raise KeyError(f"No WiSE-FT alpha provided for parameter group '{grp}' (key '{key}')")
    return float(group_alphas[grp])


def with_readout_rule(state_dicts: Sequence[Mapping[str, Tensor]], kept: str) -> list[Mapping[str, Tensor]]:
    """The state dicts, each with the `first_token_of_row` of a signature readout that any of them has.

    One from before 31 December 2026 has none. False stands for the rule of that time, as when it is loaded. When they
    have both rules, a warning says that the mix gets that of the `kept` one.
    """
    rules = {key for sd in state_dicts for key in sd if key.rpartition(".")[2] == "first_token_of_row"}
    state_dicts = [{**sd, **{key: torch.tensor(False) for key in rules - sd.keys()}} for sd in state_dicts]
    if any(bool(sd[key]) != bool(state_dicts[0][key]) for sd in state_dicts for key in rules):
        warnings.warn(
            "The signature heads were trained with two rules for rows that are padded on the left, and their average has "
            f"that of {kept}",
            stacklevel=4,  # past the public function and its no_grad wrapper
        )
    return state_dicts


@torch.no_grad()
def layerwise_wise_ft(
    base_sd: Mapping[str, Tensor],
    soup_sd: Mapping[str, Tensor],
    group_alphas: Mapping[str, float],
    group_classifier: Callable[[str], str],
    out_dtype: torch.dtype | None = None,
) -> dict[str, Tensor]:
    """Compute W_merged = (1 - alpha_g) * W_base + alpha_g * W_soup in fp32.

    Full weights interpolate key by key. LoRA factors interpolate as the update B @ A they stand for, with the alpha of
    their lora_B key: exact against a base whose lora_B is zero (see merge_lora_pairs). DoRA state dicts are refused.
    """
    base_sd, soup_sd = with_readout_rule([base_sd, soup_sd], "the soup")
    if set(base_sd.keys()) != set(soup_sd.keys()):
        raise ValueError("base_sd and soup_sd keys must match for WiSE-FT")

    merged: dict[str, Tensor] = {}
    for k, v_soup in soup_sd.items():
        v_base = base_sd[k]
        if v_base.shape != v_soup.shape:
            raise ValueError(f"base_sd and soup_sd shapes must match for WiSE-FT (key '{k}')")
        if not v_soup.is_floating_point():
            merged[k] = v_soup.detach().cpu().clone()
            continue
        alpha = _group_alpha(k, group_alphas, group_classifier)
        b_f = v_base.detach().to(device="cpu", dtype=torch.float32)
        s_f = v_soup.detach().to(device="cpu", dtype=torch.float32)
        m_f = (1.0 - alpha) * b_f + alpha * s_f
        dt = out_dtype if out_dtype is not None else v_soup.dtype
        merged[k] = m_f.to(dtype=dt)

    def coefs(key_b: str) -> tuple[float, float]:
        alpha = _group_alpha(key_b, group_alphas, group_classifier)
        return 1.0 - alpha, alpha

    for k, factor in merge_lora_pairs([base_sd, soup_sd], coefs).items():
        merged[k] = factor.to(dtype=merged[k].dtype)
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
