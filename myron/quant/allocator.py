from __future__ import annotations

from bisect import bisect_left
import json
from functools import lru_cache
from heapq import heappop, heappush
from math import fsum, isfinite
import os
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .contracts import CandidateRecipe, DoorSpec, ExpertLayerStats, ModelSpec, pair_bpw

KCHAR = {1.0: "1", 1.5: "a", 2.0: "2", 2.5: "b", 3.0: "3", 3.5: "c", 4.0: "4", 5.0: "5", 6.0: "6", 7.0: "7", 8.0: "8"}
MAX_K_GROUPS = 8

DEFAULT_2D_EPS_STOCK: Dict[Tuple[float, float], float] = {
    (2.0, 2.0): 0.02600,
    (2.0, 3.0): 0.01672,
    (2.0, 4.0): 0.01360,
    (3.0, 2.0): 0.02240,
    (3.0, 3.0): 0.00420,
    (3.0, 4.0): 0.00240,
    (3.5, 3.5): 0.00160,
    (3.5, 4.0): 0.00122,
    (3.5, 5.0): 0.000610,
    (4.0, 3.0): 0.00375,
    (4.0, 4.0): 0.00058,
    (4.0, 5.0): 0.00036,
    (5.0, 5.0): 0.000160,
    (5.0, 6.0): 0.000092,
    (6.0, 6.0): 0.000039,
    (6.0, 7.0): 0.000023,
    (7.0, 7.0): 0.000011,
    (7.0, 8.0): 0.0000063,
    (8.0, 8.0): 0.0000030,
}

DEFAULT_2D_EPS_SAUCE: Dict[Tuple[float, float], float] = {
    (2.0, 2.0): 0.02371,
    (2.0, 3.0): 0.01367,
    (2.0, 4.0): 0.01224,
    (3.0, 3.0): 0.00370,
    (3.0, 4.0): 0.00203,
    (3.5, 3.5): 0.00142,
    (3.5, 4.0): 0.00106,
    (3.5, 5.0): 0.000505,
    (4.0, 4.0): 0.000529,
    (4.0, 5.0): 0.000319,
    (5.0, 5.0): 0.0001453,
    (5.0, 6.0): 0.0000831,
    (5.0, 7.0): 0.0000682,
    (6.0, 6.0): 0.0000355,
    (6.0, 7.0): 0.0000207,
    (6.0, 8.0): 0.0000166,
    (7.0, 7.0): 0.0000097,
    (7.0, 8.0): 0.0000056,
    (8.0, 8.0): 0.0000027,
}

# Empirically measured held-out SwiGLU relative MSE on Qwen4-35B-A3B Layer 12 (hidden=2048, interm=512, mul1):
# Confirms (3.5, 5.0) [0.007395] strictly beats (4.0, 4.0) [0.007881] at identical 4.000 bpw (-6.17% MSE),
# and (3.5, 3.5) [0.015469] lies strictly above the lower convex hull between (3.0, 4.0) and (3.5, 4.0).
QWEN4_L12_EMPIRICAL_REL_MSE_SAUCE: Dict[Tuple[float, float], float] = {
    (3.0, 3.0): 0.030289,
    (3.0, 4.0): 0.016786,
    (3.5, 3.5): 0.015469,
    (3.5, 4.0): 0.010887,
    (3.5, 5.0): 0.007395,
    (4.0, 4.0): 0.007881,
    (4.0, 5.0): 0.004395,
    (4.0, 6.0): 0.003773,
    (5.0, 5.0): 0.002222,
    (5.0, 6.0): 0.001270,
    (5.0, 7.0): 0.001043,
    (6.0, 6.0): 0.000543,
    (6.0, 7.0): 0.000316,
    (6.0, 8.0): 0.000254,
    (7.0, 7.0): 0.000149,
    (7.0, 8.0): 0.0000864,
    (8.0, 8.0): 0.0000408,
}


def _unique(items):
    out = {}
    for key, value in items:
        if key in out:
            raise ValueError(f"duplicate calibration key: {key}")
        out[key] = value
    return out


def _read_mapping(path, field=None):
    with open(path) as f:
        data = json.load(f, object_pairs_hook=_unique)
    if isinstance(data, dict) and field in data:
        data = data[field]
    if not isinstance(data, dict) or not data:
        raise ValueError(f"expected nonempty calibration object: {path}")
    return data


def _nonnegative(value):
    if isinstance(value, bool) or not isfinite(float(value)) or float(value) < 0:
        raise ValueError(f"expected a finite nonnegative calibration value: {value}")
    return float(value)


def parse_eps(text):
    def rows():
        for item in text.split(","):
            rate, value = item.split(":")
            k = float(rate)
            k_to_char(k)
            yield k, _nonnegative(value)
    return _unique(rows())


def _proxy_scale(
    raw_eps_2d: Dict[Tuple[float, float], float],
    default: Dict[Tuple[float, float], float],
) -> Optional[float]:
    """Factor from a measured table's unit to the KL-proxy unit of `default`, or None if it is unknown.

    It is read at one rate pair that both tables hold: 4/4, else 3/3, else 2/2, else another diagonal,
    else an asymmetric pair, nearest to 4 bpw first.
    """
    measured = {p: float(v) for p, v in raw_eps_2d.items() if v > 1e-12}
    if not measured:
        return 1.0

    def order(pair):
        return pair[0] != pair[1], pair not in ((4, 4), (3, 3), (2, 2)), abs(pair_bpw(*pair) - 4), pair

    anchor = min(measured.keys() & default.keys(), key=order, default=None)
    if anchor is None:
        return None
    # Only rescale if raw values are unnormalized relative MSE (differing by >2.5x from proxy scale)
    ratio = default[anchor] / measured[anchor]
    return ratio if ratio < 0.4 or ratio > 2.5 else 1.0


def _require_proxy_scale(raw_eps_2d, default):
    if _proxy_scale(raw_eps_2d, default) is None:
        raise ValueError("no measured rate pair has a default distortion that sets the scale of the 2D table; "
                         "measure 4/4 as well")


def normalize_empirical_eps_2d(
    raw_eps_2d: Dict[Tuple[float, float], float],
    sauce: bool = True,
) -> Dict[Tuple[float, float], float]:
    """Merge an empirical held-out relative-MSE table (from `probe-2d`) into the default table.

    One factor converts every measured value to the canonical KL-proxy scale, so measured marginal slopes
    and convex-hull dominance are preserved. If the scale is unknown, the measured values are returned
    alone, unscaled: they cannot be compared with a default.
    """
    base = dict(DEFAULT_2D_EPS_SAUCE if sauce else DEFAULT_2D_EPS_STOCK)
    if not raw_eps_2d:
        return base
    scale = _proxy_scale(raw_eps_2d, base)
    if scale is None:
        base, scale = {}, 1.0
    for k_pair, val in raw_eps_2d.items():
        base[(float(k_pair[0]), float(k_pair[1]))] = float(val) * scale
    return base


def load_eps_2d_json(path: str) -> Dict[Tuple[float, float], float]:
    """Parse an empirical 2D distortion JSON file (`{"3.5/5.0": 0.007395, ...}` or `{"eps_2d": {...}}`)."""
    def rows():
        for key, value in _read_mapping(path, "eps_2d").items():
            a, b = map(float, key.replace(",", "/").split("/"))
            k_to_char(a)
            k_to_char(b)
            yield (a, b), _nonnegative(value)
    table = _unique(rows())
    for default in (DEFAULT_2D_EPS_SAUCE, DEFAULT_2D_EPS_STOCK):
        _require_proxy_scale(table, default)
    return table


def k_to_char(k: float) -> str:
    if isinstance(k, (int, float)) and not isinstance(k, bool) and k in KCHAR:
        return KCHAR[k]
    raise ValueError(f"Unsupported EXL3 bitrate for compact plan encoding: {k}")


def lower_convex_hull_2d(
    pairs: Sequence[Tuple[float, float]],
    eps_2d: Dict[Tuple[float, float], float],
) -> List[Tuple[float, float]]:
    """Lower envelope for a fractional mixture of gate/up and down rates.

    A point above this hull can still win when layers are indivisible.
    """
    pts = []
    for p in pairs:
        b = pair_bpw(*p)
        e = eps_2d[p]
        pts.append((b, e, p))
    pts.sort()

    mono = []
    best_e = float("inf")
    for b, e, p in pts:
        if mono and b == mono[-1][0]:
            continue
        if e < best_e:
            mono.append((b, e, p))
            best_e = e

    hull: List[Tuple[float, float, Tuple[float, float]]] = []
    for b, e, p in mono:
        while len(hull) >= 2:
            b1, e1, _ = hull[-2]
            b2, e2, _ = hull[-1]
            if (e1 - e2) * (b - b2) <= (e2 - e) * (b2 - b1):
                hull.pop()
            else:
                break
        hull.append((b, e, p))
    return [p for _, _, p in hull]


def default_v41_alpha(num_layers: int = 40) -> Dict[int, float]:
    """Empirically measured L0->L39 output-KL sensitivity decay prior (4.71 at L0 -> 0.019 at L39)."""
    if num_layers == 1:
        return {0: 1.0}
    decay = (0.019 / 4.71) ** (1.0 / float(num_layers - 1))
    return {l: 4.71 * (decay ** l) for l in range(num_layers)}


def load_alpha_json(path: str) -> Dict[int, float]:
    return _unique((int(k), _nonnegative(v)) for k, v in _read_mapping(path, "alpha").items())


def load_real_pass0_stats(
    stats_dir: str,
    num_layers: int = 40,
    *,
    layer_ids: Sequence[int] | None = None,
) -> dict[int, ExpertLayerStats]:
    """Load real pass-0 layer_XX.json statistics (including agentic/code/decision domain shares if present).

    All layers must come from one run: files without an input digest (older ones) are compared by token count alone.
    """
    target_layers = tuple(layer_ids) if layer_ids is not None else tuple(range(num_layers))
    out: Dict[int, ExpertLayerStats] = {}
    runs: Dict[Tuple[Optional[str], int], List[int]] = {}
    for l in target_layers:
        p = os.path.join(stats_dir, f"layer_{l:02d}.json")
        d = _read_mapping(p)
        if "layer" in d and d["layer"] != l:
            raise ValueError(f"statistics for the wrong layer: {p}")
        E = len(d["count"])

        def vector(values, size=E, path=p):
            if not isinstance(values, list) or len(values) != size:
                raise ValueError(f"expected {size} expert measurements in {path}")
            return [_nonnegative(x) for x in values]

        tokens = _nonnegative(d["tokens"])
        counts = vector(d["count"])
        if not tokens.is_integer() or not all(x.is_integer() for x in counts):
            raise ValueError(f"non-integral observations in {p}")
        domains = d.get("domains", {})
        if not isinstance(domains, dict) or not all(isinstance(v, dict) for v in domains.values()):
            raise ValueError(f"invalid domain mapping in {p}")
        if "decision_tshare" in d:
            dshare = vector(d["decision_tshare"])
        elif "agentic" in domains or "code" in domains:
            ag, cd, ins = (vector(domains.get(k, {}).get("tshare", [0.0] * E))
                           for k in ("agentic", "code", "instruct"))
            dshare = [2.0 * ag[i] + 0.6 * cd[i] + 0.6 * ins[i] for i in range(E)]
        else:
            dshare = vector(d["tshare"])
        out[l] = ExpertLayerStats(
            layer=l,
            tokens=int(tokens),
            counts=list(map(int, counts)),
            out_energy=vector(d["out_energy"]),
            tshare=vector(d["tshare"]),
            decision_share=dshare,
        )
        runs.setdefault((d.get("input_digest"), int(tokens)), []).append(l)
    if len(runs) > 1:
        found = "; ".join(f"{digest or 'no digest'}, {tokens} tokens: layers {', '.join(map(str, layers))}"
                          for (digest, tokens), layers in runs.items())
        raise ValueError(f"{stats_dir} has layers of different Pass-0 runs ({found}). "
                         "Run Pass 0 to the end, or into a new directory")
    return out


def validate_routing_counts(stats: Dict[int, ExpertLayerStats], model: ModelSpec) -> None:
    """Every routed slot must contribute once to usage-weighted costs."""
    if not model.is_moe or model.num_routed_experts <= 0:
        if stats:
            raise ValueError("dense model cannot carry routed expert statistics")
        return
    expected_layers = set(model.routed_layer_ids)
    if set(stats) != expected_layers or any(type(l) is not int for l in stats):
        raise ValueError("statistics must cover exactly the model layers")
    for layer, row in stats.items():
        if (type(row.layer) is not int or row.layer != layer
                or type(row.tokens) is not int or row.tokens <= 0
                or len(row.counts) != model.num_routed_experts
                or any(type(n) is not int or not 0 <= n <= row.tokens for n in row.counts)
                or sum(row.counts) != row.tokens * model.top_k_experts or not any(row.counts)):
            raise ValueError(f"invalid routing statistics for layer {layer}")


def _slot_counts(weights: List[int], tokens: int, top_k: int) -> List[int]:
    """Apportion all router slots, at most once per expert per token."""
    if not 1 <= top_k <= len(weights):
        raise ValueError("top_k_experts must be between 1 and the expert count")
    slots = tokens * top_k
    counts = [0] * len(weights)
    remaining = list(range(len(weights)))
    while remaining:
        total = sum(weights[i] for i in remaining)
        full = {i for i in remaining if slots * weights[i] >= tokens * total}
        if not full:
            # Use integer remainders so platform math cannot break a tie.
            for i in remaining:
                counts[i] = slots * weights[i] // total
            order = sorted(remaining, key=lambda i: slots * weights[i] % total, reverse=True)
            for i in order[:slots - sum(counts[j] for j in remaining)]:
                counts[i] += 1
            break
        for i in full:
            counts[i] = tokens
        slots -= tokens * len(full)
        remaining = [i for i in remaining if i not in full]
    return counts


def synthetic_calibration_stats(model: ModelSpec, seed: int = 42) -> Dict[int, ExpertLayerStats]:
    """Deterministic realistic pass-0 distribution (with 1 super-expert/layer + ~2% RTAQ termination experts)
    used for Tier-0 dry-run planning and unit testing before real pass-0 calibration finishes."""
    if not model.is_moe or model.num_routed_experts <= 0:
        return {}
    import random

    rng = random.Random(seed)
    out: Dict[int, ExpertLayerStats] = {}
    E = model.num_routed_experts
    total_tokens = 131_072
    for l in model.routed_layer_ids:
        counts: List[int] = []
        energies: List[float] = []
        tshares: List[float] = []
        dshares: List[float] = []
        super_idx = (l * 17 + 3) % E
        rtaq_set = {((l * 31 + j * 13) % E) for j in range(max(1, round(E * 0.02)))}
        for e in range(E):
            zipf = 1.0 / ((1.0 + (e % 64) * 0.08))
            cnt = max(16, int(total_tokens * (model.top_k_experts / float(E)) * zipf * rng.uniform(0.85, 1.15)))
            tsh = (cnt / float(total_tokens)) * rng.uniform(0.9, 1.1)
            en = tsh * rng.uniform(0.8, 1.2)
            if e == super_idx:
                cnt = int(total_tokens * 0.014)
                tsh = 0.018
                en = 42.0
            dsh = tsh * (8.5 if e in rtaq_set else rng.uniform(0.2, 0.9))
            counts.append(cnt)
            energies.append(en)
            tshares.append(tsh)
            dshares.append(dsh)
        tsum = max(fsum(tshares), 1e-12)
        tshares_norm = [(v / tsum) * (0.36 * total_tokens) for v in tshares]
        out[l] = ExpertLayerStats(
            layer=l,
            tokens=total_tokens,
            counts=_slot_counts(counts, total_tokens, model.top_k_experts),
            out_energy=energies,
            tshare=tshares_norm,
            decision_share=dshares,
        )
    return out


def distortion_table(
    recipe: CandidateRecipe,
    raw_pairs: Iterable[Tuple[float, float]],
    eps_2d: Optional[Dict[Tuple[float, float], float]] = None,
    eps_table: Optional[Dict[float, float]] = None,
) -> Dict[Tuple[float, float], float]:
    """Use one distortion surface for allocation and scoring.

    The 2D probe emits relative MSE. Explicit 1D points are already in proxy
    units and replace only their diagonal, after normalizing the 2D table.
    Refuse a 2D table whose scale is unknown: its values would be summed and
    ranked with proxy units here and in the ledger.
    """
    sauce = recipe.encoder_sauce != "stock"
    if eps_2d:
        _require_proxy_scale(eps_2d, DEFAULT_2D_EPS_SAUCE if sauce else DEFAULT_2D_EPS_STOCK)
    tbl = normalize_empirical_eps_2d(eps_2d or {}, sauce=sauce)
    if eps_table:
        tbl.update({(k, k): v for k, v in eps_table.items()})
    for gu, kd in raw_pairs:
        if (gu, kd) not in tbl:
            b = pair_bpw(gu, kd)
            asym_bonus = 0.86 if kd > gu else (1.45 if gu > kd else 1.0)
            sauce_bonus = 0.93 if sauce else 1.0
            tbl[(gu, kd)] = 0.026 * (4.0 ** (-(b - 2.0))) * asym_bonus * sauce_bonus
    return tbl


def expert_importance(recipe, alpha, row, n):
    """Use the same proxy across candidates, regardless of which floors bind."""
    gamma = sensitivity_exponent(recipe, None, layerwise=False)
    scale = max(_nonnegative(alpha), 1e-12) ** gamma
    if row is None:
        return [scale / n] * n
    return [scale * (mass / row.tokens) for mass in row.tshare]


def sensitivity_exponent(recipe, model, *, layerwise):
    """The sampling budget must not redefine the price of an identical bank."""
    if recipe.alpha_temper_gamma is not None:
        gamma = _nonnegative(recipe.alpha_temper_gamma)
        if gamma > 1:
            raise ValueError("alpha exponent must be between 0 and 1")
        return gamma
    return model.layer_alpha_gamma if layerwise else 1.0


def _expert_floors(recipe, model, stats, alpha):
    """Minimum mean code bpw, in layer-major expert order, before pruning."""
    fraction = _nonnegative(recipe.rtaq_top_fraction)
    threshold = _nonnegative(recipe.super_expert_energy_share)
    if fraction > 1 or threshold > 1:
        raise ValueError("expert protection fractions must be between zero and one")
    tap = _nonnegative(recipe.drafter_Tap_min_k) if recipe.include_drafter else 0
    energy = _nonnegative(recipe.super_expert_min_k) if threshold else 0
    decision = _nonnegative(recipe.rtaq_min_k) if fraction else 0
    n = model.num_routed_experts
    routed_layers = model.routed_layer_ids
    floors, ranking = [], []
    for pos, l in enumerate(routed_layers):
        floor = tap if l in model.drafter_reads_layers else 0
        floors.extend([floor] * n)
        if stats is None:
            continue
        st = stats[l]
        if any(len(values) != n or any(not isfinite(x) or x < 0 for x in values)
               for values in (st.tshare, st.out_energy, st.decision_share)):
            raise ValueError(f"invalid expert statistics for layer {l}")
        if threshold:
            total = fsum(st.out_energy)
            for e, value in enumerate(st.out_energy):
                if total and value / total >= threshold:
                    floors[pos * n + e] = max(floor, energy)
        if fraction:
            total = max(fsum(st.decision_share), 1e-12)
            weight = _nonnegative(alpha[l]) ** 0.25
            ranking.extend((value / total * weight, pos * n + e) for e, value in enumerate(st.decision_share))
    if ranking:
        ranking.sort(reverse=True)
        for _, i in ranking[:round(fraction * len(ranking))]:
            floors[i] = max(floors[i], decision)
    return floors


def expert_floor_error(recipe, model, stats, alpha, gu, down):
    """Check even a caller-supplied bank against its applicable protections."""
    n = model.num_routed_experts
    routed_layers = model.routed_layer_ids
    for i, minimum in enumerate(_expert_floors(recipe, model, stats, alpha)):
        if minimum:
            pos, e = divmod(i, n)
            l = routed_layers[pos]
            if pair_bpw(gu[l][e], down[l][e]) < minimum:
                return f"expert {l}:{e} below mandatory floor {minimum!r} bpw"
    return None


def projection_grid(recipe, *, layerwise):
    """Filter individual projections before pricing, tie breaking or hull pruning."""
    raw = recipe.allowed_2d_pairs
    if raw is None:
        raw = [(k, k) for k in recipe.allowed_k_grid]
    if not raw:
        raise ValueError("empty projection rate grid")
    for g, d in raw:
        k_to_char(g)
        k_to_char(d)
    gu = 1 if recipe.min_gate_up_k is None else _nonnegative(recipe.min_gate_up_k)
    down = 1 if recipe.min_down_k is None else _nonnegative(recipe.min_down_k)
    if not (1 <= gu <= 8 and 1 <= down <= 8):
        raise ValueError("projection floors must be between 1 and 8")
    pairs = [(g, d) for g, d in raw if g >= gu and d >= down]
    if not pairs:
        raise LayerBudgetError(f"no projection pair meets gate/up >= {gu:g} and down >= {down:g}")
    if not layerwise:
        if recipe.max_layer_bpw_drop is not None:
            raise ValueError("max_layer_bpw_drop requires whole-layer allocation")
        return pairs
    target = _nonnegative(recipe.routed_target_bpw)
    drop = recipe.max_layer_bpw_drop
    if drop is not None:
        minimum = target - _nonnegative(drop)
        pairs = [p for p in pairs if pair_bpw(*p) >= minimum]
        if not pairs:
            raise LayerBudgetError(f"no projection pair meets mandatory layer floor {minimum:g}")
    elif target >= 3.55:
        # Automatic mean-rate guard only when the legal grid can represent it.
        minimum = target - (0.68 if target >= 4.50 else 0.50)
        guarded = [p for p in pairs if pair_bpw(*p) >= minimum]
        if any(pair_bpw(*p) <= target for p in guarded):
            pairs = guarded
    return pairs


def projection_error(recipe, model, gu, down, *, layerwise):
    """Recheck caller-supplied banks before scoring and export."""
    try:
        legal = set(projection_grid(recipe, layerwise=layerwise))
    except LayerBudgetError as exc:
        return str(exc)
    taps = set(model.drafter_reads_layers) if recipe.include_drafter else set()
    tap_floor = _nonnegative(recipe.drafter_Tap_min_k) if taps else 0
    for l in model.routed_layer_ids:
        used = set(zip(gu[l], down[l], strict=True))
        if not used <= legal:
            return f"layer {l} projection {min(used - legal)} outside the allowed grid or below a floor"
        if l in taps and any(pair_bpw(*p) < tap_floor for p in used):
            return f"layer {l} below mandatory drafter tap floor {tap_floor:g} bpw"
    return None


def allocate_routed_experts_2d(
    recipe: CandidateRecipe,
    model: ModelSpec,
    stats: Dict[int, ExpertLayerStats],
    alpha_per_layer: Optional[Dict[int, float]] = None,
    eps_2d: Optional[Dict[Tuple[float, float], float]] = None,
    eps_table: Optional[Dict[float, float]] = None,
) -> Tuple[Dict[int, List[float]], Dict[int, List[float]]]:
    """Price upgrades on a separate convex hull for each mandatory expert floor."""
    validate_routing_counts(stats, model)
    raw_pairs = projection_grid(recipe, layerwise=False)
    tbl = distortion_table(recipe, raw_pairs, eps_2d, eps_table)
    if any(not isfinite(tbl[p]) or tbl[p] < 0 for p in raw_pairs):
        raise ValueError("invalid expert distortion")
    alpha = alpha_per_layer or default_v41_alpha(model.num_layers)
    n = model.num_routed_experts
    routed_layers = model.routed_layer_ids
    total = model.total_routed_experts
    floors = _expert_floors(recipe, model, stats, alpha)
    groups = {}
    for i, floor in enumerate(floors):
        groups.setdefault(floor, []).append(i)
    weights, counts = [], []
    for l in routed_layers:
        weights.extend(expert_importance(recipe, alpha[l], stats[l], n))
        counts.extend(stats[l].counts)
    if len(weights) != total or any(not isfinite(v) or v < 0 for v in weights):
        raise ValueError("invalid expert objective")
    # A point above the global hull (or dominated by a cheaper, forbidden
    # rate) can be the cheapest legal choice for an entire group.
    pairs, hulls, slopes, previous, following = {}, {}, {}, {}, {}
    for floor in groups:
        eligible = [p for p in raw_pairs if pair_bpw(*p) >= floor]
        if not eligible:
            raise LayerBudgetError(f"no executable rate meets expert floor {floor!r} bpw")
        hull = lower_convex_hull_2d(eligible, tbl)
        costs = [projection_units(*p) for p in hull]
        pairs.update(zip(costs, hull, strict=True))
        hulls[floor] = costs
        slopes[floor] = [(tbl[pairs[a]] - tbl[pairs[b]]) / (b / 6 - a / 6)
                         for a, b in zip(costs[:-1], costs[1:], strict=True)]
        previous[floor] = dict(zip(costs[1:], costs[:-1], strict=True))
        following[floor] = dict(zip(costs[:-1], zip(costs[1:], slopes[floor], strict=True), strict=True))

    slots = sum(counts)
    capacity = _units_at_most(_nonnegative(recipe.routed_target_bpw), 6 * total, max(pairs) * total)
    limit = _nonnegative(recipe.decode_bpw_cap)
    maximum = max(pairs) * slots
    cap = _units_at_most(limit, 6 * slots, maximum) if limit else maximum
    minimum = [hulls[f][0] for f in floors]
    base = sum(minimum)
    smallest = min((b - a for costs in hulls.values() for a, b in zip(costs[:-1], costs[1:], strict=True)),
                   default=capacity + 1)
    if base > capacity:
        raise LayerBudgetError("minimum expert allocation exceeds routed target")
    if sum(a * b for a, b in zip(minimum, counts, strict=True)) > cap:
        raise LayerBudgetError("minimum expert allocation exceeds decode cap")

    def priced_weights(price):
        return [w / (1.0 + price * (c / slots) * total) for w, c in zip(weights, counts, strict=True)]

    def traffic(picks):
        return sum(a * b for a, b in zip(picks, counts, strict=True))

    def fill_storage(price):
        """Take every hull step down to the lowest gain at which all of them fit in storage."""
        effective = priced_weights(price)
        # A step gains slope * effective weight per unit. The experts that take
        # it at a given level are a tail of their group's ranking. Find it by
        # binary search instead of walking every expert for every trial level.
        ranking, steps = {}, []
        for floor, indices in groups.items():
            order = sorted((i for i in indices if effective[i]), key=effective.__getitem__)
            ranked = [effective[i] for i in order]
            ranking[floor] = order, ranked
            for slope, a, b in zip(slopes[floor], hulls[floor][:-1], hulls[floor][1:], strict=True):
                steps.append((ranked, slope, b - a))

        def tail(ranked, slope, level):
            return bisect_left(ranked, level, key=slope.__mul__)

        def fits(level):
            return base + sum(delta * (len(ranked) - tail(ranked, slope, level))
                              for ranked, slope, delta in steps) <= capacity

        # Bracket the level by halving, then search the gains in the bracket.
        # Halving alone cannot reach the gains of a heavy-tailed bank.
        lo, hi = 0.0, 2.0 * max((slope * ranked[-1] for ranked, slope, _ in steps if ranked), default=0.0)
        for _ in range(22):
            mid = 0.5 * (lo + hi)
            lo, hi = (lo, mid) if fits(mid) else (mid, hi)
        inside = sorted(slope * w for ranked, slope, _ in steps
                        for w in ranked[tail(ranked, slope, lo):tail(ranked, slope, hi)])
        lowest = bisect_left(inside, True, key=fits)
        level = inside[lowest] if lowest < len(inside) else hi

        picks = minimum.copy()
        for floor, (order, ranked) in ranking.items():
            for slope, cost in zip(slopes[floor], hulls[floor][1:], strict=True):
                for i in order[tail(ranked, slope, level):]:
                    picks[i] = cost
        return picks

    def cool(picks):
        """Meet the traffic cap: pay the smallest marginal distortion per unit of traffic removed."""
        used, moves = traffic(picks), []

        def offer(i):
            cost = picks[i]
            lower = previous[floors[i]].get(cost)
            if lower is not None and counts[i]:
                saved = counts[i] * (cost - lower)
                loss = weights[i] * (tbl[pairs[lower]] - tbl[pairs[cost]])
                heappush(moves, (loss / saved, i, lower, saved))

        if used > cap:
            for i in range(total):
                offer(i)
        while moves and used > cap:
            _, i, lower, saved = heappop(moves)
            picks[i] = lower
            used -= saved
            offer(i)

    def spend(picks, price):
        """Buy single steps, best gain first, until none is left that fits both budgets."""
        spare, room = capacity - sum(picks), cap - traffic(picks)
        effective, steps = priced_weights(price), []

        def offer(i):
            step = following[floors[i]].get(picks[i])
            if step and effective[i]:
                higher, slope = step
                heappush(steps, (-slope * effective[i], -i, higher))

        if spare >= smallest and room >= 0:
            for i in range(total):
                offer(i)
        while steps and spare >= smallest:
            _, i, higher = heappop(steps)
            i, extra = -i, higher - picks[-i]
            # A step that is too large or too hot now never fits later.
            if extra <= spare and extra * counts[i] <= room:
                picks[i] = higher
                spare -= extra
                room -= extra * counts[i]
                offer(i)

    def merge(picks):
        """Move the experts of a rare rate to the next lower rate of their layer."""
        for start in range(0, total, n):
            buckets = {}
            for i in range(start, start + n):
                buckets.setdefault(picks[i], []).append(i)
            for cost, indices in buckets.items():
                if len(indices) <= 2:
                    lower = previous[floors[indices[0]]].get(cost)
                    if lower in buckets and all(previous[floors[i]].get(cost) == lower for i in indices):
                        for i in indices:
                            picks[i] = lower

    def finish(picks, price):
        if recipe.k_bucket_penalty > 0 or len(pairs) > MAX_K_GROUPS:
            # Merge before cooling: an important expert that cooling leaves
            # alone at its rate must keep it.
            spend(picks, price)
            merge(picks)
            cool(picks)
        else:
            cool(picks)
            spend(picks, price)
        return picks

    picks = fill_storage(0.0)
    banks = [(picks, 0.0)]
    if traffic(picks) > cap:
        # Find the lowest traffic price that meets the cap. It is normally below
        # 32, but heavy-tailed counts can need far more. In the limit only the
        # gain per unit of traffic ranks the steps, as it does in cool.
        lo, hi = 0.0, 32.0
        picks = fill_storage(hi)
        while traffic(picks) > cap and hi < 2.0**50:
            lo, hi = hi, 32.0 * hi
            picks = fill_storage(hi)
        for _ in range(12 if traffic(picks) <= cap else 0):
            mid = 0.5 * (lo + hi)
            trial = fill_storage(mid)
            if traffic(trial) > cap:
                lo = mid
            else:
                hi, picks = mid, trial
        banks.append((picks, hi))
    # The unpriced bank can still win: a price moves many equal experts at once.
    picks = min((finish(*bank) for bank in banks), key=lambda bank: fsum(
        w * tbl[pairs[cost]] for w, cost in zip(weights, bank, strict=True)))
    if sum(picks) > capacity or traffic(picks) > cap:
        raise LayerBudgetError("expert allocation exceeds routed target or decode cap")
    k_gu_out = {routed_layers[pos]: [pairs[c][0] for c in picks[pos * n : (pos + 1) * n]] for pos in range(len(routed_layers))}
    k_d_out = {routed_layers[pos]: [pairs[c][1] for c in picks[pos * n : (pos + 1) * n]] for pos in range(len(routed_layers))}
    return k_gu_out, k_d_out


def allocate_routed_experts(
    recipe: CandidateRecipe,
    model: ModelSpec,
    stats: Dict[int, ExpertLayerStats],
    alpha_per_layer: Optional[Dict[int, float]] = None,
    eps_table: Optional[Dict[float, float]] = None,
) -> Dict[int, List[float]]:
    """Backwards-compatible 1D wrapper returning per_layer_k_gu."""
    k_gu, _ = allocate_routed_experts_2d(recipe, model, stats, alpha_per_layer, eps_table=eps_table)
    return k_gu


def exl3_banks(recipe: CandidateRecipe, model: ModelSpec, door: Optional[DoorSpec] = None):
    """Validate the allocation before either accounting for or serializing it."""
    if recipe.scheme != "exl3":
        raise ValueError(f"Cannot export {recipe.scheme} as EXL3")
    if recipe.per_layer_k is None:
        raise ValueError("Recipe must be allocated before exporting exl3_moe_plan.json")
    k_gu_map = recipe.per_layer_k
    k_d_map = recipe.per_layer_k_down if recipe.per_layer_k_down is not None else k_gu_map
    expected = set(model.routed_layer_ids)
    if (set(k_gu_map) != expected or set(k_d_map) != expected
            or any(type(l) is not int for bank in (k_gu_map, k_d_map) for l in bank)):
        raise ValueError("EXL3 plan does not cover the model layers exactly")
    if recipe.include_drafter and model.drafter_routed_experts:
        if model.drafter_layers < 1 or model.drafter_routed_experts % model.drafter_layers:
            raise ValueError("Unequal drafter expert banks cannot be represented")
        k_to_char(recipe.drafter_expert_k)
    for l in model.routed_layer_ids:
        for row in (k_gu_map[l], k_d_map[l]):
            if not isinstance(row, (list, tuple)) or len(row) != model.num_routed_experts:
                raise ValueError(f"Incomplete EXL3 expert bank at layer {l}")
            for k in row:
                k_to_char(k)
    from .adapters import memra
    if door is not None:
        door = memra.resolve(door, model)
    if (door and door.executor == "memra") or (
            not door and model.block_draft and model.block_draft.executor == "memra"):
        memra.check_recipe(recipe, model, door)
        memra.check_banks(k_gu_map, k_d_map)
    return k_gu_map, k_d_map


def projection_units(gu: float, down: float) -> int:
    """Sixths of a bit per routed weight. Rates already passed k_to_char."""
    return int(4 * gu + 2 * down)


def storage_limit_error(recipe: CandidateRecipe, code_bpw: float) -> str | None:
    """Reject an over-budget packed bank even if the device has spare memory."""
    target = _nonnegative(recipe.routed_target_bpw)
    if code_bpw > target:
        return f"stored code rate {code_bpw!r} bpw exceeds routed target {target!r} bpw"
    return None


def decode_limit_error(recipe: CandidateRecipe, code_bpw: float) -> str | None:
    """The decode cap applies to the unrounded usage-weighted code payload."""
    cap = recipe.decode_bpw_cap
    if isinstance(cap, bool) or not isfinite(cap) or cap < 0:
        raise ValueError("decode_bpw_cap must be finite and nonnegative")
    if cap and code_bpw > cap:
        return f"decode code rate {code_bpw!r} bpw exceeds cap {cap!r} bpw"
    return None


def export_exl3_moe_plan(
    recipe: CandidateRecipe,
    model: ModelSpec,
    stats: Optional[Dict[int, ExpertLayerStats]] = None,
    alpha_per_layer: Optional[Dict[int, float]] = None,
    *,
    door: Optional[DoorSpec] = None,
) -> dict:
    """Export a vllm_exl3_moe / p4_pass1 compatible exl3_moe_plan.json (with asymmetric k & k_down + drafter)."""
    k_gu_map, k_d_map = exl3_banks(recipe, model, door)
    if stats is not None:
        validate_routing_counts(stats, model)
    if door is not None:
        from .adapters import memra
        from .ledger import exl3_bank_error

        door = memra.resolve(door, model)
        if "exl3" not in door.allowed_schemes:
            raise ValueError(f"No EXL3 export for {door.id}")
        if reason := exl3_bank_error(door, model):
            raise ValueError(reason)

    layerwise = (door.expert_granularity == "per_layer_2d" if door else
                 bool(recipe.max_layer_bpw_drop is not None or
                      (model.block_draft and model.block_draft.executor == "memra")))
    layers_dict = {}
    hist_2d: Dict[str, int] = {}
    units = 0
    total_exp = 0
    usage_num = usage_den = 0

    for l in model.routed_layer_ids:
        gu_row = k_gu_map[l]
        kd_row = k_d_map[l]
        k_str = "".join(map(KCHAR.__getitem__, gu_row))
        kd_str = "".join(map(KCHAR.__getitem__, kd_row))
        groups = len(set(zip(k_str, kd_str, strict=True)))
        if groups > MAX_K_GROUPS:
            raise ValueError(f"EXL3 layer {l} exceeds MAX_K_GROUPS={MAX_K_GROUPS}")
        if layerwise and groups != 1:
            raise ValueError(f"EXL3 layer {l} requires uniform projection rates")
        entry = {"k": k_str}
        if kd_str != k_str:
            entry["k_down"] = kd_str
        layers_dict[str(l)] = entry

        st = (stats or {}).get(l)
        for e, (gu, kd) in enumerate(zip(gu_row, kd_row, strict=True)):
            b = projection_units(gu, kd)
            units += b
            total_exp += 1
            tag = f"{gu:g}/{kd:g}"
            hist_2d[tag] = hist_2d.get(tag, 0) + 1
            cnt = st.counts[e] if st else 1
            usage_num += cnt * b
            usage_den += cnt

    avg_bpw = units / (6 * max(1, total_exp))
    dec_bpw = usage_num / (6 * max(1, usage_den))
    if reason := storage_limit_error(recipe, avg_bpw):
        raise ValueError(reason)
    if reason := decode_limit_error(recipe, dec_bpw):
        raise ValueError(reason)
    if not layerwise and (door or stats is not None):
        alpha = alpha_per_layer or default_v41_alpha(model.num_layers)
        if reason := expert_floor_error(recipe, model, stats, alpha, k_gu_map, k_d_map):
            raise ValueError(reason)
    if reason := projection_error(recipe, model, k_gu_map, k_d_map, layerwise=layerwise):
        raise ValueError(reason)
    params_one = model.single_expert_params
    # vllm_exl3_moe: per-rank intermediate slices, replicated hidden vectors.
    ov_bits_one = 3 * (2 * model.hidden_size + model.moe_interm_size) * 16
    gib_tp2 = (units * params_one / 6 + total_exp * ov_bits_one) / (16 * 1024**3)

    plan = {
        "format": "exl3_moe_plan",
        "version": 1,
        "base_model": model.hf_repo,
        "codebook": "mul1",
        "num_layers": model.num_layers,
        "num_experts": model.num_routed_experts,
        "hidden_size": model.hidden_size,
        "moe_intermediate_size": model.moe_interm_size,
        "layers": layers_dict,
    }
    if recipe.include_drafter and model.drafter_layers > 0 and model.drafter_routed_experts > 0:
        d_per_layer = model.drafter_routed_experts // model.drafter_layers
        dk_char = k_to_char(recipe.drafter_expert_k)
        plan["drafter"] = {
            "num_experts": d_per_layer,
            "layers": {
                str(model.num_layers + i): {"k": dk_char * d_per_layer}
                for i in range(model.drafter_layers)
            },
        }
    plan["summary"] = {
        "recipe_name": recipe.name,
        "encoder_sauce": recipe.encoder_sauce,
        "bpw": round(avg_bpw, 4),
        "decode_bpw": round(dec_bpw, 4),
        "gib_per_rank_tp2": round(gib_tp2, 2),
        "hist_2d": dict(sorted(hist_2d.items())),
    }
    return plan


class LayerBudgetError(ValueError):
    """The available projection rates and floors cannot satisfy this budget."""


def _units_at_most(limit, denominator, maximum):
    # Use the same comparison as the ledger (including the last bit of a float
    # cap). Multiplication followed by floor can round across a boundary.
    lo, hi = 0, maximum + 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if mid / denominator <= limit:
            lo = mid
        else:
            hi = mid
    return lo


@lru_cache(maxsize=32)
def _layer_frontier(options):
    """Nondominated indivisible paths in sixth-bit units, cheapest first.

    Common case: every layer sees the same number of selected slots. Dense,
    head and cap sweeps can reuse this frontier as long as the weighted losses
    and allowed costs (including any per-layer floors) are identical.
    """
    paths = {0: (0, ())}
    for row in options:
        candidates = {}
        for units, (value, previous) in paths.items():
            for cost, loss in row:
                size = units + cost
                trial = value + loss
                if size not in candidates or trial < candidates[size][0]:
                    candidates[size] = trial, previous + (cost,)
        paths = {}
        best = float("inf")
        for size, item in sorted(candidates.items()):
            if item[0] < best:
                paths[size] = item
                best = item[0]
    return tuple((size, loss, path) for size, (loss, path) in paths.items())


def _traffic_bounds(rows, capacity, cap, over):
    """Price a routed slot to bound the exact search, never to choose the plan.

    For any nonnegative price a/b, every feasible path has
    b*loss >= min(b*loss + a*traffic) - a*cap. Keep the storage constraint in
    that minimum. For each suffix, tabulate the minimum at each remaining
    capacity. Intersect the price lines of a feasible path and an over-cap
    path to tighten the bound. Stopping early only affects pruning speed.
    """
    under = sum(row[0][2] for row in rows), 0
    for _ in range(12):
        a, b = under[0] - over[0], over[1] - under[1]
        suffix = [[(0, 0)] * (capacity + 1)]
        for row in reversed(rows):
            tail = suffix[-1]
            priced = [(size, hot, b * loss + a * hot) for size, hot, loss in row]
            costs = []
            for budget in range(capacity + 1):
                best = None
                for size, hot, price in priced:
                    if size > budget:
                        break
                    rest, used = tail[budget - size]
                    candidate = price + rest, hot + used
                    if best is None or candidate < best:
                        best = candidate
                costs.append(best)
            suffix.append(costs)
        score, hot = suffix[-1][capacity]
        if score == b * under[0] + a * under[1]:
            break
        point = (score - a * hot) // b, hot
        if hot <= cap:
            under = point
        else:
            over = point
    return a, b, b * under[0] + a * cap, suffix


def _traffic_path(options, counts, capacity, cap, over):
    """Exact second budget for unequal slot counts when the first optimum is too hot."""
    floors = [row[0][0] for row in options]
    capacity -= sum(floors)
    floor_hot = sum(n * c for n, c in zip(counts, floors, strict=True))
    cap -= floor_hot
    rows = [[(c - floor, n * (c - floor), loss) for c, loss in row]
            for n, floor, row in zip(counts, floors, options, strict=True)]
    a, b, bound, suffix = _traffic_bounds(rows, capacity, cap, (over[0], over[1] - floor_hot))
    # All valid EXL3 pairs cost at most 48 units. Store prefixes as bytes
    # rather than a Python object per layer for each live state.
    paths = {(0, 0): (0, b"")}
    for i, row in enumerate(rows):
        tail = suffix[len(rows) - i - 1]
        candidates = {}
        for (units, used), (value, previous) in paths.items():
            for extra, delta, loss in row:
                size, hot = units + extra, used + delta
                if size > capacity or hot > cap:
                    break
                trial = value + loss
                rest, rest_hot = tail[capacity - size]
                if b * trial + a * hot + rest > bound:
                    continue
                # If the priced completion is itself feasible, its loss is
                # a tighter upper bound. Keep equalities for exact ties.
                if hot + rest_hot <= cap:
                    bound = min(bound, b * trial + rest + a * (cap - rest_hot))
                key = size, hot
                if key not in candidates or trial < candidates[key][0]:
                    candidates[key] = trial, previous + bytes([floors[i] + extra])
        # At equal size retain only strictly better losses as traffic rises.
        paths = {}
        best = {}
        for (size, hot), item in sorted(candidates.items()):
            if item[0] < best.get(size, float("inf")):
                paths[size, hot] = item
                best[size] = item[0]
    return tuple(min((loss, size, hot, path) for (size, hot), (loss, path) in paths.items())[-1])


def _layer_path(options, counts, target, decode):
    total = sum(counts)
    capacity = _units_at_most(target, 6 * len(counts), sum(row[-1][0] for row in options))
    maximum = sum(n * row[-1][0] for n, row in zip(counts, options, strict=True))
    cap = _units_at_most(decode, 6 * total, maximum) if decode else maximum
    floor = [row[0][0] for row in options]
    if sum(floor) > capacity:
        raise LayerBudgetError("minimum layer allocation exceeds routed target")
    if sum(n * c for n, c in zip(counts, floor, strict=True)) > cap:
        raise LayerBudgetError("minimum layer allocation exceeds decode cap")
    if min(counts) == max(counts):
        capacity = min(capacity, cap // counts[0])
    if sum(row[-1][0] for row in options) <= capacity and maximum <= cap:
        return [row[-1][0] for row in options]
    # Each input loss is a finite float. A common power-of-two denominator
    # makes comparisons and dual pruning exact even for near-tied paths.
    ratios = [[(c, *loss.as_integer_ratio()) for c, loss in row] for row in options]
    scale = max(d for row in ratios for _, _, d in row)
    exact = tuple(tuple((c, num * (scale // d)) for c, num, d in row) for row in ratios)
    frontier = _layer_frontier(exact)
    _, loss, path = next(point for point in reversed(frontier) if point[0] <= capacity)
    used = sum(n * c for n, c in zip(counts, path, strict=True))
    if used <= cap:
        return path
    return _traffic_path(exact, counts, capacity, cap, (loss, used))


def layer_importance(recipe, alpha, stats, *, model=None):
    """Shared whole-layer proxy weight for candidate selection and ledger scoring."""
    gamma = sensitivity_exponent(recipe, model, layerwise=model is not None)
    value = max(alpha, 1e-12) ** gamma
    if stats is not None:
        mass = fsum(stats.tshare)
        ratio = fsum(stats.decision_share) / max(mass, 1e-12)
        value *= (1.0 + 0.15 * min(ratio, 3.0)) * (mass / stats.tokens)
    return value


def allocate_routed_layers_2d(
    recipe: CandidateRecipe,
    model: ModelSpec,
    stats: Dict[int, ExpertLayerStats],
    alpha_per_layer: Optional[Dict[int, float]] = None,
    eps_2d: Optional[Dict[Tuple[float, float], float]] = None,
    eps_table: Optional[Dict[float, float]] = None,
) -> Tuple[Dict[int, List[float]], Dict[int, List[float]]]:
    """Minimize the routed proxy over one executable gate/up and down pair per layer.

    A complete layer is indivisible. Keep the discrete frontier after applying
    the layer's floor, with separate storage and observed traffic budgets.
    """
    validate_routing_counts(stats, model)
    raw_pairs = projection_grid(recipe, layerwise=True)
    target = _nonnegative(recipe.routed_target_bpw)
    cap = _nonnegative(recipe.decode_bpw_cap)
    tbl = distortion_table(recipe, raw_pairs, eps_2d, eps_table)
    # Identical code payload also means identical traffic within a layer.
    # Resolve equal-error ties independently of the input's iteration order.
    pairs = {}
    for p in sorted(raw_pairs, key=lambda p: (projection_units(*p), tbl[p], p)):
        pairs.setdefault(projection_units(*p), p)
    raw_alpha = alpha_per_layer or default_v41_alpha(model.num_layers)
    routed_layers = model.routed_layer_ids
    options, counts = [], []
    for l in routed_layers:
        st = stats[l]
        counts.append(sum(st.counts))
        importance = layer_importance(recipe, raw_alpha[l], st, model=model)
        tap = recipe.include_drafter and l in model.drafter_reads_layers
        floor = _nonnegative(recipe.drafter_Tap_min_k) if tap else 0
        row = []
        for cost, pair in pairs.items():
            loss = importance * tbl[pair]
            if not isfinite(loss) or loss < 0:
                raise ValueError(f"invalid layer {l} objective")
            if cost / 6 >= floor and (not row or loss < row[-1][1]):
                row.append((cost, loss))
        if not row:
            raise LayerBudgetError(f"no executable rate meets the floor at layer {l}")
        options.append(tuple(row))
    picks = _layer_path(tuple(options), counts, target, cap)
    k_gu_out = {l: [pairs[c][0]] * model.num_routed_experts for l, c in zip(routed_layers, picks, strict=True)}
    k_d_out = {l: [pairs[c][1]] * model.num_routed_experts for l, c in zip(routed_layers, picks, strict=True)}
    return k_gu_out, k_d_out
