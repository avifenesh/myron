from __future__ import annotations

import json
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


def normalize_empirical_eps_2d(
    raw_eps_2d: Dict[Tuple[float, float], float],
    sauce: bool = True,
) -> Dict[Tuple[float, float], float]:
    """Scale an empirical held-out relative-MSE table (from `probe-2d`) to the canonical KL-proxy scale
    at `(4.0, 4.0)` or `(3.0, 3.0)` while preserving 100% of measured marginal slopes and convex-hull dominance."""
    base = dict(DEFAULT_2D_EPS_SAUCE if sauce else DEFAULT_2D_EPS_STOCK)
    if not raw_eps_2d:
        return base
    scale = 1.0
    for anchor in ((4.0, 4.0), (3.0, 3.0), (2.0, 2.0)):
        if anchor in raw_eps_2d and raw_eps_2d[anchor] > 1e-12:
            # Only rescale if raw values are unnormalized relative MSE (differing by >2.5x from proxy scale)
            ratio = base[anchor] / float(raw_eps_2d[anchor])
            if ratio < 0.4 or ratio > 2.5:
                scale = ratio
            break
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
    return _unique(rows())


def k_to_char(k: float) -> str:
    if isinstance(k, (int, float)) and not isinstance(k, bool) and k in KCHAR:
        return KCHAR[k]
    raise ValueError(f"Unsupported EXL3 bitrate for compact plan encoding: {k}")


def lower_convex_hull_2d(
    pairs: Sequence[Tuple[float, float]],
    eps_2d: Dict[Tuple[float, float], float],
) -> List[Tuple[float, float]]:
    """Filter (K_gu, K_d) pairs to the strict lower convex hull in (avg_bpw, eps) space.
    Guarantees strictly decreasing marginal error reduction per bit so greedy Lagrangian upgrades are globally optimal."""
    pts = []
    for p in pairs:
        b = round(pair_bpw(p[0], p[1]), 6)
        e = eps_2d[p]
        pts.append((b, e, p))
    pts.sort(key=lambda x: (x[0], x[1]))

    mono = []
    best_e = float("inf")
    for b, e, p in pts:
        if mono and abs(b - mono[-1][0]) < 1e-6:
            continue
        if e < best_e - 1e-12:
            mono.append((b, e, p))
            best_e = e

    hull: List[Tuple[float, float, Tuple[float, float]]] = []
    for b, e, p in mono:
        while len(hull) >= 2:
            b1, e1, _ = hull[-2]
            b2, e2, _ = hull[-1]
            slope_prev = (e1 - e2) / max(b2 - b1, 1e-12)
            slope_next = (e2 - e) / max(b - b2, 1e-12)
            if slope_prev <= slope_next + 1e-12:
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


def load_real_pass0_stats(stats_dir: str, num_layers: int = 40) -> Dict[int, ExpertLayerStats]:
    """Load real pass-0 layer_XX.json statistics (including agentic/code/decision domain shares if present)."""
    out: Dict[int, ExpertLayerStats] = {}
    for l in range(num_layers):
        p = os.path.join(stats_dir, f"layer_{l:02d}.json")
        d = _read_mapping(p)
        if "layer" in d and d["layer"] != l:
            raise ValueError(f"statistics for the wrong layer: {p}")
        E = len(d["count"])

        def vector(values):
            if not isinstance(values, list) or len(values) != E:
                raise ValueError(f"expected {E} expert measurements in {p}")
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
    return out


def validate_routing_counts(stats: Dict[int, ExpertLayerStats], model: ModelSpec) -> None:
    """Every routed slot must contribute once to usage-weighted costs."""
    if set(stats) != set(range(model.num_layers)) or any(type(l) is not int for l in stats):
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
    import random

    rng = random.Random(seed)
    out: Dict[int, ExpertLayerStats] = {}
    E = model.num_routed_experts
    total_tokens = 131_072
    for l in range(model.num_layers):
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
    """
    sauce = recipe.encoder_sauce != "stock"
    tbl = normalize_empirical_eps_2d(eps_2d, sauce=sauce) if eps_2d else dict(DEFAULT_2D_EPS_SAUCE if sauce else DEFAULT_2D_EPS_STOCK)
    if eps_table:
        tbl.update({(k, k): v for k, v in eps_table.items()})
    for gu, kd in raw_pairs:
        if (gu, kd) not in tbl:
            b = pair_bpw(gu, kd)
            asym_bonus = 0.86 if kd > gu else (1.45 if gu > kd else 1.0)
            sauce_bonus = 0.93 if sauce else 1.0
            tbl[(gu, kd)] = 0.026 * (4.0 ** (-(b - 2.0))) * asym_bonus * sauce_bonus
    return tbl


def allocate_routed_experts_2d(
    recipe: CandidateRecipe,
    model: ModelSpec,
    stats: Dict[int, ExpertLayerStats],
    alpha_per_layer: Optional[Dict[int, float]] = None,
    eps_2d: Optional[Dict[Tuple[float, float], float]] = None,
    eps_table: Optional[Dict[float, float]] = None,
) -> Tuple[Dict[int, List[float]], Dict[int, List[float]]]:
    """Convex Lagrangian greedy bit allocator over the 2D Asymmetric SwiGLU (K_gu, K_d) lower convex hull.
    Returns (per_layer_k_gu, per_layer_k_down)."""
    validate_routing_counts(stats, model)
    raw_pairs = list(recipe.allowed_2d_pairs) if recipe.allowed_2d_pairs else [(k, k) for k in sorted(recipe.allowed_k_grid)]
    if not raw_pairs:
        raise ValueError("CandidateRecipe has neither allowed_2d_pairs nor allowed_k_grid")

    tbl = distortion_table(recipe, raw_pairs, eps_2d, eps_table)
    hull = lower_convex_hull_2d(raw_pairs, tbl)
    bpws = [pair_bpw(p[0], p[1]) for p in hull]
    epss = [tbl[p] for p in hull]

    alpha = alpha_per_layer or default_v41_alpha(model.num_layers)

    def snap_floor_by_eps_or_bpw(min_k: float) -> int:
        ref_eps = tbl.get((min_k, min_k), 0.026 * (4.0 ** (-(min_k - 2.0))))
        for idx, (b, e) in enumerate(zip(bpws, epss)):
            if e <= ref_eps * 1.02 or b >= min_k - 1e-6:
                return idx
        return len(hull) - 1

    all_dscores: List[Tuple[float, int, int]] = []
    for l in range(model.num_layers):
        st = stats[l]
        tot_d = max(fsum(st.decision_share), 1e-12)
        for e, dval in enumerate(st.decision_share):
            all_dscores.append(((dval / tot_d) * (alpha[l] ** 0.25), l, e))
    all_dscores.sort(reverse=True)
    n_rtaq = int(round(recipe.rtaq_top_fraction * len(all_dscores)))
    rtaq_pinned = {(l, e) for _, l, e in all_dscores[:n_rtaq]}

    meta: Dict[Tuple[int, int], Tuple[float, float, int]] = {}
    total_counts = sum(sum(stats[l].counts) for l in range(model.num_layers))
    for l in range(model.num_layers):
        st = stats[l]
        tok = max(1, st.tokens)
        etot = max(fsum(st.out_energy), 1e-12)
        fl_idx = 0
        if recipe.include_drafter and l in model.drafter_reads_layers:
            fl_idx = max(fl_idx, snap_floor_by_eps_or_bpw(recipe.drafter_Tap_min_k))

        for e in range(model.num_routed_experts):
            idx_floor = fl_idx
            if recipe.super_expert_energy_share > 0 and (st.out_energy[e] / etot) >= recipe.super_expert_energy_share:
                idx_floor = max(idx_floor, snap_floor_by_eps_or_bpw(recipe.super_expert_min_k))
            if (l, e) in rtaq_pinned:
                idx_floor = max(idx_floor, snap_floor_by_eps_or_bpw(recipe.rtaq_min_k))

            base_imp = alpha[l] * (st.tshare[e] / float(tok))
            rtaq_boost = 1.35 if (l, e) in rtaq_pinned else 1.0
            imp = base_imp * rtaq_boost
            usage = st.counts[e] / float(max(1, total_counts))
            meta[(l, e)] = (imp, usage, idx_floor)

    total_experts = model.total_routed_experts
    target_bpw_sum = recipe.routed_target_bpw * total_experts

    H_len = len(hull)
    flat_meta = [
        (l, e, meta[(l, e)][0], meta[(l, e)][1], meta[(l, e)][2])
        for l in range(model.num_layers)
        for e in range(model.num_routed_experts)
    ]
    taus = [(epss[i] - epss[i + 1]) / (bpws[i + 1] - bpws[i]) for i in range(H_len - 1)]

    def solve_for_penalty(lam_usage: float) -> Tuple[Dict[int, List[int]], float]:
        if H_len == 1:
            idx_map = {l: [0] * model.num_routed_experts for l in range(model.num_layers)}
            u = fsum(u_e * bpws[0] for _, _, _, u_e, _ in flat_meta)
            return idx_map, u

        eff_imps = [imp / (1.0 + lam_usage * u_e * total_experts) for _, _, imp, u_e, _ in flat_meta]
        max_eff = max(eff_imps) if eff_imps else 1.0
        lo_mu, hi_mu = 0.0, max_eff * taus[0] * 1.05

        for _ in range(22):
            mu = 0.5 * (lo_mu + hi_mu)
            cuts = [mu / t for t in taus]
            tot_b = 0.0
            for idx_f, (_, _, _, _, fl) in enumerate(flat_meta):
                ei = eff_imps[idx_f]
                pick = fl
                while pick < H_len - 1 and ei >= cuts[pick]:
                    pick += 1
                tot_b += bpws[pick]
            if tot_b > target_bpw_sum:
                lo_mu = mu
            else:
                hi_mu = mu

        cuts = [hi_mu / t for t in taus]
        picks = [0] * len(flat_meta)
        cur_sum = 0.0
        cands = []
        for idx_f, (_, _, _, _, fl) in enumerate(flat_meta):
            ei = eff_imps[idx_f]
            pick = fl
            while pick < H_len - 1 and ei >= cuts[pick]:
                pick += 1
            picks[idx_f] = pick
            cur_sum += bpws[pick]
            if pick < H_len - 1:
                cands.append((ei * taus[pick], idx_f))

        if cur_sum < target_bpw_sum - 1e-4 and cands:
            cands.sort(reverse=True)
            for _, idx_f in cands:
                p_cur = picks[idx_f]
                db = bpws[p_cur + 1] - bpws[p_cur]
                if cur_sum + db <= target_bpw_sum + 1e-6:
                    picks[idx_f] = p_cur + 1
                    cur_sum += db
                if cur_sum >= target_bpw_sum - 1e-4:
                    break

        idx_map: Dict[int, List[int]] = {l: [0] * model.num_routed_experts for l in range(model.num_layers)}
        usage_bpw = 0.0
        for idx_f, (l, e, _, u_e, _) in enumerate(flat_meta):
            p_fin = picks[idx_f]
            idx_map[l][e] = p_fin
            usage_bpw += u_e * bpws[p_fin]
        return idx_map, usage_bpw

    idx_sol, u_bpw = solve_for_penalty(0.0)
    if recipe.decode_bpw_cap > 0 and u_bpw > recipe.decode_bpw_cap + 1e-12:
        lo, hi = 0.0, 32.0
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            cand_idx, cand_u = solve_for_penalty(mid)
            if cand_u > recipe.decode_bpw_cap:
                lo = mid
            else:
                hi = mid
                idx_sol = cand_idx

    if recipe.k_bucket_penalty > 0 or len(hull) > MAX_K_GROUPS:
        for l in range(model.num_layers):
            row = idx_sol[l]
            counts_by_i: Dict[int, List[int]] = {}
            for e, i in enumerate(row):
                counts_by_i.setdefault(i, []).append(e)
            for i, es in list(counts_by_i.items()):
                if len(es) <= 2 and i > 0 and (i - 1) in counts_by_i:
                    if all(meta[(l, e)][2] <= i - 1 for e in es):
                        for e in es:
                            row[e] = i - 1

    # Some discrete grids never cross the cap in the penalty search. Pay
    # the smallest marginal distortion per unit of hot traffic removed,
    # preserving the per-expert floors. Infeasible floors are caught by
    # the ledger and exporter using the final integer projection counts.
    if recipe.decode_bpw_cap > 0:
        costs = [projection_units(*p) for p in hull]
        used = sum(stats[l].counts[e] * costs[i] for l, row in idx_sol.items() for e, i in enumerate(row))
        denominator = 6 * max(1, total_counts)
        if used / denominator > recipe.decode_bpw_cap:
            moves = []

            def offer(l, e):
                i = idx_sol[l][e]
                importance, _, floor = meta[l, e]
                count = stats[l].counts[e]
                if i > floor and count:
                    saved = count * (costs[i] - costs[i - 1])
                    heappush(moves, (importance * (epss[i - 1] - epss[i]) / saved, l, e, saved))

            for l, e in meta:
                offer(l, e)
            while moves and used / denominator > recipe.decode_bpw_cap:
                _, l, e, saved = heappop(moves)
                idx_sol[l][e] -= 1
                used -= saved
                offer(l, e)

    k_gu_out = {l: [hull[i][0] for i in idx_sol[l]] for l in range(model.num_layers)}
    k_d_out = {l: [hull[i][1] for i in idx_sol[l]] for l in range(model.num_layers)}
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
    expected = set(range(model.num_layers))
    if (set(k_gu_map) != expected or set(k_d_map) != expected
            or any(type(l) is not int for bank in (k_gu_map, k_d_map) for l in bank)):
        raise ValueError("EXL3 plan does not cover the model layers exactly")
    if recipe.include_drafter and model.drafter_routed_experts:
        if model.drafter_layers < 1 or model.drafter_routed_experts % model.drafter_layers:
            raise ValueError("Unequal drafter expert banks cannot be represented")
        k_to_char(recipe.drafter_expert_k)
    for l in range(model.num_layers):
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


def decode_limit_error(recipe: CandidateRecipe, code_bpw: float) -> str | None:
    """The decode cap applies to the unrounded usage-weighted code payload."""
    cap = recipe.decode_bpw_cap
    if isinstance(cap, bool) or not isfinite(cap) or cap < 0:
        raise ValueError("decode_bpw_cap must be finite and nonnegative")
    if cap and code_bpw > cap:
        return f"decode code rate {code_bpw:.8g} bpw exceeds cap {cap:.8g} bpw"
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

    layers_dict = {}
    hist_2d: Dict[str, int] = {}
    units = 0
    total_exp = 0
    usage_num = usage_den = 0

    for l in range(model.num_layers):
        gu_row = k_gu_map[l]
        kd_row = k_d_map[l]
        k_str = "".join(map(KCHAR.__getitem__, gu_row))
        kd_str = "".join(map(KCHAR.__getitem__, kd_row))
        groups = len(set(zip(k_str, kd_str)))
        if groups > MAX_K_GROUPS:
            raise ValueError(f"EXL3 layer {l} exceeds MAX_K_GROUPS={MAX_K_GROUPS}")
        if door and door.expert_granularity == "per_layer_2d" and groups != 1:
            raise ValueError(f"EXL3 layer {l} requires uniform projection rates on {door.id}")
        entry = {"k": k_str}
        if kd_str != k_str:
            entry["k_down"] = kd_str
        layers_dict[str(l)] = entry

        st = (stats or {}).get(l)
        for e, (gu, kd) in enumerate(zip(gu_row, kd_row)):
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
    if reason := decode_limit_error(recipe, dec_bpw):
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


def allocate_routed_layers_2d(
    recipe: CandidateRecipe,
    model: ModelSpec,
    stats: Dict[int, ExpertLayerStats],
    alpha_per_layer: Optional[Dict[int, float]] = None,
    eps_2d: Optional[Dict[Tuple[float, float], float]] = None,
    eps_table: Optional[Dict[float, float]] = None,
) -> Tuple[Dict[int, List[float]], Dict[int, List[float]]]:
    """Layer-wise 2D Asymmetric SwiGLU (K_gu(l), K_down(l)) convex-hull allocator for engines like stock ExLlamaV3
    where MultiLinear requires uniform K_gu across a layer's gates/ups and uniform K_down across a layer's downs.
    Applies high-bitrate cliff protection (`max_layer_bpw_drop=0.50` when `routed_target_bpw >= 3.55`) so no deep layer
    crosses the 5.2x K_gu=3.0 SwiGLU product cliff, and tempers single-layer sigma=0.10 sensitivity (`gamma=0.22`)."""
    validate_routing_counts(stats, model)
    raw_pairs = list(recipe.allowed_2d_pairs) if recipe.allowed_2d_pairs else [(k, k) for k in sorted(recipe.allowed_k_grid)]
    max_drop = recipe.max_layer_bpw_drop
    if max_drop is None and recipe.routed_target_bpw >= 3.55:
        # Above 4.5 bpw EXL3 has integer-only steps (0.333 / 0.667 bpw), so allow one full asymmetric step (0.68 bpw) below target
        max_drop = 0.68 if recipe.routed_target_bpw >= 4.50 else 0.50
    if max_drop is not None and len(raw_pairs) > 1:
        min_allowed = recipe.routed_target_bpw - max_drop
        guarded = [p for p in raw_pairs if pair_bpw(p[0], p[1]) >= min_allowed - 1e-6]
        if guarded and min(pair_bpw(p[0], p[1]) for p in guarded) <= recipe.routed_target_bpw + 1e-6:
            raw_pairs = guarded

    tbl = distortion_table(recipe, raw_pairs, eps_2d, eps_table)
    hull = lower_convex_hull_2d(raw_pairs, tbl)
    bpws = [pair_bpw(p[0], p[1]) for p in hull]
    epss = [tbl[p] for p in hull]
    raw_alpha = alpha_per_layer or default_v41_alpha(model.num_layers)
    gamma = recipe.alpha_temper_gamma
    if gamma is None:
        gamma = 0.22 if recipe.routed_target_bpw >= 3.55 else 1.0
    alpha = {l: (max(v, 1e-12) ** gamma) for l, v in raw_alpha.items()}

    layer_imp = []
    for l in range(model.num_layers):
        st = stats[l]
        d_ratio = fsum(st.decision_share) / max(fsum(st.tshare), 1e-12)
        fl = 0
        if recipe.include_drafter and l in model.drafter_reads_layers:
            for idx, b in enumerate(bpws):
                if b >= recipe.drafter_Tap_min_k - 1e-6:
                    fl = idx
                    break
        layer_imp.append((l, alpha[l] * (1.0 + 0.15 * min(d_ratio, 3.0)), fl))

    picks = {l: fl for l, _, fl in layer_imp}
    target_sum = recipe.routed_target_bpw * model.num_layers
    cur_sum = fsum(bpws[picks[l]] for l in range(model.num_layers))
    counts = [sum(stats[l].counts) for l in range(model.num_layers)]
    costs = [projection_units(*p) for p in hull]
    used = sum(counts[l] * costs[i] for l, i in picks.items())
    denominator = 6 * max(1, sum(counts))

    while cur_sum < target_sum - 1e-6:
        best_gain = -1.0
        best_l = None
        for l, imp, _ in layer_imp:
            i = picks[l]
            if i + 1 >= len(hull):
                continue
            db = bpws[i + 1] - bpws[i]
            if cur_sum + db > target_sum + 1e-6:
                continue
            next_used = used + counts[l] * (costs[i + 1] - costs[i])
            if recipe.decode_bpw_cap > 0 and next_used / denominator > recipe.decode_bpw_cap:
                continue
            slope = imp * (epss[i] - epss[i + 1]) / max(db, 1e-12)
            if slope > best_gain:
                best_gain = slope
                best_l = l
        if best_l is None:
            break
        db = bpws[picks[best_l] + 1] - bpws[picks[best_l]]
        used += counts[best_l] * (costs[picks[best_l] + 1] - costs[picks[best_l]])
        picks[best_l] += 1
        cur_sum += db

    E = model.num_routed_experts
    k_gu_out = {l: [hull[picks[l]][0]] * E for l in range(model.num_layers)}
    k_d_out = {l: [hull[picks[l]][1]] * E for l in range(model.num_layers)}
    return k_gu_out, k_d_out
