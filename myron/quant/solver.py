from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Dict, List, Optional, Tuple

from .adapters import memra
from .allocator import (KCHAR, MAX_K_GROUPS, LayerBudgetError, allocate_routed_experts_2d, allocate_routed_layers_2d,
                        default_v41_alpha, k_to_char, sensitivity_exponent, synthetic_calibration_stats,
                        validate_routing_counts)
from .contracts import ByteAndSpeedLedger, CandidateRecipe, Constraints, DoorSpec, ExpertLayerStats, ModelSpec
from .ledger import (GIB, dense_resident_bytes, drafter_bytes, evaluate_recipe, exl3_bank_error, head_resident_bytes,
                     kv_resident_gib, lookup_placement, routed_overhead_bpw, runtime_scratch_gib)

MAX_EXL3_K = 8.0
DEFAULT_CONSTRAINTS = Constraints()


@dataclass
class SolverHistoryRound:
    round_idx: int
    evaluated: int
    feasible: int
    pareto_count: int
    best_kl: Optional[float]
    best_tok_s: Optional[float]
    best_balanced_name: Optional[str]


@dataclass
class SolverResult:
    door: DoorSpec
    model: ModelSpec
    rounds: List[SolverHistoryRound]
    pareto_frontier: List[Tuple[CandidateRecipe, ByteAndSpeedLedger]]
    all_evaluated: List[Tuple[CandidateRecipe, ByteAndSpeedLedger]]
    recommended: Optional[Tuple[CandidateRecipe, ByteAndSpeedLedger]]


def mark_pareto(pairs: List[Tuple[CandidateRecipe, ByteAndSpeedLedger]]) -> List[Tuple[CandidateRecipe, ByteAndSpeedLedger]]:
    """Sweep in increasing distortion order. Round for display only."""
    def order(item):
        rec, led = item
        return (led.est_kl_proxy, -led.est_tok_s_with_spec, led.total_resident_gib_per_rank,
                rec.encoder_sauce == "stock", rec.name)

    for _, led in pairs:
        led.pareto_optimal = False
    pareto = []
    for rec, led in sorted((item for item in pairs if item[1].feasible), key=order):
        if not pareto or led.est_tok_s_with_spec > pareto[-1][1].est_tok_s_with_spec:
            led.pareto_optimal = True
            pareto.append((rec, led))
    return pareto


def estimate_cliff_routed_bpw(
    door: DoorSpec,
    model: ModelSpec,
    scheme: str = "exl3",
    dense_k: float = 5.0,
    wo_a_k: float = 5.0,
    head_k: float = 6.0,
    include_drafter: Optional[bool] = None,
    drafter_dense_k: float = 5.0,
    drafter_expert_k: Optional[float] = None,
    offload_embed_host: Optional[bool] = None,
    offload_engram_nvme: bool = True,
    drop_vision_tower: bool = True,
) -> float:
    """Estimate available EXL3 code bits, clipped to the supported grid."""
    door = memra.resolve(door, model)
    native = door.executor == "memra"
    if include_drafter is None:
        include_drafter = door.verify_tokens > 1 if native else True
    if offload_embed_host is None:
        offload_embed_host = native
    if native and (include_drafter != (door.verify_tokens > 1) or not offload_embed_host
                   or not offload_engram_nvme or not drop_vision_tower or head_k not in range(3, 9)
                   or dense_k not in memra.MATRIX_RATES):
        raise ValueError("unsupported Memra target or drafter placement")
    if scheme != "exl3" or scheme not in door.allowed_schemes:
        raise ValueError(f"No EXL3 rate search for {scheme} on {door.id}")
    if not model.is_moe or model.total_routed_params <= 0:
        return 4.0
    tp = float(door.tp_ranks)
    ov_bpw = routed_overhead_bpw(door, model)

    dense_bytes = dense_resident_bytes(door, model, dense_k, wo_a_k, drop_vision_tower)
    embed_bytes, _, _ = lookup_placement(door, model, offload_embed_host, offload_engram_nvme, include_drafter)
    head_bytes = head_resident_bytes(door, model, head_k)

    draft_resident = 0.0
    if include_drafter:
        expert_k = model.default_drafter_expert_k if drafter_expert_k is None else drafter_expert_k
        if native and not model.block_draft:
            memra.check_mtp_rates(drafter_dense_k, expert_k)
        draft_resident, _ = drafter_bytes(door, model, drafter_dense_k, expert_k, ov_bpw, head_bytes)

    kv_gib_rank = kv_resident_gib(door, model, include_drafter)

    runtime_scratch_gib_rank = runtime_scratch_gib(door, model, include_drafter)
    fixed_gib_rank = ((dense_bytes + embed_bytes + head_bytes + draft_resident) / tp) / GIB + kv_gib_rank + runtime_scratch_gib_rank
    avail_routed_gib_rank = door.max_resident_model_gib_per_rank - fixed_gib_rank
    avail_routed_bytes_total = avail_routed_gib_rank * GIB * tp
    floor = 3.0 if native else 1.5
    raw_bpw = (avail_routed_bytes_total * 8.0 / float(model.total_routed_params)) - ov_bpw
    return max(floor, min(MAX_EXL3_K, raw_bpw))


def minimum_projection_pair(door: DoorSpec, constraints: Constraints) -> tuple[float, float]:
    """Cheapest compact target pair permitted by the resolved executor and matrix floors."""
    rates = sorted(k for k in KCHAR if door.executor != "memra" or k in memra.MATRIX_RATES)

    def first(floor):
        return next(k for k in rates if floor is None or k >= floor)

    return first(constraints.min_gate_up_k), first(constraints.min_down_k)


def _seed_dense_candidates_for_door(
    door: DoorSpec,
    model: ModelSpec,
) -> list[CandidateRecipe]:
    """Generate Round-0 dense quantization candidates sweeping backbone, wo_a, head, and placement tiers."""
    scheme = "exl3"
    off_embed_default = door.host_ram_offload_gib > 4.0
    inc_drafter = door.verify_tokens > 1 and model.drafter_layers > 0
    seeds: list[CandidateRecipe] = [
        CandidateRecipe(
            name="ctrl_dense_bf16head_d8h16",
            scheme=scheme,
            routed_target_bpw=0.0,
            decode_bpw_cap=0.0,
            allowed_k_grid=(8.0,),
            dense_k=8.0,
            wo_a_k=8.0,
            head_k=16.0,
            drafter_dense_k=8.0,
            drafter_expert_k=0.0,
            super_expert_energy_share=0.0,
            super_expert_min_k=4.0,
            rtaq_top_fraction=0.0,
            rtaq_min_k=4.0,
            drafter_Tap_min_k=4.0,
            k_bucket_penalty=0.0,
            offload_embed_host=False,
            drop_vision_tower=False,
            include_drafter=inc_drafter,
        ),
        CandidateRecipe(
            name="ctrl_dense_4bpw_d4h6",
            scheme=scheme,
            routed_target_bpw=0.0,
            decode_bpw_cap=0.0,
            allowed_k_grid=(4.0,),
            dense_k=4.0,
            wo_a_k=5.0 if model.wo_a_params_per_layer > 0 else 4.0,
            head_k=6.0,
            drafter_dense_k=5.0,
            drafter_expert_k=0.0,
            super_expert_energy_share=0.0,
            super_expert_min_k=4.0,
            rtaq_top_fraction=0.0,
            rtaq_min_k=4.0,
            drafter_Tap_min_k=4.0,
            k_bucket_penalty=0.0,
            offload_embed_host=off_embed_default,
            drop_vision_tower=True,
            include_drafter=inc_drafter,
        ),
    ]
    embed_opts = (False, True) if door.host_ram_offload_gib > 0.0 else (False,)
    vis_opts = (True, False) if model.vision_bytes_bf16 > 0 else (True,)
    for dense_k in (2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0):
        wo_opts = sorted({dense_k, max(5.0, dense_k)}) if model.wo_a_params_per_layer > 0 else [dense_k]
        for wo_a_k in wo_opts:
            for head_k in (4.0, 5.0, 6.0, 8.0, 16.0):
                for off_e in embed_opts:
                    for drop_v in vis_opts:
                        tag = f"r0_dense_d{dense_k:g}_w{wo_a_k:g}_h{int(head_k)}"
                        if off_e:
                            tag += "_hostemb"
                        if not drop_v:
                            tag += "_vis"
                        seeds.append(
                            CandidateRecipe(
                                name=tag,
                                scheme=scheme,
                                routed_target_bpw=0.0,
                                decode_bpw_cap=0.0,
                                allowed_k_grid=(dense_k,),
                                encoder_sauce="swiglu_2hess_gptaq",
                                dense_k=dense_k,
                                wo_a_k=wo_a_k,
                                head_k=head_k,
                                drafter_dense_k=max(4.0, min(8.0, dense_k)),
                                drafter_expert_k=0.0,
                                super_expert_energy_share=0.0,
                                super_expert_min_k=4.0,
                                rtaq_top_fraction=0.0,
                                rtaq_min_k=4.0,
                                drafter_Tap_min_k=4.0,
                                k_bucket_penalty=0.0,
                                offload_embed_host=off_e,
                                drop_vision_tower=drop_v,
                                include_drafter=inc_drafter,
                            )
                        )
    return seeds


def seed_candidates_for_door(door: DoorSpec, model: ModelSpec, *,
                             constraints: Constraints = DEFAULT_CONSTRAINTS) -> List[CandidateRecipe]:
    """Generate hardware- and model-general Round-0 candidates centered around the analytical VRAM cliff."""
    door = memra.resolve(constraints.bind(door), model)
    native = door.executor == "memra"
    if "exl3" not in door.allowed_schemes:
        raise ValueError(f"No EXL3 rate search for {door.id}; use a checkpoint capacity plan")
    if not model.is_moe or model.total_routed_params <= 0:
        return _seed_dense_candidates_for_door(door, model)
    scheme = "exl3"
    off_embed = native or door.host_ram_offload_gib > 4.0
    inc_drafter = door.verify_tokens > 1 and model.drafter_layers > 0

    ref_cliff = estimate_cliff_routed_bpw(
        door, model, scheme=scheme, dense_k=5.0, wo_a_k=5.0, head_k=6.0,
        include_drafter=inc_drafter, offload_embed_host=off_embed,
    )
    # A low traffic cap can require a cheaper grid even on a roomy card.
    # Leave room to give cold experts more bits than the hot ones.
    rate_limit = min(constraints.max_routed_bpw or MAX_EXL3_K, constraints.max_decode_bpw or MAX_EXL3_K)
    speed_search = constraints.objective == "speed" or constraints.min_est_tok_s is not None
    grid_cliff = min(ref_cliff, rate_limit)

    # First 2 entries are always control baselines for clean CLI audit comparison
    if native:
        seeds = [
            CandidateRecipe(
                name=f"ctrl_memra_k{rate}_d8h6", scheme=scheme,
                routed_target_bpw=float(rate), decode_bpw_cap=float(rate),
                allowed_k_grid=(float(rate),), dense_k=8.0, wo_a_k=8.0, head_k=6.0,
                drafter_dense_k=8.0, drafter_expert_k=model.default_drafter_expert_k,
                super_expert_energy_share=0.0, super_expert_min_k=3.0,
                rtaq_top_fraction=0.0, rtaq_min_k=3.0, drafter_Tap_min_k=3.0,
                k_bucket_penalty=0.0, offload_embed_host=True, include_drafter=inc_drafter,
            ) for rate in (3, 4)
        ]
    elif ref_cliff < 3.40:
        seeds: List[CandidateRecipe] = [
            CandidateRecipe(
                name="ctrl_pixelml_uncalib_3.00bpw",
                scheme=scheme,
                routed_target_bpw=3.00,
                decode_bpw_cap=0.0,
                allowed_k_grid=(3.0,),
                dense_k=8.0,
                wo_a_k=8.0,
                head_k=16.0,
                drafter_dense_k=8.0,
                drafter_expert_k=4.0,
                super_expert_energy_share=0.0,
                super_expert_min_k=3.0,
                rtaq_top_fraction=0.0,
                rtaq_min_k=3.0,
                drafter_Tap_min_k=3.0,
                k_bucket_penalty=0.0,
                drop_vision_tower=False,
                include_drafter=inc_drafter,
            ),
            CandidateRecipe(
                name="ctrl_v3_recipe_2.70bpw",
                scheme=scheme,
                routed_target_bpw=2.70,
                decode_bpw_cap=2.88,
                allowed_k_grid=(2.0, 3.0, 4.0, 5.0),
                dense_k=4.0,
                wo_a_k=5.0,
                head_k=4.0,
                drafter_dense_k=5.0,
                drafter_expert_k=3.0,
                super_expert_energy_share=0.15,
                super_expert_min_k=5.0,
                rtaq_top_fraction=0.0,
                rtaq_min_k=3.0,
                drafter_Tap_min_k=3.0,
                k_bucket_penalty=0.0,
                drop_vision_tower=True,
                include_drafter=inc_drafter,
            ),
        ]
    else:
        ctrl_hi = min(5.0, round(ref_cliff + 0.18, 2))
        seeds = [
            CandidateRecipe(
                name=f"ctrl_uncalib_bf16head_{ctrl_hi:.2f}bpw",
                scheme=scheme,
                routed_target_bpw=ctrl_hi,
                decode_bpw_cap=0.0,
                allowed_k_grid=(4.0,) if abs(ctrl_hi - 4.0) < 0.25 else (2.0, 3.0, 4.0, 5.0),
                dense_k=8.0,
                wo_a_k=8.0,
                head_k=16.0,
                drafter_dense_k=8.0,
                drafter_expert_k=4.0,
                super_expert_energy_share=0.0,
                super_expert_min_k=4.0,
                rtaq_top_fraction=0.0,
                rtaq_min_k=4.0,
                drafter_Tap_min_k=4.0,
                k_bucket_penalty=0.0,
                offload_embed_host=False,
                drop_vision_tower=False,
                include_drafter=inc_drafter,
            ),
            CandidateRecipe(
                name="ctrl_uniform_1d_4.00bpw_d5h6",
                scheme=scheme,
                routed_target_bpw=4.00,
                decode_bpw_cap=4.00,
                allowed_k_grid=(4.0,),
                dense_k=5.0,
                wo_a_k=5.0,
                head_k=6.0,
                drafter_dense_k=4.0,
                drafter_expert_k=4.0,
                super_expert_energy_share=0.0,
                super_expert_min_k=4.0,
                rtaq_top_fraction=0.0,
                rtaq_min_k=4.0,
                drafter_Tap_min_k=4.0,
                k_bucket_penalty=0.0,
                offload_embed_host=off_embed,
                drop_vision_tower=True,
                include_drafter=inc_drafter,
            ),
        ]

    if door.expert_granularity == "per_layer_2d":
        asym_hull = (
            (2.0, 2.0), (2.0, 3.0), (3.0, 3.0), (3.0, 4.0),
            (3.5, 3.5), (3.5, 4.0), (3.5, 5.0), (4.0, 4.0), (4.0, 5.0),
            (5.0, 5.0), (5.0, 6.0), (6.0, 6.0), (6.0, 7.0), (7.0, 7.0), (7.0, 8.0), (8.0, 8.0),
        )
        if grid_cliff >= 4.80:
            int_grid = half_grid = (4.0, 5.0, 6.0, 7.0, 8.0)
        elif grid_cliff >= 3.35:
            int_grid = (3.0, 4.0, 5.0)
            half_grid = (3.0, 3.5, 4.0, 5.0)
        else:
            int_grid = (2.0, 3.0, 4.0, 5.0)
            half_grid = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0)
        if native:
            # The compact codec supports only 3.5 of Memra's half steps.
            int_grid = tuple(k for k in int_grid if k in memra.MATRIX_RATES)
            half_grid = tuple(k for k in half_grid if k in memra.MATRIX_RATES)
            asym_hull = tuple(p for p in asym_hull if set(p) <= memra.MATRIX_RATES)
        super_share = 0.0
    else:
        asym_hull = ((2.0, 2.0), (2.0, 3.0), (3.0, 3.0), (3.0, 4.0), (4.0, 4.0), (4.0, 5.0), (5.0, 5.0))
        int_grid = (2.0, 3.0, 4.0, 5.0)
        half_grid = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0)
        if grid_cliff >= 4.8:
            int_grid = half_grid = (4.0, 5.0, 6.0, 7.0, 8.0)
            # Eight grouped launches is the plugin limit; keep all five
            # symmetric rates and three asymmetric steps on the high grid.
            asym_hull = ((4.0, 4.0), (4.0, 5.0), (5.0, 5.0), (5.0, 6.0),
                         (6.0, 6.0), (7.0, 7.0), (7.0, 8.0), (8.0, 8.0))
        super_share = 0.15

    # The sampled staircase may omit the cheapest pair satisfying two
    # independent floors, e.g. (4, 3) at a cap of 11/3. Include that
    # endpoint even when the memory cliff is far above it.
    floor_rate = None
    low_hull = None
    if constraints.min_gate_up_k is not None or constraints.min_down_k is not None:
        gu, down = minimum_projection_pair(door, constraints)
        floor_rate = (2 * gu + down) / 3
        # Lift the *generated* ladder so it still has steps for protected
        # experts. Never add new choices to a caller-supplied recipe.
        asym_hull = tuple(dict.fromkeys((max(g, gu), max(d, down)) for g, d in asym_hull))
        if (gu, down) not in asym_hull:
            if door.expert_granularity == "per_expert" and len(asym_hull) == MAX_K_GROUPS:
                # Retain the full high grid at its original budgets. Below
                # its first point, trade the last intermediate step for the
                # floor, keeping the maximum for protected experts.
                low_hull = ((gu, down), *asym_hull[:-2], asym_hull[-1])
            else:
                asym_hull = ((gu, down), *asym_hull)

    # Reconstructed dense projections cost the same in BF16 at every rate.
    dh_tiers = (tuple((8.0, float(k)) for k in range(3, 9)) if native else
                ((4.0, 5.0), (5.0, 6.0), (8.0, 6.0), (8.0, 8.0)))
    lower = 3.0 if native else 2.0
    if speed_search:
        if door.expert_granularity == "per_layer_2d":
            int_grid = tuple(sorted(set(int_grid) | {lower, 3.0}))
            half_grid = tuple(sorted(set(half_grid) | set(int_grid) | {3.5}))
        elif grid_cliff >= 4.8:
            int_grid = half_grid = (2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)
    for dense_k, head_k in dh_tiers:
        wo_a_k = max(5.0, dense_k) if model.wo_a_params_per_layer > 0 else dense_k
        cliff_b = estimate_cliff_routed_bpw(
            door, model, scheme=scheme, dense_k=dense_k, wo_a_k=wo_a_k, head_k=head_k,
            include_drafter=inc_drafter, offload_embed_host=off_embed,
        )
        bpw_offsets = (-0.24, -0.14, -0.07, -0.03, -0.005, 0.03)
        ceiling = min(cliff_b, constraints.max_routed_bpw or MAX_EXL3_K)
        bpw_points = {round(max(3.0 if native else 2.05, min(MAX_EXL3_K, ceiling + off)), 3)
                      for off in bpw_offsets}
        if rate_limit < cliff_b:
            bpw_points.add(max(lower, rate_limit))
        if floor_rate is not None:
            bpw_points.add(floor_rate)
        if speed_search:
            # The memory cliff alone systematically misses faster, smaller plans.
            bpw_points.update(k / 2 for k in range(int(lower * 2), 10) if k / 2 <= ceiling)
        # When memory ceases to bind, retain the lower-rate bandwidth choices.
        # Each anchor uses the same dense/head policy as its higher-rate peers.
        if cliff_b > 5:
            for rate in (4, 5, 6, 7):
                if rate > cliff_b - 0.24:
                    continue
                seeds.append(replace(
                    seeds[1], name=f"anchor_{rate}b_d{int(dense_k)}h{int(head_k)}",
                    routed_target_bpw=float(rate), decode_bpw_cap=float(rate),
                    allowed_k_grid=(float(rate),), encoder_sauce="swiglu_2hess_gptaq",
                    dense_k=dense_k, wo_a_k=wo_a_k, head_k=head_k, drafter_dense_k=8.0 if native else 5.0,
                    drafter_expert_k=model.default_drafter_expert_k, offload_embed_host=off_embed,
                ))
        for bpw in sorted(bpw_points):
            ladder = asym_hull
            if low_hull and bpw < (2 * asym_hull[0][0] + asym_hull[0][1]) / 3:
                ladder = low_hull
            for rtaq_frac in ((0.0,) if door.expert_granularity == "per_layer_2d" else (0.0, 0.02)):
                for grid_tag, grid, pairs2d, sauce in (
                    ("int1D", int_grid, None, "stock"),
                    ("asym2D_sauce", half_grid if door.expert_granularity == "per_layer_2d" else int_grid, ladder, "swiglu_2hess_gptaq"),
                    ("halfK", half_grid, None, "stock"),
                ):
                    if grid_tag == "halfK" and (half_grid == int_grid or
                            (rtaq_frac == 0.0 and door.expert_granularity != "per_layer_2d")):
                        continue
                    seeds.append(
                        CandidateRecipe(
                            name=f"r0_{bpw:.3f}b_d{int(dense_k)}h{int(head_k)}_rtaq{int(rtaq_frac*100)}_{grid_tag}",
                            scheme=scheme,
                            routed_target_bpw=bpw,
                            decode_bpw_cap=round(bpw + 0.18, 3),
                            allowed_k_grid=grid,
                            allowed_2d_pairs=pairs2d,
                            encoder_sauce=sauce,
                            dense_k=dense_k,
                            wo_a_k=wo_a_k,
                            head_k=head_k,
                            drafter_dense_k=8.0 if native else 5.0,
                            drafter_expert_k=model.default_drafter_expert_k,
                            super_expert_energy_share=super_share,
                            super_expert_min_k=5.0 if super_share > 0 else 4.0,
                            rtaq_top_fraction=rtaq_frac,
                            rtaq_min_k=3.66 if grid_cliff >= 3.5 else 3.33,
                            drafter_Tap_min_k=3.5 if grid_cliff >= 3.5 else 3.0,
                            k_bucket_penalty=1.0,
                            offload_embed_host=off_embed,
                            drop_vision_tower=True,
                            include_drafter=inc_drafter,
                        )
                    )
    if constraints.min_gate_up_k is not None or constraints.min_down_k is not None:
        seeds = [replace(s, min_gate_up_k=constraints.min_gate_up_k, min_down_k=constraints.min_down_k)
                 for s in seeds]
    return seeds


class RecursiveQuantSolver:
    """Search candidate rates near the estimated memory ceiling, then refine the observed frontier."""

    def __init__(
        self,
        door: DoorSpec,
        model: ModelSpec,
        stats: Optional[Dict[int, ExpertLayerStats]] = None,
        alpha_per_layer: Optional[Dict[int, float]] = None,
        eps_table: Optional[Dict[float, float]] = None,
        eps_2d: Optional[Dict[Tuple[float, float], float]] = None,
        *,
        constraints: Constraints = DEFAULT_CONSTRAINTS,
        alpha_temper_gamma: Optional[float] = None,
    ):
        self.constraints = constraints
        self.door = memra.resolve(constraints.bind(door), model)
        self.model = model
        if alpha_temper_gamma is not None and (
                type(alpha_temper_gamma) not in (int, float) or not 0 <= alpha_temper_gamma <= 1):
            raise ValueError("alpha exponent must be between 0 and 1")
        self.alpha_temper_gamma = alpha_temper_gamma
        self.stats = synthetic_calibration_stats(model) if stats is None else stats
        self.alpha = default_v41_alpha(model.num_layers) if alpha_per_layer is None else alpha_per_layer
        self.eps_table = eps_table
        self.eps_2d = eps_2d
        self._validate_calibration()

    def _validate_calibration(self):
        layers = set(range(self.model.num_layers))
        validate_routing_counts(self.stats, self.model)
        if set(self.alpha) != layers or any(type(l) is not int for l in self.alpha):
            raise ValueError("sensitivity must cover exactly the model layers")

        def valid(x):
            return not isinstance(x, bool) and isfinite(x) and x >= 0

        if not all(map(valid, self.alpha.values())) or not any(self.alpha.values()):
            raise ValueError("invalid layer sensitivities")
        for layer, row in self.stats.items():
            vectors = (row.tshare, row.out_energy, row.decision_share)
            if (any(len(v) != self.model.num_routed_experts or not all(map(valid, v)) for v in vectors)
                    or not any(row.tshare)):
                raise ValueError(f"invalid expert statistics for layer {layer}")
        for table, width in ((self.eps_table, 1), (self.eps_2d, 2)):
            if table is None:
                continue
            if not table or not all(map(valid, table.values())):
                raise ValueError("expected finite nonnegative distortions")
            for key in table:
                pair = (key,) if width == 1 else key
                if not isinstance(pair, tuple) or len(pair) != width:
                    raise ValueError("invalid distortion table rate")
                for rate in pair:
                    k_to_char(rate)

    def _bounded(self, rec: CandidateRecipe) -> CandidateRecipe:
        """Constrain the allocator itself, including offspring of a Pareto point."""
        changes = {}
        for key in ("min_gate_up_k", "min_down_k"):
            floor = getattr(self.constraints, key)
            if floor is not None and (getattr(rec, key) is None or getattr(rec, key) < floor):
                changes[key] = floor
        gamma = self.alpha_temper_gamma
        if gamma is None:
            gamma = sensitivity_exponent(rec, self.model, layerwise=self.door.expert_granularity == "per_layer_2d")
        if rec.alpha_temper_gamma != gamma:
            changes["alpha_temper_gamma"] = gamma
        stored, hot = rec.routed_target_bpw, rec.decode_bpw_cap
        if self.constraints.max_routed_bpw is not None:
            stored = min(stored, self.constraints.max_routed_bpw)
        if self.constraints.max_decode_bpw is not None:
            hot = min(hot or MAX_EXL3_K, self.constraints.max_decode_bpw)
        if (stored, hot) != (rec.routed_target_bpw, rec.decode_bpw_cap):
            changes.update(routed_target_bpw=stored, decode_bpw_cap=hot)
        return replace(rec, **changes) if changes else rec

    def _eval_one(self, rec: CandidateRecipe) -> Tuple[CandidateRecipe, ByteAndSpeedLedger]:
        rec = self._bounded(rec)
        if self.model.is_moe and rec.per_layer_k is None:
            alloc_fn = allocate_routed_layers_2d if self.door.expert_granularity == "per_layer_2d" else allocate_routed_experts_2d
            try:
                k_gu, k_d = alloc_fn(rec, self.model, self.stats, self.alpha, self.eps_2d, self.eps_table)
            except LayerBudgetError as exc:
                # Keep rejected seeds in the audit without inventing an
                # executable assignment or aborting unrelated candidates.
                estimate = rec
                if self.door.executor == "memra" and rec.routed_target_bpw < 3:
                    estimate = replace(rec, routed_target_bpw=3.0)
                led = evaluate_recipe(estimate, self.door, self.model, self.stats, self.alpha, self.eps_table, self.eps_2d)
                led.feasible = False
                led.prune_reasons.append(str(exc))
                return rec, led
            rec = replace(rec, per_layer_k=k_gu, per_layer_k_down=k_d)
        led = evaluate_recipe(rec, self.door, self.model, self.stats, self.alpha, self.eps_table, self.eps_2d)
        floor = self.constraints.min_est_tok_s
        if floor is not None and led.est_tok_s_with_spec < floor:
            led.feasible = False
            led.prune_reasons.append(f"estimated {led.est_tok_s_with_spec:.6g} tok/s below minimum {floor:g}")
        return rec, led

    def solve(self, max_rounds: int = 3) -> SolverResult:
        if max_rounds < 1:
            raise ValueError("max_rounds must be positive")
        if "exl3" in self.door.allowed_schemes and exl3_bank_error(self.door, self.model):
            return SolverResult(self.door, self.model, [], [], [], None)
        seen_keys = set()
        evaluated: List[Tuple[CandidateRecipe, ByteAndSpeedLedger]] = []
        history: List[SolverHistoryRound] = []

        def sig(r: CandidateRecipe) -> Tuple:
            return (
                r.scheme,
                r.routed_target_bpw,
                r.decode_bpw_cap,
                r.allowed_k_grid,
                r.allowed_2d_pairs,
                r.encoder_sauce,
                r.dense_k,
                r.wo_a_k,
                r.head_k,
                r.rtaq_top_fraction,
                r.rtaq_min_k,
                r.super_expert_energy_share,
                r.super_expert_min_k,
                r.k_bucket_penalty,
                r.offload_embed_host,
                r.offload_engram_nvme,
                r.drop_vision_tower,
                r.include_drafter,
                r.drafter_dense_k,
                r.drafter_expert_k,
                r.drafter_Tap_min_k,
                r.alpha_temper_gamma,
                r.max_layer_bpw_drop,
                r.min_gate_up_k,
                r.min_down_k,
            )

        queue = seed_candidates_for_door(self.door, self.model, constraints=self.constraints)

        for r_idx in range(max_rounds):
            round_eval = 0
            for cand in queue:
                cand = self._bounded(cand)
                key = sig(cand)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                evaluated.append(self._eval_one(cand))
                round_eval += 1

            pareto = mark_pareto(evaluated)
            feas = [x for x in evaluated if x[1].feasible]

            best_kl = min((x[1].est_kl_proxy for x in feas), default=None)
            best_spd = max((x[1].est_tok_s_with_spec for x in feas), default=None)
            rec_pick = self._pick_balanced(pareto)

            history.append(
                SolverHistoryRound(
                    round_idx=r_idx,
                    evaluated=round_eval,
                    feasible=len(feas),
                    pareto_count=len(pareto),
                    best_kl=best_kl,
                    best_tok_s=best_spd,
                    best_balanced_name=rec_pick[0].name if rec_pick else None,
                )
            )

            if r_idx + 1 >= max_rounds or not pareto or not self.model.is_moe:
                break

            step_bpw = 0.025 / (2 ** r_idx)
            next_queue: List[CandidateRecipe] = []
            parents = pareto if len(pareto) <= 6 else [pareto[round(i * (len(pareto) - 1) / 5)] for i in range(6)]
            for p_rec, _ in parents:
                if len(p_rec.allowed_k_grid) == 1 and not p_rec.allowed_2d_pairs:
                    continue
                for delta_b in (-step_bpw, step_bpw, 2 * step_bpw):
                    nb = round(p_rec.routed_target_bpw + delta_b, 4)
                    if nb < (3.0 if self.door.executor == "memra" else 2.0) or nb > MAX_EXL3_K:
                        continue
                    layerwise = self.door.expert_granularity == "per_layer_2d"
                    for d_cap_off in (-0.04, 0.02, 0.08):
                        for rtaq_f in ((0.0,) if layerwise else (p_rec.rtaq_top_fraction, 0.025)):
                            tag = "asym2D" if p_rec.allowed_2d_pairs else ("halfK" if 2.5 in p_rec.allowed_k_grid or 3.5 in p_rec.allowed_k_grid else "int1D")
                            next_queue.append(
                                replace(
                                    p_rec,
                                    name=f"r{r_idx+1}_{nb:.4f}b_cap{nb+d_cap_off+0.12:.4f}_d{int(p_rec.dense_k)}h{int(p_rec.head_k)}_rtaq{int(rtaq_f*1000)}pm_{tag}",
                                    routed_target_bpw=nb,
                                    decode_bpw_cap=round(nb + d_cap_off + 0.12, 4),
                                    rtaq_top_fraction=rtaq_f,
                                    per_layer_k=None,
                                    per_layer_k_down=None,
                                )
                            )
            queue = next_queue
            if not queue:
                break

        final_pareto = pareto
        if final_pareto and self.constraints.objective in ("quality", "speed"):
            recommended = final_pareto[0 if self.constraints.objective == "quality" else -1]
        else:
            recommended = self._pick_balanced(final_pareto)
        return SolverResult(
            door=self.door,
            model=self.model,
            rounds=history,
            pareto_frontier=final_pareto,
            all_evaluated=evaluated,
            recommended=recommended,
        )

    def _pick_balanced(
        self, pareto: List[Tuple[CandidateRecipe, ByteAndSpeedLedger]]
    ) -> Optional[Tuple[CandidateRecipe, ByteAndSpeedLedger]]:
        if not pareto:
            return None
        if len(pareto) == 1:
            return pareto[0]
        import math
        log_kls = [math.log(max(x[1].est_kl_proxy, 1e-9)) for x in pareto]
        spds = [x[1].est_tok_s_with_spec for x in pareto]
        lkl_lo, lkl_span = min(log_kls), max(1e-9, max(log_kls) - min(log_kls))
        sp_hi, sp_span = max(spds), max(1e-9, max(spds) - min(spds))

        def score(item: Tuple[CandidateRecipe, ByteAndSpeedLedger]) -> float:
            norm_kl = (math.log(max(item[1].est_kl_proxy, 1e-9)) - lkl_lo) / lkl_span
            norm_sp_loss = (sp_hi - item[1].est_tok_s_with_spec) / sp_span
            return 0.78 * norm_kl + 0.22 * norm_sp_loss

        return min(pareto, key=score)
