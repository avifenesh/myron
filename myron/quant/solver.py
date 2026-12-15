from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

from .allocator import allocate_routed_experts_2d, allocate_routed_layers_2d, default_v41_alpha, synthetic_calibration_stats
from .contracts import ByteAndSpeedLedger, CandidateRecipe, DoorSpec, ExpertLayerStats, ModelSpec
from .ledger import GIB, evaluate_recipe, exl3_overhead_bpw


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
    feas = [(rec, led) for rec, led in pairs if led.feasible]
    # Deduplicate exact (KL, tok/s) ties by keeping the lowest-VRAM (then lexicographically first) recipe
    dedup: Dict[Tuple[float, float], Tuple[CandidateRecipe, ByteAndSpeedLedger]] = {}
    for rec, led in feas:
        led.pareto_optimal = False
        k_tie = (round(led.est_kl_proxy, 9), round(led.est_tok_s_with_spec, 3))
        prev = dedup.get(k_tie)
        if prev is None or (0 if rec.encoder_sauce != 'stock' else 1, led.total_resident_gib_per_rank, rec.name) < (0 if prev[0].encoder_sauce != 'stock' else 1, prev[1].total_resident_gib_per_rank, prev[0].name):
            dedup[k_tie] = (rec, led)
    uniq = list(dedup.values())

    pareto: List[Tuple[CandidateRecipe, ByteAndSpeedLedger]] = []
    for rec, led in uniq:
        dominated = any(
            o_led is not led
            and o_led.est_kl_proxy <= led.est_kl_proxy + 1e-9
            and o_led.est_tok_s_with_spec >= led.est_tok_s_with_spec - 1e-9
            and (o_led.est_kl_proxy < led.est_kl_proxy - 1e-9 or o_led.est_tok_s_with_spec > led.est_tok_s_with_spec + 1e-9)
            for _, o_led in uniq
        )
        led.pareto_optimal = not dominated
        if not dominated:
            pareto.append((rec, led))
    pareto.sort(key=lambda x: x[1].est_kl_proxy)
    return pareto


def estimate_cliff_routed_bpw(
    door: DoorSpec,
    model: ModelSpec,
    scheme: str = "exl3",
    dense_k: float = 5.0,
    wo_a_k: float = 5.0,
    head_k: float = 6.0,
    include_drafter: bool = True,
    drafter_dense_k: float = 5.0,
    drafter_expert_k: float = 3.0,
    offload_embed_host: bool = False,
    offload_engram_nvme: bool = True,
    drop_vision_tower: bool = True,
) -> float:
    """Analytically compute the routed-expert bits-per-weight ceiling that exactly meets `door.max_resident_model_gib_per_rank`."""
    if not model.is_moe or model.total_routed_params <= 0:
        return 4.0
    tp = float(door.tp_ranks)
    ov_bpw = exl3_overhead_bpw(model.hidden_size, model.moe_interm_size) if scheme == "exl3" else 0.50

    dense_bytes = (
        model.num_layers * model.dense_params_per_layer * ((dense_k + 0.08) / 8.0)
        + model.num_layers * model.wo_a_params_per_layer * ((wo_a_k + 0.08) / 8.0)
        + model.norm_gate_params * 2.0
    )
    if not drop_vision_tower:
        dense_bytes += model.vision_bytes_bf16

    embed_bytes = 0.0 if (offload_embed_host and door.host_ram_offload_gib > 0) else (model.embed_params * 2.0)
    if model.engram_or_ple_bytes_fp8 > 0:
        if getattr(model, "lookup_table_mode", "nvme_mmap") == "cpu_ram":
            if door.host_ram_offload_gib * GIB < model.engram_or_ple_bytes_fp8:
                embed_bytes += model.engram_or_ple_bytes_fp8
        elif offload_engram_nvme and door.nvme_mmap_allowed:
            embed_bytes += 96 * 1024 * 1024
        elif door.host_ram_offload_gib * GIB < model.engram_or_ple_bytes_fp8:
            embed_bytes += model.engram_or_ple_bytes_fp8
    head_bytes = model.head_params * ((head_k + 0.06) / 8.0)

    drafter_bytes = 0.0
    if include_drafter and model.drafter_layers > 0:
        drafter_bytes = (
            model.drafter_dense_params * ((drafter_dense_k + 0.08) / 8.0)
            + model.drafter_routed_experts * model.drafter_expert_params_each * ((drafter_expert_k + ov_bpw) / 8.0)
        )

    if door.kv_pool_gib_per_rank is not None:
        kv_gib_rank = door.kv_pool_gib_per_rank
    else:
        kv_bytes = float(model.kv_bytes_per_token_fp8) * door.context_tokens * min(2, door.max_concurrent_seqs)
        kv_gib_rank = (kv_bytes / tp) / GIB

    runtime_scratch_gib_rank = 1.95 if door.tp_ranks > 1 else 1.20
    fixed_gib_rank = ((dense_bytes + embed_bytes + head_bytes + drafter_bytes) / tp) / GIB + kv_gib_rank + runtime_scratch_gib_rank
    avail_routed_gib_rank = door.max_resident_model_gib_per_rank - fixed_gib_rank
    avail_routed_bytes_total = avail_routed_gib_rank * GIB * tp
    if avail_routed_bytes_total <= 0:
        return 1.5
    raw_bpw = (avail_routed_bytes_total * 8.0 / float(model.total_routed_params)) - ov_bpw
    return max(1.5, min(6.5, raw_bpw))


def seed_candidates_for_door(door: DoorSpec, model: ModelSpec) -> List[CandidateRecipe]:
    """Generate hardware- and model-general Round-0 candidates centered around the analytical VRAM cliff."""
    scheme = "exl3" if "exl3" in door.allowed_schemes else door.allowed_schemes[0]
    off_embed = door.host_ram_offload_gib > 4.0
    inc_drafter = door.verify_tokens > 1 and model.drafter_layers > 0

    ref_cliff = estimate_cliff_routed_bpw(
        door, model, scheme=scheme, dense_k=5.0, wo_a_k=5.0, head_k=6.0,
        include_drafter=inc_drafter, offload_embed_host=off_embed,
    )

    # First 2 entries are always control baselines for clean CLI audit comparison
    if ref_cliff < 3.40:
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
                drafter_expert_k=4.25,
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
                include_drafter=True,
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
            (5.0, 5.0), (5.0, 6.0), (6.0, 6.0), (6.0, 7.0), (7.0, 7.0), (7.0, 8.0),
        )
        if ref_cliff >= 4.80:
            int_grid = (4.0, 5.0, 6.0, 7.0)
            half_grid = (4.0, 5.0, 6.0, 7.0)
        elif ref_cliff >= 3.35:
            int_grid = (3.0, 4.0, 5.0)
            half_grid = (3.0, 3.5, 4.0, 5.0)
        else:
            int_grid = (2.0, 3.0, 4.0, 5.0)
            half_grid = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0)
        super_share = 0.0
    else:
        asym_hull = ((2.0, 2.0), (2.0, 3.0), (3.0, 3.0), (3.0, 4.0), (4.0, 4.0), (4.0, 5.0), (5.0, 5.0))
        int_grid = (2.0, 3.0, 4.0, 5.0)
        half_grid = (2.0, 2.5, 3.0, 3.5, 4.0, 5.0)
        super_share = 0.15

    dh_tiers = ((4.0, 5.0), (5.0, 6.0), (8.0, 6.0), (8.0, 8.0))
    for dense_k, head_k in dh_tiers:
        wo_a_k = max(5.0, dense_k) if model.wo_a_params_per_layer > 0 else dense_k
        cliff_b = estimate_cliff_routed_bpw(
            door, model, scheme=scheme, dense_k=dense_k, wo_a_k=wo_a_k, head_k=head_k,
            include_drafter=inc_drafter, offload_embed_host=off_embed,
        )
        bpw_offsets = (-0.24, -0.14, -0.07, -0.03, -0.005, 0.03)
        bpw_points = sorted({round(max(2.05, min(6.40, cliff_b + off)), 3) for off in bpw_offsets})
        for bpw in bpw_points:
            for rtaq_frac in (0.0, 0.02):
                for grid_tag, grid, pairs2d, sauce in (
                    ("int1D", int_grid, None, "stock"),
                    ("asym2D_sauce", half_grid if door.expert_granularity == "per_layer_2d" else int_grid, asym_hull, "swiglu_2hess_gptaq"),
                    ("halfK", half_grid, None, "stock"),
                ):
                    if grid_tag == "halfK" and rtaq_frac == 0.0:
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
                            drafter_dense_k=5.0,
                            drafter_expert_k=3.0,
                            super_expert_energy_share=super_share,
                            super_expert_min_k=5.0 if super_share > 0 else 4.0,
                            rtaq_top_fraction=rtaq_frac,
                            rtaq_min_k=3.66 if ref_cliff >= 3.5 else 3.33,
                            drafter_Tap_min_k=3.5 if ref_cliff >= 3.5 else 3.0,
                            k_bucket_penalty=1.0,
                            offload_embed_host=off_embed,
                            drop_vision_tower=True,
                            include_drafter=inc_drafter,
                        )
                    )
    return seeds


class RecursiveQuantSolver:
    """Multi-round recursive solver that converges on the exact hardware memory cliff and speed-KL Pareto frontier."""

    def __init__(
        self,
        door: DoorSpec,
        model: ModelSpec,
        stats: Optional[Dict[int, ExpertLayerStats]] = None,
        alpha_per_layer: Optional[Dict[int, float]] = None,
        eps_table: Optional[Dict[float, float]] = None,
        eps_2d: Optional[Dict[Tuple[float, float], float]] = None,
    ):
        self.door = door
        self.model = model
        self.stats = stats or synthetic_calibration_stats(model)
        self.alpha = alpha_per_layer or default_v41_alpha(model.num_layers)
        self.eps_table = eps_table
        self.eps_2d = eps_2d

    def _eval_one(self, rec: CandidateRecipe) -> Tuple[CandidateRecipe, ByteAndSpeedLedger]:
        if self.model.is_moe and rec.per_layer_k is None:
            eps_2d_eff = dict(self.eps_2d) if self.eps_2d else (
                {(k, k): v for k, v in self.eps_table.items()} if self.eps_table else None
            )
            alloc_fn = allocate_routed_layers_2d if self.door.expert_granularity == "per_layer_2d" else allocate_routed_experts_2d
            k_gu, k_d = alloc_fn(rec, self.model, self.stats, self.alpha, eps_2d_eff)
            rec = replace(rec, per_layer_k=k_gu, per_layer_k_down=k_d)
        led = evaluate_recipe(rec, self.door, self.model, self.stats, self.alpha, self.eps_table, self.eps_2d)
        return rec, led

    def solve(self, max_rounds: int = 3) -> SolverResult:
        seen_keys = set()
        evaluated: List[Tuple[CandidateRecipe, ByteAndSpeedLedger]] = []
        history: List[SolverHistoryRound] = []

        def sig(r: CandidateRecipe) -> Tuple:
            return (
                r.scheme,
                round(r.routed_target_bpw, 4),
                round(r.decode_bpw_cap, 4),
                r.allowed_k_grid,
                r.allowed_2d_pairs,
                r.encoder_sauce,
                r.dense_k,
                r.wo_a_k,
                r.head_k,
                round(r.rtaq_top_fraction, 4),
                r.k_bucket_penalty,
                r.offload_embed_host,
                r.drop_vision_tower,
                r.include_drafter,
            )

        queue = seed_candidates_for_door(self.door, self.model)

        for r_idx in range(max_rounds):
            round_eval = 0
            for cand in queue:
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

            if r_idx + 1 >= max_rounds or not pareto:
                break

            step_bpw = 0.025 / (2 ** r_idx)
            next_queue: List[CandidateRecipe] = []
            parents = pareto if len(pareto) <= 6 else [pareto[round(i * (len(pareto) - 1) / 5)] for i in range(6)]
            for p_rec, _ in parents:
                for delta_b in (-step_bpw, step_bpw, 2 * step_bpw):
                    nb = round(p_rec.routed_target_bpw + delta_b, 4)
                    if nb < 2.00 or nb > 6.50:
                        continue
                    for d_cap_off in (-0.04, 0.02, 0.08):
                        for rtaq_f in (p_rec.rtaq_top_fraction, 0.025):
                            tag = "asym2D" if p_rec.allowed_2d_pairs else ("halfK" if 2.5 in p_rec.allowed_k_grid or 3.5 in p_rec.allowed_k_grid else "int1D")
                            next_queue.append(
                                replace(
                                    p_rec,
                                    name=f"r{r_idx+1}_{nb:.3f}b_cap{nb+d_cap_off:.2f}_d{int(p_rec.dense_k)}h{int(p_rec.head_k)}_rtaq{int(rtaq_f*1000)}pm_{tag}",
                                    routed_target_bpw=nb,
                                    decode_bpw_cap=round(nb + d_cap_off + 0.12, 4),
                                    rtaq_top_fraction=rtaq_f,
                                    per_layer_k=None,
                                    per_layer_k_down=None,
                                )
                            )
            queue = next_queue

        final_pareto = mark_pareto(evaluated)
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
