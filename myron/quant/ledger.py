from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from .contracts import ByteAndSpeedLedger, CandidateRecipe, DoorSpec, ExpertLayerStats, ModelSpec

GIB = float(1024 ** 3)


def expected_unique_experts(num_experts: int, top_k: int, tokens_in_step: int, concentration: float = 1.12) -> float:
    """Expected unique experts touched in an M-token speculative verify window."""
    if num_experts <= 0 or top_k <= 0 or tokens_in_step <= 0:
        return 0.0
    p_miss_one = max(0.0, 1.0 - (top_k / float(num_experts)))
    eff_m = max(1.0, tokens_in_step / concentration) if tokens_in_step > 1 else 1.0
    return num_experts * (1.0 - (p_miss_one ** eff_m))


def exl3_overhead_bpw(hidden_size: int, interm_size: int) -> float:
    """FP16 suh + svh vectors per projection divided by matrix parameter count."""
    return ((hidden_size + interm_size) * 16.0) / float(hidden_size * interm_size)


def dense_resident_bytes(door: DoorSpec, model: ModelSpec, dense_k: float, wo_a_k: float, drop_vision: bool) -> float:
    def bits(k):
        return door.resident_dense_bits or (k + 0.08)

    return (
        model.num_layers * (model.dense_params_per_layer * bits(dense_k)
                            + model.wo_a_params_per_layer * bits(wo_a_k)) / 8
        + model.norm_gate_params * 2
        + (0 if drop_vision else model.vision_bytes_bf16)
    )


def drafter_bytes(door: DoorSpec, model: ModelSpec, dense_k: float, expert_k: float,
                  overhead_bpw: float, head_bytes: float) -> Tuple[float, float]:
    """Resident weights and one draft forward's weights plus shared target reads."""
    if not model.drafter_layers:
        return 0.0, 0.0
    if model.block_draft:
        dense = model.block_draft.device_weight_bytes
        reads = dense + model.block_draft.target_read_bytes(door)
        return dense, reads + (head_bytes if model.drafter_shares_head else 0)
    if door.resident_dense_bits is not None:
        dense = model.drafter_dense_params * door.resident_dense_bits / 8
    elif model.drafter_packed_dense_bytes is not None:
        dense = model.drafter_packed_dense_bytes
    else:
        dense = model.drafter_dense_params * (dense_k + 0.08) / 8
    expert = model.drafter_expert_params_each * (expert_k + overhead_bpw) / 8
    resident = dense + model.drafter_routed_experts * expert
    reads = dense + model.drafter_layers * model.drafter_top_k * expert
    if model.drafter_shares_head:
        reads += head_bytes
    return resident, reads


def lookup_placement(door: DoorSpec, model: ModelSpec, offload_embed: bool, offload_table: bool,
                     include_drafter: bool = False) -> Tuple[float, float, float]:
    """Reserve mandatory host weights before placing the table and embeddings."""
    host_cap = door.host_ram_offload_gib * GIB
    device = mapped = 0.0
    host = model.block_draft.host_weight_bytes if include_drafter and model.block_draft else 0
    if door.unified_memory:
        device, host = host, 0
    size = model.engram_or_ple_bytes_fp8
    cpu_lookup = model.lookup_table_mode == "cpu_ram"
    if size:
        if cpu_lookup and door.mmap_cpu_lookup and offload_table and not door.unified_memory:
            # Direct host gathers need no persistent device staging allocation.
            mapped = size
        elif not cpu_lookup and offload_table and door.nvme_mmap_allowed:
            mapped = size
            device += 96 * 1024 * 1024
        elif host + size <= host_cap:
            host += size
        else:
            device += size
    embed = model.embed_params * door.resident_embedding_bits / 8
    if offload_embed and host + embed <= host_cap:
        host += embed
    else:
        device += embed
    return device, host, mapped


def kv_resident_gib(door: DoorSpec, model: ModelSpec, include_drafter: bool = False) -> float:
    target = door.kv_pool_gib_per_rank
    if target is None:
        target = model.kv_bytes_per_token_fp8 * door.context_tokens * door.max_concurrent_seqs / (door.tp_ranks * GIB)
    draft = model.block_draft.kv_bytes(door) if include_drafter and model.block_draft else 0
    return target + draft / (door.tp_ranks * GIB)


def runtime_scratch_gib(door: DoorSpec, model: ModelSpec, include_drafter: bool) -> float:
    base = 1.95 if door.tp_ranks > 1 else 1.20
    rollback = model.block_draft.rollback_bytes(door) if include_drafter and model.block_draft else 0
    return base + rollback / (door.tp_ranks * GIB)


def evaluate_recipe(
    recipe: CandidateRecipe,
    door: DoorSpec,
    model: ModelSpec,
    stats: Optional[Dict[int, ExpertLayerStats]] = None,
    alpha_per_layer: Optional[Dict[int, float]] = None,
    eps_table: Optional[Dict[float, float]] = None,
    eps_2d_override: Optional[Dict[Tuple[float, float], float]] = None,
) -> ByteAndSpeedLedger:
    prune_reasons: List[str] = []
    if recipe.scheme not in door.allowed_schemes:
        prune_reasons.append(f"scheme {recipe.scheme} not in door {door.id} allowed {door.allowed_schemes}")

    tp = float(door.tp_ranks)
    ov_bpw = exl3_overhead_bpw(model.hidden_size, model.moe_interm_size) if recipe.scheme == "exl3" else 0.50

    from .allocator import DEFAULT_2D_EPS_SAUCE, DEFAULT_2D_EPS_STOCK, normalize_empirical_eps_2d
    from .contracts import pair_bpw

    eps = eps_table or {
        1.5: 0.068, 2.0: 0.026, 2.5: 0.0105, 3.0: 0.0042, 3.5: 0.0016,
        4.0: 0.00058, 5.0: 0.000096, 6.0: 0.000024, 8.0: 0.000004,
    }
    sauce = recipe.encoder_sauce != "stock"
    eps_2d = normalize_empirical_eps_2d(eps_2d_override, sauce=sauce) if eps_2d_override else dict(
        DEFAULT_2D_EPS_SAUCE if sauce else DEFAULT_2D_EPS_STOCK
    )
    if eps_table:
        for k1, v1 in eps_table.items():
            eps_2d[(k1, k1)] = v1

    all_int_smoe = True
    unique_model_pairs = set()
    if recipe.per_layer_k and model.is_moe:
        total_k_sum = 0.0
        total_n = 0
        usage_num = 0.0
        usage_den = 0.0
        distinct_sum = 0
        routed_kl = 0.0
        kd_map = recipe.per_layer_k_down or recipe.per_layer_k
        for l, ks in recipe.per_layer_k.items():
            kds = kd_map[l]
            pairs_l = list(zip(ks, kds))
            unique_model_pairs.update(pairs_l)
            total_k_sum += sum(pair_bpw(gu, kd) for gu, kd in pairs_l)
            total_n += len(pairs_l)
            n_grp = len(set(pairs_l))
            if n_grp > 8:
                prune_reasons.append(f"layer {l} has {n_grp} (k_gu, k_d) groups > MAX_K_GROUPS=8")
            distinct_sum += n_grp
            raw_a = (alpha_per_layer or {}).get(l, 4.71 * (0.87 ** l))
            gam = recipe.alpha_temper_gamma if recipe.alpha_temper_gamma is not None else (0.22 if (door.expert_granularity == "per_layer_2d" and recipe.routed_target_bpw >= 3.55) else 1.0)
            alpha_l = max(raw_a, 1e-12) ** gam
            st = (stats or {}).get(l)
            for e, (gu, kd) in enumerate(pairs_l):
                if not (float(gu).is_integer() and float(kd).is_integer() and 2 <= gu <= 6 and 2 <= kd <= 6):
                    all_int_smoe = False
                b_val = pair_bpw(gu, kd)
                cnt = float(st.counts[e]) if st else 1.0
                tsh = float(st.tshare[e]) / max(1.0, float(st.tokens)) if st else (1.0 / len(pairs_l))
                usage_num += cnt * b_val
                usage_den += cnt
                e_val = eps_2d.get((gu, kd))
                if e_val is None:
                    asym = 0.86 if kd > gu else (1.45 if gu > kd else 1.0)
                    e_val = eps.get(b_val, 0.026 * (4.0 ** (-(b_val - 2.0)))) * asym
                routed_kl += 0.125 * alpha_l * tsh * e_val
        mean_k = total_k_sum / max(1, total_n)
        usage_bpw = (usage_num / max(1.0, usage_den)) + ov_bpw
        mean_distinct_k = distinct_sum / float(max(1, len(recipe.per_layer_k)))
    else:
        mean_k = recipe.routed_target_bpw
        usage_bpw = (recipe.decode_bpw_cap if recipe.decode_bpw_cap > 0 else mean_k) + ov_bpw
        mean_distinct_k = 1.0 if len(recipe.allowed_k_grid) == 1 else 3.2
        routed_kl = 40.0 * 0.65 * eps.get(round(mean_k * 2) / 2, 0.0286 * (4.0 ** (-(mean_k - 2.0))))
        if len(recipe.allowed_k_grid) == 1:
            unique_model_pairs.add((recipe.allowed_k_grid[0], recipe.allowed_k_grid[0]))

    eff_routed_bpw = mean_k + ov_bpw
    routed_bytes = model.total_routed_params * (eff_routed_bpw / 8.0)
    routed_gib_rank = (routed_bytes / tp) / GIB

    # 2. Dense backbone projections + norms/routers
    dense_bytes = dense_resident_bytes(door, model, recipe.dense_k, recipe.wo_a_k, recipe.drop_vision_tower)
    dense_gib_rank = (dense_bytes / tp) / GIB

    # 3. Embeddings, LM Head, and Engram/PLE tables
    head_bytes = model.head_params * ((recipe.head_k + 0.06) / 8.0)
    resident_embed_bytes, host_pinned_bytes, nvme_mmap_bytes = lookup_placement(
        door, model, recipe.offload_embed_host, recipe.offload_engram_nvme, recipe.include_drafter
    )
    if host_pinned_bytes > door.host_ram_offload_gib * GIB:
        prune_reasons.append("mandatory draft weights exceed host RAM budget")
    if recipe.include_drafter and model.block_draft and door.verify_tokens > model.block_draft.block_rows:
        prune_reasons.append("verify width exceeds draft block size")

    head_embed_gib_rank = ((resident_embed_bytes + head_bytes) / tp) / GIB

    # 4. Speculative Drafter (DSpark / MTP)
    draft_resident = draft_read = 0.0
    if recipe.include_drafter:
        draft_resident, draft_read = drafter_bytes(
            door, model, recipe.drafter_dense_k, recipe.drafter_expert_k, ov_bpw, head_bytes
        )
    drafter_gib_rank = (draft_resident / tp) / GIB

    # 5. KV Cache Pool & Runtime Scratch
    kv_gib_rank = kv_resident_gib(door, model, recipe.include_drafter)

    runtime_scratch_gib_rank = runtime_scratch_gib(door, model, recipe.include_drafter)

    total_resident_gib_rank = (
        routed_gib_rank + dense_gib_rank + head_embed_gib_rank + drafter_gib_rank + kv_gib_rank + runtime_scratch_gib_rank
    )
    headroom_gib_rank = door.usable_vram_gib_per_rank - total_resident_gib_rank

    if total_resident_gib_rank > door.max_resident_model_gib_per_rank:
        prune_reasons.append(
            f"resident {total_resident_gib_rank:.2f} GiB/rank exceeds door ceiling {door.max_resident_model_gib_per_rank:.2f} GiB/rank"
        )

    # 6. Proxy KL adding dense + head quantization distortion
    wo_a_term = (0.0009 * (4.0 ** (-(recipe.wo_a_k - 5.0)))) if model.wo_a_params_per_layer > 0 else 0.0
    dense_kl = 0.0028 * (4.0 ** (-(recipe.dense_k - 4.0))) + wo_a_term
    head_kl = 0.0014 * (4.0 ** (-(recipe.head_k - 4.0))) if recipe.head_k < 8.0 else 0.00008
    is_uncalibrated_uniform = (
        recipe.encoder_sauce == "stock"
        and recipe.super_expert_energy_share <= 0
        and recipe.rtaq_top_fraction <= 0
        and len(unique_model_pairs) <= 1
        and mean_distinct_k <= 1.01
    )
    calib_penalty = 1.24 if is_uncalibrated_uniform else 1.0
    est_kl = (routed_kl + dense_kl + head_kl) * calib_penalty

    if est_kl > door.max_kl_nats:
        prune_reasons.append(f"est KL {est_kl:.4f} > max {door.max_kl_nats:.4f}")

    # 7. Roofline Timing
    eff_bw_bytes_per_ms = door.bw_gbs_per_rank * door.measured_stream_eff * 1e6
    eff_verify_tokens = door.verify_tokens if recipe.include_drafter and model.drafter_layers else 1

    m1_unique = float(model.top_k_experts) if model.is_moe else 0.0
    verify_unique = expected_unique_experts(model.num_routed_experts, model.top_k_experts, eff_verify_tokens) if model.is_moe else 0.0

    expert_bytes_one_per_rank = (model.single_expert_params * (usage_bpw / 8.0)) / tp
    static_step_bytes_per_rank = (dense_bytes + head_bytes) / tp
    single_launch_fused = (
        (recipe.scheme == "exl3" and recipe.per_layer_k and all_int_smoe)
        or (door.expert_granularity == "per_layer_2d" and mean_distinct_k <= 1.01)
    )
    eff_bucket_launches = 0.0 if single_launch_fused else max(0.0, mean_distinct_k - 1.0)
    comm_and_launch_ms = (
        model.num_layers * 2.0 * door.allreduce_us_per_layer
        + model.num_layers * eff_bucket_launches * door.launch_overhead_us_per_k_bucket
    ) / 1000.0

    m1_bytes = static_step_bytes_per_rank + model.num_layers * m1_unique * expert_bytes_one_per_rank
    layer_launch_floor_ms = 0.70 + 0.048 * float(model.num_layers)
    est_m1_ms = (m1_bytes / eff_bw_bytes_per_ms) + comm_and_launch_ms + layer_launch_floor_ms

    verify_bytes = static_step_bytes_per_rank + model.num_layers * verify_unique * expert_bytes_one_per_rank
    drafter_round_ms = 0.0
    if recipe.include_drafter and model.drafter_layers > 0 and eff_verify_tokens > 1:
        draft_steps = 1 if model.block_draft else eff_verify_tokens - 1
        d_step_bytes = draft_read / tp
        drafter_round_ms = draft_steps * ((d_step_bytes / eff_bw_bytes_per_ms) + 0.32)

    est_verify_ms = (verify_bytes / eff_bw_bytes_per_ms) + comm_and_launch_ms + drafter_round_ms + 2.4

    tokens_per_round = 1.0
    if eff_verify_tokens > 1:
        if model.block_acceptance:
            if model.block_acceptance.verify_tokens != eff_verify_tokens:
                raise ValueError("acceptance profile requires the measured verification width")
            tokens_per_round = model.block_acceptance.tokens_per_round
        else:
            tokens_per_round += 0.50 * (eff_verify_tokens - 1)
            if not model.block_draft and recipe.drafter_dense_k < 5.0:
                tokens_per_round *= 0.93
            if recipe.drafter_Tap_min_k < 3.0:
                tokens_per_round *= 0.94
    est_tok_s = tokens_per_round * 1000.0 / (est_verify_ms if eff_verify_tokens > 1 else est_m1_ms)

    return ByteAndSpeedLedger(
        recipe_name=recipe.name,
        feasible=(len(prune_reasons) == 0),
        prune_reasons=prune_reasons,
        routed_gib_per_rank=routed_gib_rank,
        dense_gib_per_rank=dense_gib_rank,
        head_embed_gib_per_rank=head_embed_gib_rank,
        drafter_gib_per_rank=drafter_gib_rank,
        kv_gib_per_rank=kv_gib_rank,
        runtime_scratch_gib_per_rank=runtime_scratch_gib_rank,
        total_resident_gib_per_rank=total_resident_gib_rank,
        headroom_gib_per_rank=headroom_gib_rank,
        nvme_mmap_gib=nvme_mmap_bytes / GIB,
        host_pinned_gib=host_pinned_bytes / GIB,
        effective_routed_bpw=eff_routed_bpw,
        usage_weighted_bpw=usage_bpw,
        mean_distinct_k_per_layer=mean_distinct_k,
        unique_experts_per_verify_step=verify_unique,
        est_decode_m1_ms=est_m1_ms,
        est_verify_step_ms=est_verify_ms if eff_verify_tokens > 1 else est_m1_ms,
        est_tok_s_with_spec=est_tok_s,
        est_tokens_per_round=tokens_per_round,
        est_kl_proxy=est_kl,
    )
