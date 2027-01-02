from __future__ import annotations

from math import ceil, fsum
from typing import Dict, List, Optional, Tuple

from .adapters import memra
from .contracts import ByteAndSpeedLedger, CandidateRecipe, DoorSpec, ExpertLayerStats, ModelSpec

GIB = float(1024 ** 3)
SINGLE_RANK_SCRATCH_GIB = 1.20


def expected_unique_experts(num_experts: int, top_k: int, tokens_in_step: int, concentration: float = 1.12) -> float:
    """Expected unique experts touched in an M-token speculative verify window."""
    if num_experts <= 0 or top_k <= 0 or tokens_in_step <= 0:
        return 0.0
    p_miss_one = max(0.0, 1.0 - (top_k / float(num_experts)))
    eff_m = max(1.0, tokens_in_step / concentration) if tokens_in_step > 1 else 1.0
    return num_experts * (1.0 - (p_miss_one ** eff_m))


def exl3_overhead_bpw(hidden_size: int, interm_size: int, tp_ranks: int = 1) -> float:
    """Channel TP shards the intermediate axis but replicates every hidden-axis vector."""
    return ((tp_ranks * hidden_size + interm_size) * 16.0) / float(hidden_size * interm_size)


def routed_overhead_bpw(door: DoorSpec, model: ModelSpec) -> float:
    if not model.is_moe or model.single_expert_params <= 0:
        return 0.0
    door = memra.resolve(door, model)
    ranks = door.tp_ranks if door.expert_granularity == "per_expert" else 1
    overhead = exl3_overhead_bpw(model.hidden_size, model.moe_interm_size, ranks)
    if door.executor == "memra":
        overhead += memra.DESCRIPTOR_BYTES * 8 / model.single_expert_params
    return overhead


def exl3_bank_error(door: DoorSpec, model: ModelSpec) -> Optional[str]:
    """The per-expert plugin cuts the intermediate axis on Hadamard boundaries."""
    if door.expert_granularity == "per_expert" and model.is_moe:
        if model.hidden_size % 128 or model.moe_interm_size % (128 * door.tp_ranks):
            return (f"EXL3 channel TP={door.tp_ranks} requires hidden and per-rank "
                    "intermediate dimensions divisible by 128")
    return None


def dense_resident_bytes(door: DoorSpec, model: ModelSpec, dense_k: float, wo_a_k: float, drop_vision: bool) -> float:
    if door.executor == "memra":
        return memra.TRUNK + memra.blas_workspace(door)

    def bits(k):
        return door.resident_dense_bits or (k + 0.08)

    return (
        model.num_layers * (model.dense_params_per_layer * bits(dense_k)
                            + model.wo_a_params_per_layer * bits(wo_a_k)) / 8
        + model.norm_gate_params * 2
        + (0 if drop_vision else model.vision_bytes_bf16)
    )


def head_resident_bytes(door: DoorSpec, model: ModelSpec, head_k: float) -> float:
    if door.executor == "memra":
        return model.head_params * int(head_k) // 8 + 2 * (model.vocab_size + model.hidden_size)
    return model.head_params * ((head_k + 0.06) / 8)


def drafter_bytes(door: DoorSpec, model: ModelSpec, dense_k: float, expert_k: float,
                  overhead_bpw: float, head_bytes: float) -> Tuple[float, float]:
    """Resident weights and one draft forward's weights plus shared target reads."""
    if not model.drafter_layers:
        return 0.0, 0.0
    if model.block_draft:
        dense = model.block_draft.device_weight_bytes
        reads = dense + model.block_draft.target_read_bytes(door)
        return dense, reads + (head_bytes if model.drafter_shares_head else 0)
    if door.executor == "memra":
        dense = memra.MTP_DENSE
    elif door.resident_dense_bits is not None:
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
    if door.executor == "memra" and not door.unified_memory:
        # This executor cannot silently switch lookup to the GPU.
        host += embed
    elif offload_embed and host + embed <= host_cap:
        host += embed
    else:
        device += embed
    return device, host, mapped


def kv_resident_gib(door: DoorSpec, model: ModelSpec, include_drafter: bool = False) -> float:
    door = memra.resolve(door, model)
    target = None if model.use_model_kv_budget else door.kv_pool_gib_per_rank
    if door.executor == "memra":
        layout = memra.state_layout(door, model, include_drafter)
        count = door.max_concurrent_seqs
        base = layout["initial_target_bytes"]
        idx = layout["raw_indexer_bytes"] + layout["pooled_indexer_bytes"]
        mtp = layout["initial_mtp_bytes"]
        target = max(target or 0.0, (base + idx) * count / GIB)
        return target + (mtp + layout["mtp_indexer_bytes"] + layout["block_kv_bytes"]) * count / GIB
    if target is None:
        full_kv_bp_tok = max(0, model.kv_bytes_per_token_fp8 - model.sliding_kv_bytes_per_token_fp8)
        swa_ctx = min(door.context_tokens, model.sliding_window) if model.sliding_window else door.context_tokens
        seq_bytes = (
            full_kv_bp_tok * door.context_tokens
            + model.sliding_kv_bytes_per_token_fp8 * swa_ctx
            + model.recurrent_state_bytes_fp32
        )
        target = seq_bytes * door.max_concurrent_seqs / (door.tp_ranks * GIB)
    draft = model.block_draft.kv_bytes(door) if include_drafter and model.block_draft else 0
    return target + draft / (door.tp_ranks * GIB)


def runtime_scratch_gib(door: DoorSpec, model: ModelSpec, include_drafter: bool) -> float:
    base = 1.95 if door.tp_ranks > 1 else SINGLE_RANK_SCRATCH_GIB
    door = memra.resolve(door, model)
    if door.executor == "memra":
        layout = memra.state_layout(door, model, include_drafter)
        return base + (layout["rollback_bytes"] + layout["tap_bytes"]) * door.max_concurrent_seqs / GIB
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
    door = memra.resolve(door, model)
    native = door.executor == "memra"
    if native and (not recipe.per_layer_k or recipe.scheme != "exl3"):
        memra.check_recipe(recipe, model, door)
    prune_reasons: List[str] = []
    if recipe.scheme not in door.allowed_schemes:
        prune_reasons.append(f"scheme {recipe.scheme} not in door {door.id} allowed {door.allowed_schemes}")

    tp = float(door.tp_ranks)
    ov_bpw = (routed_overhead_bpw(door, model) if recipe.scheme == "exl3" else 0.50) if model.is_moe else 0.0
    if recipe.scheme == "exl3" and (reason := exl3_bank_error(door, model)):
        prune_reasons.append(reason)

    from .allocator import (MAX_K_GROUPS, decode_limit_error, default_v41_alpha, distortion_table,
                            expert_floor_error, expert_importance, exl3_banks,
                            layer_importance, projection_error, projection_units, sensitivity_exponent,
                            storage_limit_error, validate_routing_counts)
    from .contracts import pair_bpw

    if model.is_moe and stats is not None:
        validate_routing_counts(stats, model)

    eps = eps_table or {
        1.5: 0.068, 2.0: 0.026, 2.5: 0.0105, 3.0: 0.0042, 3.5: 0.0016,
        4.0: 0.00058, 5.0: 0.000096, 6.0: 0.000024, 8.0: 0.000004,
    }
    smoe_shape = model.hidden_size % 256 == 0 and model.moe_interm_size % (128 * door.tp_ranks) == 0
    extra_launches = 0
    if model.is_moe and (recipe.per_layer_k is not None or recipe.per_layer_k_down is not None):
        if recipe.scheme == "exl3":
            gu_map, kd_map = exl3_banks(recipe, model, door)
        else:
            gu_map = recipe.per_layer_k
            kd_map = recipe.per_layer_k_down if recipe.per_layer_k_down is not None else gu_map
            if not gu_map:
                raise ValueError("Missing gate/up projection rates")
        units = 0
        total_n = 0
        pairs = {(gu, kd) for layer in gu_map for gu, kd in zip(gu_map[layer], kd_map[layer], strict=True)}
        eps_2d = distortion_table(recipe, pairs, eps_2d_override, eps_table)
        usage_num = usage_den = 0
        distinct_sum = 0
        layer_errors = []
        layerwise = door.expert_granularity == "per_layer_2d" and recipe.scheme == "exl3"
        if recipe.scheme == "exl3" and alpha_per_layer is None:
            alpha_per_layer = default_v41_alpha(model.num_layers)
        if recipe.scheme == "exl3" and door.expert_granularity == "per_expert":
            if reason := expert_floor_error(recipe, model, stats, alpha_per_layer, gu_map, kd_map):
                prune_reasons.append(reason)
        if recipe.scheme == "exl3" and (reason := projection_error(recipe, model, gu_map, kd_map, layerwise=layerwise)):
            prune_reasons.append(reason)
        for l in sorted(gu_map):
            ks = gu_map[l]
            kds = kd_map[l]
            pairs_l = list(zip(ks, kds, strict=True))
            unique_pairs = set(pairs_l)
            total_n += len(pairs_l)
            n_grp = len(unique_pairs)
            if n_grp > MAX_K_GROUPS:
                prune_reasons.append(f"layer {l} has {n_grp} (k_gu, k_d) groups > MAX_K_GROUPS={MAX_K_GROUPS}")
            if door.expert_granularity == "per_layer_2d" and n_grp != 1:
                prune_reasons.append(f"layer {l} requires uniform gate/up and down rates")
            # exl3_smoe covers all integer pairs in 2..6 together. Other layers
            # use one grouped ExLlama launch per pair, including K7/K8.
            if not (recipe.scheme == "exl3" and smoe_shape
                    and all(gu in range(2, 7) and kd in range(2, 7) for gu, kd in unique_pairs)):
                extra_launches += max(0, n_grp - 1)
            distinct_sum += n_grp
            raw_a = (alpha_per_layer or {}).get(l, 4.71 * (0.87 ** l))
            st = (stats or {}).get(l)
            if layerwise and n_grp == 1:
                # Exactly the same per-layer loss as the discrete search.
                importance = layer_importance(recipe, raw_a, st, model=model)
                layer_errors.append(0.125 * (importance * eps_2d[pairs_l[0]]))
            elif recipe.scheme == "exl3" and not layerwise:
                weights = expert_importance(recipe, raw_a, st, len(pairs_l))
                layer_errors.append(0.125 * fsum(
                    w * eps_2d[pair] for w, pair in zip(weights, pairs_l, strict=True)
                ))
            else:
                gamma = sensitivity_exponent(recipe, model, layerwise=door.expert_granularity == "per_layer_2d")
                alpha_l = max(raw_a, 1e-12) ** gamma
                layer_errors.append(fsum(
                    0.125 * alpha_l * (st.tshare[e] / st.tokens if st else 1.0 / len(pairs_l)) * eps_2d[pair]
                    for e, pair in enumerate(pairs_l)
                ))
            for e, (gu, kd) in enumerate(pairs_l):
                cost = projection_units(gu, kd) if recipe.scheme == "exl3" else 6 * pair_bpw(gu, kd)
                units += cost
                cnt = st.counts[e] if st else 1
                usage_num += cnt * cost
                usage_den += cnt
        routed_kl = fsum(layer_errors)
        mean_k = units / (6 * max(1, total_n))
        decode_rate = usage_num / (6 * max(1, usage_den))
        if recipe.scheme == "exl3" and (reason := storage_limit_error(recipe, mean_k)):
            prune_reasons.append(reason)
        if reason := decode_limit_error(recipe, decode_rate):
            prune_reasons.append(reason)
        usage_bpw = decode_rate + ov_bpw
        mean_distinct_k = distinct_sum / float(max(1, len(recipe.per_layer_k)))
    elif not model.is_moe or model.total_routed_params <= 0:
        mean_k = 0.0
        usage_bpw = 0.0
        mean_distinct_k = 1.0
        routed_kl = 0.0
    else:
        mean_k = recipe.routed_target_bpw
        if model.is_moe and recipe.scheme == "exl3":
            prune_reasons.append("unallocated routed estimate; allocate expert banks before checking feasibility")
        if native:
            grid = set(recipe.allowed_k_grid)
            grid.update(k for pair in recipe.allowed_2d_pairs or () for k in pair)
            if not grid or not grid <= memra.MATRIX_RATES or not 3 <= mean_k <= 8:
                raise ValueError("unsupported Memra routed projection rate")
            from .allocator import k_to_char
            for k in grid:
                k_to_char(k)
            pairs = recipe.allowed_2d_pairs or [(k, k) for k in recipe.allowed_k_grid]
            rates = [pair_bpw(*pair) for pair in pairs]
            mean_k = max(min(rates), min(mean_k, max(rates)))
        usage_bpw = (recipe.decode_bpw_cap if recipe.decode_bpw_cap > 0 else mean_k) + ov_bpw
        if native:
            usage_bpw = max(min(rates), min(usage_bpw - ov_bpw, max(rates))) + ov_bpw
        mean_distinct_k = 1.0 if native or len(recipe.allowed_k_grid) == 1 else 3.2
        routed_kl = 40.0 * 0.65 * eps.get(round(mean_k * 2) / 2, 0.0286 * (4.0 ** (-(mean_k - 2.0))))

    eff_routed_bpw = mean_k + ov_bpw
    if recipe.scheme == "exl3" and recipe.per_layer_k:
        codes = units * model.single_expert_params // 48
        ranks = door.tp_ranks if door.expert_granularity == "per_expert" else 1
        signs = 2 * model.routed_proj_count * (ranks * model.hidden_size + model.moe_interm_size)
        descriptors = memra.DESCRIPTOR_BYTES if native else 0
        routed_bytes = codes + total_n * (signs + descriptors)
    else:
        routed_bytes = ceil(model.total_routed_params * (eff_routed_bpw / 8.0))
    routed_gib_rank = (routed_bytes / tp) / GIB

    # 2. Dense backbone projections + norms/routers
    dense_bytes = dense_resident_bytes(door, model, recipe.dense_k, recipe.wo_a_k, recipe.drop_vision_tower)
    dense_gib_rank = (dense_bytes / tp) / GIB

    # 3. Embeddings, LM Head, and Engram/PLE tables
    head_bytes = head_resident_bytes(door, model, recipe.head_k)
    resident_embed_bytes, host_pinned_bytes, nvme_mmap_bytes = lookup_placement(
        door, model, recipe.offload_embed_host, recipe.offload_engram_nvme, recipe.include_drafter
    )
    if host_pinned_bytes > door.host_ram_offload_gib * GIB:
        prune_reasons.append("mandatory host weights exceed host RAM budget")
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

    total_resident_gib_rank = fsum((routed_gib_rank, dense_gib_rank, head_embed_gib_rank,
                                    drafter_gib_rank, kv_gib_rank, runtime_scratch_gib_rank))
    headroom_gib_rank = door.usable_vram_gib_per_rank - total_resident_gib_rank

    if total_resident_gib_rank > door.max_resident_model_gib_per_rank:
        prune_reasons.append(
            f"resident {total_resident_gib_rank:.2f} GiB/rank exceeds door ceiling {door.max_resident_model_gib_per_rank:.2f} GiB/rank"
        )

    # 6. Proxy KL adding dense + head quantization distortion
    wo_a_term = (0.0009 * (4.0 ** (-(recipe.wo_a_k - 5.0)))) if model.wo_a_params_per_layer > 0 else 0.0
    dense_kl = 0.0028 * (4.0 ** (-(recipe.dense_k - 4.0))) + wo_a_term
    # Apply the same uncalibrated slope through K8. The former K8 floor
    # penalized it more than K7, even for an otherwise identical allocation.
    head_kl = 0.0 if recipe.head_k == 16 else 0.0014 * 4.0 ** (4.0 - recipe.head_k)
    # Routing-aware floors affect the assigned projection rates, not the
    # quality of otherwise identical banks, dense weights or heads.
    est_kl = routed_kl + dense_kl + head_kl

    if est_kl > door.max_kl_nats:
        prune_reasons.append(f"est KL {est_kl:.4f} > max {door.max_kl_nats:.4f}")

    # 7. Roofline Timing
    eff_bw_bytes_per_ms = door.bw_gbs_per_rank * door.measured_stream_eff * 1e6
    eff_verify_tokens = door.verify_tokens if recipe.include_drafter and model.drafter_layers else 1

    m1_unique = float(model.top_k_experts) if model.is_moe else 0.0
    verify_unique = expected_unique_experts(model.num_routed_experts, model.top_k_experts, eff_verify_tokens) if model.is_moe else 0.0

    expert_bytes_one_per_rank = (model.single_expert_params * (usage_bpw / 8.0)) / tp
    workspace = memra.blas_workspace(door) if native else 0
    static_step_bytes_per_rank = (dense_bytes - workspace + head_bytes) / tp
    routed_n_layers = len(model.routed_layer_ids)
    if not recipe.per_layer_k:
        extra_launches = routed_n_layers * max(0.0, mean_distinct_k - 1.0)
    comm_and_launch_ms = (
        model.num_layers * 2.0 * door.allreduce_us_per_layer
        + extra_launches * door.launch_overhead_us_per_k_bucket
    ) / 1000.0

    m1_bytes = static_step_bytes_per_rank + routed_n_layers * m1_unique * expert_bytes_one_per_rank
    layer_launch_floor_ms = 0.70 + 0.048 * float(model.num_layers)
    est_m1_ms = (m1_bytes / eff_bw_bytes_per_ms) + comm_and_launch_ms + layer_launch_floor_ms

    verify_bytes = static_step_bytes_per_rank + routed_n_layers * verify_unique * expert_bytes_one_per_rank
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

    layout = None
    if native:
        loaded = routed_bytes + dense_bytes + head_bytes
        layout = dict(
            executor="memra", allocated=recipe.per_layer_k is not None, chunk=memra.CHUNK,
            state_per_sequence=memra.state_layout(door, model, recipe.include_drafter),
            sequences=door.max_concurrent_seqs, shared_lookup_bytes=int(resident_embed_bytes),
            kv_floor_gib=door.kv_pool_gib_per_rank, blas_workspace_bytes=workspace,
            target_load_bytes=loaded, draft_load_bytes=int(draft_resident),
            total_load_bytes=loaded + int(draft_resident), estimated_scratch_gib=SINGLE_RANK_SCRATCH_GIB,
            mtp_loaded=recipe.include_drafter and not model.block_draft,
        )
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
        budget_remaining_gib_per_rank=door.max_resident_model_gib_per_rank - total_resident_gib_rank,
        routed_code_bpw=mean_k if recipe.per_layer_k else None,
        decode_code_bpw=decode_rate if recipe.per_layer_k else None,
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
        execution_layout=layout,
    )
