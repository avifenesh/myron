from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
import pytest

from drinkme.allocator import (
    QWEN4_L12_EMPIRICAL_REL_MSE_SAUCE,
    allocate_routed_experts,
    allocate_routed_experts_2d,
    allocate_routed_layers_2d,
    default_v41_alpha,
    export_exl3_moe_plan,
    lower_convex_hull_2d,
    normalize_empirical_eps_2d,
    synthetic_calibration_stats,
)
from drinkme.cli import main as cli_main
from drinkme.contracts import CandidateRecipe
from drinkme.doors import DOORS, MODELS, qwen4_dflash2, qwen4_tether
from drinkme.killtests import eval_fusion_tax_killtest, eval_headroom_killtest, eval_proxy_rank_killtest, kendall_tau
from drinkme.ledger import evaluate_recipe, expected_unique_experts
from drinkme.solver import RecursiveQuantSolver, estimate_cliff_routed_bpw, seed_candidates_for_door
from drinkme.qwen4_4090_proof import bind_build_inputs


def test_sequential_resume_rejects_stale_layers_and_finished_heads(tmp_path):
    recipe = {"plan": {0: (3.5, 4.0)}, "head_k": 6, "calibration_sha256": "a"}
    bind_build_inputs(tmp_path, recipe)
    (tmp_path / "_layers_tmp").mkdir()
    bind_build_inputs(tmp_path, recipe)
    for change in ({"plan": {0: (4.0, 5.0)}}, {"calibration_sha256": "b"}):
        with pytest.raises(ValueError, match="inputs changed"):
            bind_build_inputs(tmp_path, {**recipe, **change})
    (tmp_path / "DONE_MARKER.json").write_text("{}")
    with pytest.raises(ValueError, match="inputs changed"):
        bind_build_inputs(tmp_path, {**recipe, "head_k": 8})
    (tmp_path / ".drinkme-build.json").unlink()
    with pytest.raises(ValueError, match="Cannot verify"):
        bind_build_inputs(tmp_path, recipe)


def test_unique_expert_verify_math():
    u = expected_unique_experts(384, 6, 8, concentration=1.0)
    assert 45.0 <= u <= 46.0
    assert expected_unique_experts(384, 6, 1) == 6.0


def test_runtime_residency_cliff_and_shared_host_budget():
    model = MODELS["qwen4-35b-a3b"]
    door = replace(DOORS["rtx4090-24g"], host_ram_offload_gib=20, resident_embedding_bits=32,
                   resident_dense_bits=16, kv_pool_gib_per_rank=None, max_concurrent_seqs=4,
                   context_tokens=8192)
    recipe = replace(seed_candidates_for_door(door, model)[-1], offload_embed_host=True)
    pinned = evaluate_recipe(recipe, door, model)
    # 20 GiB can fit the table alone, but not the table plus F32 embeddings.
    assert pinned.host_pinned_gib == model.engram_or_ple_bytes_fp8 / 2**30
    assert pinned.kv_gib_per_rank == model.kv_bytes_per_token_fp8 * 32768 / 2**30
    mapped = replace(door, mmap_cpu_lookup=True)
    ceiling = estimate_cliff_routed_bpw(mapped, model, dense_k=recipe.dense_k, wo_a_k=recipe.wo_a_k,
                                        head_k=recipe.head_k, include_drafter=False, offload_embed_host=True)
    result = evaluate_recipe(replace(recipe, routed_target_bpw=ceiling), mapped, model)
    assert result.total_resident_gib_per_rank == pytest.approx(mapped.max_resident_model_gib_per_rank)
    assert result.nvme_mmap_gib == pinned.host_pinned_gib
    assert result.host_pinned_gib == model.embed_params * 4 / 2**30
    assert pinned.head_embed_gib_per_rank - result.head_embed_gib_per_rank == pytest.approx(result.host_pinned_gib)
    f32 = evaluate_recipe(recipe, replace(door, resident_dense_bits=32), model)
    assert f32.est_kl_proxy == pinned.est_kl_proxy
    assert f32.dense_gib_per_rank > pinned.dense_gib_per_rank
    assert f32.est_decode_m1_ms > pinned.est_decode_m1_ms
    with pytest.raises(ValueError, match="mmap is disabled"):
        replace(mapped, nvme_mmap_allowed=False)


def test_draft_bank_residency_and_shared_head_traffic():
    door = replace(DOORS["rtx4090-24g"], verify_tokens=3, resident_dense_bits=16, mmap_cpu_lookup=True)
    model = MODELS["qwen4-35b-a3b"]
    recipe = seed_candidates_for_door(door, model)[-1]
    assert recipe.include_drafter and recipe.drafter_expert_k == 4
    cliff = estimate_cliff_routed_bpw(door, model, dense_k=recipe.dense_k, head_k=recipe.head_k,
                                      offload_embed_host=recipe.offload_embed_host)
    recipe = replace(recipe, routed_target_bpw=cliff)
    led = evaluate_recipe(recipe, door, model)
    assert led.total_resident_gib_per_rank == pytest.approx(door.max_resident_model_gib_per_rank)
    # K4 bank = 384 MiB codes + 3.75 MiB scales, independent of top-k.
    assert led.drafter_gib_per_rank == pytest.approx((387.75 * 2**20 + 53_318_400 * 2) / 2**30)
    packed = evaluate_recipe(recipe, replace(door, resident_dense_bits=None), model)
    # mtp4.safetensors tensor payload, minus the 768 four-byte MUL1 scalars.
    assert packed.drafter_gib_per_rank * 2**30 == 471_100_200 - 768 * 4
    fewer = evaluate_recipe(recipe, door, replace(model, drafter_top_k=4))
    no_read = evaluate_recipe(recipe, door, replace(model, drafter_shares_head=False))
    assert fewer.total_resident_gib_per_rank == no_read.total_resident_gib_per_rank == led.total_resident_gib_per_rank
    assert no_read.est_verify_step_ms < fewer.est_verify_step_ms < led.est_verify_step_ms
    assert no_read.est_decode_m1_ms == led.est_decode_m1_ms
    no_mtp = evaluate_recipe(recipe, door, replace(model, drafter_layers=0))
    assert no_mtp.est_verify_step_ms == no_mtp.est_decode_m1_ms


def test_block_draft_census_ring_and_placement():
    # A hypothetical layout with optional 16-bit host embeddings, unlike Memra.
    door = replace(DOORS["rtx4090-24g"], executor="generic", verify_tokens=4, resident_dense_bits=16,
                   mmap_cpu_lookup=True, context_tokens=16384, max_concurrent_seqs=2)
    model = qwen4_dflash2()
    rec = seed_candidates_for_door(door, model)[-1]
    cliff = estimate_cliff_routed_bpw(door, model, dense_k=rec.dense_k, head_k=rec.head_k,
                                      offload_embed_host=rec.offload_embed_host)
    rec = replace(rec, routed_target_bpw=cliff)
    led = evaluate_recipe(rec, door, model)
    assert led.total_resident_gib_per_rank == pytest.approx(door.max_resident_model_gib_per_rank)
    assert led.drafter_gib_per_rank * 2**30 == 151_131_136
    assert (led.kv_gib_per_rank - door.kv_pool_gib_per_rank) * 2**30 == 2 * 4120 * 10240
    assert led.host_pinned_gib * 2**30 == model.embed_params * 2 + 254_279_680
    unbounded = evaluate_recipe(rec, door, qwen4_dflash2("bf16", ring=False))
    assert unbounded.drafter_gib_per_rank * 2**30 == 536_253_440
    assert (unbounded.kv_gib_per_rank - led.kv_gib_per_rank) * 2**30 == 2 * (16392 - 4120) * 10240
    short = evaluate_recipe(rec, replace(door, context_tokens=256), model)
    assert (short.kv_gib_per_rank - door.kv_pool_gib_per_rank) * 2**30 == 2 * 264 * 10240
    # Codebooks must fit before the optional embedding can be placed.
    tight = replace(door, host_ram_offload_gib=1)
    placed = evaluate_recipe(rec, tight, model)
    assert placed.host_pinned_gib * 2**30 == 254_279_680
    assert (placed.head_embed_gib_per_rank - led.head_embed_gib_per_rank) * 2**30 == pytest.approx(model.embed_params * 2)
    assert not evaluate_recipe(rec, replace(tight, host_ram_offload_gib=0), model).feasible
    assert not evaluate_recipe(rec, replace(door, verify_tokens=9), model).feasible
    plain = evaluate_recipe(replace(rec, include_drafter=False), door, model)
    assert plain.drafter_gib_per_rank == 0 and plain.kv_gib_per_rank == door.kv_pool_gib_per_rank
    assert plain.host_pinned_gib * 2**30 == model.embed_params * 2
    uma = replace(DOORS["1x-spark-128g"], executor="generic", mmap_cpu_lookup=True)
    shared = evaluate_recipe(rec, uma, model)
    assert shared.host_pinned_gib == shared.nvme_mmap_gib == 0
    assert (shared.head_embed_gib_per_rank - led.head_embed_gib_per_rank) * 2**30 == pytest.approx(
        model.embed_params * 2 + model.engram_or_ple_bytes_fp8 + 254_279_680)


def test_block_draft_cli_binds_target_layout_and_sidecar(tmp_path):
    output = tmp_path / "plan.json"
    args = ["solve", "--model", "qwen4-35b-a3b", "--door", "rtx4090-24g", "--rounds", "1",
            "--dflash2", "mixed", "-o", str(output)]
    with pytest.raises(SystemExit):
        cli_main(args)
    assert not output.exists()
    assert cli_main(args + ["--verify-tokens", "4"]) == 0
    plan = json.loads(output.read_text())
    assert plan["verify_tokens"] == 4 and plan["recipe"]["include_drafter"]
    assert plan["recipe"]["block_draft"]["device_weight_bytes"] == 359_306_240
    assert "drafter" not in plan["exl3_moe_plan"]
    assert plan["ledger"]["host_pinned_gib"] * 2**30 == 508_559_360 * 4 + 254_279_680
    assert plan["ledger"]["nvme_mmap_gib"] * 2**30 == 20_800_491_544
    assert plan["ledger"]["dense_gib_per_rank"] * 2**30 == 3_711_843_976


def test_tether_matches_measured_cuda_pool_deltas():
    data = json.loads((Path(__file__).resolve().parents[2] / "docs/quant/tether-pool.json").read_text())
    draft = qwen4_tether().block_draft
    assert draft.device_weight_bytes == data["loaded_used"] - data["target_used"]
    assert [row["width"] for row in data["rollback"]] == list(range(2, draft.block_rows + 1))
    for row in data["rollback"]:
        door = replace(DOORS["rtx4090-24g"], verify_tokens=row["width"], max_concurrent_seqs=1)
        assert draft.rollback_bytes(door) == row["after"] - row["before"]


def test_prefix_rollback_matches_live_bytes_and_scales_with_sessions():
    data = json.loads((Path(__file__).resolve().parents[2] / "docs/quant/tether-prefix-pool.json").read_text())
    assert [r["width"] for r in data["rollback"]] == list(range(2, 10))
    for factory in (qwen4_tether, qwen4_dflash2):
        old, new = factory(), factory(prefix_rollback=True)
        for r in data["rollback"]:
            if r["width"] > new.block_draft.block_rows:
                continue
            door = replace(DOORS["rtx4090-24g"], verify_tokens=r["width"], max_concurrent_seqs=3)
            assert new.block_draft.rollback_bytes(door) == 3 * (r["after"] - r["before"])
            rec = seed_candidates_for_door(door, new)[-1]
            a, b = (evaluate_recipe(rec, door, model) for model in (old, new))
            assert (a.runtime_scratch_gib_per_rank - b.runtime_scratch_gib_per_rank) * 2**30 == pytest.approx(3 * 62_914_560)
            assert a.est_tokens_per_round == b.est_tokens_per_round
            assert a.kv_gib_per_rank == b.kv_gib_per_rank
            # Three sessions can push both cliffs below the K3 native floor.
            # Check the actual released budget on a door with room above K3.
            roomy = replace(door, usable_vram_gib_per_rank=24.0)
            before, after = (estimate_cliff_routed_bpw(roomy, m, dense_k=rec.dense_k, head_k=rec.head_k,
                                                       offload_embed_host=rec.offload_embed_host)
                             for m in (old, new))
            assert (after - before) * old.total_routed_params / 8 == pytest.approx(3 * 62_914_560)
            if b.total_resident_gib_per_rank > door.max_resident_model_gib_per_rank and r["width"] >= 8:
                assert not a.feasible and not b.feasible
                assert estimate_cliff_routed_bpw(door, old, head_k=8) == 3


def test_measured_block_yield_uses_pooled_rounds_and_pins_configuration(tmp_path):
    profile = Path(__file__).resolve().parents[2] / "docs/quant/tether-acceptance.json"
    output = tmp_path / "plan.json"
    args = ["solve", "--model", "qwen4-35b-a3b", "--door", "rtx4090-24g",
            "--rounds", "1", "--verify-tokens", "9", "-o", str(output)]
    assert cli_main(args + ["--tether"]) == 0
    default = json.loads(output.read_text())["ledger"]
    measured = ["--acceptance-json", str(profile)]
    assert cli_main(args + ["--tether"] + measured) == 0
    plan = json.loads(output.read_text())
    led = plan["ledger"]
    assert plan["block_acceptance"]["receipt_sha256"] == json.loads(profile.read_text())["measurements"][-1]["receipt_sha256"]
    assert default["est_tokens_per_round"] == 5
    assert led["est_tokens_per_round"] == pytest.approx(3050 / 1226)
    assert led["est_tok_s_with_spec"] * led["est_verify_step_ms"] == pytest.approx(1000 * 3050 / 1226)
    assert led["total_resident_gib_per_rank"] == default["total_resident_gib_per_rank"]
    for flags in ([], ["--dflash2", "bf16", "--verify-tokens", "4"], ["--tether", "--verify-tokens", "7"]):
        with pytest.raises(SystemExit):
            cli_main(args + flags + measured)
    bad = json.loads(profile.read_text())
    bad["measurements"][-1]["accepted"] = 9623
    invalid = tmp_path / "bad.json"
    invalid.write_text(json.dumps(bad))
    with pytest.raises(SystemExit):
        cli_main(args + ["--tether", "--acceptance-json", str(invalid)])
    dflash = ["--verify-tokens", "4", "--acceptance-json", str(profile.with_name("dflash2-acceptance.json"))]
    with pytest.raises(SystemExit):
        cli_main(args + dflash + ["--dflash2", "q8"])
    assert cli_main(args + dflash + ["--dflash2", "q4"]) == 0
    assert json.loads(output.read_text())["ledger"]["est_tokens_per_round"] == pytest.approx(3048 / 1440)


def test_block_sweep_requires_plain_target_plus_only_drafter_weights():
    from tools.quant.memra_acceptance import check_residency

    plain = dict(mtp_loaded=False, target_pool_bytes={"used": 20_291_052_168},
                 loaded_pool_bytes={"used": 20_291_052_168})
    tether = dict(plain, loaded_pool_bytes={"used": 21_078_181_128})
    weight = qwen4_tether().block_draft.device_weight_bytes
    check_residency({}, {}, weight, "legacy")
    check_residency(plain, plain, 0, "plain")
    check_residency(plain, tether, weight, "tether")
    for cfg in ({}, dict(tether, mtp_loaded=True), dict(tether, loaded_pool_bytes=None),
                dict(tether, target_pool_bytes={"used": 21_014_973_064}),
                dict(tether, loaded_pool_bytes={"used": 21_078_181_129})):
        with pytest.raises(ValueError):
            check_residency(plain, cfg, weight, "bad")


def test_memra_acceptance_reconstructs_truncation_and_rejects_invented_counts():
    from tools.quant.memra_acceptance import reconstruct

    # First token, two accepted of three, one accepted of two, then a plain tail.
    spec = dict(rounds=2, accepted=3, drafted=5, round_wall_ms=[[4, 20], [6, 32], [7, 39]])
    assert reconstruct(spec, 7, 3, "example") == {"rounds": 2, "accepted": 3, "drafted": 5}
    assert reconstruct(dict(spec, block_widths=[[3, 3], [2, 2]]), 7, 3, "example")["drafted"] == 5
    for change in ({"drafted": 6}, {"accepted": 2}, {"accept_hist": [1, 0, 0, 1]},
                   {"adaptive": True}, {"cutoff": 0.15}, {"fixed_cost": 4.5},
                   {"block_widths": [[3, 2], [2, 2]]}, {"block_widths": [[3, 3]]},
                   {"round_wall_ms": [[4, 20], [6, 32]]}):
        with pytest.raises(ValueError):
            reconstruct({**spec, **change}, 7, 3, "example")


def test_tether_charges_live_state_only_as_traffic(tmp_path):
    model = qwen4_tether()
    door = replace(DOORS["rtx4090-24g"], verify_tokens=4, max_concurrent_seqs=3)
    rec = replace(seed_candidates_for_door(door, model)[-1], include_drafter=True)
    full = evaluate_recipe(rec, door, model)
    short = evaluate_recipe(rec, replace(door, context_tokens=128), model)
    assert full.drafter_gib_per_rank * 2**30 == 787_128_960
    assert short.kv_gib_per_rank == door.kv_pool_gib_per_rank
    assert full.kv_gib_per_rank * 2**30 == 3 * (779_190_272 + 89_128_960 + 83_886_080)
    assert full.execution_layout["state_per_sequence"]["block_kv_bytes"] == 0
    assert full.est_verify_step_ms > short.est_verify_step_ms
    assert full.est_verify_step_ms == evaluate_recipe(rec, replace(door, context_tokens=1024), model).est_verify_step_ms
    output = tmp_path / "plan.json"
    args = ["solve", "--model", model.id, "--door", door.id, "--rounds", "1",
            "--verify-tokens", "9", "--tether", "-o", str(output)]
    with pytest.raises(SystemExit):
        cli_main(args + ["--dflash2", "q4"])
    assert cli_main(args) == 0
    plan = json.loads(output.read_text())
    block = plan["recipe"]["block_draft"]
    assert block["block_rows"] == block["verify_tokens"] == 9
    assert block["kv_bytes"] == 0 and block["host_weight_bytes"] == 254_279_680
    assert block["target_read_bytes_per_round"] == 16_089_088
    assert len(block["target_layers"]) == 10 and "drafter" not in plan["exl3_moe_plan"]


@pytest.mark.parametrize("model", [qwen4_tether(), qwen4_dflash2()])
def test_block_verify_width_moves_the_residency_cliff(model):
    door = replace(DOORS["rtx4090-24g"], verify_tokens=3, max_concurrent_seqs=2)
    rec = seed_candidates_for_door(door, model)[-1]
    cliff = estimate_cliff_routed_bpw(door, model, dense_k=rec.dense_k, head_k=rec.head_k,
                                      offload_embed_host=rec.offload_embed_host)
    rec = replace(rec, routed_target_bpw=cliff - 0.001)
    small = evaluate_recipe(rec, door, model)
    large = evaluate_recipe(rec, replace(door, verify_tokens=4), model)
    assert small.total_resident_gib_per_rank < door.max_resident_model_gib_per_rank
    assert large.total_resident_gib_per_rank > door.max_resident_model_gib_per_rank
    assert large.kv_gib_per_rank == small.kv_gib_per_rank
    # One additional retained row in each session, independent of draft precision.
    extra = (large.total_resident_gib_per_rank - small.total_resident_gib_per_rank) * 2**30
    assert extra == pytest.approx(2 * 63_930_372)
    plain = replace(rec, include_drafter=False)
    plain_door = replace(door, executor="memra", verify_tokens=1)
    assert evaluate_recipe(plain, plain_door, MODELS[model.id]).runtime_scratch_gib_per_rank == 1.20


def test_block_draft_shared_head_is_read_once_per_round():
    model = qwen4_dflash2()
    door = replace(DOORS["rtx4090-24g"], executor="generic")
    rec = replace(seed_candidates_for_door(door, model)[-1], include_drafter=True)
    def shared_cost(width):
        d = replace(door, verify_tokens=width)
        return (evaluate_recipe(rec, d, model).est_verify_step_ms
                - evaluate_recipe(rec, d, replace(model, drafter_shares_head=False)).est_verify_step_ms)
    assert shared_cost(2) > 0
    assert shared_cost(8) == pytest.approx(shared_cost(2))


def test_pixelml_3bpw_pruned_on_2x_spark_1m():
    door = DOORS["2x-spark-1m"]
    model = MODELS["dsv41-flash-1214"]
    pixelml = CandidateRecipe(
        name="pixelml_3bpw",
        scheme="exl3",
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
    )
    led = evaluate_recipe(pixelml, door, model)
    assert not led.feasible
    assert any("exceeds door ceiling" in r for r in led.prune_reasons)


def test_allocator_invariants_super_rtaq_and_drafter_floor():
    model = MODELS["dsv41-flash-1214"]
    stats = synthetic_calibration_stats(model, seed=11)
    rec = CandidateRecipe(
        name="test_alloc",
        scheme="exl3",
        routed_target_bpw=2.76,
        decode_bpw_cap=2.84,
        allowed_k_grid=(2.0, 3.0, 4.0, 5.0),
        dense_k=4.0,
        wo_a_k=5.0,
        head_k=5.0,
        drafter_dense_k=5.0,
        drafter_expert_k=3.0,
        super_expert_energy_share=0.15,
        super_expert_min_k=5.0,
        rtaq_top_fraction=0.02,
        rtaq_min_k=4.0,
        drafter_Tap_min_k=3.0,
        k_bucket_penalty=1.0,
    )
    plan = allocate_routed_experts(rec, model, stats, default_v41_alpha(model.num_layers))
    assert len(plan) == 40
    for tap_l in (37, 38, 39):
        assert min(plan[tap_l]) >= 3.0
    st1 = stats[1]
    super_e = max(range(len(st1.out_energy)), key=lambda i: st1.out_energy[i])
    assert plan[1][super_e] >= 5.0
    mean_k = sum(sum(v) for v in plan.values()) / float(model.total_routed_experts)
    assert abs(mean_k - 2.76) < 0.03


def test_recursive_solver_converges_on_spark_and_rtx4090():
    # 1) DeepSeek-V4.1-Flash-1214 on 2x DGX Spark (1M context) -> ~2.75-2.88 bpw cliff
    s_spark = RecursiveQuantSolver(DOORS["2x-spark-1m"], MODELS["dsv41-flash-1214"])
    r_spark = s_spark.solve(max_rounds=3)
    assert len(r_spark.rounds) == 3
    assert len(r_spark.pareto_frontier) >= 2
    assert r_spark.recommended is not None
    rec_s, led_s = r_spark.recommended
    assert led_s.feasible
    assert 2.60 <= rec_s.routed_target_bpw <= 2.95
    assert led_s.total_resident_gib_per_rank <= DOORS["2x-spark-1m"].max_resident_model_gib_per_rank

    # 2) Qwen4-35B-A3B on 1x RTX 4090 (24 GB) -> analytical cliff ~3.9-4.1 bpw (NOT stuck below 3.40!)
    cliff_4090 = estimate_cliff_routed_bpw(
        DOORS["rtx4090-24g"], MODELS["qwen4-35b-a3b"], dense_k=8.0, wo_a_k=8.0, head_k=6.0,
        include_drafter=False, offload_embed_host=True,
    )
    assert 3.80 <= cliff_4090 <= 4.20

    s_4090 = RecursiveQuantSolver(
        DOORS["rtx4090-24g"], MODELS["qwen4-35b-a3b"], eps_2d=QWEN4_L12_EMPIRICAL_REL_MSE_SAUCE
    )
    r_4090 = s_4090.solve(max_rounds=3)
    assert r_4090.recommended is not None
    rec_q, led_q = r_4090.recommended
    assert led_q.feasible
    assert rec_q.routed_target_bpw >= 3.70
    assert led_q.total_resident_gib_per_rank <= DOORS["rtx4090-24g"].max_resident_model_gib_per_rank
    # Every layer must obey ExLlamaV3 MultiLinear uniform K_gu(l) and uniform K_down(l)
    for l in range(MODELS["qwen4-35b-a3b"].num_layers):
        assert len(set(rec_q.per_layer_k[l])) == 1
        assert len(set(rec_q.per_layer_k_down[l])) == 1


def test_empirical_2d_eps_normalization_and_convex_hull():
    pairs = sorted(QWEN4_L12_EMPIRICAL_REL_MSE_SAUCE.keys())
    hull_raw = lower_convex_hull_2d(pairs, QWEN4_L12_EMPIRICAL_REL_MSE_SAUCE)
    norm_tbl = normalize_empirical_eps_2d(QWEN4_L12_EMPIRICAL_REL_MSE_SAUCE, sauce=True)
    hull_norm = lower_convex_hull_2d(pairs, norm_tbl)
    assert hull_raw == hull_norm
    # Empirical Qwen4 L12 verification: (3.5, 5.0) dominates (4.0, 4.0), and (3.5, 3.5) is above the hull
    assert (3.5, 5.0) in hull_raw
    assert (4.0, 4.0) not in hull_raw
    assert (3.5, 3.5) not in hull_raw
    assert hull_raw == [(3.0, 3.0), (3.0, 4.0), (3.5, 4.0), (3.5, 5.0), (4.0, 5.0), (5.0, 5.0), (5.0, 6.0), (6.0, 6.0), (6.0, 7.0), (7.0, 7.0), (7.0, 8.0), (8.0, 8.0)]


def test_killtest_gates():
    assert abs(kendall_tau([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-9
    assert abs(kendall_tau([1, 2, 3, 4], [40, 30, 20, 10]) + 1.0) < 1e-9
    assert eval_headroom_killtest(11.5, 4.0).passed
    assert not eval_headroom_killtest(3.0, 4.0).passed
    assert eval_proxy_rank_killtest([1, 2, 3, 4, 5], [1, 2, 4, 3, 5]).passed
    assert not eval_fusion_tax_killtest(31.2, 30.8).passed


def test_2d_asymmetric_convex_hull_dominates_1d_and_exports_plan():
    door = DOORS["2x-spark-1m"]
    model = MODELS["dsv41-flash-1214"]
    stats = synthetic_calibration_stats(model, seed=1214)
    alpha = default_v41_alpha(model.num_layers)

    rec_1d = CandidateRecipe(
        name="up28d_1d_baseline",
        scheme="exl3",
        routed_target_bpw=2.78,
        decode_bpw_cap=2.98,
        allowed_k_grid=(2.0, 3.0, 4.0, 5.0),
        dense_k=5.0,
        wo_a_k=5.0,
        head_k=5.0,
        drafter_dense_k=5.0,
        drafter_expert_k=3.0,
        super_expert_energy_share=0.15,
        super_expert_min_k=5.0,
        rtaq_top_fraction=0.02,
        rtaq_min_k=4.0,
        drafter_Tap_min_k=3.0,
        k_bucket_penalty=1.0,
        encoder_sauce="stock",
    )
    k1_gu, k1_d = allocate_routed_experts_2d(rec_1d, model, stats, alpha)
    rec_1d = replace(rec_1d, per_layer_k=k1_gu, per_layer_k_down=k1_d)
    led_1d = evaluate_recipe(rec_1d, door, model, stats, alpha)

    rec_2d = replace(
        rec_1d,
        name="drinkme_2d_asym_sauce",
        allowed_2d_pairs=((2.0, 2.0), (2.0, 3.0), (3.0, 3.0), (3.0, 4.0), (4.0, 4.0), (4.0, 5.0), (5.0, 5.0)),
        encoder_sauce="swiglu_2hess_gptaq",
        rtaq_min_k=3.33,
        per_layer_k=None,
        per_layer_k_down=None,
    )
    k2_gu, k2_d = allocate_routed_experts_2d(rec_2d, model, stats, alpha)
    rec_2d = replace(rec_2d, per_layer_k=k2_gu, per_layer_k_down=k2_d)
    led_2d = evaluate_recipe(rec_2d, door, model, stats, alpha)

    assert led_1d.feasible and led_2d.feasible
    assert led_2d.est_kl_proxy < led_1d.est_kl_proxy * 0.90
    plan_json = export_exl3_moe_plan(rec_2d, model, stats, alpha)
    assert plan_json["format"] == "exl3_moe_plan"
    assert "k_down" in plan_json["layers"]["0"]
    assert "drafter" in plan_json
    assert plan_json["summary"]["bpw"] <= 2.785


def test_cli_solve_exports_k_and_k_down(tmp_path):
    out_p = tmp_path / "plan_qwen4_4090.json"
    rc = cli_main(["solve", "--door", "rtx4090-24g", "--model", "qwen4-35b-a3b", "--rounds", "2", "-o", str(out_p)])
    assert rc == 0
    data = json.loads(out_p.read_text())
    assert data["door"] == "rtx4090-24g"
    assert data["model"] == "qwen4-35b-a3b"
    assert "k_down" in data["layers"]["0"]
    assert "exl3_moe_plan" in data


def test_high_bitrate_cliff_guard_prevents_k3_tail_starvation():
    model = MODELS["qwen4-35b-a3b"]
    stats = synthetic_calibration_stats(model, seed=4090)
    alpha = default_v41_alpha(model.num_layers)
    rec = CandidateRecipe(
        name="cliff_guard_check",
        scheme="exl3",
        routed_target_bpw=3.9834,
        decode_bpw_cap=4.15,
        allowed_k_grid=(3.0, 3.5, 4.0, 5.0),
        allowed_2d_pairs=((3.0, 3.0), (3.0, 4.0), (3.5, 4.0), (3.5, 5.0), (4.0, 4.0), (4.0, 5.0), (5.0, 5.0)),
        encoder_sauce="swiglu_2hess_gptaq",
        dense_k=8.0,
        wo_a_k=8.0,
        head_k=6.0,
        drafter_dense_k=4.0,
        drafter_expert_k=4.0,
        super_expert_energy_share=0.0,
        super_expert_min_k=4.0,
        rtaq_top_fraction=0.02,
        rtaq_min_k=3.66,
        drafter_Tap_min_k=3.66,
        k_bucket_penalty=1.0,
        include_drafter=False,
    )
    k_gu, k_d = allocate_routed_layers_2d(rec, model, stats, alpha, QWEN4_L12_EMPIRICAL_REL_MSE_SAUCE)
    for l in range(model.num_layers):
        assert k_gu[l][0] >= 3.5, f"Layer {l} dropped below K_gu=3.5 cliff!"
        assert k_d[l][0] >= 4.0


def test_qwen4_rtx5090_32g_and_1x_spark_128g_uma_ple_accounting():
    model = MODELS["qwen4-35b-a3b"]
    # Discrete GPU: budget the complete ng8 file on the host.
    s_5090 = RecursiveQuantSolver(DOORS["rtx5090-32g"], model, eps_2d=QWEN4_L12_EMPIRICAL_REL_MSE_SAUCE)
    r_5090 = s_5090.solve(max_rounds=2)
    assert r_5090.recommended is not None
    rec_5, led_5 = r_5090.recommended
    assert led_5.feasible
    assert led_5.host_pinned_gib >= 20_800_491_544 / 2**30
    assert 5.05 <= rec_5.routed_target_bpw <= 5.85
    assert rec_5.dense_k == 8.0 and rec_5.head_k >= 6.0

    # On Spark the CPU embedding table shares the GPU's memory pool.
    s_spk = RecursiveQuantSolver(DOORS["1x-spark-128g"], model, eps_2d=QWEN4_L12_EMPIRICAL_REL_MSE_SAUCE)
    r_spk = s_spk.solve(max_rounds=2)
    assert r_spk.recommended is not None
    rec_k, led_k = r_spk.recommended
    assert led_k.feasible
    assert led_k.host_pinned_gib == 0.0
    assert led_k.head_embed_gib_per_rank > 19.0  # PLE + embed + head all accounted inside UMA!
    assert led_k.total_resident_gib_per_rank <= DOORS["1x-spark-128g"].max_resident_model_gib_per_rank
    assert rec_k.routed_target_bpw >= 5.80
