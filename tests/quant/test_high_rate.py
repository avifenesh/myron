import json
from dataclasses import replace
from itertools import pairwise

import pytest

from drinkme.allocator import export_exl3_moe_plan, k_to_char, synthetic_calibration_stats
from drinkme.cli import main
from drinkme.contracts import ExpertLayerStats
from drinkme.doors import DOORS, MODELS
from drinkme.ledger import evaluate_recipe, routed_overhead_bpw
from drinkme.pass1_sauce import check_trellis, expert_rates
from drinkme.solver import RecursiveQuantSolver, estimate_cliff_routed_bpw, seed_candidates_for_door


QWEN = MODELS["qwen4-35b-a3b"]
SPARK = DOORS["1x-spark-128g"]


def test_unallocated_memra_rate_is_an_estimate_not_a_feasible_plan():
    door = replace(DOORS["rtx5090-32g"], executor="memra")
    seed = seed_candidates_for_door(door, QWEN)[0]
    for pairs, grid in ((None, (8,)), (((8, 8),), (4, 8))):
        rec = replace(seed, routed_target_bpw=4, decode_bpw_cap=0,
                      allowed_k_grid=grid, allowed_2d_pairs=pairs)
        est = evaluate_recipe(rec, door, QWEN)
        _, actual = RecursiveQuantSolver(door, QWEN)._eval_one(rec)
        assert not est.feasible and not est.execution_layout["allocated"]
        assert any("unallocated" in reason for reason in est.prune_reasons)
        assert est.routed_gib_per_rank == actual.routed_gib_per_rank
        assert not actual.feasible and actual.total_resident_gib_per_rank > door.max_resident_model_gib_per_rank


def test_decode_cap_counts_hot_experts_and_excludes_metadata():
    model = replace(QWEN, num_layers=1, num_routed_experts=16, drafter_reads_layers=())
    door = replace(DOORS["2x-spark-1m"], verify_tokens=1)
    hot = [1] * 8 + [0] * 8
    stats = {0: ExpertLayerStats(0, 1, hot, hot, hot, hot)}
    solver = RecursiveQuantSolver(door, model, stats)
    rec = replace(seed_candidates_for_door(door, model)[-1], allowed_k_grid=(4, 8), allowed_2d_pairs=None,
                  super_expert_energy_share=0, rtaq_top_fraction=0, k_bucket_penalty=0,
                  routed_target_bpw=8, decode_bpw_cap=7.94)
    plan, ledger = solver._eval_one(rec)
    assert ledger.feasible and 7 <= ledger.usage_weighted_bpw - routed_overhead_bpw(door, model) <= 7.94
    assert export_exl3_moe_plan(plan, model, stats)["summary"]["decode_bpw"] <= 7.94
    forced = replace(rec, per_layer_k={0: [8] * 8 + [4] * 8})
    violation = evaluate_recipe(forced, door, model, stats)
    assert not violation.feasible and any("decode" in reason for reason in violation.prune_reasons)
    with pytest.raises(ValueError, match="decode"):
        export_exl3_moe_plan(forced, model, stats)
    for bad in ({}, {0: replace(stats[0], counts=[0] * 16)},
                {0: replace(stats[0], counts=[0] * 7 + [1] * 9)}):
        with pytest.raises(ValueError, match="statistics"):
            evaluate_recipe(forced, door, model, bad)
        with pytest.raises(ValueError, match="statistics"):
            export_exl3_moe_plan(forced, model, bad)
    assert evaluate_recipe(replace(forced, decode_bpw_cap=8), door, model, stats).feasible
    assert evaluate_recipe(replace(forced, decode_bpw_cap=0), door, model, stats).feasible
    for d in (door, replace(door, expert_granularity="per_layer_2d")):
        _, impossible = RecursiveQuantSolver(d, model, stats)._eval_one(replace(rec, allowed_k_grid=(8,)))
        assert not impossible.feasible


def test_assignment_totals_match_the_router_even_on_small_synthetic_banks():
    for n in (8, 9, 16, 256):
        model = replace(QWEN, num_layers=1, num_routed_experts=n)
        stats = synthetic_calibration_stats(model)
        row = stats[0]
        assert sum(row.counts) == row.tokens * 8 and max(row.counts) <= row.tokens
        RecursiveQuantSolver(SPARK, model, stats)
        for hits in (1, 7, min(9, n)):
            measured = replace(row, tokens=1, counts=[int(i < hits) for i in range(n)])
            if hits == 8:
                RecursiveQuantSolver(SPARK, model, {0: measured})
            else:
                with pytest.raises(ValueError, match="statistics"):
                    RecursiveQuantSolver(SPARK, model, {0: measured})


def test_equal_allocations_do_not_get_credit_for_unused_routing_flags():
    door = replace(SPARK, executor="memra", max_concurrent_seqs=1)
    solver = RecursiveQuantSolver(door, QWEN)
    seed = replace(seed_candidates_for_door(door, QWEN)[0], allowed_k_grid=(8,),
                   routed_target_bpw=8, decode_bpw_cap=8)
    a, first = solver._eval_one(seed)
    b, second = solver._eval_one(replace(seed, rtaq_top_fraction=0.02, super_expert_energy_share=0.2))
    assert (a.per_layer_k, a.per_layer_k_down) == (b.per_layer_k, b.per_layer_k_down)
    assert first.est_kl_proxy == second.est_kl_proxy


def test_k8_and_bandwidth_anchors_survive_the_memory_cliff():
    assert estimate_cliff_routed_bpw(SPARK, QWEN) == 8
    result = RecursiveQuantSolver(SPARK, QWEN).solve(max_rounds=1)
    rates = {round(led.effective_routed_bpw - routed_overhead_bpw(SPARK, QWEN), 4)
             for _, led in result.pareto_frontier}
    assert {5, 6, 7, 8} <= rates
    recipe = next(r for r, _ in result.pareto_frontier if r.routed_target_bpw == 8)
    plan = export_exl3_moe_plan(recipe, QWEN)
    assert list(plan["layers"]) == [str(i) for i in range(40)]
    assert all(row == {"k": "8" * 256} for row in plan["layers"].values())
    assert plan["drafter"]["layers"]["40"]["k"] == "4" * 256
    # K8 heads used to be strictly dominated by K7 on both cost and error.
    heads = [evaluate_recipe(replace(recipe, head_k=k), SPARK, QWEN) for k in (6, 7, 8, 16)]
    assert all(a.head_embed_gib_per_rank < b.head_embed_gib_per_rank and a.est_kl_proxy > b.est_kl_proxy
               for a, b in pairwise(heads))


def test_mixed_expert_k8_is_grouped_only_where_needed():
    door = DOORS["2x-spark-1m"]
    model = replace(QWEN, num_layers=2, num_routed_experts=8)
    recipe = seed_candidates_for_door(door, model)[-1]
    pairs = {0: [2, 3] * 4, 1: [6, 7, 8, 8] * 2}
    recipe = replace(recipe, allowed_k_grid=(2, 3, 6, 7, 8), allowed_2d_pairs=None,
                     per_layer_k=pairs, per_layer_k_down=pairs)
    a = evaluate_recipe(recipe, door, model)
    b = evaluate_recipe(recipe, replace(door, launch_overhead_us_per_k_bucket=0), model)
    assert a.est_decode_m1_ms - b.est_decode_m1_ms == pytest.approx(2 * door.launch_overhead_us_per_k_bucket / 1000)
    # Each rank keeps full hidden-axis signs and only its intermediate slice.
    codes = sum(sum(row) for row in pairs.values()) * 3 * 2048 * 256 // 8
    signs = 2 * 8 * 3 * (2048 + 256) * 2
    assert a.routed_gib_per_rank * 2**30 == pytest.approx(codes + signs)
    assert not evaluate_recipe(recipe, SPARK, model).feasible
    assert export_exl3_moe_plan(recipe, model, door=door)["layers"]["0"]["k"] == "23" * 4
    with pytest.raises(ValueError, match="uniform"):
        export_exl3_moe_plan(recipe, model, door=SPARK)
    with pytest.raises(ValueError, match="No EXL3"):
        export_exl3_moe_plan(recipe, model, door=DOORS["m5pro-64g-256k"])
    with pytest.raises(ValueError, match="divisible"):
        export_exl3_moe_plan(recipe, replace(model, moe_interm_size=2304), door=DOORS["4x-pro6000-tp4"])


def test_plan_requires_exact_layer_expert_and_draft_coverage():
    model = replace(QWEN, num_layers=1, num_routed_experts=2)
    r = replace(seed_candidates_for_door(SPARK, model)[0], allowed_k_grid=(3.5, 8), per_layer_k={0: [3.5, 8]})
    with pytest.raises(ValueError, match="stored code rate 5.75"):
        export_exl3_moe_plan(r, model)
    r = replace(r, routed_target_bpw=5.75)
    assert export_exl3_moe_plan(r, model)["layers"]["0"]["k"] == "c8"
    for changes in (dict(scheme="oq4e"), dict(per_layer_k={1: [2, 2]}),
                    dict(per_layer_k_down={}), dict(per_layer_k_down={0: [3]}),
                    dict(per_layer_k={0: [2, 3, 4]}), dict(drafter_expert_k=4.25)):
        with pytest.raises(ValueError):
            export_exl3_moe_plan(replace(r, **changes), model)
    with pytest.raises(ValueError):
        export_exl3_moe_plan(r, replace(model, drafter_layers=3))
    for rate in (0, True, 1.25, 4.5, 8.5, 9, 10, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            k_to_char(rate)
    row = [1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6]
    with pytest.raises(ValueError, match="MAX_K_GROUPS"):
        export_exl3_moe_plan(replace(r, per_layer_k={0: row}), replace(model, num_routed_experts=9))
    with pytest.raises(ValueError, match="MAX_K_GROUPS"):
        expert_rates({"k": "1a2b3c456"}, 9)


def test_pass1_preserves_half_steps_and_checks_resumed_trellises():
    rates = expert_rates({"k": "ab8", "k_down": "3c7"}, 3)
    assert rates == [(1.5, 3), (2.5, 3.5), (8, 7)]
    assert expert_rates({"k": [1, 2.5]}, 2) == [(1, 1), (2.5, 2.5)]
    check_trellis("w3", (320, 144, 40), rates[1], 12, 1)
    check_trellis("w2", (144, 320, 56), rates[1], 12, 1)
    with pytest.raises(ValueError, match="K=3.5"):
        check_trellis("w2", (144, 320, 48), rates[1], 12, 1)
    for row in ({"k": "38"}, {"k": "abc", "k_down": "23"}, {"k": "399"}):
        with pytest.raises(ValueError):
            expert_rates(row, 3)


def test_ledger_cannot_mark_an_incomplete_or_unencodable_plan_feasible():
    model = replace(QWEN, num_layers=2, num_routed_experts=8)
    r = seed_candidates_for_door(SPARK, model)[-1]
    complete = {0: [4] * 8, 1: [4] * 8}
    for gu, down in (({0: [8]}, None), ({}, None), (None, complete), (complete, {}),
                     (complete, {0: [4], 1: [4]}), (complete, {0: [4.5] * 8, 1: [4] * 8}),
                     (complete, {0: [1, True] * 4, 1: [4] * 8})):
        bad = replace(r, per_layer_k=gu, per_layer_k_down=down)
        with pytest.raises(ValueError):
            evaluate_recipe(bad, SPARK, model)
        with pytest.raises(ValueError):
            export_exl3_moe_plan(bad, model)


def test_unsupported_or_infeasible_cli_keeps_output_intact(tmp_path, capsys):
    path = tmp_path / "plan.json"
    path.write_text("original")
    def solve(door, model=QWEN.id, *extra):
        return main(["solve", "--model", model, "--door", door, "--rounds", "1", "-o", str(path), *extra])

    with pytest.raises(SystemExit) as error:
        solve("m5pro-64g-256k")
    assert error.value.code == 2
    assert solve("rtx4090-24g", "dsv41-flash-1214") == 1
    assert solve("4x-pro6000-tp4", "dsv41-flash-1214") == 1
    assert "divisible by 128" in capsys.readouterr().err
    assert path.read_text() == "original"
    assert solve("rtx4090-24g") == 0
    plan = json.loads(path.read_text())
    assert plan["revision"] == QWEN.revision
    assert plan["exl3_moe_plan"]["summary"]["decode_bpw"] == pytest.approx(
        plan["ledger"]["usage_weighted_bpw"] - routed_overhead_bpw(DOORS["rtx4090-24g"], QWEN), abs=5e-5
    )


def test_bad_measurements_never_silently_produce_a_plan(tmp_path, capsys):
    out = tmp_path / "plan.json"
    out.write_text("existing plan")
    table = tmp_path / "calibration.json"
    args = ["solve", "--door", "rtx4090-24g", "--model", QWEN.id, "--rounds", "1", "-o", str(out)]
    for option, data in (("--eps", "4:NaN"), ("--eps", "4:-0.1"), ("--eps", "4:1,4.0:2"),
                         ("--eps2d-json", '{"3/4":1,"3.0,4":2}'), ("--eps2d-json", '{"3/4":0,"3/4":1}'),
                         ("--alpha-json", '{"alpha":{}}'), ("--alpha-json", '{"0":1}'),
                         ("--stats-dir", '{"count":[1],"tokens":1,"out_energy":[1],"tshare":[]}')):
        table.write_text(data)
        (tmp_path / "layer_00.json").write_text(data)
        value = {"--eps": data, "--stats-dir": str(tmp_path)}.get(option, str(table))
        assert main([*args, option, value]) == 2
        assert "Cannot load calibration" in capsys.readouterr().err
        assert out.read_text() == "existing plan"


def test_equal_cost_calibration_override_changes_allocation_and_ledger_together():
    # The measured asymmetric point beats K4/K4. An explicit diagonal
    # override makes the symmetric point better, at the same payload.
    model = replace(QWEN, num_layers=1, num_routed_experts=16)
    door = replace(DOORS["rtx4090-24g"], verify_tokens=1)
    points = {(4, 4): 0.008, (3.5, 5): 0.007}
    recipe = replace(seed_candidates_for_door(door, model)[-1], routed_target_bpw=4,
                     allowed_2d_pairs=tuple(points), include_drafter=False, encoder_sauce="swiglu_2hess_gptaq")
    measured = RecursiveQuantSolver(door, model, eps_2d=points)
    override = RecursiveQuantSolver(door, model, eps_2d=points, eps_table={4: 0.00001})
    a, la = measured._eval_one(recipe)
    b, lb = override._eval_one(recipe)
    assert (a.per_layer_k[0][0], a.per_layer_k_down[0][0]) == (3.5, 5)
    assert (b.per_layer_k[0][0], b.per_layer_k_down[0][0]) == (4, 4)
    assert la.routed_gib_per_rank == lb.routed_gib_per_rank
    assert lb.est_kl_proxy < la.est_kl_proxy
