"""Project limits must hold through allocation, ranking, accounting and export."""

from dataclasses import replace
import json
import math
from pathlib import Path

import pytest

from drinkme.allocator import LayerBudgetError, allocate_routed_experts_2d, export_exl3_moe_plan
from drinkme.cli import main
from drinkme.contracts import Constraints, ExpertLayerStats
from drinkme.doors import DOORS, MODELS
from drinkme.ledger import evaluate_recipe
from drinkme.solver import RecursiveQuantSolver, mark_pareto, seed_candidates_for_door

ROOT = Path(__file__).resolve().parents[2]
ADA = DOORS["rtx4090-24g"]
PAIR = replace(DOORS["2x-spark-1m"], verify_tokens=1)
QWEN = MODELS["qwen4-35b-a3b"]
SMALL = replace(QWEN, num_layers=1, num_routed_experts=8, drafter_reads_layers=())


def expert_seed():
    return replace(seed_candidates_for_door(PAIR, SMALL)[-1], allowed_2d_pairs=None, allowed_k_grid=(3, 4),
                   routed_target_bpw=3.125, decode_bpw_cap=0, k_bucket_penalty=0,
                   super_expert_energy_share=0, rtaq_top_fraction=0)


def test_expert_budget_is_not_a_hint_even_with_spare_memory():
    solver = RecursiveQuantSolver(PAIR, SMALL)
    impossible = replace(expert_seed(), allowed_k_grid=(4,), routed_target_bpw=3)
    with pytest.raises(LayerBudgetError, match="minimum expert"):
        allocate_routed_experts_2d(impossible, SMALL, solver.stats)
    _, rejected = solver._eval_one(impossible)
    assert not rejected.feasible and rejected.routed_code_bpw is None
    forced = replace(impossible, per_layer_k={0: [4] * 8})
    ledger = evaluate_recipe(forced, PAIR, SMALL, solver.stats)
    assert not ledger.feasible and ledger.budget_remaining_gib_per_rank > 0
    with pytest.raises(ValueError, match="stored code rate"):
        export_exl3_moe_plan(forced, SMALL, solver.stats, door=PAIR)
    exact = expert_seed()
    below = replace(exact, routed_target_bpw=math.nextafter(3.125, 0))
    assert solver._eval_one(exact)[1].routed_code_bpw == 3.125
    assert solver._eval_one(below)[1].routed_code_bpw == 3.0


def test_traffic_cap_can_spend_more_on_cold_experts():
    model = replace(SMALL, num_routed_experts=16)
    hot = [1] * 8 + [0] * 8
    stats = {0: ExpertLayerStats(0, 1, hot, [1] * 16, [1] * 16, [1] * 16)}
    solver = RecursiveQuantSolver(PAIR, model, stats, constraints=Constraints(max_routed_bpw=4, max_decode_bpw=3.5))
    rec, ledger = solver._eval_one(replace(expert_seed(), routed_target_bpw=5, allowed_k_grid=(3, 4, 5)))
    assert ledger.feasible and rec.decode_bpw_cap == 3.5
    assert ledger.routed_code_bpw == 4 and ledger.decode_code_bpw <= 3.5
    assert ledger.usage_weighted_bpw > ledger.decode_code_bpw
    plan = export_exl3_moe_plan(rec, model, stats, door=PAIR)
    assert plan["summary"]["decode_bpw"] == ledger.decode_code_bpw


def test_limits_never_expand_device_or_host_capacity():
    loose = Constraints(max_resident_gib=1000, max_host_gib=1000, max_kl_proxy=10)
    for door in (ADA, PAIR, DOORS["m5pro-64g-256k"]):
        effective = loose.bind(door)
        assert effective.max_resident_model_gib_per_rank == door.max_resident_model_gib_per_rank
        assert effective.host_ram_offload_gib == door.host_ram_offload_gib
        assert effective.max_kl_nats == door.max_kl_nats
    small = Constraints(max_resident_gib=19, max_host_gib=0, max_kl_proxy=0).bind(ADA)
    assert small.max_resident_model_gib_per_rank == 19
    assert small.host_ram_offload_gib == small.max_kl_nats == 0
    assert small.usable_vram_gib_per_rank == ADA.usable_vram_gib_per_rank
    assert small.safety_headroom_gib_per_rank == ADA.safety_headroom_gib_per_rank
    assert ADA.max_resident_model_gib_per_rank > 20


@pytest.mark.parametrize("bad", [
    {"max_routed_bpw": math.nan}, {"max_decode_bpw": 0}, {"max_kl_proxy": -1},
    {"max_host_gib": True}, {"max_resident_gib": math.inf}, {"max_decode_bpw": 8.5},
    {"min_est_tok_s": 0}, {"objective": "unknown"}, {"min_gate_up_k": .5},
    {"min_down_k": 8.5}, {"min_gate_up_k": False}, {"min_down_k": math.nan},
])
def test_invalid_limits_are_rejected(bad):
    with pytest.raises(ValueError):
        Constraints(**bad)


def test_pareto_does_not_collapse_nearby_quality_and_speed_extremes():
    rec, led = RecursiveQuantSolver(PAIR, SMALL)._eval_one(expert_seed())
    def point(name, kl, speed, gib):
        return replace(rec, name=name), replace(led, est_kl_proxy=kl, est_tok_s_with_spec=speed,
                                                total_resident_gib_per_rank=gib)
    precise = point("precise", .01, 100, 20)
    fast = point("fast", .0100000001, 100.0001, 19)
    heavier = point("heavier", .01, 100, 21)
    dominated = point("dominated", .0100000001, 100, 18)
    assert mark_pareto([fast, heavier, dominated, precise]) == [precise, fast]
    fast[1].feasible = False
    assert mark_pareto([precise, fast]) == [precise] and not fast[1].pareto_optimal


@pytest.mark.parametrize("objective", ["speed", "quality", "balanced"])
def test_both_limits_survive_recursive_refinement(objective):
    limits = Constraints(max_resident_gib=20, max_host_gib=3, max_routed_bpw=3.2, max_decode_bpw=3.12,
                         max_kl_proxy=.005, min_est_tok_s=100, objective=objective)
    solver = RecursiveQuantSolver(replace(ADA, executor="memra"), QWEN, constraints=limits)
    result = solver.solve(max_rounds=2)
    feasible = [l for _, l in result.all_evaluated if l.feasible]
    assert result.rounds[1].evaluated > 0 and result.recommended in result.pareto_frontier
    for l in feasible:
        assert l.total_resident_gib_per_rank <= 20 and l.host_pinned_gib <= 3
        assert l.routed_code_bpw <= 3.2 and l.decode_code_bpw <= 3.12
        assert l.est_kl_proxy <= .005 and l.est_tok_s_with_spec >= 100
    chosen = result.recommended[1]
    if objective == "quality":
        assert chosen.est_kl_proxy == min(l.est_kl_proxy for l in feasible)
    elif objective == "speed":
        assert chosen.est_tok_s_with_spec == max(l.est_tok_s_with_spec for l in feasible)
    else:
        assert chosen.recipe_name == result.rounds[-1].best_balanced_name


@pytest.mark.parametrize("gu,down", [(4, 3), (3.5, 3), (3, 5)])
def test_exact_projection_floor_endpoint_is_a_candidate(gu, down):
    target = (2 * gu + down) / 3
    limits = Constraints(min_gate_up_k=gu, min_down_k=down, max_routed_bpw=target, max_decode_bpw=target)
    door = replace(DOORS["rtx5090-32g"], executor="memra", verify_tokens=1)
    solver = RecursiveQuantSolver(door, QWEN, constraints=limits)
    result = solver.solve(2)
    assert result.recommended
    for rec, ledger in result.pareto_frontier:
        assert ledger.routed_code_bpw == ledger.decode_code_bpw == target
        assert all(set(row) == {gu} for row in rec.per_layer_k.values())
        assert all(set(row) == {down} for row in rec.per_layer_k_down.values())
        export_exl3_moe_plan(rec, QWEN, solver.stats, solver.alpha, door=door)
    below = replace(limits, max_routed_bpw=math.nextafter(target, 0))
    assert not RecursiveQuantSolver(door, QWEN, constraints=below).solve(1).recommended


@pytest.mark.parametrize("door", [ADA, PAIR])
def test_filter_projections_before_breaking_equal_payload_ties(door):
    # Either pair costs exactly four bpw. The cheaper distortion is forbidden.
    rates = {(3.5, 5): .0003, (4, 4): .0006}
    rec = replace(expert_seed(), allowed_2d_pairs=tuple(rates), routed_target_bpw=4, decode_bpw_cap=4)
    for field, floor, want in (("min_gate_up_k", 3.51, (4, 4)), ("min_down_k", 4.01, (3.5, 5))):
        limits = Constraints(**{field: floor})
        solver = RecursiveQuantSolver(door, SMALL, eps_2d=rates, constraints=limits)
        plan, ledger = solver._eval_one(rec)
        assert ledger.feasible and ledger.routed_code_bpw == 4
        assert set(zip(plan.per_layer_k[0], plan.per_layer_k_down[0], strict=True)) == {want}
        bad = next(p for p in rates if p != want)
        forged = replace(plan, per_layer_k={0: [bad[0]] * 8}, per_layer_k_down={0: [bad[1]] * 8})
        assert not evaluate_recipe(forged, door, SMALL, solver.stats).feasible
        with pytest.raises(ValueError, match="projection"):
            export_exl3_moe_plan(forged, SMALL, solver.stats, door=door)
        stricter = replace(rec, min_gate_up_k=4, min_down_k=5)
        assert not solver._eval_one(stricter)[1].feasible


def test_down_floor_preserves_an_upgrade_for_protected_experts():
    # The low-rate staircase used to end at (5, 5). Simply dropping all
    # entries with down < 6 would leave no legal high-energy upgrade.
    model = replace(SMALL, num_routed_experts=16)
    stats = {0: ExpertLayerStats(0, 2, [1]*16, [50] + [1]*15, [1]*16, [1]*16)}
    limits = Constraints(min_gate_up_k=2, min_down_k=5.1, max_routed_bpw=3.5)
    solver = RecursiveQuantSolver(PAIR, model, stats, constraints=limits)
    recipe = next(r for r in seed_candidates_for_door(PAIR, model, constraints=limits)
                  if r.allowed_2d_pairs and r.routed_target_bpw >= 3.5 and not r.rtaq_top_fraction)
    plan, ledger = solver._eval_one(recipe)
    assert ledger.feasible and ledger.routed_code_bpw <= 3.5
    assert plan.per_layer_k[0][0] >= 4.5 and min(plan.per_layer_k_down[0]) >= 6
    assert min(plan.per_layer_k[0]) == 2
    export_exl3_moe_plan(plan, model, stats, door=PAIR)


def test_add_a_low_endpoint_without_losing_a_high_group_on_a_roomy_door():
    limits = Constraints(min_gate_up_k=3.5, min_down_k=3)
    seeds = [r for r in seed_candidates_for_door(PAIR, QWEN, constraints=limits) if r.allowed_2d_pairs]
    original = next(r.allowed_2d_pairs for r in seed_candidates_for_door(PAIR, QWEN) if r.allowed_2d_pairs)
    assert len(original) == 8 and all(len(r.allowed_2d_pairs) <= 8 for r in seeds)
    assert any(r.allowed_2d_pairs == original for r in seeds)
    low = next(r.allowed_2d_pairs for r in seeds if r.routed_target_bpw == 10/3)
    assert low[0] == (3.5, 3) and low[-1] == (8, 8)


def test_one_floor_does_not_impose_an_unrequested_minimum_on_the_other_axis():
    limits = Constraints(min_down_k=4, max_routed_bpw=2)
    stats = {0: ExpertLayerStats(0, 1, [1]*8, [1]*8, [.01]*8, [.01]*8)}
    solver = RecursiveQuantSolver(PAIR, SMALL, stats, constraints=limits)
    result = solver.solve(1)
    assert result.recommended
    rec, ledger = result.recommended
    assert ledger.routed_code_bpw == 2 and rec.per_layer_k[0] == [1]*8 and rec.per_layer_k_down[0] == [4]*8
    export_exl3_moe_plan(rec, SMALL, stats, door=PAIR)


def test_cli_matrix_floors_gamma_and_failed_retry(tmp_path, capsys):
    path = tmp_path / "allocation.json"
    args = ["solve", "--model", QWEN.id, "--door", ADA.id, "--memra", "--rounds", "1",
            "--max-routed-bpw", "3.55", "--min-gate-up-k", "3.5", "--alpha-gamma", "0", "-o", str(path)]
    assert main(args) == 0
    saved = path.read_bytes()
    data = json.loads(saved)
    assert data["recipe"]["alpha_temper_gamma"] == 0
    assert data["recipe"]["min_gate_up_k"] == data["constraints"]["min_gate_up_k"] == 3.5
    assert all(min(row["k"]) >= 3.5 for row in data["layers"].values())
    assert main(args + ["--min-down-k", "4"]) == 1
    err = capsys.readouterr().err
    assert "No feasible plan" in err and path.read_bytes() == saved
    assert "gate/up K3.5, down K4" in err and "3.6666666666666665 code bpw" in err and "stored 3.55" in err
    for flags in (["--alpha-gamma", "nan"], ["--alpha-gamma", "-1"], ["--min-down-k", "0"]):
        with pytest.raises(SystemExit) as exc:
            main(args + flags)
        assert exc.value.code == 2 and path.read_bytes() == saved


def test_cli_separates_reserved_memory_and_never_replaces_a_plan_on_failure(tmp_path, capsys):
    out = tmp_path / "plan.json"
    args = ["solve", "--door", ADA.id, "--model", QWEN.id, "--tether", "--prefix-rollback",
            "--verify-tokens", "5", "--acceptance-json", str(ROOT / "docs/quant/tether-4090.json"),
            "--alpha-json", str(ROOT / "benchmarks/receipts/quant/qwen4-layer-alpha.json"),
            "--rounds", "1", "-o", str(out)]
    assert main(args + ["--max-resident-gib", "20", "--objective", "quality", "--max-decode-bpw", "3.12"]) == 0
    saved = out.read_bytes()
    result = json.loads(saved)
    ledger = result["ledger"]
    assert result["budget"]["ceiling_gib_per_rank"] == 20
    assert result["constraints"]["objective"] == "quality"
    assert result["estimates"]["yield"] == "profile" and result["estimates"]["throughput"] == "modeled"
    assert not ledger["execution_layout"]["mtp_loaded"]
    assert ledger["headroom_gib_per_rank"] == pytest.approx(22.1 - ledger["total_resident_gib_per_rank"])
    remaining = 20 - ledger["total_resident_gib_per_rank"]
    assert ledger["budget_remaining_gib_per_rank"] == remaining
    printed = capsys.readouterr().out
    assert printed.count("RECOMMENDED") == 1 and f"{remaining:.3f} GiB below ceiling" in printed
    for option, value in (("--max-host-gib", "2"), ("--max-resident-gib", "5"),
                          ("--min-est-tok-s", "300"), ("--max-kl-proxy", "0"),
                          ("--max-routed-bpw", "2.999"), ("--max-decode-bpw", "2.999")):
        assert main(args + [option, value]) == 1
        assert "No feasible plan" in capsys.readouterr().err
        assert out.read_bytes() == saved
    for invalid in (["--min-est-tok-s", "nan"], ["--max-decode-bpw", "inf"]):
        with pytest.raises(SystemExit) as exc:
            main(args + invalid)
        assert exc.value.code == 2 and out.read_bytes() == saved
