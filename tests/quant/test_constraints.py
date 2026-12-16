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

ROOT = Path(__file__).resolve().parents[1]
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
    {"min_est_tok_s": 0}, {"objective": "unknown"},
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


def test_cli_separates_reserved_memory_and_never_replaces_a_plan_on_failure(tmp_path, capsys):
    out = tmp_path / "plan.json"
    args = ["solve", "--door", ADA.id, "--model", QWEN.id, "--tether", "--prefix-rollback",
            "--verify-tokens", "5", "--acceptance-json", str(ROOT / "docs/tether-4090.json"),
            "--alpha-json", str(ROOT / "results/qwen4-layer-alpha.json"), "--rounds", "1", "-o", str(out)]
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
