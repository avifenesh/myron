"""Independent constraints for mixed-rate banks; the expert search is a relaxation."""

from dataclasses import replace
import itertools
import math
import random

import pytest

from drinkme.allocator import (
    LayerBudgetError, QWEN4_L12_EMPIRICAL_REL_MSE_SAUCE, allocate_routed_experts_2d,
    export_exl3_moe_plan,
)
from drinkme.contracts import ExpertLayerStats
from drinkme.doors import DOORS, MODELS
from drinkme.ledger import evaluate_recipe
from drinkme.solver import RecursiveQuantSolver, seed_candidates_for_door


DOOR = DOORS["2x-spark-1m"]
MODEL = replace(MODELS["qwen4-35b-a3b"], num_layers=1, num_routed_experts=8, drafter_reads_layers=(0,))
BASE = replace(seed_candidates_for_door(DOOR, MODEL)[0], include_drafter=True, drafter_Tap_min_k=3.5,
               super_expert_energy_share=0, rtaq_top_fraction=0, k_bucket_penalty=1,
               routed_target_bpw=3.5, decode_bpw_cap=3.5)
ROW = ExpertLayerStats(0, 1, [1] * 8, [1] * 8, [.125] * 8, [0] * 8)


@pytest.mark.parametrize("table", [
    {p: QWEN4_L12_EMPIRICAL_REL_MSE_SAUCE[p] for p in ((3, 4), (3.5, 3.5), (3.5, 4))},
    {(3, 3): .005, (3.5, 3.5): .006, (4, 4): .007},
])
def test_filter_first_even_when_the_floor_is_above_the_hull_or_dominated(table):
    solver = RecursiveQuantSolver(DOOR, MODEL, {0: ROW}, eps_2d=table)
    for grid in (tuple(table), tuple(reversed(table))):
        rec = replace(BASE, allowed_2d_pairs=grid)
        plan, ledger = solver._eval_one(rec)
        assert ledger.feasible and ledger.routed_code_bpw == ledger.decode_code_bpw == 3.5
        assert export_exl3_moe_plan(plan, MODEL, {0: ROW}, door=DOOR)["layers"]["0"] == {"k": "c" * 8}
        for bad in (replace(rec, drafter_Tap_min_k=math.nextafter(3.5, 4)),
                    replace(rec, routed_target_bpw=math.nextafter(3.5, 0)),
                    replace(rec, decode_bpw_cap=math.nextafter(3.5, 0))):
            with pytest.raises(LayerBudgetError):
                allocate_routed_experts_2d(bad, MODEL, {0: ROW}, eps_2d=table)
            _, rejected = solver._eval_one(bad)
            assert not rejected.feasible and rejected.routed_code_bpw is None


def test_unavailable_tap_rate_rejects_only_the_affected_recipe():
    rec = replace(BASE, drafter_Tap_min_k=4, allowed_k_grid=(3,))
    with pytest.raises(LayerBudgetError, match="expert floor"):
        allocate_routed_experts_2d(rec, MODEL, {0: ROW})
    plain = replace(rec, include_drafter=False)
    assert allocate_routed_experts_2d(plain, MODEL, {0: ROW})[0][0] == [3] * 8


def test_combined_protections_survive_bucket_merging_and_traffic_repair():
    # Only the first eight experts are hot. Expert 0 is protected twice;
    # expert 8 is cold but has a decision-token floor.
    model = replace(MODEL, num_routed_experts=16)
    row = ExpertLayerStats(0, 1, [1] * 8 + [0] * 8, [50] + [1] * 15, [1] * 16,
                           [2] + [0] * 7 + [1] + [0] * 7)
    rec = replace(BASE, allowed_k_grid=(3, 3.5, 4, 5), routed_target_bpw=5, decode_bpw_cap=3.6875,
                  super_expert_energy_share=.5, super_expert_min_k=5, rtaq_top_fraction=2/16, rtaq_min_k=4)
    solver = RecursiveQuantSolver(DOOR, model, {0: row})
    plan, ledger = solver._eval_one(rec)
    assert ledger.feasible and ledger.decode_code_bpw == 3.6875
    assert plan.per_layer_k[0][:8] == [5] + [3.5] * 7
    assert plan.per_layer_k[0][8] >= 4 and min(plan.per_layer_k[0]) >= 3.5
    for e, rate in ((0, 4), (1, 3), (8, 3.5)):
        forged = plan.per_layer_k[0].copy()
        forged[e] = rate
        bad = replace(plan, per_layer_k={0: forged}, per_layer_k_down=None)
        assert not evaluate_recipe(bad, DOOR, model, {0: row}).feasible
        with pytest.raises(ValueError, match=f"expert 0:{e} below mandatory floor"):
            export_exl3_moe_plan(bad, model, {0: row}, door=DOOR)


def test_tempered_weights_and_nonbinding_flags_do_not_reprice_identical_banks():
    model = replace(MODEL, num_layers=2, drafter_reads_layers=())
    stats = {0: replace(ROW, decision_share=[1] * 8),
             1: replace(ROW, layer=1, tokens=10, counts=[10] * 8, tshare=[1.5] * 8)}
    alpha = {0: 2., 1: 1.}
    solver = RecursiveQuantSolver(DOOR, model, stats, alpha)
    for gamma, chosen in ((1, 0), (0, 1)):
        # Isolate the objective: assigning K4 to layer 1 costs more traffic.
        rec = replace(BASE, allowed_k_grid=(3, 4), alpha_temper_gamma=gamma, decode_bpw_cap=0)
        plan, ledger = solver._eval_one(rec)
        assert plan.per_layer_k[chosen] == [4] * 8
        swapped = {chosen: [3] * 8, 1 - chosen: [4] * 8}
        alt = replace(plan, per_layer_k=swapped, per_layer_k_down=None)
        assert ledger.est_kl_proxy < evaluate_recipe(alt, DOOR, model, stats, alpha).est_kl_proxy
        pinned, scored = solver._eval_one(replace(rec, rtaq_top_fraction=.5, rtaq_min_k=3))
        assert pinned.per_layer_k == plan.per_layer_k and ledger.est_kl_proxy == scored.est_kl_proxy
    constrained, ledger = solver._eval_one(replace(rec, decode_bpw_cap=3.5))
    # The cap rules out K4 on all of layer 1. K4 on the quiet layer 0 alone is legal.
    quiet = evaluate_recipe(replace(constrained, per_layer_k={0: [4] * 8, 1: [3] * 8}, per_layer_k_down=None),
                            DOOR, model, stats, alpha)
    assert max(ledger.decode_code_bpw, quiet.decode_code_bpw) <= 3.5 and ledger.est_kl_proxy <= quiet.est_kl_proxy


def test_asymmetric_rate_boundary_is_not_rounded():
    exact = 10/3
    rec = replace(BASE, drafter_Tap_min_k=exact, routed_target_bpw=exact, decode_bpw_cap=exact,
                  allowed_2d_pairs=((3, 3), (3, 4), (3.5, 5)))
    assert allocate_routed_experts_2d(rec, MODEL, {0: ROW}) == ({0: [3] * 8}, {0: [4] * 8})
    for key in ("routed_target_bpw", "decode_bpw_cap", "drafter_Tap_min_k"):
        value = math.nextafter(exact, 4 if key == "drafter_Tap_min_k" else 0)
        with pytest.raises(LayerBudgetError):
            allocate_routed_experts_2d(replace(rec, **{key: value}), MODEL, {0: ROW})


def test_small_grid_feasibility_matches_enumeration_with_zero_mass_and_unequal_counts():
    rng = random.Random(616)
    model = replace(MODEL, num_routed_experts=4, top_k_experts=2)
    points = ((3, 3), (3, 4), (3.5, 3.5), (3.5, 4), (4, 4), (3.5, 5), (5, 5))
    for trial in range(360):
        grid = rng.sample(points, rng.randint(1, 4))
        counts = [3, 2, 1, 0]
        rng.shuffle(counts)
        row = ExpertLayerStats(0, 3, counts, [6, 1, 1, 1], [rng.randrange(4) for _ in counts], [1, 8, 2, 0])
        tap, energy, decision = (rng.choice((3, 10/3, 3.5, 11/3, 4)) for _ in range(3))
        floors = (max(tap, energy), max(tap, decision), tap, tap)
        target = rng.randrange(76, 121) / 24
        cap = rng.randrange(115, 181) / 36 if trial % 5 else 0
        rec = replace(BASE, allowed_2d_pairs=tuple(grid), routed_target_bpw=target, decode_bpw_cap=cap,
                      drafter_Tap_min_k=tap, super_expert_energy_share=.5, super_expert_min_k=energy,
                      rtaq_top_fraction=.25, rtaq_min_k=decision, k_bucket_penalty=trial % 2)
        def legal(bank, grid=grid, floors=floors, counts=counts, target=target, cap=cap):
            costs = [int(4 * g + 2 * d) for g, d in bank]
            return (all(p in grid and cost / 6 >= f for p, cost, f in zip(bank, costs, floors, strict=True))
                    and sum(costs) / 24 <= target
                    and (not cap or sum(c * n for c, n in zip(costs, counts, strict=True)) / 36 <= cap))
        table = {p: rng.randint(1, 8) * .001 for p in grid}
        if any(map(legal, itertools.product(grid, repeat=4))):
            gu, down = allocate_routed_experts_2d(rec, model, {0: row}, eps_2d=table)
            assert legal(list(zip(gu[0], down[0], strict=True)))
        else:
            with pytest.raises(LayerBudgetError):
                allocate_routed_experts_2d(rec, model, {0: row}, eps_2d=table)
