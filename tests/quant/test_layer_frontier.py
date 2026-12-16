"""Small exhaustive oracles for executable (whole-layer) assignments."""

import itertools
import math
import random
from dataclasses import replace

import pytest

from drinkme.allocator import (
    LayerBudgetError,
    QWEN4_L12_EMPIRICAL_REL_MSE_SAUCE,
    _layer_path,
    allocate_routed_layers_2d,
    export_exl3_moe_plan,
    lower_convex_hull_2d,
)
from drinkme.contracts import ExpertLayerStats
from drinkme.doors import DOORS, MODELS
from drinkme.ledger import evaluate_recipe
from drinkme.solver import RecursiveQuantSolver, seed_candidates_for_door

DOOR = DOORS["rtx4090-24g"]
QWEN = MODELS["qwen4-35b-a3b"]
BASE = next(r for r in seed_candidates_for_door(DOOR, QWEN) if r.allowed_2d_pairs)


def fixture(counts, taps=()):
    model = replace(QWEN, num_layers=len(counts), num_routed_experts=8, drafter_reads_layers=taps)
    stats = {i: ExpertLayerStats(i, n, [n] * 8, [1.] * 8, [n / 8] * 8, [0.] * 8)
             for i, n in enumerate(counts)}
    return model, stats


def test_above_hull_point_can_be_the_best_executable_plan():
    model, stats = fixture([1])
    pairs = ((3, 4), (3.5, 3.5), (3.5, 4))
    raw = QWEN4_L12_EMPIRICAL_REL_MSE_SAUCE
    assert (3.5, 3.5) not in lower_convex_hull_2d(pairs, raw)
    recipe = replace(BASE, allowed_2d_pairs=pairs, routed_target_bpw=3.5, decode_bpw_cap=3.5)
    plan, _ = RecursiveQuantSolver(DOOR, model, stats, eps_2d=raw)._eval_one(recipe)
    export = export_exl3_moe_plan(plan, model, stats, door=DOOR)
    assert export["layers"]["0"] == {"k": "c" * 8}
    assert export["summary"]["decode_bpw"] == 3.5


@pytest.mark.parametrize("counts", [(7, 7, 7, 7), (3, 1, 9, 2)])
def test_joint_storage_and_unrounded_traffic_agree_with_exhaustive_oracle(counts):
    model, stats = fixture(counts, taps=(2,))
    raw = {(3, 3): .012, (3, 4): .009, (3.5, 3.5): .0089,
           (3.5, 4): .005, (3.5, 5): .003, (4, 4): .0035, (4, 5): .0018}
    alpha = {0: 1.1, 1: 2.1, 2: 1.3, 3: 1.7}
    space = []
    for allocation in itertools.product(raw, repeat=4):
        bits = [4 * g + 2 * d for g, d in allocation]
        if bits[2] < 21:
            continue
        stored = sum(bits) / 24
        hot = sum(n * b for n, b in zip(counts, bits, strict=True)) / (6 * sum(counts))
        loss = math.fsum(alpha[i] * raw[p] for i, p in enumerate(allocation))
        space.append((loss, stored, hot))
    for target, cap in itertools.product((3.25, 3.5, 3.75, 4.1), (0, 3.4, 3.5, math.nextafter(3.5, 0), 3.8)):
        feasible = [(loss, size, traffic) for loss, size, traffic in space
                    if size <= target and (not cap or traffic <= cap)]
        recipe = replace(BASE, allowed_2d_pairs=tuple(raw), include_drafter=True, drafter_Tap_min_k=3.5,
                         alpha_temper_gamma=1, max_layer_bpw_drop=2, routed_target_bpw=target, decode_bpw_cap=cap)
        gu, down = allocate_routed_layers_2d(recipe, model, stats, alpha, raw)
        pairs = [(gu[i][0], down[i][0]) for i in range(4)]
        assert all(row == [row[0]] * 8 for bank in (gu, down) for row in bank.values())
        bits = [4 * g + 2 * d for g, d in pairs]
        assert bits[2] >= 21 and sum(bits) / 24 <= target
        assert not cap or sum(n * b for n, b in zip(counts, bits, strict=True)) / (6 * sum(counts)) <= cap
        assert math.fsum(alpha[i] * raw[p] for i, p in enumerate(pairs)) == pytest.approx(min(feasible)[0])


def test_drafter_floor_may_require_a_globally_dominated_pair():
    model, stats = fixture([10, 10], taps=(1,))
    raw = {(3, 3): .005, (3.5, 3.5): .006, (4, 4): .007}
    recipe = replace(BASE, allowed_2d_pairs=tuple(raw), include_drafter=True, drafter_Tap_min_k=3.5,
                     routed_target_bpw=3.25, decode_bpw_cap=3.25)
    gu, down = allocate_routed_layers_2d(recipe, model, stats, {0: 1, 1: 1}, raw)
    assert gu == down == {0: [3] * 8, 1: [3.5] * 8}
    for bad in (replace(recipe, drafter_Tap_min_k=5), replace(recipe, routed_target_bpw=3.24),
                replace(recipe, decode_bpw_cap=math.nextafter(3.25, 0))):
        with pytest.raises(ValueError, match="layer"):
            allocate_routed_layers_2d(bad, model, stats, eps_2d=raw)
        _, ledger = RecursiveQuantSolver(DOOR, model, stats, eps_2d=raw)._eval_one(bad)
        assert not ledger.feasible and any("layer" in why for why in ledger.prune_reasons)


def test_proxy_honors_pass0_mass_per_token_and_decision_weight_in_both_directions():
    model, stats = fixture([50, 4])
    # Same per-token mass. Only the second layer carries decision-token mass.
    stats[1].decision_share = stats[1].tshare
    recipe = replace(BASE, allowed_2d_pairs=((3, 3), (4, 4)), routed_target_bpw=3.5, decode_bpw_cap=0)
    alpha = {0: 1.1, 1: 1.0}
    for factor, selected in ((1, 1), (2, 0)):
        stats[0].tshare = [factor * 50 / 8] * 8
        chosen, ledger = RecursiveQuantSolver(DOOR, model, stats, alpha)._eval_one(recipe)
        assert chosen.per_layer_k[selected] == [4] * 8
        opposite = {l: [4 if l != selected else 3] * 8 for l in range(2)}
        other = evaluate_recipe(replace(recipe, per_layer_k=opposite), DOOR, model, stats, alpha)
        assert ledger.est_kl_proxy < other.est_kl_proxy
        assert ledger.routed_gib_per_rank == other.routed_gib_per_rank


def test_identical_banks_have_one_price_across_the_old_exponent_boundary():
    model, stats = fixture([7, 8])
    alpha = {0: .02, 1: .3}
    rec = replace(BASE, allowed_2d_pairs=((3.5, 3.5),), decode_bpw_cap=3.5, head_k=6, dense_k=8)
    rates = (math.nextafter(3.55, 0), 3.55, 3.60)
    values = []
    for gamma in (None, 1.0, 0.0):
        solver = RecursiveQuantSolver(DOOR, model, stats, alpha, alpha_temper_gamma=gamma)
        rows = [solver._eval_one(replace(rec, routed_target_bpw=t)) for t in rates]
        assert len({l.est_kl_proxy for _, l in rows}) == len({l.routed_code_bpw for _, l in rows}) == 1
        assert all(r.alpha_temper_gamma == (model.layer_alpha_gamma if gamma is None else gamma)
                   for r, _ in rows)
        values.append(rows[0][1].est_kl_proxy)
    assert values[1] < values[0] < values[2]
    tight = replace(DOOR, max_kl_nats=(values[0] + values[1]) / 2)
    solver = RecursiveQuantSolver(tight, model, stats, alpha)
    assert all(not solver._eval_one(replace(rec, routed_target_bpw=t))[1].feasible for t in rates)


@pytest.mark.parametrize("fault", ["grid", "tap", "drop", "automatic"])
def test_caller_supplied_layer_bank_cannot_bypass_constraints(fault):
    model, stats = fixture([10, 10], taps=(1,))
    rec = replace(BASE, allowed_2d_pairs=((3, 3), (3.5, 3.5), (4, 4)), routed_target_bpw=3.5,
                  decode_bpw_cap=3.5, include_drafter=False, per_layer_k={0: [4]*8, 1: [3]*8})
    assert evaluate_recipe(rec, DOOR, model, stats).feasible
    export_exl3_moe_plan(rec, model, stats, door=DOOR)
    if fault == "grid":
        bad = replace(rec, allowed_2d_pairs=((3.5, 3.5), (4, 4)))
    elif fault == "tap":
        bad = replace(rec, include_drafter=True, drafter_Tap_min_k=3.5)
    elif fault == "drop":
        bad = replace(rec, max_layer_bpw_drop=.25)
    else:
        bad = replace(rec, routed_target_bpw=3.55)
    assert not evaluate_recipe(bad, DOOR, model, stats).feasible
    with pytest.raises(ValueError, match="floor"):
        export_exl3_moe_plan(bad, model, stats, door=DOOR)


def test_auto_guard_falls_back_on_sparse_grids_but_explicit_floor_is_mandatory():
    model, stats = fixture([1, 1])
    recipe = replace(BASE, allowed_2d_pairs=None, allowed_k_grid=(4, 5), routed_target_bpw=4.9, decode_bpw_cap=0)
    gu, _ = allocate_routed_layers_2d(recipe, model, stats)
    assert sorted(v[0] for v in gu.values()) == [4, 5]
    for grid in ((4,), (4, 5)):
        with pytest.raises(LayerBudgetError):
            allocate_routed_layers_2d(replace(recipe, allowed_k_grid=grid, max_layer_bpw_drop=.68), model, stats)
    with pytest.raises(LayerBudgetError):
        allocate_routed_layers_2d(replace(recipe, routed_target_bpw=math.nextafter(4., 0)), model, stats)


def test_joint_path_matches_every_small_cartesian_product_including_infeasible_budgets():
    rng = random.Random(187)
    for trial in range(1600):
        n = rng.randrange(1, 7)
        counts = [rng.randrange(1, 1000) for _ in range(n)]
        rows = []
        for _ in range(n):
            sizes = sorted(rng.sample(range(6, 49), rng.randrange(1, 6)))
            losses = sorted([rng.randrange(1, 1_000_000) / 1_000_000 for _ in sizes], reverse=True)
            rows.append(tuple(zip(sizes, losses, strict=True)))
        choice = [rng.choice(row)[0] for row in rows]

        def traffic(values, counts=counts):
            return sum(n * v for n, v in zip(counts, values, strict=True)) / (6 * sum(counts))

        target = sum(choice) / (6 * n)
        decode = traffic(choice)
        if trial % 3 == 0:
            target = math.nextafter(target, 0)
        if trial % 4 == 0:
            decode = math.nextafter(decode, 0)
        if trial % 8 == 0:
            decode = 0
        best = math.inf
        for path in itertools.product(*rows):
            units = [point[0] for point in path]
            if sum(units) / (6 * n) <= target and (not decode or traffic(units) <= decode):
                best = min(best, math.fsum(point[1] for point in path))
        if best == math.inf:
            with pytest.raises(LayerBudgetError):
                _layer_path(tuple(rows), counts, target, decode)
        else:
            result = _layer_path(tuple(rows), counts, target, decode)
            assert sum(result) / (6 * n) <= target and (not decode or traffic(result) <= decode)
            assert math.fsum(dict(row)[v] for row, v in zip(rows, result, strict=True)) == best
