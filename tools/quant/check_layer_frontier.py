"""Reprice frozen greedy plans and compare two indivisible budgets on CPU.

By default use the recorded 40-layer choices. Pass --baseline to regenerate
the old choices from the exact prior allocator source in a second checkout.
"""

import argparse
import hashlib
import importlib.util
import json
import math
from dataclasses import replace
from pathlib import Path

from drinkme.allocator import (
    KCHAR,
    QWEN4_L12_EMPIRICAL_REL_MSE_SAUCE,
    allocate_routed_layers_2d,
    distortion_table,
    export_exl3_moe_plan,
    load_alpha_json,
    synthetic_calibration_stats,
)
from drinkme.doors import DOORS, MODELS
from drinkme.solver import RecursiveQuantSolver, mark_pareto, seed_candidates_for_door

RESULTS = Path(__file__).resolve().parents[2] / "benchmarks/receipts/quant"
BASE = "ef445a6efc7dc6f9cc220d18c33f8840c2c18c29"
ALLOCATOR = "b551488489c9dffdfb298d1658a56bfb55c061ffb769e9c49f257061e47c452c"
ALPHA = "e6ca91d527133f1a008c1df689e9410650a85b34bc72e51fb65f23e51bf07686"
PUBLISHED = "ef222b015d967f40061eae5c919130a30591f05ebd1f88fbcc1d69edd44fe6d3"
EPS = QWEN4_L12_EMPIRICAL_REL_MSE_SAUCE
MODEL = MODELS["qwen4-35b-a3b"]
DECODE = {v: k for k, v in KCHAR.items()}


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def baseline(path):
    check(hashlib.sha256(path.read_bytes()).hexdigest() == ALLOCATOR, "unexpected baseline source")
    spec = importlib.util.spec_from_file_location("drinkme.greedy_baseline", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.allocate_routed_layers_2d


def code(fn, rec, solver):
    gu, down = fn(rec, MODEL, solver.stats, solver.alpha, EPS)
    values = []
    for l in range(MODEL.num_layers):
        for bank in (gu[l], down[l]):
            check(len(bank) == MODEL.num_routed_experts and len(set(bank)) == 1, "nonuniform bank")
            values.append(KCHAR[bank[0]])
    return "".join(values)


def price(plan, rec, solver):
    """One gate/up character followed by one down character per layer."""
    check(len(plan) == 2 * MODEL.num_layers, "missing layers")
    tbl = distortion_table(rec, rec.allowed_2d_pairs, EPS)
    units = 0
    losses = []
    gamma = 0.22 if rec.routed_target_bpw >= 3.55 else 1.0
    guard = 0.68 if rec.routed_target_bpw >= 4.5 else 0.50
    for l, st in solver.stats.items():
        g, d = map(DECODE.__getitem__, plan[2*l:2*l+2])
        check((g, d) in rec.allowed_2d_pairs, "pair outside grid")
        cost = int(4 * g + 2 * d)
        units += cost
        if rec.include_drafter and l in MODEL.drafter_reads_layers:
            check(cost / 6 >= rec.drafter_Tap_min_k, "drafter floor")
        if rec.routed_target_bpw >= 3.55:
            check(cost / 6 >= rec.routed_target_bpw - guard, "cliff floor")
        mass = math.fsum(st.tshare)
        decision = min(3.0, math.fsum(st.decision_share) / mass)
        losses.append((solver.alpha[l] ** gamma) * (1 + 0.15 * decision) * (mass / st.tokens) * tbl[g, d])
    check(len({sum(s.counts) for s in solver.stats.values()}) == 1, "unequal synthetic counts")
    check(units / 240 <= min(rec.routed_target_bpw, rec.decode_bpw_cap), "budget exceeded")
    return units, math.fsum(losses)


def compare(solver, previous, old):
    rows = {}
    same, extra = [], []
    historical = []
    for rec in seed_candidates_for_door(solver.door, MODEL):
        # Reproduce the original study's per-candidate pricing, including
        # the old change of exponent. New solves use one fixed exponent.
        rec = replace(rec, alpha_temper_gamma=.22 if rec.routed_target_bpw >= 3.55 else 1.)
        historical.append(solver._eval_one(rec))
        if not rec.allowed_2d_pairs:
            continue
        greedy = code(old, rec, solver) if old else previous[rec.name]["greedy"]
        discrete = code(allocate_routed_layers_2d, rec, solver)
        units, loss = price(greedy, rec, solver)
        new_units, new_loss = price(discrete, rec, solver)
        # Freeze the original guard and gamma when imposing its achieved
        # payload: equal synthetic counts make the decode cap a size cap.
        limited = replace(rec, decode_bpw_cap=units / 240)
        fixed = code(allocate_routed_layers_2d, limited, solver)
        matched_units, matched_loss = price(fixed, limited, solver)
        check(matched_units <= units and new_loss <= matched_loss <= loss, f"regression: {rec.name}")
        if matched_loss < loss:
            check(matched_units == units, "report lower-cost improvements separately")
            same.append(100 * (1 - matched_loss / loss))
        if new_units > units:
            check(new_units == units + 1 and new_loss < loss, "unexpected extra spend")
            extra.append(100 * (1 - new_loss / loss))
        rows[rec.name] = {"greedy": greedy, "discrete": discrete, "matched": fixed,
                          "units": [units, new_units, matched_units],
                          "loss": [round(v, 13) for v in (loss, new_loss, matched_loss)]}
    frontier = mark_pareto(historical)
    recommended = solver._pick_balanced(frontier)[0]
    for rec, ledger in frontier:
        export_exl3_moe_plan(rec, MODEL, solver.stats, door=solver.door)
        check(ledger.feasible, "infeasible frontier")
    return dict(rows=rows, frontier=len(frontier), pick=recommended.name,
                same_bytes=len(same), extra_unit=len(extra),
                max_same_pct=round(max(same, default=0), 8), max_extra_pct=round(max(extra, default=0), 8))


def published(alpha, config):
    door = DOORS["rtx4090-24g"]
    solver = RecursiveQuantSolver(door, MODEL, synthetic_calibration_stats(MODEL, seed=4090), alpha, eps_2d=EPS)
    seed = next(r for r in seed_candidates_for_door(door, MODEL) if r.allowed_2d_pairs
                and r.dense_k == 8 and r.head_k == 6)
    grid = ((3, 4), (3.5, 4), (3.5, 5), (4, 4), (4, 5), (5, 5), (5, 6), (6, 6),
            (6, 7), (7, 7), (7, 8), (8, 8))
    rec = replace(seed, allowed_2d_pairs=grid, include_drafter=False, routed_target_bpw=3.9834,
                  decode_bpw_cap=3.9834 + 0.15)
    chosen = code(allocate_routed_layers_2d, rec, solver)
    plan = {str(i): [DECODE[c] for c in chosen[2*i:2*i+2]] for i in range(40)}
    check(hashlib.sha256((json.dumps(plan, separators=(",", ":")) + "\n").encode()).hexdigest() == PUBLISHED,
          "different allocation from the published Qwen4 24 GB checkpoint")
    if config:
        check(hashlib.sha256(config.read_bytes()).hexdigest() ==
              "1c7d2721fee08764fbc63eefb1e5cc12a45b5602df3c9c437a77470869e27911", "wrong checkpoint config")
        check(json.loads(config.read_bytes())["drinkme_2d_staircase_plan"] == plan, "wrong published layers")
    return chosen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, help=f"myron/quant/allocator.py at {BASE}")
    p.add_argument("--config", type=Path, help="also check the 24 GB quantization_config.json")
    p.add_argument("--record", type=Path, help="write new results to an unused path; requires --baseline and --config")
    args = p.parse_args()
    if args.record and (not args.baseline or not args.config):
        p.error("recording requires the historical allocator and checkpoint config")
    source = RESULTS / "qwen4-layer-alpha.json"
    check(hashlib.sha256(source.read_bytes()).hexdigest() == ALPHA, "wrong alpha probe")
    alpha = load_alpha_json(str(source))
    old = baseline(args.baseline) if args.baseline else None
    prior = None if args.record else json.loads((RESULTS / "qwen4-layer-frontier.json").read_bytes())
    data = dict(baseline=BASE, alpha_sha256=ALPHA, published=published(alpha, args.config), panels={})
    for label, weights in (("default", None), ("measured", alpha)):
        for profile in ("rtx4090-24g", "rtx5090-32g", "1x-spark-128g"):
            for executor in ("generic", "memra"):
                key = f"{label}/{profile}/{executor}"
                solver = RecursiveQuantSolver(replace(DOORS[profile], executor=executor), MODEL,
                                              alpha_per_layer=weights, eps_2d=EPS)
                panel = compare(solver, prior["panels"][key]["rows"] if prior else None, old)
                print(key, len(panel["rows"]), {k: v for k, v in panel.items() if k != "rows"}, flush=True)
                data["panels"][key] = panel
    if args.record:
        with args.record.open("x") as f:
            json.dump(data, f, allow_nan=False, indent=2)
            f.write("\n")
    else:
        check(prior == data, "recorded comparison does not reproduce")
        print("All candidates, prices, exports and the published 40-layer allocation reproduced.")


if __name__ == "__main__":
    main()
