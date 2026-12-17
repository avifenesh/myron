"""Compare two per-expert rate selectors on the synthetic DeepSeek two-Spark fixture."""

import argparse
from dataclasses import replace
from hashlib import sha256
import importlib.util
import json
from math import fsum
from pathlib import Path

from drinkme.allocator import allocate_routed_experts_2d, export_exl3_moe_plan
from drinkme.doors import DOORS, MODELS
from drinkme.ledger import evaluate_recipe
from drinkme.solver import RecursiveQuantSolver, seed_candidates_for_door


BASE = "fc090e4661b234300fad50f6b4eb2c0edd78bf61"
BEFORE = "947be58d02d148cd45e8a33c38a7a3e1a3fcd164b8cf68b37246e785f4f6522a"
RECORDED = Path(__file__).resolve().parents[2] / "benchmarks/receipts/quant/deepseek-expert-floors.json"
MODEL = MODELS["dsv41-flash-1214"]
DOOR = DOORS["2x-spark-1m"]


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def baseline(path):
    require(sha256(path.read_bytes()).hexdigest() == BEFORE, "different baseline allocator")
    spec = importlib.util.spec_from_file_location("drinkme.old_expert_allocator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.allocate_routed_experts_2d


def inspect(banks, rec, solver):
    """Count each violation from the raw inputs, independently of the allocator."""
    gu, down = banks
    stats = solver.stats
    priorities = sorted(((value / fsum(st.decision_share)) * solver.alpha[l] ** .25, l, e)
                        for l, st in stats.items() for e, value in enumerate(st.decision_share))
    count = round(rec.rtaq_top_fraction * MODEL.total_routed_experts)
    selected = {(l, e) for _, l, e in priorities[len(priorities)-count:]}
    grid = set(rec.allowed_2d_pairs or ((k, k) for k in rec.allowed_k_grid))
    units = traffic = slots = protected = errors = 0
    for l, row in stats.items():
        energy = fsum(row.out_energy)
        for e, n in enumerate(row.counts):
            g, d = gu[l][e], down[l][e]
            require((g, d) in grid, "off-grid allocation")
            cost = int(4 * g + 2 * d)
            floor = max(3 if l in (37, 38, 39) else 0,
                        5 if row.out_energy[e] >= .15 * energy else 0,
                        3.33 if (l, e) in selected else 0)
            protected += floor > 0
            errors += cost / 6 < floor
            units += cost
            traffic += cost * n
            slots += n
    assigned = replace(rec, per_layer_k=gu, per_layer_k_down=down)
    ledger = evaluate_recipe(assigned, DOOR, MODEL, stats, solver.alpha)
    stored, hot = units / (6 * MODEL.total_routed_experts), traffic / (6 * slots)
    require(stored == ledger.routed_code_bpw <= rec.routed_target_bpw
            and hot == ledger.decode_code_bpw <= rec.decode_bpw_cap, "unexpected rate")
    require(ledger.feasible == (not errors), "ledger did not reproduce floor verdict")
    if not errors:
        export_exl3_moe_plan(assigned, MODEL, stats, solver.alpha, door=DOOR)
    return dict(bank_sha256=sha256(json.dumps(banks, sort_keys=True).encode()).hexdigest(),
                stored_bpw=stored, decode_bpw=hot, kl_proxy=round(ledger.est_kl_proxy, 13),
                protected=protected, decision_experts=count, violations=errors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path, help=f"allocator.py at {BASE}")
    p.add_argument("--record", type=Path, help="unused path for a new comparison; requires --baseline")
    args = p.parse_args()
    if args.record and not args.baseline:
        p.error("--record requires --baseline")
    previous = baseline(args.baseline) if args.baseline else None
    expected = None if args.record else json.loads(RECORDED.read_bytes())
    solver = RecursiveQuantSolver(DOOR, MODEL)
    seeds = {r.name: r for r in seed_candidates_for_door(DOOR, MODEL)}
    rows = {}
    for tag in ("0_asym2D_sauce", "2_asym2D_sauce", "2_int1D", "2_halfK"):
        name = f"r0_2.801b_d8h8_rtaq{tag}"
        rec = seeds[name]
        require((rec.super_expert_min_k, rec.super_expert_energy_share, rec.drafter_Tap_min_k,
                 rec.rtaq_min_k, rec.include_drafter, rec.routed_target_bpw, rec.decode_bpw_cap)
                == (5, .15, 3, 3.33, True, 2.801, 2.981), "changed preset")
        inputs = (rec, MODEL, solver.stats, solver.alpha)
        banks = allocate_routed_experts_2d(*inputs)
        current = inspect(banks, rec, solver)
        require(not current["violations"], "floor not met")
        if previous:
            old = previous(*inputs)
            before = inspect(old, rec, solver)
            changed = sum((g, d) != (x, y) for l in solver.stats for g, d, x, y in
                          zip(old[0][l], old[1][l], banks[0][l], banks[1][l], strict=True))
        else:
            frozen = expected["rows"][name]
            before, changed = frozen["before"], frozen["changed"]
        require((before["bank_sha256"] == current["bank_sha256"]) == (changed == 0),
                "inconsistent bank identity")
        rows[name] = dict(before=before, after=current, changed=changed)
    data = dict(baseline=BASE, baseline_sha256=BEFORE, door=DOOR.id, model=MODEL.id,
                routing="synthetic", seed=42, experts=MODEL.total_routed_experts, rows=rows)
    if args.record:
        with args.record.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
            f.write("\n")
    else:
        require(expected == data, "different expert allocations or accounting")
    print(json.dumps(data, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
