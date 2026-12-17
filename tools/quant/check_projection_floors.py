"""Check fixed-objective EXL3 comparisons and independent projection floors on CPU."""

from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from math import fsum, isclose, nextafter
from pathlib import Path

from drinkme.allocator import (
    KCHAR, QWEN4_L12_EMPIRICAL_REL_MSE_SAUCE, export_exl3_moe_plan, load_alpha_json, load_eps_2d_json,
)
from drinkme.contracts import Constraints
from drinkme.doors import DOORS, MODELS, qwen4_dflash2, qwen4_tether
from drinkme.solver import RecursiveQuantSolver, mark_pareto, seed_candidates_for_door


ROOT = Path(__file__).resolve().parents[2] / "benchmarks/receipts/quant"
MODEL = MODELS["qwen4-35b-a3b"]
DOOR = replace(DOORS["rtx4090-24g"], executor="memra")
ALPHA = ROOT / "qwen4-layer-alpha.json"
ERRORS = ROOT / "qwen4-layer12-eps.json"
DECODE = {code: k for k, code in KCHAR.items()}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def inspect(solver, recipe, ledger):
    plan = export_exl3_moe_plan(recipe, solver.model, solver.stats, solver.alpha, door=solver.door)
    pairs = []
    for layer in range(40):
        row = plan["layers"][str(layer)]
        a, b = row["k"], row.get("k_down", row["k"])
        require(len(a) == len(b) == 256 and len(set(a)) == len(set(b)) == 1, "incomplete layer")
        pair = DECODE[a[0]], DECODE[b[0]]
        require(pair[0] >= (solver.constraints.min_gate_up_k or 1) and
                pair[1] >= (solver.constraints.min_down_k or 1), "projection below floor")
        pairs.append(pair)
    rate = sum(4 * g + 2 * d for g, d in pairs) / 240
    require(rate == ledger.routed_code_bpw == ledger.decode_code_bpw <= recipe.routed_target_bpw,
            "inconsistent storage or traffic")
    return pairs


def independent_kl(solver, pairs, gamma):
    # All reported pairs have a layer-12 measurement. Apply the documented
    # K4 calibration anchor separately from the optimizer's table builder.
    losses = []
    for i, pair in enumerate(pairs):
        stats = solver.stats[i]
        mass = fsum(stats.tshare)
        ratio = min(3, fsum(stats.decision_share) / mass)
        error = solver.eps_2d[pair] * .000529 / solver.eps_2d[4, 4]
        losses.append(solver.alpha[i] ** gamma * (1 + .15 * ratio) * mass / stats.tokens * error)
    return fsum(losses) / 8 + .0028 / 4**4 + .0014 / 4**2


def compare(alpha, errors):
    left, right = nextafter(3.55, 0), 3.55
    solver = RecursiveQuantSolver(DOOR, MODEL, alpha_per_layer=alpha, eps_2d=errors,
                                   constraints=Constraints(max_kl_proxy=.0014))
    seed = next(r for r in seed_candidates_for_door(DOOR, MODEL) if r.allowed_2d_pairs and r.head_k == 6)
    same = replace(seed, allowed_2d_pairs=((3.5, 3.5),), decode_bpw_cap=3.5)
    prices = []
    for t in (left, right):
        rec, led = solver._eval_one(replace(same, routed_target_bpw=t))
        pairs = inspect(solver, rec, led)
        require(pairs == [(3.5, 3.5)] * 40 and rec.alpha_temper_gamma == .22, "different fixed bank")
        current = independent_kl(solver, pairs, .22)
        old = independent_kl(solver, pairs, .22 if t >= 3.55 else 1.)
        require(isclose(current, led.est_kl_proxy, rel_tol=1e-14) and not led.feasible, "wrong score or cap")
        prices.append(dict(target=t, previous=round(old, 12), current=round(current, 12),
                           previous_pass=old <= .0014, current_pass=led.feasible))
    require(prices[0]["previous_pass"] and not prices[1]["previous_pass"], "missing old reversal")
    return prices


def solve(alpha, errors, gate, down):
    limits = Constraints(max_routed_bpw=3.55, min_gate_up_k=gate, min_down_k=down)
    solver = RecursiveQuantSolver(DOOR, MODEL, alpha_per_layer=alpha, eps_2d=errors, constraints=limits)
    result = solver.solve(1)
    require(all(r.alpha_temper_gamma == .22 for r, _ in result.all_evaluated), "inconsistent objective")
    for r, l in result.pareto_frontier:
        require(l.feasible, "infeasible frontier")
        inspect(solver, r, l)
    row = dict(gate_up=gate, down=down, frontier=len(result.pareto_frontier))
    if down == 4:
        require(not result.recommended and not result.pareto_frontier and (2 * gate + down) / 3 > 3.55,
                "accepted impossible projection floors")
        return row
    rec, ledger = result.recommended
    pairs = inspect(solver, rec, ledger)
    require(rec.encoder_sauce == "swiglu_2hess_gptaq" and rec.dense_k == 8 and rec.head_k == 6
            and ledger.routed_code_bpw == 3.55, "unmatched comparison")
    require(isclose(independent_kl(solver, pairs, .22), ledger.est_kl_proxy, rel_tol=1e-14), "different proxy")
    codes = [KCHAR[g] + KCHAR[d] for g, d in pairs]
    hist = Counter(f"{g:g}/{d:g}" for g, d in pairs)
    return dict(**row, pairs="".join(codes), histogram=dict(sorted(hist.items())),
                gate_below_3_5=sum(g < 3.5 for g, _ in pairs), stored=ledger.routed_code_bpw,
                resident_gib=round(ledger.total_resident_gib_per_rank, 9), kl=round(ledger.est_kl_proxy, 12))


def endpoints():
    door = replace(DOORS["rtx5090-32g"], executor="memra", verify_tokens=1)
    checks = []
    for gu, down in ((4, 3), (3.5, 3), (3, 5)):
        rate = (2 * gu + down) / 3
        limits = Constraints(min_gate_up_k=gu, min_down_k=down, max_routed_bpw=rate, max_decode_bpw=rate)
        solver = RecursiveQuantSolver(door, MODEL, constraints=limits)
        frontier = solver.solve(1).pareto_frontier
        require(frontier and all(inspect(solver, r, l) == [(gu, down)] * 40 for r, l in frontier),
                "missing legal endpoint")
        for field in ("max_routed_bpw", "max_decode_bpw"):
            tighter = replace(limits, **{field: nextafter(rate, 0)})
            require(not RecursiveQuantSolver(door, MODEL, constraints=tighter).solve(1).recommended,
                    f"accepted below {field}")
        checks.append(dict(gate_up=gu, down=down, bpw=rate, frontier=len(frontier)))
    return checks


def choices():
    """Compare round-zero picks, repricing the previous banks without reallocating."""
    ada = replace(DOOR, context_tokens=16384, max_concurrent_seqs=1)
    panels = {}
    for name, door, model in (
        ("plain", ada, MODEL),
        ("mtp", replace(ada, verify_tokens=4, mtp_prefix_rollback=True), MODEL),
        ("tether", replace(ada, verify_tokens=5), qwen4_tether(prefix_rollback=True)),
        ("dflash2", replace(ada, verify_tokens=4), qwen4_dflash2()),
    ):
        solver = RecursiveQuantSolver(door, model)
        old = mark_pareto([solver._eval_one(replace(r, alpha_temper_gamma=.22 if r.routed_target_bpw >= 3.55 else 1.))
                           for r in seed_candidates_for_door(solver.door, model)])
        new = solver.solve(1)
        previous, _ = solver._pick_balanced(old)
        pinned = solver._eval_one(replace(previous, alpha_temper_gamma=.22))
        require(pinned[0].per_layer_k == previous.per_layer_k and pinned[0].per_layer_k_down == previous.per_layer_k_down,
                "lost historical bank")
        panel = {}
        for tag, (r, l), size in (("previous", pinned, len(old)), ("current", new.recommended, len(new.pareto_frontier))):
            require(l.feasible and r.alpha_temper_gamma == .22, "invalid common comparison")
            pairs = inspect(solver, r, l)
            panel[tag] = dict(frontier=size, name=r.name, stored=l.routed_code_bpw, head=r.head_k,
                              pairs="".join(KCHAR[g] + KCHAR[d] for g, d in pairs),
                              kl_at_fixed_gamma=round(l.est_kl_proxy, 12))
        panels[name] = panel
    return panels


def main():
    alpha, errors = load_alpha_json(str(ALPHA)), load_eps_2d_json(str(ERRORS))
    require(sha256(ALPHA.read_bytes()).hexdigest() ==
            "e6ca91d527133f1a008c1df689e9410650a85b34bc72e51fb65f23e51bf07686", "different sensitivities")
    require(errors == QWEN4_L12_EMPIRICAL_REL_MSE_SAUCE and sha256(ERRORS.read_bytes()).hexdigest() ==
            "5ea5f8c763881886dd546b27d9de03dad2e721dc98c28d0773ffd9a02da1a138", "different distortion points")
    panels = [solve(alpha, errors, g, d) for g, d in ((None, None), (3.5, None), (3.5, 4))]
    require([p.get("gate_below_3_5") for p in panels] == [14, 0, None] and
            panels[0]["resident_gib"] == panels[1]["resident_gib"], "different protection or memory")
    summary = dict(model=MODEL.id, door=DOOR.id, executor=DOOR.executor, synthetic_seed=42,
                   previous_revision="a8a14f5a1332b202e1f4bc3982dea4076772d3fa",
                   fixed_bank_kl_cap=.0014, prices=compare(alpha, errors), panels=panels,
                   endpoints_5090=endpoints(), default_16k_choices=choices())
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
