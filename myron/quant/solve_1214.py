from __future__ import annotations

"""Solve the optimal 2x-DGX-Spark 1M-context EXL3 plan for DeepSeek-V4.1-Flash-1214 from real Pass-0 & alpha_1214.

Always writes the report. The flagship plan and its control are written only when the flagship fits the door; otherwise
the command prints the reasons and exits with status 1.
"""

import argparse
import json
import os
import sys
from dataclasses import replace

from .allocator import allocate_routed_experts_2d, export_exl3_moe_plan, load_real_pass0_stats
from .cli import _save_plan
from .contracts import CandidateRecipe
from .doors import DOORS, MODELS
from .ledger import evaluate_recipe
from .solver import RecursiveQuantSolver


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stats", default="./runs/dsv41_1214/pass0_stats")
    ap.add_argument("--alpha", default="./runs/dsv41_1214/alpha_sensitivity_1214.json")
    ap.add_argument("--out-plan", default="./runs/dsv41_1214/plan_1214_spark1m_2d_sauce.json")
    ap.add_argument("--out-ctrl", default="./runs/dsv41_1214/plan_1214_up28d_1d_ctrl.json")
    ap.add_argument("--out-report", default="./runs/dsv41_1214/solver_report_1214.json")
    ap.add_argument("--bpw", type=float, default=2.79)
    ap.add_argument("--decode-bpw", type=float, default=3.02)
    args = ap.parse_args(argv)

    door = DOORS["2x-spark-1m"]
    model = MODELS["dsv41-flash-1214"]
    stats = load_real_pass0_stats(args.stats, model.num_layers)
    alpha_raw = json.load(open(args.alpha))["alpha"]
    alpha = {int(k): float(v) for k, v in alpha_raw.items()}

    # 1. Run full multi-round RecursiveQuantSolver over real 1214 stats & alpha
    solver = RecursiveQuantSolver(door, model, stats=stats, alpha_per_layer=alpha)
    res = solver.solve(max_rounds=3)

    # 2. Construct our flagship 2x-Spark-1M 2D Staircase + Sauce production candidate & matched 1D up28d control
    STAIRCASE_2D = ((2.0, 2.0), (2.0, 3.0), (3.0, 3.0), (3.0, 4.0), (4.0, 4.0), (4.0, 5.0), (5.0, 5.0))
    rec_sauce = CandidateRecipe(
        name=f"drinkme_1214_2d_staircase_sauce_{args.bpw:.2f}bpw",
        scheme="exl3",
        routed_target_bpw=args.bpw,
        decode_bpw_cap=args.decode_bpw,
        allowed_k_grid=(2.0, 3.0, 4.0, 5.0),
        allowed_2d_pairs=STAIRCASE_2D,
        encoder_sauce="swiglu_2hess_gptaq",
        dense_k=5.0,
        wo_a_k=5.0,
        head_k=5.0,
        drafter_dense_k=5.0,
        drafter_expert_k=3.0,
        super_expert_energy_share=0.20,
        super_expert_min_k=5.0,
        rtaq_top_fraction=0.025,
        rtaq_min_k=3.33,
        drafter_Tap_min_k=3.0,
        k_bucket_penalty=1.0,
    )
    k_gu, k_d = allocate_routed_experts_2d(rec_sauce, model, stats, alpha)
    rec_sauce = replace(rec_sauce, per_layer_k=k_gu, per_layer_k_down=k_d)
    led_sauce = evaluate_recipe(rec_sauce, door, model, stats, alpha)
    plan_sauce = export_exl3_moe_plan(rec_sauce, model, stats, alpha, door=door)

    rec_ctrl = replace(
        rec_sauce,
        name="up28d_1214_1d_stock_2.80bpw",
        routed_target_bpw=2.80,
        decode_bpw_cap=3.10,
        allowed_2d_pairs=None,
        encoder_sauce="stock",
        rtaq_top_fraction=0.0,
        per_layer_k=None,
        per_layer_k_down=None,
    )
    k1_gu, k1_d = allocate_routed_experts_2d(rec_ctrl, model, stats, alpha)
    rec_ctrl = replace(rec_ctrl, per_layer_k=k1_gu, per_layer_k_down=k1_d)
    led_ctrl = evaluate_recipe(rec_ctrl, door, model, stats, alpha)
    plan_ctrl = export_exl3_moe_plan(rec_ctrl, model, stats, alpha, door=door)

    report = {
        "model": model.hf_repo,
        "revision": model.revision,
        "door": door.id,
        "alpha_l0_to_l39_ratio": round(alpha[0] / max(alpha[39], 1e-9), 2),
        "alpha_per_layer": alpha,
        "solver_rounds": [r.__dict__ for r in res.rounds],
        "pareto_frontier_count": len(res.pareto_frontier),
        "pareto_top5": [
            {
                "name": r.name,
                "bpw": round(l.effective_routed_bpw, 4),
                "usage_bpw": round(l.usage_weighted_bpw, 4),
                "resident_gib_rank": round(l.total_resident_gib_per_rank, 2),
                "headroom_gib_rank": round(l.headroom_gib_per_rank, 2),
                "est_kl_proxy": round(l.est_kl_proxy, 6),
                "est_tok_s": round(l.est_tok_s_with_spec, 2),
            }
            for r, l in res.pareto_frontier[:5]
        ],
        "flagship_2d_sauce": {
            "summary": plan_sauce["summary"],
            "feasible": led_sauce.feasible,
            "prune_reasons": led_sauce.prune_reasons,
            "resident_gib_per_rank": round(led_sauce.total_resident_gib_per_rank, 3),
            "headroom_gib_per_rank": round(led_sauce.headroom_gib_per_rank, 3),
            "est_kl_proxy": round(led_sauce.est_kl_proxy, 6),
            "est_tok_s_with_spec": round(led_sauce.est_tok_s_with_spec, 2),
        },
        "control_1d_up28d": {
            "summary": plan_ctrl["summary"],
            "feasible": led_ctrl.feasible,
            "prune_reasons": led_ctrl.prune_reasons,
            "resident_gib_per_rank": round(led_ctrl.total_resident_gib_per_rank, 3),
            "headroom_gib_per_rank": round(led_ctrl.headroom_gib_per_rank, 3),
            "est_kl_proxy": round(led_ctrl.est_kl_proxy, 6),
            "est_tok_s_with_spec": round(led_ctrl.est_tok_s_with_spec, 2),
        },
        "kl_reduction_pct_vs_up28d_ctrl": round(100.0 * (1.0 - led_sauce.est_kl_proxy / max(led_ctrl.est_kl_proxy, 1e-12)), 2),
    }
    outputs = {args.out_report: report}
    if led_sauce.feasible:
        outputs.update({args.out_plan: plan_sauce, args.out_ctrl: plan_ctrl})
    for path, payload in outputs.items():
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        _save_plan(path, payload)
    print(json.dumps(report, indent=2))
    if not led_sauce.feasible:
        print(f"{rec_sauce.name} does not fit {door.id}: {'; '.join(led_sauce.prune_reasons)}. No plan written.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
