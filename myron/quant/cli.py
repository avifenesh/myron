from __future__ import annotations

import argparse
import json
import os
import sys

from .adapters.dsv41 import inspect_dsv41_checkpoint, probe_dsv41_layer_exl3_eps
from .allocator import export_exl3_moe_plan, load_alpha_json, load_eps_2d_json, load_real_pass0_stats
from .doors import DOORS, MODELS
from .solver import RecursiveQuantSolver


def cmd_doors(_args: argparse.Namespace) -> int:
    for d in DOORS.values():
        print(
            f"{d.id:16s} | TP={d.tp_ranks} | cap={d.max_resident_model_gib_per_rank:6.2f} GiB/rank "
            f"| bw={d.bw_gbs_per_rank:6.0f} GB/s | ctx={d.context_tokens:,} | {d.name}"
        )
    return 0


def cmd_solve(args: argparse.Namespace) -> int:
    door = DOORS[args.door]
    model = MODELS[args.model]
    eps_table = None
    if args.eps:
        eps_table = {float(k): float(v) for k, v in (item.split(":") for item in args.eps.split(","))}
    eps_2d = load_eps_2d_json(args.eps2d_json) if args.eps2d_json else None
    alpha = load_alpha_json(args.alpha_json) if args.alpha_json else None
    stats = load_real_pass0_stats(args.stats_dir, model.num_layers) if args.stats_dir else None

    solver = RecursiveQuantSolver(
        door=door, model=model, stats=stats, alpha_per_layer=alpha, eps_table=eps_table, eps_2d=eps_2d
    )
    res = solver.solve(max_rounds=args.rounds)

    print("=== drinkme Recursive Quantization Solver ===")
    print(f"Model : {model.name}")
    print(f"Door  : {door.name} (ceiling {door.max_resident_model_gib_per_rank:.2f} GiB/rank, KL <= {door.max_kl_nats})")
    for rd in res.rounds:
        print(
            f"  [Round {rd.round_idx}] evaluated={rd.evaluated:3d} | feasible={rd.feasible:3d} "
            f"| pareto={rd.pareto_count:2d} | min_KL={rd.best_kl or -1:.5f} | max_tok/s={rd.best_tok_s or 0:.1f}"
        )

    print("\n--- Control Baselines ---")
    for rec, led in res.all_evaluated[:2]:
        status = "PASS" if led.feasible else "PRUNED (" + "; ".join(led.prune_reasons) + ")"
        print(
            f"  {rec.name:32s} | {led.total_resident_gib_per_rank:6.2f} GiB/rank "
            f"| KL={led.est_kl_proxy:.5f} | {led.est_tok_s_with_spec:5.1f} tok/s | {status}"
        )

    print("\n--- Surviving Speed x Fidelity Pareto Frontier ---")
    for rec, led in res.pareto_frontier:
        star = " <-- RECOMMENDED" if (res.recommended and rec.name == res.recommended[0].name) else ""
        print(
            f"  {rec.name:44s} | {led.total_resident_gib_per_rank:6.2f} GiB/rank (free {led.headroom_gib_per_rank:4.2f}G) "
            f"| bpw={led.effective_routed_bpw:.3f} (use {led.usage_weighted_bpw:.3f}) "
            f"| KL={led.est_kl_proxy:.5f} | {led.est_tok_s_with_spec:5.1f} tok/s ({led.est_verify_step_ms:4.1f} ms){star}"
        )

    if args.out and res.recommended:
        rec, led = res.recommended
        kd_map = rec.per_layer_k_down or rec.per_layer_k or {}
        moe_plan = export_exl3_moe_plan(rec, model, stats, alpha) if rec.per_layer_k else {}
        payload = {
            "door": door.id,
            "model": model.id,
            "revision": model.revision,
            "recipe": {
                "name": rec.name,
                "scheme": rec.scheme,
                "encoder_sauce": rec.encoder_sauce,
                "routed_target_bpw": rec.routed_target_bpw,
                "decode_bpw_cap": rec.decode_bpw_cap,
                "dense_k": rec.dense_k,
                "wo_a_k": rec.wo_a_k,
                "head_k": rec.head_k,
                "include_drafter": rec.include_drafter,
                "drafter_dense_k": rec.drafter_dense_k,
                "drafter_expert_k": rec.drafter_expert_k,
                "rtaq_top_fraction": rec.rtaq_top_fraction,
                "rtaq_min_k": rec.rtaq_min_k,
                "super_expert_min_k": rec.super_expert_min_k,
            },
            "ledger": led.__dict__,
            "exl3_moe_plan": moe_plan,
            "layers": {
                str(l): {
                    "k": ks,
                    "k_down": kd_map.get(l, ks),
                    "pairs_hist": {
                        f"{gu}/{kd}": sum(1 for a, b in zip(ks, kd_map.get(l, ks)) if (a, b) == (gu, kd))
                        for gu, kd in sorted(set(zip(ks, kd_map.get(l, ks))))
                    },
                }
                for l, ks in (rec.per_layer_k or {}).items()
            },
        }
        with open(args.out, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved recommended {model.num_layers}-layer 2D allocation plan to {args.out}")
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    info = inspect_dsv41_checkpoint(args.ckpt)
    print(json.dumps(info, indent=2))
    return 0


def cmd_probe_layer(args: argparse.Namespace) -> int:
    from .gpu_lease import lease_gpu

    with lease_gpu(args.gpu) as uuid:
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        ks = tuple(float(x) for x in args.ks.split(","))
        exps = tuple(int(x) for x in args.experts.split(","))
        res = probe_dsv41_layer_exl3_eps(args.ckpt, layer=args.layer, sample_experts=exps, ks=ks)
        print(json.dumps(res, indent=2))
        if args.out:
            with open(args.out, "w") as f:
                json.dump(res, f, indent=2)
    return 0


def cmd_probe_2d(args: argparse.Namespace) -> int:
    import torch
    from exllamav3 import Config, Tokenizer
    from .exl3_stream import get_clean_exl3_text_rows, probe_exl3_layer_2d_eps
    from .gpu_lease import lease_gpu

    with lease_gpu(args.gpu) as uuid:
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        tdir = args.tokenizer_dir or args.ckpt
        cfg = Config.from_directory(tdir)
        tok = Tokenizer.from_config(cfg)
        rows = get_clean_exl3_text_rows(tok, 36, columns=1024)
        cal_ids = torch.cat(rows, dim=0).to(torch.long).contiguous()
        res = probe_exl3_layer_2d_eps(
            args.ckpt, cal_ids, layer_id=args.layer, top_n_experts=args.top_experts, device_idx=0
        )
        print(json.dumps(res, indent=2))
        if args.out:
            with open(args.out, "w") as f:
                json.dump(res, f, indent=2)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="drinkme", description="Constraint-driven recursive LLM quantization optimizer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_doors = sub.add_parser("doors", help="List built-in hardware deployment doors")
    p_doors.set_defaults(func=cmd_doors)

    p_solve = sub.add_parser("solve", help="Run recursive constraint-driven quantization search")
    p_solve.add_argument("--door", default="2x-spark-1m", choices=sorted(DOORS.keys()))
    p_solve.add_argument("--model", default="dsv41-flash-1214", choices=sorted(MODELS.keys()))
    p_solve.add_argument("--rounds", type=int, default=3)
    p_solve.add_argument("--eps", default="", help="Empirical 1D eps(K) table, e.g. 2:0.024,3:0.0041,4:0.00055,5:0.00009")
    p_solve.add_argument("--eps2d-json", default="", help="Empirical 2D eps(K_gu/K_d) JSON from `drinkme probe-2d`")
    p_solve.add_argument("--alpha-json", default="", help="Measured per-layer output-KL sensitivity alpha_l JSON")
    p_solve.add_argument("--stats-dir", default="", help="Optional pass-0 expert routing statistics directory")
    p_solve.add_argument("-o", "--out", default="")
    p_solve.set_defaults(func=cmd_solve)

    p_insp = sub.add_parser("inspect-dsv41", help="Header-only audit of a DeepSeek-V4.1-Flash checkpoint")
    p_insp.add_argument("ckpt")
    p_insp.set_defaults(func=cmd_inspect)

    p_probe = sub.add_parser("probe-layer", help="Empirical 1D EXL3 eps(K) & speed probe on DeepSeek-V4.1 weights")
    p_probe.add_argument("ckpt")
    p_probe.add_argument("--gpu", type=int, default=0)
    p_probe.add_argument("--layer", type=int, default=0)
    p_probe.add_argument("--experts", default="0,1,2,3")
    p_probe.add_argument("--ks", default="2,2.5,3,4,5")
    p_probe.add_argument("-o", "--out", default="")
    p_probe.set_defaults(func=cmd_probe_layer)

    p_p2d = sub.add_parser("probe-2d", help="Measure empirical 2D SwiGLU (K_gu, K_down) convex hull on an ExLlamaV3 MoE layer")
    p_p2d.add_argument("ckpt")
    p_p2d.add_argument("--tokenizer-dir", default="", help="Fallback directory containing tokenizer.json if absent in ckpt")
    p_p2d.add_argument("--gpu", type=int, default=0)
    p_p2d.add_argument("--layer", type=int, default=12)
    p_p2d.add_argument("--top-experts", type=int, default=10)
    p_p2d.add_argument("-o", "--out", default="")
    p_p2d.set_defaults(func=cmd_probe_2d)

    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
