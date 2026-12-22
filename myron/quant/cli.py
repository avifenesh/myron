from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections import Counter
from dataclasses import asdict, fields, replace
from pathlib import Path

from .adapters import memra
from .adapters.dsv41 import inspect_dsv41_checkpoint, probe_dsv41_layer_exl3_eps
from .allocator import (
    export_exl3_moe_plan,
    load_alpha_json,
    load_eps_2d_json,
    load_real_pass0_stats,
    parse_eps,
)
from .contracts import BlockAcceptance, Constraints, pair_bpw
from .doors import DOORS, MODELS, qwen4_dflash2, qwen4_tether
from .ledger import exl3_bank_error
from .solver import RecursiveQuantSolver, minimum_projection_pair


def cmd_doors(_args: argparse.Namespace) -> int:
    for d in DOORS.values():
        print(
            f"{d.id:16s} | TP={d.tp_ranks} | cap={d.max_resident_model_gib_per_rank:6.2f} GiB/rank "
            f"| bw={d.bw_gbs_per_rank:6.0f} GB/s | ctx={d.context_tokens:,} | {d.name}"
        )
    return 0


def load_acceptance(path, width):
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict) or not isinstance(data.get("measurements"), list):
        raise ValueError("expected a block acceptance profile with measurements")  # noqa: TRY004
    keys = ("model", "source", "precision", "target_manifest_sha256", "workload_sha256")
    common = {k: data[k] for k in keys}
    rows = {}
    for measurement in data["measurements"]:
        row = BlockAcceptance(**common, **measurement)
        if row.verify_tokens in rows:
            raise ValueError("duplicate verification width in acceptance profile")
        rows[row.verify_tokens] = row
    if width not in rows:
        raise ValueError(f"no acceptance measurement for verification width {width}")
    return rows[width]


def _save_plan(path, payload):
    """Only replace the destination after a complete finite JSON write."""
    path = Path(path)
    data = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
            f.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def cmd_solve(args: argparse.Namespace) -> int:
    door = DOORS[args.door]
    model = MODELS[args.model]
    limits = args.constraints
    door = replace(door, verify_tokens=args.verify_tokens or door.verify_tokens,
                   context_tokens=args.context_tokens or door.context_tokens,
                   max_concurrent_seqs=args.sequences or door.max_concurrent_seqs)
    if args.mlx_checkpoint:
        from .adapters.mlx import checkpoint_capacity
        try:
            payload = checkpoint_capacity(args.mlx_checkpoint, limits.bind(door), model)
        except (KeyError, OSError, TypeError, ValueError, IndexError) as exc:
            print(f"Cannot inspect MLX checkpoint: {exc}", file=sys.stderr)
            return 2
        ledger = payload["ledger"]
        print(payload["scope"])
        print(f"{payload['tensor_count']} tensors, {payload['tensor_bytes']:,} bytes. "
              f"Estimated {ledger['total_resident_gib_per_rank']:.2f} GiB including cache and scratch "
              f"of {ledger['ceiling_gib_per_rank']:.2f} GiB available.")
        if not ledger["fits_memory"]:
            print("Checkpoint exceeds memory budget. No output written.", file=sys.stderr)
            return 1
        if args.out:
            _save_plan(args.out, payload)
        return 0
    if args.dflash2 or args.tether:
        model = args.block_model
    if args.memra or model.block_draft:
        try:
            door = memra.resolve(replace(door, executor="memra", mtp_prefix_rollback=bool(
                args.prefix_rollback and not model.block_draft)), model)
        except ValueError as exc:
            print(f"Cannot plan Memra: {exc}", file=sys.stderr)
            return 2
    try:
        solver = RecursiveQuantSolver(
            door=door, model=model,
            stats=load_real_pass0_stats(args.stats_dir, model.num_layers) if args.stats_dir else None,
            alpha_per_layer=load_alpha_json(args.alpha_json) if args.alpha_json else None,
            eps_table=parse_eps(args.eps) if args.eps is not None else None,
            eps_2d=load_eps_2d_json(args.eps2d_json) if args.eps2d_json else None,
            constraints=limits,
            alpha_temper_gamma=args.alpha_gamma,
        )
    except (KeyError, OSError, TypeError, ValueError, OverflowError) as exc:
        print(f"Cannot load calibration: {exc}", file=sys.stderr)
        return 2
    door = solver.door
    res = solver.solve(max_rounds=args.rounds)

    print("=== drinkme planning estimates (not measured inference results) ===")
    print(f"Model : {model.name}")
    if door.executor == "memra":
        print(f"Memra : BF16 trunk, Q8 state, {door.max_concurrent_seqs} × {door.context_tokens:,} rows")
    if model.block_draft:
        print(f"Draft : {model.block_draft.source} ({model.block_draft.precision}, "
              f"{door.verify_tokens - 1} proposals per round)")
        if model.block_acceptance:
            a = model.block_acceptance
            print(f"Yield : {a.tokens_per_round:.3f} tokens/round from {a.rounds} measured rounds "
                  f"(target manifest {a.target_manifest_sha256[:12]})")
        else:
            print("Yield : assuming half the proposals are accepted")
    print(f"Door  : {door.name} (ceiling {door.max_resident_model_gib_per_rank:.3f} GiB/rank, "
          f"KL proxy <= {door.max_kl_nats:g})")
    print(f"Goal  : {limits.objective} | host <= {door.host_ram_offload_gib:g} GiB"
          + (f" | stored <= {limits.max_routed_bpw:g} bpw" if limits.max_routed_bpw else "")
          + (f" | decode <= {limits.max_decode_bpw:g} bpw" if limits.max_decode_bpw else "")
          + (f" | gate/up >= K{limits.min_gate_up_k:g}" if limits.min_gate_up_k else "")
          + (f" | down >= K{limits.min_down_k:g}" if limits.min_down_k else "")
          + (f" | estimated >= {limits.min_est_tok_s:g} tok/s" if limits.min_est_tok_s else ""))
    if res.all_evaluated:
        print(f"Proxy : sensitivity exponent {res.all_evaluated[0][0].alpha_temper_gamma:g}")
    for rd in res.rounds:
        best_kl = "n/a" if rd.best_kl is None else f"{rd.best_kl:.5f}"
        print(
            f"  [Round {rd.round_idx}] evaluated={rd.evaluated:3d} | feasible={rd.feasible:3d} "
            f"| pareto={rd.pareto_count:2d} | min_KL_proxy={best_kl}"
        )

    print("\n--- Control Baselines ---")
    for rec, led in res.all_evaluated[:2]:
        status = "PASS" if led.feasible else "PRUNED (" + "; ".join(led.prune_reasons) + ")"
        print(
            f"  {rec.name:32s} | {led.total_resident_gib_per_rank:6.2f} GiB/rank "
            f"| KL_proxy={led.est_kl_proxy:.5f} | {status}"
        )

    if res.recommended is None:
        gu, down = minimum_projection_pair(door, limits)
        minimum = pair_bpw(gu, down)
        capped = [f"{kind} {cap!r}" for kind, cap in (("stored", limits.max_routed_bpw),
                                                      ("decode", limits.max_decode_bpw))
                  if cap is not None and minimum > cap]
        if reason := exl3_bank_error(door, model):
            print(reason, file=sys.stderr)
        elif capped:
            print(f"Cheapest permitted pair (gate/up K{gu:g}, down K{down:g}) requires "
                  f"{minimum!r} code bpw, above the requested limit: {', '.join(capped)}.", file=sys.stderr)
        else:
            allocated = [led for rec, led in res.all_evaluated if rec.per_layer_k]
            if allocated:
                print("Separate extrema across allocated candidates: "
                      f"minimum resident {min(x.total_resident_gib_per_rank for x in allocated):.3f} GiB/rank, "
                      f"minimum host {min(x.host_pinned_gib for x in allocated):.3f} GiB, "
                      f"minimum KL proxy {min(x.est_kl_proxy for x in allocated):.6g}, "
                      f"maximum estimated {max(x.est_tok_s_with_spec for x in allocated):.3f} tok/s.",
                      file=sys.stderr)
            else:
                reasons = dict.fromkeys(led.prune_reasons[-1] for _, led in res.all_evaluated if led.prune_reasons)
                print("; ".join(list(reasons)[:3]), file=sys.stderr)
        print(f"No feasible plan found for {model.id} on {door.id}. No output written.", file=sys.stderr)
        return 1
    print("\n--- Feasible plans on the estimated Pareto frontier ---")
    for rec, led in res.pareto_frontier:
        star = " <-- RECOMMENDED" if rec is res.recommended[0] else ""
        print(
            f"  {rec.name:44s} | {led.total_resident_gib_per_rank:6.3f} GiB/rank "
            f"({led.budget_remaining_gib_per_rank:.3f} GiB below ceiling) "
            f"| code bpw={led.routed_code_bpw:.4f} (decode {led.decode_code_bpw:.4f}) "
            f"| with metadata bpw={led.effective_routed_bpw:.3f} "
            f"| KL_proxy={led.est_kl_proxy:.6g} | est {led.est_tok_s_with_spec:.2f} tok/s{star}"
        )

    if args.out and res.recommended:
        rec, led = res.recommended
        kd_map = rec.per_layer_k_down or rec.per_layer_k or {}
        moe_plan = export_exl3_moe_plan(rec, model, solver.stats, solver.alpha, door=door) if rec.per_layer_k else {}
        payload = {
            "door": door.id,
            "executor": "memra" if door.executor == "memra" else "generic",
            "context_tokens": door.context_tokens,
            "max_concurrent_seqs": door.max_concurrent_seqs,
            "verify_tokens": door.verify_tokens,
            "model": model.id,
            "revision": model.revision,
            "constraints": asdict(limits),
            "budget": {
                "ceiling_gib_per_rank": door.max_resident_model_gib_per_rank,
                "usable_gib_per_rank": door.usable_vram_gib_per_rank,
                "reserved_gib_per_rank": door.safety_headroom_gib_per_rank,
                "host_gib": door.host_ram_offload_gib,
                "max_kl_proxy": door.max_kl_nats,
            },
            "estimates": {
                "routing": "pass0" if args.stats_dir else "synthetic",
                "sensitivity": "provided" if args.alpha_json else "default",
                "distortion_1d_override": args.eps is not None,
                "distortion_2d_override": bool(args.eps2d_json),
                "throughput": "modeled",
                "yield": "profile" if model.block_acceptance else "assumed" if rec.include_drafter else "plain",
            },
            "recipe": {
                "name": rec.name,
                "scheme": rec.scheme,
                "encoder_sauce": rec.encoder_sauce,
                "routed_target_bpw": rec.routed_target_bpw,
                "decode_bpw_cap": rec.decode_bpw_cap,
                "dense_k": rec.dense_k,
                "wo_a_k": rec.wo_a_k,
                "head_k": rec.head_k,
                "offload_embed_host": rec.offload_embed_host,
                "offload_engram_nvme": rec.offload_engram_nvme,
                "drop_vision_tower": rec.drop_vision_tower,
                "include_drafter": rec.include_drafter,
                "drafter_dense_k": rec.drafter_dense_k,
                "drafter_expert_k": rec.drafter_expert_k,
                "rtaq_top_fraction": rec.rtaq_top_fraction,
                "rtaq_min_k": rec.rtaq_min_k,
                "super_expert_energy_share": rec.super_expert_energy_share,
                "super_expert_min_k": rec.super_expert_min_k,
                "drafter_Tap_min_k": rec.drafter_Tap_min_k,
                "alpha_temper_gamma": rec.alpha_temper_gamma,
                "min_gate_up_k": rec.min_gate_up_k,
                "min_down_k": rec.min_down_k,
                "max_layer_bpw_drop": rec.max_layer_bpw_drop,
                "allowed_k_grid": rec.allowed_k_grid,
                "allowed_2d_pairs": rec.allowed_2d_pairs,
                "expert_granularity": door.expert_granularity,
            },
            "ledger": led.__dict__,
            "exl3_moe_plan": moe_plan,
            "layers": {
                str(layer): {
                    "k": ks,
                    "k_down": kd_map.get(layer, ks),
                    "pairs_hist": {
                        f"{gu}/{kd}": n
                        for (gu, kd), n in sorted(Counter(zip(ks, kd_map.get(layer, ks), strict=True)).items())
                    },
                }
                for layer, ks in (rec.per_layer_k or {}).items()
            },
        }
        if door.executor == "memra":
            payload["target_layout"] = {
                "resident_dense_bits": door.resident_dense_bits,
                "resident_embedding_bits": door.resident_embedding_bits,
                "mmap_cpu_lookup": door.mmap_cpu_lookup,
                "unified_memory": door.unified_memory,
                "embedding_k": 6, "ngram_k": 8,
            }
        if model.block_draft:
            if model.block_acceptance:
                payload["block_acceptance"] = asdict(model.block_acceptance)
            payload["recipe"].pop("drafter_dense_k")
            payload["recipe"].pop("drafter_expert_k")
            payload["recipe"]["block_draft"] = {
                **asdict(model.block_draft), "target_layers": model.drafter_reads_layers,
                "verify_tokens": door.verify_tokens, "kv_bytes": model.block_draft.kv_bytes(door),
                "target_read_bytes_per_round": model.block_draft.target_read_bytes(door),
                "rollback_bytes": led.execution_layout["state_per_sequence"]["rollback_bytes"]
                                  * door.max_concurrent_seqs,
            }
        _save_plan(args.out, payload)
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


def cmd_oq(args: argparse.Namespace) -> int:
    from .oq_mlx import run

    receipt = run(Path(args.src), Path(args.out), level=args.level, engine_python=Path(args.engine_python),
                  enhanced=args.enhanced, imatrix=Path(args.imatrix) if args.imatrix else None,
                  group_size=args.group, text_only=args.text_only, target_bpw=args.target_bpw,
                  hard_cap_bpw=args.hard_cap_bpw)
    print(json.dumps(receipt["census"]))
    return 0


def cmd_import_glimmer(args: argparse.Namespace) -> int:
    from .glimmer import import_checkpoint

    receipt = import_checkpoint(args.src, args.out, group=args.group, dtype=args.dtype, refit=not args.no_refit,
                                workers=args.workers, revision=args.revision, source_id=args.source_id,
                                check=not args.no_verify)
    print(json.dumps({k: v for k, v in receipt.items() if k not in ("source", "files")}, indent=2))
    return 0


def cmd_graft_glimmer_vision(args: argparse.Namespace) -> int:
    from .glimmer import graft_vision

    receipt = graft_vision(args.language, args.vision, args.out, language_id=args.language_id,
                           vision_id=args.vision_id)
    print(json.dumps(receipt, indent=2))  # the whole receipt, as written to OUT/myron-graft.json
    return 0


def cmd_requant_glimmer_vision(args: argparse.Namespace) -> int:
    from .glimmer_vision import Plan

    plan = Plan(args.base, args.bf16, args.modules, bits=args.bits, group=args.group)
    calibration = None
    if args.method == "gptq" and args.hessians:
        from .glimmer_vision_mlx import hessian_of

        index = Path(args.hessians) / "index.json"
        if not index.is_file():
            if not args.calib:
                raise SystemExit(f"{args.hessians} holds no hessians; --calib collects them")
            from .glimmer_vision_mlx import calibration_images, collect_hessians

            images, calibration = calibration_images(args.calib, args.bf16, args.max_image_tokens)
            collect_hessians(args.base, images, args.hessians, log=lambda m: print(m, flush=True))
            (Path(args.hessians) / "calibration.json").write_text(json.dumps(calibration, indent=2) + "\n")
        calibration = json.loads(index.read_text())
        extra = Path(args.hessians) / "calibration.json"
        if extra.is_file():
            calibration.update(json.loads(extra.read_text()))
        calibration["damp"] = args.damp
        results = {}
        for done, stem in enumerate(plan.stems, 1):
            results[stem] = plan.quantize(stem, hessian_of(args.hessians, stem), "gptq", damp=args.damp)
            if done % 10 == 0 or done == len(plan.stems):
                print(f"gptq {done}/{len(plan.stems)} modules", flush=True)
    elif args.method == "gptq":
        if not args.calib:
            raise SystemExit("--method gptq needs --calib or --hessians")
        from .glimmer_vision_mlx import calibrate, calibration_images

        images, calibration = calibration_images(args.calib, args.bf16, args.max_image_tokens)
        results, run = calibrate(plan, images, damp=args.damp, log=lambda m: print(m, flush=True))
        calibration.update(run, sequential=True)
    else:
        results = {stem: plan.quantize(stem) for stem in plan.stems}
    receipt = plan.write(results, args.out, vision_only=args.vision_only, base_id=args.base_id, bf16_id=args.bf16_id,
                         calibration=calibration)
    print(json.dumps({k: receipt[k] for k in ("spec", "bits", "group_size", "modules", "before", "bytes", "error")},
                     indent=2))
    return 0


def cmd_flash(args):
    from .flash_pack import convert

    convert(args.source, args.out, args.text_gib)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="drinkme", description="Constraint-driven recursive LLM quantization optimizer")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_doors = sub.add_parser("doors", help="List built-in hardware deployment doors")
    p_doors.set_defaults(func=cmd_doors)

    flash = sub.add_parser("flash", help="Compact Mistral 5 Flash MXFP4 expert pairs on one CUDA GPU")
    flash.add_argument("--source", type=Path, required=True)
    flash.add_argument("--out", type=Path, required=True)
    flash.add_argument("--text-gib", type=float, default=195, help="Aggregate TP2 text weight limit")
    flash.set_defaults(func=cmd_flash)

    p_solve = sub.add_parser("solve", help="Run recursive constraint-driven quantization search")
    p_solve.add_argument("--door", default="2x-spark-1m", choices=sorted(DOORS.keys()))
    p_solve.add_argument("--model", default="dsv41-flash-1214", choices=sorted(MODELS.keys()))
    p_solve.add_argument("--rounds", type=int, default=3)
    goal = p_solve.add_argument_group("planning constraints")
    goal.add_argument("--objective", choices=("balanced", "quality", "speed"), default="balanced",
                      help="Choose a tradeoff, lowest KL proxy or highest estimated decode rate")
    goal.add_argument("--max-resident-gib", type=float, help="Per-rank ceiling including cache and scratch")
    goal.add_argument("--max-host-gib", type=float, help="Host offload ceiling, excluding file mappings")
    goal.add_argument("--max-routed-bpw", type=float, help="Maximum mean stored expert code bits per weight")
    goal.add_argument("--max-decode-bpw", type=float, help="Maximum routed code bits weighted by selections")
    goal.add_argument("--min-gate-up-k", type=float, help="Minimum EXL3 rate for each routed gate and up matrix")
    goal.add_argument("--min-down-k", type=float, help="Minimum EXL3 rate for each routed down matrix")
    goal.add_argument("--max-kl-proxy", type=float, help="Upper bound on the distortion proxy")
    goal.add_argument("--min-est-tok-s", type=float, help="Lower bound on modeled decode tokens per second")
    p_solve.add_argument("--mlx-checkpoint", help="Check an existing Qwen4 MLX affine checkpoint for UMA capacity")
    p_solve.add_argument("--memra", action="store_true",
                         help="Use native Qwen4 EXL3 residency for plain or MTP (automatic for Tether/DFlash2)")
    p_solve.add_argument("--verify-tokens", type=int, help="Verification width including the known token")
    p_solve.add_argument("--context-tokens", type=int, help="Allocated cache rows per sequence (Memra or MLX)")
    p_solve.add_argument("--sequences", type=int, help="Concurrent resident sequences (Memra or MLX)")
    p_solve.add_argument("--acceptance-json", help="Measured block proposal counts at this verification width")
    p_solve.add_argument("--prefix-rollback", action="store_true",
                         help="Plan a verifier that only snapshots proper recurrent prefixes")
    draft = p_solve.add_mutually_exclusive_group()
    draft.add_argument("--dflash2", choices=("q4", "q8", "mixed", "bf16"),
                       help="Plan causal DFlash2 instead of MTP")
    draft.add_argument("--tether", action="store_true", help="Plan Tether v4 with shared target state")
    p_solve.add_argument("--eps", help="1D proxy values overriding the 2D diagonal, e.g. 2:0.024,3:0.0041,4:0.00055")
    p_solve.add_argument("--eps2d-json", default="", help="Empirical 2D eps(K_gu/K_d) JSON from `drinkme probe-2d`")
    p_solve.add_argument("--alpha-json", default="", help="Measured per-layer output-KL sensitivity alpha_l JSON")
    p_solve.add_argument("--alpha-gamma", type=float, help="Fixed exponent on all layer sensitivities (0 to 1)")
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

    p_p2d = sub.add_parser("probe-2d", help="Measure the empirical SwiGLU rate frontier on an ExLlamaV3 MoE layer")
    p_p2d.add_argument("ckpt")
    p_p2d.add_argument("--tokenizer-dir", default="", help="Fallback directory for tokenizer.json")
    p_p2d.add_argument("--gpu", type=int, default=0)
    p_p2d.add_argument("--layer", type=int, default=12)
    p_p2d.add_argument("--top-experts", type=int, default=10)
    p_p2d.add_argument("-o", "--out", default="")
    p_p2d.set_defaults(func=cmd_probe_2d)

    p_graft = sub.add_parser("graft-glimmer-vision",
                             help="Join the language weights of one MLX Glimmer build with the vision tower of another")
    p_graft.add_argument("language", help="MLX build whose language tensors are kept")
    p_graft.add_argument("vision", help="MLX build whose vision tensors and vision quantization entries are taken")
    p_graft.add_argument("out", help="Empty output directory")
    p_graft.add_argument("--language-id", help="Hugging Face repo id of the language build, recorded in the receipt")
    p_graft.add_argument("--vision-id", help="Hugging Face repo id of the vision build, recorded in the receipt")
    p_graft.set_defaults(func=cmd_graft_glimmer_vision)

    p_rv = sub.add_parser("requant-glimmer-vision",
                          help="Rewrite chosen vision modules of an MLX Glimmer build as MLX affine codes from BF16")
    p_rv.add_argument("base", help="MLX build whose other tensors are copied")
    p_rv.add_argument("bf16", help="The BF16 release the modules are quantized from")
    p_rv.add_argument("out", help="Empty output directory")
    p_rv.add_argument("--modules", default="8bit",
                      help="Comma list: all, Nbit (modules the base holds at N bits), q_proj, k_proj, v_proj, proj, fc1, "
                           "fc2, layers=A-B")
    p_rv.add_argument("--bits", type=int, default=4, choices=(4, 8))
    p_rv.add_argument("--group", type=int, default=64, choices=(32, 64, 128))
    p_rv.add_argument("--method", default="rtn", choices=("rtn", "gptq"),
                      help="rtn: round to nearest; gptq: fit to the input second moments on --calib images "
                           "(serving engine's Python)")
    p_rv.add_argument("--calib", help="Image panel directory (data/panel.jsonl) for gptq")
    p_rv.add_argument("--hessians", help="Directory of input second moments for gptq: read when present, else "
                                         "collected there from --calib in one pass of the base tower")
    p_rv.add_argument("--max-image-tokens", type=int, default=1024, help="Merged-token cap per calibration image")
    p_rv.add_argument("--damp", type=float, default=0.01, help="GPTQ damping, a fraction of the mean diagonal")
    p_rv.add_argument("--vision-only", action="store_true", help="Write only the vision tensors (for the gate)")
    p_rv.add_argument("--base-id", help="Hugging Face repo id of the base build, recorded in the receipt")
    p_rv.add_argument("--bf16-id", help="Hugging Face repo id of the BF16 release, recorded in the receipt")
    p_rv.set_defaults(func=cmd_requant_glimmer_vision)

    p_glim = sub.add_parser("import-glimmer",
                            help="Write MLX affine weights from a Muse Glimmer 1.5 INT4 release, codes unchanged")
    p_glim.add_argument("src", help="Directory holding the fractional_q4 release (model or DFlash-2 assistant)")
    p_glim.add_argument("out", help="Empty output directory")
    p_glim.add_argument("--group", type=int, default=128, choices=(32, 64, 128),
                        help="MLX group size for the language weights; each trained scale is repeated")
    p_glim.add_argument("--dtype", default="bf16", choices=("bf16", "fp16", "fp32"),
                        help="Storage of scales and biases; MLX computes in this type")
    p_glim.add_argument("--no-refit", action="store_true",
                        help="Round each scale and bias on its own, without choosing the closest stored pair")
    p_glim.add_argument("--no-verify", action="store_true", help="Skip the re-read of the written checkpoint")
    p_glim.add_argument("--revision", help="Source revision to record in the receipt")
    p_glim.add_argument("--source-id", help="Hugging Face repo id of the source, recorded in the receipt")
    p_glim.add_argument("--workers", type=int, default=8)
    p_glim.set_defaults(func=cmd_import_glimmer)

    p_oq = sub.add_parser("oq", help="Quantize a BF16 checkpoint with oMLX's mixed-precision oQ and record a receipt")
    p_oq.add_argument("src", help="BF16 source checkpoint directory")
    p_oq.add_argument("out", help="Output directory (must not exist)")
    p_oq.add_argument("--level", type=float, required=True, help="oQ level: 2, 2.5, 2.7, 3, 3.5, 4, 5, 6 or 8")
    p_oq.add_argument("--engine-python", required=True, help="Python of an oMLX checkout's environment")
    p_oq.add_argument("--enhanced", action="store_true", help="oQe: imatrix-weighted calibration")
    p_oq.add_argument("--imatrix", help="Existing oQe imatrix cache (.npz) to reuse")
    p_oq.add_argument("--group", type=int, default=64, help="Default group size")
    p_oq.add_argument("--text-only", action="store_true", help="Leave the vision tower out")
    p_oq.add_argument("--target-bpw", type=float)
    p_oq.add_argument("--hard-cap-bpw", type=float)
    p_oq.set_defaults(func=cmd_oq)

    args = ap.parse_args(argv)
    if args.cmd == "solve":
        try:
            args.constraints = Constraints(**{f.name: getattr(args, f.name) for f in fields(Constraints)})
        except ValueError as exc:
            ap.error(str(exc))
        if args.rounds < 1:
            ap.error("--rounds must be positive")
        if args.alpha_gamma is not None and not 0 <= args.alpha_gamma <= 1:
            ap.error("--alpha-gamma must be between 0 and 1")
        if any(n is not None and n < 1 for n in (args.context_tokens, args.sequences)):
            ap.error("--context-tokens and --sequences must be positive")
        if (args.context_tokens or args.sequences) and not (
                args.memra or args.dflash2 or args.tether or args.mlx_checkpoint):
            ap.error("context and sequence overrides require a Memra or MLX cache layout")
        if args.mlx_checkpoint:
            if (args.constraints != Constraints(max_resident_gib=args.max_resident_gib)
                    or any((args.dflash2, args.tether, args.memra, args.prefix_rollback, args.acceptance_json,
                             args.eps is not None, args.eps2d_json, args.alpha_json, args.alpha_gamma is not None,
                             args.stats_dir))):
                ap.error("--mlx-checkpoint is a capacity check and cannot use EXL3 search or draft options")
        elif "exl3" not in DOORS[args.door].allowed_schemes:
            ap.error("this door cannot export EXL3; use --mlx-checkpoint DIR for a Qwen4 memory check")
        width = DOORS[args.door].verify_tokens if args.verify_tokens is None else args.verify_tokens
        if width < 1:
            ap.error("--verify-tokens must be positive")
        if args.dflash2 or args.tether:
            draft = (qwen4_tether(prefix_rollback=args.prefix_rollback) if args.tether else
                     qwen4_dflash2(args.dflash2, prefix_rollback=args.prefix_rollback))
            limit = draft.block_draft.block_rows
            if (args.model != draft.id or DOORS[args.door].tp_ranks != 1
                    or "exl3" not in DOORS[args.door].allowed_schemes or not 2 <= width <= limit):
                ap.error(f"block drafting requires {draft.id}, a single EXL3 rank and --verify-tokens 2..{limit}")
            if args.acceptance_json:
                try:
                    draft = replace(draft, block_acceptance=load_acceptance(args.acceptance_json, width))
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    ap.error(f"--acceptance-json: {exc}")
            args.block_model = draft
        elif args.acceptance_json:
            ap.error("--acceptance-json requires a block drafter")
        elif args.prefix_rollback and not (args.memra and width > 1):
            ap.error("--prefix-rollback requires a block drafter or --memra with MTP")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
