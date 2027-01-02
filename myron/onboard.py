"""One-command multi-architecture preflight and onboarding verifier (`myron onboard`).

Inspects any local checkpoint directory, `config.json`, or live `nn.Module` across:
1. Header-only `ModelTopology`, role-based quantization byte budgets, and `RecursiveQuantSolver` fit.
2. Speculative block drafter (`Tether` and `DFlash2`) target tap selection and compact draft vocab sizing.
3. Training trunk/head split parity, `probe_packed_varlen` leak gate, sub-block layer fusion, and FP32 gradient parity.
4. Single-device layer-streaming teacher-vs-candidate KL verification (`evaluate_streaming_kl`).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

from myron.quant.doors import DOORS
from myron.quant.ledger import exl3_bank_error
from myron.quant.solver import RecursiveQuantSolver
from myron.quant.topology import (
    ROLE_POLICY_PRESETS,
    RoleQuantPolicy,
    inspect_model_topology,
    plan_role_quantization,
    resolve_role_policy,
)


def _atomic_write_json(path: str | Path, payload: dict[str, Any]) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(dir=dest.parent, mode="w", encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(text)
            f.close()
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)


def onboard_model(
    model_or_path: Any,
    *,
    policy: str | RoleQuantPolicy = "balanced-mxfp8",
    door: str = "rtx5090-32g",
    device: str = "cpu",
    run_training_gates: bool = True,
    run_quant_kl: bool = True,
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run Myron onboarding preflight on a checkpoint directory, `config.json`, or live `nn.Module`."""
    if door not in DOORS:
        raise ValueError(f"Unknown door {door!r}; choose from {', '.join(sorted(DOORS))}")

    pol = resolve_role_policy(policy)
    door_spec = DOORS[door]
    topo = inspect_model_topology(model_or_path)
    role_plan = plan_role_quantization(topo, policy=pol, door=door_spec)
    spec = topo.to_model_spec()

    # 1. Solver plan on EXL3-capable doors
    solver_summary: dict[str, Any]
    if "exl3" in door_spec.allowed_schemes:
        bank_err = exl3_bank_error(door_spec, spec)
        res = RecursiveQuantSolver(door=door_spec, model=spec).solve(max_rounds=2)
        if res.recommended is not None:
            rec, led = res.recommended
            solver_summary = {
                "supported": True,
                "feasible": True,
                "recommended_recipe": rec.name,
                "total_resident_gib_per_rank": round(led.total_resident_gib_per_rank, 4),
                "est_kl_proxy": round(led.est_kl_proxy, 6),
                "est_tok_s_with_spec": round(led.est_tok_s_with_spec, 2),
                "pareto_count": len(res.pareto_frontier),
            }
        else:
            solver_summary = {
                "supported": True,
                "feasible": False,
                "reason": bank_err or "exceeds door resident or distortion ceiling",
            }
    else:
        solver_summary = {
            "supported": False,
            "feasible": bool(role_plan["door_fit"]["fits"]),
            "reason": f"door {door} uses non-EXL3 schemes {door_spec.allowed_schemes}; see role_plan.door_fit",
        }

    # 2. Drafter target tap & compact vocabulary plan
    from myron.dflash2.model import D2Config
    from myron.drafter_targets import CompactDraftVocab, TargetTapAdapter
    from myron.tether.model import TetherConfig

    tap_adapter = TargetTapAdapter.from_topology(topo)
    compact_limit = min(98304, max(32, topo.vocab_size // 2))
    compact_vocab = CompactDraftVocab.from_ranks_or_prefix(
        topo.vocab_size,
        limit=compact_limit,
        special_token_ids=tap_adapter.special_token_ids,
    )
    if tap_adapter.selected_kv_taps:
        d2_cfg = D2Config.from_target_topology(tap_adapter)
        tether_cfg = TetherConfig.from_target_topology(tap_adapter)
        d2_layers = d2_cfg.layers
        t_layers = tether_cfg.num_draft_layers
        t_d_draft = tether_cfg.d_draft
    else:
        d2_layers = 0
        t_layers = 0
        t_d_draft = 0
    drafter_plan = {
        "selected_kv_taps": list(tap_adapter.selected_kv_taps),
        "selected_recurrent_taps": list(tap_adapter.selected_recurrent_taps),
        "full_kv_layer_ids": list(tap_adapter.full_kv_layer_ids),
        "recurrent_layer_ids": list(tap_adapter.recurrent_layer_ids),
        "eos_token_id": tap_adapter.eos_token_id,
        "mask_token_id": tap_adapter.mask_token_id,
        "compact_draft_vocab_size": compact_vocab.draft_vocab_size,
        "dflash2_layers": d2_layers,
        "tether_layers": t_layers,
        "tether_d_draft": t_d_draft,
    }

    warnings: list[str] = []

    # 3. Training gates (LoRA wrap, packed_varlen leak probe, sub-block/full fusion & FP32 grad check)
    training_gates: dict[str, Any]
    if not run_training_gates:
        training_gates = {"status": "skipped_by_flag"}
    elif topo.inspection_mode == "config_only":
        training_gates = {"status": "skipped_config_only"}
    else:
        import torch
        from torch import nn

        from myron.backends.torch_cuda.kernels.fused_decoder import (
            fuse_decoder_layers,
            inspect_layer_fusion,
            unfuse_decoder_layers,
        )
        from myron.hf import load_hf_causal_or_vlm_pretrained, wrap_hf_causal_lm
        from myron.recipes.signature_varlen import probe_packed_varlen

        dev = torch.device(device)
        eff_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
        try:
            if isinstance(model_or_path, nn.Module):
                live = copy.deepcopy(model_or_path).to(device=dev, dtype=eff_dtype)
            else:
                live = load_hf_causal_or_vlm_pretrained(Path(model_or_path), local_files_only=True).to(
                    device=dev, dtype=eff_dtype
                )
            wrapped = wrap_hf_causal_lm(
                live,
                lora_r=4,
                lora_alpha=8.0,
                lora_targets="all-linear",
                dtype=eff_dtype,
                device=dev,
                load_tokenizer=False,
            )
            varlen_res = probe_packed_varlen(wrapped.trunk, force=True)
            if not varlen_res.passed:
                warnings.append(f"packed_varlen disabled ({varlen_res.reason}); padded/selective training stays active")

            fusion_pre = inspect_layer_fusion(wrapped.trunk)
            with torch.no_grad():
                for idx, (pname, p) in enumerate(wrapped.model.named_parameters()):
                    if pname.endswith("lora_b"):
                        vec = torch.sin(torch.arange(p.numel(), device=dev, dtype=torch.float32) + float(idx + 1)) * 0.03
                        p.data.copy_(vec.view_as(p).to(p.dtype))

            sample_ids = torch.tensor(
                [[(3 * r + 5 * c + 1) % topo.vocab_size for c in range(5)] for r in range(2)],
                dtype=torch.long,
                device=dev,
            )
            wrapped.model.zero_grad(set_to_none=True)
            ref_h = wrapped.backbone_fn(sample_ids)
            (ref_h.float().square().mean()).backward()
            ref_grads = {
                n: p.grad.detach().float().clone()
                for n, p in wrapped.model.named_parameters()
                if p.requires_grad and p.grad is not None
            }
            finite_unfused = bool(ref_grads) and all(bool(torch.isfinite(g).all().item()) for g in ref_grads.values())

            fused_count = fuse_decoder_layers(wrapped.trunk)
            fwd_max_err = 0.0
            grad_max_err = 0.0
            finite_fused = finite_unfused
            missing_grads: list[str] = []
            if fused_count > 0:
                wrapped.model.zero_grad(set_to_none=True)
                got_h = wrapped.backbone_fn(sample_ids)
                (got_h.float().square().mean()).backward()
                fwd_max_err = float((got_h.float() - ref_h.float()).abs().max().item())
                got_grads = {
                    n: p.grad.detach().float().clone()
                    for n, p in wrapped.model.named_parameters()
                    if p.requires_grad and p.grad is not None
                }
                missing_grads = sorted(set(ref_grads) - set(got_grads))
                finite_fused = (
                    finite_unfused
                    and not missing_grads
                    and bool(got_grads)
                    and all(bool(torch.isfinite(g).all().item()) for g in got_grads.values())
                )
                for n, g_ref in ref_grads.items():
                    if n in got_grads:
                        grad_max_err = max(grad_max_err, float((got_grads[n] - g_ref).abs().max().item()))
                unfuse_decoder_layers(wrapped.trunk)

            fusion_tol = 3e-2 if eff_dtype == torch.bfloat16 else 1e-3
            fusion_parity_ok = finite_fused and fwd_max_err <= fusion_tol and grad_max_err <= fusion_tol

            training_gates = {
                "status": "verified",
                "trainable_params": wrapped.trainable_params,
                "split_parity_max_err": wrapped.split_parity_max_err,
                "logit_softcap": wrapped.logit_softcap,
                "packed_varlen": asdict(varlen_res),
                "fusion": {
                    "total_layers": fusion_pre["total_layers"],
                    "full_fusible": fusion_pre["full_fusible"],
                    "attention_fusible": fusion_pre["attention_fusible"],
                    "fused_layers": fused_count,
                    "forward_max_err": fwd_max_err,
                    "grad_max_err": grad_max_err,
                    "missing_grads": missing_grads,
                    "finite_unfused_grads": finite_unfused,
                    "finite_grads": finite_fused,
                    "parity_passed": fusion_parity_ok,
                },
            }
            del wrapped, live
        except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            training_gates = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
            warnings.append(f"training_gates: {type(exc).__name__}: {exc}")

    # 4. Single-device layer-streaming teacher-vs-quant KL gate
    streaming_kl_gate: dict[str, Any]
    if not run_quant_kl:
        streaming_kl_gate = {"status": "skipped_by_flag"}
    elif topo.inspection_mode == "config_only":
        streaming_kl_gate = {"status": "skipped_config_only"}
    else:
        from myron.quant.stream_eval import evaluate_streaming_kl

        eval_rows = [
            [(7 * r + 11 * c + 2) % topo.vocab_size for c in range(8)]
            for r in range(2)
        ]
        has_f32_weights = any(rec.dtype == "F32" and len(rec.shape) >= 2 for rec in topo.tensors)
        lossless_name = "lossless-fp32" if has_f32_weights else "lossless-bf16"
        pol_list: list[str | RoleQuantPolicy] = [lossless_name]
        if pol.name != lossless_name:
            pol_list.append(pol)
        try:
            kl_rep = evaluate_streaming_kl(
                model_or_path,
                eval_rows,
                policies=pol_list,
                device=device,
                topology=topo,
            )
            lossless_arm = kl_rep["arms"][lossless_name]
            cand_arm = kl_rep["arms"][pol.name]
            streaming_kl_gate = {
                "status": "verified",
                "streaming_mode": kl_rep["streaming_mode"],
                "peak_stage_weight_bytes": kl_rep["peak_stage_weight_bytes"],
                "total_checkpoint_bytes": kl_rep["total_checkpoint_bytes"],
                "lossless_policy": lossless_name,
                "lossless_mean_kl": lossless_arm["mean_kl"],
                "lossless_top1_agreement": lossless_arm["top1_agreement"],
                "policy_name": pol.name,
                "policy_mean_kl": cand_arm["mean_kl"],
                "policy_top1_agreement": cand_arm["top1_agreement"],
                "policy_ppl_ratio": cand_arm["ppl_ratio"],
            }
        except (AttributeError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            streaming_kl_gate = {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
            warnings.append(f"streaming_kl_gate: {type(exc).__name__}: {exc}")

    tr_verified = training_gates.get("status") == "verified"
    kl_verified = streaming_kl_gate.get("status") == "verified"
    fusion_dict = training_gates.get("fusion", {}) if tr_verified else {}
    capabilities = {
        "quant_role_plan": bool(role_plan["door_fit"]["fits"]),
        "quant_solver": bool(solver_summary.get("feasible", False)),
        "streaming_kl": kl_verified and float(streaming_kl_gate.get("lossless_mean_kl", 1.0)) < 1e-4,
        "lora_training": tr_verified and bool(fusion_dict.get("finite_unfused_grads", False)),
        "packed_varlen": tr_verified and bool(training_gates["packed_varlen"]["passed"]),
        "layer_fusion": (
            tr_verified
            and int(fusion_dict.get("fused_layers", 0)) > 0
            and bool(fusion_dict.get("parity_passed", False))
        ),
        "tether_drafter": len(drafter_plan["selected_kv_taps"]) >= 1,
        "dflash2_drafter": len(drafter_plan["selected_kv_taps"]) >= 1,
    }

    hard_failures = (
        (run_training_gates and training_gates.get("status") == "failed")
        or (run_quant_kl and streaming_kl_gate.get("status") == "failed")
        or (kl_verified and not capabilities["streaming_kl"])
        or (tr_verified and not capabilities["lora_training"])
        or (tr_verified and int(fusion_dict.get("fused_layers", 0)) > 0 and not bool(fusion_dict.get("parity_passed", False)))
    )
    receipt = {
        "model_id": topo.model_id,
        "ready": not hard_failures,
        "door": door,
        "policy": pol.name,
        "capabilities": capabilities,
        "warnings": warnings,
        "topology": topo.to_dict(),
        "role_plan": role_plan,
        "solver_plan": solver_summary,
        "drafter_plan": drafter_plan,
        "training_gates": training_gates,
        "streaming_kl_gate": streaming_kl_gate,
    }
    if out_path is not None:
        _atomic_write_json(out_path, receipt)
    return receipt


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="myron onboard",
        description="Run end-to-end topology, quantization, training, and drafter preflight on any model checkpoint",
    )
    ap.add_argument("model", help="Local checkpoint directory, config.json, or .safetensors file")
    ap.add_argument("--door", default="rtx5090-32g", choices=sorted(DOORS.keys()), help="Target hardware door")
    ap.add_argument("--policy", default="balanced-mxfp8", choices=sorted(ROLE_POLICY_PRESETS.keys()),
                    help="Role quantization policy preset")
    ap.add_argument("--device", default="cpu", help="Device for live training and streaming KL probes (default: cpu)")
    ap.add_argument("--no-training-gates", action="store_true",
                    help="Skip live LoRA, packed_varlen, and layer fusion probes (header-only preflight)")
    ap.add_argument("--no-quant-kl", action="store_true",
                    help="Skip layer-streaming teacher-vs-quant KL verification")
    ap.add_argument("-o", "--out", default="", help="Optional JSON receipt output path")
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(list(argv) if argv is not None else None)
    try:
        receipt = onboard_model(
            args.model,
            policy=args.policy,
            door=args.door,
            device=args.device,
            run_training_gates=not args.no_training_gates,
            run_quant_kl=not args.no_quant_kl,
            out_path=args.out or None,
        )
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError) as exc:
        print(f"Onboarding failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(receipt, indent=2))
    return 0 if receipt["ready"] else 1


if __name__ == "__main__":
    sys.exit(main())
