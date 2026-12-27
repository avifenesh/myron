"""CLI runner for single-pass multi-arm Mistral 5 Flash v2 quantization ablation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .flash import EXPERTS
from .flash_eval_large import AblationArm, evaluate_arms
from .flash_pack import _layer_name
from .flash_v2 import PRESETS, DensePolicy

_MOE_LAYERS = [
    5, 7, 9, 12, 14, 16, 19, 21, 23, 26, 28, 30, 33, 35, 37, 40,
    42, 44, 47, 49, 51, 53, 56, 58, 60, 63, 65, 67, 70, 72, 74, 77,
    79, 81, 84, 86,
]


def widths_from_curves(curves_dir: Path, max_eps: float) -> dict[str, list[int]]:
    """Select minimum TP2-aligned width per expert with discarded energy <= max_eps."""
    plan: dict[str, list[int]] = {}
    for layer in _MOE_LAYERS:
        prof = load_file(curves_dir / _layer_name(layer))
        loss = prof["loss"]
        size = prof["size"]
        cost = size.masked_fill(loss > max_eps, torch.iinfo(torch.int64).max)
        idx = cost.argmin(-1)
        plan[str(layer)] = ((idx + 1) * 256).tolist()
    return plan


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("native", type=Path)
    p.add_argument("curves_dir", type=Path)
    p.add_argument("dataset_jsonl", type=Path)
    p.add_argument("receipt", type=Path)
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--skip-verify", action="store_true")
    args = p.parse_args()

    w_eps0 = widths_from_curves(args.curves_dir, 0.0)
    w_eps1e5 = widths_from_curves(args.curves_dir, 1e-5)
    w_eps1e4 = widths_from_curves(args.curves_dir, 1e-4)

    arms = [
        AblationArm("eps0_lossless_dense", PRESETS["lossless-bf12"], w_eps0),
        AblationArm("eps0_gdp_mxfp8", PRESETS["gdp-mxfp8"], w_eps0),
        AblationArm("eps0_balanced_mxfp8", PRESETS["balanced-mxfp8"], w_eps0),
        AblationArm("eps0_full_trunk_mxfp8", PRESETS["full-trunk-mxfp8"], w_eps0),
        AblationArm("eps1e5_balanced_mxfp8", PRESETS["balanced-mxfp8"], w_eps1e5),
        AblationArm("eps1e4_full_trunk_mxfp8", PRESETS["full-trunk-mxfp8"], w_eps1e4),
    ]

    report = evaluate_arms(
        args.native,
        args.dataset_jsonl,
        arms,
        args.receipt,
        use_fp8_kv=True,
        max_rows=args.max_rows,
        skip_verify=args.skip_verify,
        extra_lm_head_mxfp8_from="eps0_full_trunk_mxfp8",
    )
    print("\n=== MULTI-ARM ABLATION SUMMARY ===")
    for name, data in report["arms"].items():
        ov = data["overall"]
        print(
            f"{name:26s} | KL={ov['mean_kl']:.6f} (med={ov['median_row_kl']:.6f}) "
            f"| Top1={ov['top1']*100:.2f}% | Top5={ov['top5']*100:.2f}% "
            f"| PPL {ov['native_ppl']:.4f}->{ov['cand_ppl']:.4f} ({ov['delta_ppl_pct']:+.3f}%)"
        )


if __name__ == "__main__":
    main()
