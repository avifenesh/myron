"""CLI runner for single-pass multi-arm Mistral 5 Flash v2 quantization ablation."""
from __future__ import annotations

import argparse
from pathlib import Path

from .artifacts import sha
from .flash import REVISION
from .flash_eval_large import AblationArm, evaluate_arms
from .flash_pack import SOURCE, _layer_name
from .flash_v2 import PRESETS, _read_curve, plan_widths

_MOE_LAYERS = [
    5, 7, 9, 12, 14, 16, 19, 21, 23, 26, 28, 30, 33, 35, 37, 40,
    42, 44, 47, 49, 51, 53, 56, 58, 60, 63, 65, 67, 70, 72, 74, 77,
    79, 81, 84, 86,
]


def _plans(curves_dir: Path, caps: tuple[float, ...]):
    identity = {
        "revision": REVISION, "source_sha256": sha(SOURCE),
        "codec": sha(Path(__file__).with_name("flash.py")),
    }
    plans: dict[float, dict[str, list[int]]] = {cap: {} for cap in caps}
    digests = {}
    for layer in _MOE_LAYERS:
        profile, digests[str(layer)] = _read_curve(curves_dir / _layer_name(layer), identity)
        for cap in caps:
            widths, _ = plan_widths(profile["loss"], profile["size"], cap, None)
            plans[cap][str(layer)] = widths.tolist()
    return plans, digests


def widths_from_curves(curves_dir: Path, max_eps: float) -> dict[str, list[int]]:
    """Select the cheapest aligned width at the specified loss cap."""
    plans, _ = _plans(curves_dir, (max_eps,))
    return plans[max_eps]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("native", type=Path)
    p.add_argument("curves_dir", type=Path)
    p.add_argument("dataset_jsonl", type=Path)
    p.add_argument("receipt", type=Path)
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--skip-verify", action="store_true")
    args = p.parse_args()

    plans, digests = _plans(args.curves_dir, (0.0, 1e-5, 1e-4))

    def arm(name, preset, cap):
        return AblationArm(name, PRESETS[preset], plans[cap], cap, digests)

    arms = [
        arm("eps0_lossless_dense", "lossless-bf12", 0.0),
        arm("eps0_gdp_mxfp8", "gdp-mxfp8", 0.0),
        arm("eps0_balanced_mxfp8", "balanced-mxfp8", 0.0),
        arm("eps0_full_trunk_mxfp8", "full-trunk-mxfp8", 0.0),
        arm("eps1e5_balanced_mxfp8", "balanced-mxfp8", 1e-5),
        arm("eps1e4_full_trunk_mxfp8", "full-trunk-mxfp8", 1e-4),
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
