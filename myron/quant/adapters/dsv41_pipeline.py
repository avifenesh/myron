from __future__ import annotations

"""Multi-GPU orchestration driver for DeepSeek-V4.1-Flash-1214 -> 2x DGX Spark (1M context)."""

import argparse
import os
import sys

from .dsv41 import inspect_dsv41_checkpoint


def verify_complete(ckpt_dir: str) -> dict:
    info = inspect_dsv41_checkpoint(ckpt_dir)
    if info["present_shards"] != info["total_shards"]:
        raise RuntimeError(
            f"Checkpoint incomplete: {info['present_shards']}/{info['total_shards']} shards present in {ckpt_dir}"
        )
    return info


def write_4gpu_pass1_launcher(
    ckpt_dir: str,
    cal_file: str,
    plan_file: str,
    out_dir: str,
    quant_scripts_dir: str = "",
    python_bin: str = sys.executable,
) -> str:
    os.makedirs(out_dir, exist_ok=True)
    script_path = os.path.join(out_dir, "run_4gpu_pass1.sh")
    content = f"""#!/usr/bin/env bash
set -euo pipefail
CKPT="{ckpt_dir}"
CAL="{cal_file}"
PLAN="{plan_file}"
OUT="{out_dir}/pass1"
SCRIPTS="${{DRINKME_DSV41_SCRIPTS:-{quant_scripts_dir}}}"
PY="{python_bin}"
mkdir -p "$OUT" "{out_dir}/logs"

for gpu in 0 1 2 3; do
  layers=$(python3 -c "print(','.join(str(l) for l in range($gpu, 40, 4)))")
  echo "Launching GPU $gpu on layers: $layers"
  nohup env CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu" \
    "$PY" "$SCRIPTS/p4_pass1.py" "$CKPT" "$CAL" "$PLAN" "$OUT" --layers "$layers" \
    > "{out_dir}/logs/pass1_gpu${{gpu}}.log" 2>&1 &
done
echo "4-GPU Pass-1 launched; monitor {out_dir}/logs/pass1_gpu*.log"
"""
    with open(script_path, "w") as f:
        f.write(content)
    os.chmod(script_path, 0o755)
    return script_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="drinkme 4-GPU pipeline generator for DeepSeek-V4.1-Flash-1214")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--cal", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", default="./runs/dsv41_1214_spark1m")
    ap.add_argument("--scripts", default=os.environ.get("DRINKME_DSV41_SCRIPTS", "./dsv41_quant"))
    args = ap.parse_args(argv)

    info = inspect_dsv41_checkpoint(args.ckpt)
    print(f"Checkpoint status: {info['present_shards']}/{info['total_shards']} shards, {len(info['decision_tokens'])} RTAQ decision tokens")
    launcher = write_4gpu_pass1_launcher(args.ckpt, args.cal, args.plan, args.out, quant_scripts_dir=args.scripts)
    print(f"Generated 4-GPU interleaved Pass-1 launcher: {launcher}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
