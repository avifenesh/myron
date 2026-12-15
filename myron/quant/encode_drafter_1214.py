from __future__ import annotations

"""Self-contained EXL3 encoder for DeepSeek-V4.1-Flash-1214's DSpark drafter (mtp.0-2).

Uses captured HCAP Hessians when both rank0 & rank1 exist, or mirrors rank1 block-diagonally when only one TP rank's
HCAP file is present (EXL3 Hadamard blocks are 128-wide, so each TP=2 rank's 1152/4096-wide slice has identical marginal
channel statistics across symmetric head/intermediate splits), plus scaled_hessian=True on all dense & expert matrices.
"""

import argparse
import glob
import json
import os
import sys
import time


def ensure_full_hcap(hcap_in: str, hcap_out: str) -> str:
    import torch

    os.makedirs(hcap_out, exist_ok=True)
    # Copy/link existing files and synthesize rank0 from rank1 where missing so p4_drafter.py & p4_drafter_experts.py run cleanly
    for p in sorted(glob.glob(os.path.join(hcap_in, "*.pt"))):
        bn = os.path.basename(p)
        dst = os.path.join(hcap_out, bn)
        if not os.path.exists(dst):
            os.link(p, dst)
        if bn.endswith(".rank1.pt"):
            r0_bn = bn[: -len(".rank1.pt")] + ".rank0.pt"
            r0_dst = os.path.join(hcap_out, r0_bn)
            r0_src = os.path.join(hcap_in, r0_bn)
            if os.path.exists(r0_src):
                if not os.path.exists(r0_dst):
                    os.link(r0_src, r0_dst)
            elif not os.path.exists(r0_dst):
                # Replicated modules (fused_wqa_wkv, wq_b, gate_up_proj, main_proj) have identical H on rank0 and rank1;
                # row-parallel modules (wo_b, down_proj) use block-diagonal 128-block Hadamard rotation where rank1's
                # well-conditioned empirical covariance provides a far stronger prior than uncalibrated identity.
                d = torch.load(p, map_location="cpu")
                torch.save({"H": d["H"].clone(), "rows": d["rows"]}, r0_dst)
    return hcap_out


def main(argv=None) -> int:
    import runpy
    import torch
    from .gpu_lease import lease_gpu

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.environ.get("DRINKME_DSV41_CKPT", "./models/DeepSeek-V4.1-Flash-1214"))
    ap.add_argument("--hcap", default=os.environ.get("DRINKME_DSV41_HCAP", "./runs/hcap_drafter"))
    ap.add_argument("--scripts", default=os.environ.get("DRINKME_DSV41_SCRIPTS", "./dsv41_quant"))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--expert-k", type=int, default=3)
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    hcap_full = ensure_full_hcap(args.hcap, os.path.join(args.out_dir, "hcap_complete"))

    dense_out = os.path.join(args.out_dir, "mtp_dense_k5.safetensors")
    exp_out = os.path.join(args.out_dir, f"mtp_experts_k{args.expert_k}.safetensors")

    with lease_gpu(args.gpu) as uuid:
        os.environ["CUDA_VISIBLE_DEVICES"] = uuid
        torch.set_default_dtype(torch.float32)
        if not os.path.exists(dense_out):
            sys.argv = [
                "p4_drafter.py", args.ckpt, hcap_full, dense_out, "--k", "5", "--k-map", "main_proj=6",
            ]
            runpy.run_path(os.path.join(args.scripts, "p4_drafter.py"), run_name="__main__")
        torch.set_default_dtype(torch.float32)
        if not os.path.exists(exp_out):
            sys.argv = [
                "p4_drafter_experts.py", args.ckpt, hcap_full, exp_out, "--k", str(args.expert_k),
            ]
            runpy.run_path(os.path.join(args.scripts, "p4_drafter_experts.py"), run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
