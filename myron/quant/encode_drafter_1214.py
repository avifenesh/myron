from __future__ import annotations

"""Self-contained EXL3 encoder for DeepSeek-V4.1-Flash-1214's DSpark drafter (mtp.0-2).

Uses captured HCAP Hessians when both rank0 & rank1 exist, or mirrors the captured rank block-diagonally when only one TP
rank's HCAP file is present (EXL3 Hadamard blocks are 128-wide, so each TP=2 rank's 1152/4096-wide slice has identical
marginal channel statistics across symmetric head/intermediate splits), plus scaled_hessian=True on all dense & expert
matrices. Encoded parts are tied to the captures and the checkpoint they came from: a rerun keeps them only while --hcap
holds the same files and --ckpt the same weights.
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Dict

from .artifacts import sha
from .pass0_1214 import checkpoint_digest


def _captures(hcap_in: str) -> Dict[str, Path]:
    files = {p.name: p for p in sorted(Path(hcap_in).glob("*.pt"))}
    if not files:
        raise FileNotFoundError(f"No Hessian captures (*.pt) in {hcap_in!r}")
    return files


def ensure_full_hcap(hcap_in: str, hcap_out: str) -> str:
    """Rebuild `hcap_out` from the captures now in `hcap_in`, with both TP ranks present for every module.

    A rank without a capture gets a copy of the other rank's Hessian. Those files are printed and listed in
    `mirrored.json`. Nothing in `hcap_out` survives from an earlier call."""
    import torch

    captures = _captures(hcap_in)
    out = Path(hcap_out)
    out.mkdir(parents=True, exist_ok=True)
    if out.samefile(hcap_in):
        raise ValueError(f"Cannot rebuild the capture directory {hcap_in!r} from itself")
    for old in out.glob("*.pt"):
        old.unlink()

    mirrored = {}
    for name, src in captures.items():
        try:
            os.link(src.resolve(), out / name)
        except OSError:  # another filesystem, or hard links are not allowed here
            shutil.copy2(src, out / name)
        for rank, other in ((".rank0.pt", ".rank1.pt"), (".rank1.pt", ".rank0.pt")):
            if name.endswith(rank) and (twin := name.removesuffix(rank) + other) not in captures:
                # Replicated modules (fused_wqa_wkv, wq_b, gate_up_proj, main_proj) have identical H on both ranks;
                # row-parallel modules (wo_b, down_proj) use block-diagonal 128-block Hadamard rotation where the other
                # rank's well-conditioned empirical covariance is a far stronger prior than uncalibrated identity.
                d = torch.load(src, map_location="cpu")
                torch.save({"H": d["H"].clone(), "rows": d["rows"]}, out / twin)
                mirrored[twin] = name
    (out / "mirrored.json").write_text(json.dumps(mirrored, indent=2) + "\n")
    if mirrored:
        print(f"[encode_drafter_1214] No capture for {', '.join(mirrored)}: using the other rank's Hessian", flush=True)
    return hcap_out


def _bind_inputs(out_dir: str, hcap_in: str, ckpt_dir: str) -> None:
    """Refuse an output directory whose finished parts were not encoded from exactly these captures and this checkpoint."""
    inputs = {name: sha(path) for name, path in _captures(hcap_in).items()}
    inputs["checkpoint"] = checkpoint_digest(ckpt_dir)
    record = Path(out_dir, "hcap_sha256.json")
    saved = json.loads(record.read_text()) if record.exists() else {}
    changed = {name for name in {*saved, *inputs} if saved.get(name) != inputs.get(name)}
    if not changed:
        return
    if finished := sorted(Path(out_dir).glob("mtp_*.safetensors")):
        if changed == {"checkpoint"} and "checkpoint" not in saved:
            print(f"[encode_drafter_1214] WARNING: {record} does not name the checkpoint (older versions left it out). "
                  "The finished parts are used", flush=True)
            return
        source = f"the checkpoint {ckpt_dir}" if changed == {"checkpoint"} else f"the captures now in {hcap_in}"
        raise ValueError(f"{finished[0]} was not encoded from {source}, or has no record of that. Choose a fresh --out-dir")
    tmp = record.with_suffix(".tmp")
    tmp.write_text(json.dumps(inputs, indent=2) + "\n")
    tmp.replace(record)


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
    _bind_inputs(args.out_dir, args.hcap, args.ckpt)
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
