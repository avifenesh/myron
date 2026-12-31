"""Repeatable expert ablation. Inputs are synthetic; no language-quality claims."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import subprocess
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from .flash import (
    LATENT,
    MODEL,
    PARTS,
    REVISION,
    UNIFORM,
    WIDTH,
    allocate,
    compact,
    curve,
    decode,
    encode_expert,
    energy,
    load_expert,
    project,
    select,
    split,
    widths,
)


def _driver_version() -> str | None:
    try:
        version = Path("/proc/driver/nvidia/version").read_text().strip()
        if version:
            return version.splitlines()[0]
    except (OSError, UnicodeError):
        pass
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        return next((line.strip() for line in result.stdout.splitlines() if line.strip()), None)
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return None


def environment():
    try:
        gpu = torch.cuda.get_device_name()
    except (AssertionError, OSError, RuntimeError):
        gpu = None
    return {
        "gpu": gpu, "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "arch": platform.machine(), "python": platform.python_version(), "driver": _driver_version(),
    }


def _error(actual, ref):
    return float((actual - ref).float().norm() / ref.float().norm().clamp_min(1e-30))


def ablate(bank, layer, x, tolerance, matched=None):
    scores = energy(bank)
    count = int(widths(scores, tolerance))
    choices = {"published_width": UNIFORM.get(layer, WIDTH), "adaptive": count}
    if matched is not None:
        choices["matched_budget"] = matched
    ref = project(x, bank)
    ref_bf = project(x.bfloat16(), bank)
    results = {}
    for arm, width in choices.items():
        ids = select(scores, width)
        dropped = scores.clone()
        dropped[ids] = 0
        candidate = compact(bank, ids) if width != WIDTH else bank
        stored = encode_expert(candidate)
        restored = load_expert(stored)
        if (not torch.equal(decode(*restored[:2]), decode(*bank[:2])[ids])
                or not torch.equal(decode(*restored[2:]), decode(*bank[2:])[:, ids])):
            raise RuntimeError("MXFP4 changed on a retained channel")
        out = project(x, restored)
        err = _error(out, ref)
        bf_err = _error(project(x.bfloat16(), restored), ref_bf)
        if arm == "adaptive":
            tp_err = _error(sum(project(x, split(restored, r)) for r in (0, 1)), out)
            if not (err < 1e-4 and bf_err < 0.005 and tp_err < 1e-5):
                raise RuntimeError(f"expert {layer}: {err=}, {bf_err=}, {tp_err=}")
        results[arm] = {
            "width": width, "discarded_energy": float(dropped.sum() / scores.sum()),
            "relative_l2": err, "bf16_relative_l2": bf_err,
            "payload_bytes": sum(v.nbytes for v in stored.values()),
        }
        extra = sum(v.nbytes for k, v in stored.items() if k.startswith("w2.") and k != "w2.weight")
        results[arm]["tp2_bytes"] = results[arm]["payload_bytes"] + (extra if width < WIDTH else 0)
        if arm == "adaptive":
            results[arm]["tp2_relative_l2"] = tp_err
    return results


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("samples", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tolerance", type=float, default=1e-12)
    args = ap.parse_args()
    torch.set_float32_matmul_precision("highest")
    g = torch.Generator(device="cuda").manual_seed(1220)
    x = torch.randn((128, LATENT), generator=g, device="cuda")
    x[64:] *= 4
    t = time.monotonic()
    rows, cases = [], []
    for path in sorted(args.samples):
        data = load_file(path, device="cuda:0")
        key = next(iter(data))
        match = re.fullmatch(r"layers\.(\d+)\.experts\.(\d+)\.w[12]\.weight(?:_scale)?", key)
        if not match or len(data) != 4:
            raise ValueError("expected a single native expert")
        layer, expert = map(int, match.groups())
        bank = tuple(data[f"layers.{layer}.experts.{expert}.{p}"] for p in PARTS)
        cases.append((layer, expert, hashlib.sha256(path.read_bytes()).hexdigest(), bank))
    rates, costs = [torch.stack(t).cpu() for t in zip(*(curve(bank) for _, _, _, bank in cases))]
    baseline = [ablate(bank, layer, x, args.tolerance) for layer, _, _, bank in cases]
    budget = sum(r["published_width"]["tp2_bytes"] for r in baseline)
    matched, _ = allocate(rates, costs, budget, max_loss=1.)
    for (layer, expert, digest, bank), width in zip(cases, matched.tolist(), strict=True):
        rows.append(dict(layer=layer, expert=expert, sha256=digest,
                         **ablate(bank, layer, x, args.tolerance, width)))
    if sum(r["matched_budget"]["tp2_bytes"] for r in rows) > budget:
        raise ValueError("matched comparator exceeds baseline")
    torch.cuda.synchronize()
    receipt = dict(**environment(), model=MODEL, revision=REVISION, seed=1220, tolerance=args.tolerance,
                   workload="128 Gaussian latent rows per expert, 64 at std 1 and 64 at std 4; no routing",
                   comparator="TTGAI widths only; original w2 scales for every arm; no trunk",
                   elapsed_seconds=time.monotonic() - t, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                   rows=rows)
    args.out.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k != "rows"}))
    for arm in ("published_width", "adaptive", "matched_budget"):
        print(arm, len(rows), sum(r[arm]["tp2_bytes"] for r in rows),
              max(r[arm]["relative_l2"] for r in rows), max(r[arm]["bf16_relative_l2"] for r in rows))


if __name__ == "__main__":
    main()
