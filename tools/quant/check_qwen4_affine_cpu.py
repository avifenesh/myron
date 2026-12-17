"""Independent CPU decode at real routed tokens, plus matched-rate reference encoders."""

import argparse
import hashlib
import json
from pathlib import Path
import platform

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while buf := f.read(2**20):
            h.update(buf)
    return h.hexdigest()


def decode(packed, group, expert):
    out = []
    size = 0
    for name in ("gate_proj", "up_proj", "down_proj"):
        codes, scales, biases = (packed[f"{name}.{part}"][expert] for part in ("weight", "scales", "biases"))
        if codes.dtype != torch.uint32 or scales.dtype != torch.bfloat16 or biases.dtype != scales.dtype:
            raise ValueError("wrong packed dtypes")
        size += codes.nbytes + scales.nbytes + biases.nbytes
        # The MLX stream packs four codes per word, least significant byte first.
        q = ((codes.to(torch.int64)[..., None] >> torch.arange(0, 32, 8)) & 255).float()
        y = q.reshape(-1, group) * scales.float().reshape(-1, 1) + biases.float().reshape(-1, 1)
        out.append(y.bfloat16().float().reshape(codes.shape[0], -1))
    return out, size


def signed32(w):
    # Signed absmax, symmetric -127..127, FP16 scales rounded before assignment.
    x = w.view(-1, 32)
    s = (x.abs().amax(1, keepdim=True) / 127).half()
    q = (x / s.float().clamp_min(1e-20)).round().clamp(-127, 127).to(torch.int8)
    return (q.float() * s.float()).bfloat16().float().view_as(w), q.nbytes + s.nbytes


def lut32(w, levels):
    # Shared companding table per matrix plus one half scale per 32 codes.
    x = w.view(-1, 32)
    s = x.abs().amax(1, keepdim=True).half()
    grid = levels.float()
    cuts = (grid[1:] + grid[:-1]) * 0.5
    q = torch.searchsorted(cuts, x / s.float().clamp_min(1e-20)).byte()
    y = grid[q.long()] * s.float()
    return y.bfloat16().float().view_as(w), q.nbytes + s.nbytes + levels.nbytes


def fit_levels(calibration):
    # Separate calibration experts. Start with a smooth odd cubic, then
    # alternate assignment and weighted centroid updates on the stored grid.
    axis = torch.linspace(-1, 1, 256)
    levels = (0.6 * axis + 0.4 * axis**3).half()
    x = torch.cat([m[::8].reshape(-1, 32) for m in calibration])
    s = x.abs().amax(1, keepdim=True).half().float().clamp_min(1e-20)
    values = (x / s).flatten()
    weights = s.square().expand_as(x).flatten()
    for _ in range(12):
        v = levels.float()
        q = torch.searchsorted((v[1:] + v[:-1]) * 0.5, values)
        total = torch.bincount(q, weights=weights, minlength=256)
        weighted = torch.bincount(q, weights=weights * values, minlength=256)
        levels = torch.where(total > 0, weighted / total.clamp_min(1e-30), v).half()
    if not torch.all(levels[1:] > levels[:-1]):
        raise ValueError("collapsed codebook")
    return levels


def swiglu(x, weights):
    gate, up, down = weights
    return F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)


def energy(x):
    return x.double().square().sum().item()


def original(f, layer, e):
    prefix = f"model.language_model.layers.{layer}.mlp.experts."
    gu = f.get_slice(prefix + "gate_up_proj")[e].float()
    return [*gu.chunk(2, dim=0), f.get_slice(prefix + "down_proj")[e].float()]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shard", type=Path)
    p.add_argument("routes", type=Path)
    p.add_argument("packs", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(3)
    mac = json.loads((args.packs / "results.json").read_bytes())
    if sha(args.shard) != mac["shard_sha256"]:
        raise ValueError("source mismatch")
    data = {}
    for info in mac["routes"]["windows"]:
        split = info["split"]
        capture = args.routes / (split + ".safetensors")
        if sha(capture) != info["capture_sha256"]:
            raise ValueError("capture mismatch")
        data[split] = load_file(capture)
    result = dict(torch=str(torch.__version__), arch=platform.machine(), device="cpu",
                  packed_manifest_sha256=sha(args.packs / "results.json"), layers={})
    with safe_open(args.shard, framework="pt") as f:
        for layer, meta in mac["layers"].items():
            key = f"l{layer}."
            counts = data["train"][key + "idx"].long().flatten().bincount(minlength=256)
            selected = counts.argsort(descending=True, stable=True)[:4].tolist()
            if selected != meta["cpu_experts"]:
                raise ValueError("expert selection mismatch")
            calibrate = [e for e in range(8) if e not in selected][:4]
            lut = [fit_levels(ws) for ws in zip(*(original(f, layer, e) for e in calibrate))]
            packs = {}
            for name in ("stock64", "assign64", "grid64", "stock128", "grid128"):
                path = args.packs / f"l{layer}-{name}.safetensors"
                if sha(path) != meta["arms"][name]["sample_sha256"]:
                    raise ValueError("packed sample mismatch")
                packs[name] = load_file(path)
            for name, v in packs["stock64"].items():
                if name.endswith((".scales", ".biases")) and not torch.equal(v, packs["assign64"][name]):
                    raise ValueError("reassignment changed stored metadata")
            rows = []
            for j, e in enumerate(selected):
                target = original(f, layer, e)
                cases = {name: decode(pack, 128 if name.endswith("128") else 64, j)
                         for name, pack in packs.items()}
                for name, func in (("signed32", lambda w, i: signed32(w)), ("lut32", lambda w, i: lut32(w, lut[i]))):
                    decoded, sizes = zip(*(func(w, i) for i, w in enumerate(target)))
                    cases[name] = (decoded, sum(sizes))
                evidence = dict(expert=e, weight_energy=sum(energy(w) for w in target), arms={})
                for name, (decoded, size) in cases.items():
                    error = sum(energy(x - y) for x, y in zip(decoded, target))
                    evidence["arms"][name] = dict(sse=error, bytes=size, bpw=8 * size / sum(x.numel() for x in target))
                for name in ("assign64", "grid64", "grid128"):
                    ref = cases["stock128" if name.endswith("128") else "stock64"][0]
                    group = 128 if name.endswith("128") else 64
                    violations = 0
                    for w, base, trial in zip(target, ref, cases[name][0]):
                        diff = (w - trial).double().square() - (w - base).double().square()
                        violations += int((diff.reshape(-1, group).sum(1) > 0).sum())
                    evidence["arms"][name]["worse_groups"] = violations
                for split in ("validation", "test"):
                    row = data[split]
                    locs = torch.where(row[key + "idx"].long() == e)
                    x = row[key + "x"][locs[:2]].float()
                    w = row[key + "w"][locs].float()[:, None]
                    y = swiglu(x, target)
                    evidence[split] = dict(routes=len(x), energy=energy(w * y))
                    for name, (decoded, _) in cases.items():
                        evidence["arms"][name][split] = energy(w * (swiglu(x, decoded) - y))
                rows.append(evidence)
            result["layers"][layer] = dict(calibration=calibrate, experts=rows)
            print("layer", layer, "train-selected ids", selected, "test assignments", sum(r["test"]["routes"] for r in rows))
            for name in cases:
                print(name, rows[0]["arms"][name]["bpw"],
                      sum(r["arms"][name]["sse"] for r in rows)/sum(r["weight_energy"] for r in rows),
                      sum(r["arms"][name]["test"] for r in rows)/sum(r["test"]["energy"] for r in rows),
                      "worse groups", sum(r["arms"][name].get("worse_groups", 0) for r in rows))
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
