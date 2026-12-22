#!/usr/bin/env python3
"""KL of vLLM teacher probes against a Glimmer MLX quant's exact log-probabilities, on CUDA.

The quant's side is its final hidden states on the panel (tools/quant/glimmer_gate.py hidden ... --out
RUN.safetensors) times its own LM head, dequantized with MLX's exact arithmetic from a
glimmer_affine_export.py checkpoint, then Glimmer's output multiplier and logit softcap. Each teacher
is a top-k npz from tools/quant/glimmer_teacher_probe.py. The numbers are the ones glimmer_gate.py
teacher reports: KL(teacher || quant) over the teacher's top-k (both renormalized there), top-1
agreement, top-k overlap; plus KL between two teachers' top-k when --pair is given.

    python glimmer_teacher_kl.py AFFINE_DIR RUN.safetensors --teacher name=probe.npz ... --out kl.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from myron.quant.vllm_mlx_affine import dequantize  # noqa: E402


def load_head(root):
    index = json.loads((Path(root) / "model.safetensors.index.json").read_text())["weight_map"]
    out = {}
    for part in ("weight", "scales", "biases"):
        name = f"lm_head.{part}"
        with safe_open(str(Path(root) / index[name]), "pt", device="cuda") as fh:
            out[part] = fh.get_tensor(name)
    return dequantize(out["weight"], out["scales"], out["biases"]).float()


def stats(kl, top1, overlap):
    return {"positions": int(kl.size), "kl_topk_mean": float(kl.mean()), "kl_topk_p99": float(np.quantile(kl, 0.99)),
            "top1_agreement_pct": float(100 * top1.mean()), "topk_overlap_pct": float(100 * overlap.mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("affine_dir")
    ap.add_argument("run")
    ap.add_argument("--teacher", action="append", required=True, help="name=probe.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--chunk", type=int, default=1024)
    args = ap.parse_args()
    cfg = json.loads((Path(args.affine_dir) / "config.json").read_text())["text_config"]
    mult, cap = float(cfg["output_multiplier"]), float(cfg["final_logit_softcapping"])
    head = load_head(args.affine_dir)
    with safe_open(args.run, "pt", device="cpu") as fh:
        hidden = fh.get_tensor("hidden")
        ids = fh.get_tensor("ids").numpy()
    teachers = {}
    for spec in args.teacher:
        name, path = spec.split("=", 1)
        t = dict(np.load(path))
        if not np.array_equal(t["ids"], ids):
            # A probe with more windows per domain holds the run's windows too: keep the matching rows.
            rows = {r.tobytes(): i for i, r in enumerate(t["ids"])}
            pick = [rows.get(r.tobytes()) for r in ids]
            if None in pick:
                raise SystemExit(f"{name}: the probe scored different tokens than the run")
            t = {k: v[pick] for k, v in t.items()}
        teachers[name] = t
    domains = next(iter(teachers.values()))["domains"]
    acc = {n: ([], [], []) for n in teachers}
    for w in range(ids.shape[0]):
        for lo in range(0, ids.shape[1] - 1, args.chunk):
            hi = min(ids.shape[1] - 1, lo + args.chunk)
            h = hidden[w, lo:hi].to("cuda", torch.float32)
            z = (h @ head.T) * mult
            z = torch.tanh(z / cap) * cap
            q = torch.log_softmax(z, dim=-1)
            for n, t in teachers.items():
                tid = torch.from_numpy(t["top_ids"][w, lo:hi]).to("cuda", torch.int64)
                k = tid.shape[-1]
                q_at = torch.gather(q, -1, tid).double()
                qn = q_at - torch.logsumexp(q_at, -1, keepdim=True)
                p = torch.from_numpy(t["top_lp"][w, lo:hi]).to("cuda", torch.float64)
                pn = torch.softmax(p, -1)
                kl = (pn * (torch.log(pn + 1e-30) - qn)).sum(-1)
                mine = torch.topk(q, k, dim=-1).indices
                top1 = q.argmax(-1) == tid[:, 0]
                overlap = (mine.unsqueeze(-1) == tid.unsqueeze(-2)).any(-1).float().mean(-1)
                for lst, v in zip(acc[n], (kl, top1, overlap)):
                    lst.append(v.cpu().numpy())
    report = {"run": args.run, "head": args.affine_dir, "teachers": {}}
    for n, (kl, top1, overlap) in acc.items():
        kl, top1, overlap = (np.concatenate(x) for x in (kl, top1, overlap))
        per_w = np.repeat(np.arange(ids.shape[0]), ids.shape[1] - 1)
        report["teachers"][n] = {"all": stats(kl, top1, overlap), "domains": {
            d: stats(kl[np.isin(per_w, np.where(domains == d)[0])], top1[np.isin(per_w, np.where(domains == d)[0])],
                     overlap[np.isin(per_w, np.where(domains == d)[0])]) for d in dict.fromkeys(domains.tolist())}}
    names = list(teachers)
    if len(names) >= 2:
        a, b = teachers[names[0]], teachers[names[1]]
        same_top1 = (a["top_ids"][..., 0] == b["top_ids"][..., 0]).mean()
        report["pair"] = {"a": names[0], "b": names[1], "top1_agreement_pct": float(100 * same_top1)}
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({n: r["all"] for n, r in report["teachers"].items()} | {"pair": report.get("pair")}))


if __name__ == "__main__":
    main()
