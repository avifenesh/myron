"""Which of Glimmer's internal states carry the next tokens: linear (ridge) probes through the target's head.

For every anchor a (the last committed position) and every source of target state at a, a ridge map
from the source to the target's final hidden at a+k-1 (the hidden whose head output is next-k) is
fitted in closed form; the map's prediction goes through the target's frozen head and is scored top-1
against the target's greedy token at a+k (next-1 is the target's own next token, so the final hidden
scores ~1 there by construction). With --bonus, the normalized embedding of
the observed token at a+1 joins the input (the drafter always knows it), which is the setting a drafter
faces for next-2 .. next-4.

Sources (records written with --glimmer-native):
  final     the target's final hidden (after the last norm)
  h47       the residual stream after layer 47 (input of the last block)
  sw_v4     V of the sliding layers 48-50 at positions a-3 .. a (3 layers x 4 positions x 256)
  sw_kv1    K (RoPE'd) and V of layers 48-50 at a
  nope51    K and V of the global NoPE layer 51 at a
  nope_all  K and V of all 13 NoPE layers at a (the baseline Tether's cache)

    python -m myron.tether.glimmer_probe --spool SPOOL --val SPOOL/val --records 40 --out probe.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from myron.tether import stream as st
from myron.tether.glimmer_native import embed_norm, record_rows

SOURCES = ("final", "h47", "sw_v4", "sw_kv1", "nope51", "nope_all")


@torch.no_grad()
def features(t, meta, device, block: int, per_row: int, gen: torch.Generator, head: torch.Tensor, emb: torch.Tensor):
    rows = record_rows(t, meta, device, block)
    kv = st.wire_to_bf16(t, "kv", device)  # [13, 2, Nk, H, D]
    kv_off = np.concatenate([[0], np.cumsum(t["kv_cnt"].numpy().astype(np.int64))])
    out = {s: [] for s in SOURCES}
    out["labels"], out["bonus"], out["ok"], out["htgt"] = [], [], [], []
    for b, row in enumerate(rows):
        m = row.anchors.shape[0]
        sel = torch.arange(m, device=device)
        if per_row and m > per_row:
            sel = torch.randperm(m, generator=gen)[:per_row].sort().values.to(device)
        a = row.anchors[sel]
        L = row.tokens.shape[0]
        idx = torch.searchsorted(row.q_pos, a)
        out["h47"].append(row.h47_rows[idx])
        out["final"].append(row.final_h[sel, 0])
        sw = []
        for j in range(4):
            pj = (a - j).clamp_min(0)
            ii = torch.searchsorted(row.sw_pos, pj).clamp(max=row.sw_pos.numel() - 1)
            for li in range(3):
                sw.append(row.sw_v[li][ii].reshape(len(a), -1))
        out["sw_v4"].append(torch.cat(sw, -1))
        ii = torch.searchsorted(row.sw_pos, a)
        out["sw_kv1"].append(torch.cat([torch.cat((row.sw_k[li][ii], row.sw_v[li][ii]), -1).reshape(len(a), -1) for li in range(3)], -1))
        out["nope51"].append(torch.cat((row.g_k[a], row.g_v[a]), -1).reshape(len(a), -1))
        kp = t["kv_pos"][kv_off[b] : kv_off[b + 1]].to(device=device, dtype=torch.long)
        ki = torch.searchsorted(kp, a) + int(kv_off[b])
        out["nope_all"].append(torch.cat((kv[:, 0, ki], kv[:, 1, ki]), -1).permute(1, 0, 2, 3).reshape(len(a), -1))
        hd = head.device
        lab = torch.stack([F.linear(row.final_h[sel, j].to(hd), head).argmax(-1).to(device) for j in range(4)], 1)
        out["labels"].append(lab)
        out["htgt"].append(row.final_h[sel, :4])
        out["bonus"].append(embed_norm(emb, row.tokens[(a + 1).clamp(max=L - 1)].to(emb.device), 1e-5).to(device))
        out["ok"].append(row.valid[sel, 0] & (a + 4 < L))
    return {k: torch.cat(v) for k, v in out.items()}


def collect(files, device, block, per_row, head, emb, seed):
    gen = torch.Generator().manual_seed(seed)
    acc = None
    for f in files:
        meta, t = st.decode_record(Path(f).read_bytes())
        fe = features(t, meta, device, block, per_row, gen, head, emb)
        fe = {k: (v.cpu() if v.dtype != torch.bfloat16 else v.to(torch.float16).cpu()) for k, v in fe.items()}
        if acc is None:
            acc = {k: [v] for k, v in fe.items()}
        else:
            for k, v in fe.items():
                acc[k].append(v)
    return {k: torch.cat(v) for k, v in acc.items()}


def ridge_probe(xtr, htr, xva, yva, head, device, lams=(1e-3, 1e-2, 1e-1)) -> tuple[list[float], float]:
    """Closed-form ridge map from the source to the target's final hidden that produces next-k
    (k = 1..4), scored by the target's frozen head (top-1 against the target's greedy token).
    The ridge strength is picked on a held-out tenth of the training anchors."""
    x = xtr.float()
    mu, sd = x.mean(0), x.std(0).clamp_min(1e-3)
    x = (x - mu) / sd
    n = x.shape[0]
    cut = n - n // 10
    xa, xb = x[:cut], x[cut:]
    xva_n = (xva.float() - mu) / sd
    gram = xa.T @ xa
    scale = float(gram.diagonal().mean())
    eye = torch.eye(gram.shape[0])
    accs, best_lam = [], None
    for k in range(4):
        ya_raw = htr[:cut, k].float()
        ym = ya_raw.mean(0)
        ya = ya_raw - ym
        best = (-1.0, None)
        for lam in lams:
            w = torch.linalg.solve(gram + lam * scale * eye, xa.T @ ya)
            with torch.no_grad():
                pb = F.linear((xb @ w + ym).to(device, torch.bfloat16), head).argmax(-1).cpu()
                tb = F.linear(htr[cut:, k].to(device, torch.bfloat16), head).argmax(-1).cpu()
                acc_b = float((pb == tb).float().mean())
            if acc_b > best[0]:
                best = (acc_b, (w, ym))
                best_lam = lam
        w, ym = best[1]
        hit = 0
        for s in range(0, xva_n.shape[0], 2048):
            pred = F.linear((xva_n[s : s + 2048] @ w + ym).to(device, torch.bfloat16), head).argmax(-1).cpu()
            hit += int((pred == yva[s : s + 2048, k]).sum())
        accs.append(hit / max(1, xva_n.shape[0]))
    return accs, best_lam


def train_probe(xtr, ytr, xva, yva, head, device, steps: int, bs: int, lr: float) -> list[float]:
    """Four linear maps (one per next-k) into the hidden space, scored by the frozen head."""
    d = xtr.shape[1]
    hid = head.shape[1]
    mu = xtr.float().mean(0).to(device)
    sd = xtr.float().std(0).clamp_min(1e-3).to(device)
    n = xtr.shape[0]
    accs = []
    for k in range(4):  # one map at a time keeps the probe small next to a training job
        w = torch.zeros(d, hid, device=device, requires_grad=True)
        opt = torch.optim.Adam([w], lr=lr)
        g = torch.Generator().manual_seed(k)
        for step in range(steps):
            idx = torch.randint(0, n, (bs,), generator=g)
            x = ((xtr[idx].to(device).float() - mu) / sd)
            loss = F.cross_entropy(F.linear((x @ w).to(torch.bfloat16), head).float(), ytr[idx, k].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        hit = 0
        with torch.no_grad():
            for s in range(0, xva.shape[0], 1024):
                x = ((xva[s : s + 1024].to(device).float() - mu) / sd)
                pred = F.linear((x @ w).to(torch.bfloat16), head).argmax(-1)
                hit += int((pred == yva[s : s + 1024, k].to(device)).sum())
        accs.append(hit / max(1, xva.shape[0]))
        del w, opt
    return accs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spool", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--records", type=int, default=40)
    ap.add_argument("--per-row", type=int, default=64)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--sources", default=",".join(SOURCES))
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    from safetensors.torch import load_file

    device = torch.device(args.device)
    fz = load_file(str(Path(args.spool) / "frozen.safetensors"))
    emb, head = fz["embed"], fz["lm_head"].to(device)  # embedding rows stay on the host
    cpu = torch.device("cpu")
    train_files = sorted(Path(args.spool).glob("rec-*.ttr"))[: args.records]
    val_files = sorted(Path(args.val).glob("rec-*.ttr"))
    t0 = time.perf_counter()
    tr = collect(train_files, cpu, 8, args.per_row, head, emb, 1)
    va = collect(val_files, cpu, 8, 0, head, emb, 2)
    keep_tr, keep_va = tr["ok"], va["ok"]
    print(f"[probe] {int(keep_tr.sum())} train / {int(keep_va.sum())} val anchors in {time.perf_counter() - t0:.0f}s", flush=True)
    res = {"train_anchors": int(keep_tr.sum()), "val_anchors": int(keep_va.sum()), "targets": "teacher greedy at a+1..a+4",
           "probes": {}}
    # reference: how often the observed bonus token equals the target's greedy next-1
    for src in args.sources.split(","):
        for bonus in (False, True):
            xtr = tr[src][keep_tr]
            xva = va[src][keep_va]
            if bonus:
                xtr = torch.cat((xtr, tr["bonus"][keep_tr]), 1)
                xva = torch.cat((xva, va["bonus"][keep_va]), 1)
            t1 = time.perf_counter()
            accs, lam = ridge_probe(xtr, tr["htgt"][keep_tr], xva, va["labels"][keep_va], head, device)
            name = src + ("+bonus" if bonus else "")
            res["probes"][name] = {"dim": int(xtr.shape[1]), "next_1_4_top1": [round(a, 4) for a in accs], "ridge": lam}
            print(f"[probe] {name:16s} dim={xtr.shape[1]:6d} next1..4 = {' '.join(f'{a:.3f}' for a in accs)} "
                  f"({time.perf_counter() - t1:.0f}s)", flush=True)
            Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
