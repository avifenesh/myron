#!/usr/bin/env python3
"""Measure how Muse Glimmer's attention layers represent and read their KV caches.

Per layer, on real text windows: how sharp the target's own reads are (entropy, effective tokens),
where they look (recency, beyond the sliding window, the first tokens), key and value scales, how
open the output gate is, and how large the attention update is next to the residual stream. The
numbers decide how a cache reader (a Tether) must be shaped to read this model's caches natively.

    python tools/quant/glimmer_structure.py MLX_DIR --panel panel.jsonl --out structure.json
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from glimmer_gate import KINDS, LM, engine, filled, panel_ids  # noqa: E402


def rms(x):
    return float(mx.sqrt(mx.mean(mx.square(x.astype(mx.float32)))).item())


def layer_stats(layer, h, n_query, window):
    """Stats of one layer's own cache reads for the last n_query positions of each window."""
    att = layer.self_attn
    x = layer.input_layernorm(h)
    b, length, _ = x.shape
    hq, hk, d = att.n_heads, att.n_kv_heads, att.head_dim
    q = att.q_proj(x).reshape(b, length, hq, d)
    k = att.k_proj(x).reshape(b, length, hk, d)
    v = att.v_proj(x).reshape(b, length, hk, d)
    raw_k_rms, raw_q_rms = rms(k), rms(q)
    q = (att.qk_norm(q) * att.qk_scale_factor).transpose(0, 2, 1, 3)
    k = att.qk_norm(k).transpose(0, 2, 1, 3)
    v = v.transpose(0, 2, 1, 3)
    if att.use_rope:
        q, k = att.rope(q, offset=0), att.rope(k, offset=0)
    q, k, v = q.astype(mx.float32), k.astype(mx.float32), v.astype(mx.float32)
    lo = length - n_query
    qs = q[:, :, lo:, :]                                   # [b, hq, nq, d]
    ks = mx.repeat(k, hq // hk, axis=1)                    # [b, hq, L, d]
    scores = (qs @ ks.transpose(0, 1, 3, 2)) * att.scale   # [b, hq, nq, L]
    pos_q = mx.arange(lo, length)[:, None]
    pos_k = mx.arange(length)[None, :]
    ok = pos_k <= pos_q
    sliding = bool(getattr(layer, "is_sliding", False))
    if sliding:
        ok = ok & (pos_k > pos_q - window)
    scores = mx.where(ok[None, None], scores, -1e9)
    p = mx.softmax(scores, axis=-1)
    ent = -mx.sum(p * mx.log(p + 1e-20), axis=-1)          # [b, hq, nq]
    dist = pos_q - pos_k                                   # [nq, L], >= 0 where allowed

    def mass(cond):
        return float(mx.mean(mx.sum(p * cond[None, None], axis=-1)).item())

    out_heads = (p @ mx.repeat(v, hq // hk, axis=1))        # [b, hq, nq, d]
    out = out_heads.transpose(0, 2, 1, 3).reshape(b, n_query, hq * d)
    gate = mx.sigmoid(att.gate_proj(x[:, lo:, :]).astype(mx.float32))
    gated = out * gate
    upd = att.o_proj(gated.astype(x.dtype))
    post = layer.post_attention_layernorm(upd)
    ent_head = mx.mean(ent, axis=(0, 2))                    # per query head
    adj = mx.sum(k[:, :, 1:, :] * k[:, :, :-1, :], axis=-1) / d   # cosine of neighbouring keys
    top1 = mx.max(p, axis=-1)
    stats = {
        "kind": "local" if sliding else "global",
        "logit_scale": float(att.qk_scale_factor * math.sqrt(d)),
        "raw_q_rms": raw_q_rms, "raw_k_rms": raw_k_rms,
        "entropy_nats": float(mx.mean(ent).item()),
        "eff_tokens": float(mx.mean(mx.exp(ent)).item()),
        "entropy_head_min": float(mx.min(ent_head).item()), "entropy_head_max": float(mx.max(ent_head).item()),
        "top1_prob": float(mx.mean(top1).item()),
        "mass_self": mass(dist == 0), "mass_last8": mass((dist >= 0) & (dist < 8)),
        "mass_last64": mass((dist >= 0) & (dist < 64)), "mass_last512": mass((dist >= 0) & (dist < 512)),
        "mass_beyond2048": mass(dist >= 2048), "mass_first16": mass(pos_k < 16),
        "key_neighbour_cos": float(mx.mean(adj).item()),
        "v_rms": rms(v), "read_rms": rms(out), "gate_mean": float(mx.mean(gate).item()),
        "gate_open_frac": float(mx.mean(gate > 0.5).item()), "gate_closed_frac": float(mx.mean(gate < 0.1).item()),
        "gated_rms": rms(gated), "update_rms": rms(upd), "post_norm_update_rms": rms(post),
        "residual_rms": rms(h[:, lo:, :]),
    }
    mx.eval(p)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--kind", default="mlx")
    ap.add_argument("--panel", required=True)
    ap.add_argument("--windows", type=int, default=1, help="windows per panel domain")
    ap.add_argument("--length", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--queries", type=int, default=256, help="last positions of each window to analyse")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    language, TextConfig = engine()
    cfg = TextConfig.from_dict(json.loads((Path(args.dir) / "config.json").read_text())["text_config"])
    source = KINDS[args.kind](args.dir)
    ids, domains = panel_ids(args.panel, Path(args.dir) / "tokenizer.json", args.windows, args.length)
    started = time.time()
    emb = filled(source, nn.Embedding(cfg.vocab_size, cfg.hidden_size), LM + "embed_tokens.")
    norm = language.RMSNormNoScale(cfg.rms_norm_eps)
    hs = []
    for lo in range(0, len(ids), args.batch):
        h = norm(emb(mx.array(ids[lo:lo + args.batch])))
        mx.eval(h)
        hs.append(h)
    del emb
    mx.clear_cache()
    layers = []
    for i in range(cfg.num_hidden_layers):
        layer = filled(source, language.DecoderLayer(cfg, i), f"{LM}layers.{i}.")
        mx.eval(layer.parameters())
        acc = []
        for j, h in enumerate(hs):
            acc.append(layer_stats(layer, h, args.queries, cfg.sliding_window))
            mask = (language.create_attention_mask(h, None, window_size=cfg.sliding_window) if layer.is_sliding
                    else language.create_attention_mask(h, None))
            out = layer(h, mask=mask, cache=None)
            mx.eval(out)
            hs[j] = out
        row = {"layer": i, "kind": acc[0]["kind"]}
        for key in acc[0]:
            if key != "kind":
                row[key] = float(np.mean([a[key] for a in acc]))
        layers.append(row)
        del layer
        mx.clear_cache()
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    Path(args.out).write_text(json.dumps({"dir": Path(args.dir).name, "windows": len(ids), "length": args.length,
                                          "queries": args.queries, "domains": domains, "layers": layers,
                                          "seconds": time.time() - started}, indent=1))
    print("STRUCTURE-DONE", args.out)


if __name__ == "__main__":
    main()
