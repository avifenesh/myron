#!/usr/bin/env python3
"""Check that the Glimmer Tether reader op (myron.tether.model.GlimmerKvRead) is Glimmer's own read.

Loads one target layer's own input_layernorm / q_proj / gate_proj / o_proj / post_attention_layernorm into
the reader (test only: the drafter never uses target weights), feeds it the target's real layer-47 output
at real positions, lets it read the target's real stored K/V (local layer 48: RoPE, 2048 window; global
layer 51: the whole context), and compares with the layer's real attention update computed by the
mirror path (whose layers 48-51 reproduce vLLM's final hidden at cos 0.99997). Pass: cos >= 0.9999.

    python tools/tether/glimmer_reader_check.py --model-path q24-affine --records 'spool/val/rec-*.ttr' --n 8
"""
import os
import argparse
import glob
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from myron.tether import stream as st
from myron.tether.glimmer_native import (AffineCheckpoint, GlimmerNativeConfig, MirrorLayer, _ctx, _lookup, gemma_rms,
                                         masked_attention, record_rows, text_prefix)
from myron.tether.model import GlimmerKvRead, Qwen4PartialRotaryEmbedding, Qwen4TetherConfig


def load_reader(ck, layer: int, nope: bool, device) -> GlimmerKvRead:
    cfg = Qwen4TetherConfig(d_draft=6656, target_num_kv_heads=2, target_head_dim=128, cross_num_q_heads=32,
                            qk_scale_factor=3.87, rms_norm_eps=1e-5, reader_post_norm_eps=float(os.environ.get("READER_POST_EPS", "1e-5")), cross_reader="glimmer")
    r = GlimmerKvRead(cfg, nope=nope).to(device)
    p = f"{text_prefix(ck)}layers.{layer}."
    with torch.no_grad():
        r.pre_norm.weight.copy_(ck.raw(p + "input_layernorm.weight", device).float())
        r.post_norm.weight.copy_(ck.raw(p + "post_attention_layernorm.weight", device).float())
        r.q_proj.weight.copy_(ck.weight(p + "self_attn.q_proj", device).float())
        r.gate_proj.weight.copy_(ck.weight(p + "self_attn.gate_proj", device).float())
        r.o_proj.weight.copy_(ck.weight(p + "self_attn.o_proj", device).float())
    return r.to(torch.bfloat16).eval()


@torch.no_grad()
def check(model_path: str, records: list[str], n_rows: int, device) -> dict:
    ck = AffineCheckpoint(model_path)
    ncfg = GlimmerNativeConfig(lora_rank=0)
    rope = Qwen4PartialRotaryEmbedding(128, 500000.0).to(device)
    res = {}
    for li, (layer, sliding) in enumerate(zip(ncfg.mirror_layers, ncfg.sliding)):
        if layer not in (48, 51):
            continue
        mirror = MirrorLayer(ncfg, ck, layer, sliding, device)
        reader = load_reader(ck, layer, not sliding, device)
        cos_all, n = [], 0
        for f in records:
            meta, t = st.decode_record(Path(f).read_bytes())
            for row in record_rows(t, meta, device, 8):
                L = row.tokens.shape[0]
                p = (row.anchors + 1).clamp(max=L - 1)  # a real position of the row with a stored h47
                h = row.h47_rows[_lookup(row.q_pos, p)]
                ckk, cvv, cpos = _ctx(row, li, mirror)
                allow = cpos.unsqueeze(0) <= p.unsqueeze(1)
                if sliding:
                    allow = allow & (p.unsqueeze(1) - cpos.unsqueeze(0) < 2048)
                # reference: the layer's own read (mirror path, the target's arithmetic)
                x, q, k, v = mirror.qkv(h, p, lora=False)
                attn = masked_attention(q, ckk, cvv, allow)
                ref = gemma_rms(mirror.o(torch.sigmoid(mirror.g(x, False)) * attn.reshape(attn.shape[0], -1), False),
                                mirror.post_attention_layernorm, ncfg.post_norm_eps)
                # reader op with the layer's weights
                xr = reader.pre_norm(h.unsqueeze(0))
                cs = rope(p.unsqueeze(0), torch.bfloat16)
                kk = ckk.transpose(0, 1).unsqueeze(0)
                vv = cvv.transpose(0, 1).unsqueeze(0)
                out = reader.read(xr, kk, vv, cs, allow.view(1, 1, *allow.shape))[0]
                cos_all.append(F.cosine_similarity(out.float(), ref.float(), dim=-1))
                n += 1
                if n >= n_rows:
                    break
            if n >= n_rows:
                break
        c = torch.cat(cos_all)
        res[layer] = {"rows": n, "queries": int(c.numel()), "cos_mean": float(c.mean()), "cos_min": float(c.min()),
                      "ctx": "window 2048, RoPE" if sliding else "whole context, NoPE"}
        del mirror, reader
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()
    res = check(args.model_path, sorted(glob.glob(args.records)), args.n, torch.device("cuda"))
    print(json.dumps(res, indent=1))
    ok = all(v["cos_mean"] >= 0.9999 for v in res.values())
    print("PASS" if ok else "FAIL")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
