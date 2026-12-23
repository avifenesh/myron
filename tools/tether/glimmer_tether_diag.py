#!/usr/bin/env python3
"""Glimmer Tether diagnostics on a validation spool: input alignment, the sampled-token ceiling, readers
zeroed one at a time, reader gate statistics.

    python tools/tether/glimmer_tether_diag.py --ckpt DIR/last --val 'spool-genval/rec-*.ttr' --frozen spool/frozen.safetensors
"""
import argparse
import glob
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from myron.tether import stream as st
from myron.tether import student as stu
from myron.tether.glimmer_native import native_tether_record
from myron.tether.model import GlimmerKvRead, Qwen4TetherConfig, Qwen4TetherModel

MULT, CAP = 0.19611613513818404, 20.0


def served(z):
    return torch.tanh(z * (MULT / CAP)) * CAP


@torch.no_grad()
def alignment(files, head, dev, max_rows=200):
    """lm_head(final hidden at the anchor) vs the token the record gives as the latest (bonus) token, and the
    teacher's greedy vs the sampled next token per slot (the ceiling of agreement with T=1 samples)."""
    n = agree = 0
    lp_sum = 0.0
    slot_hits = torch.zeros(8)
    slot_n = torch.zeros(8)
    for f in files:
        meta, t = st.decode_record(Path(f).read_bytes())
        for part in st.split_record(t, 1):
            b = st.assemble_batch(part, embed_weight=head, lm_head_weight=head, teacher_top_k=8, block_size=8,
                                  device=dev, eos_id=200001)
            logits = served(F.linear(b["anchor_hidden"].float(), head.float()))  # [1, M, V]
            lp = torch.log_softmax(logits, -1)
            bonus = b["bonus_ids"]
            agree += int((logits.argmax(-1) == bonus).sum())
            lp_sum += float(lp.gather(-1, bonus.unsqueeze(-1)).sum())
            n += bonus.numel()
            greedy = b["target_top_ids"][..., 0]  # teacher greedy at slot s (token anchor+2+s)
            nxt = b["next_ids"]
            v = b["valid_mask"]
            slot_hits += ((greedy == nxt) & v).sum(dim=(0, 1)).float().cpu()
            slot_n += v.sum(dim=(0, 1)).float().cpu()
            if n >= max_rows * 32:
                break
        if n >= max_rows * 32:
            break
    return {"anchors": n, "argmax_equals_bonus": agree / max(1, n), "mean_logprob_bonus": lp_sum / max(1, n),
            "greedy_equals_sampled_per_slot": [round(float(x), 4) for x in (slot_hits / slot_n.clamp_min(1))]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--rows", type=int, default=0)
    ap.add_argument("--zero", default="all,each", help="which zeroing runs: all, each, or reader indices like 3")
    args = ap.parse_args()
    dev = torch.device("cuda")
    fz = load_file(args.frozen, device="cuda")
    emb, head = fz["embed"], fz["lm_head"]
    files = sorted(glob.glob(args.val))
    out = {"alignment": alignment(files, head, dev)}
    print("alignment", json.dumps(out["alignment"]), flush=True)
    cfg = Qwen4TetherConfig.from_pretrained(args.ckpt)
    model = Qwen4TetherModel(cfg).to(dev)
    sd = load_file(str(Path(args.ckpt) / "model.safetensors"), device="cuda")
    res = model.load_state_dict(sd, strict=False)
    out["load_missing"] = len(res.missing_keys)
    model.eval()
    stu._CONVERT = lambda t: native_tether_record(t, tuple(cfg.target_kv_layer_ids)) if "gn_q_cnt" in t else t
    akw = lambda b: {"bool_attn_mask": model.build_layer_masks(b["anchors"], b["max_l"], cfg.default_block_size,  # noqa: E731
                                                               ctx_valid_mask=b["ctx_valid"])}
    val = files[: args.rows] if args.rows else files
    readers = [l.ctx_attn for l in model.layers]
    gate_stats = {i: [] for i in range(len(readers))}
    hooks = []
    for i, r in enumerate(readers):
        if isinstance(r, GlimmerKvRead):
            hooks.append(r.gate_proj.register_forward_hook(
                lambda m, a, o, i=i: gate_stats[i].append(torch.sigmoid(o.float()).flatten()[::97].cpu())))
    teacher = (MULT, CAP)
    def ev(tag):
        vs = stu.evaluate_records(model, val, cfg, dev, emb, head, attn_kwargs=akw, teacher_logit=teacher) \
            if "teacher_logit" in stu.evaluate_records.__code__.co_varnames else stu.evaluate_records(model, val, cfg, dev, emb, head, attn_kwargs=akw)
        out[tag] = vs["overall_expected_tokens_per_cycle"]
        print(tag, out[tag], flush=True)
    ev("full")
    for h in hooks:
        h.remove()
    g = {}
    for i, xs in gate_stats.items():
        if xs:
            x = torch.cat(xs)
            g[i] = {"mean": round(float(x.mean()), 4), "frac_below_0.1": round(float((x < 0.1).float().mean()), 4)}
    out["gates"] = g
    print("gates", json.dumps(g), flush=True)
    orig = [r.forward for r in readers]
    def zero(idx):
        for i, r in enumerate(readers):
            r.forward = (lambda *a, **k: torch.zeros_like(a[0])) if i in idx else orig[i]
    want = args.zero.split(",")
    if "all" in want:
        zero(set(range(len(readers))))
        ev("all_readers_zeroed")
    for i in range(len(readers)):
        if "each" in want or str(i) in want:
            zero({i})
            ev(f"reader_{i}_layer_{cfg.target_kv_layer_ids[i]}_zeroed")
    zero(set())
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
