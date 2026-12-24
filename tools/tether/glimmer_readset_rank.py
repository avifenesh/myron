#!/usr/bin/env python3
"""Read-set importance: validate a Tether with each reader zeroed in turn; overall, by domain and by row
length (rows >= 8K tokens vs shorter).

    python tools/tether/glimmer_readset_rank.py --ckpt DIR/last --val DIR --frozen spool/frozen.safetensors
"""
import atexit
import os
import shutil
import argparse
import glob
import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import load_file

from myron.tether import stream as st
from myron.tether import student as stu
from myron.tether.glimmer_native import ext_tether_record, native_tether_record
from myron.tether.model import Qwen4TetherConfig, Qwen4TetherModel


def length_split(files, out_dir: Path, cut: int = 8192):
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, f in enumerate(files):
        meta, t = st.decode_record(Path(f).read_bytes())
        meta = dict(meta)
        meta["domains"] = [("<2K" if int(n) < 2048 else "2-8K" if int(n) < 8192 else "8-32K" if int(n) < 32768 else ">32K")
                           for n in t["lengths"].tolist()]
        p = out_dir / f"rec-{i:010d}.ttr"
        p.write_bytes(st.encode_record(t, meta))
        paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--frozen", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--block", type=int, default=0, help="draft block size to score at (0: the checkpoint's default)")
    ap.add_argument("--no-zero", action="store_true", help="skip the zero-one-reader runs")
    ap.add_argument("--zero-rows", type=int, default=0, help="validate the zero-one-reader runs on the first N records only")
    args = ap.parse_args()
    dev = torch.device("cuda")
    fz = load_file(args.frozen, device="cuda")
    emb, head = fz["embed"], fz["lm_head"]
    cfg = Qwen4TetherConfig.from_pretrained(args.ckpt)
    if args.block:
        cfg.default_block_size = args.block
    model = Qwen4TetherModel(cfg).to(dev)
    model.load_state_dict(load_file(str(Path(args.ckpt) / "model.safetensors"), device="cuda"), strict=False)
    model.eval()
    # the target's served distribution (Glimmer: tanh(z*0.196/20)*20), as the student was trained on and the engine samples
    TLOG = (float(cfg.logit_multiplier), float(cfg.logit_softcap))
    layers = tuple(cfg.target_kv_layer_ids) + tuple(cfg.aux_kv_layer_ids)
    stu._CONVERT = lambda t: ext_tether_record(t, layers) if "ek_local_layers" in t else (
        native_tether_record(t, layers) if "gn_q_cnt" in t else t)
    akw = lambda b: {"bool_attn_mask": model.build_layer_masks(b["anchors"], b["max_l"], cfg.default_block_size,  # noqa: E731
                                                               ctx_valid_mask=b["ctx_valid"])}
    files = sorted(glob.glob(str(Path(args.val) / "rec-*.ttr")))
    # length buckets: relabel each row's domain by its length while decoding (no copies of the val set)
    _decode = st.decode_record

    def _decode_by_length(data):
        meta, t = _decode(data)
        meta = dict(meta)
        meta["domains"] = [("<2K" if int(n) < 2048 else "2-8K" if int(n) < 8192 else "8-32K" if int(n) < 32768 else ">32K")
                           for n in t["lengths"].tolist()]
        return meta, t

    class _ByLength(list):
        pass

    lfiles = _ByLength(files)
    readers = [l.ctx_attn for l in model.layers]
    orig = [r.forward for r in readers]

    def zero(idx):
        for i, r in enumerate(readers):
            r.forward = (lambda *a, **k: torch.zeros_like(a[0])) if i in idx else orig[i]

    def ev(files_):
        if isinstance(files_, _ByLength):
            st.decode_record = _decode_by_length
        try:
            v = stu.evaluate_records(model, list(files_), cfg, dev, emb, head, attn_kwargs=akw, teacher_logit=TLOG)
        finally:
            st.decode_record = _decode
        return {"overall": v["overall_expected_tokens_per_cycle"],
                **{d: x["expected_tokens_per_cycle"] for d, x in v["by_domain"].items()}}

    full = stu.evaluate_records(model, files, cfg, dev, emb, head, attn_kwargs=akw, teacher_logit=TLOG)
    res = {"layers": layers, "full": {**ev(files), **ev(lfiles)}, "full_detail": full}
    print("full", json.dumps(res["full"]), flush=True)
    zfiles = files[: args.zero_rows] if args.zero_rows else files
    if args.zero_rows:
        res["full_on_zero_subset"] = ev(zfiles)["overall"]
    res["block"] = cfg.default_block_size
    if cfg.no_read or args.no_zero:
        Path(args.out).write_text(json.dumps(res, indent=1))
        return
    for i, l in enumerate(tuple(cfg.target_kv_layer_ids)):
        zero({i})
        r = ev(zfiles) if args.zero_rows else {**ev(files), **ev(lfiles)}
        zero(set())
        res[f"zero_{l}"] = r
        print(f"zero {l}", json.dumps(r), flush=True)
        Path(args.out).write_text(json.dumps(res, indent=1))
    base = {"overall": res.get("full_on_zero_subset", res["full"]["overall"])}
    rank = sorted(((base["overall"] - res[f"zero_{l}"]["overall"], l) for l in cfg.target_kv_layer_ids), reverse=True)
    res["rank_by_drop"] = [[l, round(d, 4)] for d, l in rank]
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("rank", res["rank_by_drop"], flush=True)


if __name__ == "__main__":
    main()
