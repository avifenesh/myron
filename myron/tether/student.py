"""Tether student: trains on teacher records, no target model in the process.

    TETHER_STREAM_TOKEN=... python -m myron.tether.student --feed http://teacher:18080 \
        --output-dir ckpt/glim-s1 --lr 5e-4 --max-steps 20000 --grad-accum-steps 1

    python -m myron.tether.student --spool /data/spool/w0 --spool-epochs 2 ...   # from a feature cache

The student takes the Tether config, the target's embedding and lm_head, and validation records from
the teacher, so it trains exactly the drafter the teacher's features were captured for. Records are
fetched and decoded on background threads; a record is acked only after the optimizer step that used
it, so a student that dies loses nothing (the teacher reissues the claim). With --island-store the
student is one island of a DiLoCo run (myron.tether.islands).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import torch

from myron.tether import stream as st


_CONVERT: Any = None


def convert_record(t: dict[str, Any]) -> dict[str, Any]:
    """Records with Glimmer-native fields become Tether records over target layers 48-51 (--native-kv)."""
    return t if _CONVERT is None else _CONVERT(t)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--feed", action="append", default=[], help="teacher URL (repeat for several teachers)")
    ap.add_argument("--spool", action="append", default=[], help="spool directory to train from (feature cache)")
    ap.add_argument("--spool-epochs", type=int, default=1)
    ap.add_argument("--streams", type=int, default=4, help="parallel HTTP fetchers per teacher")
    ap.add_argument("--prefetch", type=int, default=3, help="decoded records held ready")
    ap.add_argument("--student-id", default="")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--trunk-lr-scale", type=float, default=0.08)
    ap.add_argument("--pre-head-norm-lr-scale", type=float, default=4.0)
    ap.add_argument("--selector-lr-scale", type=float, default=1.5)
    ap.add_argument("--codebook-lr-scale", type=float, default=3.5)
    ap.add_argument("--max-steps", type=int, default=20000, help="length of the LR schedule (optimizer steps)")
    ap.add_argument("--warmup-steps", type=int, default=0, help="0: min(250, max(20, steps/15)) as online")
    ap.add_argument("--grad-accum-steps", type=int, default=1, help="micro-batches per optimizer step")
    ap.add_argument("--student-rows", type=int, default=1, help="rows per micro-batch (records are split to this)")
    ap.add_argument("--student-anchors", type=int, default=0, help="anchors per micro-batch row group (0: all of the row's)")
    ap.add_argument("--no-val", action="store_true", help="skip validation (another island validates the global weights)")
    ap.add_argument("--eval-only", action="store_true", help="with --eval-at-start: validate and exit (with --island-store: the newest global)")
    ap.add_argument("--eval-on-pull", action="store_true", help="validate right after pulling a newer global")
    ap.add_argument("--eval-at-start", action="store_true", help="validate the starting weights first (step-0 baseline)")
    ap.add_argument("--mix-records", type=int, default=3,
                    help="shuffle micro-batches across this many records, so one step mixes many rows")
    ap.add_argument("--served-logits", action="store_true",
                    help="teacher targets and student logits through the target's output map softcap*tanh(mult*z/softcap); "
                         "saved in the checkpoint config (logit_multiplier, logit_softcap) for the drafting runtime")
    ap.add_argument("--served-teacher", action="store_true",
                    help="teacher targets through the served map, student logits raw (the drafting runtime unchanged)")
    ap.add_argument("--logit-multiplier", type=float, default=0.19611613513818404, help="target's output_multiplier (Glimmer)")
    ap.add_argument("--logit-softcap", type=float, default=20.0, help="target's final_logit_softcapping (Glimmer)")
    ap.add_argument("--eval-teacher", choices=("train", "served", "both"), default="train",
                    help="teacher distribution for validation: as trained, the served one, or both")
    ap.add_argument("--lk-eta", type=float, default=3.0,
                    help="LK hybrid loss: lam*KL + (1-lam)*TV per draft position, lam = exp(-eta*alpha) (paper default 3; 0: KL only)")
    ap.add_argument("--logit-chunk-anchors", type=int, default=32,
                    help="anchors per full-vocabulary logits chunk in the loss (smaller: lower memory peak)")
    ap.add_argument("--attn", choices=("flex", "sdpa"), default="flex",
                    help="cross-attention over the target K/V: flex (block-sparse sink+window mask) or sdpa (dense bool mask)")
    ap.add_argument("--resume-from", default="", help="weights to start from (a checkpoint dir)")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=250, help="training state for resume")
    ap.add_argument("--agree-mask", choices=("off", "all", "external"), default="external",
                    help="drop slots after the observed text leaves the teacher's greedy path (external: rows whose domain starts with 'x.')")
    ap.add_argument("--compile-student", action="store_true")
    ap.add_argument("--cfg-override", default="", help="JSON merged into the Tether config from the feed/spool info")
    ap.add_argument("--native-kv", action="store_true",
                    help="build the kv field from the records' gn_* fields (target layers 48-51: sliding 48-50, global 51)")
    ap.add_argument("--val-dir", default="", help="validation records from this directory instead of the spool's / feed's")
    ap.add_argument("--lr-steps", default="",
                    help="piecewise-constant peak LRs 'steps:lr,steps:lr' after the warmup (e.g. 550:5.5e-4,1650:2.8e-4); "
                         "replaces the cosine schedule")
    ap.add_argument("--ckpt-every", type=int, default=0, help="also write a checkpoint to step-N every N updates")
    ap.add_argument("--row-anchors", type=int, default=0, help="random anchors per row per pass (0: all the record's)")
    ap.add_argument("--record-repeats", type=int, default=1, help="passes over each fetched record (fresh anchors each)")
    ap.add_argument("--hidden-l1", type=float, default=0.04, help="hidden-state L1 weight (0: output distribution only)")
    ap.add_argument("--profile-micro", type=int, default=0, help="profile 6 micro-batches after this many and print the top ops")
    ap.add_argument("--hard-labels", action="store_true",
                    help="SFT on the observed (target-generated) tokens: one-hot targets, no hidden matching")
    ap.add_argument("--init-keep-layers", default="",
                    help="DIR:i,j,k - start from DIR's model keeping draft layers i, j, k (in that order) and everything else")
    ap.add_argument("--init-keep-last", default="",
                    help="DIR:N - start from DIR's model keeping its last N draft layers (staged recipe)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--stop-file", default="", help="when this file appears, save state and exit (another job wants the GPU)")
    # islands
    ap.add_argument("--island-store", default="", help="dir, ssh://host/path or s3://bucket/prefix")
    ap.add_argument("--island-id", default="")
    ap.add_argument("--island-sync-steps", type=int, default=0)
    ap.add_argument("--island-sync-seconds", type=float, default=0.0)
    ap.add_argument("--island-wait-seconds", type=float, default=120.0, help="after a push, how long to wait for a newer global")
    ap.add_argument("--island-bootstrap", action="store_true", help="publish this student's weights as v0 when the store is empty")
    ap.add_argument("--island-merge-tokens-per-step", type=float, default=0.0,
                    help="joining a store with weights trained elsewhere: push them as a merge, weighted as this many tokens per step")
    ap.add_argument("--island-delta-dtype", choices=("bf16", "fp32"), default="bf16")
    return ap


def _sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def evaluate_records(model, val, cfg, device, emb, head, attn_kwargs=None, teacher_logit=(1.0, 0.0)) -> dict[str, Any]:
    from myron.tether.model import compute_dpace_tether_loss

    model.eval()
    dom: dict[str, dict[str, float]] = {}
    k_blk = cfg.default_block_size
    with torch.no_grad():
        def rows():
            for path in val:
                meta, t = st.decode_record(Path(path).read_bytes())
                t = convert_record(t)
                for i, part in enumerate(st.split_record(t, 1)):
                    yield {"domains": meta["domains"][i : i + 1]}, part

        for meta, t in rows():
            b = st.assemble_batch(t, embed_weight=emb, lm_head_weight=head, teacher_top_k=cfg.teacher_top_k,
                                  block_size=k_blk, device=device, eos_id=int(cfg.eos_token_id), teacher_logit=teacher_logit)
            akw = attn_kwargs(b) if attn_kwargs is not None else {"bool_attn_mask": model.build_window_bool_mask(
                b["anchors"], b["max_l"], block_size=k_blk, ctx_valid_mask=b["ctx_valid"])}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                base_h, deltas, u = model.forward_training(
                    b["bonus_emb"], b["anchor_hidden"], b["kv_padded"], b["anchors"], b["prefix_emb"],
                    bonus_ple_emb=None, prefix_ple_embs=None, use_dagger=(model.token_feedback is not None),
                    bonus_ids=b["bonus_ids"], prev2_ids=b["prev2_ids"], prev1_ids=b["prev1_ids"], embed_weight=emb,
                    lm_head_weight=head, ple_lookup_fn=lambda *a: None, gdn_states=None, block_size=k_blk, **akw)
            for r, d in enumerate(meta["domains"]):
                _, m = compute_dpace_tether_loss(
                    base_h[r : r + 1], None if deltas is None else deltas[r : r + 1], b["teacher_mixed_h"][r : r + 1],
                    b["target_top_ids"][r : r + 1], b["target_top_lp"][r : r + 1], head, b["valid_mask"][r : r + 1],
                    u_slots=u[r : r + 1], bonus_ids=b["bonus_ids"][r : r + 1], teacher_prefix_ids=b["prefix_ids"][r : r + 1],
                    candidate_selector=model.candidate_selector, shortlist_k=cfg.shortlist_k,
                    base_loss_share=cfg.base_loss_share, survival_floor=cfg.dpace_survival_floor,
                    feedback_from_slot0=cfg.feedback_from_slot0, slot0_weight_boost=cfg.slot0_weight_boost,
                    inject_missing_gt=False, student_logit=(cfg.logit_multiplier, cfg.logit_softcap),
                    teacher_logit=teacher_logit)
                s = dom.setdefault(d, {"n": 0, "loss": 0.0, "exp_tok": 0.0, "s0": 0.0, "s1": 0.0, "alpha": 0.0})
                s["alpha"] += sum(m["alpha_slots"]) / max(1, len(m["alpha_slots"]))
                s["n"] += 1
                s["loss"] += m["loss"]
                s["exp_tok"] += m["expected_tokens_per_cycle"]
                s["s0"] += m["slot0_acc"]
                s["s1"] += m["slot1_acc"]
                for j in range(4):
                    s[f"sl{j}"] = s.get(f"sl{j}", 0.0) + m.get(f"slot{j}_acc", 0.0)
                if m.get("t1_tokens_per_cycle") is not None:
                    s["t1"] = s.get("t1", 0.0) + m["t1_tokens_per_cycle"]
                    tch = m.get("t1_chain_slots") or []
                    s["t1chain"] = [a + b for a, b in zip(s.get("t1chain", [0.0] * len(tch)), tch)]
                ch = m.get("chain_slots") or []
                s["chain"] = [a + b for a, b in zip(s.get("chain", [0.0] * len(ch)), ch)] if ch else s.get("chain", [])
    model.train()
    out = {"by_domain": {}}
    n_all = sum(s["n"] for s in dom.values())
    for d, s in sorted(dom.items()):
        n = max(1, s["n"])
        out["by_domain"][d] = {"count": s["n"], "loss": round(s["loss"] / n, 4), "expected_tokens_per_cycle": round(s["exp_tok"] / n, 3),
                               "slot0_acc": round(s["s0"] / n, 4), "slot1_acc": round(s["s1"] / n, 4),
                               "alpha": round(s["alpha"] / n, 4)}
    out["overall_expected_tokens_per_cycle"] = round(sum(s["exp_tok"] for s in dom.values()) / max(1, n_all), 3)
    out["overall_slot_acc_0_3"] = [round(sum(s.get(f"sl{j}", 0.0) for s in dom.values()) / max(1, n_all), 4) for j in range(4)]
    chain = [0.0] * max((len(s.get("chain", [])) for s in dom.values()), default=0)
    for s in dom.values():
        for j, v in enumerate(s.get("chain", [])):
            chain[j] += v
    chain = [c / max(1, n_all) for c in chain]
    # greedy chain: P(slots 0..d all match the teacher's greedy token); conditional: P(d matches | 0..d-1 matched)
    out["overall_chain_slots"] = [round(c, 4) for c in chain]
    out["overall_conditional_acceptance"] = [] if not chain else [round(chain[0], 4)] + [round(chain[j] / chain[j - 1], 4) if chain[j - 1] > 0 else 0.0
                                                                   for j in range(1, len(chain))]
    t1c = [0.0] * max((len(s.get("t1chain", [])) for s in dom.values()), default=0)
    for s in dom.values():
        for j, v in enumerate(s.get("t1chain", [])):
            t1c[j] += v
    out["overall_t1_tokens_per_cycle"] = round(sum(s.get("t1", 0.0) for s in dom.values()) / max(1, n_all), 3)
    out["overall_t1_chain_slots"] = [round(c / max(1, n_all), 4) for c in t1c]
    out["overall_loss"] = round(sum(s["loss"] for s in dom.values()) / max(1, n_all), 4)
    # Mean over draft positions of sum min(p, q) on the teacher's top-k: the sampled-acceptance view.
    out["overall_alpha"] = round(sum(s["alpha"] for s in dom.values()) / max(1, n_all), 4)
    return out


def make_flex(anchors: torch.Tensor, ctx_valid: torch.Tensor, block_size: int, window: int, sink: int):
    """Block-sparse mask for the sink + local window: compute scales with the window, not the row."""
    from torch.nn.attention.flex_attention import create_block_mask

    local_w = max(1, window - sink) if sink > 0 else window
    bsz, m = anchors.shape
    q_len, kv_len = m * block_size, ctx_valid.shape[1]
    anc_q = anchors.repeat_interleave(block_size, dim=1)  # [B, M*K]

    def mask_mod(b, h, q_idx, kv_idx):
        a = anc_q[b, q_idx]
        keep = (kv_idx <= a) & ((kv_idx < sink) | (kv_idx > a - local_w)) if sink > 0 else (kv_idx <= a) & (kv_idx > a - window)
        return keep & ctx_valid[b, kv_idx]

    return create_block_mask(mask_mod, B=bsz, H=None, Q_LEN=q_len, KV_LEN=kv_len, device=anchors.device)


_FLEX = None


def flex_fn():
    global _FLEX
    if _FLEX is None:
        from torch.nn.attention.flex_attention import flex_attention

        _FLEX = torch.compile(flex_attention, dynamic=True)
    return _FLEX


def split_anchors(t: dict[str, torch.Tensor], per: int) -> list[dict[str, torch.Tensor]]:
    """Cut each row's anchors into groups of `per` (anchors are sorted, so a group is a region)."""
    m = int(t["anchors"].shape[1])
    if per <= 0 or m <= per:
        return [t]
    return [{**t, "anchors": t["anchors"][:, a : a + per], "valid": t["valid"][:, a : a + per]} for a in range(0, m, per)]


def main() -> None:
    args = build_parser().parse_args()
    from safetensors.torch import load_file

    from myron.tether.model import (
        Qwen4TetherConfig,
        Qwen4TetherModel,
        compute_dpace_tether_loss,
    )
    from myron.tether.train import build_optimizer, save_tether_checkpoint

    if not args.feed and not args.spool:
        raise SystemExit("give --feed URL or --spool DIR")
    if args.stop_file and os.path.exists(args.stop_file):
        raise SystemExit(f"{args.stop_file} exists: another job holds the GPU")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    student_id = args.student_id or f"{os.uname().nodename}-{device.index or 0}"
    token = os.environ.get("TETHER_STREAM_TOKEN", "")

    # Run description, frozen target weights and validation records: from the teacher or the spool.
    if args.feed:
        feed = st.HttpFeed(args.feed, student=student_id, streams=args.streams, prefetch=args.prefetch, token=token)
        info = feed.info()
        frozen = out_dir / f"frozen-{info['frozen_sha256'][:16]}.safetensors"
        if not frozen.is_file() or _sha_file(frozen) != info["frozen_sha256"]:
            t0 = time.perf_counter()
            data = feed.frozen()
            frozen.with_suffix(".part").write_bytes(data)
            os.replace(frozen.with_suffix(".part"), frozen)
            print(f"[student] fetched target embedding + head ({len(data) / 1e9:.2f} GB in {time.perf_counter() - t0:.0f}s)", flush=True)
        n_val = 0 if args.no_val else int(info.get("val_records", 0))
        vdir = out_dir / "val"
        have = sorted(vdir.glob("rec-*.ttr")) if vdir.is_dir() else []
        if len(have) != n_val:
            vdir.mkdir(exist_ok=True)
            for i in range(n_val):
                p = vdir / st.spool_name(i)
                if not p.is_file():
                    data = feed._retry(lambda i=i: feed._req("GET", f"{feed.urls[0]}/val/{i}", 1800), f"val {i}")
                    p.with_suffix(".part").write_bytes(data)
                    os.replace(p.with_suffix(".part"), p)
            have = sorted(vdir.glob("rec-*.ttr"))
        val = list(have)  # read and decoded at evaluation time: host RAM is small on some boxes
    else:
        info = json.loads((Path(args.spool[0]) / "info.json").read_text())
        frozen = Path(args.spool[0]) / "frozen.safetensors"
        vdir = Path(args.spool[0]) / "val"
        val = sorted(vdir.glob("rec-*.ttr")) if vdir.is_dir() else []
        feed = st.SpoolFeed(args.spool, epochs=args.spool_epochs, seed=args.seed, prefetch=args.prefetch)
    for a in args.spool[1:]:
        if json.loads((Path(a) / "info.json").read_text())["frozen_sha256"] != info["frozen_sha256"]:
            raise SystemExit(f"{a}: features of another target")
    fz = load_file(str(frozen), device=str(device))
    emb, head = fz["embed"], fz["lm_head"]
    cfg_d = dict(info["cfg"])
    if args.cfg_override:
        cfg_d.update(json.loads(args.cfg_override))
    cfg = Qwen4TetherConfig.from_dict(cfg_d)
    if args.native_kv:
        from myron.tether.glimmer_native import native_tether_record

        global _CONVERT
        from myron.tether.glimmer_native import ext_tether_record

        def _conv(t):
            lay = tuple(cfg.target_kv_layer_ids) + tuple(cfg.aux_kv_layer_ids)
            if "ek_local_layers" in t:
                return ext_tether_record(t, lay)
            if "gn_q_cnt" in t:
                return native_tether_record(t, lay)
            return t

        _CONVERT = _conv
        feed.transform = _CONVERT  # convert on the feed's threads; records already decoded pass through convert_record
    if args.val_dir:
        val = sorted(Path(args.val_dir).glob("rec-*.ttr"))
    SERVED = (float(args.logit_multiplier), float(args.logit_softcap))
    if args.served_logits:
        cfg.logit_multiplier, cfg.logit_softcap = SERVED
    TR = SERVED if (args.served_logits or args.served_teacher) else (1.0, 0.0)  # teacher map for training targets
    ST = (float(cfg.logit_multiplier), float(cfg.logit_softcap))  # student map (also what drafting must apply)
    cfg.save_pretrained(out_dir) if hasattr(cfg, "save_pretrained") else None
    print(f"[student] {student_id}: target {info.get('model_path')} layers={cfg.target_kv_layer_ids} win={cfg.kv_window_size}+{cfg.kv_sink_tokens} "
          f"anchors={info.get('anchors_per_seq')} region={info.get('region_len')} kv_wire={info.get('kv_wire')} val={len(val)}", flush=True)

    model = Qwen4TetherModel(cfg).to(device=device, dtype=torch.float32)
    warm = False
    if args.resume_from:
        sd = load_file(str(Path(args.resume_from) / "model.safetensors"))
        loaded, skipped = model.warm_start_from_v2_state_dict(sd, embed_weight=emb, lm_head_weight=head)
        warm = (model.candidate_selector is not None) or cfg.use_gdn_state_readout
        print(f"[student] loaded {loaded} tensors from {args.resume_from} (skipped {len(skipped)})", flush=True)
    if args.init_keep_layers:
        import re

        src_dir, keep_s = args.init_keep_layers.rsplit(":", 1)
        keep_idx = [int(x) for x in keep_s.split(",")]
        sd = load_file(str(Path(src_dir) / "model.safetensors"))
        new_sd = {}
        for k, v in sd.items():
            m = re.match(r"layers\.(\d+)\.(.*)", k)
            if m:
                i = int(m.group(1))
                if i in keep_idx:
                    new_sd[f"layers.{keep_idx.index(i)}.{m.group(2)}"] = v
            else:
                new_sd[k] = v
        _own = model.state_dict()
        _mis = [k for k, v in new_sd.items() if k in _own and tuple(v.shape) != tuple(_own[k].shape)]
        for k in _mis:  # a changed shape (e.g. fewer reader query heads) starts from this model's init
            new_sd.pop(k)
        if _mis:
            print(f"[student] init: {len(_mis)} tensors differ in shape and keep their fresh init (e.g. {_mis[:3]})", flush=True)
        res = model.load_state_dict(new_sd, strict=False)
        print(f"[student] init from {src_dir}: kept draft layers {keep_idx}; missing {len(res.missing_keys)} "
              f"(e.g. {res.missing_keys[:3]}), unexpected {len(res.unexpected_keys)}", flush=True)
    if args.init_keep_last:
        import re

        src_dir, keep = args.init_keep_last.rsplit(":", 1)
        sd = load_file(str(Path(src_dir) / "model.safetensors"))
        n_src = 1 + max(int(m.group(1)) for k in sd for m in [re.match(r"layers\.(\d+)\.", k)] if m)
        drop = n_src - int(keep)
        new_sd = {}
        for k, v in sd.items():
            m = re.match(r"layers\.(\d+)\.(.*)", k)
            if m:
                i = int(m.group(1))
                if i >= drop:
                    new_sd[f"layers.{i - drop}.{m.group(2)}"] = v
            else:
                new_sd[k] = v
        _own = model.state_dict()
        _mis = [k for k, v in new_sd.items() if k in _own and tuple(v.shape) != tuple(_own[k].shape)]
        for k in _mis:  # a changed shape (e.g. fewer reader query heads) starts from this model's init
            new_sd.pop(k)
        if _mis:
            print(f"[student] init: {len(_mis)} tensors differ in shape and keep their fresh init (e.g. {_mis[:3]})", flush=True)
        res = model.load_state_dict(new_sd, strict=False)
        print(f"[student] init from {src_dir}: kept layers {drop}..{n_src - 1} of {n_src}; missing {len(res.missing_keys)} "
              f"(e.g. {res.missing_keys[:3]}), unexpected {len(res.unexpected_keys)}", flush=True)
    optimizer = build_optimizer(model, args.lr, warm_started_v3=warm, trunk_lr_scale=args.trunk_lr_scale,
                                pre_head_norm_lr_scale=args.pre_head_norm_lr_scale, selector_lr_scale=args.selector_lr_scale,
                                codebook_lr_scale=args.codebook_lr_scale)
    total = max(1, args.max_steps)
    warmup = args.warmup_steps or min(250, max(20, total // 15))

    pieces = [(int(a), float(b)) for a, b in (x.split(":") for x in args.lr_steps.split(",") if x)] if args.lr_steps else []

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        if pieces:
            acc = warmup
            for n, lr in pieces:
                acc += n
                if step < acc:
                    return lr / args.lr
            return pieces[-1][1] / args.lr
        prog = float(step - warmup) / float(max(1, total - warmup))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    step = 0
    state_p = out_dir / "student_state.pt"
    if state_p.is_file():
        # mmap: the 12 GB state must not pass through host RAM (23 GB boxes ran out of memory here).
        s = torch.load(state_p, map_location=device, weights_only=False, mmap=True)
        model.load_state_dict(s["model"])
        optimizer.load_state_dict(s["optimizer"])
        # The LRs of this run's flags win over the saved ones (a resumed run may lower the peak), the
        # schedule position and the optimizer moments are kept.
        want = [g["lr"] for g in build_optimizer(model, args.lr, warm_started_v3=warm, trunk_lr_scale=args.trunk_lr_scale,
                                                 pre_head_norm_lr_scale=args.pre_head_norm_lr_scale,
                                                 selector_lr_scale=args.selector_lr_scale,
                                                 codebook_lr_scale=args.codebook_lr_scale).param_groups]
        scheduler.load_state_dict(s["scheduler"])
        step = int(s["step"])
        scheduler.base_lrs = list(want)
        for g, base in zip(optimizer.param_groups, want):
            g["initial_lr"] = base
            g["lr"] = base * lr_lambda(step)
        print(f"[student] resumed training state at step {step}", flush=True)
    if args.compile_student:
        for lyr in model.layers:
            for attr in ("gdn_attn", "attention_conv", "self_attn", "mlp", "mlp_conv"):
                subm = getattr(lyr, attr, None)
                if subm is not None:
                    subm.forward = torch.compile(subm.forward, dynamic=True)

    island = None
    if args.island_store:
        from myron.tether import islands as isl

        island = isl.IslandClient(isl.open_store(args.island_store), args.island_id or student_id,
                                  delta_dtype=torch.bfloat16 if args.island_delta_dtype == "bf16" else torch.float32,
                                  wait_seconds=args.island_wait_seconds, bootstrap=args.island_bootstrap,
                                  cache_dir=out_dir / "island-cache")
        if step > 0:
            # Resumed from our own state: push what we learned since the last push, then pull.
            print(f"[island] {island.island} rejoined: {json.dumps(island.rejoin(model, step, args.island_merge_tokens_per_step))}", flush=True)
        else:
            v = island.join(model)
            print(f"[island] {island.island} joined at global v{v}", flush=True)

    def save_state() -> None:
        tmp = state_p.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "step": step}, tmp)
        os.replace(tmp, state_p)

    k_blk = cfg.default_block_size
    best = -1.0
    grad_accum = max(1, args.grad_accum_steps)
    pending: list[tuple] = []
    micro = 0
    lk_alpha: torch.Tensor | None = None  # running acceptance per draft position (LK's lam)
    tok_acc = anc_acc = 0
    kept_acc = []

    t_run = time.perf_counter()
    tot_tok = tot_anchor = 0
    compute_s = 0.0
    def attention_kwargs(b: dict[str, Any]) -> dict[str, Any]:
        if cfg.cross_reader == "glimmer":  # per-layer masks: the target's own window on local layers, whole context on global
            return {"bool_attn_mask": model.build_layer_masks(b["anchors"], b["max_l"], k_blk, ctx_valid_mask=b["ctx_valid"])}
        if args.attn == "flex":
            return {"bool_attn_mask": None, "flex_fn": flex_fn(),
                    "flex_block_mask": make_flex(b["anchors"], b["ctx_valid"], k_blk, cfg.kv_window_size, cfg.kv_sink_tokens)}
        return {"bool_attn_mask": model.build_window_bool_mask(b["anchors"], b["max_l"], block_size=k_blk,
                                                               ctx_valid_mask=b["ctx_valid"])}

    if args.attn == "flex" and val and cfg.cross_reader != "glimmer":
        # The block-sparse path must give the dense path's loss: check once on a slice of a validation row.
        _meta0, t0v = st.decode_record(Path(val[0]).read_bytes())
        t0v = convert_record(t0v)
        tv = split_anchors(st.split_record(t0v, 1)[0], 16)[0]
        b = st.assemble_batch(tv, embed_weight=emb, lm_head_weight=head, teacher_top_k=cfg.teacher_top_k,
                              block_size=k_blk, device=device, eos_id=int(cfg.eos_token_id))
        losses = []
        model.eval()
        for mode in ("sdpa", "flex"):
            args.attn = mode
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                bh, dl, uu = model.forward_training(
                    b["bonus_emb"], b["anchor_hidden"], b["kv_padded"], b["anchors"], b["prefix_emb"],
                    bonus_ple_emb=None, prefix_ple_embs=None, use_dagger=False, bonus_ids=b["bonus_ids"],
                    prev2_ids=b["prev2_ids"], prev1_ids=b["prev1_ids"], embed_weight=emb, lm_head_weight=head,
                    ple_lookup_fn=lambda *a: None, gdn_states=None, block_size=k_blk, **attention_kwargs(b))
                lv, _ = compute_dpace_tether_loss(
                    bh, dl, b["teacher_mixed_h"], b["target_top_ids"], b["target_top_lp"], head, b["valid_mask"],
                    u_slots=uu, bonus_ids=b["bonus_ids"], teacher_prefix_ids=b["prefix_ids"],
                    shortlist_k=cfg.shortlist_k, base_loss_share=cfg.base_loss_share,
                    survival_floor=cfg.dpace_survival_floor, feedback_from_slot0=cfg.feedback_from_slot0,
                    slot0_weight_boost=cfg.slot0_weight_boost, inject_missing_gt=False)
            losses.append(float(lv))
        model.train()
        print(f"[student] attention check: sdpa loss {losses[0]:.5f} flex loss {losses[1]:.5f}", flush=True)
        # A wrong mask moves the loss by far more than BF16 noise between the two kernels (0.04-0.7%
        # measured on trained weights over 16 anchors); 2% catches the former, tolerates the latter.
        if abs(losses[0] - losses[1]) > 2e-2 * max(1.0, abs(losses[0])):
            raise SystemExit("flex attention disagrees with the dense mask; run with --attn sdpa")
        del b

    def eval_all():
        """Validation under the training teacher map, the served one, or both (served first when both)."""
        modes = {"train": [("", TR)], "served": [("", SERVED)], "both": [("", SERVED), ("raw_teacher_", (1.0, 0.0))]}
        out = None
        for tag, tl in modes[args.eval_teacher]:
            vs_ = evaluate_records(model, val, cfg, device, emb, head, attention_kwargs, teacher_logit=tl)
            if out is None:
                out = vs_
            else:
                out[tag + "overall_expected_tokens_per_cycle"] = vs_["overall_expected_tokens_per_cycle"]
                out[tag + "overall_alpha"] = vs_["overall_alpha"]
        return out

    if args.eval_at_start and val:
        t_e = time.perf_counter()
        vs = eval_all()
        print(f"[VAL step {step} start] {json.dumps(vs)} ({time.perf_counter() - t_e:.0f}s)", flush=True)
        if args.eval_only:
            if island is not None:
                print(f"[VAL is of global v{island.base_version}]", flush=True)
            feed.close()
            return

    def micro_batches():
        """Yield (record to ack when its last piece is used, domains, piece). Pieces (one row's anchor
        group) of --mix-records records are shuffled together, so an optimizer step sees many rows."""
        mix_rng = random.Random(args.seed + 1)
        buf: list = []
        left: dict[int, int] = {}
        items: dict[int, tuple] = {}

        def drain(final: bool):
            mix_rng.shuffle(buf)
            while buf:
                key, doms, q, first = buf.pop()
                left[key] -= 1
                done = items.pop(key) if left[key] == 0 else None
                yield done, doms, q, first

        for item in feed:
            _, _seq, meta, t = item
            t = convert_record(t)
            key = id(item)
            items[key] = item
            row0 = 0
            n_pieces = 0
            for p in st.split_record(t, args.student_rows):
                n = int(p["lengths"].numel())
                doms = meta["domains"][row0 : row0 + n]
                row0 += n
                if args.row_anchors:
                    # each pass: a fresh random subset of each row's anchors (the owner's 112 anchors per row)
                    m_all = int(p["anchors"].shape[1])
                    for rep in range(max(1, args.record_repeats)):
                        sel = torch.randperm(m_all)[: min(args.row_anchors, m_all)].sort().values
                        q = {**p, "anchors": p["anchors"][:, sel], "valid": p["valid"][:, sel]}
                        buf.append((key, doms, q, rep == 0))
                        n_pieces += 1
                    continue
                for jj, q in enumerate(split_anchors(p, args.student_anchors)):
                    buf.append((key, doms, q, jj == 0))
                    n_pieces += 1
            left[key] = n_pieces
            if len(items) >= max(1, args.mix_records):
                yield from drain(False)
        yield from drain(True)

    if os.environ.get("TETHER_NAN_HOOKS"):
        # diagnosis: stop at the first module whose output is not finite, printing where and the input range
        def _nan_hook(name):
            def hook(mod, inp, out):
                o = out[0] if isinstance(out, (tuple, list)) else out
                if torch.is_tensor(o) and o.is_floating_point() and not bool(torch.isfinite(o).all()):
                    ins = [float(x.detach().float().abs().max()) for x in inp if torch.is_tensor(x) and x.is_floating_point()]
                    w = {n: float(p.detach().float().abs().max()) for n, p in mod.named_parameters(recurse=False)}
                    print(f"[nan] first non-finite output at {name} ({type(mod).__name__}); input absmax {ins}; weights absmax {w}", flush=True)
                    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, os.environ["TETHER_NAN_HOOKS"])
                    raise SystemExit(7)
            return hook
        for _n, _m in model.named_modules():
            _m.register_forward_hook(_nan_hook(_n))

    prof = None
    if args.profile_micro:
        from torch.profiler import ProfilerActivity, profile, schedule

        prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                       schedule=schedule(wait=args.profile_micro, warmup=2, active=6, repeat=1))
        prof.start()
    n_micro = 0
    for done_item, doms, t, first_piece in micro_batches():
        if prof is not None:
            prof.step()
            n_micro += 1
            if n_micro == args.profile_micro + 9:
                prof.stop()
                print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=25), flush=True)
                print(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=15), flush=True)
                prof = None
        t0 = time.perf_counter()
        b = st.assemble_batch(t, embed_weight=emb, lm_head_weight=head, teacher_top_k=cfg.teacher_top_k, block_size=k_blk,
                              device=device, eos_id=int(cfg.eos_token_id), teacher_logit=TR)
        if args.agree_mask != "off":
            sel = None
            if args.agree_mask == "external":
                sel = torch.tensor([str(d).startswith("x.") for d in doms], device=device)
            if sel is None or bool(sel.any()):
                kept_acc.append(st.apply_agreement_mask(b, sel))
        if args.hard_labels:
            ids = b["target_top_ids"].clone()
            ids[..., 0] = b["next_ids"]
            lp = torch.full_like(b["target_top_lp"], -1e4)
            lp[..., 0] = 0.0
            b["target_top_ids"], b["target_top_lp"] = ids, lp
        attn_kw = attention_kwargs(b)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            base_h, deltas, u = model.forward_training(
                b["bonus_emb"], b["anchor_hidden"], b["kv_padded"], b["anchors"], b["prefix_emb"],
                bonus_ple_emb=None, prefix_ple_embs=None, use_dagger=False, bonus_ids=b["bonus_ids"],
                prev2_ids=b["prev2_ids"], prev1_ids=b["prev1_ids"], embed_weight=emb, lm_head_weight=head,
                ple_lookup_fn=lambda *a: None, gdn_states=None, block_size=k_blk, **attn_kw)
        loss, metrics = compute_dpace_tether_loss(
            base_h, deltas, b["teacher_mixed_h"], b["target_top_ids"], b["target_top_lp"], head, b["valid_mask"],
            u_slots=u, bonus_ids=b["bonus_ids"], teacher_prefix_ids=b["prefix_ids"], candidate_selector=model.candidate_selector,
            shortlist_k=cfg.shortlist_k, base_loss_share=cfg.base_loss_share, survival_floor=cfg.dpace_survival_floor,
            feedback_from_slot0=cfg.feedback_from_slot0, slot0_weight_boost=cfg.slot0_weight_boost, inject_missing_gt=True,
            logit_chunk_anchors=args.logit_chunk_anchors, lk_eta=args.lk_eta, lk_alpha=lk_alpha,
            student_logit=ST, teacher_logit=TR, hidden_l1_weight=0.0 if args.hard_labels else args.hidden_l1)
        a_now = torch.tensor(metrics["alpha_slots"])
        lk_alpha = a_now if lk_alpha is None else 0.9 * lk_alpha + 0.1 * a_now
        (loss / float(grad_accum)).backward()
        del b, base_h, deltas, u
        micro += 1
        if done_item is not None:
            pending.append(done_item)
        if first_piece:  # a row's tokens count once, not once per anchor group
            tok_acc += int(t["tokens"].numel())
        anc_acc += int(t["anchors"].numel())
        if micro < grad_accum:
            compute_s += time.perf_counter() - t0
            continue
        micro = 0
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        if math.isfinite(gnorm):
            optimizer.step()
        else:
            n_skipped = globals().setdefault("_NONFINITE_SKIPS", [0])
            n_skipped[0] += 1
            print(f"[student] non-finite grad norm: update skipped ({n_skipped[0]} so far)", flush=True)
            if os.environ.get("TETHER_NAN_HOOKS") and n_skipped[0] == 1:
                badp = [n for n, p in model.named_parameters() if p.grad is not None and not bool(torch.isfinite(p.grad).all())]
                print(f"[nan] params with non-finite grads ({len(badp)}): {badp[:40]}", flush=True)
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, os.environ["TETHER_NAN_HOOKS"])
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        step += 1
        torch.cuda.synchronize(device)
        compute_s += time.perf_counter() - t0
        for it in pending:
            feed.ack(it)
        pending.clear()
        tot_tok += tok_acc
        tot_anchor += anc_acc
        if island is not None:
            island.note(tok_acc)
        tok_acc = anc_acc = 0
        if step <= 5 or step % 25 == 0:
            el = time.perf_counter() - t_run
            fs = feed.stats
            kept = sum(kept_acc) / len(kept_acc) if kept_acc else 1.0
            kept_acc.clear()
            print(f"[step {step}] loss={metrics['loss']:.4f} base={metrics['base_kl']:.4f} cond={metrics['cond_kl']:.4f} "
                  f"s0={metrics['slot0_acc']:.3f} s1={metrics['slot1_acc']:.3f} exp_tok={metrics['expected_tokens_per_cycle']:.3f} "
                  f"gnorm={gnorm:.3f} lr={scheduler.get_last_lr()[0]:.2e} | consumed tok/s={tot_tok / el:,.0f} anchors/s={tot_anchor / el:,.0f} "
                  f"alpha=[{','.join(f'{x:.2f}' for x in (lk_alpha.tolist() if lk_alpha is not None else []))}] busy={compute_s / el:.0%} wait={fs['wait_s']:.0f}s in={fs['bytes'] / el / 1e6:.1f} MB/s agree_kept={kept:.2f} "
                  f"mem={torch.cuda.max_memory_allocated(device) / 2**30:.1f}GiB", flush=True)
        if island is not None:
            # Syncs run in the background; a newer global lands on top of the progress made meanwhile.
            r = island.finish_async(model)
            if r is not None:
                print(f"[island] step {step}: {json.dumps(r)}", flush=True)
                if args.eval_on_pull and r.get("pulled") is not None and val:
                    # The weights are the new global plus the few steps made while the sync ran: the
                    # closest look at the global this island gets without a pause.
                    vs = eval_all()
                    print(f"[VAL global v{r['pulled']} at step {step}] {json.dumps(vs)}", flush=True)
            if island.due(args.island_sync_steps, args.island_sync_seconds) and island.sync_async(
                    model, step, {"tok_s": round(tot_tok / (time.perf_counter() - t_run))}):
                print(f"[island] step {step}: pushing delta {island.seq - 1} (base v{island.base_version})", flush=True)
        if args.save_every and step % args.save_every == 0:
            save_state()
        if args.ckpt_every and step % args.ckpt_every == 0:
            save_tether_checkpoint(model, out_dir / f"step-{step}", step, None)
        if args.eval_every and step % args.eval_every == 0 and val:
            vs = eval_all()
            print(f"[VAL step {step}] {json.dumps(vs)}", flush=True)
            save_tether_checkpoint(model, out_dir / "latest", step, vs)
            if vs["overall_expected_tokens_per_cycle"] >= best:
                best = vs["overall_expected_tokens_per_cycle"]
                save_tether_checkpoint(model, out_dir / "best", step, vs)
        if step >= args.max_steps:
            break
        if args.stop_file and os.path.exists(args.stop_file):
            print(f"[student] {args.stop_file} exists: saving state at step {step} and yielding the GPU", flush=True)
            break
    if args.save_every:
        save_state()
    save_tether_checkpoint(model, out_dir / "last", step, None)
    feed.close()
    print(f"[student] DONE {step} steps, {tot_tok:,} tokens, best val {best:.3f}", flush=True)


if __name__ == "__main__":
    main()
