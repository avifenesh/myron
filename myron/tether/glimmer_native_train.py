"""Train the Glimmer-native Tether from records with gn_* fields (a spool written by the teacher worker
with --glimmer-native), and validate it on validation records with the same fields.

    python -m myron.tether.glimmer_native_train --spool /data/spool --val /data/spool/val \
        --model-path q24-affine --output-dir out --max-tokens 10000000

Tokens are counted as the baseline student counts them (every token of every row a record holds), so a
run here and a baseline student run over the same spool compare at equal training tokens.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch

from myron.tether import stream as st
from myron.tether.glimmer_native import (
    GlimmerNativeConfig,
    GlimmerNativeDrafter,
    agreement_mask,
    draft_forward,
    eval_row,
    has_native,
    native_loss,
    record_rows,
    take_anchors,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spool", action="append", default=[])
    ap.add_argument("--val", default="", help="validation records directory (default: SPOOL/val)")
    ap.add_argument("--frozen", default="", help="target embedding + head (default: SPOOL/frozen.safetensors)")
    ap.add_argument("--model-path", required=True, help="Glimmer checkpoint (myron affine 4-bit or BF16) for layers 48-51")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--adapter-lr-scale", type=float, default=1.0)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=4000, help="LR schedule length (optimizer steps)")
    ap.add_argument("--max-tokens", type=int, default=0, help="stop after this many row tokens (0: the whole spool)")
    ap.add_argument("--anchors", type=int, default=128, help="anchors per micro-batch")
    ap.add_argument("--grad-accum-steps", type=int, default=8)
    ap.add_argument("--depth", type=int, default=8, help="training rollout depth (draft steps)")
    ap.add_argument("--eval-depth", type=int, default=8)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-at-start", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--val-rows", type=int, default=0, help="validate on the first N rows only (0: all)")
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--resume-from", default="")
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--adapter-dim", type=int, default=2048)
    ap.add_argument("--adapter-blocks", type=int, default=2)
    ap.add_argument("--hidden-weights", default="1.0,0.25,0.25,0.25,0.25")
    ap.add_argument("--lk-eta", type=float, default=0.0, help="LK hybrid KL/TV output loss (0: KL)")
    ap.add_argument("--feed", default="", help="teacher URL (HTTP claim/ack, token in TETHER_STREAM_TOKEN) instead of --spool")
    ap.add_argument("--feed-streams", type=int, default=8)
    ap.add_argument("--val-clean", default="", help="second validation dir (rows whose conversations no training spool holds)")
    ap.add_argument("--student-id", default="gnative")
    ap.add_argument("--epochs", type=int, default=1, help="passes over the spools (records reshuffled each pass)")
    ap.add_argument("--anchors-per-row", type=int, default=0, help="random anchors per row per pass (0: all)")
    ap.add_argument("--exclude-domains", default="", help="comma-separated domain prefixes left out of training (e.g. x.)")
    ap.add_argument("--eval-each-epoch", action="store_true")
    ap.add_argument("--train-eval-records", type=int, default=0, help="also report the metric on the first N training records")
    ap.add_argument("--block", action="store_true", help="block-parallel drafter (all K slots in one pass)")
    ap.add_argument("--ar-head", action="store_true", help="with --block: light autoregressive head across the slots")
    ap.add_argument("--ar-dim", type=int, default=1536)
    ap.add_argument("--ar-heads", type=int, default=12)
    ap.add_argument("--ar-cross", action="store_true", help="AR head layers attend the trunk states and the layer-50 K/V")
    ap.add_argument("--two-pass", action="store_true", help="block: slot 0 alone, then slots 1..K-1 with slot 0's token")
    ap.add_argument("--conf-head", action="store_true", help="with --ar-head: per-slot acceptance confidence head")
    ap.add_argument("--slot-decay", type=float, default=0.0, help="fixed slot weights decay**s instead of the survival weights")
    ap.add_argument("--ar-layers", type=int, default=2)
    ap.add_argument("--raw-logits", action="store_true", help="distill raw lm_head scores (before 2026-12-23 runs)")
    ap.add_argument("--eval-every-tokens", type=int, default=0, help="validate every N row tokens (overrides --eval-every)")
    ap.add_argument("--init-from", default="", help="trainable weights to start from (fresh optimizer and schedule)")
    ap.add_argument("--no-lora", action="store_true", help="adapter only (layers 48-51 exactly the target's)")
    ap.add_argument("--parity-only", type=int, default=0,
                    help="check that the frozen layers reproduce the target's final hidden on N validation rows, then exit")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=20261223)
    return ap


def evaluate(model, val_files, emb, head, cfg, depth, device, max_rows=0, anchors_per_row=0, skip_domains=()):
    model.eval()
    dom: dict[str, dict[str, float]] = {}
    conf_tot: dict[int, list] = {}
    n = 0
    t0 = time.perf_counter()
    for f in val_files:
        meta, t = st.decode_record(Path(f).read_bytes())
        if not has_native(t):
            raise SystemExit(f"{f}: no gn_* fields (re-capture validation with --glimmer-native)")
        for row in record_rows(t, meta, device, cfg.block_size):
            if skip_domains and row.domain.startswith(tuple(skip_domains)):
                continue
            if anchors_per_row and row.anchors.shape[0] > anchors_per_row:
                g = torch.Generator().manual_seed(len(row.tokens))
                row = take_anchors(row, torch.randperm(row.anchors.shape[0], generator=g)[:anchors_per_row].sort().values.to(device))
            r = eval_row(model, row, emb, head, depth)
            s = dom.setdefault(row.domain, {"n": 0, "exp_tok": 0.0, "k4": 0.0, "s0": 0.0, "s1": 0.0})
            s["n"] += 1
            s["exp_tok"] += r["exp_tok"]
            s["k4"] += r.get("exp_tok_k4", 0.0)
            s["s0"] += r["slot_acc"][0]
            s["s1"] += r["slot_acc"][1] if len(r["slot_acc"]) > 1 else 0.0
            for sl, (pc_, hit_, nv_) in (r.get("conf") or {}).items():
                c_ = conf_tot.setdefault(int(sl), [0.0, 0.0, 0])
                c_[0] += pc_
                c_[1] += hit_
                c_[2] += nv_
            slots = s.setdefault("slots", [0.0] * len(r["slot_acc"]))
            for j, v in enumerate(r["slot_acc"]):
                slots[j] += v
            n += 1
            if max_rows and n >= max_rows:
                break
        if max_rows and n >= max_rows:
            break
    model.train()
    out = {"rows": n, "seconds": round(time.perf_counter() - t0, 1), "by_domain": {}}
    for d, s in sorted(dom.items()):
        k = max(1, s["n"])
        out["by_domain"][d] = {"count": s["n"], "expected_tokens_per_cycle": round(s["exp_tok"] / k, 3),
                               "exp_tok_k4": round(s["k4"] / k, 3), "slot0_acc": round(s["s0"] / k, 4),
                               "slot1_acc": round(s["s1"] / k, 4)}
    out["overall_expected_tokens_per_cycle"] = round(sum(s["exp_tok"] for s in dom.values()) / max(1, n), 3)
    out["overall_exp_tok_k4"] = round(sum(s["k4"] for s in dom.values()) / max(1, n), 3)
    if conf_tot:  # calibration: mean predicted acceptance vs actual, per slot (anchor-weighted)
        out["conf_calibration"] = {str(sl): {"predicted": round(v[0] / max(1, v[2]), 4), "actual": round(v[1] / max(1, v[2]), 4)}
                                   for sl, v in sorted(conf_tot.items())}
    k = max((len(s.get("slots", [])) for s in dom.values()), default=0)
    out["overall_slot_acc"] = [round(sum(s["slots"][j] for s in dom.values() if "slots" in s) / max(1, n), 4) for j in range(k)]
    return out


def main() -> None:
    args = build_parser().parse_args()
    from safetensors.torch import load_file, save_file

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spool0 = Path(args.spool[0]) if args.spool else None
    frozen = Path(args.frozen) if args.frozen else spool0 / "frozen.safetensors"
    vdir = Path(args.val) if args.val else spool0 / "val"
    if args.feed and not args.frozen:
        raise SystemExit("--feed needs --frozen (the target embedding + head)")
    val_files = sorted(vdir.glob("rec-*.ttr"))
    fz = load_file(str(frozen), device=str(device))
    emb, head = fz["embed"], fz["lm_head"]

    cfg = GlimmerNativeConfig(lora_rank=0 if args.no_lora else args.lora_rank, adapter_dim=args.adapter_dim,
                              adapter_blocks=args.adapter_blocks, train_depth=args.depth,
                              hidden_loss_weights=tuple(float(x) for x in args.hidden_weights.split(",")),
                              lk_eta=args.lk_eta, served_logits=not args.raw_logits,
                              draft_mode="block" if args.block else "sequential", block_size=args.depth,
                              ar_head=args.ar_head, ar_dim=args.ar_dim, ar_layers=args.ar_layers, conf_head=args.conf_head,
                              ar_heads=args.ar_heads, ar_cross=args.ar_cross, two_pass=args.two_pass,
                              slot_weighting="decay" if args.slot_decay > 0 else "survival", slot_decay=args.slot_decay or 0.8)
    if args.resume_from and (Path(args.resume_from) / "config.json").is_file():
        cfg = GlimmerNativeConfig.from_dict(json.loads((Path(args.resume_from) / "config.json").read_text()))
    model = GlimmerNativeDrafter(cfg, args.model_path, device)
    if args.init_from:
        model.load_trainable(load_file(str(Path(args.init_from) / "model.safetensors"), device=str(device)))
        print(f"[gnative] init from {args.init_from}", flush=True)
    if args.resume_from:
        model.load_trainable(load_file(str(Path(args.resume_from) / "model.safetensors"), device=str(device)))
    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=1))
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[gnative] trainable {n_tr / 1e6:.1f}M params; mirror layers {cfg.mirror_layers} lora r={cfg.lora_rank} "
          f"adapter {cfg.adapter_dim}x{cfg.adapter_blocks}; depth {args.depth}; val files {len(val_files)}", flush=True)

    if args.parity_only:
        from myron.tether.glimmer_native import parity_row

        n, agg_p = 0, {"cos": 0.0, "greedy_agree": 0.0}
        for f in val_files:
            meta, t = st.decode_record(Path(f).read_bytes())
            for row in record_rows(t, meta, device, cfg.block_size):
                r = parity_row(model, row, head)
                print(f"[gnative] parity {f.name} {row.domain}: {r}", flush=True)
                agg_p["cos"] += r["cos"]
                agg_p["greedy_agree"] += r["greedy_agree"]
                n += 1
                if n >= args.parity_only:
                    break
            if n >= args.parity_only:
                break
        print(f"[gnative] parity mean over {n} rows: cos={agg_p['cos'] / n:.5f} greedy_agree={agg_p['greedy_agree'] / n:.4f}", flush=True)
        return
    if args.eval_at_start or args.eval_only:
        vs = evaluate(model, val_files, emb, head, cfg, args.eval_depth, device, args.val_rows)
        print(f"[gnative] val step 0: {json.dumps(vs)}", flush=True)
        (out_dir / "val-step0.json").write_text(json.dumps(vs, indent=1))
        if args.eval_only:
            return

    lora = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]
    adapter = [p for n, p in model.named_parameters() if p.requires_grad and "lora_" not in n]
    opt = torch.optim.AdamW([{"params": lora, "lr": args.lr}, {"params": adapter, "lr": args.lr * args.adapter_lr_scale}],
                            betas=(0.9, 0.95), weight_decay=0.0)
    total, warm = max(1, args.max_steps), max(1, args.warmup_steps)

    def lr_lambda(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        prog = min(1.0, (step - warm) / max(1, total - warm))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    if args.feed:
        feed = st.HttpFeed([args.feed], student=args.student_id, streams=args.feed_streams, prefetch=3,
                           token=os.environ.get("TETHER_STREAM_TOKEN", ""))
        n_files = 0
    else:
        feed = st.SpoolFeed(args.spool, epochs=args.epochs, seed=args.seed, prefetch=2)
        n_files = len(feed.files)
    step, micro, tokens, anchors_done, t_start = 0, 0, 0, 0, time.perf_counter()
    agg: dict[str, float] = {}
    log_path = out_dir / "train.jsonl"
    best = -1.0
    next_eval = args.eval_every_tokens
    gen = torch.Generator().manual_seed(args.seed)
    skip = tuple(p for p in args.exclude_domains.split(",") if p)
    train_eval_files = sorted(Path(args.spool[0]).glob("rec-*.ttr"))[: args.train_eval_records] if args.spool else []

    def save(tag: str) -> None:
        save_file(model.trainable_state_dict(), str(out_dir / f"{tag}.safetensors.part"))
        os.replace(out_dir / f"{tag}.safetensors.part", out_dir / f"{tag}.safetensors")

    def validate(tag: str) -> None:
        nonlocal best
        vs = evaluate(model, val_files, emb, head, cfg, args.eval_depth, device, args.val_rows)
        vs.update(step=step, tokens=tokens, anchors=anchors_done, tag=tag)
        if args.val_clean:
            vc = evaluate(model, sorted(Path(args.val_clean).glob("rec-*.ttr")), emb, head, cfg, args.eval_depth, device)
            vs["clean"] = {k: vc[k] for k in ("rows", "overall_expected_tokens_per_cycle", "overall_exp_tok_k4", "overall_slot_acc", "conf_calibration") if k in vc}
        if train_eval_files:  # the same metric on training rows (overfitting check)
            tr = evaluate(model, train_eval_files, emb, head, cfg, args.eval_depth, device, 0, anchors_per_row=32,
                          skip_domains=skip)
            vs["train_rows_expected_tokens_per_cycle"] = tr["overall_expected_tokens_per_cycle"]
            vs["train_rows_exp_tok_k4"] = tr["overall_exp_tok_k4"]
        print(f"[gnative] val {tag}: {json.dumps(vs)}", flush=True)
        with open(out_dir / "val.jsonl", "a") as fh:
            fh.write(json.dumps(vs) + "\n")
        if vs["overall_expected_tokens_per_cycle"] > best:
            best = vs["overall_expected_tokens_per_cycle"]
            save("best")

    n_rec = 0
    for item in feed:
        _, _, meta, t = item
        if not has_native(t):
            raise SystemExit("record without gn_* fields: the spool was written without --glimmer-native")
        n_rec += 1
        rows = [r for r in record_rows(t, meta, device, cfg.block_size) if not (skip and r.domain.startswith(skip))]
        tokens += int(sum(r.tokens.shape[0] for r in rows))
        work = []
        for row in rows:
            m = row.anchors.shape[0]
            perm = torch.randperm(m, generator=gen).to(device)
            if args.anchors_per_row:
                perm = perm[: args.anchors_per_row]
            for c0 in range(0, perm.numel(), args.anchors):
                sel = perm[c0 : c0 + args.anchors].sort().values
                work.append((row, sel))
        random.shuffle(work)
        for row, sel in work:
            sub = agreement_mask(cfg, take_anchors(row, sel), head)
            if not bool(sub.valid[:, 0].any()):
                continue
            out = draft_forward(model, sub, emb, args.depth, want_teacher_states=True)
            loss, m = native_loss(model, sub, out, head)
            (loss / args.grad_accum_steps).backward()
            anchors_done += int(sel.numel())
            for k, v in m.items():
                agg[k] = agg.get(k, 0.0) + v
            micro += 1
            if micro % args.grad_accum_steps:
                continue
            gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 25 == 0:
                el = time.perf_counter() - t_start
                n = args.grad_accum_steps * 25
                rec = {k: round(v / n, 4) for k, v in agg.items()}
                rec.update(step=step, tokens=tokens, anchors=anchors_done, tok_s=round(tokens / el),
                           anchors_s=round(anchors_done / el), gnorm=round(float(gn), 3), lr=sched.get_last_lr()[0],
                           mem_gib=round(torch.cuda.max_memory_allocated() / 2**30, 1))
                print(f"[gnative] {json.dumps(rec)}", flush=True)
                with open(log_path, "a") as fh:
                    fh.write(json.dumps(rec) + "\n")
                agg = {}
            if args.save_every and step % args.save_every == 0:
                save("model")
            if args.eval_every_tokens and tokens >= next_eval:
                next_eval = tokens + args.eval_every_tokens
                validate(f"step {step}")
            elif not args.eval_every_tokens and not args.eval_each_epoch and args.eval_every and step % args.eval_every == 0:
                validate(f"step {step}")
        feed.ack(item)
        if args.eval_each_epoch and n_files and n_rec % n_files == 0:
            validate(f"epoch {n_rec // n_files}")
        if args.max_tokens and tokens >= args.max_tokens:
            break
    save("model")
    vs = evaluate(model, val_files, emb, head, cfg, args.eval_depth, device, args.val_rows)
    vs.update(step=step, tokens=tokens, final=True)
    print(f"[gnative] val final: {json.dumps(vs)}", flush=True)
    with open(out_dir / "val.jsonl", "a") as fh:
        fh.write(json.dumps(vs) + "\n")


if __name__ == "__main__":
    main()
