#!/usr/bin/env python3
"""Score Muse Glimmer vision towers against the BF16 tower on a held-out image panel.

  features DIR --panel P --out F.safetensors
      run DIR's vision encoder (an MLX build, a vision-only overlay or the BF16 release) over the panel;
      saves the tower output and the embeddings the language model reads, per image
  cmp-features REF.safetensors CAND.safetensors --panel P --out R.json
      cosine and relative error per image (tower output and embeddings), mean and worst, per source
  answers LM_DIR REF_FEATURES --panel P --out A.json
      the language model's greedy answer to each image + question, from the reference features
      (the BF16 release is read one layer at a time; every prompt keeps its own cache)
  hidden LM_DIR FEATURES ANSWERS --out H.safetensors [--lm-kind bf16|mlx]
      teacher-forced pass over prompt + answer with these features; final hidden states at the answer positions
  cmp-logits LM_DIR REF_H CAND_H --out R.json
      KL(ref || cand), top-1 agreement and answer perplexity per image, per source and overall
  card RESULT.json
      pass/fail of ~/models/glimmer15/vision_test.py answers (text, colors, positions)
  table R1.json [R2.json ...]
      one line per candidate from cmp-features / cmp-logits reports

Run with the serving engine's Python and PYTHONPATH at the Myron checkout. Prompts use the model's chat
template with reasoning low and a fixed date, and open the assistant's final channel (to=user), so the
answer tokens are about the image. Images are capped at --max-image-tokens merged tokens (default 1024).
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from glimmer_gate import KINDS, engine, filled  # noqa: E402

from myron.quant.glimmer import receipt_path  # noqa: E402
from myron.quant.glimmer_vision_mlx import Encoder, panel, processor  # noqa: E402

LMP = "model.language_model."
DATE = "2026-12-22"
STOP = ("<|eot|>", "<|eom|>", "<|return|>", "<|end|>")


def run_features(args):
    proc = processor(args.dir, args.max_image_tokens)
    enc = Encoder(args.dir, args.dtype)
    rows = panel(args.panel)
    out, grids, started = {}, {}, time.time()
    for row in rows:
        p = proc([str(row["path"])])
        tower, embed = enc.encode(p["pixel_values"], p["image_grid_thw"])
        mx.eval(tower, embed)
        out[row["id"] + ".tower"] = tower
        out[row["id"] + ".embed"] = embed
        grids[row["id"]] = p["image_grid_thw"].tolist()[0]
    mx.save_safetensors(args.out, out, metadata={"dir": receipt_path(args.dir), "grids": json.dumps(grids),
                                                 "max_image_tokens": str(args.max_image_tokens),
                                                 "dtype": args.dtype or "bfloat16",
                                                 "quantized_modules": str(len(enc.quantized))})
    print(json.dumps({"out": args.out, "images": len(rows), "seconds": round(time.time() - started, 1),
                      "peak_gib": round(mx.get_peak_memory() / 2**30, 2)}))


def _per_image(a, b):
    a, b = a.astype(np.float64), b.astype(np.float64)
    cos = np.sum(a * b, -1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-30)
    return {"cos_mean": float(cos.mean()), "cos_min_token": float(cos.min()),
            "rel_err": float(np.linalg.norm(a - b) / np.linalg.norm(a))}


def _agg(rows, keys):
    out = {"images": len(rows)}
    for key in keys:
        values = np.array([r[key] for r in rows])
        low = "cos" in key  # cosine: lower is worse; errors: higher is worse
        out[key] = {"mean": float(values.mean()), "worst": float(values.min() if low else values.max()),
                    "worst_image": rows[int(np.argmin(values) if low else np.argmax(values))]["id"]}
    return out


def run_cmp_features(args):
    ref, meta_r = mx.load(args.ref, return_metadata=True)
    got, meta_g = mx.load(args.cand, return_metadata=True)
    rows = []
    for row in panel(args.panel):
        r = {"id": row["id"], "source": row["source"]}
        for part in ("tower", "embed"):
            a = np.array(ref[f"{row['id']}.{part}"].astype(mx.float32))
            b = np.array(got[f"{row['id']}.{part}"].astype(mx.float32))
            r.update({f"{part}_{k}": v for k, v in _per_image(a, b).items()})
        rows.append(r)
    keys = [f"{p}_{k}" for p in ("tower", "embed") for k in ("cos_mean", "rel_err")]
    report = {"reference": meta_r.get("dir"), "candidate": meta_g.get("dir"), "all": _agg(rows, keys),
              "sources": {s: _agg([r for r in rows if r["source"] == s], keys)
                          for s in dict.fromkeys(r["source"] for r in rows)}, "images": rows}
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report["all"][k] for k in keys}))


class Prompts:
    """Token ids of each panel prompt with the image tokens in place."""

    def __init__(self, model_dir):
        from tokenizers import Tokenizer
        from transformers import AutoTokenizer
        self.template = AutoTokenizer.from_pretrained(str(model_dir))
        self.tok = Tokenizer.from_file(str(Path(model_dir) / "tokenizer.json"))
        self.stop = {self.tok.token_to_id(t) for t in STOP if self.tok.token_to_id(t) is not None}
        self.patch = self.tok.token_to_id("<|patch|>")

    def ids(self, question, image_tokens):
        text = self.template.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}],
            tokenize=False, add_generation_prompt=True, reasoning_effort="low")
        text = re.sub(r"Current date: \d{4}-\d{2}-\d{2}", f"Current date: {DATE}", text)
        if text.count("<|patch|>") != 1:
            raise ValueError("the template did not place one image")
        text = text.replace("<|patch|>", "<|image_start|>" + "<|patch|>" * image_tokens + "<|image_end|>")
        ids = self.tok.encode(text + " to=user<|message|>", add_special_tokens=False).ids
        if ids.count(self.patch) != image_tokens:
            raise ValueError("image tokens did not survive tokenization")
        return np.array(ids, np.int32)


class LM:
    """The language model of LM_DIR, one decoder layer in memory at a time."""

    def __init__(self, kind, root):
        self.language, TextConfig = engine()
        self.cfg = TextConfig.from_dict(json.loads((Path(root) / "config.json").read_text())["text_config"])
        self.source = KINDS[kind](root)
        cfg = self.cfg
        self.emb = filled(self.source, nn.Embedding(cfg.vocab_size, cfg.hidden_size), LMP + "embed_tokens.")
        self.final = filled(self.source, nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps), LMP + "norm.")
        mx.eval(self.emb.parameters(), self.final.parameters())
        self.enorm = self.language.RMSNormNoScale(cfg.rms_norm_eps)
        self.patch = None

    def embed(self, ids, features=None, patch=None):
        h = self.enorm(self.emb(mx.array(ids)[None]))
        if features is not None:
            where = np.nonzero(ids == patch)[0]
            if where.size != features.shape[0] or not np.array_equal(where, np.arange(where[0], where[0] + where.size)):
                raise ValueError("image tokens and features do not match")
            h = mx.concatenate([h[:, :where[0]], features.astype(h.dtype)[None], h[:, where[-1] + 1:]], axis=1)
        return h

    def layers(self):
        for i in range(self.cfg.num_hidden_layers):
            layer = filled(self.source, self.language.DecoderLayer(self.cfg, i), f"{LMP}layers.{i}.")
            mx.eval(layer.parameters())
            yield i, layer
            del layer
            mx.clear_cache()

    def mask(self, h, cache, sliding):
        if sliding:
            return self.language.create_attention_mask(h, cache, window_size=self.cfg.sliding_window)
        return self.language.create_attention_mask(h, cache)


def _head(kind, root, cfg):
    head = filled(KINDS[kind](root), nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False), "lm_head.")
    mx.eval(head.parameters())
    return head


def _logp(head, cfg, h):
    z = head(h.astype(mx.float32)).astype(mx.float32) * cfg.output_multiplier
    z = mx.tanh(z / cfg.final_logit_softcapping) * cfg.final_logit_softcapping
    return z - mx.logsumexp(z, axis=-1, keepdims=True)


def run_answers(args):
    from mlx_vlm.models.cache import KVCache, RotatingKVCache
    prompts = Prompts(args.lm_dir)
    feats = mx.load(args.features)
    lm = LM(args.lm_kind, args.lm_dir)
    head = _head(args.lm_kind, args.lm_dir, lm.cfg)
    rows = panel(args.panel)
    sliding = [t == "sliding_attention" for t in lm.cfg.layer_types]
    full_idx, slide_idx = sliding.index(False), sliding.index(True)
    state = []
    for row in rows:
        f = feats[row["id"] + ".embed"]
        ids = prompts.ids(row["question"], f.shape[0])
        state.append({"id": row["id"], "prompt": ids, "answer": [], "h": lm.embed(ids, f, prompts.patch),
                      "cache": [RotatingKVCache(max_size=lm.cfg.sliding_window) if s else KVCache() for s in sliding]})
    started = time.time()
    for step in range(args.max_new):
        live = [s for s in state if s["h"] is not None]
        if not live:
            break
        for s in live:
            s["masks"] = (lm.mask(s["h"], s["cache"][full_idx], False), lm.mask(s["h"], s["cache"][slide_idx], True))
        for i, layer in lm.layers():
            for s in live:
                s["h"] = layer(s["h"], mask=s["masks"][int(sliding[i])], cache=s["cache"][i])
                mx.eval(s["h"])
        for s in live:
            token = int(mx.argmax(_logp(head, lm.cfg, lm.final(s["h"][:, -1])), axis=-1).item())
            s["answer"].append(token)
            done = token in prompts.stop or len(s["answer"]) >= args.max_new
            s["h"] = None if done else lm.embed(np.array([token], np.int32))
            if done:
                s["cache"] = None
        print(f"step {step + 1}: {len(live)} live, {time.time() - started:.0f}s", flush=True)
    out = [{"id": s["id"], "prompt_tokens": int(s["prompt"].size), "answer_ids": s["answer"],
            "answer": prompts.tok.decode(s["answer"], skip_special_tokens=False)} for s in state]
    Path(args.out).write_text(json.dumps({"lm": {"kind": args.lm_kind, "dir": receipt_path(args.lm_dir)},
                                          "features": Path(args.features).name, "max_new": args.max_new,
                                          "answers": out}, indent=1) + "\n")
    print(json.dumps({"answers": len(out), "seconds": round(time.time() - started), "mean_tokens":
                      float(np.mean([len(o["answer_ids"]) for o in out]))}))


def run_hidden(args):
    prompts = Prompts(args.lm_dir)
    feats, meta = mx.load(args.features, return_metadata=True)
    answers = json.loads(Path(args.answers).read_text())["answers"]
    lm = LM(args.lm_kind, args.lm_dir)
    seqs, hs = [], []
    for a in answers:
        f = feats[a["id"] + ".embed"]
        ids = prompts.ids(_question(args.panel, a["id"]), f.shape[0])
        full = np.concatenate([ids, np.array(a["answer_ids"][:-1], np.int32)])
        seqs.append((a["id"], ids.size, len(a["answer_ids"])))
        hs.append(lm.embed(full, f, prompts.patch))
    started = time.time()
    for i, layer in lm.layers():
        sliding = layer.is_sliding
        for j, h in enumerate(hs):
            hs[j] = layer(h, mask=lm.mask(h, None, sliding), cache=None)
            mx.eval(hs[j])
        if (i + 1) % 13 == 0:
            print(f"layer {i + 1}/{lm.cfg.num_hidden_layers} {time.time() - started:.0f}s", flush=True)
    out = {}
    for (ident, p, n), h in zip(seqs, hs):
        out[ident] = lm.final(h[0, p - 1:p - 1 + n])
        out[ident + ".targets"] = mx.array(np.array(next(a for a in answers if a["id"] == ident)["answer_ids"],
                                                    np.int32))
    mx.save_safetensors(args.out, out, metadata={"lm_kind": args.lm_kind, "lm": receipt_path(args.lm_dir),
                                                 "features": meta.get("dir", ""), "answers": Path(args.answers).name})
    print(json.dumps({"out": args.out, "prompts": len(seqs), "seconds": round(time.time() - started),
                      "peak_gib": round(mx.get_peak_memory() / 2**30, 2)}))


_QUESTIONS = {}


def _question(panel_dir, ident):
    if panel_dir not in _QUESTIONS:
        _QUESTIONS[panel_dir] = {r["id"]: r["question"] for r in panel(panel_dir)}
    return _QUESTIONS[panel_dir][ident]


def run_cmp_logits(args):
    _, TextConfig = engine()
    cfg = TextConfig.from_dict(json.loads((Path(args.lm_dir) / "config.json").read_text())["text_config"])
    ref, meta_r = mx.load(args.ref, return_metadata=True)
    got, meta_g = mx.load(args.cand, return_metadata=True)
    head = _head(args.lm_kind, args.lm_dir, cfg)
    sources = {r["id"]: r["source"] for r in panel(args.panel)}
    rows = []
    for ident in [k for k in ref if not k.endswith(".targets")]:
        targets = ref[ident + ".targets"]
        if not mx.array_equal(targets, got[ident + ".targets"]).item():
            raise SystemExit(f"{ident}: the two runs scored different answers")
        p, q = _logp(head, cfg, ref[ident]), _logp(head, cfg, got[ident])
        kl = mx.sum(mx.exp(p) * (p - q), axis=-1)
        same = mx.argmax(p, axis=-1) == mx.argmax(q, axis=-1)
        nll_p = -mx.take_along_axis(p, targets[:, None], axis=-1)[:, 0]
        nll_q = -mx.take_along_axis(q, targets[:, None], axis=-1)[:, 0]
        mx.eval(kl, same, nll_p, nll_q)
        kl, same = np.array(kl, np.float64), np.array(same)
        rows.append({"id": ident, "source": sources[ident], "tokens": int(kl.size), "kl_mean": float(kl.mean()),
                     "kl_max": float(kl.max()), "top1_pct": float(100 * same.mean()),
                     "first_flip": int(np.argmin(same)) if not same.all() else None,
                     "nll_ref": float(np.array(nll_p).sum()), "nll": float(np.array(nll_q).sum())})

    def agg(rs):
        tokens = sum(r["tokens"] for r in rs)
        return {"images": len(rs), "tokens": tokens,
                "kl_mean_token": sum(r["kl_mean"] * r["tokens"] for r in rs) / tokens,
                "kl_mean_image": float(np.mean([r["kl_mean"] for r in rs])),
                "kl_worst_image": max(r["kl_mean"] for r in rs),
                "worst_image": max(rs, key=lambda r: r["kl_mean"])["id"],
                "kl_max_token": max(r["kl_max"] for r in rs),
                "top1_pct": sum(r["top1_pct"] * r["tokens"] for r in rs) / tokens,
                "top1_worst_image": min(r["top1_pct"] for r in rs),
                "answers_identical_pct": 100 * float(np.mean([r["first_flip"] is None for r in rs])),
                "ppl_ref": float(np.exp(sum(r["nll_ref"] for r in rs) / tokens)),
                "ppl": float(np.exp(sum(r["nll"] for r in rs) / tokens))}

    report = {"lm": {"kind": args.lm_kind, "dir": receipt_path(args.lm_dir)},
              "reference": meta_r.get("features"), "candidate": meta_g.get("features"), "all": agg(rows),
              "sources": {s: agg([r for r in rows if r["source"] == s]) for s in dict.fromkeys(r["source"] for r in rows)},
              "images": rows}
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["all"]))


CARD = {
    "card": [("text MYRON 4821", r"MYRON\s*4821"), ("text left to right", r"left to right"),
             ("bottom-left blue square", r"bottom[- ]left[^\n]*blue[^\n]*(square|rectangle)|blue (square|rectangle)[^\n]*bottom[- ]left"),
             ("bottom-right red circle", r"bottom[- ]right[^\n]*red[^\n]*circle|red circle[^\n]*bottom[- ]right"),
             ("green triangle above", r"green triangle")],
    "wide": [("ONE red", r"ONE\W[^\n]*red"), ("TWO green", r"TWO\W[^\n]*green"), ("THREE blue", r"THREE\W[^\n]*blue"),
             ("FOUR orange", r"FOUR\W[^\n]*(orange|yellow|amber)"), ("order", r"ONE[\s\S]*TWO[\s\S]*THREE[\s\S]*FOUR")],
    "tall": [("order", r"ALPHA[\s\S]*BRAVO[\s\S]*CHARLIE[\s\S]*DELTA")],
}


def score_card(result):
    out, passed, total = {}, 0, 0
    for case, checks in CARD.items():
        answer = (result.get(case) or {}).get("answer") or ""
        out[case] = {name: bool(re.search(rx, answer, re.IGNORECASE if name != "order" else 0)) for name, rx in checks}
        passed += sum(out[case].values())
        total += len(checks)
    return {"passed": passed, "checks": total, "pass": passed == total, "cases": out}


def run_card(args):
    report = score_card(json.loads(Path(args.result).read_text()))
    print(json.dumps(report))


def run_table(args):
    for path in args.reports:
        r = json.loads(Path(path).read_text())
        a = r["all"]
        if "tower_rel_err" in a:
            print(f"{Path(path).stem:40s} tower cos {a['tower_cos_mean']['mean']:.5f} (worst {a['tower_cos_mean']['worst']:.5f}) "
                  f"rel {a['tower_rel_err']['mean']:.4f} (worst {a['tower_rel_err']['worst']:.4f}) | embed cos "
                  f"{a['embed_cos_mean']['mean']:.5f} (worst {a['embed_cos_mean']['worst']:.5f}) rel "
                  f"{a['embed_rel_err']['mean']:.4f} (worst {a['embed_rel_err']['worst']:.4f})")
        else:
            print(f"{Path(path).stem:40s} KL/token {a['kl_mean_token']:.5f} worst image {a['kl_worst_image']:.4f} "
                  f"top1 {a['top1_pct']:.2f}% (worst {a['top1_worst_image']:.1f}) identical {a['answers_identical_pct']:.1f}% "
                  f"ppl {a['ppl']:.4f}/{a['ppl_ref']:.4f}")


def run_paired(args):
    """Per-image paired difference of two cmp-logits reports (B - A): mean KL and top-1, with a bootstrap 95% interval."""
    a, b = (json.loads(Path(p).read_text())["images"] for p in (args.a, args.b))
    a, b = {r["id"]: r for r in a}, {r["id"]: r for r in b}
    ids = sorted(a)
    rng = np.random.default_rng(0)
    out = {}
    for key in ("kl_mean", "top1_pct"):
        d = np.array([b[i][key] - a[i][key] for i in ids])
        boot = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(10000)])
        out[key] = {"mean_diff": float(d.mean()), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                    "b_worse_images": int((d > 0).sum() if key == "kl_mean" else (d < 0).sum())}
    print(json.dumps({"a": Path(args.a).stem, "b": Path(args.b).stem, **out}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("features")
    f.add_argument("dir")
    f.add_argument("--panel", required=True)
    f.add_argument("--out", required=True)
    f.add_argument("--max-image-tokens", type=int, default=1024)
    f.add_argument("--dtype", choices=("float32",), help="compute the tower in float32 (same weights)")
    f.set_defaults(func=run_features)
    c = sub.add_parser("cmp-features")
    c.add_argument("ref")
    c.add_argument("cand")
    c.add_argument("--panel", required=True)
    c.add_argument("--out", required=True)
    c.set_defaults(func=run_cmp_features)
    a = sub.add_parser("answers")
    a.add_argument("lm_dir")
    a.add_argument("features")
    a.add_argument("--panel", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--lm-kind", default="bf16", choices=KINDS)
    a.add_argument("--max-new", type=int, default=48)
    a.set_defaults(func=run_answers)
    h = sub.add_parser("hidden")
    h.add_argument("lm_dir")
    h.add_argument("features")
    h.add_argument("answers")
    h.add_argument("--panel", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--lm-kind", default="bf16", choices=KINDS)
    h.set_defaults(func=run_hidden)
    k = sub.add_parser("cmp-logits")
    k.add_argument("lm_dir")
    k.add_argument("ref")
    k.add_argument("cand")
    k.add_argument("--panel", required=True)
    k.add_argument("--out", required=True)
    k.add_argument("--lm-kind", default="bf16", choices=KINDS)
    k.set_defaults(func=run_cmp_logits)
    d = sub.add_parser("card")
    d.add_argument("result")
    d.set_defaults(func=run_card)
    pr = sub.add_parser("paired")
    pr.add_argument("a")
    pr.add_argument("b")
    pr.set_defaults(func=run_paired)
    t = sub.add_parser("table")
    t.add_argument("reports", nargs="+")
    t.set_defaults(func=run_table)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
