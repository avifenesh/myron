#!/usr/bin/env python3
"""Score Muse Glimmer 1.5 checkpoints against each other on held-out text, one layer in memory at a time.

  hidden  KIND DIR --panel P.jsonl --out RUN.safetensors   run a checkpoint over the panel, save final hidden states
  compare REF_KIND REF_DIR REF_RUN KIND DIR RUN --out R.json   full-vocabulary KL, top-1 agreement and perplexity
  teacher KIND DIR RUN TEACHER.npz --out R.json   a vLLM/SGLang teacher's top-k against this model (distillation teacher choice)

KIND is bf16 (the full-precision release), trained (the INT4 release decoded to the BF16 weights it was
trained with), mlx (an import written by myron quant import-glimmer) or rtn4/rtn5/rtn6/rtn8 (the BF16
release rounded to that many bits on the fly, the floor for a build of our own). Run it with the serving engine's
Python so the layers are the ones oMLX serves. Logits are computed in float32 for both sides.
"""
import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx import nn

from myron.quant.glimmer import Checkpoint, _Module, mlx_name, modules, receipt_path

BOS = 200000
LM = "model.language_model."


def engine():
    from omlx.patches.mlx_vlm_muse_glimmer_compat import (
        apply_mlx_vlm_muse_glimmer_compat_patch,
    )
    apply_mlx_vlm_muse_glimmer_compat_patch()
    from mlx_vlm.models.muse_glimmer import language
    from mlx_vlm.models.muse_glimmer.config import TextConfig
    return language, TextConfig


class Dense:
    """The BF16 release: tensors read from the shard that holds them."""

    def __init__(self, root):
        self.root = Path(root)
        self.index = json.loads((self.root / "model.safetensors.index.json").read_text())["weight_map"]

    def fill(self, module, prefix):
        files = {}
        for name, shard in self.index.items():
            if name.startswith(prefix):
                files.setdefault(shard, []).append(name)
        rows = []
        for shard, names in files.items():
            data = mx.load(str(self.root / shard))
            rows += [(n[len(prefix):], data[n]) for n in names]
        module.load_weights(rows, strict=True)


class Trained:
    """The INT4 release as the dense BF16 weights the model was trained with."""

    def __init__(self, root):
        self.ck = Checkpoint(root)
        self.found, self.owned = modules(self.ck)

    def _dense(self, stem):
        module = _Module(self.ck, stem, self.found[stem])
        step = max(1, (1 << 26) // module.columns)
        parts = [mx.array(module.rows_of(lo, min(module.rows, lo + step))[3]).astype(mx.bfloat16)
                 for lo in range(0, module.rows, step)]
        return mx.concatenate(parts) if len(parts) > 1 else parts[0]

    def fill(self, module, prefix):
        rows = []
        for stem in self.found:
            if (stem + ".").startswith(prefix):
                rows.append((stem[len(prefix):] + ".weight" if stem != prefix[:-1] else "weight", self._dense(stem)))
        for name in self.ck.tensors:
            if name.startswith(prefix) and name not in self.owned:
                if self.ck.dtype(name) != "BF16":
                    raise ValueError(f"{name}: expected BF16")
                rows.append((name[len(prefix):], mx.array(np.array(self.ck.array(name, np.uint16))).view(mx.bfloat16)))
        module.load_weights(rows, strict=True)


class Imported:
    """An MLX affine import: quantized modules, served arithmetic."""

    def __init__(self, root):
        self.root = Path(root)
        self.quant = json.loads((self.root / "config.json").read_text())["quantization"]
        # Not every writer records a weight map; the shard headers always name their tensors.
        self.index = {name: row[0].name for name, row in Checkpoint(self.root).tensors.items()}
        self.text_only = not any(n.startswith("language_model.") for n in self.index)

    def fill(self, module, prefix):
        prefix = mlx_name(prefix, "muse_glimmer")
        # oQ's text-only output uses mlx-lm names (model.layers.*), mlx-vlm builds language_model.*.
        if self.text_only and prefix.startswith("language_model."):
            prefix = prefix[len("language_model."):]
        files = {}
        for name, shard in self.index.items():
            if name.startswith(prefix):
                files.setdefault(shard, []).append(name)
        rows = []
        for shard, names in files.items():
            data = mx.load(str(self.root / shard))
            rows += [(n[len(prefix):], data[n]) for n in names]
        quantized = {n[:-len(".scales")] for n, _ in rows if n.endswith(".scales")} | (
            {""} if any(n == "scales" for n, _ in rows) else set())
        base = {"group_size": self.quant["group_size"], "bits": self.quant["bits"]}

        def predicate(path, m):
            if path not in quantized or not hasattr(m, "to_quantized"):
                return False
            return dict(self.quant.get((prefix + path).rstrip("."), base))

        if "" in quantized:  # the module itself is the quantized leaf (embedding, head)
            holder = nn.Module()
            holder.leaf = module
            nn.quantize(holder, class_predicate=lambda p, m: dict(self.quant.get(prefix.rstrip("."), base)))
            module = holder.leaf
        else:
            nn.quantize(module, class_predicate=predicate)
        module.load_weights(rows, strict=True)
        return module


class Rounded(Dense):
    """The BF16 release rounded to MLX affine codes on the fly: uniform bits, groups of 64, no calibration.

    The weights are cast to float32 first. mx.quantize keeps the type of its input, so BF16 weights
    get BF16 scales and biases: the codes are the same, but at 8 bits the weights then sit 0.38
    steps rms from the release instead of 0.29.
    """

    def __init__(self, root, bits):
        super().__init__(root)
        self.bits = bits

    def fill(self, module, prefix):
        super().fill(module, prefix)
        module.set_dtype(mx.float32)
        holder = nn.Module()
        holder.leaf = module
        nn.quantize(holder, group_size=64, bits=self.bits)
        return holder.leaf


KINDS = {"bf16": Dense, "trained": Trained, "mlx": Imported,
         **{f"rtn{b}": (lambda root, b=b: Rounded(root, b)) for b in (4, 5, 6, 8)}}
DENSE = ("bf16", "trained")


def filled(source, module, prefix):
    return source.fill(module, prefix) or module


def panel_ids(path, tokenizer_file, per_domain, length):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_file))
    texts = {}
    with open(path, encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            row = json.loads(line)
            texts.setdefault(row["domain"], []).append(row["text"])
    ids, domains = [], []
    for domain, items in texts.items():
        stream = []
        for text in items:
            stream += tok.encode(text, add_special_tokens=False).ids
            if len(stream) >= per_domain * (length - 1):
                break
        if len(stream) < per_domain * (length - 1):
            raise ValueError(f"{domain}: only {len(stream)} tokens")
        for w in range(per_domain):
            ids.append([BOS] + stream[w * (length - 1):(w + 1) * (length - 1)])
            domains.append(domain)
    return np.array(ids, dtype=np.int32), domains


def run_hidden(args):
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
    for i in range(cfg.num_hidden_layers):
        layer = filled(source, language.DecoderLayer(cfg, i), f"{LM}layers.{i}.")
        mx.eval(layer.parameters())
        for j, h in enumerate(hs):
            mask = (language.create_attention_mask(h, None, window_size=cfg.sliding_window) if layer.is_sliding
                    else language.create_attention_mask(h, None))
            out = layer(h, mask=mask, cache=None)
            mx.eval(out)
            hs[j] = out
        del layer
        mx.clear_cache()
        print(f"layer {i + 1}/{cfg.num_hidden_layers} {time.time() - started:.0f}s", flush=True)
    final = filled(source, nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps), LM + "norm.")
    hidden = mx.concatenate([final(h) for h in hs])
    if not mx.all(mx.isfinite(hidden.astype(mx.float32))).item():
        raise SystemExit("non-finite hidden states")
    mx.save_safetensors(args.out, {"hidden": hidden, "ids": mx.array(ids)},
                        metadata={"domains": json.dumps(domains), "kind": args.kind, "dir": receipt_path(args.dir),
                                  "batch": str(args.batch), "seconds": f"{time.time() - started:.1f}"})
    print(json.dumps({"out": args.out, "windows": len(ids), "length": args.length,
                      "peak_gib": mx.get_peak_memory() / 2**30, "seconds": time.time() - started}))


def head_of(kind, root, cfg):
    head = filled(KINDS[kind](root), nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False), "lm_head.")
    if kind in DENSE:
        head.weight = head.weight.astype(mx.float32)
    mx.eval(head.parameters())
    return head


def run_compare(args):
    _, TextConfig = engine()
    cfg = TextConfig.from_dict(json.loads((Path(args.ref_dir) / "config.json").read_text())["text_config"])
    ref, meta = mx.load(args.ref_run, return_metadata=True)
    got = mx.load(args.run)
    if not mx.array_equal(ref["ids"], got["ids"]).item():
        raise SystemExit("the two runs scored different tokens")
    ids = ref["ids"]
    domains = json.loads(meta["domains"])
    heads = head_of(args.ref_kind, args.ref_dir, cfg), head_of(args.kind, args.dir, cfg)

    def logp(head, h):
        z = head(h.astype(mx.float32)).astype(mx.float32) * cfg.output_multiplier
        z = mx.tanh(z / cfg.final_logit_softcapping) * cfg.final_logit_softcapping
        return z - mx.logsumexp(z, axis=-1, keepdims=True)

    kl, same, nll_ref, nll_got = [], [], [], []
    for w in range(ids.shape[0]):
        for lo in range(0, ids.shape[1] - 1, args.chunk):
            hi = min(ids.shape[1] - 1, lo + args.chunk)
            p = logp(heads[0], ref["hidden"][w, lo:hi])
            q = logp(heads[1], got["hidden"][w, lo:hi])
            target = ids[w, lo + 1:hi + 1][:, None]
            rows = [mx.sum(mx.exp(p) * (p - q), axis=-1), mx.argmax(p, axis=-1) == mx.argmax(q, axis=-1),
                    -mx.take_along_axis(p, target, axis=-1)[:, 0], -mx.take_along_axis(q, target, axis=-1)[:, 0]]
            mx.eval(rows)
            for store, row in zip((kl, same, nll_ref, nll_got), rows):
                store.append(np.array(row.astype(mx.float32)))
    per = ids.shape[1] - 1
    kl, same, nll_ref, nll_got = (np.concatenate(x).reshape(ids.shape[0], per) for x in (kl, same, nll_ref, nll_got))

    def stats(rows):
        k = kl[rows].reshape(-1).astype(np.float64)
        return {"positions": int(k.size), "kl_mean": float(k.mean()), "kl_p50": float(np.percentile(k, 50)),
                "kl_p99": float(np.percentile(k, 99)), "kl_max": float(k.max()),
                "top1_agreement_pct": float(100 * same[rows].mean()),
                "ppl_ref": float(np.exp(nll_ref[rows].astype(np.float64).mean())),
                "ppl": float(np.exp(nll_got[rows].astype(np.float64).mean()))}

    every = np.arange(ids.shape[0])
    report = {"reference": {"kind": args.ref_kind, "dir": receipt_path(args.ref_dir)},
              "candidate": {"kind": args.kind, "dir": receipt_path(args.dir)}, "all": stats(every),
              "domains": {d: stats(every[np.array(domains) == d]) for d in dict.fromkeys(domains)}}
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["all"]))


def run_teacher(args):
    """How close a teacher's top-k (from tools/quant/glimmer_teacher_probe.py) is to this run's model.

    Per position: top-1 agreement, overlap of the two top-k sets, and KL(teacher || model) over the
    teacher's top-k, renormalized, using this model's exact log-probabilities at those token ids.
    """
    _, TextConfig = engine()
    cfg = TextConfig.from_dict(json.loads((Path(args.dir) / "config.json").read_text())["text_config"])
    got = mx.load(args.run)
    t = np.load(args.teacher)
    ids = np.array(got["ids"])
    if not np.array_equal(ids, t["ids"]):
        raise SystemExit("the teacher probe scored different tokens")
    head = head_of(args.kind, args.dir, cfg)
    k = t["top_ids"].shape[-1]
    top1, overlap, kl = [], [], []
    for w in range(ids.shape[0]):
        for lo in range(0, ids.shape[1] - 1, args.chunk):
            hi = min(ids.shape[1] - 1, lo + args.chunk)
            z = head(got["hidden"][w, lo:hi].astype(mx.float32)).astype(mx.float32) * cfg.output_multiplier
            z = mx.tanh(z / cfg.final_logit_softcapping) * cfg.final_logit_softcapping
            q = z - mx.logsumexp(z, axis=-1, keepdims=True)
            tid = mx.array(t["top_ids"][w, lo:hi])
            q_at = np.array(mx.take_along_axis(q, tid, axis=-1))
            mine = np.array(mx.argpartition(-q, kth=k - 1, axis=-1)[:, :k])
            mx.eval(q)
            p = t["top_lp"][w, lo:hi].astype(np.float64)
            pn = np.exp(p - np.logaddexp.reduce(p, axis=-1, keepdims=True))
            qn = q_at.astype(np.float64) - np.logaddexp.reduce(q_at.astype(np.float64), axis=-1, keepdims=True)
            kl.append(np.sum(pn * (np.log(pn + 1e-30) - qn), axis=-1))
            top1.append(np.array(mx.argmax(q, axis=-1)) == t["top_ids"][w, lo:hi, 0])
            overlap.append(np.array([len(set(a) & set(b)) / k for a, b in zip(mine, t["top_ids"][w, lo:hi])]))
    kl, top1, overlap = (np.concatenate(x) for x in (kl, top1, overlap))
    report = {"teacher": args.teacher, "model": {"kind": args.kind, "dir": receipt_path(args.dir)},
              "positions": int(kl.size), "kl_topk_mean": float(kl.mean()),
              "top1_agreement_pct": float(100 * top1.mean()), "topk_overlap_pct": float(100 * overlap.mean())}
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser("hidden")
    h.add_argument("kind", choices=KINDS)
    h.add_argument("dir")
    h.add_argument("--panel", required=True)
    h.add_argument("--out", required=True)
    h.add_argument("--windows", type=int, default=16, help="windows per domain")
    h.add_argument("--length", type=int, default=512)
    h.add_argument("--batch", type=int, default=8)
    h.set_defaults(func=run_hidden)
    c = sub.add_parser("compare")
    c.add_argument("ref_kind", choices=KINDS)
    c.add_argument("ref_dir")
    c.add_argument("ref_run")
    c.add_argument("kind", choices=KINDS)
    c.add_argument("dir")
    c.add_argument("run")
    c.add_argument("--out", required=True)
    c.add_argument("--chunk", type=int, default=128)
    c.set_defaults(func=run_compare)
    t = sub.add_parser("teacher", help="closeness of a teacher's top-k probe to this run's model")
    t.add_argument("kind", choices=KINDS)
    t.add_argument("dir")
    t.add_argument("run")
    t.add_argument("teacher", help="npz from tools/quant/glimmer_teacher_probe.py")
    t.add_argument("--out", required=True)
    t.add_argument("--chunk", type=int, default=128)
    t.set_defaults(func=run_teacher)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
