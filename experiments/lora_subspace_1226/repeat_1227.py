"""Review repeat of the study: run.py's loop with calibration text from another WikiText split, plus more scored text.

The study calibrated on the 16 chunks right after the 64 scored ones, which continue the last scored article.
`--calib train` reads WikiText-2 train through the CLI's own text path instead.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pyarrow.parquet as pq
import run as R
import torch

from myron.adapters.subspace import (
    collect_input_covariances,
    general_text_chunks,
    lora_modules,
    principal_projectors,
    project_lora_a_,
)
from myron.hf import wrap_hf_causal_lm

ap = argparse.ArgumentParser()
ap.add_argument("--hf-home", type=Path, required=True)
ap.add_argument("--calib", choices=["none", "test-next", "train"], required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--ckpt", type=float, default=0.5)
ap.add_argument("--max-steps", type=int, default=0)
ap.add_argument("--out", type=Path, required=True)
a = ap.parse_args()
hf, dev = a.hf_home, torch.device("cuda")
a.out.parent.mkdir(parents=True, exist_ok=True)
torch.manual_seed(a.seed)
w = wrap_hf_causal_lm("Qwen/Qwen3-1.7B-Base", lora_r=16, lora_alpha=32.0, lora_dropout=0.0, gradient_checkpointing=a.ckpt)
tok, mods = w.tokenizer, lora_modules(w.model)
wiki_eval, wiki_cov, c4 = R.load_lm_chunks(tok, hf)


def wt(split: str) -> str:
    return "".join(pq.read_table(R.hub_file(hf, "datasets--Salesforce--wikitext", f"wikitext-2-raw-v1/{split}-*.parquet")).column("text").to_pylist())


more = R.text_chunks(tok, wt("test"), 336)
sets = {"wiki": wiki_eval, "c4": c4, "calib_next": wiki_cov, "wiki_test_80_336": more[80:336], "wiki_valid_256": R.text_chunks(tok, wt("validation"), 256)}
base = {k: R.lm_loss(w, v, dev) for k, v in sets.items()}
proj = None
if a.calib != "none":
    if a.calib == "test-next":
        ids, fwd = wiki_cov, None
    else:
        p = a.out.parent / "wiki_train.txt"
        p.write_text(wt("train"), encoding="utf-8")
        ids, fwd = general_text_chunks(tok, p), w.backbone_fn
    g, covs = collect_input_covariances(w.model, ids.to(dev).split(16), mods, fwd)
    proj = principal_projectors(g, covs, 0.90)
    del covs
    project_lora_a_(mods, proj)
rows, held, _ = R.load_tulu_rows(tok, hf, 15000, 500, 512)
base_held = R.heldout_nll(w, held, tok.pad_token_id, dev)
order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(a.seed)).tolist()
steps = len(rows) // 16
warm = max(1, round(0.06 * steps))
params = [p for p in w.model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=2e-4, betas=(0.9, 0.999), weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
w.model.train()
t0, n = time.time(), 0
last = min(steps, a.max_steps) if a.max_steps else steps
for step in range(last):
    ids, mask, labels = R.collate([rows[j] for j in order[step * 16 : (step + 1) * 16]], tok.pad_token_id, dev)
    loss = R.causal_loss(w, ids, mask, labels)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    sched.step()
    opt.zero_grad(set_to_none=True)
    if proj is not None:
        project_lora_a_(mods, proj)
    n += int(mask.sum())
    if (step + 1) % 100 == 0 or step + 1 == last:
        print(json.dumps({"step": step + 1, "loss": float(loss), "tok_s": n / (time.time() - t0), "d_wiki": R.lm_loss(w, wiki_eval, dev) - base["wiki"]}), flush=True)
fin = {k: R.lm_loss(w, v, dev) for k, v in sets.items()}
res = {"calib": a.calib, "seed": a.seed, "steps": last, "base": base, "delta": {k: fin[k] - base[k] for k in base}, "base_heldout": base_held,
       "heldout_nll": R.heldout_nll(w, held, tok.pad_token_id, dev), "train_s": time.time() - t0, "peak_gib": torch.cuda.max_memory_allocated() / 2**30, "hub_kernels": w.hub_kernels}
if proj is not None:
    ks = proj.ranks()
    res["k_mean"], res["k_min"] = sum(ks.values()) / len(ks), min(ks.values())
    res["max_rel_AP"] = max(float((m.lora_a @ proj.bases[proj.group_of[k]]).norm() / m.lora_a.norm()) for k, m in mods.items())
a.out.write_text(json.dumps(res, indent=1))
print(json.dumps(res))
w.save_peft_pretrained(a.out.with_suffix(".peft"))
