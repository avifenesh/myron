"""LoRA principal input-subspace projection study (rules in PREREG.md). One arm and one seed per call."""

from __future__ import annotations

import argparse
import faulthandler
import gzip
import signal
import sys
import json
import math
import random
import re
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch

from myron.adapters.subspace import (
    collect_input_covariances,
    lora_modules,
    principal_projectors,
    project_lora_a_,
    random_projectors,
)
from myron.backends.torch_cuda.kernels.chunked_head import chunked_linear_cross_entropy
from myron.hf import wrap_hf_causal_lm

CHUNK = 256
T0 = time.time()


def stage(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", file=sys.stderr, flush=True)


N_EVAL_CHUNKS = 64
N_COV_CHUNKS = 16


def hub_file(hf_home: Path, repo: str, pattern: str) -> Path:
    hits = sorted((hf_home / "hub" / repo).glob(f"snapshots/*/{pattern}"))
    if not hits:
        raise FileNotFoundError(f"{repo}/{pattern} not under {hf_home}")
    return hits[0]


def text_chunks(tok, text: str, n: int) -> torch.Tensor:
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) < n * CHUNK:
        raise ValueError(f"need {n * CHUNK} tokens, have {len(ids)}")
    return torch.tensor(ids[: n * CHUNK]).view(n, CHUNK)


def load_lm_chunks(tok, hf_home: Path) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    wiki = pq.read_table(hub_file(hf_home, "datasets--Salesforce--wikitext", "wikitext-2-raw-v1/test-*.parquet"))
    wiki_text = "".join(wiki.column("text").to_pylist())
    wiki_all = text_chunks(tok, wiki_text, N_EVAL_CHUNKS + N_COV_CHUNKS)
    docs = []
    with gzip.open(hub_file(hf_home, "datasets--allenai--c4", "en/c4-validation.00000-of-00008.json.gz"), "rt") as f:
        for line in f:
            docs.append(json.loads(line)["text"])
            if len(docs) >= 400:
                break
    c4 = text_chunks(tok, "\n\n".join(docs), N_EVAL_CHUNKS)
    return wiki_all[:N_EVAL_CHUNKS], wiki_all[N_EVAL_CHUNKS:], c4


def load_metamath_rows(tok, hf_home: Path, n_rows: int, max_len: int) -> tuple[list[tuple[list[int], list[int]]], int]:
    rows = json.loads(hub_file(hf_home, "datasets--meta-math--MetaMathQA", "MetaMathQA-395K.json").read_text())
    gsm = [r for r in rows if str(r.get("type", "")).startswith("GSM")]
    random.Random(1226).shuffle(gsm)
    out: list[tuple[list[int], list[int]]] = []
    dropped = 0
    for r in gsm[:n_rows]:
        p = tok(f"Question: {r['query']}\nAnswer:", add_special_tokens=False)["input_ids"]
        a = tok(" " + r["response"], add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
        if len(p) + len(a) > max_len:
            dropped += 1
            continue
        out.append((p + a, [-100] * len(p) + a))
    return out, dropped


def load_tulu_rows(
    tok, hf_home: Path, n_rows: int, n_heldout: int, max_len: int
) -> tuple[list[tuple[list[int], list[int]]], list[tuple[list[int], list[int]]], dict[str, int]]:
    """First n_rows tulu-3 rows of at most max_len tokens (Qwen3 chat template, thinking off, loss on assistant
    turns through Myron's tokenize_chat_dataset), then the next n_heldout such rows as the held-out set."""
    from myron.data import tokenize_chat_dataset

    table = pq.read_table(hub_file(hf_home, "datasets--allenai--tulu-3-sft-mixture", "data/train-00000-of-00006.parquet"))
    stats = {"seen": 0, "over_max_len": 0, "no_supervised": 0, "unalignable": 0}
    kept: list[tuple[list[int], list[int]]] = []
    for row in table.select(["id", "messages"]).to_pylist():
        if len(kept) >= n_rows + n_heldout:
            break
        stats["seen"] += 1
        try:
            enc = tokenize_chat_dataset(tok, [row], max_length=1 << 20, chat_template_kwargs={"enable_thinking": False})
        except ValueError:
            stats["unalignable"] += 1
            continue
        if not enc:
            stats["no_supervised"] += 1
            continue
        e = enc[0]
        if len(e.input_ids) > max_len:
            stats["over_max_len"] += 1
            continue
        if not any(t != -100 for t in e.labels):
            stats["no_supervised"] += 1
            continue
        kept.append((list(e.input_ids), list(e.labels)))
    if len(kept) < n_rows + n_heldout:
        raise ValueError(f"only {len(kept)} tulu rows fit; need {n_rows + n_heldout}")
    return kept[:n_rows], kept[n_rows:], stats


def collate(batch: list[tuple[list[int], list[int]]], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    width = max(len(ids) for ids, _ in batch)
    ids_t = torch.full((len(batch), width), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), width), dtype=torch.long)
    labels = torch.full((len(batch), width), -100, dtype=torch.long)
    for i, (ids, lab) in enumerate(batch):
        ids_t[i, : len(ids)] = torch.tensor(ids)
        mask[i, : len(ids)] = 1
        labels[i, : len(lab)] = torch.tensor(lab)
    return ids_t.to(device), mask.to(device), labels.to(device)


@torch.no_grad()
def heldout_nll(w, rows: list[tuple[list[int], list[int]]], pad_id: int, device) -> float:
    """Token-mean NLL over the supervised tokens of all held-out rows."""
    was = w.model.training
    w.model.eval()
    total, count = 0.0, 0
    for i in range(0, len(rows), 16):
        ids, mask, labels = collate(rows[i : i + 16], pad_id, device)
        n = int((labels[:, 1:] != -100).sum())
        total += float(causal_loss(w, ids, mask, labels)) * n
        count += n
    w.model.train(was)
    return total / count


def causal_loss(w, ids: torch.Tensor, mask: torch.Tensor | None, labels: torch.Tensor) -> torch.Tensor:
    h = w.backbone_fn(ids, mask)
    return chunked_linear_cross_entropy(
        h[:, :-1].reshape(-1, h.shape[-1]), w.lm_head_weight, labels[:, 1:].reshape(-1), chunk_size=4096
    )


@torch.no_grad()
def lm_loss(w, chunks: torch.Tensor, device) -> float:
    was = w.model.training
    w.model.eval()
    total = 0.0
    for i in range(0, chunks.shape[0], 16):
        ids = chunks[i : i + 16].to(device)
        total += float(causal_loss(w, ids, None, ids).item()) * ids.shape[0]
    w.model.train(was)
    return total / chunks.shape[0]


NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def extract_answer(text: str) -> str | None:
    text = text.split("\nQuestion:")[0]
    m = re.search(r"The answer is:?\s*\$?(-?[\d,]*\.?\d+)", text)
    hits = [m.group(1)] if m else NUM.findall(text)
    if not hits:
        return None
    v = hits[-1].replace(",", "").rstrip(".")
    try:
        f = float(v)
    except ValueError:
        return None
    return str(int(f)) if f == int(f) else str(f)


@torch.no_grad()
def gsm8k_accuracy(w, tok, hf_home: Path, n: int, device, batch: int = 64) -> tuple[float, list[dict]]:
    test = pq.read_table(hub_file(hf_home, "datasets--openai--gsm8k", "main/test-*.parquet")).to_pylist()[:n]
    was = w.model.training
    w.model.eval()
    tok.padding_side = "left"
    records = []
    for i in range(0, len(test), batch):
        part = test[i : i + batch]
        enc = tok([f"Question: {r['question']}\nAnswer:" for r in part], return_tensors="pt", padding=True).to(device)
        out = w.model.generate(
            **enc, max_new_tokens=256, do_sample=False, pad_token_id=tok.pad_token_id, use_cache=True
        )
        gen = tok.batch_decode(out[:, enc["input_ids"].shape[1] :], skip_special_tokens=True)
        for r, g in zip(part, gen):
            gold = extract_answer("The answer is " + r["answer"].split("####")[-1].strip())
            pred = extract_answer(g)
            records.append({"gold": gold, "pred": pred, "ok": pred is not None and pred == gold, "gen": g[:600]})
    w.model.train(was)
    return sum(r["ok"] for r in records) / len(records), records


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--hf-home", required=True, type=Path)
    ap.add_argument("--arm", choices=["base", "lora", "principal", "random"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", choices=["metamath", "tulu"], default="metamath")
    ap.add_argument("--energy", type=float, default=0.90)
    ap.add_argument("--n-train", type=int, default=15000)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--n-gsm8k", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=0, help="debug: stop early (schedule unchanged)")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    faulthandler.register(signal.SIGUSR1)
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")

    torch.manual_seed(args.seed)
    t0 = time.time()
    w = wrap_hf_causal_lm(args.model, lora_r=16, lora_alpha=32.0, lora_dropout=0.0, gradient_checkpointing=False)
    tok = w.tokenizer
    stage("model wrapped")
    mods = lora_modules(w.model)
    wiki_eval, wiki_cov, c4_eval = load_lm_chunks(tok, args.hf_home)
    stage("eval chunks loaded")
    res: dict = {"arm": args.arm, "seed": args.seed, "energy": args.energy, "model": args.model, "data": args.data,
                 "lora_modules": len(mods), "hub_kernels": w.hub_kernels}
    res["base_wiki"] = lm_loss(w, wiki_eval, device)
    res["base_c4"] = lm_loss(w, c4_eval, device)
    stage(f"base losses wiki {res['base_wiki']:.4f} c4 {res['base_c4']:.4f}")

    if args.arm == "base":
        acc, recs = gsm8k_accuracy(w, tok, args.hf_home, args.n_gsm8k, device)
        res["gsm8k"] = acc
        (args.out / "gsm8k.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
        (args.out / "result.json").write_text(json.dumps(res, indent=1))
        print(json.dumps(res))
        return

    proj = None
    if args.arm in ("principal", "random"):
        tc = time.time()
        cache = args.out.parent / f"projectors-e{args.energy}.pt"
        group_of, covs = collect_input_covariances(w.model, wiki_cov.to(device).split(16), mods)
        stage(f"covariances collected: {len(covs)} groups")
        if cache.exists():
            proj = torch.load(cache, map_location=device, weights_only=False)
            assert proj.group_of == group_of
        else:
            proj = principal_projectors(group_of, covs, args.energy)
            torch.save(proj, cache)
        stage("projectors built")
        if args.arm == "random":
            proj = random_projectors(proj, seed=1000 + args.seed)
        ks = proj.ranks()
        dims = {g: int(covs[g].shape[0]) for g in covs}
        res["projector"] = {"groups": len(ks), "k_mean": sum(ks.values()) / len(ks),
                            "k_frac_mean": sum(ks[g] / dims[g] for g in ks) / len(ks),
                            "k_by_group": ks, "dim_by_group": dims, "seconds": time.time() - tc}
        del covs
        project_lora_a_(mods, proj)

    heldout = None
    if args.data == "metamath":
        rows, dropped = load_metamath_rows(tok, args.hf_home, args.n_train, args.max_len)
        res["train_rows"], res["train_dropped_over_max_len"] = len(rows), dropped
    else:
        rows, heldout, tstats = load_tulu_rows(tok, args.hf_home, args.n_train, 500, args.max_len)
        res["train_rows"], res["tulu_stats"] = len(rows), tstats
        res["base_heldout_nll"] = heldout_nll(w, heldout, tok.pad_token_id, device)
    stage(f"train rows {len(rows)}")
    order = torch.randperm(len(rows), generator=torch.Generator().manual_seed(args.seed)).tolist()
    steps = len(rows) // args.batch
    warm = max(1, round(0.06 * steps))
    params = [p for p in w.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm))
    )
    pad_id = tok.pad_token_id
    w.model.train()
    log, curve = [], []
    tokens = 0
    torch.cuda.reset_peak_memory_stats()
    tt = time.time()
    proj_time = 0.0
    last = steps if args.max_steps <= 0 else min(steps, args.max_steps)
    for step in range(last):
        batch = [rows[j] for j in order[step * args.batch : (step + 1) * args.batch]]
        ids, mask, labels = collate(batch, pad_id, device)
        loss = causal_loss(w, ids, mask, labels)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if proj is not None:
            tp = time.time()
            project_lora_a_(mods, proj)
            proj_time += time.time() - tp
        tokens += int(mask.sum())
        if step % 10 == 0:
            log.append({"step": step, "loss": float(loss), "grad_norm": float(gn), "lr": sched.get_last_lr()[0]})
        if (step + 1) % args.eval_every == 0 or step + 1 == last:
            curve.append({"step": step + 1, "d_wiki": lm_loss(w, wiki_eval, device) - res["base_wiki"]})
            print(json.dumps({"step": step + 1, "loss": float(loss), **curve[-1]}), flush=True)
    torch.cuda.synchronize()
    train_s = time.time() - tt
    res.update({"steps": last, "train_seconds": train_s, "tokens_per_s": tokens / train_s,
                "projection_seconds": proj_time, "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                "train_log": log, "d_wiki_curve": curve})
    if proj is not None:
        worst = 0.0
        for name, m in mods.items():
            p = proj.bases[proj.group_of[name]]
            worst = max(worst, float((m.lora_a @ p).norm() / m.lora_a.norm().clamp(min=1e-30)))
        res["max_rel_AP_after_train"] = worst
    res["wiki"] = lm_loss(w, wiki_eval, device)
    res["c4"] = lm_loss(w, c4_eval, device)
    res["d_wiki"] = res["wiki"] - res["base_wiki"]
    res["d_c4"] = res["c4"] - res["base_c4"]
    if heldout is not None:
        res["heldout_nll"] = heldout_nll(w, heldout, tok.pad_token_id, device)
    recs = []
    if args.n_gsm8k > 0:
        acc, recs = gsm8k_accuracy(w, tok, args.hf_home, args.n_gsm8k, device)
        res["gsm8k"] = acc
    res["total_seconds"] = time.time() - t0
    (args.out / "gsm8k.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    (args.out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("train_log", "projector")}))


if __name__ == "__main__":
    main()
