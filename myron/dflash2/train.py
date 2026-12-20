"""Fine-tune a DFlash2 drafter against Qwen4 as served (provider sampling), online.

Each step:
  1. The FP8 target (vLLM, in process) prefills a packed batch of regenerated conversations.
     Hooks keep the five tap features (input of attention at layer tap+1) and the final hidden.
  2. Teacher distributions come from the target head with the serving sampler applied:
     temperature, top_k 20, top_p (thinking 1.0/0.95, non-thinking 0.7/0.8). That is the
     distribution memra's rejection test verifies against, so acceptance at a slot is
     sum_c min(p_serve(c), q(c)).
  3. The drafter runs blocks [anchor, MASK x 7] at up to --anchors anchors per sequence.
     Loss per slot i (weight exp(-(i-1)/gamma)):
       unary:    soft cross-entropy of p_serve against softmax(unary / T) over the vocabulary
       selector: soft cross-entropy of p_serve against the selector softmax over the unary
                 top-16 (predecessor = the sampled token before the slot, as in serving)
  4. Held-out metric: alpha_i = sum_c min(p_serve, q_serve) with q_serve the selector
     softmax at T and the 0.9 proposal nucleus (memra's MEMRA_Q4E_PROPOSAL_TOP_P), and the
     expected tokens per round tau = 1 + sum_k prod_{i<=k} alpha_i.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .model import D2Config, DFlash2, export_state_dict, load_export, param_count

THINK = (1.0, 0.95, 20)
NOTHINK = (0.7, 0.8, 20)


def load_rows(pattern: str, max_len: int) -> list[dict]:
    rows = []
    for f in sorted(glob.glob(pattern)):
        with open(f) as fh:
            for line in fh:
                r = json.loads(line)
                ids = r["prompt_ids"] + r["response_ids"]
                if len(r["response_ids"]) < 16 or len(ids) > max_len:
                    continue
                rows.append({"ids": ids, "p0": len(r["prompt_ids"]), "thinking": bool(r["thinking"])})
    return rows


def pack(rows: list[dict], budget: int) -> list[list[dict]]:
    out, cur, n = [], [], 0
    for r in rows:
        if cur and n + len(r["ids"]) > budget:
            out.append(cur)
            cur, n = [], 0
        cur.append(r)
        n += len(r["ids"])
    if cur:
        out.append(cur)
    return out


class Teacher:
    def __init__(self, model_path: str, taps: tuple[int, ...], gpu_mem: float, budget: int, max_len: int):
        os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from vllm import LLM

        self.llm = LLM(
            model=model_path, trust_remote_code=True, gpu_memory_utilization=gpu_mem,
            max_model_len=max_len, max_num_batched_tokens=budget, max_num_seqs=256,
            enforce_eager=True, enable_prefix_caching=False,
        )
        runner = self.llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
        lm = runner.model.language_model
        self.backbone = lm.model
        self.embed = self.backbone.embed_tokens.weight.detach()
        self.head = lm.lm_head.weight.detach()
        self.taps = taps
        self.enabled = False
        self.feats: dict[int, list[torch.Tensor]] = {}
        self.final: list[torch.Tensor] = []
        self.ids: list[torch.Tensor] = []
        for i, t in enumerate(taps):
            layer = self.backbone.layers[t + 1]
            mod = getattr(layer, "linear_attn", None) or getattr(layer, "self_attn")
            mod.register_forward_pre_hook(self._tap_hook(i), with_kwargs=True)
        self.backbone.register_forward_hook(self._final_hook, with_kwargs=True)

    def _tap_hook(self, i: int):
        def hook(mod, args, kwargs):
            if self.enabled:
                x = kwargs.get("hidden_states", args[0] if args else None)
                self.feats.setdefault(i, []).append(x.detach().to(torch.bfloat16).clone())
        return hook

    def _final_hook(self, mod, args, kwargs, out):
        if self.enabled:
            o = out[0] if isinstance(out, tuple) else out
            self.final.append(o.detach().to(torch.bfloat16).clone())
            ids = args[0] if args else kwargs.get("input_ids")
            self.ids.append(ids.detach().clone())

    @torch.no_grad()
    def run(self, seqs: list[list[int]]):
        from vllm import SamplingParams, TokensPrompt

        self.feats, self.final, self.ids = {}, [], []
        self.enabled = True
        try:
            self.llm.generate([TokensPrompt(prompt_token_ids=s) for s in seqs],
                              SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False)
        finally:
            self.enabled = False
        ids = torch.cat(self.ids)
        taps = torch.cat([torch.cat(self.feats[i]) for i in range(len(self.taps))], -1)
        final = torch.cat(self.final)
        # The prefill rows hold each sequence contiguously, in some order: align by ids.
        n = ids.shape[0]
        flat = ids.tolist()
        used, out = set(), []
        for s in seqs:
            ln, found = len(s), -1
            for start in range(0, n - ln + 1):
                if start not in used and flat[start] == s[0] and flat[start:start + ln] == s:
                    found = start
                    break
            if found < 0:
                raise RuntimeError("could not align a sequence inside the prefill rows")
            used.add(found)
            out.append((taps[found:found + ln], final[found:found + ln]))
        return out


@torch.no_grad()
def serve_dist(logits: torch.Tensor, temp: float, top_p: float, top_k: int):
    """Serving sampler distribution: temperature, top-k, top-p. Returns (ids [N,k], probs [N,k])."""
    v, i = (logits.float() / temp).topk(top_k, -1)
    p = v.softmax(-1)
    c = p.cumsum(-1)
    keep = (c - p) < top_p
    p = torch.where(keep, p, torch.zeros_like(p))
    return i, p / p.sum(-1, keepdim=True)


def nucleus(q: torch.Tensor, top_p: float) -> torch.Tensor:
    s, idx = q.sort(-1, descending=True)
    keep = (s.cumsum(-1) - s) < top_p
    s = torch.where(keep, s, torch.zeros_like(s))
    out = torch.zeros_like(q).scatter(-1, idx, s)
    return out / out.sum(-1, keepdim=True)


def slot_terms(model, head, h, prev, t_ids, t_p, temp, k, q_top_p):
    """Unary + selector losses and acceptance for rows h [N,H] (one temperature)."""
    logits = (h.to(head.dtype) @ head.T).float() / temp
    logp = logits.log_softmax(-1)
    unary = -(t_p * logp.gather(-1, t_ids)).sum(-1)
    with torch.no_grad():
        cand = logits.topk(k, -1).indices
    sc = model.candidate_selector.scores(h.float(), prev, cand, logits.gather(-1, cand) * temp) / temp
    lq = sc.log_softmax(-1)
    # p_serve restricted to the candidates (mass outside the set is a constant in the loss).
    match = (cand[:, :, None] == t_ids[:, None, :]).float()
    p_c = (match * t_p[:, None, :]).sum(-1)
    sel = -(p_c * lq).sum(-1)
    with torch.no_grad():
        q = nucleus(lq.exp(), q_top_p)
        alpha = torch.minimum(p_c, q).sum(-1)
    return unary, sel, alpha


def seq_loss(model, cfg, teacher, taps, final, ids, p0, thinking, anchors_n, gamma, rng, sel_coef,
             q_top_p, train: bool, chunk: int = 2048):
    dev = taps.device
    L = len(ids)
    b = cfg.block
    lo = max(p0 - 1, 1)
    cand = list(range(lo, L - 1))
    if not cand:
        return None
    anchors = sorted(rng.sample(cand, min(anchors_n, len(cand))))
    a = torch.tensor(anchors, device=dev)
    temp, top_p, top_k = THINK if thinking else NOTHINK
    ids_t = torch.tensor(ids, device=dev)
    blk = torch.full((len(anchors), b), cfg.mask_token, device=dev, dtype=torch.long)
    blk[:, 0] = ids_t[a]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ctx = model.context(taps[:int(a.max())])
        out = model(ctx, teacher.embed[blk].to(torch.bfloat16), a)  # [M, b, H]
    slot = torch.arange(1, b, device=dev)
    tgt = a[:, None] + slot[None, :]  # token positions predicted by slots 1..b-1
    valid = tgt < L
    tgt_c = tgt.clamp(max=L - 1)
    h = out[:, 1:].reshape(-1, out.shape[-1])
    prev = ids_t[(tgt_c - 1).reshape(-1)]
    with torch.no_grad():
        t_ids, t_p = serve_dist(final[(tgt_c - 1).reshape(-1)] @ teacher.head.T, temp, top_p, top_k)
    w = torch.exp(-(slot.float() - 1) / gamma)[None, :].expand_as(tgt).reshape(-1)
    vm = valid.reshape(-1).float()
    us, ss, al = [], [], []
    for s in range(0, h.shape[0], chunk):
        sl = slice(s, s + chunk)
        args = (h[sl], prev[sl], t_ids[sl], t_p[sl])
        f = lambda hh, pp, ti, tp: slot_terms(model, teacher.head, hh, pp, ti, tp, temp, cfg.top_k, q_top_p)
        u, se, alp = checkpoint(f, *args, use_reentrant=False) if train else f(*args)
        us.append(u); ss.append(se); al.append(alp)
    u, se, alp = torch.cat(us), torch.cat(ss), torch.cat(al)
    denom = (w * vm).sum()
    loss = ((u + sel_coef * se) * w * vm).sum() / denom
    alpha = (alp * vm).reshape(len(anchors), b - 1)
    return loss, alpha.detach(), valid


def tau_from(alpha_sum: torch.Tensor, n: torch.Tensor) -> tuple[list[float], float]:
    a = (alpha_sum / n.clamp(min=1)).tolist()
    tau, run = 1.0, 1.0
    for x in a:
        run *= x
        tau += run
    return a, tau


def evaluate(model, cfg, teacher, batches, args):
    model.eval()
    rng = random.Random(7)
    asum = torch.zeros(cfg.block - 1, device="cuda")
    n = torch.zeros(cfg.block - 1, device="cuda")
    with torch.no_grad():
        for batch in batches:
            feats = teacher.run([r["ids"] for r in batch])
            for r, (taps, final) in zip(batch, feats):
                res = seq_loss(model, cfg, teacher, taps, final, r["ids"], r["p0"], r["thinking"],
                               args.anchors, args.gamma, rng, args.sel_coef, args.q_top_p, False)
                if res is None:
                    continue
                _, alpha, valid = res
                asum += alpha.sum(0)
                n += valid.float().sum(0)
    model.train()
    return tau_from(asum, n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--init", required=True, help="DFlash2 export dir (config.json + model.safetensors)")
    ap.add_argument("--data", required=True, help="glob of regen shards")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--warmup", type=int, default=60)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--budget", type=int, default=32768)
    ap.add_argument("--max-len", type=int, default=8192)
    ap.add_argument("--anchors", type=int, default=512)
    ap.add_argument("--gamma", type=float, default=7.0)
    ap.add_argument("--sel-coef", type=float, default=1.0)
    ap.add_argument("--q-top-p", type=float, default=0.9)
    ap.add_argument("--eval-rows", type=int, default=160)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--gpu-mem", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--max-steps", type=int, default=0)
    args = ap.parse_args()

    from safetensors.torch import load_file, save_file

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = D2Config.from_json(Path(args.init) / "config.json")
    rows = load_rows(args.data, args.max_len)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    held, rows = rows[: args.eval_rows], rows[args.eval_rows:]
    eval_batches = pack(held, args.budget)
    teacher = Teacher(args.target, cfg.taps, args.gpu_mem, args.budget, args.max_len)
    torch.manual_seed(args.seed)
    model = DFlash2(cfg).cuda().float()
    load_export(model, load_file(str(Path(args.init) / "model.safetensors")))
    print(f"[d2] rows {len(rows)} held {len(held)} params {param_count(model)/1e6:.1f}M", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    batches = pack(rows, args.budget)
    total = int(len(batches) * args.epochs)
    if args.max_steps:
        total = min(total, args.max_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))

    log = open(out / "train.jsonl", "a")
    alpha0, tau0 = evaluate(model, cfg, teacher, eval_batches, args)
    print(f"[d2] baseline tau {tau0:.3f} alpha {[round(x, 3) for x in alpha0]}", flush=True)
    log.write(json.dumps({"step": 0, "tau": tau0, "alpha": alpha0}) + "\n"); log.flush()
    best = tau0
    step, t0 = 0, time.time()
    while step < total:
        rng.shuffle(batches)
        for batch in batches:
            if step >= total:
                break
            feats = teacher.run([r["ids"] for r in batch])
            opt.zero_grad(set_to_none=True)
            lsum, nseq = 0.0, 0
            for r, (taps, final) in zip(batch, feats):
                res = seq_loss(model, cfg, teacher, taps, final, r["ids"], r["p0"], r["thinking"],
                               args.anchors, args.gamma, rng, args.sel_coef, args.q_top_p, True)
                if res is None:
                    continue
                loss = res[0] / len(batch)
                loss.backward()
                lsum += float(loss) * len(batch)
                nseq += 1
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 10 == 0:
                print(f"[d2] step {step}/{total} loss {lsum/max(nseq,1):.4f} gn {float(gn):.3f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {(time.time()-t0)/step:.2f}s/step", flush=True)
                log.write(json.dumps({"step": step, "loss": lsum / max(nseq, 1), "gn": float(gn)}) + "\n"); log.flush()
            if step % args.eval_every == 0 or step == total:
                alpha, tau = evaluate(model, cfg, teacher, eval_batches, args)
                print(f"[d2] eval step {step} tau {tau:.3f} (base {tau0:.3f}) alpha {[round(x, 3) for x in alpha]}", flush=True)
                log.write(json.dumps({"step": step, "tau": tau, "alpha": alpha}) + "\n"); log.flush()
                if tau > best:
                    best = tau
                    d = out / "best"
                    d.mkdir(exist_ok=True)
                    save_file(export_state_dict(model), str(d / "model.safetensors"))
                    (d / "config.json").write_text((Path(args.init) / "config.json").read_text())
                    (d / "receipt.json").write_text(json.dumps({"step": step, "tau": tau, "alpha": alpha,
                                                                 "tau_base": tau0, "alpha_base": alpha0}))
    print(f"[d2] done best tau {best:.3f} base {tau0:.3f}", flush=True)


if __name__ == "__main__":
    main()
