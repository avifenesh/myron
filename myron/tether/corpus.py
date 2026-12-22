"""Multi-turn distillation corpus for Tether: the target model writes every assistant turn.

A drafter is trained on the target's own outputs, sampled the way it is served. Each input row is a
conversation skeleton: system prompt (optional), a list of user turns, a domain and a reasoning effort.
The target answers turn 1 for the whole batch, then turn 2 with its own answer in the history, and so
on, so later turns condition on the target's words, not a dataset's.

Output, one JSON object per line (the format myron.tether.train reads):
  {"sha", "domain", "effort", "system", "turns": [{"user", "assistant_content", "assistant_raw"}],
   "finish": [...], "teacher": MODEL}

    python -m myron.tether.corpus --model DIR --prompts a.jsonl b.jsonl --out out.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path


def load(paths, limit, seed):
    rows, seen = [], set()
    for p in paths:
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            users = [u for u in r.get("users", []) if isinstance(u, str) and u.strip()]
            if not users:
                continue
            sha = hashlib.sha256(json.dumps([r.get("system", ""), users]).encode()).hexdigest()
            if sha in seen:
                continue
            seen.add(sha)
            rows.append({"sha": sha, "domain": r.get("domain", "chat"), "effort": r.get("effort"),
                         "system": r.get("system", ""), "users": users})
    random.Random(seed).shuffle(rows)
    return rows[:limit] if limit else rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-context", type=int, default=32768)
    ap.add_argument("--max-new", type=int, default=3072)
    ap.add_argument("--batch", type=int, default=2048, help="conversations per generation wave")
    ap.add_argument("--efforts", default="low:0.35,medium:0.35,high:0.2,xhigh:0.1")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--max-seqs", type=int, default=256)
    ap.add_argument("--shard", default="0/1", help="i/n: take every n-th conversation starting at i")
    args = ap.parse_args()

    from vllm import LLM, SamplingParams

    rng = random.Random(args.seed)
    efforts = [(e.split(":")[0], float(e.split(":")[1])) for e in args.efforts.split(",")]
    rows = load(args.prompts, args.limit, args.seed)
    si, sn = (int(x) for x in args.shard.split("/"))
    rows = rows[si::sn]
    out = Path(args.out)
    done = set()
    if out.exists():
        done = {json.loads(line)["sha"] for line in open(out, encoding="utf-8") if line.strip()}
    rows = [r for r in rows if r["sha"] not in done]
    for r in rows:
        r["effort"] = r["effort"] or rng.choices([e for e, _ in efforts], [w for _, w in efforts])[0]
    llm = LLM(model=args.model, max_model_len=args.max_context, gpu_memory_utilization=args.gpu_mem,
              max_num_seqs=args.max_seqs, enable_prefix_caching=True,
              limit_mm_per_prompt={"image": 0, "video": 0}, seed=args.seed)
    tok = llm.get_tokenizer()
    sp = SamplingParams(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                        max_tokens=args.max_new, seed=args.seed)
    started, written, tokens = time.time(), 0, 0
    with open(out, "a", encoding="utf-8") as fh:
        for lo in range(0, len(rows), args.batch):
            wave = rows[lo:lo + args.batch]
            for r in wave:
                r["messages"] = ([{"role": "system", "content": r["system"]}] if r["system"] else [])
                r["turns"], r["finish"], r["alive"] = [], [], True
            for t in range(max(len(r["users"]) for r in wave)):
                live, prompts = [], []
                for r in wave:
                    if not r["alive"] or t >= len(r["users"]):
                        continue
                    msgs = r["messages"] + [{"role": "user", "content": r["users"][t]}]
                    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                                  reasoning_effort=r["effort"])
                    if hasattr(ids, "input_ids"):
                        ids = ids["input_ids"]
                    if len(ids) + 256 > args.max_context:
                        r["alive"] = False
                        continue
                    live.append(r)
                    prompts.append({"prompt_token_ids": list(ids)})
                if not live:
                    break
                for r, o in zip(live, llm.generate(prompts, sp, use_tqdm=False)):
                    c = o.outputs[0]
                    raw = c.text
                    tokens += len(c.token_ids)
                    r["messages"] += [{"role": "user", "content": r["users"][len(r["turns"])]},
                                      {"role": "assistant", "content": raw}]
                    r["turns"].append({"user": r["users"][len(r["turns"])], "assistant_content": raw,
                                       "assistant_raw": raw})
                    r["finish"].append(c.finish_reason)
                    if c.finish_reason != "stop":
                        r["alive"] = False
            for r in wave:
                if r["turns"]:
                    fh.write(json.dumps({"sha": r["sha"], "domain": r["domain"], "effort": r["effort"],
                                         "system": r["system"], "turns": r["turns"], "finish": r["finish"],
                                         "teacher": args.model}, ensure_ascii=False) + "\n")
                    written += 1
            fh.flush()
            rate = tokens / max(1.0, time.time() - started)
            print(json.dumps({"written": written, "of": len(rows), "gen_tokens": tokens,
                              "tok_per_s": round(rate)}), flush=True)


if __name__ == "__main__":
    main()
