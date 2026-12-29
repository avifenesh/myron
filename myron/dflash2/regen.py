"""Regenerate assistant turns with the target itself, as served.

DFlash2 acceptance depends on the drafter seeing the target's own outputs (SpecForge's DFlash2
recipe calls regenerated data critical; off-policy acceptance plateaus). Our serving samples with
the provider's settings, so the responses here are samples too, not greedy:
  thinking (default):  temperature 1.0, top_p 0.95, top_k 20
  non-thinking:        temperature 0.7, top_p 0.8, top_k 20, presence_penalty 1.5

Output cap: --max-new defaults to 32768 tokens, the output length the Qwen3 model cards recommend
(thinking traces cut before </think> would teach the drafter only the reasoning distribution).
Rows that stop at the cap keep finish == "length" and the trainer excludes them by default.

Writes token ids (prompt rendered by the model's chat template, response as generated), so the
trainer never re-tokenizes. One JSON object per line:
  {"sha", "domain", "thinking", "prompt_ids", "response_ids", "finish"}

A run resumes by skipping the prompts whose sha is in some shard_*.jsonl of the output directory. Its own
shards are numbered on from the highest one there, and a finished shard is never replaced.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import random
import re
import time

# The provider's sampling by `thinking`. The trainer builds its targets from this table, so they are the
# distribution the rows were drawn from and memra verifies against.
SAMPLING = {
    True: dict(temperature=1.0, top_p=0.95, top_k=20, presence_penalty=0.0),
    False: dict(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5),
}


def load_prompts(paths: list[str]) -> list[dict]:
    seen: set[str] = set()
    out: list[dict] = []
    for p in paths:
        with open(p) as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                msgs = [m for m in r.get("messages", []) if m.get("role") in ("system", "user")]
                if not msgs or not any(m["role"] == "user" and m.get("content") for m in msgs):
                    continue
                sha = r.get("prompt_sha256") or hashlib.sha256(
                    json.dumps(msgs, sort_keys=True).encode()
                ).hexdigest()
                if sha in seen:
                    continue
                seen.add(sha)
                out.append({"sha": sha, "domain": r.get("domain", "unknown"), "messages": msgs})
    return out


def claim_shard(out_dir: str) -> str:
    """Create the next numbered shard, empty, and return its path. Creating it takes the number: a second run on
    the same directory gets another one."""
    taken = [int(m[1]) for f in os.listdir(out_dir) if (m := re.fullmatch(r"shard_(\d+)\.jsonl", f))]
    n = max(taken, default=-1) + 1
    while True:
        path = os.path.join(out_dir, f"shard_{n:04d}.jsonl")
        try:
            open(path, "x").close()
            return path
        except FileExistsError:
            n += 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-prompt", type=int, default=3072)
    ap.add_argument(
        "--max-new", type=int, default=32768,
        help="Output token cap per response (Qwen3 recommends 32768); max_model_len is sized to max-prompt + max-new",
    )
    ap.add_argument("--nothink-frac", type=float, default=0.15)
    ap.add_argument("--shard", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--max-seqs", type=int, default=512)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams, TokensPrompt

    rng = random.Random(args.seed)
    files = sorted(sum((glob.glob(p) for p in args.prompts), []))
    prompts = load_prompts(files)
    rng.shuffle(prompts)
    if args.limit:
        prompts = prompts[: args.limit]
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    os.makedirs(args.out_dir, exist_ok=True)
    done = set()
    for f in glob.glob(os.path.join(args.out_dir, "shard_*.jsonl")):
        with open(f) as fh:
            for line in fh:
                done.add(json.loads(line)["sha"])
    todo = [p for p in prompts if p["sha"] not in done]
    print(f"prompts {len(prompts)} done {len(done)} todo {len(todo)}", flush=True)

    llm = LLM(
        model=args.model,
        trust_remote_code=True,
        max_model_len=args.max_prompt + args.max_new + 16,
        gpu_memory_utilization=args.gpu_mem,
        enable_prefix_caching=True,
        max_num_seqs=args.max_seqs,
    )
    for s0 in range(0, len(todo), args.shard):
        chunk = todo[s0 : s0 + args.shard]
        reqs, params, metas = [], [], []
        for p in chunk:
            thinking = rng.random() >= args.nothink_frac
            ids = tok.apply_chat_template(
                p["messages"], add_generation_prompt=True, tokenize=True, enable_thinking=thinking
            )
            if hasattr(ids, "keys"):
                ids = ids["input_ids"]
            ids = list(map(int, ids))
            if len(ids) > args.max_prompt:
                continue
            seed = int(p["sha"][:8], 16)
            reqs.append(TokensPrompt(prompt_token_ids=ids))
            params.append(SamplingParams(**SAMPLING[thinking], max_tokens=args.max_new, seed=seed))
            metas.append((p, thinking, ids))
        t0 = time.time()
        outs = llm.generate(reqs, params, use_tqdm=False)
        n_tok = 0
        n_len = 0
        path = claim_shard(args.out_dir)
        with open(path + ".tmp", "w") as f:
            for (p, thinking, ids), o in zip(metas, outs):
                c = o.outputs[0]
                n_tok += len(c.token_ids)
                n_len += c.finish_reason == "length"
                f.write(json.dumps({
                    "sha": p["sha"], "domain": p["domain"], "thinking": thinking,
                    "prompt_ids": ids, "response_ids": list(map(int, c.token_ids)),
                    "finish": c.finish_reason,
                }) + "\n")
        os.replace(path + ".tmp", path)
        dt = time.time() - t0
        print(
            f"{os.path.basename(path)}: {len(outs)} rows, {n_tok} tokens, {n_tok / dt:.0f} tok/s, {dt:.0f} s, "
            f"{n_len} cut at max_new={args.max_new} (finish=length)",
            flush=True,
        )


if __name__ == "__main__":
    main()
