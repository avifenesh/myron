"""Multi-turn distillation corpus for Tether: the target model writes every assistant turn.

A drafter is trained on the target's own outputs, sampled the way it is served. Each input row is a
conversation skeleton: system prompt (optional), a list of user turns, a domain and a reasoning effort.
The target answers turn 1, then turn 2 with its own answer in the history, and so on, so later turns
condition on the target's words, not a dataset's. Conversations run concurrently on vLLM's async
engine and each moves to its next turn as soon as its answer is done, so the batch stays full.

History is sent back the way an API client sends it: each answer is split by the serving engine's
reasoning parser into reasoning and content, and the chat template renders the next turn from those.

Output, one JSON object per assistant turn (pre-tokenized rows, as myron.tether.train reads them):
  {"sha", "turn", "domain", "effort", "prompt_ids", "response_ids", "finish", "teacher"}
The prompt ids are exactly what the target was given and the response ids exactly what it sampled.

    python -m myron.tether.corpus --model DIR --prompts a.jsonl b.jsonl --out out.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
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
    ap.add_argument("--inflight", type=int, default=1024, help="conversations in flight at once")
    ap.add_argument("--efforts", default="low:0.35,medium:0.35,high:0.2,xhigh:0.1")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--seed", type=int, default=20261222)
    ap.add_argument("--gpu-mem", type=float, default=0.92)
    ap.add_argument("--max-seqs", type=int, default=512)
    ap.add_argument("--shard", default="0/1", help="i/n: take every n-th conversation starting at i")
    ap.add_argument("--quantization", default=None,
                    help="online weight quantization for generation only, e.g. fp8; the text, not logits, is kept")
    ap.add_argument("--reverse", action="store_true",
                    help="work the shard from its end (a second generator on a shard another box works from the start)")
    ap.add_argument("--kv-cache-dtype", default="auto", help="auto (model dtype) or fp8: twice the sequences in flight")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="harvest/output jsonl files whose conversation shas are skipped (rows already generated)")
    ap.add_argument("--panel", action="append", default=[],
                    help="eval panel jsonl (file or dir): prompts sharing a 13-word shingle with it are skipped")
    ap.add_argument("--continue-truncated", action="store_true",
                    help="keep a turn cut at --max-new in the history and go on to the next user turn")
    ap.add_argument("--reasoning-parser", default="muse_glimmer", help="vLLM reasoning parser for history; '' keeps raw text")
    args = ap.parse_args()

    import asyncio

    # An exact 4-bit checkpoint (quant_method mlx_affine) needs its vLLM method before the engine exists.
    from myron.tether.train import _register_teacher_quant

    _register_teacher_quant(args.model)
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs, SamplingParams
    from vllm.v1.engine.async_llm import AsyncLLM

    rng = random.Random(args.seed)
    efforts = [(e.split(":")[0], float(e.split(":")[1])) for e in args.efforts.split(",")]
    rows = load(args.prompts, args.limit, args.seed)
    skip = set()
    for fp in args.exclude:
        with open(fp, encoding="utf-8") as fh_x:
            for line in fh_x:
                if line.strip():
                    skip.add(json.loads(line).get("sha"))
    n0 = len(rows)
    rows = [r for r in rows if r["sha"] not in skip]
    n_dup = n0 - len(rows)
    n_panel = 0
    if args.panel:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "tether"))
        from stream_corpus import panel_texts, shingles

        bad: set[int] = set()
        for t in panel_texts(args.panel):
            bad |= shingles(t)
        keep = [r for r in rows if not (shingles("\n".join([r["system"]] + r["users"])) & bad)]
        n_panel = len(rows) - len(keep)
        rows = keep
    print(json.dumps({"prompts": n0, "already_generated": n_dup, "panel_overlap": n_panel, "new": len(rows)}), flush=True)
    si, sn = (int(x) for x in args.shard.split("/"))
    rows = rows[si::sn]
    if args.reverse:
        rows = rows[::-1]
    out = Path(args.out)
    done = set()
    if out.exists():
        done = {json.loads(line)["sha"] for line in open(out, encoding="utf-8") if line.strip()}
    rows = [r for r in rows if r["sha"] not in done]
    for r in rows:
        r["effort"] = r["effort"] or rng.choices([e for e, _ in efforts], [w for _, w in efforts])[0]
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    parser = None
    if args.reasoning_parser:
        from vllm.reasoning import ReasoningParserManager
        parser = ReasoningParserManager.get_reasoning_parser(args.reasoning_parser)(tok)

    async def run() -> None:
        engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
            model=args.model, max_model_len=args.max_context, gpu_memory_utilization=args.gpu_mem,
            max_num_seqs=args.max_seqs, enable_prefix_caching=True, quantization=args.quantization,
            kv_cache_dtype=args.kv_cache_dtype,
            disable_log_stats=False,
            limit_mm_per_prompt={"image": 0, "video": 0}, seed=args.seed))
        stats = {"written": 0, "convs": 0, "tokens": 0}
        started = time.time()
        fh = open(out, "a", encoding="utf-8")
        gate = asyncio.Semaphore(args.inflight)

        async def conversation(r: dict, n: int) -> None:
            # Each conversation advances on its own, so the engine batch never waits for a wave's tail.
            async with gate:
                messages = [{"role": "system", "content": r["system"]}] if r["system"] else []
                for t, user in enumerate(r["users"]):
                    msgs = messages + [{"role": "user", "content": user}]
                    ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True,
                                                  reasoning_effort=r["effort"])
                    if hasattr(ids, "keys"):
                        ids = ids["input_ids"]
                    ids = list(ids)
                    if len(ids) + 256 > args.max_context:
                        break
                    sp = SamplingParams(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                                        max_tokens=min(args.max_new, args.max_context - len(ids)),
                                        skip_special_tokens=False)
                    # No per-request seed: seeded requests take vLLM's per-request sampling path, which
                    # cost about 4x throughput at 512 sequences. The engine seed is set above.
                    final = None
                    async for o in engine.generate({"prompt_token_ids": ids}, sp, request_id=f"{r['sha'][:16]}-{t}"):
                        final = o
                    c = final.outputs[0]
                    stats["tokens"] += len(c.token_ids)
                    fh.write(json.dumps({"sha": r["sha"], "turn": t, "domain": r["domain"], "effort": r["effort"],
                                         "prompt_ids": ids, "response_ids": list(c.token_ids),
                                         "finish": c.finish_reason, "teacher": args.model}) + "\n")
                    stats["written"] += 1
                    if c.finish_reason != "stop" and not args.continue_truncated:
                        break
                    reasoning, content = (parser.extract_reasoning(c.text, None) if parser else (None, c.text))
                    answer = {"role": "assistant", "content": content or ""}
                    if reasoning:
                        answer["reasoning_content"] = reasoning
                    messages = msgs + [answer]
                stats["convs"] += 1

        async def report() -> None:
            while True:
                await asyncio.sleep(60)
                await engine.do_log_stats()
                fh.flush()
                rate = stats["tokens"] / max(1.0, time.time() - started)
                print(json.dumps({"written": stats["written"], "convs": stats["convs"], "of": len(rows),
                                  "gen_tokens": stats["tokens"], "tok_per_s": round(rate)}), flush=True)

        reporter = asyncio.create_task(report())
        await asyncio.gather(*(conversation(r, n) for n, r in enumerate(rows)))
        reporter.cancel()
        fh.close()
        print(json.dumps({"done": True, **stats}), flush=True)
        engine.shutdown()

    asyncio.run(run())

if __name__ == "__main__":
    main()
