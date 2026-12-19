#!/usr/bin/env python3
"""Time chat completions against a local oMLX server: cold prefill and sampled decode, median of N runs.

usage: bench_chat.py PORT MODEL PANEL.jsonl [--sizes 1000,8000] [--runs 3] [--max-tokens 256] [--extra JSON]
Sampling uses the model card's settings (temperature 1.0, top_p 0.95, top_k 64). Each prompt starts with
a fresh random nonce, new in every invocation, so no run reuses a cached prefix.
"""
import argparse
import json
import secrets
import statistics
import urllib.request


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port")
    ap.add_argument("model")
    ap.add_argument("panel")
    ap.add_argument("--sizes", default="1000,8000")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--domain", default="prose")
    ap.add_argument("--no-warmup", action="store_true", help="count the first run too (long prompts)")
    ap.add_argument("--task", default="Write a detailed, well organized summary of the text above in about 300 words.")
    ap.add_argument("--prompts", help="JSONL of {name, prompt}: time each prompt instead of the sized panel prompts")
    ap.add_argument("--extra", default="{}")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds to wait for one answer")
    args = ap.parse_args()
    texts = []
    with open(args.panel, encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            row = json.loads(line)
            if row["domain"] == args.domain:
                texts.append(row["text"])
    corpus = "\n".join(texts)
    report = {}
    if args.prompts:
        with open(args.prompts, encoding="utf-8") as fh:
            prompts = [json.loads(line) for line in fh if line.strip()]
        tokens = seconds = 0.0
        for index, row in enumerate(prompts):
            rows = []
            for run in range(args.runs + (index == 0)):
                payload = {"model": args.model, "max_tokens": args.max_tokens, "temperature": 1.0, "top_p": 0.95,
                           "top_k": 64, "chat_template_kwargs": {"reasoning_effort": "high"},
                           "messages": [{"role": "user", "content": f"Session {secrets.token_hex(8)}.\n\n{row['prompt']}"}],
                           **json.loads(args.extra)}
                req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/chat/completions",
                                             data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                    usage = json.load(resp)["usage"]
                if run or index:  # the very first request warms the kernels and is not counted
                    rows.append(usage)
            tokens += sum(r["completion_tokens"] for r in rows)
            seconds += sum(r["generation_duration"] for r in rows)
            report[row["name"]] = {"decode_tok_s": statistics.median(r["generation_tokens_per_second"] for r in rows),
                                   "decode_all": [round(r["generation_tokens_per_second"], 1) for r in rows],
                                   "completion_tokens": [r["completion_tokens"] for r in rows]}
        report["all"] = {"tokens": int(tokens), "decode_seconds": round(seconds, 2), "decode_tok_s": round(tokens / seconds, 2)}
        print(json.dumps(report))
        return
    for size in (int(s) for s in args.sizes.split(",")):
        rows = []
        for run in range(args.no_warmup, args.runs + 1):
            body = (corpus * (size * 4 // len(corpus) + 1))[: size * 4]
            prompt = f"Session {secrets.token_hex(8)}.\n\n{body}\n\n{args.task}"
            payload = {"model": args.model, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": args.max_tokens, "temperature": 1.0, "top_p": 0.95, "top_k": 64,
                       "chat_template_kwargs": {"reasoning_effort": "high"}, **json.loads(args.extra)}
            req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/chat/completions",
                                         data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                usage = json.load(resp)["usage"]
            if run:  # the first run warms the kernels and is not counted
                rows.append(usage)
        med = lambda key, rows=rows: statistics.median(r[key] for r in rows)
        report[str(size)] = {"prompt_tokens": rows[0]["prompt_tokens"], "runs": len(rows),
                             "prefill_tok_s": med("prompt_tokens_per_second"),
                             "decode_tok_s": med("generation_tokens_per_second"),
                             "ttft_s": med("time_to_first_token"),
                             "completion_tokens": [r["completion_tokens"] for r in rows],
                             "cached_tokens": [r.get("prompt_tokens_details", {}).get("cached_tokens") for r in rows],
                             "decode_all": [round(r["generation_tokens_per_second"], 2) for r in rows],
                             "prefill_all": [round(r["prompt_tokens_per_second"], 1) for r in rows]}
    print(json.dumps(report))


if __name__ == "__main__":
    main()
