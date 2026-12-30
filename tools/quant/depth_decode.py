#!/usr/bin/env python3
"""Decode speed on a long cached prompt: the same request N times, sampled with the model card's settings.

usage: depth_decode.py PORT MODEL PANEL.jsonl --size 280000 --session NAME --runs 5 --max-tokens 256 --out FILE
The prompt bytes equal cache_probe.py's first request for the same size and session, so a stored prefix is reused.
The file is rewritten after every counted run, with an "incomplete" entry until the last one.
"""
import argparse
import json
import os
import statistics
import urllib.request

TASK_A = "Write a detailed, well organized summary of the text above in about 300 words."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port")
    ap.add_argument("model")
    ap.add_argument("panel")
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--domain", default="prose")
    ap.add_argument("--session", required=True)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.runs < 1:
        ap.error("--runs: at least one run is needed")
    if not os.path.isdir(os.path.dirname(args.out) or "."):
        ap.error(f"--out: the directory of {args.out} does not exist")
    texts = []
    with open(args.panel, encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            row = json.loads(line)
            if row["domain"] == args.domain:
                texts.append(row["text"])
    corpus = "\n".join(texts)
    body = (corpus * (args.size * 4 // len(corpus) + 1))[: args.size * 4]
    messages = [{"role": "user", "content": f"Session {args.session}.\n\n{body}\n\n" + TASK_A}]
    rows = []
    for run in range(args.runs + 1):
        payload = {"model": args.model, "messages": messages, "max_tokens": args.max_tokens, "temperature": 1.0,
                   "top_p": 0.95, "top_k": 64, "chat_template_kwargs": {"reasoning_effort": "high"}}
        req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/chat/completions",
                                     data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=args.timeout) as resp:
            usage = json.load(resp)["usage"]
        row = {"prompt_tokens": usage["prompt_tokens"],
               "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
               "ttft_s": round(usage["time_to_first_token"], 2),
               "decode_tok_s": round(usage["generation_tokens_per_second"], 2),
               "completion_tokens": usage["completion_tokens"]}
        print(json.dumps(row), flush=True)
        if run and not row["cached_tokens"]:
            raise SystemExit("the prompt was not restored from the cache")
        if not run:  # the first request after a start compiles kernels and is not counted
            continue
        rows.append(row)
        report = {"size": args.size, "runs": rows,
                  "decode_tok_s_median": statistics.median(r["decode_tok_s"] for r in rows),
                  "decode_tok_s_best": max(r["decode_tok_s"] for r in rows)}
        if run < args.runs:
            report["incomplete"] = f"{run} of {args.runs} runs"
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "runs"}))


if __name__ == "__main__":
    main()
