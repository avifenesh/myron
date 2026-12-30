#!/usr/bin/env python3
"""Sessions decoding at the same time: N task prompts sent together, sampled with the model card's settings.

usage: conc_bench.py PORT MODEL TASKS.jsonl --names python,essay,sql --rounds 3 --max-tokens 384 --out FILE
Reports each request's own decode speed and the tokens per second of the whole round. The file is rewritten after every
counted round, with an "incomplete" entry until the last one.
"""
import argparse
import json
import os
import secrets
import statistics
import threading
import time
import urllib.request


def ask(port, model, prompt, max_tokens, out, index):
    payload = {"model": model, "max_tokens": max_tokens, "temperature": 1.0, "top_p": 0.95, "top_k": 64,
               "chat_template_kwargs": {"reasoning_effort": "high"},
               "messages": [{"role": "user", "content": f"Session {secrets.token_hex(8)}.\n\n{prompt}"}]}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.time()
    with urllib.request.urlopen(req, timeout=3600) as resp:
        usage = json.load(resp)["usage"]
    out[index] = {"decode_tok_s": round(usage["generation_tokens_per_second"], 2),
                  "completion_tokens": usage["completion_tokens"], "start": start, "end": time.time()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port")
    ap.add_argument("model")
    ap.add_argument("tasks")
    ap.add_argument("--names", required=True)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.rounds < 1:
        ap.error("--rounds: at least one round is needed")
    if not os.path.isdir(os.path.dirname(args.out) or "."):
        ap.error(f"--out: the directory of {args.out} does not exist")
    prompts = {}
    with open(args.tasks, encoding="utf-8") as fh:
        for row in map(json.loads, filter(str.strip, fh)):
            if prompts.setdefault(row["name"], row["prompt"]) != row["prompt"]:
                ap.error(f'{args.tasks} has two different tasks named "{row["name"]}"')
    names = args.names.split(",")
    if unknown := sorted(set(names) - set(prompts)):
        ap.error(f"--names: {args.tasks} has no task named {', '.join(unknown)}")
    rounds = []
    for number in range(args.rounds + 1):
        out = [None] * len(names)
        threads = [threading.Thread(target=ask, args=(args.port, args.model, prompts[n], args.max_tokens, out, i))
                   for i, n in enumerate(names)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if None in out:
            raise SystemExit(f"round {number}: a session failed")
        tokens = sum(r["completion_tokens"] for r in out)
        wall = max(r["end"] for r in out) - min(r["start"] for r in out)
        row = {"each_tok_s": [r["decode_tok_s"] for r in out], "tokens": tokens, "round_tok_s": round(tokens / wall, 2)}
        print(json.dumps(row), flush=True)
        if not number:  # the first round warms the kernels and is not counted
            continue
        rounds.append(row)
        each = [x for r in rounds for x in r["each_tok_s"]]
        report = {"sessions": len(names), "names": names, "rounds": rounds,
                  "each_tok_s_median": statistics.median(each), "each_tok_s_best": max(each),
                  "round_tok_s_median": statistics.median(r["round_tok_s"] for r in rounds),
                  "round_tok_s_best": max(r["round_tok_s"] for r in rounds)}
        if number < args.rounds:
            report["incomplete"] = f"{number} of {args.rounds} rounds"
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k != "rounds"}))


if __name__ == "__main__":
    main()
