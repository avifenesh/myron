#!/usr/bin/env python3
"""Time chat completions against a local oMLX server: cold prefill and sampled decode, median of N runs.

usage: bench_chat.py PORT MODEL PANEL.jsonl [--sizes 1000,8000] [--runs 3] [--max-tokens 256] [--extra JSON]
                     [--out FILE]
Sampling uses the model card's settings (temperature 1.0, top_p 0.95, top_k 64). Each prompt starts with
a fresh random nonce, new in every invocation, so no run reuses a cached prefix.

The report is one JSON object, printed at the end. When a request fails or the run is interrupted, it is printed
with the runs that finished and an "incomplete" entry (the size or task it stopped at, and the error), and the exit
status is not zero. --out also writes the report to a file. Until the run is complete it is in FILE.partial, replaced
after every counted request, so a process that is killed leaves its finished runs there: "incomplete" with a null error
means that the run never ended.
"""
import argparse
import json
import os
import secrets
import statistics
import sys
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from out_file import out_file, save


def ask(args, content):
    """Send one prompt and return the server's usage block."""
    payload = {"model": args.model, "messages": [{"role": "user", "content": content}],
               "max_tokens": args.max_tokens, "temperature": 1.0, "top_p": 0.95, "top_k": 64,
               "chat_template_kwargs": {"reasoning_effort": "high"}, **json.loads(args.extra)}
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/chat/completions",
                                 data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=args.timeout) as resp:
        return json.load(resp)["usage"]


def time_sizes(args, sizes, corpus, report, keep):
    """Fill one entry per prompt size. Each entry is up to date after every counted run."""
    for size in sizes:
        report["incomplete"]["step"] = str(size)
        keep()
        rows = []
        for run in range(args.no_warmup, args.runs + 1):
            body = (corpus * (size * 4 // len(corpus) + 1))[: size * 4]
            usage = ask(args, f"Session {secrets.token_hex(8)}.\n\n{body}\n\n{args.task}")
            if not run:  # the first run warms the kernels and is not counted
                continue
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
            keep()


def time_tasks(args, tasks, report, keep):
    """Fill one entry per task in the same way, then the total over all of them."""
    tokens = seconds = 0.0
    for index, (name, prompt) in enumerate(tasks):
        report["incomplete"]["step"] = name
        keep()
        rows = []
        for run in range(args.runs + (index == 0)):
            usage = ask(args, f"Session {secrets.token_hex(8)}.\n\n{prompt}")
            if not run and not index:  # the very first request warms the kernels and is not counted
                continue
            rows.append(usage)
            report[name] = {"decode_tok_s": statistics.median(r["generation_tokens_per_second"] for r in rows),
                            "decode_all": [round(r["generation_tokens_per_second"], 1) for r in rows],
                            "completion_tokens": [r["completion_tokens"] for r in rows]}
            keep()
        tokens += sum(r["completion_tokens"] for r in rows)
        seconds += sum(r["generation_duration"] for r in rows)
    report["all"] = {"tokens": int(tokens), "decode_seconds": round(seconds, 2), "decode_tok_s": round(tokens / seconds, 2)}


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
    ap.add_argument("--prompts", help="JSONL of {name, prompt}: time each prompt instead of the sized panel prompts. "
                                      "Names are unique; all (the pooled total) and incomplete are taken")
    ap.add_argument("--extra", default="{}")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds to wait for one answer")
    ap.add_argument("--out", type=out_file, help="also write the report to this file; until it is complete, to FILE.partial")
    args = ap.parse_args()
    if args.runs < 1:
        ap.error("--runs: at least one run is needed")
    sizes, tasks = [int(s) for s in args.sizes.split(",")], []
    if args.prompts:
        with open(args.prompts, encoding="utf-8") as fh:
            tasks = [(row["name"], row["prompt"]) for row in map(json.loads, filter(str.strip, fh))]
    # Every size or task is one entry of the report.
    names, option = ([name for name, _ in tasks], "--prompts") if args.prompts else (sizes, "--sizes")
    for name in names:
        if name in ("all", "incomplete"):
            ap.error(f'{option}: the report has its own "{name}" entry, give that task another name')
        if names.count(name) > 1:
            ap.error(f'{option}: "{name}" is there twice, and the second would replace the first in the report')
    texts = []
    with open(args.panel, encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            row = json.loads(line)
            if row["domain"] == args.domain:
                texts.append(row["text"])
    report = {"incomplete": {"step": None, "error": None}}

    def keep():
        save(report, args.out, finished="incomplete" not in report, indent=None)

    try:
        if args.prompts:
            time_tasks(args, tasks, report, keep)
        else:
            time_sizes(args, sizes, "\n".join(texts), report, keep)
        del report["incomplete"]
    except BaseException as error:  # Ctrl-C too
        report["incomplete"]["error"] = repr(error)
        raise
    finally:
        print(json.dumps(report), flush=True)
        keep()


if __name__ == "__main__":
    main()
