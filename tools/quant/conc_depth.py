#!/usr/bin/env python3
"""Sessions on one long cached document at the same time: the same document, a different task each.

usage: conc_depth.py PORT MODEL PANEL.jsonl --size 1100000 --session NAME --sessions 3 --max-tokens 256 --out FILE
The document bytes equal cache_probe.py's for the same size and session, so each session restores the stored prefix.
"""
import argparse
import json
import threading
import time
import urllib.request

TASKS = ["List the ten most important named people, places or works in the text above, one line each.",
         "Write five quiz questions about the text above, each with its answer.",
         "Describe the three main themes of the text above in one paragraph each.",
         "Write a detailed, well organized summary of the text above in about 300 words."]


def ask(port, model, doc, task, max_tokens, out, index, timeout):
    payload = {"model": model, "messages": [{"role": "user", "content": doc + task}], "max_tokens": max_tokens,
               "temperature": 1.0, "top_p": 0.95, "top_k": 64, "chat_template_kwargs": {"reasoning_effort": "high"}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        usage = json.load(resp)["usage"]
    out[index] = {"prompt_tokens": usage["prompt_tokens"],
                  "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                  "ttft_s": round(usage["time_to_first_token"], 2),
                  "decode_tok_s": round(usage["generation_tokens_per_second"], 2),
                  "completion_tokens": usage["completion_tokens"], "wall_s": round(time.time() - start, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port")
    ap.add_argument("model")
    ap.add_argument("panel")
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--domain", default="prose")
    ap.add_argument("--session", required=True)
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--timeout", type=int, default=14400)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    texts = []
    with open(args.panel, encoding="utf-8") as fh:
        next(fh)
        for line in fh:
            row = json.loads(line)
            if row["domain"] == args.domain:
                texts.append(row["text"])
    corpus = "\n".join(texts)
    body = (corpus * (args.size * 4 // len(corpus) + 1))[: args.size * 4]
    doc = f"Session {args.session}.\n\n{body}\n\n"
    report = {"size": args.size, "sessions": args.sessions, "rounds": []}
    failed = False
    for number in range(args.rounds):
        out = [None] * args.sessions
        threads = [threading.Thread(target=ask, args=(args.port, args.model, doc, TASKS[i], args.max_tokens, out, i, args.timeout))
                   for i in range(args.sessions)]
        start = time.time()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        row = {"wall_s": round(time.time() - start, 2), "each": out}
        report["rounds"].append(row)
        failed = failed or None in out
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)
        print(json.dumps(row), flush=True)
    if failed:
        raise SystemExit("a session failed: its entry is null")


if __name__ == "__main__":
    main()
