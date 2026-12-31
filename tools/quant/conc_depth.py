#!/usr/bin/env python3
"""Sessions on one long cached document at the same time: the same document, a different task each.

usage: conc_depth.py PORT MODEL PANEL.jsonl --size 1100000 --session NAME --sessions 3 --max-tokens 256 --out FILE
The document bytes equal cache_probe.py's for the same size and session, so each session restores the stored prefix.
Pass --plain with a UTF-8 text file in place of the panel to run the same workload on your own prose.
The size is in groups of four characters. Read prompt_tokens for the actual token count.
Until the last round, and when a session failed, the report is in FILE.partial.
"""
import argparse
import http.client
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from out_file import out_file, save

TASKS = ["List the ten most important named people, places or works in the text above, one line each.",
         "Write five quiz questions about the text above, each with its answer.",
         "Describe the three main themes of the text above in one paragraph each.",
          "Write a detailed, well organized summary of the text above in about 300 words."]
RECALL = [
    "What is the session identifier on the first line? Return only the identifier without the final period.",
    "Copy the first line of this document, including the word Session and its identifier. No explanation.",
    "Find the identifier immediately following the word Session at the very beginning. Give just the full identifier.",
]


def document(path, domain, size, session, *, plain=False):
    with open(path, encoding="utf-8") as fh:
        if plain:
            corpus = fh.read()
        else:
            next(fh, None)
            corpus = "\n".join(row["text"] for row in map(json.loads, fh) if row["domain"] == domain)
    if not corpus:
        raise ValueError("Document corpus is empty")
    body = (corpus * (size * 4 // len(corpus) + 1))[: size * 4]
    return f"Session {session}.\n\n{body}\n\n"


def response_stats(response):
    choice = response["choices"][0]
    message = choice["message"]
    return {
        "finish_reason": choice["finish_reason"],
        "answer_chars": len(message.get("content") or ""),
        "reasoning_chars": len(message.get("reasoning_content") or message.get("reasoning") or ""),
    }


def ask(port, model, doc, task, max_tokens, out, index, timeout, reference):
    payload = {"model": model, "messages": [{"role": "user", "content": doc + task}], "max_tokens": max_tokens,
               "temperature": 1.0, "top_p": 0.95, "top_k": 64, "chat_template_kwargs": {"reasoning_effort": "high"}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            response = json.load(resp)
        usage = response["usage"]
        result = {**response_stats(response), "prompt_tokens": usage["prompt_tokens"],
                  "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                  "ttft_s": round(usage["time_to_first_token"], 2),
                  "decode_tok_s": round(usage["generation_tokens_per_second"], 2),
                  "completion_tokens": usage["completion_tokens"]}
        if reference is not None:
            answer = response["choices"][0]["message"].get("content") or ""
            expected = f"Session {reference}." if index == 1 else reference
            result["matched"] = answer.strip() == expected
    except urllib.error.HTTPError as exc:
        result = {"error": "http", "status": exc.code}
        exc.close()
    except (OSError, http.client.HTTPException) as exc:
        cause = exc.reason if isinstance(exc, urllib.error.URLError) else exc
        result = {"error": "timeout" if isinstance(cause, TimeoutError) else "transport"}
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        result = {"error": "response"}
    out[index] = {**result, "wall_s": round(time.monotonic() - start, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port")
    ap.add_argument("model")
    ap.add_argument("panel")
    ap.add_argument("--plain", action="store_true", help="Read a local UTF-8 document instead of a JSONL panel")
    ap.add_argument("--size", type=int, required=True)
    ap.add_argument("--domain", default="prose")
    ap.add_argument("--session", required=True)
    ap.add_argument("--recall", action="store_true", help="Check first-line retrieval with up to three questions")
    ap.add_argument("--sessions", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--timeout", type=int, default=14400)
    ap.add_argument("--out", type=out_file, required=True)
    args = ap.parse_args()
    tasks = RECALL if args.recall else TASKS
    if not 1 <= args.sessions <= len(tasks) or min(args.size, args.rounds, args.max_tokens) <= 0:
        ap.error(f"Use 1 to {len(tasks)} sessions and positive sizes, rounds and token counts")
    doc = document(args.panel, args.domain, args.size, args.session, plain=args.plain)
    report = {"size": args.size, "sessions": args.sessions, "rounds": []}
    if args.recall:
        report["task"] = "first_line"
    failed = False
    for number in range(args.rounds):
        out = [None] * args.sessions
        threads = [threading.Thread(target=ask, args=(args.port, args.model, doc, tasks[i], args.max_tokens,
                                                     out, i, args.timeout, args.session if args.recall else None))
                   for i in range(args.sessions)]
        start = time.monotonic()
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        row = {"wall_s": round(time.monotonic() - start, 2), "each": out}
        report["rounds"].append(row)
        failed = failed or any(entry is None or "error" in entry for entry in out)
        written = save(report, args.out, finished=number == args.rounds - 1 and not failed)
        print(json.dumps(row), flush=True)
    if failed:
        raise SystemExit(f"a session failed; inspect the affected round in {written}")
    if args.recall and any(not row["matched"] or row["finish_reason"] != "stop"
                           for run in report["rounds"] for row in run["each"]):
        raise SystemExit("incomplete answer or first-line recall mismatch")


if __name__ == "__main__":
    main()
