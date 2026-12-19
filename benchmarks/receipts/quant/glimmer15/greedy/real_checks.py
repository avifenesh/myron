#!/usr/bin/env python3
"""Greedy output of three prompts through an oMLX server: alone, then all at once.

Not run against real weights yet. Standard library only.

  # 1. dflash_enabled false for the model, restart, then:
  python3 real_checks.py run --tag solo-plain --prompts p1.txt p2.txt p3.txt
  # 2. dflash_enabled true, scheduler.max_concurrent_requests 3, restart, then:
  python3 real_checks.py run --tag solo-spec --prompts p1.txt p2.txt p3.txt
  python3 real_checks.py run --tag concurrent --concurrent --prompts p1.txt p2.txt p3.txt
  # 3. first divergence per prompt:
  python3 real_checks.py compare solo-plain solo-spec concurrent

Each run should start from the same cache state (cold, or the same stored
prefix), otherwise a prefix-cache hit changes the path being compared.
"""

import argparse
import json
import threading
import time
import urllib.request
from pathlib import Path

OUT = Path("~/.cache/glimmer15/batched/real").expanduser()


def ask(base, model, prompt, max_tokens, result, index):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": False,
    }
    request = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.time()
    with urllib.request.urlopen(request, timeout=3600) as response:
        reply = json.load(response)
    seconds = time.time() - started
    usage = reply.get("usage", {})
    result[index] = {
        "text": reply["choices"][0]["message"].get("content") or "",
        "reasoning": reply["choices"][0]["message"].get("reasoning_content") or "",
        "completion_tokens": usage.get("completion_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "seconds": seconds,
    }


def run(args):
    prompts = [Path(p).read_text() for p in args.prompts]
    result = [None] * len(prompts)
    if args.concurrent:
        threads = [
            threading.Thread(
                target=ask,
                args=(args.base, args.model, p, args.max_tokens, result, i),
            )
            for i, p in enumerate(prompts)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    else:
        for i, p in enumerate(prompts):
            ask(args.base, args.model, p, args.max_tokens, result, i)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.tag}.json").write_text(json.dumps(result, indent=1))
    for i, row in enumerate(result):
        rate = (row["completion_tokens"] or 0) / row["seconds"]
        print(
            f"{args.tag} prompt {i}: prompt_tokens={row['prompt_tokens']} "
            f"completion_tokens={row['completion_tokens']} "
            f"{row['seconds']:.1f}s end-to-end {rate:.1f} tok/s (includes prefill)"
        )


def compare(args):
    runs = {tag: json.loads((OUT / f"{tag}.json").read_text()) for tag in args.tags}
    base_tag = args.tags[0]
    for index in range(len(runs[base_tag])):
        want = runs[base_tag][index]
        want_text = want["reasoning"] + "\x00" + want["text"]
        for tag in args.tags[1:]:
            got = runs[tag][index]
            got_text = got["reasoning"] + "\x00" + got["text"]
            first = next(
                (i for i, (a, b) in enumerate(zip(want_text, got_text)) if a != b),
                None,
            )
            if first is None and len(want_text) != len(got_text):
                first = min(len(want_text), len(got_text))
            if first is None:
                print(f"prompt {index}: {tag} == {base_tag} ({len(got_text)} chars)")
            else:
                print(
                    f"prompt {index}: {tag} diverges from {base_tag} at char {first} "
                    f"of {len(want_text)}: {want_text[max(0, first - 40):first + 40]!r} "
                    f"vs {got_text[max(0, first - 40):first + 40]!r}"
                )


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(required=True)
    r = sub.add_parser("run")
    r.add_argument("--base", default="http://127.0.0.1:8017")
    r.add_argument("--model", required=True)
    r.add_argument("--tag", required=True)
    r.add_argument("--prompts", nargs="+", required=True)
    r.add_argument("--max-tokens", type=int, default=600)
    r.add_argument("--concurrent", action="store_true")
    r.set_defaults(func=run)
    c = sub.add_parser("compare")
    c.add_argument("tags", nargs="+")
    c.set_defaults(func=compare)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
