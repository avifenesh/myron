#!/usr/bin/env python3
"""Time what a warm oMLX prefix cache saves: a cold long prompt, the next turn, a sibling task, a repeat, and the
same prompt after a server restart.

usage: cache_probe.py PORT MODEL PANEL.jsonl --size 100000 --session NAME --phase first|restart --out FILE
The session name replaces bench_chat's random nonce, so the restart phase sends the same bytes as the first.
Sampling uses the model card's settings (temperature 1.0, top_p 0.95, top_k 64).
"""
import argparse
import json
import time
import urllib.request

TASK_A = "Write a detailed, well organized summary of the text above in about 300 words."
TASK_B = "List the ten most important named people, places or works in the text above, one line each."
FOLLOW = "Now give the same summary as five short bullet points."


def ask(port, model, messages, max_tokens, timeout):
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 1.0, "top_p": 0.95,
               "top_k": 64, "chat_template_kwargs": {"reasoning_effort": "high"}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.load(resp)
    usage = body["usage"]
    return body["choices"][0]["message"].get("content") or "", {
        "prompt_tokens": usage["prompt_tokens"],
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "ttft_s": round(usage["time_to_first_token"], 2),
        "prefill_tok_s": round(usage["prompt_tokens_per_second"], 1),
        "decode_tok_s": round(usage["generation_tokens_per_second"], 2),
        "completion_tokens": usage["completion_tokens"],
        "wall_s": round(time.time() - start, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port")
    ap.add_argument("model")
    ap.add_argument("panel")
    ap.add_argument("--size", type=int, default=100000, help="prompt size in tokens, at about 4 characters each")
    ap.add_argument("--domain", default="prose")
    ap.add_argument("--session", required=True)
    ap.add_argument("--phase", choices=["first", "restart"], required=True)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--timeout", type=int, default=7200)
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
    first = [{"role": "user", "content": doc + TASK_A}]
    report = {"size": args.size, "phase": args.phase}

    def run(name, messages):
        answer, row = ask(args.port, args.model, messages, args.max_tokens, args.timeout)
        report[name] = row
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=1)
        print(name, json.dumps(row), flush=True)
        return answer

    if args.phase == "first":
        answer = run("cold", first)
        run("next_turn", first + [{"role": "assistant", "content": answer or "(no answer)"},
                                  {"role": "user", "content": FOLLOW}])
        run("sibling_task", [{"role": "user", "content": doc + TASK_B}])
        run("repeat", first)
    else:
        run("after_restart", first)
        run("after_restart_repeat", first)


if __name__ == "__main__":
    main()
