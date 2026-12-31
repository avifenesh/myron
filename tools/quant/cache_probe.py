#!/usr/bin/env python3
"""Time what a warm oMLX prefix cache saves: a first long prompt, the next turn, a sibling task, a repeat, and the
same prompt after a server restart.

usage: cache_probe.py PORT MODEL PANEL.jsonl --size 100000 --session NAME --phase first|restart --out FILE
The session name replaces bench_chat's random nonce, so the restart phase sends the same bytes as the first.
Sampling uses the model card's settings (temperature 1.0, top_p 0.95, top_k 64). Until the last request of the phase the
report is in FILE.partial.

Every request is streamed. Per request the report holds two times to the first token:
  client_ttft_s  this client's clock, from sending the request to the first content or reasoning delta that is
                 not empty. It includes what the server does before it starts its own clock, such as loading the
                 model on the first request after a start.
  ttft_s         the server's own figure (usage.time_to_first_token), under the key the earlier receipts used.
model_load_s is the load time the server reports (it reports loads above one second, else null), server_total_s
its own total, wall_s this client's clock for the whole request.

The first row is called cold, or first_cached when the server restored part of the prompt from an earlier run of the
session (a server that reports no figure leaves cached_tokens null under cold). next_turn follows the model's visible
answer, or a fixed one of about 300 words when there was none, as when --max-tokens ends inside the reasoning. Its
row says which ("assistant": "model" or "fixed") and how long that answer was (assistant_chars).
"""
import argparse
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from out_file import out_file, save

TASK_A = "Write a detailed, well organized summary of the text above in about 300 words."
TASK_B = "List the ten most important named people, places or works in the text above, one line each."
FOLLOW = "Now give the same summary as five short bullet points."
# The answer the next turn follows when the model showed none: it adds as many new tokens as a real one.
ANSWER = """The text above is a set of encyclopedia articles, placed one after another without a common theme. Each \
article opens with a short definition of its subject and then moves through that subject in sections, so the \
collection reads as a series of separate portraits and not as one argument.

People take up the largest share. The biographies follow a similar order: family and early years, education, the work \
that made the person known, the later career, and the judgement of critics and historians. They rely on dates, places \
and the titles of works to keep the account in sequence.

A second group covers places and structures. These articles give the location first, then the history of settlement \
or construction, and then the present use. Figures for area, height, population and cost appear often, usually with \
the source they were taken from.

A third group deals with nature. Species are introduced by their scientific name, their appearance and their range, \
followed by diet, reproduction and conservation status. The language is more technical here, and the authors state \
clearly where the evidence is thin or where specialists disagree.

The remaining articles describe events and works of art: battles, storms, sports seasons, songs, films and games. \
They explain the background, give a short account of what happened, and end with the consequences or the reception. \
Reviews are quoted in brief, both favourable and critical, and sales or casualty figures are compared with earlier \
cases.

Across the whole text the tone stays neutral. Claims are tied to sources, opinions are attributed to the people who \
held them, and uncertain points are marked as such. A reader who wants the main idea of any article can find it in \
the opening paragraph, while the later sections hold the detail, the numbers and the exceptions that support it."""


def read_stream(lines, clock):
    """Read a streamed chat completion. Returns the answer, the clock at the first delta, and the usage.

    The server opens every stream with a keep-alive chunk (role assistant, empty content) and repeats it during
    a long prefill, so only a content or reasoning delta that is not empty counts as the first token. The usage
    comes in the last chunk, which has no choices. Reasoning is timed but is not part of the answer.
    """
    answer, first, usage = [], None, None
    for raw in lines:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:"):].strip()
        if data == "[DONE]":
            break
        chunk = json.loads(data)
        if chunk.get("error"):
            raise RuntimeError(f"the server reported an error: {chunk['error']}")
        for choice in chunk.get("choices") or ():
            delta = choice.get("delta") or {}
            if first is None and (delta.get("content") or delta.get("reasoning_content")):
                first = clock()
            answer.append(delta.get("content") or "")
        usage = chunk.get("usage") or usage
    if usage is None:
        raise RuntimeError("the stream ended without a usage chunk")
    return "".join(answer), first, usage


def row(usage, start, first, end):
    """One request of the report: the client's clock next to what the server counted."""

    def rounded(key, digits):
        return None if usage.get(key) is None else round(usage[key], digits)

    return {
        "prompt_tokens": usage["prompt_tokens"],
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "client_ttft_s": None if first is None else round(first - start, 2),
        "ttft_s": rounded("time_to_first_token", 2),
        "model_load_s": rounded("model_load_duration", 2),
        "prefill_tok_s": rounded("prompt_tokens_per_second", 1),
        "decode_tok_s": rounded("generation_tokens_per_second", 2),
        "completion_tokens": usage["completion_tokens"],
        "server_total_s": rounded("total_time", 2),
        "wall_s": round(end - start, 2)}


def ask(port, model, messages, max_tokens, timeout):
    payload = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 1.0, "top_p": 0.95,
               "top_k": 64, "chat_template_kwargs": {"reasoning_effort": "high"}, "stream": True,
               "stream_options": {"include_usage": True}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        answer, first, usage = read_stream(resp, time.perf_counter)
    return answer, row(usage, start, first, time.perf_counter())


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
    ap.add_argument("--out", type=out_file, required=True)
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

    def run(name, messages, **sent):
        answer, row = ask(args.port, args.model, messages, args.max_tokens, args.timeout)
        if name == "cold" and row["cached_tokens"]:
            name = "first_cached"
        row = report[name] = {**row, **sent}
        save(report, args.out, finished=False)
        print(name, json.dumps(row), flush=True)
        return answer

    if args.phase == "first":
        answer = run("cold", first)
        whose = "model" if answer.strip() else "fixed"
        reply = answer if whose == "model" else ANSWER
        run("next_turn", first + [{"role": "assistant", "content": reply}, {"role": "user", "content": FOLLOW}],
            assistant=whose, assistant_chars=len(reply))
        run("sibling_task", [{"role": "user", "content": doc + TASK_B}])
        run("repeat", first)
    else:
        run("after_restart", first)
        run("after_restart_repeat", first)
    save(report, args.out)


if __name__ == "__main__":
    main()
