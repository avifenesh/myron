#!/usr/bin/env python3
"""Conversation skeletons for the Glimmer Tether corpus, from public train splits (never the test splits
tools/quant/glimmer_panel.py scores on).

Each output row: {"domain", "system", "users": [turn1, turn2, ...]}. Single-turn sources get one or two
follow-up turns drawn per domain, so the corpus is multi-turn throughout. Long-context rows wrap a long
Wikipedia article in a task.

    python glimmer_prompts.py OUT_DIR --scale 1.0
"""
import argparse
import io
import json
import random
import time
import urllib.request
from pathlib import Path

FOLLOW = {
    "math": ["Check your answer a different way.", "Explain the key step for a beginner.",
             "Now solve it if every number is doubled.", "What is the most common mistake on this problem?"],
    "science": ["Why is that the case physically?", "Give a real-world example.",
                "What would change at much higher temperature?", "Summarize that in three sentences."],
    "code": ["Add unit tests for it.", "Make it faster and explain the change.",
             "Handle invalid input and errors.", "Rewrite it in Rust.", "Explain how it works line by line.",
             "Refactor it into smaller functions."],
    "prose": ["Make it shorter and punchier.", "Continue the story.", "Rewrite it from another character's view.",
              "Give it a darker ending."],
    "chat": ["Can you give more detail?", "What are the downsides?", "Put that in a short table.",
             "How would you explain this to a child?"],
    "multilingual": ["Translate your answer to English.", "Answer again, more briefly.", "Give an example."],
    "tool": ["Now do the same for the other one.", "What did the tool return, in plain words?"],
    "long": ["List the three most important facts from it.", "What is unclear or missing in the text?",
             "Write a one-paragraph summary for an expert."],
}


def _auth():
    p = Path.home() / ".cache/huggingface/token"
    return {"Authorization": "Bearer " + p.read_text().strip()} if p.exists() else {}


def rows(dataset, config, split, count):
    import pyarrow.parquet as pq
    base = f"https://huggingface.co/api/datasets/{dataset}/parquet/{config}/{split}"
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(base, headers=_auth()), timeout=60) as r:
                urls = json.load(r)
            out = []
            for url in urls:
                with urllib.request.urlopen(urllib.request.Request(url, headers=_auth()), timeout=600) as r:
                    out += pq.read_table(io.BytesIO(r.read())).to_pylist()
                if len(out) >= count:
                    break
            return out[:count]
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(3 + 5 * attempt)
    print(f"skip {dataset}/{config}/{split}: {last}")
    return []


def with_follow(domain, first, rng, p=0.6):
    users = [first]
    if rng.random() < p:
        users += rng.sample(FOLLOW[domain], k=rng.choice([1, 1, 2]))
    return users


def build(scale, rng):
    n = lambda k: max(1, int(k * scale))  # noqa: E731
    out = []
    for r in rows("HuggingFaceH4/ultrachat_200k", "default", "train_sft", n(15000)):
        users = [m["content"] for m in r["messages"] if m["role"] == "user"][:5]
        out.append({"domain": "chat", "users": users})
    for r in rows("allenai/WildChat-1M", "default", "train", n(30000)):
        users = [m["content"] for m in r["conversation"] if m["role"] == "user"][:5]
        if users and all(len(u) < 6000 for u in users):
            dom = "chat" if (r.get("language") or "English") == "English" else "multilingual"
            out.append({"domain": dom, "users": users})
    for r in rows("AI-MO/NuminaMath-CoT", "default", "train", n(8000)):
        out.append({"domain": "math", "users": with_follow("math", r["problem"], rng)})
    for r in rows("openai/gsm8k", "main", "train", n(2000)):
        out.append({"domain": "math", "users": with_follow("math", r["question"], rng)})
    for r in rows("allenai/sciq", "default", "train", n(3000)):
        out.append({"domain": "science", "users": with_follow("science", r["question"], rng)})
    for r in rows("allenai/ai2_arc", "ARC-Challenge", "train", n(1000)):
        q = r["question"] + "\n" + "\n".join(f"{l}. {t}" for l, t in zip(r["choices"]["label"], r["choices"]["text"]))
        out.append({"domain": "science", "users": with_follow("science", q, rng)})
    for r in rows("ise-uiuc/Magicoder-OSS-Instruct-75K", "default", "train", n(8000)):
        out.append({"domain": "code", "users": with_follow("code", r["problem"], rng, p=0.7)})
    for r in rows("glaiveai/glaive-function-calling-v2", "default", "train", n(6000)):
        chat = r.get("chat", "")
        users = [seg.split("ASSISTANT:")[0].strip() for seg in chat.split("USER:")[1:]]
        users = [u for u in users if u][:4]
        if users:
            out.append({"domain": "tool", "system": r.get("system", "").replace("SYSTEM:", "").strip(), "users": users})
    for r in rows("euclaise/writingprompts", "default", "train", n(4000)):
        out.append({"domain": "prose", "users": with_follow("prose", r["prompt"], rng)})
    for r in rows("CohereForAI/aya_dataset", "default", "train", n(6000)):
        out.append({"domain": "multilingual", "users": with_follow("multilingual", r["inputs"], rng, p=0.4)})
    tasks = ["Summarize this article in detail.", "What are the main claims of this article, and how well supported are they?",
             "Write a quiz of five questions with answers based only on this article.",
             "Explain this article to a smart teenager."]
    for r in rows("wikimedia/wikipedia", "20231101.en", "train", n(40000)):
        text = r["text"]
        if 30000 <= len(text) <= 120000:
            first = f"{rng.choice(tasks)}\n\n<article title=\"{r['title']}\">\n{text}\n</article>"
            out.append({"domain": "long", "users": with_follow("long", first, rng, p=0.7)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=20261222)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    items = build(args.scale, rng)
    args.out.mkdir(parents=True, exist_ok=True)
    by = {}
    for it in items:
        by.setdefault(it["domain"], []).append(it)
    for dom, its in by.items():
        with open(args.out / f"{dom}.jsonl", "w", encoding="utf-8") as fh:
            for it in its:
                fh.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(json.dumps({d: len(v) for d, v in sorted(by.items())}))


if __name__ == "__main__":
    main()
