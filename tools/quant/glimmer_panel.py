#!/usr/bin/env python3
"""Build the held-out text panel for the Glimmer gate: prose, code, multilingual and tool-call text.

usage: glimmer_panel.py OUT.jsonl [--exclude TEXTS.jsonl]
--exclude drops every row that shares an exact text or a 12-word run with the given texts (the
calibration data of the quantizer under test), so the gate never scores text a build was fitted on.
Every row names its source, the language or else the dataset, so the gate can score all of them alike.
Needs the datasets package; records each dataset revision.
"""
import argparse
import json
import re

from datasets import load_dataset
from huggingface_hub import HfApi

LANGS = ("en-he_IL", "en-ru_RU", "en-ar_EG", "en-zh_CN", "en-de_DE", "en-ja_JP", "en-fr_FR", "en-es_MX")


def shingles(text, k=12):
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i:i + k]) for i in range(len(words) - k + 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--exclude")
    args = ap.parse_args()
    seen, exact = set(), set()
    if args.exclude:
        with open(args.exclude, encoding="utf-8") as fh:
            for line in fh:
                text = json.loads(line)["text"]
                seen |= shingles(text)
                exact.add(text.strip())
    api, rows, sources, dropped = HfApi(), [], {}, {}

    def take(domain, name, config, split, text, limit, start=0):
        sha = api.dataset_info(name).sha
        sources.setdefault(domain, []).append({"dataset": name, "config": config, "split": split, "revision": sha,
                                               "start": start})
        ds = load_dataset(name, config, split=split, revision=sha)
        kept = 0
        for index in range(start, len(ds)):
            value = text(ds[index])
            if not value or not value.strip():
                continue
            if value.strip() in exact or shingles(value) & seen:
                dropped[domain] = dropped.get(domain, 0) + 1
                continue
            rows.append({"domain": domain, "source": config or name, "text": value})
            kept += 1
            if kept >= limit:
                break

    take("prose", "Salesforce/wikitext", "wikitext-2-raw-v1", "test", lambda r: r["text"], 2000)
    take("code", "evalplus/humanevalplus", None, "test", lambda r: r["prompt"] + r["canonical_solution"], 164)
    for lang in LANGS:
        take("multilingual", "google/wmt24pp", lang, "train", lambda r: r["target"], 60)
    # Every glaive row opens with the same system sentence; keep the function schemas and the chat only.
    take("tools", "glaiveai/glaive-function-calling-v2", None, "train",
         lambda r: r["system"].split(" -", 1)[-1].strip() + "\n" + r["chat"], 120, start=60000)
    with open(args.out, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"sources": sources, "excluded_rows": dropped,
                             "exclude": "12-word runs and exact texts of the quantizer's calibration data" if args.exclude else None}) + "\n")
        fh.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    print(json.dumps({"rows": {d: sum(r["domain"] == d for r in rows) for d in sources}, "dropped": dropped}))


if __name__ == "__main__":
    main()
