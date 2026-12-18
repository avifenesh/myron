#!/usr/bin/env python3
"""Build the held-out text panel for the Glimmer gate: prose, code, multilingual and tool-call text.

usage: glimmer_panel.py OUT.jsonl      (needs the datasets package; records each dataset revision)
"""
import json
import sys

from datasets import load_dataset
from huggingface_hub import HfApi

LANGS = ("en-he_IL", "en-ru_RU", "en-ar_EG", "en-zh_CN", "en-de_DE", "en-ja_JP", "en-fr_FR", "en-es_MX")


def main(out):
    api, rows, sources = HfApi(), [], {}

    def take(domain, name, config, split, text, limit):
        sha = api.dataset_info(name).sha
        sources.setdefault(domain, []).append({"dataset": name, "config": config, "split": split, "revision": sha})
        kept = 0
        for row in load_dataset(name, config, split=split, revision=sha):
            value = text(row)
            if value and value.strip():
                rows.append({"domain": domain, "text": value})
                kept += 1
                if kept >= limit:
                    break
        return kept

    take("prose", "Salesforce/wikitext", "wikitext-2-raw-v1", "test", lambda r: r["text"], 2000)
    take("code", "evalplus/humanevalplus", None, "test", lambda r: r["prompt"] + r["canonical_solution"], 164)
    for lang in LANGS:
        take("multilingual", "google/wmt24pp", lang, "train", lambda r: r["target"], 60)
    take("tools", "glaiveai/glaive-function-calling-v2", None, "train", lambda r: r["system"] + "\n" + r["chat"], 120)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"sources": sources}) + "\n")
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({d: sum(r["domain"] == d for r in rows) for d in sources}))


if __name__ == "__main__":
    main(sys.argv[1])
