#!/usr/bin/env python3
"""Build the held-out KL panel for Glimmer quants, reproducibly.

Rows come from public eval splits (Hugging Face's Parquet conversion, first rows of each split) and
from memra's Rust sources (not in any calibration set). The output is the format
tools/quant/glimmer_gate.py reads: a header line, then {"domain", "text"} rows. A leak audit against
oMLX's oQ calibration texts must pass, or nothing is written.

    python3 tools/quant/glimmer_panel.py OUT.jsonl --memra ~/projects/memra --omlx ~/opt/omlx-glimmer/omlx
"""

import argparse
import hashlib
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

LANGS = ("fra_Latn", "deu_Latn", "spa_Latn", "rus_Cyrl", "heb_Hebr", "arb_Arab", "zho_Hans", "jpn_Jpan")


def _auth():
    """The local Hugging Face login, for gated eval sets. Never printed."""
    for p in (Path.home() / ".cache/huggingface/token",):
        if p.exists():
            return {"Authorization": "Bearer " + p.read_text().strip()}
    return {}


def rows(dataset, config, split, count, offset=0):
    """First `count` rows (after `offset`) of a split, from Hugging Face's Parquet conversion."""
    import io
    import pyarrow.parquet as pq
    base = f"https://huggingface.co/api/datasets/{dataset}/parquet/{config}/{split}"
    for attempt in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(base, headers=_auth()), timeout=60) as r:
                urls = json.load(r)
            out = []
            for url in urls:
                with urllib.request.urlopen(urllib.request.Request(url, headers=_auth()), timeout=300) as r:
                    out += pq.read_table(io.BytesIO(r.read())).to_pylist()
                if len(out) >= offset + count:
                    break
            return out[offset:offset + count]
        except Exception:
            time.sleep(3 + 5 * attempt)
    raise SystemExit(f"parquet download failed: {dataset} {config} {split}")


def build(memra):
    items = []
    for r in rows("Salesforce/wikitext", "wikitext-103-raw-v1", "test", 1500):
        if len(r["text"].strip()) > 200:
            items.append(("prose", r["text"].strip()))
    for r in rows("openai/gsm8k", "main", "test", 600):
        items.append(("math", r["question"].strip() + "\n\n" + r["answer"].strip()))
    sources = sorted(Path(memra, "crates").glob("*/src/**/*.rs"))
    for p in sources[:400]:
        text = p.read_text(errors="replace")
        if len(text) > 400:
            items.append(("code", text))
    for lang in LANGS:
        seen = set()
        for r in rows("facebook/belebele", lang, "test", 900):
            passage = r["flores_passage"].strip()
            if passage not in seen:
                seen.add(passage)
                items.append(("lang-" + lang, passage))
    for r in rows("HuggingFaceH4/ultrachat_200k", "default", "test_sft", 400):
        turns = r["messages"]
        text = "\n\n".join(f"{t['role'].capitalize()}: {t['content'].strip()}" for t in turns)
        items.append(("chat", text))
    return items


def _words(text):
    return " ".join(text.casefold().split()).split(" ")


def clean(items, calib, n=8):
    """Drop rows that share a text or any n-word run with oQ's calibration texts."""
    exact = {" ".join(_words(t)) for t in calib}
    shingles = set()
    for t in calib:
        w = _words(t)
        shingles.update(tuple(w[i:i + n]) for i in range(max(0, len(w) - n + 1)))
    kept = []
    for domain, text in items:
        w = _words(text)
        if " ".join(w) in exact or any(tuple(w[i:i + n]) in shingles for i in range(max(0, len(w) - n + 1))):
            continue
        kept.append((domain, text))
    print(f"dropped {len(items) - len(kept)} rows overlapping calibration", file=sys.stderr)
    return kept


def calibration_texts(omlx):
    texts = []

    def walk(x):
        if isinstance(x, str):
            if len(x) > 40:
                texts.append(x)
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    for name in ("oqe_calibration_data.json", "oq_calibration_data.json", "oqe_refine_calibration_data.json"):
        p = Path(omlx, name)
        if p.exists():
            walk(json.loads(p.read_text()))
    return texts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--memra", type=Path, required=True)
    ap.add_argument("--omlx", type=Path, required=True)
    args = ap.parse_args()
    calib = calibration_texts(args.omlx)
    items = clean(build(args.memra), calib)
    tmp = args.out.with_suffix(".tmp")
    cal = args.out.with_suffix(".calibration.jsonl")
    cal.write_text("".join(json.dumps({"text": t}, ensure_ascii=False) + "\n" for t in calib))
    tmp.write_text("".join(json.dumps({"domain": d, "text": t}, ensure_ascii=False) + "\n" for d, t in items))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from myron.contracts.jsonl_audit import run_leak_audit
    audit = run_leak_audit([cal], [tmp], audit_field="text")
    if not audit.passed:
        raise SystemExit("leak audit failed:\n" + str(audit)[:2000])
    header = {"format": "glimmer-panel/3", "built_by": "tools/quant/glimmer_panel.py",
              "domains": sorted({d for d, _ in items}), "rows": len(items),
              "content_sha256": hashlib.sha256(tmp.read_bytes()).hexdigest()}
    args.out.write_text(json.dumps(header) + "\n" + tmp.read_text())
    tmp.unlink()
    print(json.dumps(header))


if __name__ == "__main__":
    main()
