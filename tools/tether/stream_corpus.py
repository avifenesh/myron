"""Stream open corpora into packed, pre-tokenized Tether rows (myron.tether.packed).

    uv run --with datasets,transformers,numpy,torch python tools/tether/stream_corpus.py \
        --tokenizer ~/models/glimmer15/bf16 --out /data/corpus/glimmer-x1b --scale 1 --workers 12

Chat sources go through the target's chat template (user turns as context, assistant turns as
targets, reasoning off), instruction pairs become one-turn chats, raw text is a continuation (all
positions after the first --text-context tokens are targets) cut into rows of --max-row-tokens.
Training on these rows uses the target's logits at every position (teacher forcing), not the text's
next token; the text only supplies the context.

Each source writes --shards shards per split under OUT/<source>/{train,val}/. A document goes to
the held-out split when its hash falls in the first --val-permille of the range, and to shard
hash % shards otherwise; islands then take shards k % islands == island. Documents are dropped when
their normalized text was seen before (exact dedup across all sources) or when they share a 13-word
(or 24-character, for scripts written without spaces) shingle with the Glimmer eval panels.
OUT/manifest.json records ids, revisions, licenses and token counts per source.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import shutil
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from myron.tether.packed import PackedWriter

_WS = re.compile(r"\s+")
_NOSPACE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def normalize(text: str) -> str:
    return _WS.sub(" ", unicodedata.normalize("NFKC", text).lower()).strip()


def shingles(text: str, n_words: int = 13, n_chars: int = 24) -> set[int]:
    t = normalize(text)
    out: set[int] = set()
    if len(_NOSPACE.findall(t[:2000])) > 200:  # CJK-like: character shingles
        t = t.replace(" ", "")
        for i in range(max(0, len(t) - n_chars + 1)):
            out.add(hash(t[i : i + n_chars]))
        return out
    w = t.split(" ")
    for i in range(max(0, len(w) - n_words + 1)):
        out.add(hash(" ".join(w[i : i + n_words])))
    return out


def panel_texts(paths: list[str]) -> list[str]:
    texts = []
    for p in paths:
        pth = Path(p).expanduser()
        files = [pth] if pth.is_file() else sorted(pth.rglob("*.jsonl"))
        for f in files:
            for line in open(f, encoding="utf-8"):  # noqa: SIM115
                if not line.strip():
                    continue
                r = json.loads(line)
                for k in ("text", "prompt", "question", "answer", "reference", "completion"):
                    v = r.get(k)
                    if isinstance(v, str) and v.strip():
                        texts.append(v)
                for v in r.get("answers", []) or []:
                    if isinstance(v, str):
                        texts.append(v)
                for m in r.get("messages", []) or []:
                    if isinstance(m, dict) and isinstance(m.get("content"), str):
                        texts.append(m["content"])
    return texts


# ---- worker side -------------------------------------------------------------------------------
_TOK = None
_PANEL: set[int] = set()
_CFG: dict = {}


def _init(tok_path: str, panel: set[int], cfg: dict) -> None:
    global _TOK, _PANEL, _CFG
    from transformers import AutoTokenizer

    _TOK = AutoTokenizer.from_pretrained(tok_path)
    _PANEL = panel
    _CFG = cfg


def _turns_from_messages(msgs) -> dict | None:
    system, turns, pending_user = "", [], None
    for m in msgs or []:
        role, content = m.get("role"), m.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        if role == "system" and not turns and pending_user is None:
            system = content
        elif role == "user":
            pending_user = content if pending_user is None else pending_user + "\n\n" + content
        elif role == "assistant" and pending_user is not None:
            turns.append({"user": pending_user, "assistant_content": content})
            pending_user = None
    return {"system": system, "turns": turns, "effort": "off"} if turns else None


def tokenize_chat(tok, rec: dict, max_len: int):
    """Chat rows through the target's template, assistant turns as targets.

    The same construction as myron.tether.train.tokenize_conversation_with_assistant_mask (reasoning
    off), kept here so the pool workers do not import torch.
    """
    kw = {"tokenize": True, "enable_thinking": False}
    msgs = [{"role": "system", "content": rec["system"]}] if rec.get("system") else []
    prev, ids, mask = 0, [], []
    for t in rec["turns"]:
        msgs.append({"role": "user", "content": t["user"]})
        p = tok.apply_chat_template(list(msgs), add_generation_prompt=True, **kw)
        p = list(p["input_ids"] if hasattr(p, "input_ids") or isinstance(p, dict) else p)
        msgs.append({"role": "assistant", "content": t["assistant_content"]})
        f = tok.apply_chat_template(list(msgs), add_generation_prompt=False, **kw)
        f = list(f["input_ids"] if hasattr(f, "input_ids") or isinstance(f, dict) else f)
        if len(p) < prev or len(f) <= len(p):
            return None
        ids.extend(p[prev:])
        mask.extend([False] * (len(p) - prev))
        ids.extend(f[len(p):])
        mask.extend([True] * (len(f) - len(p)))
        prev = len(f)
        if len(ids) >= max_len:
            ids, mask = ids[:max_len], mask[:max_len]
            break
    if sum(mask) < 24 or len(ids) < 32:
        return None
    return ids, mask


def _encode(doc: dict) -> list:
    """-> [(ids, mask, domain, turns, key, contaminated)] rows of one document."""
    kind, text = doc["kind"], doc.get("text") or ""
    key = hashlib.sha1(normalize(text).encode("utf-8", "ignore")).hexdigest()
    if _PANEL and (shingles(text) & _PANEL):
        return [(None, None, doc["domain"], 0, key, True)]
    max_row = _CFG["max_row_tokens"]
    if kind == "text":
        ids = _TOK(text, add_special_tokens=True)["input_ids"]
        rows = []
        ctx = _CFG["text_context"]
        for s in range(0, len(ids), max_row):
            piece = ids[s : s + max_row]
            if len(piece) < _CFG["min_row_tokens"]:
                break
            mask = [False] * min(ctx, len(piece)) + [True] * max(0, len(piece) - ctx)
            rows.append((piece, mask, doc["domain"], 1, key, False))
            if len(rows) >= _CFG["max_rows_per_doc"]:
                break
        return rows
    rec = _turns_from_messages(doc["messages"])
    if rec is None:
        return []
    res = tokenize_chat(_TOK, rec, max_row)
    if res is None:
        return []
    return [(res[0], res[1], doc["domain"], len(rec["turns"]), key, False)]


def _encode_batch(docs: list) -> list:
    out = []
    for d in docs:
        try:
            out.append(_encode(d))
        except Exception as exc:  # a malformed row must not stop the run  # noqa: BLE001
            out.append([(None, None, d.get("domain", "?"), 0, "", f"error: {type(exc).__name__}")])
    return out


# ---- main side ---------------------------------------------------------------------------------
def guarded(gen, st: dict):
    """A source that fails mid-stream (a malformed file on the Hub) ends there; the run goes on."""
    try:
        yield from gen
    except Exception as exc:  # noqa: BLE001
        st["error"] = f"{type(exc).__name__}: {exc}"[:300]
        print(f"[corpus] source failed, keeping what it wrote: {st['error']}", flush=True)


def bounded_imap(pool, fn, items, window: int):
    """Ordered results with at most `window` batches in flight. Pool.imap reads its input as fast as
    it can, which pulled a streamed dataset into RAM (a 144 GB host ran out of memory)."""
    from collections import deque

    q: deque = deque()
    for it in items:
        q.append(pool.apply_async(fn, (it,)))
        if len(q) >= window:
            yield q.popleft().get()
    while q:
        yield q.popleft().get()



def iter_docs(src: dict):
    from datasets import load_dataset

    kw = {"split": src.get("split", "train"), "streaming": True, "revision": src["revision"]}
    if src.get("config"):
        kw["name"] = src["config"]
    kw.update(src.get("load_kwargs") or {})
    ds = load_dataset(src["id"], **kw)
    for r in ds:
        if src["kind"] == "text":
            t = r.get(src["field"])
            if isinstance(t, str) and t.strip():
                yield {"kind": "text", "text": t, "domain": src["domain"]}
        elif src["kind"] == "chat":
            msgs = r.get(src["field"]) or []
            yield {"kind": "chat", "messages": msgs, "domain": src["domain"],
                   "text": "\n".join(m.get("content") or "" for m in msgs if isinstance(m, dict))}
        elif src["kind"] == "pair":
            u, a = r.get(src["user"]), r.get(src["assistant"])
            if isinstance(u, str) and isinstance(a, str) and u.strip() and a.strip():
                yield {"kind": "chat", "messages": [{"role": "user", "content": u}, {"role": "assistant", "content": a}],
                       "domain": src["domain"], "text": u + "\n" + a}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sources", default=str(Path(__file__).with_name("corpus_sources.json")))
    ap.add_argument("--only", default="", help="comma-separated source names")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every budget (5 -> the 5B mix)")
    ap.add_argument("--max-docs", type=int, default=0, help="per source, for sampling runs")
    ap.add_argument("--shards", type=int, default=64)
    ap.add_argument("--val-permille", type=int, default=2)
    ap.add_argument("--max-row-tokens", type=int, default=16384)
    ap.add_argument("--min-row-tokens", type=int, default=128)
    ap.add_argument("--max-rows-per-doc", type=int, default=8)
    ap.add_argument("--text-context", type=int, default=32, help="leading text tokens that are context only")
    ap.add_argument("--panel", action="append", default=[], help="eval panel jsonl file or dir (repeat)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-free-gb", type=float, default=30.0, help="stop cleanly when the output disk has less free space")
    ap.add_argument("--batch-docs", type=int, default=64)
    args = ap.parse_args()
    # Python's hash() is salted per process; shingles are compared across the pool's processes.
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable] + sys.argv)

    spec = json.loads(Path(args.sources).read_text())
    only = set(filter(None, args.only.split(",")))
    sources = [s for s in spec["sources"] if not only or s["name"] in only]
    panel_paths = args.panel or ["~/models/glimmer15/panel/panel-v3.jsonl", "~/ai-ml/evals/glimmer-vision-panel"]
    ptexts = panel_texts(panel_paths)
    panel: set[int] = set()
    for t in ptexts:
        panel |= shingles(t)
    print(f"[corpus] decontamination set: {len(panel):,} shingles from {len(ptexts):,} panel texts", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"max_row_tokens": args.max_row_tokens, "min_row_tokens": args.min_row_tokens,
           "max_rows_per_doc": args.max_rows_per_doc, "text_context": args.text_context}
    seen: set[str] = set()
    manifest = {"format": "tether-corpus/1", "tokenizer": Path(args.tokenizer).expanduser().name, "scale": args.scale,
                "sources": {}, "panels": panel_paths, "dedup": "exact, normalized text (sha1)",
                "decontamination": "13-word / 24-char shingles against the panels"}
    mpath = out / "manifest.json"
    if mpath.is_file():
        old = json.loads(mpath.read_text())
        manifest["sources"].update(old.get("sources", {}))
    ctx = mp.get_context("spawn")
    # Python's hash() is salted per process: shingles must be computed in one process family.
    # Workers get the same salt through PYTHONHASHSEED (set below if missing).
    low_disk = False
    with ctx.Pool(args.workers, initializer=_init, initargs=(str(Path(args.tokenizer).expanduser()), panel, cfg)) as pool:
        for src in sources:
            budget = int(src["budget"] * args.scale)
            writers: dict[tuple[str, int], PackedWriter] = {}
            st = {"docs": 0, "rows": 0, "tokens": 0, "targets": 0, "val_tokens": 0, "dup": 0, "contaminated": 0, "errors": 0}
            t0 = time.time()

            def batches(src=src):
                buf = []
                for i, d in enumerate(iter_docs(src)):
                    if args.max_docs and i >= args.max_docs:
                        break
                    buf.append(d)
                    if len(buf) >= args.batch_docs:
                        yield buf
                        buf = []
                if buf:
                    yield buf

            done = False
            for res in guarded(bounded_imap(pool, _encode_batch, batches(src), window=2 * args.workers), st):
                for rows in res:
                    st["docs"] += 1
                    if not rows:
                        continue
                    key = rows[0][4]
                    if rows[0][5] is True:
                        st["contaminated"] += 1
                        continue
                    if isinstance(rows[0][5], str):
                        st["errors"] += 1
                        continue
                    if key in seen:
                        st["dup"] += 1
                        continue
                    seen.add(key)
                    h = int(key[:12], 16)
                    split = "val" if (h % 1000) < args.val_permille else "train"
                    shard = (h // 1000) % args.shards
                    w = writers.get((split, shard))
                    if w is None:
                        w = PackedWriter(out / src["name"] / split / f"shard-{shard:04d}", source=src["name"], split=split)
                        writers[(split, shard)] = w
                    for ids, mask, dom, turns, _, _ in rows:
                        w.add(ids, mask, dom, turns)
                        st["rows"] += 1
                        if split == "train":
                            st["tokens"] += len(ids)
                            st["targets"] += int(sum(mask))
                        else:
                            st["val_tokens"] += len(ids)
                    if st["tokens"] >= budget:
                        done = True
                        break
                if st["docs"] % 2048 < args.batch_docs and shutil.disk_usage(out).free < args.min_free_gb * 1e9:
                    st["stopped"] = f"free disk below {args.min_free_gb} GB"
                    low_disk = True
                    done = True
                if done:
                    break
            for w in writers.values():
                w.close()
            st["seconds"] = round(time.time() - t0, 1)
            st["tokens_per_doc"] = round(st["tokens"] / max(1, st["docs"] - st["dup"] - st["contaminated"]), 1)
            manifest["sources"][src["name"]] = {**{k: src[k] for k in ("id", "revision", "license", "kind", "domain")},
                                                "config": src.get("config"), "split": src.get("split"),
                                                "budget": budget, **st}
            mpath.write_text(json.dumps(manifest, indent=1))
            print(f"[corpus] {src['name']}: {json.dumps(st)}", flush=True)
            if low_disk:
                print("[corpus] stopping: low disk", flush=True)
                break
    tot = sum(v["tokens"] for v in manifest["sources"].values())
    print(f"[corpus] total train tokens {tot:,} -> {out}", flush=True)


if __name__ == "__main__":
    main()
