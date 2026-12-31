#!/usr/bin/env python3
"""High-throughput online Teacher+Drafter trainer for Qwen4-35B-A3B-Tether (v1, v2 & v3).

Key v3 upgrades (`--tether-v3`):
  - Zero-compute pre-final-mixer 4-stream Hyper-Connection state capture (`backbone._mtp_hidden_buffer`, `[T, 8192]`).
  - 5 strided QSA KV caches (`(11, 19, 27, 35, 39)`) + 5 culminating Gated-DeltaNet recurrent states
    (`target_gdn_layer_ids = (10, 18, 26, 34, 38)`), extracted via FLA's `chunk_gated_delta_rule_fwd_h`
    chunk states + vectorized intra-chunk readout (`0.02 ms/layer`) and verified on step 1 against
    vLLM's live `linear_attn.kv_cache[1]`!
  - Warm-start from `Qwen4-Tether-v2` (`--warm-start-v2`) with PCA-256 codebook initialization from
    Qwen4's embedding & unembedding matrices + 3-tier AdamW LR schedule (trunk `1x`, new dense GDN/conv
    modules `2x`, sparse codebooks `6x` with `weight_decay=0.0`).
  - Unassisted validation (`inject_missing_gt=False`) reporting exact autoregressive Top-16 block
    acceptance length (`expected_tokens_per_cycle == true_al`).

Every domain gives its share of the validation rows, and all rows of a conversation stay on one side. Every checkpoint
keeps digests of its conversations in `row_split.npz`. A run that starts from it keeps its validation rows, and is not
validated on conversations that it was trained on.

A checkpoint from before 2026-12-31 has no such file. A run that starts from one holds rows out by position, as the run
that made it did: with the same corpus and options these are the same rows. Before a run on another corpus, repeat the
first command of the run that made the checkpoint with `--record-split` and the number of training rows in its log, which
writes the file. That is refused when the number, the training state or the scores of the run say that it had other rows.
The same completes the record of a run whose start had no file then.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import glob
import json
import math
import multiprocessing
import os
import pickle
import random
import sys
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer

from myron.contracts.leak_guard import row_is_held_out
from myron.contracts.library_bridge import training_blocked
from myron.contracts.row_split import (
    SPLIT_FILE,
    UNKNOWN_START,
    RowSplit,
    digest,
    hold_out,
    made_before,
    record_run,
    short_name,
    unfinished_records,
)
from myron.tether.model import (
    Qwen4TetherConfig,
    Qwen4TetherModel,
    compute_dpace_tether_loss,
    compute_qwen4_ple_ngram_ids,
)


def _drop_think_open(tok: Any, ids: list[int]) -> list[int]:
    """Generated reasoning ids without a leading `<think>` token (the chat template renders its own)."""
    think_start = tok.convert_tokens_to_ids("<think>")
    return ids[1:] if ids and think_start is not None and ids[0] == think_start else ids


def _turn_reasoning_and_content(tok: Any, turn: dict[str, Any], effort: str) -> tuple[str, str]:
    """Split a harvest turn into (reasoning, content) as the model generated them.

    The generated `token_ids` are authoritative: the harvest text fields were decoded with special tokens
    skipped, so on thinking turns `</think>` is lost and `assistant_reasoning` holds reasoning and answer
    glued together with empty `assistant_content`. Without ids, `assistant_raw` is split at `</think>`,
    then the text fields are used as they are. Reasoning goes to the template's `reasoning_content`
    field, never into content as raw `<think>` text. Both paths drop a generated `<think>` (templates
    whose generation prompt does not prefill it, like Qwen3, have the model emit it; the template renders
    its own) and the newlines between `</think>` and the answer, so they give the same render.
    """
    ids = [int(x) for x in (turn.get("token_ids") or [])]
    if ids:
        stop_ids = {int(x) for x in (tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id) if x is not None}
        while ids and ids[-1] in stop_ids:
            ids.pop()
        def _dec(part: list[int]) -> str:
            # A turn cut at max_tokens can end inside a UTF-8 character; drop the replacement char, as the text fields do.
            return tok.decode(part, skip_special_tokens=False).rstrip("\ufffd")

        think_end = tok.convert_tokens_to_ids("</think>")
        if think_end in ids:
            cut = ids.index(think_end)
            return _dec(_drop_think_open(tok, ids[:cut])), _dec(ids[cut + 1 :]).lstrip("\n")
        # No `</think>`: off-effort turns are all answer, thinking turns stopped inside their reasoning.
        return ("", _dec(ids)) if effort == "off" else (_dec(_drop_think_open(tok, ids)), "")
    content = str(turn.get("assistant_content") or "")
    raw = str(turn.get("assistant_raw") or "")
    reasoning = turn.get("assistant_reasoning")
    if raw.lstrip().startswith("<think>"):
        after = raw.lstrip()[len("<think>") :]
        if "</think>" in after:
            r_part, rest = after.split("</think>", 1)
            return r_part, content or rest.strip()
        if reasoning is None:
            return after, content
    if reasoning is not None:
        return str(reasoning), content
    return "", content or raw


def _cut_turn_info(tok: Any, turn: dict[str, Any], effort: str, content: str) -> tuple[bool, bool, list[int] | None]:
    """Return (cut, cut_in_reasoning, generated ids without the stop token) for a harvest turn.

    A turn is cut when it hit max_tokens (`finish_reason == "length"`) or its generated ids lack the stop
    token, or (thinking effort) lack `</think>`. The template then appends tokens the model never generated.
    """
    raw_ids = [int(x) for x in (turn.get("token_ids") or [])]
    if raw_ids:
        stop_ids = {int(x) for x in (tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id) if x is not None}
        ended = raw_ids[-1] in stop_ids
        gen = list(raw_ids)
        while gen and gen[-1] in stop_ids:
            gen.pop()
        has_te = tok.convert_tokens_to_ids("</think>") in gen
        in_reasoning = effort != "off" and not has_te
        cut = str(turn.get("finish_reason") or "") == "length" or not ended or in_reasoning
        return cut, in_reasoning, gen
    cut = str(turn.get("finish_reason") or "") == "length"
    return cut, cut and effort != "off" and not content, None


def _generated_end(
    tok: Any, ids: list[int], s: int, e: int, gen: list[int] | None, in_reasoning: bool, window: int = 32
) -> int:
    """Exclusive end of the generated tokens inside a cut turn's span `[s, e)`.

    Everything from there on (`</think>`, `<|im_end|>`, `\n`, and tail tokens the template's whitespace trim
    removed or re-split) was added by the template and is not supervised. With the generated ids, the end is
    the last stream token that equals the generated token ending at the same character offset.
    """
    think_end = tok.convert_tokens_to_ids("</think>")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    span = ids[s:e]
    te = span.index(think_end) + s if think_end in span else -1
    if in_reasoning:
        part_start = s
        part_end = te if te >= 0 else (span.index(im_end) + s if im_end in span else e)
        g_part = gen
    else:
        part_start = te + 1 if te >= 0 else s
        tail = ids[part_start:e]
        part_end = tail.index(im_end) + part_start if im_end in tail else e
        g_part = None
        if gen is not None:
            g_part = gen[gen.index(think_end) + 1 :] if think_end in gen else gen
    if g_part is None:
        return part_end
    t_part = ids[part_start:part_end]
    gt = tok.decode(g_part, skip_special_tokens=False).rstrip("\ufffd")
    lead = len(gt) - len(gt.lstrip())
    gt = gt[lead:]
    # Both sides may open with whitespace the other lacks (Qwen3 renders `</think>\n\n` before the answer):
    # compare the texts after their own leading whitespace.
    t_text = tok.decode(t_part, skip_special_tokens=False)
    t_lead = len(t_text) - len(t_text.lstrip())
    bounds: dict[int, int] = {}
    for i in range(max(1, len(g_part) - window), len(g_part) + 1):
        bounds[len(tok.decode(g_part[:i], skip_special_tokens=False)) - lead] = i
    best_text_k = 0
    for k in range(len(t_part), max(0, len(t_part) - window), -1):
        tt = tok.decode(t_part[:k], skip_special_tokens=False)[t_lead:]
        if not tt or not gt.startswith(tt):
            continue
        best_text_k = max(best_text_k, k)
        i = bounds.get(len(tt))
        if i is not None and g_part[i - 1] == t_part[k - 1]:
            return part_start + k
    return part_start + best_text_k


def tokenize_conversation_with_assistant_mask(
    tok: Any,
    rec: dict[str, Any],
    max_seq_len: int,
) -> tuple[list[int], list[bool]] | None:
    """Tokenize the full conversation render once and mark every assistant turn's tokens.

    Each turn's reasoning is passed as `reasoning_content`, so the stream equals the template render of what
    the model generated at that effort (reasoning + `</think>` + content supervised). A turn with empty
    content but reasoning (cut inside its reasoning) stays valid. In a cut turn (max_tokens) the tokens the
    template appends after the last generated token are kept in the stream but not supervised.

    Spans come from `myron.data.assistant_token_spans`, so templates that render historic turns differently
    from the last turn (Qwen3 think blocks) keep every turn boundary intact. Rows that cannot be aligned raise.
    """
    from myron.data import assistant_token_spans

    effort = rec.get("effort", "off")
    tpl_kw: dict[str, Any] = {}
    if effort == "off":
        tpl_kw["enable_thinking"] = False
    else:
        tpl_kw["enable_thinking"] = True
        tpl_kw["reasoning_effort"] = effort

    msgs: list[dict[str, str]] = []
    if rec.get("system"):
        msgs.append({"role": "system", "content": rec["system"]})

    turns = rec.get("turns") or []
    if not turns:
        return None
    cut_info: list[tuple[bool, bool, list[int] | None]] = []
    for t in turns:
        u_txt = t.get("user") or ""
        reasoning, a_content = _turn_reasoning_and_content(tok, t, effort)
        if not u_txt or not (a_content or reasoning):
            continue
        cut_info.append(_cut_turn_info(tok, t, effort, a_content))
        msgs.append({"role": "user", "content": u_txt})
        a_msg: dict[str, str] = {"role": "assistant", "content": a_content}
        if reasoning:
            a_msg["reasoning_content"] = reasoning
        msgs.append(a_msg)
    if not any(m["role"] == "assistant" for m in msgs):
        return None

    full_ids, spans = assistant_token_spans(
        tok, msgs, chat_template_kwargs=tpl_kw, row_id=str(rec.get("id") or rec.get("conv_id") or "")
    )
    asst_mask = [False] * len(full_ids)
    for (s_idx, e_idx), (cut, in_reasoning, gen) in zip(spans, cut_info):
        if cut:
            # Cut turns stay in the context; only the tokens the model generated are supervised.
            e_idx = _generated_end(tok, full_ids, s_idx, e_idx, gen, in_reasoning)
        for pos in range(s_idx, e_idx):
            asst_mask[pos] = True
    full_ids = full_ids[:max_seq_len]
    asst_mask = asst_mask[:max_seq_len]

    if sum(asst_mask) < 24 or len(full_ids) < 32:
        return None
    return full_ids, asst_mask


_MP_TOK_INSTANCE: Any = None
_MP_MAX_SEQ_LEN: int = 3072


def _end_with_parent() -> None:
    multiprocessing.parent_process().join()
    os._exit(1)


def _init_mp_tok_worker(model_path: str, max_seq_len: int) -> None:
    global _MP_TOK_INSTANCE, _MP_MAX_SEQ_LEN
    # The workers of a killed process would stay, and with them its memory, its output pipe and its connections.
    threading.Thread(target=_end_with_parent, daemon=True).start()
    _MP_TOK_INSTANCE = AutoTokenizer.from_pretrained(model_path, subfolder="tokenizer-compat")
    _MP_MAX_SEQ_LEN = int(max_seq_len)


# Bump when tokenize_conversation_with_assistant_mask changes what it produces.
TOK_CACHE_VERSION = "tether-tok-v8-cut-answer-after-think-end"


def _tokenizer_fingerprint(tok: Any) -> bytes:
    """Bytes that identify what a tokenizer produces: its full serialized model when it has one, else its vocab."""
    backend = getattr(tok, "backend_tokenizer", None)
    if backend is not None and hasattr(backend, "to_str"):
        body = backend.to_str()
    elif hasattr(tok, "get_vocab"):
        body = json.dumps(sorted(tok.get_vocab().items()), ensure_ascii=False)
    else:
        body = ""
    specials = getattr(tok, "special_tokens_map", None) or {}
    head = f"{type(tok).__name__}|{json.dumps(specials, sort_keys=True, default=str)}|"
    return head.encode() + body.encode()


def tok_cache_key(tok: Any, raw_rows: list[dict[str, Any]], max_seq_len: int) -> str:
    """Content hash for the tokenized cache.

    Covers the code version, the tokenizer (vocab, merges, normalizer, special tokens), the chat template,
    the sequence cap and every row's full content in order, so a re-harvest under the same ids or rows
    without ids never reuse stale tokens. Rows are serialized one at a time into the running hash.
    """
    import hashlib

    h = hashlib.sha256()
    h.update(TOK_CACHE_VERSION.encode())
    h.update(b"\0tok\0")
    h.update(_tokenizer_fingerprint(tok))
    h.update(b"\0tpl\0")
    h.update(str(getattr(tok, "chat_template", "") or "").encode())
    h.update(f"|L={int(max_seq_len)}|n={len(raw_rows)}|".encode())
    for r in raw_rows:
        b = json.dumps(r, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str).encode()
        h.update(len(b).to_bytes(8, "little"))
        h.update(b)
    return h.hexdigest()[:16]


def conversation_digest(rec: dict[str, Any]) -> int:
    """Digest of how a conversation starts: its system prompt and its first user turn.

    Rows that go on in another way, or differ in the effort or the id, are the same conversation.
    """
    turns = rec.get("turns") or [{}]
    return digest(*(json.dumps(text or "").encode() for text in (rec.get("system"), turns[0].get("user"))))


def _run_mp_tok_worker(rec: dict[str, Any]) -> tuple[Any, ...] | None:
    """Tokenize one row; a row that raises comes back as `("__error__", row_id, reason)` instead of killing the pool."""
    try:
        res = tokenize_conversation_with_assistant_mask(_MP_TOK_INSTANCE, rec, _MP_MAX_SEQ_LEN)
    except Exception as exc:
        return ("__error__", str(rec.get("id", "")), f"{type(exc).__name__}: {exc}")
    if res is None:
        return None
    return (res[0], res[1], rec.get("domain", "prose"), len(rec.get("turns") or []), conversation_digest(rec))


def collect_tokenized(items: Any, total: int, log: Callable[[str], None] = print) -> tuple[list[tuple[Any, ...]], list[tuple[str, str]]]:
    """Gather worker results: valid rows, plus (row_id, reason) for rows that raised (skipped and counted)."""
    tokenized: list[tuple[Any, ...]] = []
    errors: list[tuple[str, str]] = []
    for idx_r, item in enumerate(items):
        if item is not None and item[0] == "__error__":
            errors.append((item[1], item[2]))
        elif item is not None:
            tokenized.append(item)
        if (idx_r + 1) % 25000 == 0:
            log(f"[train] Tokenized {idx_r + 1}/{total} -> valid={len(tokenized)} errors={len(errors)}")
    if errors:
        log(
            f"[train] Warning: skipped {len(errors)}/{total} rows that could not be tokenized exactly; "
            f"first: {errors[0][0]}: {errors[0][1][:200]}"
        )
    return tokenized, errors


Row = tuple[list[int], list[bool], str, int, int]  # token ids, assistant mask, domain, turns, conversation digest


def tokenized_corpus(cache: Path, raw_rows: list[dict[str, Any]], model_path: str, max_seq_len: int, shared: bool) -> list[Row]:
    """The rows as token ids: read from `cache`, or tokenized by a process per core and written there.

    A cache that cannot be written is an error only when `shared`, because the other ranks read their rows from it.
    """
    if cache.is_file():
        with open(cache, "rb") as f:
            rows = pickle.load(f)
        print(f"[train] Loaded cached tokenized corpus from {cache} ({len(rows)} rows)", flush=True)
        return rows
    n_workers = int(os.environ.get("TETHER_TOK_WORKERS", "0")) or min(32, max(1, (os.cpu_count() or 8) - 2))
    print(f"[train] Building tokenized cache with {n_workers} CPU workers (max_seq_len={max_seq_len})...", flush=True)
    methods = multiprocessing.get_all_start_methods()
    # Not a multiprocessing.Pool: that one waits forever for the rows of a worker that was killed.
    pool = concurrent.futures.ProcessPoolExecutor(
        max_workers=n_workers,
        mp_context=multiprocessing.get_context("fork" if "fork" in methods else None),
        initializer=_init_mp_tok_worker,
        initargs=(model_path, max_seq_len),
    )
    try:
        rows, _errors = collect_tokenized(
            pool.map(_run_mp_tok_worker, raw_rows, chunksize=256), len(raw_rows), log=lambda m: print(m, flush=True)
        )
    finally:
        pool.shutdown(cancel_futures=True)

    def dump(path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(rows, f, protocol=pickle.HIGHEST_PROTOCOL)

    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write(cache, dump)
        print(f"[train] Saved tokenized cache to {cache} ({len(rows)} rows)", flush=True)
    except Exception as exc:
        if shared:
            raise
        print(f"[train] Warning: could not write tok_cache ({exc})", flush=True)
    return rows


TOK_CACHE_DONE = "tether_tok_cache"  # rank 0 sets it to [name of the token cache, error or ""]
TOK_WAIT_LOG_S = 60.0
TOK_VISIBLE_S = 90.0  # NFS can hide a new file for a minute


def tell_ranks(store: Any, world_size: int, cache: Path, error: str = "") -> None:
    """Rank 0 tells the ranks in `wait_for_rank_0` that `cache` is there, or why it is not."""
    store.set(TOK_CACHE_DONE, json.dumps([cache.name, error]))
    if error:
        # The store ends with this process, and another rank may still be reading its rows.
        with contextlib.suppress(RuntimeError):
            store.wait([f"{TOK_CACHE_DONE}/{rank}" for rank in range(1, world_size)], timedelta(seconds=30))


def wait_for_rank_0(store: Any, rank: int, cache: Path) -> None:
    """Wait until rank 0 has written `cache`. Raises when it could not, or when it is gone."""
    begin = said = time.monotonic()
    try:
        while not store.check([TOK_CACHE_DONE]):
            time.sleep(1.0)
            if time.monotonic() - said >= TOK_WAIT_LOG_S:
                said = time.monotonic()
                print(f"[train] rank {rank} has waited {said - begin:.0f} s for rank 0 to write {cache}", flush=True)
        name, error = json.loads(store.get(TOK_CACHE_DONE))
        store.set(f"{TOK_CACHE_DONE}/{rank}", "read")
    except RuntimeError as exc:  # rank 0 holds the store, so the connection ends with it
        raise RuntimeError(f"rank 0 stopped before it had written {cache}") from exc
    if error:
        raise RuntimeError(f"rank 0 could not build {cache}: {error}")
    if name != cache.name:
        raise RuntimeError(
            f"rank 0 has written {name}, and rank {rank} needs {cache.name}: every rank needs the same rows, tokenizer "
            "and --max-seq-len"
        )
    begin = time.monotonic()
    while not cache.is_file():
        if time.monotonic() - begin >= TOK_VISIBLE_S:
            raise FileNotFoundError(f"rank 0 has written {cache}, and rank {rank} does not see it: the ranks share one --cache-dir")
        time.sleep(1.0)


RANK_HERE = "tether_rank_here"
RANK_ALIVE = "tether_rank_alive"
ALIVE_EVERY_S = 10.0
GONE_AFTER_S = 300.0


def show_life(store: Any, rank: int) -> threading.Event:
    """Count up a number in the store for `meet`, in a thread, until the event is set."""
    done = threading.Event()

    def count() -> None:
        with contextlib.suppress(RuntimeError):  # rank 0 holds the store, so the connection ends with it
            while not done.wait(ALIVE_EVERY_S):
                store.add(f"{RANK_ALIVE}/{rank}", 1)

    threading.Thread(target=count, name="tether-alive", daemon=True).start()
    return done


def meet(store: Any, rank: int, world_size: int) -> None:
    """Wait until every rank has loaded its teacher, which can take one host much longer than another.

    NCCL would wait forever for a rank that has ended. Here a rank counts as gone when the number of its `show_life` has
    stood still for GONE_AFTER_S.
    """
    begin = said = time.monotonic()
    alive = {r: (-1, begin) for r in range(world_size)}  # its number, and when that was new
    gone: list[int] = []
    try:
        store.set(f"{RANK_HERE}/{rank}", "")
        while (missing := [r for r in alive if not store.check([f"{RANK_HERE}/{r}"])]) and not gone:
            now = time.monotonic()
            for r in missing:
                number = store.add(f"{RANK_ALIVE}/{r}", 0)
                if number != alive[r][0]:
                    alive[r] = number, now
            gone = [r for r in missing if now - alive[r][1] >= GONE_AFTER_S]
            if now - said >= TOK_WAIT_LOG_S:
                said = now
                print(f"[train] rank {rank} has waited {now - begin:.0f} s for rank {missing[0]} to load its teacher", flush=True)
            time.sleep(1.0)
    except RuntimeError as exc:
        raise RuntimeError(f"rank 0 has ended, and rank {rank} cannot train without it") from exc
    if gone:
        raise RuntimeError(f"rank {gone[0]} has ended before its teacher was loaded: no sign of life for {GONE_AFTER_S:.0f} s")


def split_corpus(
    rows: list[Row], val_size: int, start: RowSplit, *, resume: bool = False, log: Callable[[str], None] = print
) -> tuple[list[Row], list[Row], RowSplit]:
    """(training rows, validation rows, record) of a run, the same on every rank.

    Rows of 3,800 tokens and more have a share of the validation rows once there are 64 of them, and every domain has
    its share of both parts. `start` is the record of the weights the run starts from, see `RowSplit` and `hold_out`.
    With `resume` it is the record of the run itself, which goes on with its split.
    """
    rng = random.Random(20261210)
    rows = list(rows)
    rng.shuffle(rows)
    val_n = min(val_size, max(24, len(rows) // 20))
    parts: list[tuple[list[int], int]] = [(list(range(len(rows))), val_n)]
    long_rows = [i for i, x in enumerate(rows) if len(x[0]) >= 3800]
    if len(long_rows) >= 64:
        val_long_n = min(48, len(long_rows) // 10, val_n // 5)
        short_rows = [i for i, x in enumerate(rows) if len(x[0]) < 3800]
        parts = [(short_rows, val_n - val_long_n), (long_rows, val_long_n)]
    if start.by_position:
        val = [i for part, n in parts for i in part[:n]]
        held = set() if start.both_sides else {rows[i][4] for i in val}
    else:
        held = set(start.validation.tolist())
        if not resume:
            part_of = {i: part_no for part_no, (part, _) in enumerate(parts) for i in part}
            held = hold_out([(x[4], part_of[i], x[2]) for i, x in enumerate(rows)],
                            {part_no: n for part_no, (_, n) in enumerate(parts)}, held, set(start.trained.tolist()))
        val = sorted((i for i, x in enumerate(rows) if x[4] in held), key=lambda i: rows[i][4])
    if len(val) < val_n and not resume:
        seen = set(start.trained.tolist())
        n_seen, (first, n_first) = sum(x[4] in seen for x in rows), parts[0]
        if n_seen and not val:
            raise ValueError(
                f"none of the {len(rows)} rows can be held out for validation: the weights this run starts from were "
                f"trained on {n_seen} of them. Add conversations they have not seen, or pass --val-size 0"
            )
        if n_seen:
            why = f"the start weights were trained on {n_seen} of the {len(rows)} rows, and most of the new ones are for training"
        elif len(parts) > 1 and len(first) < n_first:
            why = f"only {len(first)} rows are shorter than 3,800 tokens, and the longer ones give at most {val_n - n_first}"
        else:
            why = "there are no more" if start.by_position else "every domain keeps a conversation to train on"
        log(f"[train] Validation has {len(val)} rows instead of {val_n}: {why}")
    in_val = set(val)
    # By position, a prompt can have one answer in the validation rows and another one outside them.
    train = [i for part, _ in parts for i in part if i not in in_val and rows[i][4] not in held]
    if n_out := len(rows) - len(val) - len(train):
        log(f"[train] {n_out} rows are not trained on: they are other answers to prompts of the validation rows")
    if len(parts) > 1:
        rng.shuffle(train)
    if val and (missing := {rows[i][2] for i in train} - {rows[i][2] for i in val}):
        log(f"[train] Warning: no validation rows from {', '.join(sorted(missing))}, so best/ is chosen without them")
    record = start.with_run((rows[i][4] for i in val), (rows[i][4] for i in train))
    return [rows[i] for i in train], [rows[i] for i in val], record


def scores_of(checkpoint: Path) -> tuple[int | None, float | None]:
    """The step of a checkpoint and its validation score, from its training_meta.json."""
    path = checkpoint / "training_meta.json"
    meta = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    return meta.get("step"), (meta.get("val_summary") or {}).get("overall_expected_tokens_per_cycle")


def of_another_run(out_dir: Path, start_dir: str) -> dict[Path, str]:
    """The checkpoints in `out_dir` that can be from another run than latest/, and from which one. `start_dir` is the
    start of the run that the command names.

    A run that begins from a checkpoint measures it first and saves it as best/ with step 0. When it is stopped before its
    first evaluation, latest/ and best_raw/ are still those of the run before. When it never beats that score, it writes no
    best_raw/, and the one of an earlier run stays.

    Records and the training state in latest/ tell the runs apart. The state has the best scores of its run. One that is
    also the score of the start is no proof, because a run from best_raw/ begins with the score of best_raw/. A run from
    before 26 December 2026 left neither. Then the scores and the order in which the files were written have to do.
    """
    best, raw, latest = (out_dir / name for name in ("best", "best_raw", "latest"))
    written = {d: (d / "model.safetensors").stat().st_mtime for d in (latest, best, raw) if (d / "model.safetensors").is_file()}
    if len(written) < 2:
        return {}
    known = next(iter(written))
    records = {d: RowSplit.from_bytes((d / SPLIT_FILE).read_bytes()) for d in written if (d / SPLIT_FILE).is_file()}
    rows = {d: (record.start, record.validation.tolist()) for d, record in records.items()}
    # When an older run was resumed since, latest/ has a record from then, and best/ and best_raw/ can still have none.
    resumed = known in records and records[known].start == UNKNOWN_START
    steps, scores = ({d: scores_of(d)[i] for d in written} for i in (0, 1))
    state = latest / TRAIN_STATE_FILE
    of_run = torch.load(str(state), map_location="cpu", weights_only=False, mmap=True)["extra"] if state.is_file() else {}
    began = of_run.get("base_overall_exp")
    equal = lambda a, b: None not in (a, b) and math.isclose(a, b, abs_tol=5e-4)  # they have three decimals
    others = {}
    if best in written and best != known:
        kept = of_run.get("best_exp_tok")
        if best in rows or (known in rows and not resumed):
            other = rows.get(best) != rows.get(known)
        elif None not in (kept, scores[best]):
            other = not equal(kept, scores[best]) or (steps[best] == 0 and not equal(kept, began))
        else:
            other = steps[best] == 0 and written[best] > written[latest]
        if other:
            others[best] = "a later run that was stopped"
    if raw in written and raw != known:
        kept = of_run.get("best_raw_exp_tok")
        own = [d for d in (latest, best) if d in written and d not in others]
        if raw in rows or (known in rows and not resumed):
            other = rows.get(raw) != rows.get(known)
        elif None not in (kept, scores[raw]):
            other = not equal(kept, scores[raw]) or equal(kept, began)
        else:
            other = (
                best not in own  # then nothing shows it
                or any(None not in (scores[raw], scores[d]) and scores[raw] < scores[d] for d in own)
                or (steps[best] == 0 and written[raw] < written[best])
                or (bool(start_dir) and Path(start_dir).resolve() == raw.resolve())
            )
        if other:
            others[raw] = "an earlier run"
    return others


def check_earlier_run(
    out_dir: Path, unfinished: Mapping[Path, RowSplit | None], start: RowSplit, n_train: int, n_train_in_log: int,
    val_rows: list[Row], options: dict[str, Any],
) -> None:
    """Raise when a run from `start` with `n_train` training rows and `val_rows` is not the one that left the
    checkpoints `unfinished` in `out_dir`. One row more or less changes the whole draw.

    The log of a run has the number of its training rows. Its training state has the `options` that choose the split, the
    rows included, and says whether it began from a checkpoint. The scores in a checkpoint have the number of its
    validation rows by domain.
    """
    needs = "This needs the command of the run, its data and the number of training rows in its log."
    if n_train != n_train_in_log:
        raise ValueError(
            f"--record-split {n_train_in_log}: with this data and these options a run has {n_train} training rows. {needs} "
            "A run from before 26 December 2026 can have kept other rows of the same data, because the trainer tokenized "
            "them in another way"
        )
    state = out_dir / "latest" / TRAIN_STATE_FILE
    if state.is_file():
        saved = torch.load(str(state), map_location="cpu", weights_only=False, mmap=True)
        if diffs := {k: (saved["signature"].get(k), v) for k, v in options.items() if saved["signature"].get(k) != v}:
            raise ValueError(f"the run in {out_dir} had other rows or options (its own, those of this command): {diffs}. {needs}")
        if was_warm_started(saved) and not start.start:
            raise ValueError(f"the run in {out_dir} began from a checkpoint, and this command does not name it. {needs}")
    counts = dict(Counter(x[2] for x in val_rows))
    for path in (d / "training_meta.json" for d in unfinished):
        summary = (json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}).get("val_summary") or {}
        was = {domain: score["count"] for domain, score in summary.get("by_domain", {}).items()}
        if was and was != counts:
            raise ValueError(f"{path.parent} was validated on {was} rows, and this command holds out {counts}. {needs}")
    if not state.is_file():
        if scores_of(out_dir / "best")[0] == 0 and not start.start:
            raise ValueError(
                f"{out_dir / 'best'} is the start of a run from a checkpoint, and this command names none. If a later run that "
                f"was stopped left it, move it away and repeat this command. {needs}"
            )
        saved_last = next(d for d in (out_dir / "latest", out_dir / "best", *unfinished) if d.is_dir())
        print(
            f"[train] {out_dir} has no latest/{TRAIN_STATE_FILE} that could name the rows of the run. Compare the line above "
            f"with the one in the log of the last run that saved {saved_last}: the domains and the numbers of tokens have to be "
            f"the same. If they are not, delete the {SPLIT_FILE} files of this command",
            flush=True,
        )
    if not start.start and not any(unfinished.values()):
        print(
            f"[train] Recorded as a run from scratch. If it began from a checkpoint, delete the {SPLIT_FILE} files and repeat "
            "this command with --warm-start-v2 or --resume-from",
            flush=True,
        )


class TeacherFeatureCapture:
    """Zero-overhead prefill 4-stream HC + post-mixer `mixed` + QSA KV + GDN `S_anchor` extractor."""

    def __init__(
        self,
        target_model: nn.Module,
        layer_ids: tuple[int, ...],
        *,
        gdn_layer_ids: tuple[int, ...] = (),
        hc_count: int = 4,
        max_batched_tokens: int = 20480,
    ):
        self.target_model = target_model
        self.lm = target_model.language_model
        self.backbone = self.lm.model
        self.embed_weight: torch.Tensor = self.backbone.embed_tokens.weight.detach()
        self.lm_head_weight: torch.Tensor = self.lm.lm_head.weight.detach()
        self.hidden_size = int(self.embed_weight.shape[1])
        self.hc_count = hc_count
        self.layer_ids = layer_ids
        self.gdn_layer_ids = gdn_layer_ids
        self.use_ple = False
        self.ple_in_feedback = False
        self.ple_emb: Any = None
        for t_layer in self.backbone.layers:
            ple_mod = getattr(t_layer, "ple", None)
            ple_e = getattr(ple_mod, "ple_embedding", None) if ple_mod is not None else None
            if ple_e is not None:
                ng = getattr(ple_e, "ngram_embedding", None)
                if ng is not None and not hasattr(ng, "staged_rows"):
                    self.ple_emb = ple_e
                break
        self.enabled = False
        self.expected_tokens = 0
        self.captured_mixed: torch.Tensor | None = None
        self.captured_hc: torch.Tensor | None = None
        self.captured_input_ids: torch.Tensor | None = None
        self.captured_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.captured_gdn_raw: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]]] = {}
        self._verified_gdn_layers: set[int] = set()
        self._hooks: list[Any] = []

        if self.hc_count > 1:
            buf_rows = max(max_batched_tokens, 32768)
            self.backbone._mtp_hidden_buffer = torch.empty(
                (buf_rows, self.hc_count * self.hidden_size),
                dtype=torch.bfloat16,
                device=self.embed_weight.device,
            )

        self._install_hooks()

    @torch.no_grad()
    def _extract_gdn_chunk_rep(
        self,
        l_idx: int,
        mod: Any,
        mixed_qkv: torch.Tensor,
        b_in: torch.Tensor,
        a_in: torch.Tensor,
        cu_seqlens: torch.Tensor,
        prefill_slots: torch.Tensor | None,
    ) -> None:
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn
        from vllm.model_executor.layers.mamba.ops.gdn_prefill_conv import (
            gdn_prefill_conv,
            gdn_prefill_conv_supported,
        )
        from vllm.third_party.flash_linear_attention.ops import fused_post_conv_prep
        from vllm.third_party.flash_linear_attention.ops.chunk_delta_h import (
            chunk_gated_delta_rule_fwd_h,
        )
        from vllm.third_party.flash_linear_attention.ops.chunk_scaled_dot_kkt import (
            chunk_scaled_dot_kkt_fwd,
        )
        from vllm.third_party.flash_linear_attention.ops.cumsum import chunk_local_cumsum
        from vllm.third_party.flash_linear_attention.ops.solve_tril import solve_tril
        from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
        from vllm.third_party.flash_linear_attention.ops.wy_fast import recompute_w_u_fwd

        conv_weights = mod.conv1d.weight.view(mod.conv1d.weight.size(0), mod.conv1d.weight.size(2))
        raw_cs = mod.kv_cache[0]
        cs_view = raw_cs if is_conv_state_dim_first() else raw_cs.transpose(-1, -2)
        n_seqs = int(cu_seqlens.shape[0]) - 1
        dummy_conv = torch.zeros(
            (max(1, n_seqs), cs_view.shape[1], cs_view.shape[2]),
            dtype=cs_view.dtype,
            device=mixed_qkv.device,
        )
        seq_cache_idx = torch.arange(n_seqs, dtype=torch.int32, device=mixed_qkv.device)
        zero_has_init = torch.zeros((n_seqs,), dtype=torch.bool, device=mixed_qkv.device)
        num_k = mod.num_k_heads // mod.tp_size

        if (
            mod.conv1d.bias is None
            and mod.activation in ("silu", "swish")
            and gdn_prefill_conv_supported(mixed_qkv, conv_weights, dummy_conv, mod.head_k_dim, mod.head_v_dim)
        ):
            _, k_norm, v_val, g_log, beta_val = gdn_prefill_conv(
                mixed_qkv,
                conv_weights,
                dummy_conv,
                query_start_loc=cu_seqlens,
                cache_indices=seq_cache_idx,
                has_initial_state=zero_has_init,
                a=a_in,
                b=b_in,
                A_log=mod.A_log,
                dt_bias=mod.dt_bias,
                num_k_heads=num_k,
                head_dim=mod.head_k_dim,
                output_g_exp=False,
                beta_scale=mod.beta_scale,
                null_block_id=-1,
            )
        else:
            conv_out = causal_conv1d_fn(
                mixed_qkv.transpose(0, 1),
                conv_weights,
                mod.conv1d.bias,
                conv_states=dummy_conv,
                query_start_loc=cu_seqlens,
                cache_indices=seq_cache_idx,
                has_initial_state=zero_has_init,
                activation=mod.activation,
                pad_slot_id=-1,
                null_block_id=-1,
            ).transpose(0, 1)
            _, k_norm, v_val, g_log, beta_val = fused_post_conv_prep(
                conv_output=conv_out,
                a=a_in,
                b=b_in,
                A_log=mod.A_log,
                dt_bias=mod.dt_bias,
                num_k_heads=num_k,
                head_k_dim=mod.head_k_dim,
                head_v_dim=mod.head_v_dim,
                apply_l2norm=True,
                output_g_exp=False,
                beta_scale=mod.beta_scale,
            )

        k_b = k_norm.unsqueeze(0)
        v_b = v_val.unsqueeze(0)
        g_b = g_log.unsqueeze(0)
        beta_b = beta_val.unsqueeze(0)

        g_cum = chunk_local_cumsum(g_b, chunk_size=FLA_CHUNK_SIZE, cu_seqlens=cu_seqlens)
        a_mat = chunk_scaled_dot_kkt_fwd(
            k=k_b, beta=beta_b, g=g_cum, cu_seqlens=cu_seqlens, output_dtype=torch.float32
        )
        a_mat = solve_tril(A=a_mat, cu_seqlens=cu_seqlens, output_dtype=k_b.dtype)
        w, u = recompute_w_u_fwd(k=k_b, v=v_b, beta=beta_b, A=a_mat, g_cumsum=g_cum, cu_seqlens=cu_seqlens)
        want_verify = (l_idx not in self._verified_gdn_layers) and (prefill_slots is not None)
        h_chunks, v_new, final_st = chunk_gated_delta_rule_fwd_h(
            k=k_b,
            w=w,
            u=u,
            g=g_cum,
            initial_state=None,
            output_final_state=want_verify,
            cu_seqlens=cu_seqlens,
        )

        cu_list = [int(x) for x in cu_seqlens.detach().cpu().tolist()]
        if want_verify and final_st is not None and prefill_slots is not None:
            ref_st = mod.kv_cache[1][prefill_slots.long()].float()
            est_st = final_st.float()
            cos = float(F.cosine_similarity(est_st.reshape(-1), ref_st.reshape(-1), dim=0).item())
            max_d = float((est_st - ref_st).abs().max().item())
            print(
                f"[gdn-parity] layer={l_idx} live ssm_state vs FLA chunk_h final_state: "
                f"cosine={cos:.6f}, max_abs_diff={max_d:.4e}",
                flush=True,
            )
            assert cos > 0.999, f"GDN state parity failed on layer {l_idx}: cos={cos}"
            self._verified_gdn_layers.add(l_idx)

        assert v_new is not None
        self.captured_gdn_raw[l_idx] = (
            h_chunks.squeeze(0).detach(),
            k_norm.detach(),
            v_new.squeeze(0).detach(),
            g_cum.squeeze(0).detach(),
            cu_list,
        )

    def _install_hooks(self) -> None:
        from vllm.forward_context import get_forward_context

        for l_idx in self.layer_ids:
            attn_mod = self.backbone.layers[l_idx].self_attn

            def make_attn_hook(idx: int):
                def _hook(mod: nn.Module, args: Any, output: Any) -> None:
                    if not self.enabled or idx in self.captured_kv:
                        return
                    ctx = get_forward_context()
                    meta_map = ctx.attn_metadata
                    if not meta_map or mod.layer_name not in meta_map:
                        return
                    meta = meta_map[mod.layer_name]
                    n_tok = int(meta.num_actual_tokens)
                    if n_tok <= 0:
                        return
                    slots = meta.slot_mapping[:n_tok].long()
                    kvc = mod.kv_cache
                    blk_sz = kvc.shape[2]
                    blk_id = (slots // blk_sz).clamp_min(0)
                    blk_off = (slots % blk_sz).clamp_min(0)
                    rows = kvc[blk_id, :, blk_off, :]
                    if rows.dtype == torch.uint8:
                        rows = rows.view(torch.float8_e4m3fn).to(torch.bfloat16)
                        k_t, v_t = rows.split(mod.head_dim, dim=-1)
                        k_t = k_t * getattr(mod, "_k_scale", 1.0)
                        v_t = v_t * getattr(mod, "_v_scale", 1.0)
                    else:
                        rows = rows.to(torch.bfloat16)
                        k_t, v_t = rows.split(mod.head_dim, dim=-1)
                    self.captured_kv[idx] = (k_t.detach().clone(), v_t.detach().clone())

                return _hook

            self._hooks.append(attn_mod.register_forward_hook(make_attn_hook(l_idx)))

        for g_idx in self.gdn_layer_ids:
            gdn_mod = self.backbone.layers[g_idx].linear_attn
            orig_fc = gdn_mod._forward_core

            def make_gdn_wrap(idx: int, mod: Any, orig: Any):
                def _wrapped(
                    *,
                    mixed_qkv: torch.Tensor,
                    b: torch.Tensor,
                    a: torch.Tensor,
                    core_attn_out: torch.Tensor,
                ) -> Any:
                    m_copy = b_copy = a_copy = cu_copy = p_slots_copy = None
                    if self.enabled and idx not in self.captured_gdn_raw:
                        ctx = get_forward_context()
                        meta = ctx.attn_metadata.get(mod.prefix) if ctx.attn_metadata else None
                        if (
                            meta is not None
                            and int(meta.num_actual_tokens) >= self.expected_tokens > 0
                            and int(meta.num_prefills) > 0
                        ):
                            n_t = int(meta.num_actual_tokens)
                            n_p = int(meta.num_prefills)
                            m_copy = mixed_qkv[:n_t].detach().clone()
                            b_copy = b[:n_t].detach().clone()
                            a_copy = a[:n_t].detach().clone()
                            qsl = meta.non_spec_query_start_loc
                            if qsl is not None:
                                cu_copy = qsl[: n_p + 1].detach().clone()
                            psl = meta.prefill_state_indices
                            if psl is not None:
                                p_slots_copy = psl[:n_p].detach().clone()
                    res = orig(mixed_qkv=mixed_qkv, b=b, a=a, core_attn_out=core_attn_out)
                    if m_copy is not None and cu_copy is not None:
                        self._extract_gdn_chunk_rep(idx, mod, m_copy, b_copy, a_copy, cu_copy, p_slots_copy)
                    return res

                return _wrapped

            gdn_mod._forward_core = make_gdn_wrap(g_idx, gdn_mod, orig_fc)

        def _backbone_hook(mod: nn.Module, args: Any, kwargs: Any, output: Any) -> None:
            if not self.enabled or self.captured_mixed is not None:
                return
            out_t = output[0] if isinstance(output, tuple) else output
            if isinstance(out_t, torch.Tensor) and out_t.shape[0] >= self.expected_tokens > 0:
                n = self.expected_tokens
                self.captured_mixed = out_t[:n].detach().to(torch.bfloat16).clone()
                if self.hc_count > 1 and getattr(mod, "_mtp_hidden_buffer", None) is not None:
                    self.captured_hc = mod._mtp_hidden_buffer[:n].detach().to(torch.bfloat16).clone()
                else:
                    self.captured_hc = self.captured_mixed
                inp_ids = args[0] if args else kwargs.get("input_ids")
                if isinstance(inp_ids, torch.Tensor):
                    self.captured_input_ids = inp_ids[:n].detach().cpu().clone()

        self._hooks.append(self.backbone.register_forward_hook(_backbone_hook, with_kwargs=True))

    @torch.no_grad()
    def lookup_ple(
        self,
        prev2_ids: torch.Tensor,
        prev1_ids: torch.Tensor,
        curr_ids: torch.Tensor,
    ) -> torch.Tensor | None:
        if not self.use_ple or self.ple_emb is None:
            return None
        ple = self.ple_emb
        ngram_ids = compute_qwen4_ple_ngram_ids(
            prev2_ids,
            prev1_ids,
            curr_ids,
            ple.layer_multipliers,
            ple.ngram_heads_vocab_sizes,
            ple.ngram_heads_offsets,
            eos_token_id=int(ple.eos_token_id),
            heads_per_ngram=int(ple.heads_per_ngram),
        )
        lead_shape = curr_ids.shape
        flat_ids = ngram_ids.reshape(-1, ngram_ids.shape[-1])
        ng = ple.ngram_embedding
        raw = ng.sync_lookup(flat_ids) if hasattr(ng, "sync_lookup") else ng(flat_ids)
        emb = ng.dequantize(raw.flatten(-2), torch.bfloat16)
        return emb.reshape(*lead_shape, -1)

    def clear(self) -> None:
        self.captured_mixed = None
        self.captured_hc = None
        self.captured_input_ids = None
        self.captured_kv.clear()
        self.captured_gdn_raw.clear()


@torch.no_grad()
def reconstruct_anchor_gdn_states(
    raw_entry: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[int]],
    seq_offsets: list[int],
    lengths: list[int],
    anchors_t: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Vectorized exact reconstruction of `S_anchor: [B, M, Hv=32, Dv=128, Dk=128]` in BF16."""
    h_chunks, k_norm, v_new, g_cum, cu_list = raw_entry
    device = h_chunks.device
    bsz, num_anchors = anchors_t.shape
    hv, dv, dk = h_chunks.shape[-3], h_chunks.shape[-2], h_chunks.shape[-1]
    hk = k_norm.shape[-2]
    rep = hv // hk

    slot_by_start: dict[int, int] = {}
    chunk_starts: list[int] = []
    acc_c = 0
    for s_i in range(len(cu_list) - 1):
        bos_i = cu_list[s_i]
        len_i = cu_list[s_i + 1] - bos_i
        slot_by_start[bos_i] = s_i
        chunk_starts.append(acc_c)
        acc_c += (len_i + chunk_size - 1) // chunk_size

    bos_vec: list[int] = []
    eos_vec: list[int] = []
    boh_vec: list[int] = []
    for b, off in enumerate(seq_offsets):
        if off in slot_by_start:
            sl = slot_by_start[off]
            bos_vec.append(cu_list[sl])
            eos_vec.append(cu_list[sl + 1])
            boh_vec.append(chunk_starts[sl])
        else:
            bos_vec.append(off)
            eos_vec.append(off + lengths[b])
            boh_vec.append(sum((lengths[j] + chunk_size - 1) // chunk_size for j in range(b)))

    bos_t = torch.tensor(bos_vec, dtype=torch.long, device=device).unsqueeze(1)  # [B, 1]
    eos_t = torch.tensor(eos_vec, dtype=torch.long, device=device).unsqueeze(1)  # [B, 1]
    boh_t = torch.tensor(boh_vec, dtype=torch.long, device=device).unsqueeze(1)  # [B, 1]

    c_idx = anchors_t // chunk_size                     # [B, M]
    r_idx = anchors_t - c_idx * chunk_size              # [B, M] in 0..63
    global_c = (boh_t + c_idx).reshape(-1)              # [N]
    global_a = (bos_t + anchors_t).reshape(-1)          # [N]

    n_bm = bsz * num_anchors
    h_pre = h_chunks[global_c].float()                  # [N, Hv, Dv, Dk]
    g_a = g_cum[global_a].float()                       # [N, Hv]

    rel = torch.arange(chunk_size, dtype=torch.long, device=device).view(1, 1, chunk_size)
    tok_pos = bos_t.unsqueeze(-1) + (c_idx * chunk_size).unsqueeze(-1) + rel  # [B, M, 64]
    valid_rel = (rel <= r_idx.unsqueeze(-1)) & (tok_pos < eos_t.unsqueeze(-1))
    safe_pos = tok_pos.clamp(min=0, max=k_norm.shape[0] - 1).reshape(n_bm, chunk_size)
    valid_flat = valid_rel.reshape(n_bm, chunk_size)

    g_tok = g_cum[safe_pos].float()                     # [N, 64, Hv]
    diff_g = torch.where(valid_flat.unsqueeze(-1), g_a.unsqueeze(1) - g_tok, torch.full_like(g_tok, -1e9))
    decay_tok = torch.where(valid_flat.unsqueeze(-1), torch.exp(diff_g.clamp(max=0.0)), torch.zeros_like(g_tok))

    v_tok = v_new[safe_pos].float() * decay_tok.unsqueeze(-1)  # [N, 64, Hv, Dv]
    k_tok = k_norm[safe_pos].float()                           # [N, 64, Hk, Dk]
    if rep > 1:
        k_tok = k_tok.repeat_interleave(rep, dim=2)            # [N, 64, Hv, Dk]
    k_tok = torch.where(valid_flat.view(n_bm, chunk_size, 1, 1), k_tok, torch.zeros_like(k_tok))

    # [N*Hv, Dv, 64] @ [N*Hv, 64, Dk] -> [N*Hv, Dv, Dk]
    v_mat = v_tok.permute(0, 2, 3, 1).reshape(n_bm * hv, dv, chunk_size).to(torch.bfloat16)
    k_mat = k_tok.permute(0, 2, 1, 3).reshape(n_bm * hv, chunk_size, dk).to(torch.bfloat16)
    delta_s = torch.bmm(v_mat, k_mat).float().view(n_bm, hv, dv, dk)

    s_anc = h_pre * torch.exp(g_a.clamp(max=0.0)).view(n_bm, hv, 1, 1) + delta_s
    return s_anc.to(torch.bfloat16).view(bsz, num_anchors, hv, dv, dk)


def sample_anchors_for_sequence(
    asst_mask: list[bool],
    seq_len: int,
    block_size: int,
    num_anchors: int,
    rng: random.Random,
) -> tuple[list[int], list[list[bool]]]:
    candidates = [a for a in range(0, seq_len - 2) if asst_mask[a + 1] or asst_mask[a + 2]]
    if not candidates:
        candidates = list(range(0, max(1, seq_len - 2)))

    if len(candidates) >= num_anchors:
        deep_cut = max(1024, seq_len // 2) if seq_len >= 3500 else 512
        deep_frac = 0.72 if seq_len >= 3500 else 0.65
        deep = [a for a in candidates if a >= deep_cut]
        early = [a for a in candidates if a < deep_cut]
        if deep and early:
            want_deep = min(len(deep), max(num_anchors // 2, int(round(num_anchors * deep_frac))))
            want_early = num_anchors - want_deep
            if want_early > len(early):
                want_early = len(early)
                want_deep = min(len(deep), num_anchors - want_early)
            chosen = sorted(rng.sample(early, want_early) + rng.sample(deep, want_deep))
        else:
            chosen = sorted(rng.sample(candidates, num_anchors))
    else:
        chosen = sorted(rng.choices(candidates, k=num_anchors))

    valid_slots: list[list[bool]] = []
    for a in chosen:
        row_v: list[bool] = []
        for s in range(block_size):
            target_pos = a + 2 + s
            ok = (target_pos < seq_len) and asst_mask[target_pos]
            row_v.append(ok)
        if not any(row_v) and (a + 2 < seq_len):
            row_v[0] = True
        valid_slots.append(row_v)
    return chosen, valid_slots


def _to_dev(x: Any, device: torch.device) -> Any:
    """Move every tensor in a (nested) batch to the student's device; a no-op on one GPU."""
    if isinstance(x, torch.Tensor):
        return x if x.device == device else x.to(device, non_blocking=True)
    if isinstance(x, dict):
        return {k: _to_dev(v, device) for k, v in x.items()}
    if isinstance(x, list):
        return [_to_dev(v, device) for v in x]
    if isinstance(x, tuple):
        return tuple(_to_dev(v, device) for v in x)
    return x


_SDEV_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _sdev(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    """The student's copy of a frozen teacher tensor (embedding, head), made once per device."""
    if t.device == device:
        return t
    key = (id(t), str(device))
    if key not in _SDEV_CACHE:
        _SDEV_CACHE[key] = t.detach().to(device)
    return _SDEV_CACHE[key]


def _sple(capturer: Any, device: torch.device) -> Callable[..., Any]:
    """PLE lookup that runs on the teacher's table and returns rows on the student's device."""
    tdev = capturer.embed_weight.device
    if tdev == device:
        return capturer.lookup_ple

    def lookup(*args: Any, **kwargs: Any) -> Any:
        with torch.cuda.device(tdev):
            rows = capturer.lookup_ple(*_to_dev(args, tdev), **_to_dev(kwargs, tdev))
        return _to_dev(rows, device)

    return lookup


def extract_batch_training_tensors(
    llm: Any,
    capturer: TeacherFeatureCapture,
    batch_seqs: list[tuple[list[int], list[bool], str]],
    *,
    num_anchors: int,
    block_size: int,
    teacher_top_k: int,
    rng: random.Random,
    device: torch.device,
) -> dict[str, Any]:
    from vllm import SamplingParams, TokensPrompt

    lengths = [len(s[0]) for s in batch_seqs]
    total_toks = sum(lengths)
    max_l = max(lengths)
    bsz = len(batch_seqs)

    capturer.clear()
    capturer.expected_tokens = total_toks
    capturer.enabled = True
    try:
        prompts = [TokensPrompt(prompt_token_ids=s[0]) for s in batch_seqs]
        with torch.cuda.device(capturer.embed_weight.device):
            _ = llm.generate(prompts, SamplingParams(max_tokens=1, temperature=0.0), use_tqdm=False)
    finally:
        capturer.enabled = False

    assert capturer.captured_mixed is not None and capturer.captured_hc is not None
    assert len(capturer.captured_kv) == len(capturer.layer_ids), (
        f"Captured KV layers {list(capturer.captured_kv)} != {capturer.layer_ids}"
    )
    if capturer.gdn_layer_ids:
        assert len(capturer.captured_gdn_raw) == len(capturer.gdn_layer_ids), (
            f"Captured GDN layers {list(capturer.captured_gdn_raw)} != {capturer.gdn_layer_ids}"
        )

    mixed_cat = capturer.captured_mixed
    hc_cat = capturer.captured_hc
    cap_ids_list = capturer.captured_input_ids.tolist() if capturer.captured_input_ids is not None else None
    seq_offsets: list[int] = []
    if cap_ids_list is not None and len(cap_ids_list) == total_toks:
        used_starts: set[int] = set()
        for ids, _, _ in batch_seqs:
            ln = len(ids)
            head = ids[: min(12, ln)]
            found = -1
            pos = 0
            while pos <= total_toks - ln:
                if pos not in used_starts and cap_ids_list[pos : pos + len(head)] == head and cap_ids_list[pos : pos + ln] == ids:
                    found = pos
                    used_starts.add(pos)
                    break
                pos += 1
            if found < 0:
                raise RuntimeError("Could not align prompt sequence inside vLLM prefill input_ids")
            seq_offsets.append(found)
    else:
        cur = 0
        for ln in lengths:
            seq_offsets.append(cur)
            cur += ln

    kv_padded: list[tuple[torch.Tensor, torch.Tensor]] = []
    for l_idx in capturer.layer_ids:
        k_cat, v_cat = capturer.captured_kv[l_idx]
        k_pad = torch.zeros((bsz, 2, max_l, k_cat.shape[-1]), dtype=torch.bfloat16, device=device)
        v_pad = torch.zeros((bsz, 2, max_l, v_cat.shape[-1]), dtype=torch.bfloat16, device=device)
        for b, ln in enumerate(lengths):
            off = seq_offsets[b]
            k_pad[b, :, :ln, :] = k_cat[off : off + ln].transpose(0, 1)
            v_pad[b, :, :ln, :] = v_cat[off : off + ln].transpose(0, 1)
        kv_padded.append((k_pad, v_pad))

    mixed_pad = torch.zeros((bsz, max_l, mixed_cat.shape[-1]), dtype=torch.bfloat16, device=device)
    hc_pad = torch.zeros((bsz, max_l, hc_cat.shape[-1]), dtype=torch.bfloat16, device=device)
    tokens_pad = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
    ctx_valid = torch.zeros((bsz, max_l), dtype=torch.bool, device=device)
    for b, (ids, _, _) in enumerate(batch_seqs):
        ln = len(ids)
        off = seq_offsets[b]
        mixed_pad[b, :ln] = mixed_cat[off : off + ln]
        hc_pad[b, :ln] = hc_cat[off : off + ln]
        tokens_pad[b, :ln] = torch.tensor(ids, dtype=torch.long, device=device)
        ctx_valid[b, :ln] = True

    anchors_list: list[list[int]] = []
    valid_list: list[list[list[bool]]] = []
    for ids, amask, _ in batch_seqs:
        anc, vslots = sample_anchors_for_sequence(amask, len(ids), block_size, num_anchors, rng)
        anchors_list.append(anc)
        valid_list.append(vslots)

    anchors_t = torch.tensor(anchors_list, dtype=torch.long, device=device)  # [B, M]
    valid_mask_t = torch.tensor(valid_list, dtype=torch.bool, device=device)  # [B, M, K]

    gdn_states_anchor: list[torch.Tensor] | None = None
    if capturer.gdn_layer_ids:
        gdn_states_anchor = [
            reconstruct_anchor_gdn_states(
                _to_dev(capturer.captured_gdn_raw[g_idx], device),
                seq_offsets,
                lengths,
                anchors_t,
            )
            for g_idx in capturer.gdn_layer_ids
        ]

    capturer.clear()

    batch_idx = torch.arange(bsz, device=device).unsqueeze(1)
    anchor_hidden = hc_pad[batch_idx, anchors_t]
    prev1_ids = tokens_pad[batch_idx, anchors_t]
    eos_id = int(capturer.ple_emb.eos_token_id) if capturer.ple_emb is not None else 248044
    prev2_raw = tokens_pad[batch_idx, (anchors_t - 1).clamp_min(0)]
    prev2_ids = torch.where(anchors_t > 0, prev2_raw, torch.full_like(prev2_raw, eos_id))
    bonus_pos = (anchors_t + 1).clamp(max=max_l - 1)
    bonus_ids = tokens_pad[batch_idx, bonus_pos]
    bonus_emb = F.embedding(bonus_ids, _sdev(capturer.embed_weight, device))

    slot_offsets_km1 = torch.arange(block_size - 1, device=device).view(1, 1, -1)
    prefix_pos = (anchors_t.unsqueeze(-1) + 2 + slot_offsets_km1).clamp(max=max_l - 1)
    prefix_ids = tokens_pad[batch_idx.unsqueeze(-1), prefix_pos]
    prefix_emb = F.embedding(prefix_ids, _sdev(capturer.embed_weight, device))

    bonus_ple_emb: torch.Tensor | None = None
    prefix_ple_embs: torch.Tensor | None = None
    if capturer.use_ple and capturer.ple_emb is not None:
        if capturer.ple_in_feedback:
            hist_ids = torch.cat(
                (
                    prev2_ids.unsqueeze(-1),
                    prev1_ids.unsqueeze(-1),
                    bonus_ids.unsqueeze(-1),
                    prefix_ids,
                ),
                dim=-1,
            )  # [B, M, K + 2]
            prefix_ple_embs = _sple(capturer, device)(
                hist_ids[:, :, :block_size],
                hist_ids[:, :, 1 : block_size + 1],
                hist_ids[:, :, 2 : block_size + 2],
            )
            if prefix_ple_embs is not None:
                bonus_ple_emb = prefix_ple_embs[:, :, 0, :]
        else:
            bonus_ple_emb = _sple(capturer, device)(prev2_ids, prev1_ids, bonus_ids)

    slot_offsets_k = torch.arange(block_size, device=device).view(1, 1, -1)
    teacher_h_pos = (anchors_t.unsqueeze(-1) + 1 + slot_offsets_k).clamp(max=max_l - 1)
    teacher_mixed_h = mixed_pad[batch_idx.unsqueeze(-1), teacher_h_pos]

    with torch.no_grad():
        th_flat = teacher_mixed_h.reshape(-1, teacher_mixed_h.shape[-1])
        top_ids_chunks: list[torch.Tensor] = []
        top_lp_chunks: list[torch.Tensor] = []
        for s in range(0, th_flat.shape[0], 2048):
            e = min(th_flat.shape[0], s + 2048)
            t_logits = F.linear(th_flat[s:e], _sdev(capturer.lm_head_weight, device))
            t_vals, t_idx = torch.topk(t_logits, k=teacher_top_k, dim=-1)
            t_lp = torch.log_softmax(t_vals.float(), dim=-1)
            top_ids_chunks.append(t_idx)
            top_lp_chunks.append(t_lp.to(torch.bfloat16))
            del t_logits
        target_top_ids = torch.cat(top_ids_chunks, dim=0).view(bsz, num_anchors, block_size, teacher_top_k)
        target_top_lp = torch.cat(top_lp_chunks, dim=0).view(bsz, num_anchors, block_size, teacher_top_k)

    return {
        "prev2_ids": prev2_ids,
        "prev1_ids": prev1_ids,
        "bonus_ids": bonus_ids,
        "bonus_emb": bonus_emb,
        "bonus_ple_emb": bonus_ple_emb,
        "anchor_hidden": anchor_hidden,
        "teacher_mixed_h": teacher_mixed_h,
        "kv_padded": kv_padded,
        "gdn_states": gdn_states_anchor,
        "anchors": anchors_t,
        "prefix_ids": prefix_ids,
        "prefix_emb": prefix_emb,
        "prefix_ple_embs": prefix_ple_embs,
        "target_top_ids": target_top_ids,
        "target_top_lp": target_top_lp,
        "valid_mask": valid_mask_t,
        "ctx_valid": ctx_valid,
        "max_l": max_l,
        "total_tokens": total_toks,
    }


def pack_token_budget_batches(
    seqs: list[tuple[list[int], list[bool], str]],
    max_bsz: int,
    max_batch_tokens: int,
    *,
    drop_incomplete_short: bool = False,
) -> list[list[tuple[list[int], list[bool], str]]]:
    if max_batch_tokens <= 0:
        out = []
        for j in range(0, len(seqs), max_bsz):
            sl = seqs[j : j + max_bsz]
            if len(sl) == max_bsz or (sl and not drop_incomplete_short):
                out.append(sl)
        return out
    batches: list[list[tuple[list[int], list[bool], str]]] = []
    cur: list[tuple[list[int], list[bool], str]] = []
    cur_max = 0
    for item in seqs:
        ln = len(item[0])
        nxt_max = max(cur_max, ln)
        if cur and (len(cur) >= max_bsz or (len(cur) + 1) * nxt_max > max_batch_tokens):
            batches.append(cur)
            cur = [item]
            cur_max = ln
        else:
            cur.append(item)
            cur_max = nxt_max
    if cur and (not drop_incomplete_short or len(cur) == max_bsz or cur_max >= 3500):
        batches.append(cur)
    return batches


def plan_epoch_batches(
    ep_data: list[tuple[list[int], list[bool], str]],
    epoch: int,
    *,
    batch_size: int,
    max_batch_tokens: int,
    dp_world_size: int,
    grad_accum: int,
) -> list[list[tuple[list[int], list[bool], str]]]:
    """All micro-batches of one epoch in training order, trimmed to whole optimizer steps.

    Rank r trains on `[r::dp_world_size]`; every `dp_world_size * grad_accum` consecutive entries form
    one optimizer step. With `max_batch_tokens` a micro-batch holds fewer than `batch_size` rows, so
    the step count comes from this plan, not from the row count.
    """
    ep_data = list(ep_data)
    ep_shuf_rng = random.Random(20261211 + epoch * 7919)
    ep_shuf_rng.shuffle(ep_data)
    mega = batch_size * max(32, dp_world_size * 16)
    all_batches: list[list[tuple[list[int], list[bool], str]]] = []
    for i in range(0, len(ep_data), mega):
        chunk = sorted(ep_data[i : i + mega], key=lambda x: len(x[0]))
        all_batches.extend(pack_token_budget_batches(chunk, batch_size, max_batch_tokens, drop_incomplete_short=True))
    step_span = dp_world_size * grad_accum
    usable = (len(all_batches) // step_span) * step_span
    if step_span > 1:
        # Shuffle length-matched groups together so all DP ranks see similar sequence lengths per step.
        dp_groups = [all_batches[j : j + step_span] for j in range(0, usable, step_span)]
        ep_shuf_rng.shuffle(dp_groups)
        return [b_item for grp in dp_groups for b_item in grp]
    all_batches = all_batches[:usable]
    ep_shuf_rng.shuffle(all_batches)
    return all_batches


@torch.no_grad()
def evaluate_validation(
    model: Qwen4TetherModel,
    llm: Any,
    capturer: TeacherFeatureCapture,
    val_data: list[tuple[list[int], list[bool], str]],
    *,
    batch_size: int,
    max_batch_tokens: int = 0,
    num_anchors: int,
    cfg: Qwen4TetherConfig,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    rng = random.Random(12345)
    dom_stats: dict[str, dict[str, Any]] = {}
    long_stats = {"n": 0, "exp_tok": 0.0, "rec64": 0.0, "loss": 0.0}
    block_size = cfg.default_block_size

    val_sorted = sorted(val_data, key=lambda x: len(x[0]))
    val_batches = pack_token_budget_batches(val_sorted, batch_size, max_batch_tokens, drop_incomplete_short=False)
    for batch_seqs in val_batches:
        b = extract_batch_training_tensors(
            llm,
            capturer,
            batch_seqs,
            num_anchors=num_anchors,
            block_size=block_size,
            teacher_top_k=cfg.teacher_top_k,
            rng=rng,
            device=device,
        )
        b = _to_dev(b, device)
        bmask = model.build_window_bool_mask(
            b["anchors"], b["max_l"], block_size=block_size, ctx_valid_mask=b["ctx_valid"]
        )
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            base_h, deltas, u_slots = model.forward_training(
                b["bonus_emb"],
                b["anchor_hidden"],
                b["kv_padded"],
                b["anchors"],
                b["prefix_emb"],
                bonus_ple_emb=b["bonus_ple_emb"],
                prefix_ple_embs=b["prefix_ple_embs"],
                use_dagger=(model.token_feedback is not None),
                bonus_ids=b["bonus_ids"],
                prev2_ids=b["prev2_ids"],
                prev1_ids=b["prev1_ids"],
                embed_weight=_sdev(capturer.embed_weight, device),
                lm_head_weight=_sdev(capturer.lm_head_weight, device),
                ple_lookup_fn=_sple(capturer, device),
                gdn_states=b["gdn_states"],
                block_size=block_size,
                bool_attn_mask=bmask,
            )
        for row_i, (seq_ids_r, _, dom) in enumerate(batch_seqs):
            _, m = compute_dpace_tether_loss(
                base_h[row_i : row_i + 1],
                None if deltas is None else deltas[row_i : row_i + 1],
                b["teacher_mixed_h"][row_i : row_i + 1],
                b["target_top_ids"][row_i : row_i + 1],
                b["target_top_lp"][row_i : row_i + 1],
                _sdev(capturer.lm_head_weight, device),
                b["valid_mask"][row_i : row_i + 1],
                u_slots=u_slots[row_i : row_i + 1],
                bonus_ids=b["bonus_ids"][row_i : row_i + 1],
                teacher_prefix_ids=b["prefix_ids"][row_i : row_i + 1],
                candidate_selector=model.candidate_selector,
                shortlist_k=cfg.shortlist_k,
                base_loss_share=cfg.base_loss_share,
                survival_floor=cfg.dpace_survival_floor,
                feedback_from_slot0=cfg.feedback_from_slot0,
                slot0_weight_boost=cfg.slot0_weight_boost,
                inject_missing_gt=False,
            )
            st = dom_stats.setdefault(
                dom,
                {"n": 0, "loss": 0.0, "exp_tok": 0.0, "s0": 0.0, "s1": 0.0, "s2": 0.0, "s3": 0.0, "base_s1": 0.0, "rec64": 0.0},
            )
            st["n"] += 1
            st["loss"] += m["loss"]
            st["exp_tok"] += m["expected_tokens_per_cycle"]
            st["s0"] += m["slot0_acc"]
            st["s1"] += m["slot1_acc"]
            st["s2"] += m["slot2_acc"]
            st["s3"] += m["slot3_acc"]
            st["base_s1"] += m["base_slot1_acc"]
            st["rec64"] += m["recall64"]
            if len(seq_ids_r) >= 3800:
                long_stats["n"] += 1
                long_stats["exp_tok"] += m["expected_tokens_per_cycle"]
                long_stats["rec64"] += m["recall64"]
                long_stats["loss"] += m["loss"]

    summary: dict[str, Any] = {"by_domain": {}}
    tot_n = 0
    tot_exp = 0.0
    tot_loss = 0.0
    tot_rec = 0.0
    for dom, st in sorted(dom_stats.items()):
        n = max(1, st["n"])
        summary["by_domain"][dom] = {
            "count": st["n"],
            "loss": round(st["loss"] / n, 4),
            "expected_tokens_per_cycle": round(st["exp_tok"] / n, 3),
            "recall_k": round(st["rec64"] / n, 4),
            "slot0_acc": round(st["s0"] / n, 4),
            "slot1_acc": round(st["s1"] / n, 4),
            "slot2_acc": round(st["s2"] / n, 4),
            "slot3_acc": round(st["s3"] / n, 4),
            "base_slot1_acc": round(st["base_s1"] / n, 4),
        }
        tot_n += st["n"]
        tot_exp += st["exp_tok"]
        tot_loss += st["loss"]
        tot_rec += st["rec64"]
    mean = lambda total: total / tot_n if tot_n else math.nan  # no rows measure nothing, which is not a score of 0
    summary["overall_loss"] = round(mean(tot_loss), 4)
    summary["overall_recall_k"] = round(mean(tot_rec), 4)
    summary["overall_expected_tokens_per_cycle"] = round(mean(tot_exp), 3)
    if long_stats["n"] > 0:
        ln_n = long_stats["n"]
        summary["long_ctx_4k_plus"] = {
            "count": ln_n,
            "loss": round(long_stats["loss"] / ln_n, 4),
            "recall_k": round(long_stats["rec64"] / ln_n, 4),
            "expected_tokens_per_cycle": round(long_stats["exp_tok"] / ln_n, 3),
        }
    model.train()
    return summary


TRAIN_STATE_FILE = "training_state.pt"


def _atomic_write(path: Path, write_fn: Callable[[str], None]) -> None:
    """Write through `write_fn(tmp_path)` and publish with os.replace, so a crash never leaves a partial file."""
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        write_fn(str(tmp))
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def save_tether_checkpoint(
    model: Qwen4TetherModel,
    out_dir: Path,
    step: int,
    val_summary: dict[str, Any] | None = None,
    train_state: dict[str, Any] | None = None,
    split: RowSplit | None = None,
) -> None:
    """Save inference weights, the digests of their rows, meta and (optionally) the full training state.

    Each file is replaced atomically.

    `training_meta.json` is written last and carries the step; a resume checks that `training_state.pt`
    has the same step, so a crash between files cannot pair weights and state from different steps.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(out_dir)
    state = model.export_inference_state_dict()
    _atomic_write(out_dir / "model.safetensors", lambda f: save_file(state, f))
    if split is not None:
        split.save(out_dir)
    if train_state is not None:
        if int(train_state["global_step"]) != int(step):
            raise ValueError(f"train_state step {train_state['global_step']} != checkpoint step {step}")
        _atomic_write(out_dir / TRAIN_STATE_FILE, lambda f: torch.save(train_state, f))
    meta = {"step": step, "val_summary": val_summary, "has_train_state": train_state is not None}
    payload = json.dumps(meta, indent=2)
    _atomic_write(out_dir / "training_meta.json", lambda f: Path(f).write_text(payload, encoding="utf-8"))


def build_tether_train_state(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    *,
    global_step: int,
    epoch: int,
    next_batch: int,
    signature: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Everything needed to continue a run exactly: FP32 master weights, AdamW moments, scheduler position,
    and the data position (epoch, index of the next micro-batch in this rank's epoch order).

    Data order and RNG are pure functions of (epoch, rank, batch index, step), so no RNG state is stored.
    `signature` holds the settings the data order depends on; resume refuses a mismatch.
    """
    return {
        "model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "global_step": int(global_step),
        "epoch": int(epoch),
        "next_batch": int(next_batch),
        "signature": dict(signature),
        "extra": dict(extra or {}),
    }


def load_tether_train_state(
    ckpt_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    *,
    signature: dict[str, Any],
) -> dict[str, Any] | None:
    """Restore a state saved by `build_tether_train_state` + `save_tether_checkpoint`.

    Returns None when the checkpoint has no training state (weights-only checkpoint). Returns the dict with
    `global_step`, `epoch`, `next_batch`, `extra` otherwise. Raises on a step or signature mismatch.
    """
    path = Path(ckpt_dir) / TRAIN_STATE_FILE
    if not path.exists():
        return None
    st = torch.load(str(path), map_location="cpu", weights_only=False)
    meta_p = Path(ckpt_dir) / "training_meta.json"
    if meta_p.exists():
        meta_step = int(json.loads(meta_p.read_text(encoding="utf-8"))["step"])
        if meta_step != int(st["global_step"]):
            raise ValueError(
                f"{ckpt_dir}: training_meta.json step {meta_step} != {TRAIN_STATE_FILE} step {st['global_step']}"
            )
    diffs = {k: (st["signature"].get(k), v) for k, v in signature.items() if st["signature"].get(k) != v}
    if diffs:
        raise ValueError(f"{ckpt_dir}: cannot resume exactly, run settings changed (saved, now): {diffs}")
    model.load_state_dict(st["model"], strict=True)
    optimizer.load_state_dict(st["optimizer"])  # casts moments to each param's device
    scheduler.load_state_dict(st["scheduler"])
    return {k: st[k] for k in ("global_step", "epoch", "next_batch", "extra")}


def was_warm_started(state: dict[str, Any]) -> bool:
    """Whether the run with this training state began from the weights of a checkpoint and measured them first.

    One that began with --resume-from, from weights alone, and has neither a selector nor a GDN readout does not measure
    them. So False can also stand for such a run.
    """
    return state["extra"].get("base_overall_exp") is not None


def interrupted_run(ckpt_dir: Path) -> tuple[RowSplit, bool, bool]:
    """The split of the run whose training state is in `ckpt_dir`, whether it is a warm-started one, and whether its
    selector learns on top of the target's embeddings (`bind_target_basis`)."""
    path = str(ckpt_dir / TRAIN_STATE_FILE)
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if "row_split" in state["extra"]:
        split = RowSplit.from_bytes(state["extra"]["row_split"])
    else:
        gap = f"the run in {short_name(ckpt_dir)} began before checkpoints named the rows behind them"
        split = RowSplit(gap=gap, start=UNKNOWN_START, by_position=True, both_sides=True)
    on_target_basis = any("._pred_basis_" in name for name in state["model"])
    return split.completed(ckpt_dir), was_warm_started(state), on_target_basis


def tether_resume_signature(args: Any, *, grad_accum: int, total_steps: int, tok_cache_id: str) -> dict[str, Any]:
    """Settings the data order depends on; an exact resume refuses a checkpoint saved under different ones."""
    return {
        "dp_world_size": args.dp_world_size,
        "batch_size": args.batch_size,
        "grad_accum": grad_accum,
        "max_batch_tokens": args.max_batch_tokens,
        "max_seq_len": args.max_seq_len,
        "epochs": args.epochs,
        "total_steps": total_steps,
        "harvest_glob": args.harvest_glob,
        "val_size": args.val_size,
        "tok_cache_id": tok_cache_id,
        "prose_upsample": args.prose_upsample,
        "deep_turn_upsample": args.deep_turn_upsample,
        "long_ctx_upsample": args.long_ctx_upsample,
    }


def scale_accumulated_grads(
    params: Any,
    global_items: float,
    world_size: int = 1,
) -> bool:
    """Finish token-weighted gradient accumulation.

    Each micro-batch's mean loss is backpropagated multiplied by its item count n_i (valid slots), so the
    accumulated gradient is sum_i n_i * grad(mean_i). Dividing by the window's global count N gives the
    gradient of one big batch's mean (the num_items_in_batch rule). The factor world_size / N pre-compensates
    the 1/world_size of the DP gradient average. Returns False (grads left untouched) when N == 0.
    """
    if global_items <= 0:
        return False
    factor = float(world_size) / float(global_items)
    for p in params:
        if p.grad is not None:
            p.grad.mul_(factor)
    return True


def finish_tether_accumulation(
    model: nn.Module,
    trunk_items: float,
    selector_items: float,
    world_size: int = 1,
) -> bool:
    """Divide accumulated Tether grads by the window's global weight sums (see compute_dpace_tether_loss
    with count_weighted=True): selector parameters by the selector count, everything else by the trunk
    count. Returns False (grads untouched) when the window has no trunk weight at all.
    """
    if trunk_items <= 0:
        return False
    selector = getattr(model, "candidate_selector", None)
    sel_ids = {id(p) for p in selector.parameters()} if selector is not None else set()
    scale_accumulated_grads([p for p in model.parameters() if id(p) not in sel_ids], trunk_items, world_size)
    if sel_ids:
        scale_accumulated_grads(selector.parameters(), selector_items, world_size)
    return True


def tether_total_steps(epoch_plans: list[list[Any]], step_span: int, max_steps: int = 0) -> int:
    """Optimizer steps the loop takes over `epoch_plans` (from plan_epoch_batches); --max-steps wins."""
    if max_steps > 0:
        return max_steps
    return max(1, sum(len(p) // step_span for p in epoch_plans))


def clip_tether_grad_norm(model: nn.Module, max_norm: float = 1.0) -> float:
    """Clip by the global L2 norm over every parameter that has a gradient; returns the pre-clip norm."""
    params = [p for p in model.parameters() if p.grad is not None]
    if not params:
        return 0.0
    return float(torch.nn.utils.clip_grad_norm_(params, max_norm).item())


def set_trunk_trainable(model: Qwen4TetherModel, trainable: bool) -> None:
    for name, p in model.named_parameters():
        is_new = ("codebook" in name) or any(
            tag in name
            for tag in (
                "gdn_attn.",
                "attention_conv.",
                "mlp_conv.",
                "candidate_selector.",
            )
        )
        if not is_new:
            p.requires_grad_(trainable)


def build_optimizer(
    model: Qwen4TetherModel,
    base_lr: float,
    warm_started_v3: bool,
    trunk_lr_scale: float = 0.08,
    pre_head_norm_lr_scale: float = 10.0,
    selector_lr_scale: float = 1.5,
    codebook_lr_scale: float = 3.5,
) -> torch.optim.Optimizer:
    def _is_norm_or_gate(name: str, p: nn.Parameter) -> bool:
        if "codebook" in name or "candidate_selector." in name:
            return False
        return p.ndim <= 1 or any(
            tag in name for tag in ("norm.", "_norm.", "gate", "slot_", "base_kernel", "z_bias")
        )

    if not warm_started_v3:
        norm_gate_params = [p for n, p in model.named_parameters() if _is_norm_or_gate(n, p)]
        ng_ids = {id(p) for p in norm_gate_params}
        other_params = [p for p in model.parameters() if id(p) not in ng_ids]
        return torch.optim.AdamW(
            [
                {"params": other_params, "lr": base_lr, "weight_decay": 0.01},
                {"params": norm_gate_params, "lr": base_lr * 3.0, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.95),
            fused=True,
        )

    trunk_params: list[nn.Parameter] = []
    pre_head_norm_params: list[nn.Parameter] = []
    norm_gate_params = []
    gdn_conv_params: list[nn.Parameter] = []
    selector_dense_params: list[nn.Parameter] = []
    codebook_delta_params: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if "codebook" in name:
            codebook_delta_params.append(p)
        elif "candidate_selector." in name:
            selector_dense_params.append(p)
        elif name.startswith("pre_head_norm."):
            pre_head_norm_params.append(p)
        elif _is_norm_or_gate(name, p):
            norm_gate_params.append(p)
        elif any(tag in name for tag in ("gdn_attn.", "attention_conv.", "mlp_conv.")):
            gdn_conv_params.append(p)
        else:
            trunk_params.append(p)

    has_folded_codebooks = (
        model.candidate_selector is not None
        and not model.candidate_selector._has_target_basis
    )
    codebook_wd = 0.0 if has_folded_codebooks else 0.05
    trunk_lr = base_lr * trunk_lr_scale
    pre_head_norm_lr = base_lr * pre_head_norm_lr_scale
    norm_gate_lr = base_lr * min(2.5, max(0.8, trunk_lr_scale * 2.5))
    gdn_conv_lr = base_lr * max(0.40, trunk_lr_scale)
    selector_lr = base_lr * selector_lr_scale
    delta_lr = base_lr * (codebook_lr_scale if has_folded_codebooks else 0.55)
    print(
        f"[optim] FP32-master decoupled groups: trunk={sum(p.numel() for p in trunk_params)/1e6:.2f}M (lr={trunk_lr:.1e}), "
        f"pre_head_norm={sum(p.numel() for p in pre_head_norm_params)/1e3:.2f}K (lr={pre_head_norm_lr:.1e}, wd=0.0), "
        f"norm+gates={sum(p.numel() for p in norm_gate_params)/1e6:.2f}M (lr={norm_gate_lr:.1e}, wd=0.0), "
        f"gdn+conv={sum(p.numel() for p in gdn_conv_params)/1e6:.2f}M (lr={gdn_conv_lr:.1e}), "
        f"selector_proj={sum(p.numel() for p in selector_dense_params)/1e6:.2f}M (lr={selector_lr:.1e}, wd=1e-3), "
        f"codebooks={sum(p.numel() for p in codebook_delta_params)/1e6:.2f}M (lr={delta_lr:.1e}, wd={codebook_wd:.2f}, eps=1e-10)",
        flush=True,
    )
    return torch.optim.AdamW(
        [
            {"params": trunk_params, "lr": trunk_lr, "weight_decay": 0.01},
            {"params": pre_head_norm_params, "lr": pre_head_norm_lr, "weight_decay": 0.0},
            {"params": norm_gate_params, "lr": norm_gate_lr, "weight_decay": 0.0},
            {"params": gdn_conv_params, "lr": gdn_conv_lr, "weight_decay": 0.01},
            {"params": selector_dense_params, "lr": selector_lr, "weight_decay": 0.001},
            {"params": codebook_delta_params, "lr": delta_lr, "weight_decay": codebook_wd},
        ],
        betas=(0.9, 0.95),
        eps=1e-10,
        fused=True,
    )


def main() -> None:
    with contextlib.ExitStack() as at_end:
        train(at_end)


def train(at_end: contextlib.ExitStack) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--harvest-glob", default="/data/harvest/out_*.jsonl")
    ap.add_argument("--output-dir", default="/data/checkpoints/Qwen4-35B-A3B-Tether-v3")
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--anchors-per-seq", type=int, default=40)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=5.0e-4)
    ap.add_argument("--trunk-lr-scale", type=float, default=0.08, help="LR multiplier on warm-started v2 trunk")
    ap.add_argument("--freeze-trunk-steps", type=int, default=500, help="Freeze warm-started v2 trunk for first N steps")
    ap.add_argument("--gpu-mem-util", type=float, default=0.62)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--val-size", type=int, default=360, help="Rows to hold out for validation, limited to 5%% of the corpus or 24 rows, whichever is more (0: none). Whole conversations are held out, so there can be some more, and fewer when the start weights were trained on the rest")
    ap.add_argument("--cpu-offload-gb", type=float, default=0.0, help="vLLM teacher weights kept in host RAM (GiB), for GPUs that cannot hold the FP8 teacher")
    ap.add_argument("--resume-from", default="")
    ap.add_argument("--warm-start-v2", default="", help="Path to v2 checkpoint dir to warm-start v3 trunk from")
    ap.add_argument("--tether-v3", action="store_true", help="Train Zero-KV Tether v3 (GDN State Readout + Dynamic Conv + Fused Trilinear Selector)")
    ap.add_argument("--tether-v4", action="store_true", help="Train Unified Zero-KV Tether v4 (Target PLE 3-gram + Sink+Local QSA + d_draft=2048 split-SwiGLU + Top-64 PLE Feedback / Selector + DAgger)")
    ap.add_argument("--v4-gdn", action="store_true", help="Enable Zero-KV TargetGdnStateReadout (10,18,26,34,38) + strided QSA (11,19,27,35,39) on Tether v4")
    ap.add_argument("--v4-selector", action="store_true", help="Enable Fused Rank-256 TrilinearCandidateSelector on Tether v4")
    ap.add_argument("--kv-window-size", type=int, default=0, help="Override kv_window_size (e.g. 512)")
    ap.add_argument("--kv-sink-tokens", type=int, default=-1, help="Override kv_sink_tokens (e.g. 8)")
    ap.add_argument("--num-draft-layers", type=int, default=5, help="Number of draft layers for Tether v4")
    ap.add_argument("--dagger-start-frac", type=float, default=0.35, help="Fraction of training steps after which Stage-2 DAgger rollout ramps up")
    ap.add_argument("--dagger-max-prob", type=float, default=0.50, help="Peak probability of on-policy DAgger self-rollout in Stage 2")
    ap.add_argument("--ple-dropout", type=float, default=0.30, help="Per-anchor PLE dropout rate for zero-fault CPU/SSD-offload compatibility")
    ap.add_argument("--feedback-from-slot0", action="store_true", help="Run TokenFeedbackCell starting at slot 0 (bonus_emb)")
    ap.add_argument("--slot0-weight-boost", type=float, default=1.8)
    ap.add_argument("--ablation-v1", action="store_true", help="Run v1 1-stream baseline config for controlled ablation")
    ap.add_argument("--cache-dir", default="/data/tmp", help="Directory for tokenized pickle cache")
    ap.add_argument("--pre-head-norm-lr-scale", type=float, default=4.0, help="LR multiplier on pre_head_norm")
    ap.add_argument("--selector-lr-scale", type=float, default=1.5, help="LR multiplier on selector hidden_projection")
    ap.add_argument("--codebook-lr-scale", type=float, default=3.5, help="LR multiplier on folded sparse codebooks (wd=0)")
    ap.add_argument("--prose-upsample", type=float, default=0.0, help="Extra epoch fraction for prose/multilingual long sequences (anti-overfit balanced boost)")
    ap.add_argument("--deep-turn-upsample", type=float, default=0.0, help="Extra epoch fraction for >=3-turn / >=1024-tok multi-turn conversations across all domains")
    ap.add_argument("--long-ctx-upsample", type=float, default=0.0, help="Extra upsample multiplier for >=3800-token long-context rows")
    ap.add_argument("--max-batch-tokens", type=int, default=0, help="Dynamic padded token budget (bsz * max_l) per GPU step (e.g. 34816 for L=16384)")
    ap.add_argument("--grad-accum-steps", type=int, default=1, help="Number of micro-batches accumulated per optimizer step")
    ap.add_argument("--dp-host", default="127.0.0.1", help="Master IP/hostname for StatelessProcessGroup NCCL gradient sync")
    ap.add_argument("--dp-rank", type=int, default=0, help="Data-parallel worker rank (0..dp_world_size-1)")
    ap.add_argument("--dp-world-size", type=int, default=1, help="Number of data-parallel GPUs")
    ap.add_argument("--dp-port", type=int, default=29541, help="Localhost port for StatelessProcessGroup NCCL gradient sync")
    ap.add_argument("--compile-student", action="store_true", help="torch.compile static-shape student submodules (.forward) for Blackwell SM120 fusion")
    ap.add_argument("--record-split", type=int, metavar="ROWS", help=f"Repeat the first command of a run with this flag to write {SPLIT_FILE} into the checkpoints in its --output-dir that have none, or one with a gap. Nothing is trained. ROWS is the number of training rows in its log: 7640 for \"Tokenized valid=8000 (train=7640\"")
    args = ap.parse_args()
    recording = args.record_split is not None
    start_dir = args.resume_from or args.warm_start_v2
    if recording:
        args.dp_rank, args.dp_world_size, args.grad_accum_steps = 0, 1, 1
        out_dir = Path(args.output_dir)
        unfinished = unfinished_records(out_dir, ("best", "best_raw", "latest"))
        for d, run in of_another_run(out_dir, start_dir).items():
            if d in unfinished:
                del unfinished[d]
                rest = " and ".join(f"{x}/" for x in ("best", "best_raw", "latest") if x != d.name and (out_dir / x).is_dir())
                print(
                    f"[train] {d} is left out: {run} can have made it. To record it, move {rest} away and repeat the "
                    "command of that run",
                    flush=True,
                )
        if not unfinished:
            return

    is_master = args.dp_rank == 0

    if args.ablation_v1:
        cfg = Qwen4TetherConfig(**Qwen4TetherConfig.v1_compat_defaults())
    elif args.tether_v4:
        win_sz = args.kv_window_size if args.kv_window_size > 0 else (512 if args.v4_gdn else 128)
        sink_sz = args.kv_sink_tokens if args.kv_sink_tokens >= 0 else 8
        cfg = Qwen4TetherConfig.v4_defaults(
            num_draft_layers=args.num_draft_layers,
            use_gdn_state_readout=args.v4_gdn,
            use_trilinear_selector=args.v4_selector,
            kv_window_size=win_sz,
            kv_sink_tokens=sink_sz,
        )
        cfg.slot0_weight_boost = args.slot0_weight_boost
        cfg.ple_dropout = args.ple_dropout
    elif args.tether_v3:
        cfg = Qwen4TetherConfig.v3_defaults()
        cfg.slot0_weight_boost = args.slot0_weight_boost
    else:
        cfg = Qwen4TetherConfig(
            feedback_from_slot0=args.feedback_from_slot0,
            slot0_weight_boost=args.slot0_weight_boost,
        )

    split = args.dp_world_size * max(1, int(args.grad_accum_steps))
    count_weighted = bool(cfg.use_trilinear_selector or cfg.feedback_from_slot0)
    if split > 1 and not count_weighted:
        raise ValueError(
            "Tether with slot-1 token feedback (no --feedback-from-slot0, no selector) cannot split a step "
            f"over {split} micro-batches/ranks exactly: its base and shortlist losses divide by different "
            "weight sums on the same parameters. Use --feedback-from-slot0, the trilinear selector, or "
            "--grad-accum-steps 1 on one GPU."
        )

    if not recording:
        from vllm import LLM  # here, so that a run without vLLM stops before it reads the corpus

    dp_pg = None
    if args.dp_world_size > 1:
        from vllm.distributed.utils import StatelessProcessGroup

        # Before the corpus is read, because the ranks wait for rank 0 at the store of this group.
        dp_pg = StatelessProcessGroup.create(
            host=args.dp_host,
            port=args.dp_port,
            rank=args.dp_rank,
            world_size=args.dp_world_size,
        )

    snap_candidates = (
        glob.glob("/data/hf_cache/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/*")
        + glob.glob("/mnt/Data/cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/*")
    )
    model_path = snap_candidates[0] if (snap_candidates and args.model_path == "Qwen/Qwen4-35B-A3B-FP8") else args.model_path
    tok = AutoTokenizer.from_pretrained(model_path, subfolder="tokenizer-compat")

    raw_rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for fp in sorted(glob.glob(args.harvest_glob)):
        if training_blocked(Path(fp)):
            raise PermissionError(f"Training on {fp} refused: it belongs to a NEVER-TRAIN, held-out or sealed asset")
        with open(fp, encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                    seen = r["id"] in seen_ids
                except Exception:
                    continue
                if row_is_held_out(r):
                    raise PermissionError(f"Training on {fp} refused: it has a row marked as held out or never-train")
                if not seen:
                    seen_ids.add(r["id"])
                    raw_rows.append(r)

    if is_master:
        print(f"[train] Loaded {len(raw_rows)} unique harvested conversations from {args.harvest_glob}", flush=True)
    tok_cache_id = tok_cache_key(tok, raw_rows, args.max_seq_len)
    cache = Path(args.cache_dir) / f"tok_rows_{tok_cache_id}_n{len(raw_rows)}_L{args.max_seq_len}.pkl"
    if dp_pg is not None and not is_master:
        wait_for_rank_0(dp_pg.store, args.dp_rank, cache)
    try:
        # Rank 0 forks the tokenizer processes here, before CUDA is initialized.
        tokenized = tokenized_corpus(cache, raw_rows, model_path, args.max_seq_len, shared=dp_pg is not None)
    except Exception as exc:
        if dp_pg is not None and is_master:
            tell_ranks(dp_pg.store, args.dp_world_size, cache, f"{type(exc).__name__}: {exc}")
        raise
    if dp_pg is not None and is_master:
        tell_ranks(dp_pg.store, args.dp_world_size, cache)

    state = Path(args.resume_from) / TRAIN_STATE_FILE
    resume = bool(args.resume_from) and state.is_file()
    if resume and recording and made_before(state, unfinished):
        resume = False  # the state of a later run: this one began from the weights alone
    if resume:
        start, warm_started, on_target_basis = interrupted_run(Path(args.resume_from))
    else:
        start = RowSplit.of_checkpoint(start_dir, unfinished if recording else None) if start_dir else RowSplit()
    if recording:
        # The checkpoints with a record say how their run split its rows. One without any did it as all older runs did.
        run = next(filter(None, unfinished.values()), RowSplit(by_position=True, both_sides=True))
        start = replace(start, validation=run.validation, by_position=run.by_position, both_sides=run.both_sides)
        resume = True
    elif is_master and start.gap and not resume:
        print(
            f"[train] Warning: validation can have rows that the start weights were trained on, and scores are then too "
            f"high: {start.missing}",
            flush=True,
        )
    elif is_master and resume and start.by_position:
        print(
            f"[train] Keeping the validation rows of {args.resume_from}, which were chosen by position",
            flush=True,
        )
    train_rows, val_rows, split_record = split_corpus(
        tokenized, args.val_size, start, resume=resume, log=lambda m: print(m, flush=True) if is_master else None
    )
    if dp_pg is not None:
        splits = dp_pg.all_gather_obj((len(train_rows), split_record.validation.tolist()))
        if any(s != splits[0] for s in splits):
            with contextlib.suppress(RuntimeError):
                dp_pg.all_gather_obj("read")  # the store ends with rank 0, and another rank may still be reading
            raise RuntimeError(
                "the ranks hold out different rows: every rank needs the same options, and all files of the checkpoint "
                f"that the run starts from, {SPLIT_FILE} included"
            )
    train_data_4 = [x[:4] for x in train_rows]
    val_data = [x[:3] for x in val_rows]
    tot_train_toks = sum(len(x[0]) for x in train_data_4)
    tot_asst_toks = sum(sum(x[1]) for x in train_data_4)
    if is_master:
        dom_c: dict[str, int] = {}
        deep_c = 0
        long4k_c = 0
        for x in train_data_4:
            dom_c[x[2]] = dom_c.get(x[2], 0) + 1
            if x[3] >= 2 or len(x[0]) >= 900:
                deep_c += 1
            if len(x[0]) >= 3800:
                long4k_c += 1
        print(
            f"[train] Tokenized valid={len(tokenized)} (train={len(train_data_4)}, val={len(val_data)}, deep_or_multiturn={deep_c}, long_4k_plus={long4k_c}) "
            f"domains={dom_c} train_toks={tot_train_toks:,} assistant_toks={tot_asst_toks:,}",
            flush=True,
        )
        if not val_data:
            print("[train] No validation rows: latest/ gets the weights, and no step is saved as best/", flush=True)
    if recording:
        options = {"max_seq_len": args.max_seq_len, "val_size": args.val_size, "tok_cache_id": tok_cache_id}
        check_earlier_run(out_dir, unfinished, start, len(train_rows), args.record_split, val_rows, options)
        record_run(unfinished, split_record, {x[4] for x in train_rows})
        return

    if dp_pg is not None:
        loaded_all = show_life(dp_pg.store, args.dp_rank)
        at_end.callback(loaded_all.set)  # after an error too, when a thread of a library keeps the process alive
    if args.max_batch_tokens > 0:
        max_batched = max(16384, args.max_seq_len + 256, args.max_batch_tokens + 1024)
    else:
        max_batched = max(16384, args.batch_size * (args.max_seq_len + 16))
    total_vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    # Keep Qwen4's 20.5B PLE n-gram table offloaded to CPU (`cpu_offload=True`, vLLM default) so 0 B of GPU VRAM
    # is spent on n-gram storage — matching real user deployments!
    print(f"[train] Initializing in-process vLLM FP8 teacher (vram={total_vram_gib:.1f}GiB, ple_cpu_offload=True)...", flush=True)
    llm = LLM(
        model=model_path,
        trust_remote_code=True,
        language_model_only=True,
        safetensors_load_strategy="prefetch",
        kv_cache_dtype="bfloat16",
        gpu_memory_utilization=args.gpu_mem_util,
        max_model_len=max(4096, args.max_seq_len + 64),
        max_num_seqs=max(16, args.batch_size + 2),
        max_num_batched_tokens=max_batched,
        enable_prefix_caching=False,
        enforce_eager=True,
        disable_log_stats=True,
        cpu_offload_gb=args.cpu_offload_gb,
    )
    runner = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker.model_runner
    target_model = runner.get_model()

    capturer = TeacherFeatureCapture(
        target_model,
        cfg.target_kv_layer_ids,
        gdn_layer_ids=cfg.target_gdn_layer_ids if cfg.use_gdn_state_readout else (),
        hc_count=cfg.hc_count,
        max_batched_tokens=max_batched + 1024,
    )
    capturer.use_ple = bool(cfg.use_ple_ngram)
    capturer.ple_in_feedback = bool(cfg.ple_in_feedback)
    if cfg.use_ple_ngram:
        assert capturer.ple_emb is not None, "Target model missing GPU-resident layers[1].ple.ple_embedding!"
    # TETHER_STUDENT_DEVICE=cuda:1 trains the student on a second GPU so the teacher keeps the first.
    device = torch.device(os.environ.get("TETHER_STUDENT_DEVICE", "cuda:0"))
    # Custom (Triton) kernels launch on the current device: make it the student's; teacher calls
    # (llm.generate, the PLE table) switch back to the teacher's GPU themselves.
    torch.cuda.set_device(device)
    # Keep trainable master weights in FP32 (`export_inference_state_dict` exports BF16) while running
    # forward passes under `torch.amp.autocast("cuda", dtype=torch.bfloat16)` so AdamW never hits BF16 ULP walls!
    model = Qwen4TetherModel(cfg).to(device=device, dtype=torch.float32)
    n_params = sum(p.numel() for p in model.parameters())
    n_dense = sum(p.numel() for n, p in model.named_parameters() if "codebook" not in n)
    print(
        f"[train] Qwen4TetherModel v{cfg.tether_version}: total_params={n_params/1e6:.2f}M (dense={n_dense/1e6:.2f}M) "
        f"hc_count={cfg.hc_count} layers={cfg.num_draft_layers} d_draft={cfg.d_draft} inter={cfg.intermediate_size} "
        f"kv_layers={cfg.target_kv_layer_ids} win={cfg.kv_window_size} sink={cfg.kv_sink_tokens} "
        f"ple={cfg.use_ple_ngram} (drop={cfg.ple_dropout:.2f}) split_swiglu={cfg.split_swiglu_proj} fb_dim={cfg.feedback_dim} "
        f"gdn_layers={cfg.target_gdn_layer_ids if cfg.use_gdn_state_readout else ()} selector={cfg.use_trilinear_selector}",
        flush=True,
    )

    warm_started_v3 = False
    if args.resume_from:
        sd = load_file(str(Path(args.resume_from) / "model.safetensors"))
        loaded, skipped = model.warm_start_from_v2_state_dict(
            sd,
            embed_weight=_sdev(capturer.embed_weight, device),
            lm_head_weight=_sdev(capturer.lm_head_weight, device),
        )
        if not skipped and loaded == len(model.state_dict()):
            warm_started_v3 = (model.candidate_selector is not None) or cfg.use_gdn_state_readout
            print(f"[train] Loaded all {loaded} tensors from {args.resume_from}/model.safetensors", flush=True)
        else:
            warm_started_v3 = (model.candidate_selector is not None) or cfg.use_gdn_state_readout
            print(
                f"[train] Warm-resumed {loaded} matching tensors in FP32 from {args.resume_from} "
                f"(new/skipped={len(skipped)}; bound_selector={model.candidate_selector is not None})",
                flush=True,
            )
        if resume:
            # The interrupted run goes on with its optimizer groups, with its frozen trunk if it had one, and with the
            # target basis of its selector, which the inference weights have folded into the codebooks.
            warm_started_v3 = warm_started
            if on_target_basis and model.candidate_selector is not None:
                model.candidate_selector.bind_target_basis(
                    _sdev(capturer.embed_weight, device), _sdev(capturer.lm_head_weight, device)
                )
    elif args.warm_start_v2:
        v2_sd = load_file(str(Path(args.warm_start_v2) / "model.safetensors"))
        loaded, skipped = model.warm_start_from_v2_state_dict(
            v2_sd,
            embed_weight=_sdev(capturer.embed_weight, device),
            lm_head_weight=_sdev(capturer.lm_head_weight, device),
        )
        warm_started_v3 = True
        print(
            f"[train] Warm-started v3 from {args.warm_start_v2}: loaded={loaded} tensors, "
            f"PCA-256 initialized codebooks from target embed/lm_head (skipped={len(skipped)} v2 feedback tensors)",
            flush=True,
        )
    elif model.candidate_selector is not None:
        model.candidate_selector.bind_target_basis(_sdev(capturer.embed_weight, device), _sdev(capturer.lm_head_weight, device))
        print("[train] Bound factorized PCA-256 target embed/lm_head basis to CandidateSelector", flush=True)

    dp_nccl = None
    if dp_pg is not None:
        from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

        meet(dp_pg.store, args.dp_rank, args.dp_world_size)
        loaded_all.set()
        dp_nccl = PyNcclCommunicator(dp_pg, device=device)
        with torch.no_grad():
            for p in model.parameters():
                if not p.data.is_contiguous():
                    p.data = p.data.contiguous()
                if args.dp_rank != 0:
                    p.data.zero_()
                dp_nccl.all_reduce(p.data, out_tensor=p.data)
        torch.cuda.synchronize(device)
        if is_master:
            print(
                f"[train-dp] Initialized {args.dp_world_size}-GPU PyNcclCommunicator on port {args.dp_port} & broadcast FP32 master weights!",
                flush=True,
            )

    if args.compile_student:
        for lyr in model.layers:
            for attr in ("gdn_attn", "attention_conv", "self_attn", "mlp", "mlp_conv"):
                subm = getattr(lyr, attr, None)
                if subm is not None:
                    subm.forward = torch.compile(subm.forward, dynamic=True)
        if is_master:
            print("[train] Enabled torch.compile(dynamic=True) on all 5 student layers (gdn_attn, convs, self_attn, mlp)!", flush=True)

    def build_epoch_curriculum(ep_idx: int) -> list[tuple[list[int], list[bool], str]]:
        ep_rng = random.Random(20261210 + ep_idx * 9973)
        base_rows = [(x[0], x[1], x[2]) for x in train_data_4]
        if args.prose_upsample > 0.0:
            prose_pool = [
                (x[0], x[1], x[2])
                for x in train_data_4
                if x[2] == "prose" and (x[3] >= 2 or sum(x[1]) >= 360)
            ]
            ml_pool = [
                (x[0], x[1], x[2])
                for x in train_data_4
                if x[2] == "multilingual" and (x[3] >= 2 or sum(x[1]) >= 280)
            ]
            if prose_pool:
                k_p = int(round(len(prose_pool) * args.prose_upsample))
                base_rows.extend(ep_rng.choices(prose_pool, k=k_p) if k_p > len(prose_pool) else ep_rng.sample(prose_pool, k_p))
            if ml_pool:
                k_m = int(round(len(ml_pool) * (args.prose_upsample * 0.75)))
                base_rows.extend(ep_rng.choices(ml_pool, k=k_m) if k_m > len(ml_pool) else ep_rng.sample(ml_pool, k_m))
        if args.deep_turn_upsample > 0.0:
            deep_pool = [
                (x[0], x[1], x[2])
                for x in train_data_4
                if x[3] >= 3 or len(x[0]) >= 1024
            ]
            if deep_pool:
                k_d = int(round(len(deep_pool) * args.deep_turn_upsample))
                base_rows.extend(ep_rng.choices(deep_pool, k=k_d) if k_d > len(deep_pool) else ep_rng.sample(deep_pool, k_d))
        if args.long_ctx_upsample > 0.0:
            long_pool = [
                (x[0], x[1], x[2])
                for x in train_data_4
                if len(x[0]) >= 3800
            ]
            if long_pool:
                k_l = int(round(len(long_pool) * args.long_ctx_upsample))
                base_rows.extend(ep_rng.choices(long_pool, k=k_l) if k_l > len(long_pool) else ep_rng.sample(long_pool, k_l))
        return base_rows

    grad_accum = max(1, int(args.grad_accum_steps))
    step_span = args.dp_world_size * grad_accum

    def epoch_plan(ep_idx: int) -> list[list[tuple[list[int], list[bool], str]]]:
        return plan_epoch_batches(
            build_epoch_curriculum(ep_idx),
            ep_idx,
            batch_size=args.batch_size,
            max_batch_tokens=args.max_batch_tokens,
            dp_world_size=args.dp_world_size,
            grad_accum=grad_accum,
        )

    # The schedule length is the number of optimizer steps the loop really takes over all epochs.
    epoch_plans = [epoch_plan(ep) for ep in range(args.epochs)]
    total_steps = tether_total_steps(epoch_plans, step_span, args.max_steps)
    warmup_steps = min(250, max(20, total_steps // 15))

    optimizer = build_optimizer(
        model,
        args.lr,
        warm_started_v3=warm_started_v3 or args.tether_v3,
        trunk_lr_scale=args.trunk_lr_scale,
        pre_head_norm_lr_scale=args.pre_head_norm_lr_scale,
        selector_lr_scale=args.selector_lr_scale,
        codebook_lr_scale=args.codebook_lr_scale,
    )
    trunk_frozen = False
    if warm_started_v3 and args.freeze_trunk_steps > 0:
        set_trunk_trainable(model, False)
        trunk_frozen = True
        print(f"[train] Froze warm-started v2 trunk for initial {args.freeze_trunk_steps} adapter-alignment steps", flush=True)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    out_dir = Path(args.output_dir)
    best_exp_tok = 0.0
    best_raw_exp_tok = 0.0
    base_dom_exp: dict[str, float] = {}
    base_long_exp: float | None = None
    base_overall_exp: float | None = None
    global_step = 0
    start_epoch, start_batch = 0, 0
    resume_sig = tether_resume_signature(args, grad_accum=grad_accum, total_steps=total_steps, tok_cache_id=tok_cache_id)
    resumed: dict[str, Any] | None = None
    if args.resume_from:
        resumed = load_tether_train_state(Path(args.resume_from), model, optimizer, scheduler, signature=resume_sig)
        if resumed is None:
            print(
                f"[train] {args.resume_from} has no {TRAIN_STATE_FILE}: continuing from its bf16 inference weights only "
                "(fresh AdamW, step 0, epoch 0 data order)",
                flush=True,
            )
        else:
            global_step = int(resumed["global_step"])
            start_epoch, start_batch = int(resumed["epoch"]), int(resumed["next_batch"])
            ex = resumed["extra"]
            best_exp_tok = float(ex.get("best_exp_tok", best_exp_tok))
            best_raw_exp_tok = float(ex.get("best_raw_exp_tok", best_raw_exp_tok))
            base_dom_exp = dict(ex.get("base_dom_exp", {}))
            base_long_exp = ex.get("base_long_exp")
            base_overall_exp = ex.get("base_overall_exp")
            print(
                f"[train] Resumed exact training state from {args.resume_from}: step {global_step}, "
                f"epoch {start_epoch + 1}, micro-batch {start_batch}, FP32 weights + AdamW moments + LR schedule",
                flush=True,
            )
    t_run0 = time.perf_counter()

    # Run step-0 baseline validation when warm-starting so we see exact delta from step 0 -> step N!
    if warm_started_v3 and resumed is None and args.max_steps != 5:
        if is_master:
            val0 = evaluate_validation(
                model,
                llm,
                capturer,
                val_data,
                batch_size=args.batch_size,
                max_batch_tokens=args.max_batch_tokens,
                num_anchors=32,
                cfg=cfg,
                device=device,
            )
            print(f"[VAL step 0 (warm-start baseline)] {json.dumps(val0)}", flush=True)
            best_exp_tok = val0["overall_expected_tokens_per_cycle"]
            base_overall_exp = float(best_exp_tok)
            best_raw_exp_tok = best_exp_tok
            base_dom_exp = {
                d: float(v["expected_tokens_per_cycle"])
                for d, v in val0.get("by_domain", {}).items()
            }
            if "long_ctx_4k_plus" in val0:
                base_long_exp = float(val0["long_ctx_4k_plus"]["expected_tokens_per_cycle"])
            if val_data:
                save_tether_checkpoint(model, out_dir / "best", 0, val0, split=split_record)
        if dp_nccl is not None:
            sync_v = torch.tensor([best_exp_tok if is_master else 0.0], dtype=torch.float32, device=device)
            dp_nccl.all_reduce(sync_v, out_tensor=sync_v)
            best_exp_tok = float(sync_v.item())

    grad_bucket_bytes = 128 * 1024 * 1024

    def sync_gradients_dp() -> None:
        if dp_nccl is None:
            return
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads:
            return
        scale = 1.0 / float(args.dp_world_size)
        cur_bucket: list[torch.Tensor] = []
        cur_bytes = 0
        from torch._utils import _flatten_dense_tensors, _unflatten_dense_tensors

        for g in grads:
            g_bytes = g.numel() * g.element_size()
            if cur_bucket and (cur_bytes + g_bytes > grad_bucket_bytes):
                flat = _flatten_dense_tensors(cur_bucket)
                dp_nccl.all_reduce(flat, out_tensor=flat)
                flat.mul_(scale)
                for dst, src in zip(cur_bucket, _unflatten_dense_tensors(flat, cur_bucket)):
                    dst.copy_(src)
                cur_bucket = []
                cur_bytes = 0
            cur_bucket.append(g)
            cur_bytes += g_bytes
        if cur_bucket:
            flat = _flatten_dense_tensors(cur_bucket)
            dp_nccl.all_reduce(flat, out_tensor=flat)
            flat.mul_(scale)
            for dst, src in zip(cur_bucket, _unflatten_dense_tensors(flat, cur_bucket)):
                dst.copy_(src)

    for epoch in range(args.epochs):
        if epoch < start_epoch:
            continue
        all_batches = epoch_plans[epoch]
        rank_batches = all_batches[args.dp_rank :: args.dp_world_size]

        optimizer.zero_grad(set_to_none=True)
        micro_idx = 0
        t_step0 = time.perf_counter()
        accum_tokens = 0
        accum_trunk = 0.0
        accum_sel = 0.0

        for b_idx, batch_seqs in enumerate(rank_batches):
            if epoch == start_epoch and b_idx < start_batch:
                continue
            if global_step >= total_steps:
                break
            if trunk_frozen and global_step >= args.freeze_trunk_steps:
                set_trunk_trainable(model, True)
                trunk_frozen = False
                if is_master:
                    print(f"[train] Unfroze v2 trunk at step {global_step} (gentle trunk_lr={args.lr * args.trunk_lr_scale:.1e})", flush=True)
            if micro_idx == 0:
                t_step0 = time.perf_counter()
                accum_tokens = 0
                accum_trunk = 0.0
                accum_sel = 0.0
                # RNG streams are functions of (step, rank, batch index) so --resume-from replays them exactly.
                torch.manual_seed(20261213 + global_step * 7919 + args.dp_rank * 104729)
            step_rng = random.Random(20261212 + epoch * 104729 + args.dp_rank * 131 + b_idx * 1000003)
            eff_anchors = min(
                192,
                max(
                    args.anchors_per_seq,
                    (args.anchors_per_seq * args.batch_size) // max(1, len(batch_seqs)),
                ),
            )
            b = extract_batch_training_tensors(
                llm,
                capturer,
                batch_seqs,
                num_anchors=eff_anchors,
                block_size=cfg.default_block_size,
                teacher_top_k=cfg.teacher_top_k,
                rng=step_rng,
                device=device,
            )
            b = _to_dev(b, device)
            accum_tokens += b["total_tokens"]

            bmask = model.build_window_bool_mask(
                b["anchors"], b["max_l"], block_size=cfg.default_block_size, ctx_valid_mask=b["ctx_valid"]
            )
            dagger_prob = 0.0
            if args.tether_v4 and args.dagger_max_prob > 0.0 and total_steps > 0:
                prog_frac = float(global_step) / float(total_steps)
                if prog_frac >= args.dagger_start_frac:
                    ramp = (prog_frac - args.dagger_start_frac) / max(1e-6, 1.0 - args.dagger_start_frac)
                    dagger_prob = args.dagger_max_prob * min(1.0, max(0.0, ramp))
            shared_dagger_r = (((global_step * grad_accum + micro_idx) * 2654435761) & 0xFFFFFFFF) / float(0x100000000)
            run_dagger = (dagger_prob > 0.0) and (shared_dagger_r < dagger_prob)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                base_h, deltas, u_slots = model.forward_training(
                    b["bonus_emb"],
                    b["anchor_hidden"],
                    b["kv_padded"],
                    b["anchors"],
                    b["prefix_emb"],
                    bonus_ple_emb=b["bonus_ple_emb"],
                    prefix_ple_embs=b["prefix_ple_embs"],
                    use_dagger=run_dagger,
                    bonus_ids=b["bonus_ids"],
                    prev2_ids=b["prev2_ids"],
                    prev1_ids=b["prev1_ids"],
                    embed_weight=_sdev(capturer.embed_weight, device),
                    lm_head_weight=_sdev(capturer.lm_head_weight, device),
                    ple_lookup_fn=_sple(capturer, device),
                    gdn_states=b["gdn_states"],
                    block_size=cfg.default_block_size,
                    bool_attn_mask=bmask,
                )
            loss, metrics = compute_dpace_tether_loss(
                base_h,
                deltas,
                b["teacher_mixed_h"],
                b["target_top_ids"],
                b["target_top_lp"],
                _sdev(capturer.lm_head_weight, device),
                b["valid_mask"],
                u_slots=u_slots,
                bonus_ids=b["bonus_ids"],
                teacher_prefix_ids=b["prefix_ids"],
                candidate_selector=model.candidate_selector,
                shortlist_k=cfg.shortlist_k,
                base_loss_share=cfg.base_loss_share,
                survival_floor=cfg.dpace_survival_floor,
                feedback_from_slot0=cfg.feedback_from_slot0,
                slot0_weight_boost=cfg.slot0_weight_boost,
                inject_missing_gt=True,
                count_weighted=count_weighted,
            )
            # Weight-sum accumulation: backprop each term's unnormalised sum, divide by the window's
            # global weight sums after, so the step equals one big batch's weighted mean. Slot-1 feedback
            # runs one micro-batch per step (checked at startup) and backprops its mean as is.
            accum_trunk += metrics["trunk_count"] if count_weighted else 1.0
            accum_sel += metrics.get("selector_count", 0.0)
            loss.backward()
            micro_idx += 1
            if micro_idx < grad_accum:
                continue
            micro_idx = 0

            global_trunk, global_sel = accum_trunk, accum_sel
            if dp_nccl is not None:
                cnt = torch.tensor([accum_trunk, accum_sel], dtype=torch.float32, device=device)
                dp_nccl.all_reduce(cnt, out_tensor=cnt)
                global_trunk, global_sel = float(cnt[0].item()), float(cnt[1].item())
            if not finish_tether_accumulation(model, global_trunk, global_sel, args.dp_world_size):
                optimizer.zero_grad(set_to_none=True)
                if is_master:
                    print(f"[train] step {global_step + 1}: no valid slots in the accumulation window, update skipped", flush=True)
            sync_gradients_dp()
            # One global-norm clip over every trainable parameter, after accumulation and the DP all-reduce.
            grad_norm = clip_tether_grad_norm(model, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            global_step += 1
            dt = time.perf_counter() - t_step0

            if is_master and (global_step <= 5 or global_step % 25 == 0 or global_step == total_steps):
                mem_gib = torch.cuda.max_memory_allocated() / (1024**3)
                tok_s = (accum_tokens * args.dp_world_size) / max(dt, 1e-6)
                lr_now = scheduler.get_last_lr()[0]
                print(
                    f"[step {global_step:4d}/{total_steps}] ep={epoch+1} dp={args.dp_world_size} dt={dt:.3f}s agg_tok/s={tok_s:,.0f} "
                    f"loss={metrics['loss']:.4f} (base={metrics['base_kl']:.4f} hl1={metrics.get('hidden_l1', 0.0):.3f} cond={metrics['cond_kl']:.4f} recK={metrics['recall64']:.3f}) "
                    f"s0={metrics['slot0_acc']:.3f} s1={metrics['slot1_acc']:.3f} (base_s1={metrics['base_slot1_acc']:.3f}) "
                    f"s2={metrics['slot2_acc']:.3f} s3={metrics['slot3_acc']:.3f} exp_tok={metrics['expected_tokens_per_cycle']:.3f} "
                    f"gnorm={grad_norm:.3f} pnorm_rms={float((1.0 + model.pre_head_norm.weight.detach().float()).pow(2).mean().sqrt().item()):.3f} lr={lr_now:.2e} mem={mem_gib:.1f}GiB",
                    flush=True,
                )

            if args.eval_every > 0 and (global_step % args.eval_every == 0 or global_step == total_steps) and args.max_steps != 5:
                if is_master:
                    val_sum = evaluate_validation(
                        model,
                        llm,
                        capturer,
                        val_data,
                        batch_size=args.batch_size,
                        max_batch_tokens=args.max_batch_tokens,
                        num_anchors=32,
                        cfg=cfg,
                        device=device,
                    )
                    print(f"[VAL step {global_step}] {json.dumps(val_sum)}", flush=True)
                    if val_sum["overall_expected_tokens_per_cycle"] >= best_raw_exp_tok:
                        best_raw_exp_tok = val_sum["overall_expected_tokens_per_cycle"]
                        save_tether_checkpoint(model, out_dir / "best_raw", global_step, val_sum, split=split_record)
                    dom_deltas: dict[str, float] = {}
                    regressed_doms: list[str] = []
                    for d_name, d_info in val_sum.get("by_domain", {}).items():
                        cur_d = float(d_info["expected_tokens_per_cycle"])
                        if d_name in base_dom_exp:
                            delt = round(cur_d - base_dom_exp[d_name], 4)
                            dom_deltas[d_name] = delt
                            tol = -0.020 if int(d_info.get("count", 100)) < 75 else -0.012
                            if delt < tol:
                                regressed_doms.append(f"{d_name}({delt:+.3f})")
                    if base_long_exp is not None and "long_ctx_4k_plus" in val_sum:
                        cur_l = float(val_sum["long_ctx_4k_plus"]["expected_tokens_per_cycle"])
                        delt_l = round(cur_l - base_long_exp, 4)
                        dom_deltas["long_ctx_4k_plus"] = delt_l
                        if delt_l < -0.020:
                            regressed_doms.append(f"long_ctx_4k_plus({delt_l:+.3f})")
                    if dom_deltas:
                        ov_delt = round(
                            val_sum["overall_expected_tokens_per_cycle"]
                            - (base_overall_exp if base_overall_exp is not None else 0.0),
                            4,
                        )
                        print(
                            f"[VAL-DELTA step {global_step}] overall={ov_delt:+.3f} per_domain={json.dumps(dom_deltas)} "
                            f"non_regression={'PASS' if not regressed_doms else 'HOLD:' + ','.join(regressed_doms)}",
                            flush=True,
                        )
                    if val_sum["overall_expected_tokens_per_cycle"] >= best_exp_tok and not regressed_doms:
                        best_exp_tok = val_sum["overall_expected_tokens_per_cycle"]
                        save_tether_checkpoint(model, out_dir / "best", global_step, val_sum, split=split_record)
                        print(f"[VAL-BEST step {global_step}] Promoted non-regressing best ({best_exp_tok:.3f}) -> {out_dir / 'best'}", flush=True)
                    save_tether_checkpoint(
                        model,
                        out_dir / "latest",
                        global_step,
                        val_sum if val_data else None,
                        train_state=build_tether_train_state(
                            model,
                            optimizer,
                            scheduler,
                            global_step=global_step,
                            epoch=epoch,
                            next_batch=b_idx + 1,
                            signature=resume_sig,
                            extra={
                                "best_exp_tok": best_exp_tok,
                                "best_raw_exp_tok": best_raw_exp_tok,
                                "base_dom_exp": base_dom_exp,
                                "base_long_exp": base_long_exp,
                                "base_overall_exp": base_overall_exp,
                                "row_split": split_record.to_bytes(),
                            },
                        ),
                        split=split_record,
                    )
                if dp_nccl is not None:
                    sync_v = torch.tensor([best_exp_tok if is_master else 0.0], dtype=torch.float32, device=device)
                    dp_nccl.all_reduce(sync_v, out_tensor=sync_v)
                    best_exp_tok = float(sync_v.item())

        if global_step >= total_steps:
            break

    if is_master:
        best = f"best val expected_tokens_per_cycle={best_exp_tok:.3f}" if val_data else "no validation rows"
        print(f"[train] DONE {global_step} steps in {time.perf_counter()-t_run0:.1f}s ({best}) -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
