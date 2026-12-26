"""Turnkey JSONL chat dataset tokenization, multi-slice ValDelta builders, On-Policy Replay, and Offline Top-K Shard capture."""

from __future__ import annotations

import gc
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from myron.backends.torch_cuda.samplers import LengthMatchedGroupSampler
from myron.contracts.shard_format import (
    load_topk_shard,
    pack_topk_logits,
    save_topk_shard,
    unpack_topk_logits,
)
from myron.hf import discover_hf_trunk_and_head, extract_model_logit_softcap
from myron.recipes.distill_offline import OfflineTopKBatch
from myron.recipes.sft_pref import PreferenceBatch, SftBatch


@dataclass(frozen=True)
class EncodedChatExample:
    row_id: str
    input_ids: list[int]
    labels: list[int]
    slice_name: str = "default"
    is_replay: bool = False
    active_tokens: int = 0
    was_truncated: bool = False


@dataclass(frozen=True)
class TopKCaptureReceipt:
    shard_dir: Path
    num_batches: int
    num_examples: int
    top_k: int
    vocab_size: int
    total_shard_bytes: int
    compression_ratio_vs_fp16: float
    elapsed_seconds: float


def load_jsonl_rows(path_or_rows: str | Path | Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Read JSONL file or copy in-memory sequence of dict rows."""
    if isinstance(path_or_rows, (str, Path)):
        p = Path(path_or_rows)
        rows: list[dict[str, Any]] = []
        for line_no, line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            if not isinstance(obj, Mapping):
                raise ValueError(f"{p}:{line_no}: expected JSON object")
            rows.append(dict(obj))
        return rows
    return [dict(r) for r in path_or_rows]


def _uses_structured_reasoning_template(tokenizer: Any) -> bool:
    """Return True when tokenizer chat_template renders separate `reasoning_content` blocks (e.g. Inkling-2 `<|content_thinking|>`)."""
    tmpl = str(getattr(tokenizer, "chat_template", "") or "")
    return "reasoning_content" in tmpl and ("<|content_thinking|>" in tmpl or "<|thinking|>" in tmpl)


def _split_think_tags_if_needed(msg: Mapping[str, Any], structured_reasoning: bool) -> dict[str, str]:
    out: dict[str, str] = {"role": str(msg["role"]), "content": str(msg.get("content", ""))}
    explicit_rc = (
        str(msg["reasoning_content"])
        if ("reasoning_content" in msg and msg["reasoning_content"] is not None)
        else None
    )
    if structured_reasoning and out["role"] == "assistant":
        txt = out["content"]
        if "<think>" in txt and "</think>" in txt:
            after_open = txt.split("<think>", 1)[1]
            think_body, post_body = after_open.split("</think>", 1)
            out["reasoning_content"] = explicit_rc if explicit_rc else think_body.strip()
            out["content"] = post_body.lstrip("\n")
            return out
    if explicit_rc is not None and (explicit_rc or structured_reasoning):
        out["reasoning_content"] = explicit_rc
    return out


def normalize_chat_messages(
    row: Mapping[str, Any],
    default_system: str = "",
) -> list[dict[str, str]]:
    """Normalize OpenAI `messages`, `(prompt, response)`, or Alpaca `(instruction, input, output)` into chat messages."""
    if "messages" in row and isinstance(row["messages"], Sequence):
        msgs: list[dict[str, str]] = []
        for m in row["messages"]:
            item = {"role": str(m["role"]), "content": str(m.get("content", ""))}
            if "reasoning_content" in m and m["reasoning_content"] is not None:
                item["reasoning_content"] = str(m["reasoning_content"])
            msgs.append(item)
        if default_system and (not msgs or msgs[0]["role"] != "system"):
            msgs.insert(0, {"role": "system", "content": default_system})
        return msgs

    sys_txt = str(row.get("system", default_system) or "")
    if "prompt" in row and "response" in row:
        usr_txt = str(row["prompt"])
        asst_txt = str(row["response"])
    elif "instruction" in row and "output" in row:
        inp = str(row.get("input", "") or "").strip()
        usr_txt = f"{row['instruction']}\n\n{inp}" if inp else str(row["instruction"])
        asst_txt = str(row["output"])
    else:
        raise ValueError(
            "Expected row with `messages`, `(prompt, response)`, or `(instruction, output)` fields."
        )

    msgs = []
    if sys_txt:
        msgs.append({"role": "system", "content": sys_txt})
    msgs.append({"role": "user", "content": usr_txt})
    asst_msg: dict[str, str] = {"role": "assistant", "content": asst_txt}
    if "reasoning_content" in row and row["reasoning_content"] is not None:
        asst_msg["reasoning_content"] = str(row["reasoning_content"])
    msgs.append(asst_msg)
    return msgs


def _fold_system_into_first_user(messages: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    msgs = [dict(m) for m in messages]
    if len(msgs) >= 2 and msgs[0]["role"] == "system" and msgs[1]["role"] == "user":
        sys_txt = msgs[0]["content"].strip()
        if sys_txt:
            return [{**msgs[1], "content": f"{sys_txt}\n\n{msgs[1]['content']}"}] + msgs[2:]
        return msgs[1:]
    return msgs


def _render_chat_text(
    tokenizer: Any,
    messages: Sequence[Mapping[str, str]],
    add_generation_prompt: bool,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        structured = _uses_structured_reasoning_template(tokenizer)
        msg_list = [_split_think_tags_if_needed(m, structured) for m in messages]
        has_sys = bool(msg_list and msg_list[0].get("role") == "system" and str(msg_list[0].get("content", "")).strip())
        tpl_kw = dict(chat_template_kwargs or {})
        try:
            rendered = str(
                tokenizer.apply_chat_template(
                    msg_list,
                    tokenize=False,
                    add_generation_prompt=add_generation_prompt,
                    **tpl_kw,
                )
            )
            if has_sys:
                sys_probe = str(msg_list[0]["content"]).strip()[:18]
                if sys_probe and sys_probe not in rendered:
                    # Template silently ignored `role == "system"` (e.g. Ministral/Mistral v3) -> fold into user turn
                    rendered = str(
                        tokenizer.apply_chat_template(
                            _fold_system_into_first_user(msg_list),
                            tokenize=False,
                            add_generation_prompt=add_generation_prompt,
                            **tpl_kw,
                        )
                    )
            return rendered
        except Exception:
            if has_sys:
                return str(
                    tokenizer.apply_chat_template(
                        _fold_system_into_first_user(msg_list),
                        tokenize=False,
                        add_generation_prompt=add_generation_prompt,
                        **tpl_kw,
                    )
                )
            raise
    # Fallback deterministic ChatML formatting for lightweight test tokenizers
    parts: list[str] = []
    for m in messages:
        parts.append(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant\n")
    return "".join(parts)


def _encode_raw_text(tokenizer: Any, text: str) -> list[int]:
    try:
        out = tokenizer(text, add_special_tokens=False)
        if isinstance(out, Mapping) and "input_ids" in out:
            return [int(x) for x in out["input_ids"]]
    except TypeError:
        pass
    if hasattr(tokenizer, "encode"):
        try:
            return [int(x) for x in tokenizer.encode(text, add_special_tokens=False)]
        except TypeError:
            return [int(x) for x in tokenizer.encode(text)]
    raise TypeError(f"Unsupported tokenizer type: {type(tokenizer).__name__}")


def _resolve_pad_and_think_end_id(tokenizer: Any) -> tuple[int, tuple[int, ...] | None]:
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        eos_cand = getattr(tokenizer, "eos_token_id", 0)
        pad_id = eos_cand[0] if isinstance(eos_cand, Sequence) and eos_cand else (eos_cand or 0)
    think_end_seq: tuple[int, ...] | None = None
    marker = (
        "<|message_model|><|content_text|>"
        if _uses_structured_reasoning_template(tokenizer)
        else "</think>"
    )
    try:
        cand = _encode_raw_text(tokenizer, marker)
        if 1 <= len(cand) <= 8:
            think_end_seq = tuple(int(x) for x in cand)
    except Exception:
        think_end_seq = None
    return int(pad_id), think_end_seq


def _find_last_think_end_pos(
    row_ids: Tensor,
    think_end: int | Sequence[int] | None,
) -> int | None:
    """Locate inclusive ending index of last `</think>` token or multi-token subword sequence (Gemma/Mistral/Llama/Qwen)."""
    if think_end is None:
        return None
    if isinstance(think_end, int):
        pos = (row_ids == think_end).nonzero(as_tuple=True)[0]
        return int(pos[-1].item()) if len(pos) > 0 else None
    seq = [int(x) for x in think_end]
    m = len(seq)
    if m == 0:
        return None
    if m == 1:
        pos = (row_ids == seq[0]).nonzero(as_tuple=True)[0]
        return int(pos[-1].item()) if len(pos) > 0 else None
    vals = row_ids.tolist()
    for start in range(len(vals) - m, -1, -1):
        if vals[start : start + m] == seq:
            return start + m - 1
    return None


def tokenize_chat_dataset(
    tokenizer: Any,
    rows_or_path: str | Path | Sequence[Mapping[str, Any]],
    *,
    max_length: int = 2048,
    default_system: str = "",
    preserve_think_end: bool = True,
    eval_cot_stub: bool = False,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> list[EncodedChatExample]:
    """Tokenize single- or multi-turn chat rows with exact assistant-only `-100` masking and `</think>` / `<|content_thinking|>`-safe truncation.

    When `eval_cot_stub=True` (or `row.get('eval_cot_stub')`), answer-only reference responses without reasoning
    are conditioned on a masked empty reasoning prefix (`<think>\\n</think>\\n` or `<|content_thinking|>\\n<|end_message|><|message_model|><|content_text|>`)
    so teacher-forced validation NLL scores $P(\\text{payload} \\mid \\text{prompt}, \\text{end\\_think})$.
    """
    raw_rows = load_jsonl_rows(rows_or_path)
    encoded_out: list[EncodedChatExample] = []
    structured_tmpl = _uses_structured_reasoning_template(tokenizer)

    for idx, row in enumerate(raw_rows):
        msgs = [_split_think_tags_if_needed(m, structured_tmpl) for m in normalize_chat_messages(row, default_system=default_system)]
        if not any(m["role"] == "assistant" for m in msgs):
            continue

        row_tpl_kw: dict[str, Any] = dict(chat_template_kwargs or {})
        if isinstance(row.get("chat_template_kwargs"), Mapping):
            row_tpl_kw.update(dict(row["chat_template_kwargs"]))
        if "reasoning_effort" in row and "reasoning_effort" not in row_tpl_kw:
            row_tpl_kw["reasoning_effort"] = row["reasoning_effort"]

        use_stub = False
        structured_stub = False
        cot_stub_str = "<think>\n</think>\n"
        if (eval_cot_stub or bool(row.get("eval_cot_stub", False))) and msgs[-1]["role"] == "assistant":
            last_m = msgs[-1]
            if structured_tmpl:
                eff = str(row_tpl_kw.get("reasoning_effort", "")).strip().lower()
                if not last_m.get("reasoning_content") and eff not in ("none", "0", "0.0"):
                    msgs = list(msgs[:-1]) + [{**last_m, "reasoning_content": "\n"}]
                    use_stub = True
                    structured_stub = True
            elif "</think>" not in last_m["content"]:
                prior_txt = " ".join(m["content"] for m in msgs[:-1])
                if "</think>" in prior_txt or "<think>" in prior_txt:
                    msgs = list(msgs[:-1]) + [{"role": "assistant", "content": cot_stub_str + last_m["content"]}]
                    use_stub = True

        # Smart reasoning-preserving trim on final assistant message if sequence exceeds `max_length`
        full_txt = _render_chat_text(tokenizer, msgs, add_generation_prompt=False, chat_template_kwargs=row_tpl_kw)
        raw_full_ids = _encode_raw_text(tokenizer, full_txt)
        was_trunc = len(raw_full_ids) > max_length

        if was_trunc and preserve_think_end and msgs[-1]["role"] == "assistant":
            last_m = msgs[-1]
            if structured_tmpl and last_m.get("reasoning_content"):
                rc_part = last_m["reasoning_content"]
                empty_rc_msgs = list(msgs[:-1]) + [{**last_m, "reasoning_content": "\n"}]
                overhead_toks = len(
                    _encode_raw_text(
                        tokenizer,
                        _render_chat_text(
                            tokenizer, empty_rc_msgs, add_generation_prompt=False, chat_template_kwargs=row_tpl_kw
                        ),
                    )
                )
                avail_toks = max(1, max_length - overhead_toks)
                lo, hi = 0, len(rc_part)
                best_chars = 0
                while lo <= hi:
                    mid = (lo + hi) // 2
                    n_toks = len(_encode_raw_text(tokenizer, rc_part[:mid]))
                    if n_toks <= avail_toks:
                        best_chars = mid
                        lo = mid + 1
                    else:
                        hi = mid - 1
                trimmed_rc = (rc_part[:best_chars].rstrip() or "\n")
                msgs = list(msgs[:-1]) + [{**last_m, "reasoning_content": trimmed_rc}]
                full_txt = _render_chat_text(
                    tokenizer, msgs, add_generation_prompt=False, chat_template_kwargs=row_tpl_kw
                )
                raw_full_ids = _encode_raw_text(tokenizer, full_txt)
            elif "</think>" in last_m["content"]:
                think_part, post_part = last_m["content"].split("</think>", 1)
                suffix_str = "\n</think>" + post_part
                empty_think_msgs = list(msgs[:-1]) + [{"role": "assistant", "content": suffix_str}]
                overhead_toks = len(
                    _encode_raw_text(
                        tokenizer,
                        _render_chat_text(
                            tokenizer, empty_think_msgs, add_generation_prompt=False, chat_template_kwargs=row_tpl_kw
                        ),
                    )
                )
                avail_toks = max(1, max_length - overhead_toks)
                lo, hi = 0, len(think_part)
                best_chars = 0
                while lo <= hi:
                    mid = (lo + hi) // 2
                    n_toks = len(_encode_raw_text(tokenizer, think_part[:mid]))
                    if n_toks <= avail_toks:
                        best_chars = mid
                        lo = mid + 1
                    else:
                        hi = mid - 1
                trimmed_content = think_part[:best_chars].rstrip() + suffix_str
                msgs = list(msgs[:-1]) + [{"role": "assistant", "content": trimmed_content}]
                full_txt = _render_chat_text(
                    tokenizer, msgs, add_generation_prompt=False, chat_template_kwargs=row_tpl_kw
                )
                raw_full_ids = _encode_raw_text(tokenizer, full_txt)

        # Build exact multi-turn assistant mask via incremental prefix rendering
        labels = [-100] * len(raw_full_ids)
        for m_i, m in enumerate(msgs):
            if m["role"] != "assistant":
                continue
            start_txt = _render_chat_text(
                tokenizer, msgs[:m_i], add_generation_prompt=True, chat_template_kwargs=row_tpl_kw
            )
            end_txt = _render_chat_text(
                tokenizer, msgs[: m_i + 1], add_generation_prompt=False, chat_template_kwargs=row_tpl_kw
            )
            if use_stub and m_i == len(msgs) - 1:
                if structured_stub and "<|content_text|>" in end_txt:
                    ct_pos = end_txt.rfind("<|content_text|>") + len("<|content_text|>")
                    start_txt = end_txt[:ct_pos]
                else:
                    start_txt = start_txt + cot_stub_str
            s_idx = len(_encode_raw_text(tokenizer, start_txt))
            e_idx = min(len(raw_full_ids), len(_encode_raw_text(tokenizer, end_txt)))
            for pos in range(s_idx, e_idx):
                labels[pos] = raw_full_ids[pos]

        ids_clip = raw_full_ids[:max_length]
        lbl_clip = labels[:max_length]
        act = sum(1 for x in lbl_clip if x != -100)
        if act < 1 or len(ids_clip) < 2:
            continue

        row_id = str(row.get("id") or row.get("task_id") or f"row_{idx:05d}")
        s_name = str(row.get("slice") or "default")
        t_type = str(row.get("task_type") or "")
        is_rep = bool(row.get("is_replay", False)) or t_type.startswith("replay_") or s_name.startswith("replay")

        encoded_out.append(
            EncodedChatExample(
                row_id=row_id,
                input_ids=ids_clip,
                labels=lbl_clip,
                slice_name=s_name,
                is_replay=is_rep,
                active_tokens=act,
                was_truncated=was_trunc,
            )
        )
    return encoded_out


def _build_length_matched_order(
    lengths: Sequence[int],
    batch_size: int,
    world_size: int = 1,
    seed: int = 42,
) -> list[int]:
    """Build zero-straggler length-matched batch order preserving tail remainder without dropping examples."""
    n = len(lengths)
    if n == 0:
        return []
    group_span = max(1, world_size * batch_size)
    if n < group_span:
        return sorted(range(n), key=lambda i: lengths[i], reverse=True)
    sampler = LengthMatchedGroupSampler(
        lengths, world_size=max(1, world_size), per_rank_batch_size=batch_size, seed=seed
    )
    order = sampler.build_epoch_order(epoch=0)
    seen = set(order)
    if len(seen) < n:
        rem = [i for i in range(n) if i not in seen]
        rem.sort(key=lambda i: lengths[i], reverse=True)
        order.extend(rem)
    return order


def _collate_encoded_examples(
    examples: Sequence[EncodedChatExample],
    pad_id: int,
) -> tuple[Tensor, Tensor, Tensor]:
    max_l = max(len(ex.input_ids) for ex in examples)
    bsz = len(examples)
    ids = torch.full((bsz, max_l), pad_id, dtype=torch.long)
    att = torch.zeros((bsz, max_l), dtype=torch.long)
    lbl = torch.full((bsz, max_l), -100, dtype=torch.long)
    for i, ex in enumerate(examples):
        l_i = len(ex.input_ids)
        ids[i, :l_i] = torch.tensor(ex.input_ids, dtype=torch.long)
        att[i, :l_i] = 1
        lbl[i, :l_i] = torch.tensor(ex.labels, dtype=torch.long)
    return ids, att, lbl


def compute_payload_token_weights(
    input_ids: Tensor,
    labels: Tensor,
    think_end_id: int | Sequence[int] | None,
    payload_weight: float = 1.0,
    is_replay_flags: Sequence[bool] | None = None,
) -> Tensor | None:
    """Assign `payload_weight` to post-`</think>` target answer tokens while keeping `1.0` on `<think>` and replay rows."""
    if think_end_id is None or payload_weight == 1.0:
        return None
    weights = torch.where(labels != -100, 1.0, 0.0).to(dtype=torch.float32)
    for bi in range(input_ids.shape[0]):
        if is_replay_flags is not None and bool(is_replay_flags[bi]):
            continue
        p_end = _find_last_think_end_pos(input_ids[bi], think_end_id)
        if p_end is not None:
            weights[bi, p_end + 1 :] = torch.where(
                labels[bi, p_end + 1 :] != -100, float(payload_weight), 0.0
            )
    return weights


def compute_selective_token_alpha_kl(
    input_ids: Tensor,
    labels: Tensor,
    think_end_id: int | Sequence[int] | None,
    *,
    target_think_alpha: float = 0.05,
    target_payload_alpha: float = 0.25,
    replay_alpha: float = 0.45,
    is_replay_flags: Sequence[bool] | None = None,
) -> Tensor | None:
    """Build per-position `token_alpha_kl` tensor when selective hybrid frontier/proxy KD weights differ across regions."""
    if (
        abs(target_think_alpha - target_payload_alpha) < 1e-6
        and abs(target_think_alpha - replay_alpha) < 1e-6
    ):
        return None
    alphas = torch.full_like(labels, float(target_think_alpha), dtype=torch.float32)
    for bi in range(input_ids.shape[0]):
        is_rep = False if is_replay_flags is None else bool(is_replay_flags[bi])
        if is_rep:
            alphas[bi, :] = float(replay_alpha)
            continue
        p_end = _find_last_think_end_pos(input_ids[bi], think_end_id)
        if p_end is not None:
            alphas[bi, p_end + 1 :] = float(target_payload_alpha)
        elif think_end_id is None:
            alphas[bi, :] = float(target_payload_alpha)
    return alphas


def build_sft_batches(
    tokenizer: Any,
    rows_or_encoded: str | Path | Sequence[Mapping[str, Any]] | Sequence[EncodedChatExample],
    *,
    batch_size: int = 4,
    max_length: int = 2048,
    default_system: str = "",
    payload_weight: float = 1.0,
    world_size: int = 1,
    seed: int = 42,
    device: torch.device | str = "cpu",
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> list[SftBatch]:
    """Turn JSONL rows or `EncodedChatExample`s into length-matched `SftBatch` objects (CPU-resident by default for 0 MiB VRAM overhead)."""
    if (
        not isinstance(rows_or_encoded, (str, Path))
        and rows_or_encoded
        and isinstance(rows_or_encoded[0], EncodedChatExample)
    ):  # type: ignore[index]
        encoded = list(rows_or_encoded)  # type: ignore[arg-type]
    else:
        encoded = tokenize_chat_dataset(
            tokenizer,
            rows_or_encoded,  # type: ignore[arg-type]
            max_length=max_length,
            default_system=default_system,
            chat_template_kwargs=chat_template_kwargs,
        )

    pad_id, think_end_id = _resolve_pad_and_think_end_id(tokenizer)
    lengths = [len(ex.input_ids) for ex in encoded]
    order = _build_length_matched_order(lengths, batch_size=batch_size, world_size=world_size, seed=seed)

    batches: list[SftBatch] = []
    for b0 in range(0, len(order), batch_size):
        sub = [encoded[i] for i in order[b0 : b0 + batch_size]]
        ids, _att, lbl = _collate_encoded_examples(sub, pad_id=pad_id)
        rep_flags = [ex.is_replay for ex in sub]
        tok_w = compute_payload_token_weights(
            ids, lbl, think_end_id=think_end_id, payload_weight=payload_weight, is_replay_flags=rep_flags
        )
        batches.append(
            SftBatch(
                input_ids=ids.to(device),
                labels=lbl.to(device),
                token_weights=tok_w.to(device) if tok_w is not None else None,
            )
        )
    return batches


def build_eval_slices(
    tokenizer: Any,
    eval_rows_or_path: str | Path | Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 4,
    max_length: int = 2048,
    default_system: str = "",
    eval_cot_stub: bool = False,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> dict[str, list[SftBatch]]:
    """Group validation JSONL rows by `row['slice']` (defaulting to `'val'`) into per-slice `SftBatch` streams for `ValDeltaGate`."""
    encoded = tokenize_chat_dataset(
        tokenizer,
        eval_rows_or_path,
        max_length=max_length,
        default_system=default_system,
        eval_cot_stub=eval_cot_stub,
        chat_template_kwargs=chat_template_kwargs,
    )
    by_slice: dict[str, list[EncodedChatExample]] = {}
    for ex in encoded:
        s_key = ex.slice_name if ex.slice_name != "default" else "val"
        by_slice.setdefault(s_key, []).append(ex)

    return {
        s_key: build_sft_batches(tokenizer, exs, batch_size=batch_size, payload_weight=1.0, seed=7)
        for s_key, exs in sorted(by_slice.items())
    }


def build_preference_batches(
    tokenizer: Any,
    rows_or_path: str | Path | Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 2,
    max_length: int = 2048,
    default_system: str = "",
    device: torch.device | str = "cpu",
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> list[PreferenceBatch]:
    """Build `PreferenceBatch` streams from `(prompt, chosen, rejected)` or conversational `(chosen, rejected)` JSONL."""
    raw_rows = load_jsonl_rows(rows_or_path)
    pad_id, _ = _resolve_pad_and_think_end_id(tokenizer)

    chosen_rows: list[dict[str, Any]] = []
    rejected_rows: list[dict[str, Any]] = []
    for idx, r in enumerate(raw_rows):
        if isinstance(r.get("chosen"), Sequence) and not isinstance(r.get("chosen"), str):
            chosen_rows.append({"id": f"c_{idx}", "messages": r["chosen"]})
            rejected_rows.append({"id": f"r_{idx}", "messages": r["rejected"]})
        else:
            sys_p = str(r.get("system", default_system) or "")
            c_row: dict[str, Any] = {
                "id": f"c_{idx}",
                "system": sys_p,
                "prompt": str(r["prompt"]),
                "response": str(r["chosen"]),
            }
            rj_row: dict[str, Any] = {
                "id": f"r_{idx}",
                "system": sys_p,
                "prompt": str(r["prompt"]),
                "response": str(r["rejected"]),
            }
            if "chosen_reasoning_content" in r:
                c_row["reasoning_content"] = str(r["chosen_reasoning_content"])
            if "rejected_reasoning_content" in r:
                rj_row["reasoning_content"] = str(r["rejected_reasoning_content"])
            chosen_rows.append(c_row)
            rejected_rows.append(rj_row)

    ch_enc = {
        ex.row_id[2:]: ex
        for ex in tokenize_chat_dataset(
            tokenizer, chosen_rows, max_length=max_length, chat_template_kwargs=chat_template_kwargs
        )
    }
    rj_enc = {
        ex.row_id[2:]: ex
        for ex in tokenize_chat_dataset(
            tokenizer, rejected_rows, max_length=max_length, chat_template_kwargs=chat_template_kwargs
        )
    }
    common_keys = [k for k in ch_enc if k in rj_enc]

    out: list[PreferenceBatch] = []
    for b0 in range(0, len(common_keys), batch_size):
        keys = common_keys[b0 : b0 + batch_size]
        c_ids, _, c_lbl = _collate_encoded_examples([ch_enc[k] for k in keys], pad_id=pad_id)
        r_ids, _, r_lbl = _collate_encoded_examples([rj_enc[k] for k in keys], pad_id=pad_id)
        out.append(
            PreferenceBatch(
                chosen_ids=c_ids.to(device),
                chosen_labels=c_lbl.to(device),
                rejected_ids=r_ids.to(device),
                rejected_labels=r_lbl.to(device),
            )
        )
    return out


@torch.inference_mode()
def capture_topk_shards(
    teacher_or_id: str | Path | nn.Module,
    tokenizer: Any,
    rows_or_path: str | Path | Sequence[Mapping[str, Any]],
    shard_dir: str | Path,
    *,
    top_k: int = 128,
    batch_size: int = 4,
    max_length: int = 2048,
    default_system: str = "",
    world_size: int = 1,
    seed: int = 42,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str | None = None,
    device_map: str | None = None,
    tile_tokens: int = 512,
    logit_softcap: float | None = None,
    mark_ephemeral: bool = True,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    temperature: float = 1.0,
) -> TopKCaptureReceipt:
    """One-call offline Top-K bit-packed teacher shard builder (~580x-1016x smaller than fp16 logits, unloading teacher after capture).

    Stores `log_softmax(softcap(z) / temperature)` top-K per row; `temperature` must equal the KD
    temperature the shards will be trained at (it is recorded in the manifest and checked on load).
    Shard layout follows `myron.contracts.shard_format`: tokens = ids[:-1], target-aligned asst_mask.
    """
    if not float(temperature) > 0.0:
        raise ValueError(f"capture_topk_shards: temperature must be > 0, got {temperature}")
    from myron.contracts.data_governance import (
        EPHEMERAL_DISTILL_MARKER,
        assert_trainable_input,
        inspect_jsonl_thinking_and_metadata,
        sha256_file,
    )

    t0 = time.perf_counter()
    source_sha = ""
    thinking_profile: dict[str, Any] = {}
    if isinstance(rows_or_path, (str, Path)):
        src_p = Path(rows_or_path)
        assert_trainable_input(src_p)
        if src_p.is_file():
            source_sha = sha256_file(src_p)
            thinking_profile = inspect_jsonl_thinking_and_metadata([src_p]).thinking
    use_auto_map = device_map == "auto" or (
        device_map is None and device is None and torch.cuda.is_available() and torch.cuda.device_count() > 1
    )
    dev = torch.device(device) if device is not None else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    out_dir = Path(shard_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    encoded = tokenize_chat_dataset(
        tokenizer,
        rows_or_path,
        max_length=max_length,
        default_system=default_system,
        chat_template_kwargs=chat_template_kwargs,
    )
    if not encoded:
        raise ValueError("capture_topk_shards received 0 valid assistant examples")

    pad_id, _ = _resolve_pad_and_think_end_id(tokenizer)
    lengths = [len(ex.input_ids) for ex in encoded]
    order = _build_length_matched_order(lengths, batch_size=batch_size, world_size=world_size, seed=seed)

    owns_teacher = isinstance(teacher_or_id, (str, Path))
    if owns_teacher:
        from myron.hf import load_hf_causal_or_vlm_pretrained

        if use_auto_map:
            teacher = load_hf_causal_or_vlm_pretrained(
                str(teacher_or_id), dtype=dtype, attn_implementation="sdpa", device_map="auto"
            )
        else:
            teacher = load_hf_causal_or_vlm_pretrained(
                str(teacher_or_id), dtype=dtype, attn_implementation="sdpa"
            ).to(dev)
    else:
        teacher = teacher_or_id if use_auto_map else teacher_or_id.to(dev)
    teacher.eval()

    trunk, head_lin = discover_hf_trunk_and_head(teacher)
    eff_softcap = (
        logit_softcap
        if logit_softcap is not None
        else extract_model_logit_softcap(teacher)
    )
    in_dev = next(trunk.parameters()).device
    t_w = head_lin.weight
    head_dev = t_w.device
    vocab_sz = int(t_w.shape[0])
    eff_k = min(int(top_k), vocab_sz)

    total_shard_bytes = 0
    total_dense_fp16_bytes = 0
    batch_records: list[dict[str, Any]] = []

    for b_idx, b0 in enumerate(range(0, len(order), batch_size)):
        sub = [encoded[i] for i in order[b0 : b0 + batch_size]]
        ids, att, lbl = _collate_encoded_examples(sub, pad_id=pad_id)
        bsz, seq_len = ids.shape

        ids_dev = ids[:, :-1].to(in_dev)
        att_dev = att[:, :-1].to(in_dev)
        if trunk is teacher and callable(getattr(teacher, "backbone", None)):
            t_hid = teacher.backbone(ids_dev)  # type: ignore[operator]
        else:
            try:
                t_out = trunk(input_ids=ids_dev, attention_mask=att_dev, use_cache=False)
            except TypeError:
                t_out = trunk(ids_dev)
            t_hid = t_out.last_hidden_state if hasattr(t_out, "last_hidden_state") else t_out[0]

        flat_h = t_hid.reshape(-1, t_hid.shape[-1]).to(head_dev)
        id_chunks: list[np.ndarray] = []
        lp_chunks: list[np.ndarray] = []
        for c0 in range(0, flat_h.shape[0], tile_tokens):
            z_tile = F.linear(flat_h[c0 : c0 + tile_tokens].to(t_w.dtype), t_w).float()
            if eff_softcap is not None and float(eff_softcap) > 0.0:
                sc = float(eff_softcap)
                z_tile = torch.tanh(z_tile / sc) * sc
            if float(temperature) != 1.0:
                z_tile = z_tile / float(temperature)
            lp_tile = F.log_softmax(z_tile, dim=-1)
            top_lp, top_id = torch.topk(lp_tile, k=eff_k, dim=-1)
            id_chunks.append(top_id.cpu().numpy().astype(np.int32))
            lp_chunks.append(top_lp.cpu().numpy().astype(np.float32))

        all_ids = np.concatenate(id_chunks, axis=0)
        all_lp = np.concatenate(lp_chunks, axis=0)

        # Store full [B, L] input_ids & shift_labels mask cleanly alongside batch shape metadata
        flat_toks = ids[:, :-1].reshape(-1).numpy().astype(np.int32)
        flat_mask = (lbl[:, 1:].reshape(-1).numpy() != -100).astype(np.uint8)
        shard = pack_topk_logits(flat_toks, flat_mask, all_ids, all_lp)
        fname = f"batch_{b_idx:04d}.safetensors"
        s_path = out_dir / fname
        save_topk_shard(shard, s_path)

        # Save exact [B, L] input_ids & labels tensor sidecar so multi-row batches unpack losslessly
        m_name = f"batch_{b_idx:04d}_meta.npz"
        m_path = out_dir / m_name
        np.savez_compressed(
            m_path,
            input_ids=ids.numpy().astype(np.int32),
            labels=lbl.numpy().astype(np.int32),
            is_replay=np.asarray([ex.is_replay for ex in sub], dtype=np.bool_),
        )

        f_bytes = s_path.stat().st_size
        m_bytes = m_path.stat().st_size
        total_shard_bytes += f_bytes
        total_dense_fp16_bytes += int(flat_h.shape[0]) * vocab_sz * 2
        batch_records.append(
            {
                "batch_index": b_idx,
                "file": fname,
                "bytes": f_bytes,
                "sha256": sha256_file(s_path),
                "meta_file": m_name,
                "meta_bytes": m_bytes,
                "meta_sha256": sha256_file(m_path),
                "batch_size": bsz,
                "seq_len": seq_len,
                "is_replay": [bool(ex.is_replay) for ex in sub],
            }
        )

    teacher_label = str(teacher_or_id) if owns_teacher else str(getattr(getattr(teacher, "config", None), "_name_or_path", "") or teacher.__class__.__name__)
    if owns_teacher:
        del teacher, trunk, head_lin
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    comp_x = total_dense_fp16_bytes / max(1, total_shard_bytes)
    elapsed = round(time.perf_counter() - t0, 3)
    manifest = {
        "format": "myron_topk_shards_v1",
        "sha256_stamped": True,
        "teacher_model": teacher_label,
        "source_dataset_sha256": source_sha,
        "thinking": thinking_profile,
        "num_batches": len(batch_records),
        "num_examples": len(encoded),
        "top_k": eff_k,
        "vocab_size": vocab_sz,
        "logit_softcap": eff_softcap,
        "temperature": float(temperature),
        "total_shard_bytes": total_shard_bytes,
        "compression_ratio_vs_fp16": round(comp_x, 2),
        "elapsed_seconds": elapsed,
        "batches": batch_records,
    }
    (out_dir / "shard_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if mark_ephemeral and not (out_dir / EPHEMERAL_DISTILL_MARKER).exists():
        ephem_doc = {
            "marker": "EPHEMERAL-DISTILL",
            "id": out_dir.name,
            "kind": "datasets",
            "version": "v1",
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "teacher_model": teacher_label,
            "logit_softcap": eff_softcap,
            "source_dataset_sha256": source_sha,
            "auto_purge_after_use": True,
            "consumed_by_runs": [],
        }
        (out_dir / EPHEMERAL_DISTILL_MARKER).write_text(json.dumps(ephem_doc, indent=2) + "\n", encoding="utf-8")
    return TopKCaptureReceipt(
        shard_dir=out_dir,
        num_batches=len(batch_records),
        num_examples=len(encoded),
        top_k=eff_k,
        vocab_size=vocab_sz,
        total_shard_bytes=total_shard_bytes,
        compression_ratio_vs_fp16=round(comp_x, 2),
        elapsed_seconds=elapsed,
    )


def load_offline_topk_batches(
    shard_dir: str | Path,
    *,
    tokenizer: Any | None = None,
    payload_weight: float = 1.0,
    target_think_alpha: float = 0.5,
    target_payload_alpha: float = 0.5,
    replay_alpha: float = 0.5,
    device: torch.device | str = "cpu",
    verify_hashes: bool = True,
    expected_source_sha256: str | None = None,
    temperature: float | None = None,
) -> list[OfflineTopKBatch]:
    """Load `capture_topk_shards` output into CPU-streamed `OfflineTopKBatch` objects (0 GiB teacher VRAM).

    Each batch carries the manifest's capture `temperature` (1.0 for shards written before the field
    existed) as `teacher_temperature`; the recipe refuses a different KD temperature. Pass the
    training `temperature` here to fail at load time instead.
    """
    from myron.contracts.data_governance import assert_trainable_input
    from myron.recipes.distill_offline import check_teacher_temperature

    sdir = Path(shard_dir)
    manifest_p = sdir / "shard_manifest.json"
    if not manifest_p.exists():
        raise FileNotFoundError(f"Missing shard_manifest.json in {sdir}")
    assert_trainable_input(
        sdir,
        verify_hashes=verify_hashes,
        expected_source_sha256=expected_source_sha256,
    )
    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    top_k = int(manifest["top_k"])
    shard_temp = float(manifest.get("temperature", 1.0))
    if temperature is not None:
        check_teacher_temperature(temperature, shard_temp, f"load_offline_topk_batches({sdir})")
    _, think_end_id = _resolve_pad_and_think_end_id(tokenizer) if tokenizer is not None else (0, None)

    batches: list[OfflineTopKBatch] = []
    for rec in manifest["batches"]:
        sh = load_topk_shard(sdir / rec["file"])
        meta = np.load(sdir / rec["meta_file"])
        ids = torch.from_numpy(meta["input_ids"].astype(np.int64))
        lbl = torch.from_numpy(meta["labels"].astype(np.int64))
        rep_flags = [bool(x) for x in meta["is_replay"].tolist()]
        bsz, seq_len = ids.shape
        seq_m1 = seq_len - 1

        u_ids, u_lp, u_tail = unpack_topk_logits(sh)
        tok_w = compute_payload_token_weights(
            ids, lbl, think_end_id=think_end_id, payload_weight=payload_weight, is_replay_flags=rep_flags
        )
        tok_alpha = compute_selective_token_alpha_kl(
            ids,
            lbl,
            think_end_id=think_end_id,
            target_think_alpha=target_think_alpha,
            target_payload_alpha=target_payload_alpha,
            replay_alpha=replay_alpha,
            is_replay_flags=rep_flags,
        )
        batches.append(
            OfflineTopKBatch(
                input_ids=ids.to(device),
                labels=lbl.to(device),
                topk_ids=torch.from_numpy(u_ids).view(bsz, seq_m1, top_k).to(device),
                topk_logprobs=torch.from_numpy(u_lp).view(bsz, seq_m1, top_k).to(device),
                tail_prob=torch.from_numpy(u_tail).view(bsz, seq_m1).to(device),
                token_weights=tok_w.to(device) if tok_w is not None else None,
                token_alpha_kl=tok_alpha.to(device) if tok_alpha is not None else None,
                teacher_temperature=shard_temp,
            )
        )
    return batches


@torch.inference_mode()
def harvest_on_policy_replay(
    base_model_or_id: str | Path | nn.Module,
    tokenizer: Any,
    prompts_or_path: str | Path | Sequence[Mapping[str, Any]],
    *,
    verifier_fn: Callable[[str, Mapping[str, Any]], bool] | None = None,
    default_system: str = "",
    max_new_tokens: int = 1536,
    batch_size: int = 16,
    out_jsonl: str | Path | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str | None = None,
) -> list[dict[str, Any]]:
    """Harvest Base-Student on-policy replay completions to prevent CoT length collapse and catastrophic forgetting."""
    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_items = load_jsonl_rows(prompts_or_path)
    owns_model = isinstance(base_model_or_id, (str, Path))
    if owns_model:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(str(base_model_or_id), dtype=dtype).to(dev)
    else:
        model = base_model_or_id.to(dev)
    model.eval()

    orig_pad_side = getattr(tokenizer, "padding_side", "right")
    tokenizer.padding_side = "left"
    if getattr(tokenizer, "pad_token_id", None) is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    rendered: list[str] = []
    for item in raw_items:
        sys_p = str(item.get("system", default_system) or "")
        msgs = ([{"role": "system", "content": sys_p}] if sys_p else []) + [
            {"role": "user", "content": str(item["prompt"])}
        ]
        rendered.append(_render_chat_text(tokenizer, msgs, add_generation_prompt=True))

    out_rows: list[dict[str, Any]] = []
    try:
        for i0 in range(0, len(rendered), batch_size):
            sub_txt = rendered[i0 : i0 + batch_size]
            sub_items = raw_items[i0 : i0 + batch_size]
            enc = tokenizer(
                sub_txt, return_tensors="pt", padding=True, truncation=True, max_length=1536, add_special_tokens=False
            ).to(dev)
            in_l = enc["input_ids"].shape[1]
            gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None) or tokenizer.eos_token_id
            gen_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=gen_eos,
                use_cache=True,
            )
            decoded = tokenizer.batch_decode(gen_ids[:, in_l:], skip_special_tokens=True)
            for item, resp in zip(sub_items, decoded):
                if verifier_fn is None or verifier_fn(resp, item):
                    out_rows.append(
                        {
                            "id": str(item.get("id") or item.get("task_id") or f"replay_{len(out_rows)}"),
                            "system": str(item.get("system", default_system) or ""),
                            "prompt": str(item["prompt"]),
                            "response": resp,
                            "slice": str(item.get("slice", "replay")),
                            "is_replay": True,
                            "provenance": "on_policy_base_student",
                        }
                    )
    finally:
        tokenizer.padding_side = orig_pad_side
        if owns_model:
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if out_jsonl is not None:
        dest = Path(out_jsonl)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out_rows
