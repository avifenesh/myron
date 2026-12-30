"""Turnkey JSONL chat dataset tokenization, multi-slice ValDelta builders, On-Policy Replay, and Offline Top-K Shard capture."""

from __future__ import annotations

import gc
import json
import re
import time
import warnings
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


class EncodedChatDataset(list):
    """List of EncodedChatExample; `skipped_rows` holds (row_id, reason) for the rows left out of it."""

    skipped_rows: list[tuple[str, str]]

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self.skipped_rows = []


class EvalSlices(dict):
    """Slice name -> list of SftBatch; `skipped_rows` holds (row_id, reason) for the rows left out of every slice."""

    skipped_rows: list[tuple[str, str]]

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self.skipped_rows = []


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
        with p.open(encoding="utf-8") as stream:  # splitlines() would also cut a row at a U+2028 inside a string
            for line_no, line in enumerate(stream, start=1):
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


# Message keys the chat template needs besides role/content (tool-call turns and tool results).
_PASSTHROUGH_MSG_KEYS = ("tool_calls", "tool_call_id", "name")


def _msg_content(msg: Mapping[str, Any]) -> str:
    c = msg.get("content")
    return "" if c is None else str(c)


def _split_think_tags_if_needed(msg: Mapping[str, Any], structured_reasoning: bool) -> dict[str, Any]:
    out: dict[str, Any] = {"role": str(msg["role"]), "content": _msg_content(msg)}
    for key in _PASSTHROUGH_MSG_KEYS:
        if msg.get(key) is not None:
            out[key] = msg[key]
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
            item: dict[str, Any] = {"role": str(m["role"]), "content": _msg_content(m)}
            if "reasoning_content" in m and m["reasoning_content"] is not None:
                item["reasoning_content"] = str(m["reasoning_content"])
            for key in _PASSTHROUGH_MSG_KEYS:
                if m.get(key) is not None:
                    item[key] = m[key]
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


def _find_subseq(seq: Sequence[int], sub: Sequence[int], start: int = 0) -> int:
    m = len(sub)
    if m == 0:
        return -1
    first = sub[0]
    for i in range(max(0, start), len(seq) - m + 1):
        if seq[i] == first and list(seq[i : i + m]) == list(sub):
            return i
    return -1


@dataclass(frozen=True)
class _TurnMarkers:
    header_ids: tuple[int, ...]
    stub_ids: tuple[int, ...]
    end_ids: tuple[int, ...]
    header_txt: str = ""
    stub_txt: str = ""
    end_txt: str = ""


_EMPTY_THINK_RE = re.compile(r"\s*<think>\s*</think>\s*")


def _token_offsets(tokenizer: Any, text: str, ids: Sequence[int]) -> list[tuple[int, int]] | None:
    """Character offsets of `ids` in `text` when the tokenizer provides them for exactly these ids."""
    try:
        out = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if [int(x) for x in out["input_ids"]] == list(ids):
            return [(int(a), int(b)) for a, b in out["offset_mapping"]]
    except Exception:
        pass
    return None


def _skip_empty_think(tokenizer: Any, ids: Sequence[int], s: int, e: int) -> int | None:
    """Start of the turn after an empty think block (`<think>`, whitespace, `</think>`, whitespace) at `ids[s:]`.

    Matched on decoded text, so it works whatever whitespace the template rewrote the block to. Returns None
    when the tokenizer cannot decode, `s` when there is no empty think block.
    """
    if not hasattr(tokenizer, "decode"):
        return None
    best = 0
    for k in range(1, min(32, e - s) + 1):
        if _EMPTY_THINK_RE.fullmatch(tokenizer.decode(list(ids[s : s + k]), skip_special_tokens=False)):
            best = k
    return s + best


def _probe_turn_markers(
    tokenizer: Any, chat_template_kwargs: Mapping[str, Any] | None
) -> _TurnMarkers | None:
    """Derive the assistant header, the generation-prompt prefill and the turn-end text from probe renders.

    header: what render([u], gen=True) and render([u, a, u2]) share beyond render([u]).
    stub: the rest of the generation prompt (e.g. Qwen3's empty think block with enable_thinking=False).
    end: the text after the assistant content in render([u, a]).
    """
    u = {"role": "user", "content": "MYRONPROBEUSER"}
    a_txt = "MYRONPROBEASSISTANT"
    a = {"role": "assistant", "content": a_txt}
    u2 = {"role": "user", "content": "MYRONPROBEUSERTWO"}
    kw = chat_template_kwargs
    try:
        base = _render_chat_text(tokenizer, [u], add_generation_prompt=False, chat_template_kwargs=kw)
        gen = _render_chat_text(tokenizer, [u], add_generation_prompt=True, chat_template_kwargs=kw)
        three = _render_chat_text(tokenizer, [u, a, u2], add_generation_prompt=False, chat_template_kwargs=kw)
        two = _render_chat_text(tokenizer, [u, a], add_generation_prompt=False, chat_template_kwargs=kw)
    except Exception:
        return None
    if not (gen.startswith(base) and three.startswith(base) and two.startswith(base)):
        return None
    lcp = 0
    for c_gen, c_three in zip(gen, three):
        if c_gen != c_three:
            break
        lcp += 1
    header = gen[len(base) : lcp]
    stub = gen[lcp:]
    a_pos = two.rfind(a_txt)
    if not header.strip() or a_pos < 0:
        return None
    end = two[a_pos + len(a_txt) :]
    if not end.strip():
        return None
    header_ids = tuple(_encode_raw_text(tokenizer, header))
    end_ids = tuple(_encode_raw_text(tokenizer, end))
    stub_ids = tuple(_encode_raw_text(tokenizer, stub)) if stub else ()
    if not header_ids or not end_ids:
        return None
    return _TurnMarkers(
        header_ids=header_ids, stub_ids=stub_ids, end_ids=end_ids, header_txt=header, stub_txt=stub, end_txt=end
    )


def _locate_turn_by_chars(
    full_txt: str,
    offsets: Sequence[tuple[int, int]],
    markers: _TurnMarkers,
    cursor: int,
    row_id: str,
    m_i: int,
) -> tuple[int, int]:
    """Token span of an assistant turn located by character search in the full render (see assistant_token_spans)."""
    cur_c = offsets[cursor - 1][1] if cursor > 0 else 0
    h_c = full_txt.find(markers.header_txt, cur_c)
    if h_c < 0:
        raise ValueError(f"row {row_id!r}: assistant header for turn {m_i} not found in the full render")
    s_c = h_c + len(markers.header_txt)
    if markers.stub_txt and full_txt.startswith(markers.stub_txt, s_c):
        s_c += len(markers.stub_txt)
    e_c = full_txt.find(markers.end_txt, s_c)
    if e_c < 0:
        raise ValueError(f"row {row_id!r}: turn end for assistant turn {m_i} not found in the full render")
    e_c += len(markers.end_txt)
    if markers.header_txt in full_txt[s_c:e_c]:
        raise ValueError(f"row {row_id!r}: assistant turn {m_i} span overlaps another assistant header")
    # First token ending after the span start (a token straddling the header end carries content), and the
    # first token starting at or after the span end.
    s = next((i for i in range(cursor, len(offsets)) if offsets[i][1] > s_c), len(offsets))
    e = next((i for i in range(s, len(offsets)) if offsets[i][0] >= e_c), len(offsets))
    return s, e


def assistant_token_spans(
    tokenizer: Any,
    messages: Sequence[Mapping[str, Any]],
    *,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    row_id: str = "",
    mask_last_empty_think: bool = False,
    last_turn_after_marker: str = "",
) -> tuple[list[int], list[tuple[int, int]]]:
    """Tokenize the FULL render of `messages` and return `(ids, spans)`, one `[start, end)` token span per assistant turn.

    Each span covers what the model generates for that turn in the full render (think block if the template
    renders one, content, the end-of-turn token and the text after it up to the next turn), as TRL's
    `assistant_only_loss` with Qwen3's training template does. The assistant header and the generation-prompt
    prefill (e.g. Qwen3's empty think block with `enable_thinking=False`) are excluded.

    Per turn, the prefix renders `render(msgs[:i], gen=True)` / `render(msgs[:i+1])` are used when their tokens
    are prefixes of the full ids. Templates that render history differently from the last turn (Qwen3 drops
    historic think blocks and adds an empty one to the last turn) fail that check; the turn is then located in
    the full ids: after the next assistant header from the previous span end (skipping the prefill stub when
    present) up to the first turn-end text. The search runs on characters when the tokenizer gives offsets, so
    a header newline merged with leading whitespace of the content into one token is found (that token is
    supervised, as it carries content). A turn that cannot be aligned raises ValueError naming `row_id`.

    `mask_last_empty_think` masks an empty think block at the start of the last assistant turn (eval CoT stub),
    matched on decoded text whatever whitespace the template rendered it with;
    `last_turn_after_marker` moves the last turn's start after the marker's last occurrence inside the turn.
    """
    kw = dict(chat_template_kwargs or {})
    msgs = [dict(m) for m in messages]
    full_txt = _render_chat_text(tokenizer, msgs, add_generation_prompt=False, chat_template_kwargs=kw)
    full_ids = _encode_raw_text(tokenizer, full_txt)
    asst_idx = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    last_asst = asst_idx[-1] if asst_idx else -1
    markers: _TurnMarkers | None = None
    markers_probed = False
    offsets: list[tuple[int, int]] | None = None
    offsets_probed = False
    spans: list[tuple[int, int]] = []
    cursor = 0
    n = len(full_ids)

    for m_i in asst_idx:
        is_last = m_i == last_asst
        start_txt = _render_chat_text(tokenizer, msgs[:m_i], add_generation_prompt=True, chat_template_kwargs=kw)
        end_txt = _render_chat_text(tokenizer, msgs[: m_i + 1], add_generation_prompt=False, chat_template_kwargs=kw)
        if is_last and last_turn_after_marker and last_turn_after_marker in end_txt:
            start_txt = end_txt[: end_txt.rfind(last_turn_after_marker) + len(last_turn_after_marker)]
        s_ids = _encode_raw_text(tokenizer, start_txt)
        e_ids = _encode_raw_text(tokenizer, end_txt)
        if (
            cursor <= len(s_ids) < len(e_ids) <= n
            and full_ids[: len(e_ids)] == e_ids
            and e_ids[: len(s_ids)] == s_ids
        ):
            s_p, e_p = len(s_ids), len(e_ids)
            if is_last and mask_last_empty_think:
                skipped = _skip_empty_think(tokenizer, full_ids, s_p, e_p)
                if skipped is None:
                    # No decode (toy tokenizers): the stub is masked when its raw text is a token prefix.
                    sp_ids = _encode_raw_text(tokenizer, start_txt + "<think>\n</think>\n")
                    if e_ids[: len(sp_ids)] == sp_ids:
                        s_p = len(sp_ids)
                else:
                    s_p = skipped
            if s_p >= e_p:
                raise ValueError(f"row {row_id!r}: assistant turn {m_i} has an empty span in the full render")
            spans.append((s_p, e_p))
            cursor = e_p
            continue

        if not markers_probed:
            markers = _probe_turn_markers(tokenizer, kw)
            markers_probed = True
        if markers is None:
            raise ValueError(
                f"row {row_id!r}: chat template renders assistant turn {m_i} differently in the full conversation "
                "than in its prefix render, and its assistant header / turn end could not be derived from probe renders"
            )
        if not offsets_probed:
            offsets = _token_offsets(tokenizer, full_txt, full_ids)
            offsets_probed = True
        if offsets is not None:
            s, e = _locate_turn_by_chars(full_txt, offsets, markers, cursor, row_id, m_i)
        else:
            h_pos = _find_subseq(full_ids, markers.header_ids, cursor)
            if h_pos < 0:
                raise ValueError(f"row {row_id!r}: assistant header for turn {m_i} not found in the full render")
            s = h_pos + len(markers.header_ids)
            if markers.stub_ids and list(full_ids[s : s + len(markers.stub_ids)]) == list(markers.stub_ids):
                s += len(markers.stub_ids)
            e_pos = _find_subseq(full_ids, markers.end_ids, s)
            if e_pos < 0:
                raise ValueError(f"row {row_id!r}: turn end for assistant turn {m_i} not found in the full render")
            e = e_pos + len(markers.end_ids)
            if _find_subseq(full_ids[:e], markers.header_ids, s) >= 0:
                raise ValueError(f"row {row_id!r}: assistant turn {m_i} span overlaps another assistant header")
        if is_last and last_turn_after_marker:
            mk_ids = _encode_raw_text(tokenizer, last_turn_after_marker)
            last_mk = -1
            pos = _find_subseq(full_ids[:e], mk_ids, s)
            while pos >= 0:
                last_mk = pos
                pos = _find_subseq(full_ids[:e], mk_ids, pos + 1)
            if last_mk >= 0:
                s = last_mk + len(mk_ids)
        elif is_last and mask_last_empty_think:
            skipped = _skip_empty_think(tokenizer, full_ids, s, e)
            if skipped is not None:
                s = skipped
        if s >= e:
            raise ValueError(f"row {row_id!r}: assistant turn {m_i} has an empty span in the full render")
        spans.append((s, e))
        cursor = e
    return full_ids, spans


def tokenize_chat_dataset(
    tokenizer: Any,
    rows_or_path: str | Path | Sequence[Mapping[str, Any]],
    *,
    max_length: int = 2048,
    default_system: str = "",
    preserve_think_end: bool = True,
    eval_cot_stub: bool = False,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> EncodedChatDataset:
    """Tokenize single- or multi-turn chat rows with exact assistant-only `-100` masking and `</think>` / `<|content_thinking|>`-safe truncation.

    When `eval_cot_stub=True` (or `row.get('eval_cot_stub')`), answer-only reference responses without reasoning
    are conditioned on a masked empty reasoning prefix (`<think>\\n</think>\\n` or `<|content_thinking|>\\n<|end_message|><|message_model|><|content_text|>`)
    so teacher-forced validation NLL scores $P(\\text{payload} \\mid \\text{prompt}, \\text{end\\_think})$.

    A row that raises (template error, a turn that cannot be aligned exactly) or has no supervised token (no
    assistant turn, or a prompt that fills `max_length`) is skipped, counted in the returned list's `skipped_rows`
    and reported with a warning; it never aborts the dataset.
    """
    raw_rows = load_jsonl_rows(rows_or_path)
    encoded_out = EncodedChatDataset()
    structured_tmpl = _uses_structured_reasoning_template(tokenizer)

    def _encode_row(idx: int, row: Mapping[str, Any]) -> EncodedChatExample:
        msgs = [_split_think_tags_if_needed(m, structured_tmpl) for m in normalize_chat_messages(row, default_system=default_system)]
        if not any(m["role"] == "assistant" for m in msgs):
            raise ValueError("no assistant turn")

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

        row_id = str(row.get("id") or row.get("task_id") or f"row_{idx:05d}")
        raw_full_ids, spans = assistant_token_spans(
            tokenizer,
            msgs,
            chat_template_kwargs=row_tpl_kw,
            row_id=row_id,
            mask_last_empty_think=use_stub and not structured_stub,
            last_turn_after_marker="<|content_text|>" if structured_stub else "",
        )
        labels = [-100] * len(raw_full_ids)
        for s_idx, e_idx in spans:
            for pos in range(s_idx, e_idx):
                labels[pos] = raw_full_ids[pos]

        ids_clip = raw_full_ids[:max_length]
        lbl_clip = labels[:max_length]
        act = sum(1 for x in lbl_clip if x != -100)
        if act < 1 or len(ids_clip) < 2:
            raise ValueError(f"no supervised token within max_length={max_length}")

        s_name = str(row.get("slice") or "default")
        t_type = str(row.get("task_type") or "")
        is_rep = bool(row.get("is_replay", False)) or t_type.startswith("replay_") or s_name.startswith("replay")

        return (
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

    skipped: list[tuple[str, str]] = []
    for idx, row in enumerate(raw_rows):
        try:
            ex = _encode_row(idx, row)
        except Exception as exc:  # one bad row must not abort the dataset
            rid = str(row.get("id") or row.get("task_id") or f"row_{idx:05d}")
            skipped.append((rid, f"{type(exc).__name__}: {exc}"))
            continue
        encoded_out.append(ex)
    encoded_out.skipped_rows = skipped
    if skipped:
        by_reason: dict[str, list[str]] = {}
        for rid, why in skipped:
            by_reason.setdefault(why, []).append(rid)
        reasons = sorted(by_reason.items(), key=lambda kv: -len(kv[1]))
        listed = "; ".join(f"{len(ids)} row(s), first: {ids[0]}: {why[:200]}" for why, ids in reasons[:3])
        more = f"; and {len(reasons) - 3} other reason(s)" if len(reasons) > 3 else ""
        warnings.warn(
            f"tokenize_chat_dataset: skipped {len(skipped)}/{len(raw_rows)} rows that have no supervised token or could "
            f"not be tokenized exactly: {listed}{more}",
            stacklevel=2,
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
) -> EvalSlices:
    """Group validation JSONL rows by `row['slice']` (defaulting to `'val'`) into per-slice `SftBatch` streams for `ValDeltaGate`.

    The result's `skipped_rows` names the rows that `tokenize_chat_dataset` left out. A slice that lost every row is absent.
    """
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

    slices = EvalSlices(
        {
            s_key: build_sft_batches(tokenizer, exs, batch_size=batch_size, payload_weight=1.0, seed=7)
            for s_key, exs in sorted(by_slice.items())
        }
    )
    slices.skipped_rows = encoded.skipped_rows
    return slices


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
        PURGE_RECEIPT,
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

    teacher_label = str(teacher_or_id) if owns_teacher else str(getattr(getattr(teacher, "config", None), "_name_or_path", "") or teacher.__class__.__name__)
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
        if not batch_records:
            # With the first batch, what an earlier capture left here stops being true. Its manifest would pass a mix of
            # two teachers off as complete, and its marker may call the shards consumed while a clean comes by.
            if mark_ephemeral:
                (out_dir / EPHEMERAL_DISTILL_MARKER).write_text(json.dumps(ephem_doc, indent=2) + "\n", encoding="utf-8")
            else:
                (out_dir / EPHEMERAL_DISTILL_MARKER).unlink(missing_ok=True)
            (out_dir / "shard_manifest.json").unlink(missing_ok=True)
            (out_dir / PURGE_RECEIPT).unlink(missing_ok=True)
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
    max_prompt_length: int | None = None,
    keep_truncated: bool = False,
    batch_size: int = 16,
    out_jsonl: str | Path | None = None,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str | None = None,
) -> list[dict[str, Any]]:
    """Harvest Base-Student on-policy replay completions to prevent CoT length collapse and catastrophic forgetting.

    Prompts are never truncated: a rendered prompt longer than `max_prompt_length` tokens (None = no limit) is
    skipped and counted, since cutting either end would drop the system header or the generation prompt.
    A generation that ends without an EOS token (cut at `max_new_tokens`) gets `truncated=True`; such rows are
    dropped (and counted) unless `keep_truncated=True`. Each kept row records its `truncated` flag.
    """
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
    kept_items: list[dict[str, Any]] = []
    n_long = 0
    for item in raw_items:
        sys_p = str(item.get("system", default_system) or "")
        msgs = ([{"role": "system", "content": sys_p}] if sys_p else []) + [
            {"role": "user", "content": str(item["prompt"])}
        ]
        txt = _render_chat_text(tokenizer, msgs, add_generation_prompt=True)
        if max_prompt_length is not None and len(_encode_raw_text(tokenizer, txt)) > int(max_prompt_length):
            n_long += 1
            continue
        rendered.append(txt)
        kept_items.append(item)
    if n_long:
        warnings.warn(
            f"harvest_on_policy_replay: skipped {n_long}/{len(raw_items)} prompts longer than "
            f"max_prompt_length={max_prompt_length} tokens",
            stacklevel=2,
        )

    gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None) or tokenizer.eos_token_id
    eos_set = {int(x) for x in (gen_eos if isinstance(gen_eos, (list, tuple)) else [gen_eos]) if x is not None}
    out_rows: list[dict[str, Any]] = []
    n_cut = 0
    try:
        for i0 in range(0, len(rendered), batch_size):
            sub_txt = rendered[i0 : i0 + batch_size]
            sub_items = kept_items[i0 : i0 + batch_size]
            enc = tokenizer(sub_txt, return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
            in_l = enc["input_ids"].shape[1]
            gen_ids = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=gen_eos,
                use_cache=True,
            )
            new_ids = gen_ids[:, in_l:]
            decoded = tokenizer.batch_decode(new_ids, skip_special_tokens=True)
            for r, (item, resp) in enumerate(zip(sub_items, decoded)):
                cut = not any(int(t) in eos_set for t in new_ids[r].tolist())
                if cut:
                    n_cut += 1
                    if not keep_truncated:
                        continue
                if verifier_fn is None or verifier_fn(resp, item):
                    out_rows.append(
                        {
                            "id": str(item.get("id") or item.get("task_id") or f"replay_{len(out_rows)}"),
                            "system": str(item.get("system", default_system) or ""),
                            "prompt": str(item["prompt"]),
                            "response": resp,
                            "slice": str(item.get("slice", "replay")),
                            "is_replay": True,
                            "truncated": cut,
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
    if n_cut:
        warnings.warn(
            f"harvest_on_policy_replay: {n_cut}/{len(rendered)} generations hit max_new_tokens={max_new_tokens} "
            f"without EOS ({'kept with truncated=True' if keep_truncated else 'dropped'})",
            stacklevel=2,
        )

    if out_jsonl is not None:
        dest = Path(out_jsonl)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("w", encoding="utf-8") as f:
            for r in out_rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return out_rows
