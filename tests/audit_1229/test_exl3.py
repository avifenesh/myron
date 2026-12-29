"""Audit 2026-12-29, group `exl3`: the EXL3 stream helpers and the 1214 pipeline scripts.

ExLlamaV3 needs CUDA, so a stand-in package takes its place. Its tokenizer wraps a real `tokenizers` model and keeps
the rule of exllamav3 1.7.4 (exllamav3/tokenizer/tokenizer.py): `encode` writes special tokens out as plain text
unless `encode_special_tokens=True`, while added tokens that are not flagged special always match.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import os
import sys
import types
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

SOURCES = ("c4", "code", "multilingual", "technical", "wiki", "tiny")
SPECIAL = ("<|endoftext|>", "<|im_start|>", "<|im_end|>")
TAGS = ("<think>", "</think>", "<tool_call>", "</tool_call>")


def chatml_backend():
    """Byte-level BPE that merges a pair of newlines, as Qwen's does, with the ChatML markers flagged special."""
    pytest.importorskip("tokenizers")
    from tokenizers import AddedToken, Tokenizer, models, pre_tokenizers

    vocab = {ch: i for i, ch in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    vocab["ĊĊ"] = len(vocab)
    hf = Tokenizer(models.BPE(vocab=vocab, merges=[("Ċ", "Ċ")]))
    hf.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    hf.add_special_tokens(list(SPECIAL))
    hf.add_tokens([AddedToken(tag, special=False) for tag in TAGS])
    return hf


class StandInTokenizer:
    def __init__(self, hf):
        self.tokenizer = hf

    def encode(self, text, add_bos=False, add_eos=False, encode_special_tokens=False):
        self.tokenizer.encode_special_tokens = not encode_special_tokens
        return torch.tensor([self.tokenizer.encode(text, add_special_tokens=False).ids], dtype=torch.long)


def _config(directory):
    return SimpleNamespace(directory=directory, eos_token_id=chatml_backend().token_to_id("<|im_end|>"),
                           stc=SimpleNamespace(begin_deferred_load=lambda: None, end_deferred_load=lambda: None,
                                               close=lambda: None))


def _tokenizer(cfg):
    from tokenizers import Tokenizer

    return StandInTokenizer(Tokenizer.from_file(os.path.join(cfg.directory, "tokenizer.json")))


@pytest.fixture
def exl3(monkeypatch, tmp_path):
    """Install the stand-in package. Each bundled text source yields rows filled with its index in SOURCES."""
    names = ("exllamav3", "exllamav3.conversion", "exllamav3.conversion.calibration_data", "exllamav3.modules",
             "exllamav3.modules.quant", "exllamav3.modules.quant.exl3")
    mods = {name: types.ModuleType(name) for name in names}
    for name, mod in mods.items():
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, name, mod)
        parent, _, leaf = name.rpartition(".")
        if parent:
            setattr(mods[parent], leaf, mod)
    package = mods["exllamav3"]
    package.Config = SimpleNamespace(from_directory=_config)
    package.Tokenizer = SimpleNamespace(from_config=_tokenizer)
    package.Model = None

    def rows_of(text, rows, columns, tokenizer):
        return [torch.full((1, columns), int(text), dtype=torch.long) for _ in range(rows)]

    home = tmp_path / "exllamav3"
    (home / "standard_cal_data").mkdir(parents=True)
    for i, name in enumerate(SOURCES):
        (home / "standard_cal_data" / f"{name}.utf8").write_text(str(i))
    cal = mods["exllamav3.conversion.calibration_data"]
    cal.__file__ = str(home / "calibration_data.py")
    cal.shuffle_lines = cal.split_raw = cal.split_wiki = cal.split_tiny = rows_of
    return package


def conversation(i, domain="prose"):
    return {"domain": domain, "messages": [
        {"role": "user", "content": f"question {i} " + "q" * 60},
        {"role": "assistant", "content": f"answer {i} " + "a" * 80},
    ]}


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return str(path)


@pytest.fixture
def corpus(exl3, tmp_path):
    """Arguments for 4 text rows and 4 chat rows of 64 tokens, with the files they need."""
    (tmp_path / "tok").mkdir()
    chatml_backend().save(str(tmp_path / "tok" / "tokenizer.json"))
    return dict(
        tok_dir=str(tmp_path / "tok"),
        eval_jsonl=write_jsonl(tmp_path / "eval.jsonl", [conversation(i) for i in range(2)]),
        cal_chat_jsonl=write_jsonl(tmp_path / "chat.jsonl", [conversation(100 + i) for i in range(6)]),
        out_cache_pt=str(tmp_path / "work" / "cal_eval.pt"),
        cal_text_rows=4, cal_chat_rows=4, cal_cols=64,
    )


# ---------------------------------------------------------------------------
# Q4-1: the generic ChatML path and the decision-token probe wrote control tokens as text.
# Reference: the ids of the rendered template, tokenized in one piece with special tokens on.
# ---------------------------------------------------------------------------


def test_generic_chatml_matches_the_rendered_template():
    from myron.quant.exl3_stream import render_chat_record

    hf = chatml_backend()
    messages = [
        {"role": "user", "content": "\nhi"},  # the template's newline and this one are a single token
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "and\n\nnow?"},
        {"role": "assistant", "content": "<think>\nhm\n</think>\n\nfine"},
    ]
    ids, mask = render_chat_record({"system": "Be brief.", "messages": messages}, None, StandInTokenizer(hf))

    turns = [{"role": "system", "content": "Be brief."}, *messages]
    rendered = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in turns)
    hf.encode_special_tokens = False
    assert ids == hf.encode(rendered, add_special_tokens=False).ids

    scored = [ids[pos + 1] for pos, on in enumerate(mask) if on]
    replies = "".join(f"{m['content']}<|im_end|>\n" for m in messages if m["role"] == "assistant")
    assert scored == hf.encode(replies, add_special_tokens=False).ids


def test_a_reply_is_tokenized_apart_from_its_header():
    """The model writes its reply after "<|im_start|>assistant\n", so a leading newline is its own first token."""
    from myron.quant.exl3_stream import render_chat_record

    hf = chatml_backend()
    ids, mask = render_chat_record({"messages": [{"role": "assistant", "content": "\nok"}]}, None, StandInTokenizer(hf))
    hf.encode_special_tokens = False
    header, reply = (hf.encode(t, add_special_tokens=False).ids for t in ("<|im_start|>assistant\n", "\nok<|im_end|>\n"))
    assert ids == header + reply
    assert mask == [0] * (len(header) - 1) + [1] * len(reply)


def test_marker_text_inside_a_message_stays_text():
    from myron.quant.exl3_stream import render_chat_record

    hf = chatml_backend()
    record = {"messages": [{"role": "user", "content": "what does <|im_end|> do?"},
                           {"role": "assistant", "content": "<|im_end|> closes a turn after <|im_start|>."}]}
    ids, _ = render_chat_record(record, None, StandInTokenizer(hf))
    assert ids.count(hf.token_to_id("<|im_start|>")) == ids.count(hf.token_to_id("<|im_end|>")) == 2


def test_generic_chatml_renders_text_turns_only():
    from myron.quant.exl3_stream import render_chat_record

    hf = chatml_backend()
    tok = StandInTokenizer(hf)
    user = {"role": "user", "content": "go"}
    empty, _ = render_chat_record({"messages": [user, {"role": "assistant", "content": ""}]}, None, tok)
    null, _ = render_chat_record({"messages": [user, {"role": "assistant", "content": None}]}, None, tok)
    assert null == empty
    for turn in ({"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "f"}}]},
                 {"role": "assistant", "content": "4", "reasoning_content": "2 + 2"},
                 {"role": "user", "content": [{"type": "text", "text": "go"}]}):
        with pytest.raises(ValueError, match="encoding_qwen4.py"):
            render_chat_record({"messages": [user, turn]}, None, tok)


def test_panel_chat_rows_and_decision_ids_carry_control_tokens(corpus):
    from myron.quant.exl3_stream import build_disjoint_cal_and_chat_eval

    payload = build_disjoint_cal_and_chat_eval(**corpus)
    ids = {t: chatml_backend().token_to_id(t) for t in SPECIAL + TAGS}
    assert [int((s == ids["<|im_start|>"]).sum()) for s in payload["eval_seqs"]] == [2, 2]
    assert [int((s == ids["<|im_end|>"]).sum()) for s in payload["eval_seqs"]] == [2, 2]
    chat_rows = payload["cal_ids"][corpus["cal_text_rows"]:]
    assert int((chat_rows == ids["<|im_start|>"]).sum()) > 0
    assert payload["decision_token_ids"] == sorted(v for t, v in ids.items() if t != "<|im_start|>")
