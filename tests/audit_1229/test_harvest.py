"""Audit 2026-12-29, area harvest: what a paid call leaves behind, what the receipt counts, and which JSONL rows load.

The real harvester, client, readers and myron harvest, with a small teacher in place of the paid API.
"""

from __future__ import annotations

import json
import re

import pytest

from myron.data import build_eval_slices, load_jsonl_rows


def _jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return path


# L4-7: the rows an eval set lost are in the result of build_eval_slices.


class _CharTokenizer:
    """One token per character, and one for the end of a turn."""

    pad_token_id, eos_token_id = 0, 1

    def encode(self, text, add_special_tokens=False):
        ids = []
        for part in re.split(r"(<\|im_end\|>)", text):
            ids += [1] if part == "<|im_end|>" else [2 + ord(c) for c in part]
        return ids

    def decode(self, ids, skip_special_tokens=False):
        end = "" if skip_special_tokens else "<|im_end|>"
        return "".join(chr(i - 2) if i > 1 else end for i in ids)


def test_l4_7_the_eval_slices_name_the_rows_they_lost():
    long = "word " * 60
    rows = [
        {"id": "ok", "slice": "dev", "prompt": "2+2?", "response": "4"},
        {"id": "long_a", "slice": "dev", "prompt": long, "response": "4"},
        {"id": "long_b", "slice": "long_ctx", "prompt": long, "response": "4"},
        {"id": "open", "slice": "dev", "messages": [{"role": "user", "content": "2+2?"}]},
    ]
    with pytest.warns(UserWarning) as seen:
        slices = build_eval_slices(_CharTokenizer(), rows, max_length=200)
    assert {name: sum(len(b.input_ids) for b in batches) for name, batches in slices.items()} == {"dev": 1}
    assert dict(slices.skipped_rows).keys() == {"long_a", "long_b", "open"}
    reasons = dict(slices.skipped_rows)
    assert reasons["long_a"] == reasons["long_b"] and "max_length=200" in reasons["long_a"] and "no assistant turn" in reasons["open"]
    # One warning has the count of each reason.
    (text,) = [str(w.message) for w in seen if "skipped" in str(w.message)]
    assert "skipped 3/4" in text and re.search(r"\b2\b[^;]*max_length=200", text) and re.search(r"\b1\b[^;]*no assistant turn", text)


def test_l4_7_nothing_is_reported_for_a_complete_eval_set(recwarn):
    slices = build_eval_slices(_CharTokenizer(), [{"slice": "dev", "prompt": "2+2?", "response": "4"}], max_length=200)
    assert slices.skipped_rows == [] and list(slices) == ["dev"] and isinstance(slices, dict)
    assert not [w for w in recwarn if "skipped" in str(w.message)]


# L5-7: U+2028, U+2029 and U+0085 are ordinary characters inside a JSON string.

SEPARATORS = pytest.mark.parametrize("char", ["\u2028", "\u2029", "\x85"], ids=["U+2028", "U+2029", "U+0085"])


@SEPARATORS
@pytest.mark.parametrize("reader", ["training rows", "calibration", "coserve"])
def test_l5_7_a_row_is_not_split_inside_a_string(tmp_path, reader, char):
    rows = [{"text": f"first{char}still the first"}, {"text": "second"}]
    path = _jsonl(tmp_path / "rows.jsonl", rows)
    if reader == "training rows":
        assert load_jsonl_rows(path) == rows
        return
    if reader == "coserve":
        from myron.coserve.train import read_jsonl_texts as read
    else:
        from myron.quant.export.calib import read_texts as read
    assert list(read(path)) == [r["text"] for r in rows]


def test_l5_7_ordinary_files_load_as_before(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_bytes(b'{"a": 1}\r\n\n  \n{"a": "\\u2028"}\n{"a": 3}')
    assert load_jsonl_rows(path) == [{"a": 1}, {"a": "\u2028"}, {"a": 3}]
    path.write_bytes(b'{"a": 1}\n\n[2]\n')
    with pytest.raises(ValueError, match=r"rows.jsonl:3: expected JSON object"):
        load_jsonl_rows(path)
