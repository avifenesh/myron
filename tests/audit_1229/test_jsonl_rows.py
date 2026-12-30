"""Audit 2026-12-29: a JSONL row ends at a line end, not at a U+2028, U+2029 or U+0085 inside one of its strings.

JSON allows those characters in a string, and json.dumps(..., ensure_ascii=False) writes them as they are.
str.splitlines() cuts the row there, so one such character stopped the load of a whole training file.
"""

from __future__ import annotations

import json

import pytest

from myron.coserve.train import read_jsonl_texts
from myron.data import load_jsonl_rows

TEXTS = ["a\u2028b", "a\u2029b", "a\x85b", "שלום\u2028עולם", "plain", "tab\tand\nnewline"]


@pytest.fixture
def rows(tmp_path):
    path = tmp_path / "rows.jsonl"
    lines = [json.dumps({"text": t}, ensure_ascii=False) for t in TEXTS]
    path.write_text("\n".join([*lines[:3], "", "  ", *lines[3:]]) + "\n", encoding="utf-8")
    return path


def test_the_loader_of_training_rows(rows):
    assert load_jsonl_rows(rows) == [{"text": t} for t in TEXTS]


def test_the_loader_names_the_line_of_a_row_that_is_not_an_object(rows):
    with rows.open("a", encoding="utf-8") as f:
        f.write("[1]\n")
    with pytest.raises(ValueError, match=r"rows.jsonl:9: expected JSON object"):
        load_jsonl_rows(rows)


def test_rows_with_windows_line_ends(rows):
    rows.write_bytes(rows.read_bytes().replace(b"\n", b"\r\n"))
    assert load_jsonl_rows(rows) == [{"text": t} for t in TEXTS]


def test_the_loader_of_the_coserve_trainer(rows):
    assert read_jsonl_texts(rows) == TEXTS
