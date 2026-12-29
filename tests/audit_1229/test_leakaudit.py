"""Leak audit defects of 29 December 2026: what the guard reads, what it certifies and what it reports."""

import json
import random

import pytest

from myron.contracts.jsonl_audit import run_leak_audit
from myron.data import normalize_chat_messages

# 42 words on five lines of eight or nine, so no single line holds a 12-word span.
TASK = """Write a function that merges two sorted linked lists
into one sorted list without allocating new nodes
and returns the head of the merged list
while preserving the relative order of equal elements
then explain the time and space complexity in detail"""
# Nine words: too short for a span, so only the comparison of whole questions can see it.
SHORT = "What is the capital city of France and why"
USER = {"role": "user", "content": "Sort a list of numbers"}
REPLY = {"role": "assistant", "content": "ok"}


def _tool_call(arguments):
    call = {"type": "function", "function": {"name": "ask", "arguments": arguments}}
    return {"role": "assistant", "content": None, "tool_calls": [call]}


def _write(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return path


def _audit(tmp_path, train, held, **options):
    return run_leak_audit(
        [_write(tmp_path / "train.jsonl", train)], [_write(tmp_path / "eval.jsonl", held)], **options
    )


def _filler(seed, words):
    rng = random.Random(seed)
    return " ".join(f"w{rng.randrange(5000)}" for _ in range(words))


# R2-7: text inside lists and in columns that the trainer renders


@pytest.mark.parametrize("task,whole", [(TASK, 1), (SHORT, 1), ("Please solve. " + TASK, 0)])
def test_conversational_preference_rows_are_read_turn_by_turn(tmp_path, task, whole):
    asked = {"role": "user", "content": task}
    pair = {
        "id": "t1",
        "chosen": [asked, {"role": "assistant", "content": "good"}],
        "rejected": [asked, {"role": "assistant", "content": "bad"}],
    }
    receipt = _audit(tmp_path, [pair], [{"id": "e1", "prompt": TASK}, {"id": "e2", "prompt": SHORT}])
    assert not receipt.passed
    assert (receipt.exact_text_hits, receipt.shingle_hits) == (whole, 1)


@pytest.mark.parametrize("column", ["chosen_reasoning_content", "rejected_reasoning_content"])
def test_preference_reasoning_can_copy_a_held_out_task(tmp_path, column):
    row = {"id": "t1", "prompt": "Sort a list of numbers", "chosen": "good", "rejected": "bad", column: TASK}
    receipt = _audit(tmp_path, [row], [{"id": "e1", "prompt": TASK}])
    assert not receipt.passed and receipt.exact_text_hits == 1


@pytest.mark.parametrize(
    "row",
    [
        {"system": TASK, "prompt": "Sort a list of numbers", "response": "ok"},
        {"messages": [{"role": "system", "content": TASK}, USER, REPLY]},
        {"messages": [USER, {"role": "tool", "content": TASK}, REPLY]},
        {"messages": [USER, _tool_call({"task": TASK}), REPLY]},
    ],
    ids=["system column", "system turn", "tool turn", "tool call"],
)
def test_text_that_the_trainer_renders_is_compared(tmp_path, row):
    assert json.dumps(TASK) in json.dumps(normalize_chat_messages(row))
    receipt = _audit(tmp_path, [{"id": "t1", **row}], [{"id": "e1", "prompt": TASK}])
    assert not receipt.passed and receipt.shingle_hits == 1


@pytest.mark.parametrize(
    "turn",
    [_tool_call(json.dumps({"task": TASK})), {"role": "tool", "content": json.dumps({"output": TASK})}],
    ids=["arguments", "result"],
)
def test_json_inside_a_string_is_decoded(tmp_path, turn):
    """In JSON a line break is an escape, which glues an n onto the next word."""
    row = {"id": "t1", "messages": [USER, turn, REPLY]}
    receipt = _audit(tmp_path, [row], [{"id": "e1", "prompt": TASK}])
    assert not receipt.passed and receipt.shingle_hits == 1


def test_a_turn_split_into_parts_is_one_text(tmp_path):
    lines = TASK.split("\n")
    parts = [{"type": "text", "text": "\n".join(lines[:2])}, {"type": "text", "text": "\n".join(lines[2:])}]
    row = {"id": "t1", "messages": [{"role": "user", "content": parts}, REPLY]}
    receipt = _audit(tmp_path, [row], [{"id": "e1", "prompt": TASK}])
    assert not receipt.passed and receipt.exact_text_hits == 1


def test_a_named_field_that_holds_a_list_is_read(tmp_path):
    row = {"id": "t1", "steps": ["Think.", TASK]}
    receipt = _audit(tmp_path, [row], [{"id": "e1", "prompt": TASK}], audit_field="steps")
    assert not receipt.passed and receipt.exact_text_hits == 1


def test_held_out_text_in_a_system_prompt_is_compared(tmp_path):
    held = {"id": "e1", "system": "Answer from this text. " + TASK, "prompt": "Who wrote it?"}
    receipt = _audit(tmp_path, [{"id": "t1", "prompt": "Read this. " + TASK, "response": "ok"}], [held])
    assert not receipt.passed and receipt.shingle_hits == 1


@pytest.mark.parametrize("rows", [1, 20])
def test_the_same_system_prompt_on_both_sides_is_no_leak(tmp_path, rows):
    system = "You are a careful assistant. Think step by step, show the work and put the final answer in a box."
    agent = system + " " + _filler(1, 300)
    held = [{"id": f"e{i}", "system": agent, "prompt": _filler(100 + i, 20)} for i in range(rows)]
    train = [
        {"id": "t1", "system": agent, "prompt": _filler(7, 20), "response": "ok"},
        {"id": "t2", "messages": [{"role": "system", "content": agent}, USER, REPLY]},
    ]
    assert _audit(tmp_path, train, held).passed


def test_short_values_in_nested_columns_are_no_evidence(tmp_path):
    held = {
        "id": "e1",
        "question": "Which team won the final?",
        "answers": {"text": ["Denver Broncos"], "answer_start": [177]},
        "messages": [{"role": "user", "content": [{"type": "tool_result", "content": "Denver Broncos"}]}],
    }
    row = {"id": "t1", "prompt": "Name a team from Colorado", "response": "Denver Broncos"}
    assert _audit(tmp_path, [row], [held]).passed
