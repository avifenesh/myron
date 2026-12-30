"""Leak audit defects of 29 December 2026: what the guard reads, what it certifies and what it reports."""

import json
import random

import numpy as np
import pytest

from myron.cli import main, train_causal_lm
from myron.contracts import LeakageGuard
from myron.contracts.jsonl_audit import run_leak_audit
from myron.data import normalize_chat_messages
from myron.quant.export import calib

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
COHERE = [{"role": "USER", "message": SHORT}, {"role": "CHATBOT", "message": "Paris"}]
GRID = [[3, 1, 4, 1, 5], [9, 2, 6, 5, 3], [5, 8, 9, 7, 9]]
PICTURE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo+/A=="}}


def _tool_call(arguments):
    call = {"type": "function", "function": {"name": "ask", "arguments": arguments}}
    return {"role": "assistant", "content": None, "tool_calls": [call]}


def _user(content):
    return {"role": "user", "content": content}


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


@pytest.mark.parametrize(
    "answer", ["[" * 200_000, "[" * 5_000 + "]" * 5_000, "[" + "7" * 6_000 + "]", "{a + b}^2 = [c]"],
    ids=["open brackets", "deep nesting", "huge integer", "LaTeX"],
)
def test_text_that_only_looks_like_json_stays_text(tmp_path, answer):
    row = {"id": "t1", "prompt": "Sort a list of numbers", "response": answer}
    assert _audit(tmp_path, [row], [{"id": "e1", "prompt": TASK}]).passed
    held = {"id": "e1", "question": "Which one?", "answer": answer + " " + TASK}
    assert _audit(tmp_path, [{**row, "response": TASK}], [held]).shingle_hits == 1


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


def test_a_shared_system_prompt_folded_into_the_question_is_counted_not_blocked(tmp_path):
    agent = _filler(1, 300)
    held = [{"id": f"e{i}", "system": agent, "prompt": _filler(100 + i, 20)} for i in range(20)]
    folded = {"id": "t1", "prompt": f"{agent} {_filler(7, 20)}", "response": "ok"}
    receipt = _audit(tmp_path, [folded], held)
    assert receipt.passed and receipt.boilerplate_only_rows == 1
    document = _filler(2, 300)
    receipt = _audit(tmp_path, [{**folded, "prompt": document}], [*held, {"id": "e", "system": document, "prompt": "Why?"}])
    assert not receipt.passed and receipt.shingle_hits == 1


@pytest.mark.parametrize("parameter", ["word", "from", "role"])
@pytest.mark.parametrize("stored", [lambda value: value, json.dumps], ids=["objects", "JSON strings"])
def test_the_same_tools_on_both_sides_are_no_leak(tmp_path, stored, parameter):
    """A parameter named from or role does not make a schema a chat message."""
    schema = {name: {"type": "string", "description": _filler(i, 20)} for i, name in enumerate((parameter, "to"))}
    lookup = {"name": "lookup", "description": _filler(9, 40), "parameters": {"properties": schema}}
    chat = [{"role": "system", "content": _filler(2, 40)}, USER, REPLY]
    held = {"id": "e1", "tools": stored([lookup]), "messages": stored([*chat[:1], {"role": "user", "content": TASK}])}
    assert _audit(tmp_path, [{"id": "t1", "tools": stored([lookup]), "messages": stored(chat)}], [held]).passed


def test_short_values_in_nested_columns_are_no_evidence(tmp_path):
    held = {
        "id": "e1",
        "question": "Which team won the final?",
        "answers": {"text": ["Denver Broncos"], "answer_start": [177]},
        "messages": [{"role": "user", "content": [{"type": "tool_result", "content": "Denver Broncos"}]}],
    }
    row = {"id": "t1", "prompt": "Name a team from Colorado", "response": "Denver Broncos"}
    assert _audit(tmp_path, [row], [held]).passed


@pytest.mark.parametrize(
    "train,held,options",
    [
        ({"input": GRID, "output": [[1]]}, {"input": GRID, "output": [[2]]}, {}),
        ({"instruction": "Solve", "input": GRID}, {"instruction": "Transform the grid", "input": GRID}, {}),
        ({"prompt": [101, 2023, 2003, 1037, 3231, 102]}, {"prompt": [101, 2023, 2003, 1037, 3231, 102]}, {}),
        ({"question": {"a": 12, "b": 7, "op": "+"}}, {"question": {"a": 12, "b": 7, "op": "+"}}, {}),
        ({"prompt": ["Turn the grid", GRID]}, {"prompt": ["Turn the grid", GRID]}, {}),
        ({"prompt": f"{GRID}"}, {"prompt": GRID}, {}),
        ({"messages": [_user(GRID), REPLY]}, {"prompt": GRID}, {}),
        ({"turns": [{"user": GRID, "assistant_content": "ok"}]}, {"prompt": GRID}, {}),
        ({"prompt": "Do it", "grid": GRID}, {"prompt": "Go on", "grid": GRID}, {"audit_field": "grid"}),
    ],
    ids=["grid", "Alpaca", "token ids", "object", "text and grid", "as text", "user turn", "Tether", "named field"],
)
def test_a_question_made_of_numbers_is_compared(tmp_path, train, held, options):
    for ids in ({}, {"id": "t1"}):  # An id must not hide that nothing else was read.
        receipt = _audit(tmp_path, [{**train, **ids}], [held], **options)
        assert not receipt.passed and receipt.exact_text_hits == 1


def test_numbers_in_an_answer_are_compared_by_spans(tmp_path):
    held = {"id": "e1", "prompt": GRID}
    for answer in (
        {"response": {"grid": GRID, "steps": 3}},
        {"messages": [USER, {"role": "assistant", "content": [{"type": "grid", "grid": GRID}]}]},
    ):
        receipt = _audit(tmp_path, [{"id": "t1", "prompt": "Draw one", **answer}], [held])
        assert not receipt.passed and receipt.shingle_hits == 1


def test_the_mixed_audit_compares_numbers():
    guard = LeakageGuard()
    guard.register_held_out_text(str(GRID))
    receipt = guard.audit_rows([{"id": "t1", "input": GRID}])
    assert not receipt.passed and receipt.exact_text_hits == receipt.shingle_hits == 1


@pytest.mark.parametrize(
    "train,held",
    [
        ({"question": {"op": "add", "a": 12, "b": 7}}, {"question": {"op": "add", "a": 31, "b": 5}}),
        ({"prompt": ["Turn the grid", GRID]}, {"prompt": ["Turn the grid", GRID[::-1]]}),
        ({"input": GRID, "instruction": "Solve"}, {"input": GRID[1], "instruction": "Sort"}),
        ({"prompt": "Count the legs", "answer": {"legs": 4, "sure": True}}, {"instruction": "Square it", "input": 4}),
    ],
    ids=["operands", "grids", "row of a grid", "number in an answer"],
)
def test_other_numbers_are_another_question(tmp_path, train, held):
    assert _audit(tmp_path, [{"id": "t1", **train}], [{"id": "e1", **held}]).exact_text_hits == 0


def test_numbers_beside_the_text_are_no_evidence(tmp_path):
    """Masks, samples and frame counts repeat in every row."""
    silence = {"type": "audio", "audio": {"array": [0.0] * 40, "sampling_rate": 16000}}

    def row(name, question):
        answer = {"role": "assistant", "content": "ok", "loss_mask": [1] * 40}
        asked = {"role": "user", "content": [silence, {"type": "text", "text": question}], "token_ids": [7] * 40}
        return {"id": name, "messages": [asked, answer], "attention_mask": [1] * 40}

    receipt = _audit(tmp_path, [row("t1", "Sort a list of numbers")], [row("e1", SHORT)])
    assert receipt.passed and receipt.unread_fields == {}


@pytest.mark.parametrize(
    "fields",
    [
        lambda text: {"from": "en", "to": "fr", "text": text},
        lambda text: {"from": "dana@example.com", "to": "office@example.com", "content": text},
        lambda text: {"role": "nurse", "shift": "night", "note": text},
    ],
    ids=["translation", "e-mail", "record"],
)
def test_an_object_with_a_sender_is_a_question(tmp_path, fields):
    """Only a chat message names its writer in role or from."""
    held = {"id": "e1", "input": fields(SHORT)}
    receipt = _audit(tmp_path, [{"id": "t1", "input": fields(SHORT)}], [held])
    assert receipt.exact_text_hits == 1 and receipt.unauditable_rows == 0
    assert _audit(tmp_path, [{"id": "t1", "input": fields("Sort a list of numbers")}], [held]).passed


def test_other_keys_of_a_text_part_are_compared(tmp_path):
    part = {"type": "text", "text": "Sum it up", "document": TASK}
    for turns in ([_user([part]), REPLY], [USER, {"role": "assistant", "content": [part]}]):
        receipt = _audit(tmp_path, [{"id": "t1", "messages": turns}], [{"id": "e1", "prompt": TASK}])
        assert not receipt.passed and receipt.shingle_hits == 1


def test_the_same_browser_on_both_sides_is_no_leak(tmp_path):
    """WildChat stores the HTTP headers of the user beside the chat and in every user turn."""
    system = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
    agent = system + " AppleWebKit/537.36 (KHTML, like Gecko) Chrome/110.0.0.0 Safari/537.36"
    header = {"accept-language": "en-US,en;q=0.9", "user-agent": agent}

    def row(name, question):
        chat = [{**_user(question), "header": header, "state": "Texas", "timestamp": None}, REPLY]
        return {"conversation_hash": name, "conversation": chat, "header": header, "timestamp": "2023-04-09 00:02:53"}

    held = [row("a", SHORT)]
    assert _audit(tmp_path, [row("b", "Sort a list of numbers")], held).passed
    assert _audit(tmp_path, [row("b", SHORT)], held).exact_text_hits == 1


# R2-6: rows whose text the guard does not read


@pytest.mark.parametrize(
    "held,columns",
    [
        ({"id": "e1", "problem": TASK, "solution": "x"}, {"problem": 1}),
        ({"id": "e1", "problem": SHORT, "solution": "x", "answer": "42"}, {"problem": 1}),
        ({"task_id": "e1", "level": 5, "expression": "12 + 7 = ?"}, {"expression": 1}),
        ({"id": "e1", "messages": [{"speaker": "A", "said": SHORT}]}, {"messages": 1}),
        ({"id": "e1", "messages": [{"role": "customer", "content": SHORT}, REPLY]}, {"messages": 1}),
        ({"id": "e1", "chosen": [{"role": "customer", "content": SHORT}, REPLY], "rejected": "no"}, {"chosen": 1}),
        ({"id": "e1", "problem": SHORT, "chosen": [REPLY], "rejected": [REPLY]}, {"problem": 1}),
        ({"id": "e1", "problem": SHORT, "input": "", "output": "x"}, {"problem": 1}),
        ({"id": "e1", "problem": SHORT, "prompt": ""}, {"problem": 1}),
        ({"id": "e1", "problem": SHORT, "question": " ", "answer": "x"}, {"problem": 1}),
        ({"id": "e1", "problem": SHORT, "instruction": "", "input": "", "output": "x"}, {"problem": 1}),
        ({"id": "e1", "problem": SHORT, "text": ""}, {"problem": 1}),
        ({"id": "e1", "problem": SHORT, "messages": [_user("")]}, {"problem": 1}),
        ({"id": "e1", "problem": SHORT, "messages": [_user(None), REPLY]}, {"problem": 1}),
        ({"id": "e1", "problem": SHORT, "turns": [{"user": "", "assistant_content": "ok"}]}, {"problem": 1}),
        ({"id": "e1", "messages": COHERE}, {"messages": 1}),
        ({"id": "e1", "messages": [{"role": "user", "message": SHORT}, REPLY]}, {"messages": 1}),
        ({"id": "e1", "messages": [_user({"content_type": "text", "parts": [SHORT]})]}, {"messages": 1}),
        ({"id": "e1", "messages": [_user([{"type": "text", "content": SHORT}]), REPLY]}, {"messages": 1}),
        ({"messages": [_user([PICTURE, {"type": "text", "text": {"value": SHORT}}]), REPLY]}, {"messages": 1}),
        ({"id": "e1", "messages": [{"role": "user", "message": SHORT, "images": ["a.png"]}, REPLY]}, {"messages": 1}),
        ({"id": "e1", "messages": [_user({"image": "a.png", "question": SHORT}), REPLY]}, {"messages": 1}),
        ({"messages": [{"role": "customer", "content": [{"type": "text", "content": SHORT}]}]}, {"messages": 1}),
        ({"messages": [{"role": "customer", "content": SHORT, "images": ["a.png"]}, REPLY]}, {"messages": 1}),
        ({"id": "e1", "messages": [{"role": None, "content": SHORT}, REPLY]}, {"messages": 1}),
        ({"id": "e1", "dialog": [{"role": "customer", "said": SHORT}, REPLY]}, {"dialog": 1}),
        ({"id": "e1", "dialog": [{"from": "customer", "said": SHORT}, REPLY]}, {"dialog": 1}),
        ({"id": "e1", "chosen": [{"from": "customer", "text": SHORT}, REPLY], "rejected": "no"}, {"chosen": 1}),
        ({"id": "e1", "prompt": [{"role": "customer", "text": SHORT}]}, {"prompt": 1}),
        ({"id": "e1", "messages": [_user({"a": 12, "b": 7, "op": "+"}), REPLY]}, {"messages": 1}),
        ({"id": "e1", "messages": [_user([PICTURE, {"type": "grid", "grid": GRID}]), REPLY]}, {"messages": 1}),
    ],
    ids=[
        "long",
        "beside an answer",
        "arithmetic",
        "chat without roles",
        "chat with an unknown role",
        "unknown role in an answer",
        "beside answers stored as chats",
        "beside an empty Alpaca input",
        "beside an empty prompt",
        "beside a blank question",
        "beside an empty instruction",
        "beside an empty text",
        "beside an empty user turn",
        "beside an answered empty user turn",
        "beside an empty Tether turn",
        "Cohere",
        "user turn under another key",
        "ChatGPT export",
        "text part under another key",
        "picture and a text part under another key",
        "picture and a turn under another key",
        "picture and question in one object",
        "unknown role and text part under another key",
        "unknown role and a picture",
        "no role",
        "unknown role in an unknown column",
        "unknown sender in an unknown column",
        "unknown sender in an answer",
        "unknown role in a prompt",
        "numbers in a turn",
        "picture and a grid",
    ],
)
def test_a_row_without_a_known_question_is_not_certified(tmp_path, held, columns):
    clean = {"id": "t1", "prompt": "Sort a list of numbers", "response": "ok"}
    for train, evals in (([clean], [held]), ([held], [clean])):
        receipt = _audit(tmp_path, train, evals)
        assert not receipt.passed
        assert receipt.unauditable_rows == 1 and receipt.unread_fields == columns


@pytest.mark.parametrize("words", [7, 40])
@pytest.mark.parametrize("roles", [("system",), ("developer",), ("system", "assistant")], ids="+".join)
def test_a_question_column_without_a_user_turn_is_compared(tmp_path, roles, words):
    def rows(side):
        chats = ([{"role": role, "content": _filler(f"{role}{i}", words)} for role in roles] for i in range(20))
        return [{"id": f"{side}{i}", "prompt": chat} for i, chat in enumerate(chats)]

    for options in ({}, {"audit_field": "prompt"}):
        receipt = _audit(tmp_path, rows("t"), rows("e"), **options)
        assert not receipt.passed and receipt.exact_text_hits == 20


def test_an_object_that_names_the_assistant_is_compared_in_a_question_column(tmp_path):
    asked = {"role": "assistant", "goal": _filler(1, 7)}
    receipt = _audit(tmp_path, [{"id": "t1", "input": asked}], [{"id": "e1", "input": asked}])
    assert not receipt.passed and receipt.exact_text_hits == 1


def test_naming_the_field_audits_the_row(tmp_path):
    leak = {"id": "t1", "prompt": TASK, "response": "x"}
    for held in ({"id": "e1", "problem": TASK, "solution": "x"}, {"problem": TASK, "solution": "x"}):
        assert _audit(tmp_path, [leak], [held]).unauditable_rows == 1
        receipt = _audit(tmp_path, [leak], [held], audit_field="problem")
        assert receipt.exact_text_hits == 1 and receipt.unauditable_rows == 0 and receipt.unread_fields == {}


def test_the_cli_and_the_preflight_name_the_unread_columns(tmp_path, capsys):
    train = _write(tmp_path / "train.jsonl", [{"id": "t1", "prompt": TASK, "response": "x"}])
    held = _write(tmp_path / "eval.jsonl", [{"id": "e1", "problem": SHORT, "solution": "x"}])
    assert main(["audit-leak", "--train-jsonl", str(train), "--eval-jsonl", str(held)]) == 2
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["unauditable_rows"] == 1 and receipt["unread_fields"] == {"problem": 1}
    with pytest.raises(RuntimeError, match="LeakageGuard blocked training.*problem"):
        train_causal_lm(tmp_path / "no model", out_dir=tmp_path / "run", train_jsonl=train, eval_jsonl=held)


def test_a_column_beside_a_known_question_is_compared(tmp_path):
    held = {"id": "q1", "context": TASK, "question": "Who signed it?"}
    receipt = _audit(tmp_path, [{"id": "t1", "prompt": "Read this. " + TASK, "response": "ok"}], [held])
    assert not receipt.passed and receipt.shingle_hits == 1 and receipt.unauditable_rows == 0
    draft = {"id": "t1", "prompt": "Sort a list of numbers", "response": "ok", "drafts": ["Hm.", TASK]}
    receipt = _audit(tmp_path, [draft], [{"id": "e1", "prompt": TASK}])
    assert not receipt.passed and receipt.shingle_hits == 1


@pytest.mark.parametrize(
    "chat",
    [
        {"system": "", "turns": [{"user": TASK, "assistant_content": "Sure.", "token_ids": [7, 8]}]},
        {"turns": [TASK, "Now make it shorter"]},
        {"conversations": [{"from": "human", "value": TASK}, {"from": "gpt", "value": "Sure."}]},
        {"conversation": [{"role": "user", "content": TASK}, {"role": "assistant", "content": "Sure."}]},
        {"messages": json.dumps([{"role": "user", "content": TASK}])},
        {"contents": [{"role": "user", "parts": [{"text": TASK}]}, {"role": "model", "parts": [{"text": "Sure."}]}]},
        {"thread": [{"role": "prompter", "text": TASK}, {"role": "assistant", "text": "Sure."}]},
    ],
    ids=["Tether", "MT-Bench", "ShareGPT", "WildChat", "messages as a JSON string", "Gemini", "OpenAssistant"],
)
def test_other_chat_layouts_are_read(tmp_path, chat):
    row = {"id": "c1", **chat}
    for train, held in (([row], [{"id": "e1", "prompt": TASK}]), ([{"id": "t1", "prompt": TASK}], [row])):
        receipt = _audit(tmp_path, train, held)
        assert not receipt.passed and receipt.exact_text_hits == 1 and receipt.unauditable_rows == 0


@pytest.mark.parametrize("message", ["hello", None, ["user", "hello"]])
def test_a_message_must_be_an_object(tmp_path, message):
    with pytest.raises(ValueError, match="JSON object for each chat message"):
        _audit(tmp_path, [{"id": "t1", "messages": [USER, message]}], [{"id": "e1", "prompt": TASK}])


def test_the_mixed_audit_reports_unread_rows_too():
    guard = LeakageGuard()
    guard.register_held_out_text(TASK)
    clean = {"id": "t2", "prompt": SHORT, "topic": "map work"}
    for unread in ({"problem": SHORT}, {"prompt": "", "problem": SHORT}, {"problem": SHORT, "pcm_md5": "1" * 32}):
        receipt = guard.audit_rows([{"id": "t1", **unread}, clean])
        assert not receipt.passed and receipt.unauditable_rows == 1 and receipt.unread_fields == {"problem": 1}


@pytest.mark.parametrize("column", ["sentence", "title"])
def test_the_mixed_audit_needs_no_text_when_none_is_held_out(column):
    """Groups, digests and licences are all there is to compare, so an unread column is only named."""
    said = ["The birch canoe slid on the smooth planks", "Glue the sheet to the dark blue background"]
    rows = [{"split": s, "group_id": s, "audio_id": s, column: text} for s, text in zip(("train", "dev"), said)]
    digested = [{**row, "pcm_md5": digest * 32} for row, digest in zip(rows, "12")]
    licensed = [{"license": "CC0", column: said[0]}, {"license": "CC0", column: said[1]}]
    lookup = {"train": np.array([13, 5], dtype=np.int16), "dev": np.array([7, 9], dtype=np.int16)}
    for receipt in (
        LeakageGuard().audit_rows(digested),
        LeakageGuard().audit_rows(rows, audio_lookup=lookup),
        LeakageGuard(allowed_licenses={"CC0"}).audit_rows(licensed),
    ):
        assert receipt.passed and receipt.unread_fields == {column: 2}
    bare = LeakageGuard().audit_rows([{column: said[0]}])
    assert not bare.passed and bare.unauditable_rows == 1


@pytest.mark.parametrize(
    "turns",
    [
        [REPLY],
        [{"role": "system", "content": TASK}, REPLY],
        [{"role": "tool", "content": SHORT}, REPLY],
        [_user([{"type": "tool_result", "content": SHORT}]), REPLY],
        [_user([PICTURE]), REPLY],
        [{"role": "user", "parts": [{"inlineData": {"mimeType": "audio/wav", "data": "UklGRg+/=="}}]}, REPLY],
        [{**_user(""), "images": ["scans/page 1.png"]}, REPLY],
        [{**_user([PICTURE]), "name": "Dana Levi", "timestamp": "2023-04-09 00:02:53"}, REPLY],
        [{"role": "customer", "content": [PICTURE]}, REPLY],
        [{"role": "tool", "content": json.dumps({"from": "dana@example.com", "subject": SHORT})}, REPLY],
    ],
    ids=[
        "assistant",
        "system",
        "tool",
        "tool result in a user turn",
        "picture",
        "clip",
        "Ollama picture",
        "picture from a named user",
        "picture from an unknown role",
        "e-mail in a tool result",
    ],
)
def test_a_chat_without_a_question_is_legal(tmp_path, turns):
    row = {"id": "t1", "messages": turns, "source": "Some Corpus"}
    receipt = _audit(tmp_path, [row], [{"id": "e1", "prompt": "Another question"}])
    assert receipt.passed and receipt.unread_fields == {}


@pytest.mark.parametrize(
    "row",
    [
        {"group_id": 0},
        {"group_id": "a", "speaker": "spk_01", "seconds": 3.5, "audio_filepath": "clips/spk_01/0001.wav"},
        {"group_id": "a", "license": "CC BY 4.0", "language": "Modern Standard Arabic", "text": ""},
        {"group_id": "a", "audio_filepath": "clips/door 1.wav", "text": "", "source": "Household noise"},
        {"group_id": "a", "is_nonspeech": True, "text": "", "source": "Household noise"},
        {"group_id": "a", "timestamp": "2023-04-09 00:02:53"},
    ],
    ids=["group only", "labels", "empty text", "silent clip", "nonspeech", "timestamp"],
)
def test_rows_without_text_stay_legal(tmp_path, row):
    assert _audit(tmp_path, [row], [{"group_id": "b"}]).passed
    assert LeakageGuard().audit_rows([row]).passed


def test_a_column_beside_machine_code_is_named(tmp_path):
    """The code is what such a row is compared by, so the other column is no reason to fail."""
    held = {"id": "e1", "raw_hex": "31 c0 c3", "problem": SHORT}
    receipt = _audit(tmp_path, [{"id": "t1", "prompt": "Sort a list of numbers", "response": "ok"}], [held])
    assert receipt.passed and receipt.unauditable_rows == 0 and receipt.unread_fields == {"problem": 1}


# R2-5: text that many eval rows share


WRAPPER = (
    "Synthesize raw 64-bit x86-64 Linux System V ABI machine code implementing the C signature below. Return the "
    "result in rax, keep the callee saved registers and end with ret. Specification:"
)
ASK = "Read the passage below and answer the question about it in one short sentence. Passage:"


@pytest.mark.parametrize("documents,questions,words", [(5, 20, 400), (5, 4, 60), (1, 50, 400)])
def test_a_passage_behind_many_questions_stays_held_out(tmp_path, documents, questions, words):
    passages = [_filler(seed, words) for seed in range(documents)]
    held = [
        {"id": f"d{d}q{q}", "prompt": f"{text} Question {q}?"}
        for d, text in enumerate(passages)
        for q in range(questions)
    ]
    copies = [
        {"id": f"t{d}", "prompt": "Study this text. " + text, "response": "ok"} for d, text in enumerate(passages)
    ]
    receipt = _audit(tmp_path, copies, held)
    assert not receipt.passed and receipt.shingle_hits == documents
    excerpt = " ".join(passages[0].split()[15:45])
    assert _audit(tmp_path, [{"id": "t1", "response": "It says " + excerpt}], held).shingle_hits == 1


def _cloze(seed, words, rows, step):
    """One document per row, each time with another word blanked."""
    prompts = []
    for row in range(rows):
        text = _filler(seed, words).split()
        text[(row * step + 5) % words] = "____ blank"
        prompts.append("Fill in the blank. " + " ".join(text))
    return prompts


@pytest.mark.parametrize("documents,rows,words,step", [(4, 25, 400, 16), (1, 20, 400, 20), (2, 30, 400, 13)])
def test_a_document_that_differs_between_eval_rows_stays_held_out(tmp_path, documents, rows, words, step):
    prompts = [prompt for d in range(documents) for prompt in _cloze(d, words, rows, step)]
    held = [{"id": f"e{i}", "prompt": prompt} for i, prompt in enumerate(prompts)]
    texts = [_filler(d, words) for d in range(documents)]
    asked = [{"id": f"t{i}", "prompt": "Study this text. " + text, "response": "ok"} for i, text in enumerate(texts)]
    system = [{"id": f"s{i}", "system": text, "prompt": "Sum it up", "response": "ok"} for i, text in enumerate(texts)]
    receipt = _audit(tmp_path, asked + system, held)
    assert not receipt.passed and receipt.shingle_hits == 2 * documents
    own = {"id": "t1", "prompt": "Fill in the blank. " + _filler(99, words), "response": "ok"}
    assert _audit(tmp_path, [own], held).passed


@pytest.mark.parametrize("start,length", [(0, 20), (10, 0)], ids=["prefixes", "sliding windows"])
def test_overlapping_cuts_of_a_document_stay_held_out(tmp_path, start, length):
    words = _filler(1, 400).split()
    cuts = [words[start * i : start * i + (length * (i + 1) or 200)] for i in range(20)]
    held = [{"id": f"e{i}", "prompt": " ".join(cut)} for i, cut in enumerate(cuts)]
    copied = {"id": "t1", "prompt": "Study this text. " + " ".join(words[60:180]), "response": "ok"}
    receipt = _audit(tmp_path, [copied], held)
    assert not receipt.passed and receipt.shingle_hits == 1


def test_a_prompt_wrapper_is_allowed_and_counted(tmp_path):
    held = [{"id": f"e{i}", "prompt": f"{WRAPPER} {_filler(i, 15)}"} for i in range(10)]
    train = [{"id": f"t{i}", "prompt": f"{WRAPPER} {_filler(100 + i, 15)}", "response": "ok"} for i in range(3)]
    receipt = _audit(tmp_path, [*train, {"id": "t9", "prompt": TASK, "response": "ok"}], held)
    assert receipt.passed and receipt.boilerplate_only_rows == 3
    leaked = {"id": "t9", "prompt": f"{WRAPPER} {_filler(4, 15)}", "response": "ok"}
    receipt = _audit(tmp_path, [*train, leaked], held)
    assert receipt.shingle_hits == 1 and receipt.boilerplate_only_rows == 3


@pytest.mark.parametrize("ask", [ASK, WRAPPER, "Read the passage below and answer the question about it. Passage:"])
def test_a_wrapper_around_a_shared_passage_is_still_a_wrapper(tmp_path, ask):
    """A span can hold eleven words of the wrapper and the one word that opens or closes a passage."""

    def prompt(first, seed, last, question):
        after = "Answer in the same language as the passage and keep it short. Question:"
        return f"{ask} {first} {_filler(seed, 80)} {last}. {after} {_filler(question, 8)}"

    ends = [("The", "it"), ("In", "then"), ("When", "again"), ("A", "there"), ("No", "this")]
    held = [
        {"id": f"d{d}q{q}", "prompt": prompt(first, d, last, 1000 + 10 * d + q)}
        for d, (first, last) in enumerate(ends)
        for q in range(4)
    ]
    train = [{"id": f"t{d}", "prompt": prompt(a, 50 + d, b, 60 + d), "response": "ok"} for d, (a, b) in enumerate(ends)]
    own = _audit(tmp_path, train, held)
    assert own.passed and own.boilerplate_only_rows == 5
    copied = _audit(tmp_path, [{"id": "t1", "prompt": "Study this text. " + _filler(2, 80), "response": "ok"}], held)
    assert not copied.passed and copied.shingle_hits == 1


@pytest.mark.parametrize("answer_words", [1, 30])
def test_repeated_samples_of_a_task_are_no_wrapper(tmp_path, answer_words):
    tasks = [_filler(seed, 25) for seed in range(4)]
    held = [
        {"id": f"{t}-{sample}", "prompt": task, "response": _filler(100 + 10 * t + sample, answer_words)}
        for t, task in enumerate(tasks)
        for sample in range(8)
    ]
    leaked = {"id": "t1", "prompt": "Solve this. " + tasks[0], "response": "ok"}
    receipt = _audit(tmp_path, [leaked], held)
    assert not receipt.passed and receipt.shingle_hits == 1
    copied = {"id": "t1", "prompt": "Solve this", "response": held[9]["response"]}
    assert _audit(tmp_path, [copied], held).shingle_hits == (answer_words == 30)


SIGNED = "Which two people signed the agreement in the text below and in which year did they sign it?"


@pytest.mark.parametrize(
    "source",
    [
        lambda i: {"question": SIGNED, "context": _filler(i, 60)},
        lambda i: {"question": SIGNED, "system": _filler(i, 60)},
        lambda i: {"messages": [{"role": "system", "content": _filler(i, 60)}, _user(SIGNED)]},
        lambda i: {"question": SIGNED, "image": f"scan{i}.png"},
        lambda i: {"question": SIGNED, "audio": f"clip{i}.wav", "answer": "Two"},
        lambda i: {"messages": [_user([{"type": "image", "image": f"{i}.png"}, {"type": "text", "text": SIGNED}])]},
    ],
    ids=["context", "system", "system turn", "picture", "clip", "picture in a turn"],
)
def test_one_question_about_many_documents_is_a_wrapper(tmp_path, source):
    held = [{"id": f"e{i}", **source(i)} for i in range(20)]
    own = {"id": "t1", "prompt": f"{SIGNED} {_filler(50, 60)}", "response": "ok"}
    receipt = _audit(tmp_path, [own], held)
    assert receipt.passed and receipt.boilerplate_only_rows == 1
    document = _filler(3, 60)
    copied = {"id": "t1", "prompt": f"{SIGNED} {document}", "response": "ok"}
    assert _audit(tmp_path, [copied], held).shingle_hits == (document in json.dumps(held))


def test_answers_under_one_system_prompt_are_separate_rows(tmp_path):
    system = _filler(1, 60)
    held = [{"id": f"e{i}", "system": system, "response": f"{WRAPPER} {_filler(100 + i, 15)}"} for i in range(20)]
    own = {"id": "t1", "prompt": f"{system} Go on", "response": f"{WRAPPER} {_filler(7, 15)}"}
    receipt = _audit(tmp_path, [own], held)
    assert receipt.passed and receipt.boilerplate_only_rows == 1
    assert _audit(tmp_path, [{**own, "response": held[4]["response"]}], held).shingle_hits == 1


def test_many_recordings_of_a_transcript_are_no_wrapper(tmp_path):
    held = [{"id": f"{s}-{v}", "audio": f"{s}-{v}.wav", "text": _filler(s, 25)} for s in range(4) for v in range(8)]
    leaked = {"id": "t1", "prompt": "Read this aloud. " + _filler(2, 25), "response": "ok"}
    assert _audit(tmp_path, [leaked], held).shingle_hits == 1


# Review of 30 December: text that comes with a question is not the question. Agent and retrieval rows of one pipeline
# share tool output, and rows of one template share a column, so ordinary splits were refused.


def _agent(ask, wrote, seen, reply):
    return {"messages": [_user(ask), _tool_call(json.dumps({"text": wrote})), {"role": "tool", "content": seen}, _said(reply)]}


def _said(text):
    return {"role": "assistant", "content": text}


HEADER = _filler(901, 80)
CONTEXTS = {
    "column of every row": lambda i: {"prompt": _filler(i, 30), "response": _filler(-i, 20), "rubric": HEADER},
    "column of few rows": lambda i: {"prompt": _filler(i, 30), "response": "ok", "style": _filler(800 + i % 9, 60)},
    "tool output of every row": lambda i: _agent(_filler(i, 30), "ls", HEADER, _filler(-i, 20)),
    "documents of one pool": lambda i: _agent(_filler(i, 15), "search", _filler(700 + i % 20, 80), _filler(-i, 20)),
    "file read and written": lambda i: _agent(_filler(i, 30), *(("ls", HEADER) if i % 2 else (HEADER, "done")), "ok"),
}


@pytest.mark.parametrize("name", CONTEXTS)
@pytest.mark.parametrize("held_rows", [5, 50])
def test_context_on_both_sides_is_no_leak(tmp_path, name, held_rows):
    row = CONTEXTS[name]
    held = [{"id": f"e{i}", **row(i)} for i in range(1, held_rows + 1)]
    train = [{"id": f"t{i}", **row(i)} for i in range(100, 160)]
    receipt = _audit(tmp_path, train, held)
    assert receipt.passed and receipt.shingle_hits == 0
    shared = {text for i in range(1, held_rows + 1) for text in _context(row(i))}
    assert receipt.boilerplate_only_rows == sum(not shared.isdisjoint(_context(row(i))) for i in range(100, 160)) > 0
    # The question and the answer are still held out, wherever a training row has them.
    for leaked in (held[1].get("prompt") or held[1]["messages"][0]["content"], _filler(-2, 20)):
        if leaked in json.dumps(held):
            copy = {"id": "t1", **_agent("List the files", "ls", "You asked: " + leaked, "ok")}
            assert _audit(tmp_path, [copy], held).shingle_hits == 1


def _context(row):
    texts = [row.get("rubric"), row.get("style")]
    for turn in row.get("messages", ()):
        if turn["role"] == "tool":
            texts.append(turn["content"])
        for call in turn.get("tool_calls", ()):
            texts.append(json.loads(call["function"]["arguments"])["text"])
    return {text for text in texts if text and len(text.split()) >= 12}


def test_a_column_that_tells_questions_apart_is_part_of_them(tmp_path):
    ask = "Solve the problem below."
    held = [{"id": f"e{i}", "prompt": ask, "problem": _filler(i, 40), "rubric": HEADER} for i in range(1, 31)]
    own = {"id": "t1", "prompt": "Solve it.", "problem": _filler(99, 40), "rubric": HEADER, "response": "ok"}
    assert _audit(tmp_path, [own], held).passed
    receipt = _audit(tmp_path, [{**own, "problem": held[3]["problem"]}], held)
    assert not receipt.passed and receipt.shingle_hits == 1


def test_a_column_of_an_eval_row_is_held_out_from_questions_and_answers(tmp_path):
    held = [{"id": f"e{i}", "question": _filler(i, 15), "context": _filler(500 + i // 5, 80)} for i in range(50)]
    document = _filler(503, 80)
    for train in ({"text": document}, {"prompt": "Sum it up", "response": document}):
        assert _audit(tmp_path, [{"id": "t1", **train}], held).shingle_hits == 1
    own = {"id": "t1", "question": _filler(99, 15), "context": document, "answer": "ok"}
    receipt = _audit(tmp_path, [own], held)
    assert receipt.passed and receipt.boilerplate_only_rows == 1


# A turn or a column that most eval questions have alike is no question, so other rows of the same task set can train.

ONE_TASK = "Sum up the message and keep every number in it."
SAME_TURN = {
    "instruction": lambda i: {"instruction": ONE_TASK, "input": _filler(i, 9), "output": "ok"},
    "later turn": lambda i: {"messages": [_user(_filler(i, 9)), REPLY, _user("Thanks, now shorten it"), REPLY]},
    "picture": lambda i: {"question": ONE_TASK, "image": f"scan{i}.png", "answer": "ok"},
    "machine code": lambda i: {"prompt": ONE_TASK, "raw_hex": f"{i:08x}" * 8, "response": "ok"},
    "named content": lambda i: {"prompt": ONE_TASK, "spec_text": _filler(i, 9), "response": "ok"},
}


@pytest.mark.parametrize("name", SAME_TURN)
def test_a_turn_that_most_eval_questions_share_is_their_wrapper(tmp_path, name):
    row = SAME_TURN[name]
    held = [{"id": f"e{i}", **row(i)} for i in range(20)]
    train = [{"id": f"t{i}", **row(100 + i)} for i in range(5)]
    receipt = _audit(tmp_path, train, held)
    assert receipt.passed and receipt.boilerplate_only_rows == 5
    copied = _audit(tmp_path, [*train, {"id": "t9", **row(3)}], held)
    assert not copied.passed and copied.exact_text_hits == 1
    # Half of the questions is not most of them, and a handful of questions says nothing.
    others = [{"id": f"o{i}", "prompt": _filler(500 + i, 9), "response": "ok"} for i in range(20)]
    assert _audit(tmp_path, train, held + others).exact_text_hits == 5
    assert _audit(tmp_path, train, held[:7]).exact_text_hits == 5


def test_a_question_with_nothing_beside_it_stays_held_out(tmp_path):
    held = [{"id": f"e{i}", "instruction": ONE_TASK, "input": _filler(i, 9) if i else "", "output": "ok"} for i in range(20)]
    own = {"id": "t1", "instruction": ONE_TASK, "input": _filler(100, 9), "output": "ok"}
    assert _audit(tmp_path, [own], held).passed
    assert _audit(tmp_path, [{**own, "input": ""}], held).exact_text_hits == 1


def test_rows_without_a_question_are_not_the_same_question(tmp_path):
    held = [{"id": f"e{i}", "messages": [_said(_filler(i, 9))]} for i in range(9)]
    own = {"id": "t1", "messages": [_said(_filler(100, 9))]}
    assert _audit(tmp_path, [own], held).passed


def test_many_samples_of_one_question_are_no_wrapper(tmp_path):
    held = [{"id": f"e{i}", "prompt": SHORT, "response": _filler(i, 9), "judge_notes": _filler(-i, 30)} for i in range(20)]
    assert _audit(tmp_path, [{"id": "t1", "prompt": SHORT, "response": "Paris"}], held).exact_text_hits == 1


ASKS = [_filler(900 + i, 8) for i in range(12)]
NAMED = {
    "input": lambda i: {"instruction": ASKS[i % 12], "input": _filler(i, 9), "output": "ok"},
    "context": lambda i: {"question": ASKS[i % 12], "context": _filler(i, 9), "answer": "ok"},
    "image": lambda i: {"question": ASKS[i % 12], "image": f"scan{i}.png", "answer": "ok"},
}


@pytest.mark.parametrize("field", NAMED)
def test_naming_the_field_compares_that_column_and_the_whole_question(tmp_path, field):
    row = NAMED[field]
    held = [{"id": f"e{i}", **row(i)} for i in range(18)]  # Six of the twelve texts come with one row alone.
    train = [{"id": f"t{i}", **row(100 + i)} for i in range(12)]
    refused = _audit(tmp_path, train, held)
    assert not refused.passed and refused.exact_text_hits == 12
    receipt = _audit(tmp_path, train, held, audit_field=field)
    assert receipt.passed and receipt.boilerplate_only_rows == 12
    copied = _audit(tmp_path, [*train, {"id": "t9", **row(3)}], held, audit_field=field)
    assert not copied.passed and copied.exact_text_hits == 1


def test_naming_the_field_still_compares_the_prompt_of_a_row_without_it(tmp_path):
    held = [{"id": f"e{i}", "prompt": f"{ONE_TASK} {_filler(i, 5)}", "task": _filler(i, 5)} for i in range(10)]
    copied = {"id": "t1", "prompt": held[4]["prompt"], "response": "ok"}
    assert _audit(tmp_path, [copied], held, audit_field="task").exact_text_hits == 1
    split = {"id": "t2", "instruction": ONE_TASK, "input": held[4]["task"], "output": "ok"}
    assert _audit(tmp_path, [split], held, audit_field="task").exact_text_hits == 1
    # An eval row without the column is compared as ever, also with rows that have it.
    bare = [*held, {"id": "e99", "prompt": SHORT}]
    asked = {"id": "t3", "prompt": SHORT, "task": _filler(77, 5), "response": "ok"}
    assert _audit(tmp_path, [asked], bare, audit_field="task").exact_text_hits == 1


@pytest.mark.parametrize("key", ["audio", "audio_id", "audio_filepath"])
def test_a_clip_without_a_digest_is_not_certified_under_any_name(key):
    rows = [{"id": i, key: "clip.wav", "text": f"words {i}", "split": split} for i, split in enumerate(("train", "test"))]
    assert LeakageGuard().audit_rows(rows).invalid_audio_hashes == 2


# R2-10: rows without a single word


CLEAN = {"prompt": "A normal prompt", "response": "ok"}


def test_a_scene_break_does_not_stop_the_calibration_check(tmp_path):
    book = tmp_path / "book.txt"
    book.write_text("The first paragraph of a calibration book.\n\n* * *\n\nThe second paragraph.\n", encoding="utf-8")
    texts = calib.read_texts(book)
    receipt = calib.check_disjoint(texts, ["A held-out paragraph about something else.", "* * *"])
    assert receipt.passed and len(texts) == 3
    with pytest.raises(ValueError, match="overlap"):
        calib.check_disjoint([*texts, TASK], ["* * *", TASK])


@pytest.mark.parametrize(
    "row", [{"text": "* * *"}, {"prompt": "\U0001f600", "response": "\U0001f44d"}, {"prompt": "...", "response": "?!"}]
)
def test_a_wordless_row_has_nothing_to_compare(tmp_path, row):
    held = {"prompt": "Another question"}
    for train, evals in (([CLEAN, row], [held]), ([CLEAN], [held, row])):
        receipt = _audit(tmp_path, train, evals)
        assert receipt.passed and receipt.total_rows == len(train)


@pytest.mark.parametrize("rows", [[], [{}], [{"text": " "}], [{"text": "* * *"}], [CLEAN, {}], [CLEAN, {"text": None}]])
def test_a_file_still_needs_text_or_a_group(tmp_path, rows):
    for train, evals in ((rows, [CLEAN]), ([CLEAN], rows)):
        with pytest.raises(ValueError, match="audit"):
            _audit(tmp_path, train, evals)


# R2-9: train and eval rows audited together


PCM = np.array([13, -2400, 38, 400], dtype=np.int16)
CLIP = {"group_id": "spk1", "pcm_md5": "1" * 32}


def test_the_same_clip_on_both_sides_without_a_digest_is_not_certified():
    receipt = LeakageGuard().audit_rows([{"split": "fit", "audio_id": "utt1"}, {"split": "dev", "audio_id": "utt1"}])
    assert not receipt.passed and receipt.invalid_audio_hashes == 2


@pytest.mark.parametrize("hashed", ["fit", "dev"])
def test_a_lookup_must_cover_both_sides(hashed):
    rows = [{"split": side, "group_id": side, "audio_id": side, "text": f"{side} words"} for side in ("fit", "dev")]
    receipt = LeakageGuard().audit_rows(rows, audio_lookup={hashed: PCM})
    assert not receipt.passed and receipt.invalid_audio_hashes == 1
    receipt = LeakageGuard().audit_rows(rows, audio_lookup={"fit": PCM, "dev": PCM})
    assert receipt.pcm_md5_hits == 1 and receipt.invalid_audio_hashes == 0
    assert LeakageGuard().audit_rows(rows, audio_lookup={"fit": PCM, "dev": PCM[::-1]}).passed


@pytest.mark.parametrize(
    "label", [{}, {"role": "assistant"}, {"split": "train-clean-100"}, {"split": "other"}, {"role": "user", "split": ""}]
)
def test_every_row_that_is_not_held_out_counts_as_training(label):
    for rows in ([{**label, **CLIP}, {"split": "dev", **CLIP}], [{"split": "dev", **CLIP}, {**label, **CLIP}]):
        receipt = LeakageGuard().audit_rows(rows)
        assert not receipt.passed
        assert receipt.train_val_group_overlap == receipt.pcm_md5_hits == 1


def test_an_audio_object_is_no_lookup_key():
    row = {"split": "fit", "audio": {"path": "a.flac"}, "text": "hello there"}
    receipt = LeakageGuard().audit_rows([row], audio_lookup={"a.flac": PCM})
    assert not receipt.passed and receipt.invalid_audio_hashes == 1


def test_audio_without_a_digest_is_fine_when_no_audio_is_held_out():
    clip = {"split": "fit", "audio_id": "utt1", "text": "hello there"}
    for other in ({"split": "fit", "audio_id": "utt2", "pcm_md5": "2" * 32}, {"split": "dev", "text": "another text"}):
        assert LeakageGuard().audit_rows([clip, other]).passed
    bare = LeakageGuard().audit_rows([{"split": "fit", "audio_id": "utt1"}])
    assert not bare.passed and bare.unauditable_rows == 1
