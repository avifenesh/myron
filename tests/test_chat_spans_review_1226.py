"""Assistant span alignment: eval CoT stub, merged header whitespace, bad-row skipping, tool calls (Qwen3)."""

from __future__ import annotations

import warnings

import pytest


@pytest.fixture(scope="module")
def qtok():
    tr = pytest.importorskip("transformers")
    try:
        return tr.AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"Qwen3 tokenizer unavailable: {exc}")


def _supervised_runs(tok, ids, labels):
    runs, cur = [], []
    for t, lab in zip(ids, labels):
        if lab != -100:
            cur.append(t)
        elif cur:
            runs.append(tok.decode(cur))
            cur = []
    if cur:
        runs.append(tok.decode(cur))
    return runs


STUB_ROW = {
    "id": "stub",
    "messages": [
        {"role": "user", "content": "2+2?"},
        {"role": "assistant", "content": "<think>\nadd them\n</think>\n\n4"},
        {"role": "user", "content": "3+3?"},
        {"role": "assistant", "content": "6"},
    ],
}


@pytest.mark.parametrize("kw", [{}, {"enable_thinking": True}, {"enable_thinking": False}])
def test_eval_cot_stub_masks_the_rendered_empty_think_block(qtok, kw):
    # Qwen3 rewrites the stub "<think>\n</think>\n" as "<think>\n\n</think>\n\n"; it must still be masked.
    from myron.data import tokenize_chat_dataset

    ex = tokenize_chat_dataset(qtok, [STUB_ROW], eval_cot_stub=True, chat_template_kwargs=kw)[0]
    assert _supervised_runs(qtok, ex.input_ids, ex.labels)[-1] == "6<|im_end|>\n"


LEADING_WS_ROW = {
    "id": "leading_ws",
    "messages": [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "\n\nindented answer"},
        {"role": "user", "content": "y"},
        {"role": "assistant", "content": " space-led"},
    ],
}


@pytest.mark.parametrize("kw", [{}, {"enable_thinking": False}])
def test_header_newline_merged_with_leading_content_whitespace(qtok, kw):
    # The header's "\n" and the content's "\n\n" tokenize as one "\n\n\n" token in the full render.
    from myron.data import assistant_token_spans

    ids, spans = assistant_token_spans(qtok, LEADING_WS_ROW["messages"], chat_template_kwargs=kw, row_id="leading_ws")
    texts = [qtok.decode(ids[s:e]) for s, e in spans]
    assert len(texts) == 2
    assert "indented answer<|im_end|>\n" in texts[0] and "<|im_start|>" not in texts[0]
    assert texts[1].endswith("space-led<|im_end|>\n") and "<|im_start|>" not in texts[1]


def test_a_row_that_raises_is_skipped_and_counted(qtok, monkeypatch):
    import myron.data as md

    real = md.assistant_token_spans

    def flaky(tok, msgs, **kw):
        if kw.get("row_id") == "bad":
            raise ValueError("row 'bad': cannot align")
        return real(tok, msgs, **kw)

    monkeypatch.setattr(md, "assistant_token_spans", flaky)
    rows = [{"id": "bad", "prompt": "a", "response": "b"}, {"id": "good", "prompt": "Hi", "response": "Hello"}]
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = md.tokenize_chat_dataset(qtok, rows)
    assert [e.row_id for e in out] == ["good"]
    assert [r[0] for r in out.skipped_rows] == ["bad"]
    assert any("skipped 1/2" in str(w.message) for w in rec)


def test_tool_calls_reach_the_template_and_are_supervised(qtok):
    from myron.data import tokenize_chat_dataset

    row = {
        "id": "tool",
        "messages": [
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}]},
            {"role": "tool", "content": "{\"temp\": 18}", "tool_call_id": "c1"},
            {"role": "assistant", "content": "It is 18C in Paris."},
        ],
    }
    ex = tokenize_chat_dataset(qtok, [row])[0]
    runs = _supervised_runs(qtok, ex.input_ids, ex.labels)
    assert len(runs) == 2
    assert "<tool_call>" in runs[0] and "get_weather" in runs[0] and "Paris" in runs[0], runs[0]
    assert runs[0].endswith("</tool_call><|im_end|>\n")
    assert "None" not in qtok.decode(ex.input_ids)
