"""Tether conversation tokenization against the Qwen4 tokenizer-compat chat template."""

from __future__ import annotations

import os

import pytest


@pytest.fixture(scope="module")
def q4tok():
    tr = pytest.importorskip("transformers")
    hub = pytest.importorskip("huggingface_hub")
    path = hub.try_to_load_from_cache("Qwen/Qwen4-35B-A3B", "tokenizer-compat/tokenizer.json")
    if not isinstance(path, str):
        pytest.skip("Qwen4 tokenizer-compat files not in the HF cache")
    return tr.AutoTokenizer.from_pretrained(os.path.dirname(path))


R1 = "Two plus two is four. I count two, then two more, and get four. " * 3
R2 = "Three plus three is six, by the same counting as before. " * 3
C2 = "The answer is six. Counting three and three more gives six. "


def _low_effort_row():
    # Shaped like the harvest rows: reasoning in `assistant_reasoning`, `assistant_raw` with the harvester's
    # `<think>\n` prefix. Turn 1 was cut inside its reasoning, so its content is empty.
    return {
        "id": "low_2turn",
        "effort": "low",
        "system": "",
        "turns": [
            {
                "user": "What is 2+2? Explain the counting.",
                "assistant_content": "",
                "assistant_reasoning": R1.strip(),
                "assistant_raw": "<think>\n" + R1.strip(),
                "finish_reason": "length",
            },
            {
                "user": "And 3+3?",
                "assistant_content": C2.strip(),
                "assistant_reasoning": R2.strip(),
                "assistant_raw": "<think>\n" + R2.strip() + "\n</think>\n\n" + C2.strip(),
                "finish_reason": "stop",
            },
        ],
    }


def _template_ids(tok, msgs, **kw):
    out = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False, **kw)
    if hasattr(out, "input_ids") or isinstance(out, dict):
        out = out["input_ids"]
    return [int(x) for x in out]


def test_low_effort_stream_is_the_template_render_with_reasoning_supervised(q4tok):
    from myron.tether.train import tokenize_conversation_with_assistant_mask

    rec = _low_effort_row()
    out = tokenize_conversation_with_assistant_mask(q4tok, rec, 8192)
    assert out is not None, "a turn with empty content but reasoning must stay valid"
    ids, mask = out

    msgs = [
        {"role": "user", "content": rec["turns"][0]["user"]},
        {"role": "assistant", "content": "", "reasoning_content": R1.strip()},
        {"role": "user", "content": rec["turns"][1]["user"]},
        {"role": "assistant", "content": C2.strip(), "reasoning_content": R2.strip()},
    ]
    assert ids == _template_ids(q4tok, msgs, enable_thinking=True, reasoning_effort="low")

    sup = q4tok.decode([t for t, m in zip(ids, mask) if m])
    assert R1.strip() in sup and R2.strip() in sup and C2.strip() in sup, sup
    assert "<think>" not in sup  # the template prefills <think>; it is not generated
    assert "2+2" not in sup and "3+3" not in sup and "<|im_start|>" not in sup, sup


def test_off_effort_stream_unchanged(q4tok):
    from myron.tether.train import tokenize_conversation_with_assistant_mask

    rec = {
        "effort": "off",
        "turns": [
            {"user": "Hi, introduce yourself.", "assistant_content": "Hello, I am an assistant. " * 4,
             "assistant_reasoning": "", "assistant_raw": "Hello, I am an assistant. " * 4},
            {"user": "Thanks!", "assistant_content": "You are welcome, ask anything. " * 4,
             "assistant_reasoning": "", "assistant_raw": "You are welcome, ask anything. " * 4},
        ],
    }
    ids, mask = tokenize_conversation_with_assistant_mask(q4tok, rec, 8192)
    msgs = []
    for t in rec["turns"]:
        msgs += [{"role": "user", "content": t["user"]}, {"role": "assistant", "content": t["assistant_content"]}]
    assert ids == _template_ids(q4tok, msgs, enable_thinking=False)
    sup = q4tok.decode([t for t, m in zip(ids, mask) if m])
    assert "</think>" not in sup and "Thanks!" not in sup


def test_low_effort_reasoning_comes_from_generated_ids_when_text_lost_think_end(q4tok):
    """Harvest text was decoded without special tokens: `</think>` vanished, the answer sits inside
    `assistant_reasoning` and `assistant_content` is empty. The generated ids still carry the split."""
    from myron.tether.train import tokenize_conversation_with_assistant_mask

    def enc(txt):
        return q4tok(txt, add_special_tokens=False)["input_ids"]

    think_end = q4tok.convert_tokens_to_ids("</think>")
    im_end = q4tok.convert_tokens_to_ids("<|im_end|>")
    r1, c1 = R1.strip(), "Four."
    r2, c2 = R2.strip(), C2.strip()
    rec = {
        "effort": "low",
        "turns": [
            {"user": "What is 2+2?", "assistant_content": "", "assistant_reasoning": r1 + c1,
             "assistant_raw": "<think>\n" + r1 + c1, "token_ids": enc(r1) + [think_end] + enc(c1) + [im_end]},
            {"user": "And 3+3?", "assistant_content": "", "assistant_reasoning": r2 + c2,
             "assistant_raw": "<think>\n" + r2 + c2, "token_ids": enc(r2) + [think_end] + enc(c2) + [im_end]},
        ],
    }
    ids, mask = tokenize_conversation_with_assistant_mask(q4tok, rec, 8192)
    msgs = [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": c1, "reasoning_content": r1},
        {"role": "user", "content": "And 3+3?"},
        {"role": "assistant", "content": c2, "reasoning_content": r2},
    ]
    assert ids == _template_ids(q4tok, msgs, enable_thinking=True, reasoning_effort="low")
    for t in rec["turns"]:
        g = t["token_ids"]
        pos = next(i for i in range(len(ids) - len(g) + 1) if ids[i : i + len(g)] == g)
        assert all(mask[pos : pos + len(g)])  # every generated token, </think> and <|im_end|> included


def _turn_region(tok, ids, mask, user_text_after):
    """Supervised ids of the first assistant turn and the ids from its first supervised token to the next user turn."""
    first = mask.index(True)
    im_start = tok.convert_tokens_to_ids("<|im_start|>")
    nxt = ids.index(im_start, first)
    return [t for t, m in zip(ids[first:nxt], mask[first:nxt]) if m], ids[first:nxt], mask[first:nxt]


def _cut_rows(q4tok, gen1):
    im_end = q4tok.convert_tokens_to_ids("<|im_end|>")
    think_end = q4tok.convert_tokens_to_ids("</think>")
    enc = lambda txt: q4tok(txt, add_special_tokens=False)["input_ids"]  # noqa: E731
    r2, c2 = R2.strip(), C2.strip()
    return {
        "effort": "low",
        "turns": [
            {"user": "What is 2+2?", "assistant_content": "", "assistant_reasoning": "", "assistant_raw": "",
             "token_ids": gen1, "finish_reason": "length"},
            {"user": "And 3+3?", "assistant_content": "", "assistant_reasoning": "", "assistant_raw": "",
             "token_ids": enc(r2) + [think_end] + enc(c2) + [im_end], "finish_reason": "stop"},
        ],
    }


def test_cut_low_effort_turn_supervises_only_generated_tokens(q4tok):
    """Turn 1 hit max_tokens inside its reasoning, ending in whitespace. The template trims it and appends
    `</think><|im_end|>\\n`: those stay in the context but supervised tokens end at the last generated token."""
    from myron.tether.train import tokenize_conversation_with_assistant_mask

    enc = lambda txt: q4tok(txt, add_special_tokens=False)["input_ids"]  # noqa: E731
    gen1 = enc(R1.strip() + "\n  ")
    rec = _cut_rows(q4tok, gen1)
    ids, mask = tokenize_conversation_with_assistant_mask(q4tok, rec, 8192)
    sup1, region, rmask = _turn_region(q4tok, ids, mask, "And 3+3?")
    assert sup1 == gen1[: len(sup1)] and len(sup1) >= len(enc(R1.strip())) - 1, (sup1[-5:], gen1[-5:])
    unsup_tail = q4tok.decode([t for t, m in zip(region, rmask) if not m])
    assert unsup_tail == "</think><|im_end|>\n", repr(unsup_tail)
    assert "And 3+3?" in q4tok.decode(ids)  # the turn stays in the context for later turns
    assert R2.strip() in q4tok.decode([t for t, m in zip(ids, mask) if m])  # the finished turn is untouched


def test_cut_turn_inside_content_keeps_generated_think_end(q4tok):
    from myron.tether.train import tokenize_conversation_with_assistant_mask

    enc = lambda txt: q4tok(txt, add_special_tokens=False)["input_ids"]  # noqa: E731
    think_end = q4tok.convert_tokens_to_ids("</think>")
    gen1 = enc(R1.strip()) + [think_end] + enc("The answer is four, because ")
    rec = _cut_rows(q4tok, gen1)
    ids, mask = tokenize_conversation_with_assistant_mask(q4tok, rec, 8192)
    sup1, region, rmask = _turn_region(q4tok, ids, mask, "And 3+3?")
    assert sup1 == gen1[: len(sup1)] and think_end in sup1
    assert q4tok.decode([t for t, m in zip(region, rmask) if not m]).endswith("<|im_end|>\n")
    assert q4tok.convert_tokens_to_ids("<|im_end|>") not in sup1


def test_pool_worker_returns_errors_instead_of_raising(monkeypatch):
    from myron.tether import train as tt

    def boom(tok, rec, max_seq_len):
        raise ValueError("row 'x': assistant header not found")

    monkeypatch.setattr(tt, "tokenize_conversation_with_assistant_mask", boom)
    out = tt._run_mp_tok_worker({"id": "x", "turns": []})
    assert out[0] == "__error__" and out[1] == "x"
    good = ([1, 2], [False, True], "prose", 1)
    logs = []
    tokenized, errors = tt.collect_tokenized([good, out, None], 3, log=logs.append)
    assert tokenized == [good] and errors == [("x", out[2])]
    assert any("skipped 1/3" in m for m in logs)


def test_tok_cache_key_tracks_version_and_chat_template(monkeypatch):
    from myron.tether import train as tt

    class T:
        chat_template = "A"

    rows = [{"id": "r1"}, {"id": "r2"}]
    k = tt.tok_cache_key(T(), rows, 2048)
    t2 = T()
    t2.chat_template = "B"
    assert tt.tok_cache_key(t2, rows, 2048) != k
    assert tt.tok_cache_key(T(), rows, 4096) != k
    monkeypatch.setattr(tt, "TOK_CACHE_VERSION", tt.TOK_CACHE_VERSION + "-next")
    assert tt.tok_cache_key(T(), rows, 2048) != k


def test_resume_signature_covers_val_size_and_tok_cache():
    from types import SimpleNamespace

    from myron.tether import train as tt

    args = SimpleNamespace(
        dp_world_size=1, batch_size=6, max_batch_tokens=0, max_seq_len=2048, epochs=2, harvest_glob="g",
        val_size=360, prose_upsample=0.0, deep_turn_upsample=0.0, long_ctx_upsample=0.0,
    )
    sig = tt.tether_resume_signature(args, grad_accum=1, total_steps=10, tok_cache_id="abc")
    assert sig["val_size"] == 360 and sig["tok_cache_id"] == "abc"
