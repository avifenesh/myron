"""PR 14 follow-up tests, tether group."""

from __future__ import annotations


class _Tok:
    chat_template = "T"


def test_pr14_tether_tok_cache_key_tracks_row_content():
    from myron.tether import train as tt

    base = [{"id": "r1", "turns": [{"user": "hi", "assistant_content": "a"}]}]
    k = tt.tok_cache_key(_Tok(), base, 2048)
    # Same ids, re-harvested content.
    changed = [{"id": "r1", "turns": [{"user": "hi", "assistant_content": "b"}]}]
    assert tt.tok_cache_key(_Tok(), changed, 2048) != k
    # Rows without ids.
    a = [{"turns": [{"user": "x", "token_ids": [1, 2, 3]}]}]
    b = [{"turns": [{"user": "x", "token_ids": [1, 2, 4]}]}]
    assert tt.tok_cache_key(_Tok(), a, 2048) != tt.tok_cache_key(_Tok(), b, 2048)
    # Identical content, independent of dict key order; row order matters.
    same = [{"turns": [{"assistant_content": "a", "user": "hi"}], "id": "r1"}]
    assert tt.tok_cache_key(_Tok(), same, 2048) == k
    two = [{"id": "p", "effort": "off"}, {"id": "q", "effort": "high"}]
    assert tt.tok_cache_key(_Tok(), two, 2048) != tt.tok_cache_key(_Tok(), two[::-1], 2048)


def test_pr14_tether_tok_cache_key_tracks_tokenizer_vocab():
    from myron.tether import train as tt

    class V(_Tok):
        def __init__(self, vocab):
            self._v = vocab

        def get_vocab(self):
            return dict(self._v)

    rows = [{"id": "r1"}]
    assert tt.tok_cache_key(V({"a": 0, "b": 1}), rows, 2048) != tt.tok_cache_key(V({"a": 1, "b": 0}), rows, 2048)
    assert tt.tok_cache_key(V({"a": 0, "b": 1}), rows, 2048) == tt.tok_cache_key(V({"b": 1, "a": 0}), rows, 2048)


def _qwen3_tok():
    import os

    import pytest

    tr = pytest.importorskip("transformers")
    hub = pytest.importorskip("huggingface_hub")
    path = hub.try_to_load_from_cache("Qwen/Qwen3-0.6B", "tokenizer.json")
    if not isinstance(path, str):
        pytest.skip("Qwen3-0.6B tokenizer not in the HF cache")
    return tr.AutoTokenizer.from_pretrained(os.path.dirname(path))


def test_pr14_tether_generated_think_tag_renders_once_like_raw_text():
    """Qwen3's generation prompt does not prefill `<think>`: the model generates it, so the harvest ids start
    with it. The ids path must give the same render as the raw-text path, one `<think>` per thinking turn."""
    from myron.tether.train import tokenize_conversation_with_assistant_mask

    tok = _qwen3_tok()
    enc = lambda s: tok(s, add_special_tokens=False)["input_ids"]  # noqa: E731
    ts, te, ie = (tok.convert_tokens_to_ids(x) for x in ("<think>", "</think>", "<|im_end|>"))
    r = ("Two plus two is four. I count two, then two more, and get four. " * 3).strip()
    c = "The answer is four, counted twice over to be sure of it."
    raw = "<think>\n" + r + "\n</think>\n\n" + c
    gen = [ts] + enc("\n" + r + "\n") + [te] + enc("\n\n" + c) + [ie]

    def row(with_ids):
        t = {"assistant_content": c, "assistant_reasoning": r, "assistant_raw": raw, "finish_reason": "stop"}
        if with_ids:
            # The harvest text lost `</think>` (decoded without special tokens); the ids carry the split.
            t = {**t, "token_ids": gen, "assistant_content": "", "assistant_reasoning": r + c}
        return {"effort": "high", "turns": [{"user": "What is 2+2?", **t}, {"user": "And again?", **t}]}

    ids_a, mask_a = tokenize_conversation_with_assistant_mask(tok, row(True), 8192)
    ids_b, mask_b = tokenize_conversation_with_assistant_mask(tok, row(False), 8192)
    assert tok.decode(ids_a).count("<think>") == 1, tok.decode(ids_a)
    assert ids_a == ids_b, (tok.decode(ids_a), tok.decode(ids_b))
    assert mask_a == mask_b
    sup = tok.decode([t for t, m in zip(ids_a, mask_a) if m])
    assert sup.count("<think>") == 1 and r in sup and sup.count(c) == 2, sup


def test_pr14_tether_length_cut_after_think_end_supervises_the_answer():
    """Qwen3 renders `</think>\n\n` before the answer of the last turn. A turn cut by length after `</think>`
    kept its answer unsupervised: only the generated side's leading newlines were stripped before the text
    comparison, so no stream prefix matched."""
    from myron.tether.train import tokenize_conversation_with_assistant_mask

    tok = _qwen3_tok()
    def enc(txt: str) -> list[int]:
        return tok(txt, add_special_tokens=False)["input_ids"]

    think_open = tok.convert_tokens_to_ids("<think>")
    think_end = tok.convert_tokens_to_ids("</think>")
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    reason = "\nThe user asks for the sum of two and two. Adding two to two gives four, a small whole number.\n"
    answer = "The answer is four, because adding two more to two"
    for gen_newlines in ("\n\n", ""):  # the model's own newlines after </think>, or none
        gen1 = [think_open] + enc(reason) + [think_end] + enc(gen_newlines + answer)
        rec = {"effort": "high", "turns": [{"user": "What is 2+2?", "assistant_content": "",
                                            "assistant_reasoning": "", "assistant_raw": "",
                                            "token_ids": gen1, "finish_reason": "length"}]}
        ids, mask = tokenize_conversation_with_assistant_mask(tok, rec, 4096)
        supervised = tok.decode([t for t, m in zip(ids, mask) if m])
        assert answer in supervised, (gen_newlines, supervised)
        assert im_end not in [t for t, m in zip(ids, mask) if m]
