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

