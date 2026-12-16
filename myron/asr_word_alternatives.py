"""Unit-cost word edits over explicitly annotated reference spans.

The graph is a concatenation of choices. All paths are reference spellings.
Hypotheses are ordinary token sequences, with no implicit folding or rewriting.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

_Words = tuple[str, ...]
_Choices = tuple[_Words, ...]


def _check_sequence(value: object) -> None:
    if isinstance(value, (str, bytes, bytearray)) or not isinstance(value, Sequence):
        raise TypeError("expected a sequence, not a string, bytes or iterator")


def _words(tokens: Sequence[str]) -> _Words:
    _check_sequence(tokens)
    words = tuple(tokens)
    if any(not isinstance(w, str) or not w.strip() for w in words):
        raise ValueError("word tokens must be nonempty strings")
    return words


@dataclass(frozen=True)
class WordAlternatives:
    """Allowed extra readings of reference word indices [start, end).

    Indices are zero-based, after tokenization. Supply each reading as an
    already-tokenized sequence. The original reading is always included.
    """

    start: int
    end: int
    variants: Sequence[Sequence[str]]

    def __post_init__(self) -> None:
        if type(self.start) is not int or type(self.end) is not int:
            raise TypeError("span endpoints must be integers")
        if not 0 <= self.start < self.end:
            raise ValueError("word span must be nonempty with a nonnegative start")
        _check_sequence(self.variants)
        variants = tuple(_words(v) for v in self.variants)
        if not variants or not all(variants):
            raise ValueError("expected at least one reading and no empty readings")
        object.__setattr__(self, "variants", variants)


def _advance(row: list[int], words: _Words, hyp: _Words) -> None:
    """Extend one private frontier by a complete word sequence."""
    for word in words:
        diagonal = row[0]
        row[0] += 1
        for j, token in enumerate(hyp, 1):
            above = row[j]
            row[j] = min(diagonal + (word != token), above + 1, row[j - 1] + 1)
            diagonal = above


class WordReference:
    """Reusable word network with explicit, sorted, nonoverlapping spans.

    For example, WordReference(["sunrise", "sunrise"],
    [WordAlternatives(0, 1, [["sun", "rise"]])]) allows splitting only
    the first occurrence. Spellings are exact and scoped to the reference.
    """

    def __init__(
        self, words: Sequence[str], alternatives: Sequence[WordAlternatives] = ()
    ) -> None:
        ref = _words(words)
        _check_sequence(alternatives)
        blocks: list[_Choices] = []
        cursor = 0
        for span in alternatives:
            if not isinstance(span, WordAlternatives):
                raise TypeError("expected WordAlternatives")
            if span.start < cursor or span.end > len(ref):
                raise ValueError("word spans must be ordered, disjoint and in range")
            if cursor < span.start:
                blocks.append((ref[cursor : span.start],))
            original = ref[span.start : span.end]
            blocks.append(tuple(dict.fromkeys((original, *span.variants))))
            cursor = span.end
        if cursor < len(ref):
            blocks.append((ref[cursor:],))
        self._blocks = tuple(blocks)

    def edit_count(self, hypothesis: Sequence[str]) -> int:
        """Minimum uncapped word edits over whole reference paths.

        O((1 + hypothesis length) * (1 + graph word count)) time, one
        hypothesis-sized working row plus a constant number of scratch rows.
        """
        hyp = _words(hypothesis)
        row = list(range(len(hyp) + 1))
        for choices in self._blocks:
            if len(choices) == 1:
                _advance(row, choices[0], hyp)
                continue
            # Every path starts at the same costs for all hypothesis prefixes.
            # Rejoin only at the far boundary, never within a phrase.
            start = row.copy()
            _advance(row, choices[0], hyp)
            for other in choices[1:]:
                branch = start.copy()
                _advance(branch, other, hyp)
                row = list(map(min, row, branch))
        return row[-1]
