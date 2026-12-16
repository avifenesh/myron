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


def _exact_exits(
    row: list[int], start: list[int], alternatives: _Choices, hyp: _Words
) -> None:
    """Allow a zero-cost jump only for a complete contiguous reading."""
    for phrase in alternatives:
        length = len(phrase)
        for j in range(length, len(hyp) + 1):
            i = j - length
            if start[i] < row[j] and hyp[i:j] == phrase:
                row[j] = start[i]

    # Any landing can be followed by insertions, even at the very end of
    # the reference. Never use a landing to start a second reading here.
    for j in range(1, len(row)):
        row[j] = min(row[j], row[j - 1] + 1)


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

    def edit_count(
        self, hypothesis: Sequence[str], *, exact_alternatives: bool = False
    ) -> int:
        """Minimum uncapped word edits over whole reference paths.

        By default all readings allow ordinary edits. With exact_alternatives
        only the original words allow edits. An extra reading must match in
        full to avoid e.g. discounting silence with a shorter spelling.

        O((1 + hypothesis length) * (1 + graph word count)) time, one
        hypothesis-sized working row plus a constant number of scratch rows.
        """
        if type(exact_alternatives) is not bool:
            raise TypeError("exact_alternatives must be a bool")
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
            if exact_alternatives:
                _exact_exits(row, start, choices[1:], hyp)
                continue
            for other in choices[1:]:
                branch = start.copy()
                _advance(branch, other, hyp)
                row = list(map(min, row, branch))
        return row[-1]
