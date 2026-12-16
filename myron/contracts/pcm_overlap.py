"""Optional exact overlap checks for mono 16 kHz PCM16.

Look for byte-identical spans after cropping, shifting or joining recordings.
Keep source groups and whole-clip checks. A match can be a shared sound, and a
miss cannot establish independence. There is no protection against lossy
re-encoding, gain changes, resampling or other signal transformations here.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict

import numpy as np

_RATE = 16_000
_SPAN = 8_000
_WIDTH = _RATE - _SPAN + 1
_BLOCK = 8 * _WIDTH


class UnsupportedPCMOverlap(ValueError):
    """Cannot complete this comparison. Never treat this as a negative."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"Unable to check PCM overlap ({reason})")


def _mono(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    if type(sample_rate) is not int or sample_rate != _RATE:
        raise ValueError("Expected 16 kHz mono PCM16")
    if np.ma.isMaskedArray(samples) or not isinstance(samples, np.ndarray):
        raise ValueError("Expected a PCM16 ndarray")
    pcm = np.asarray(samples)
    if (
        pcm.ndim != 1
        or pcm.size == 0
        or pcm.dtype.kind != "i"
        or pcm.dtype.itemsize != 2
    ):
        raise ValueError("Expected nonempty mono signed PCM16")
    return pcm


def _positions(pcm: np.ndarray, start: int, stop: int) -> np.ndarray:
    """Winners for one disjoint block of adjacent one-second windows."""
    center = start + _SPAN // 2
    size = stop - start + _WIDTH - 1
    steps = np.abs(np.diff(pcm[center - 1 : center + size].astype(np.int32)))
    # Maximize the step, then the starting position. Index is local to the block.
    packed = np.zeros(((size + _WIDTH - 1) // _WIDTH) * _WIDTH, dtype=np.uint64)
    packed[:size] = (steps.astype(np.uint64) << 32) | np.arange(size, dtype=np.uint64)
    # A width-long window is one row suffix plus the next row prefix.
    rows = packed.reshape(-1, _WIDTH)
    prefix = np.maximum.accumulate(rows, axis=1).ravel()
    suffix = np.maximum.accumulate(rows[:, ::-1], axis=1)[:, ::-1].ravel()
    winners = np.maximum(suffix[: stop - start], prefix[_WIDTH - 1 : size])
    winners = winners[winners >= 1 << 32]
    if not len(winners):
        return np.empty(0, dtype=np.int64)
    unique = winners[np.r_[True, winners[1:] != winners[:-1]]]
    return (unique & 0xFFFFFFFF).astype(np.int64) + start


def _span(pcm: np.ndarray, pos: int) -> memoryview:
    data = np.ascontiguousarray(pcm[pos : pos + _SPAN], dtype="<i2")
    return memoryview(data).cast("B")


def _digest(pcm: np.ndarray, pos: int) -> bytes:
    return hashlib.sha256(_span(pcm, pos)).digest()


def _marks(pcm: np.ndarray) -> tuple[tuple[int, bytes], ...]:
    if len(pcm) < _RATE:
        raise UnsupportedPCMOverlap("short")
    limit = 64 * ((len(pcm) + _RATE - 1) // _RATE)
    count = len(pcm) - _RATE + 1
    offsets: list[int] = []
    for start in range(0, count, _BLOCK):
        for pos in _positions(pcm, start, min(start + _BLOCK, count)).tolist():
            if not offsets or pos != offsets[-1]:
                if len(offsets) >= limit:
                    raise UnsupportedPCMOverlap("dense")
                offsets.append(pos)
    if not offsets:
        raise UnsupportedPCMOverlap("inactive")
    return tuple((pos, _digest(pcm, pos)) for pos in offsets)


def pcm16_landmarks(
    samples: np.ndarray, *, sample_rate: int
) -> tuple[tuple[int, bytes], ...]:
    """Return private candidate keys as (start frame, SHA-256 of 8,000 frames).

    Winnow with the greatest absolute central sample change, latest on ties.
    Identical one-second regions with a change in the middle half select a
    common span in supported clips. Index the digest temporarily, then verify
    candidates with pcm16_overlap_offsets. Do not log the keys.

    UnsupportedPCMOverlap reasons are short (under a second), inactive (no
    positive central change) and dense (over 64 positions per started second).
    """
    return _marks(_mono(samples, sample_rate))


def pcm16_overlap_offsets(
    left: np.ndarray, right: np.ndarray, *, sample_rate: int
) -> tuple[int, ...]:
    """Return distinct signed offsets, right frame minus left, in sorted order.

    Supply stable original signed int16 mono arrays at the same declared rate.
    Each returned offset has at least one byte-verified common half second.
    Empty means no evidence from the selected spans. In addition to the single
    clip limits, raise UnsupportedPCMOverlap("budget") if repeated keys require
    more than max(4096, 4 * total landmark count) comparisons. Never return
    partial results on an unsupported input.
    """
    a = _mono(left, sample_rate)
    b = _mono(right, sample_rate)
    first = _marks(a)
    second = _marks(b)
    postings: dict[bytes, list[int]] = defaultdict(list)
    for pos, key in first:
        postings[key].append(pos)
    limit = max(4096, 4 * (len(first) + len(second)))
    if sum(len(postings.get(key, ())) for _, key in second) > limit:
        raise UnsupportedPCMOverlap("budget")
    offsets = set()
    for q, key in second:
        if key not in postings:
            continue
        dest = _span(b, q)
        for p in postings[key]:
            if q - p not in offsets and _span(a, p) == dest:
                offsets.add(q - p)
    return tuple(sorted(offsets))
