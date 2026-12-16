"""Forward scores for fixed RNN-T label sequences, with NumPy as the only dependency."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _matrix(x: ArrayLike) -> tuple[np.ndarray, float]:
    if np.ma.isMaskedArray(x):
        raise ValueError("Supply log probabilities, using -inf for impossible edges")
    try:
        a = np.asarray(x)
        if a.ndim != 2 or a.dtype.kind not in "fiu":
            raise ValueError("Expected a real matrix of log probabilities")
        eps = float(np.finfo(a.dtype).eps) if a.dtype.kind == "f" else 0.0
        return np.asarray(a, dtype=np.float64), eps
    except (TypeError, OverflowError) as exc:
        raise ValueError("Expected a real matrix of log probabilities") from exc


def _ordinary(blank: np.ndarray, label: np.ndarray) -> float:
    frames, prefixes = blank.shape
    state = np.full(prefixes, -np.inf)
    state[0] = 0.0
    # Each transition increases t + u by one. Reversing the frame axis
    # gives views of each such diagonal in increasing prefix order.
    blanks, labels = blank[::-1], label[::-1]
    for offset in range(1 - frames, prefixes):
        start = max(0, offset)
        b = blanks.diagonal(offset)
        y = labels.diagonal(offset)
        # Read the label sources before advancing those states by blank.
        emitted = state[start : start + y.size] + y
        state[start : start + b.size] += b
        dest = state[start + 1 : start + 1 + y.size]
        np.logaddexp(dest, emitted, out=dest)
    return float(state[-1])


def _bounded(blank: np.ndarray, label: np.ndarray, cap: int) -> float:
    frames, prefixes = blank.shape
    if prefixes - 1 > frames * cap:
        return -np.inf
    state = np.full(prefixes, -np.inf)
    state[0] = 0.0
    for b, y in zip(blank, label, strict=True):
        # Arrival at this frame with each prefix. Zero labels pay a blank.
        advanced = state + b
        emitted = state
        for k in range(1, cap + 1):
            # emitted[j] now represents j -> j+k on this frame.
            emitted = emitted[:-1] + y[k - 1 :]
            path = emitted if k == cap else emitted + b[k:]
            np.logaddexp(advanced[k:], path, out=advanced[k:])
        state = advanced
    return float(state[-1])


def asr_transducer_logprob(
    blank_logp: ArrayLike,
    label_logp: ArrayLike,
    *,
    max_symbols_per_frame: int | None = None,
) -> float:
    """Sum alignment probabilities in log space for one fixed token sequence.

    At frame t after u labels, blank_logp[t, u] is the natural log probability
    of blank. label_logp[t, u] is for the next requested nonblank label.
    Supply normalized transitions with shapes [T, U+1] and [T, U]. Omitted
    vocabulary items can carry remaining mass. Use -inf for impossible edges.
    T must be positive. U may be zero.

    By default every frame ends with a blank, including the last frame.
    A positive cap K advances time immediately after the Kth label on a
    frame, with no additional blank cost. Shorter runs still need blank.
    Use this only for a decoder with that forced advancement rule.

    Returns a Python float, or -inf for an unreachable sequence. This sums
    paths for the supplied tokenization, without length normalization.
    Computation uses float64 and O(U+1) working space after input conversion.
    No model calls, gradient tracking or accelerator runtime are required.
    """
    cap = max_symbols_per_frame
    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError("max_symbols_per_frame must be a positive integer or None")
    try:
        with np.errstate(over="raise", invalid="raise", under="ignore"):
            blank, b_eps = _matrix(blank_logp)
            label, y_eps = _matrix(label_logp)
            frames, prefixes = blank.shape
            if frames < 1 or label.shape != (frames, prefixes - 1):
                raise ValueError("Expected [T,U+1] blanks and [T,U] labels with T >= 1")
            # Allow the two selected edges to sum to one up to input rounding.
            tolerance = max(1e-12, 2 * max(b_eps, y_eps))
            for b, y in zip(blank, label, strict=True):
                if not ((b <= 0).all() and (y <= 0).all()):
                    raise ValueError(
                        "Expected nonpositive log probabilities without NaNs"
                    )
                if (np.logaddexp(b[:-1], y) > tolerance).any():
                    raise ValueError(
                        "Blank and label probabilities cannot sum above one"
                    )
            if cap is None or cap >= prefixes:
                return _ordinary(blank, label)
            return _bounded(blank, label, cap)
    except FloatingPointError as exc:
        raise ValueError("Log probability outside the float64 range") from exc
