"""Independent joint projections for transducer candidate generation."""

from __future__ import annotations

from collections.abc import Callable
from typing import Generic, TypeVar

import numpy as np

_S = TypeVar("_S")


def _array(value: np.ndarray, source: str) -> np.ndarray:
    if not isinstance(value, np.ndarray) or np.ma.isMaskedArray(value):
        raise TypeError(f"{source} must return a NumPy array, using -inf for masks")
    value = np.asarray(value)
    if value.dtype.kind != "f" or value.itemsize not in (2, 4, 8):
        raise TypeError(f"{source} needs a float16, float32 or float64 dtype")
    return value


def _validate(values: np.ndarray, source: str) -> None:
    if not np.isfinite(values.max(axis=1)).all():
        raise ValueError(f"{source} needs a finite logit per row, with no NaN or +inf")


class TransducerJoint(Generic[_S]):
    """Supply this as the joint callback of TransducerStateScorer.

    scalar(t, state) must evaluate a single state independently, returning
    a NumPy vector of vocabulary logits. Each row is copied before calling
    the model again, so the callback can reuse its output buffer. The
    result is an owned [len(states), vocab] matrix in request order.

    If provided, batch_joint(t, states) also runs on every request, even
    a singleton. Its matrix must match the scalar snapshots byte for byte
    in logical row order. This checks the observed requests only. It costs
    both evaluations and raises on drift instead of choosing a fallback.
    No batch output is retained or returned.

    Use one instance per search with a fixed, nonempty vocabulary and
    float16, float32 or float64 NumPy dtype. Convert backend tensors to
    host arrays explicitly. Differences lost before conversion cannot be
    detected. Use -inf for forbidden labels. Treat states as immutable
    and use the scorer's fingerprint to check them. scalar_rows and
    batch_calls count attempted callback invocations, including failures.
    """

    def __init__(
        self,
        scalar: Callable[[int, _S], np.ndarray],
        *,
        batch_joint: Callable[[int, tuple[_S, ...]], np.ndarray] | None = None,
    ) -> None:
        if not callable(scalar):
            raise TypeError("scalar must be callable")
        if batch_joint is not None and not callable(batch_joint):
            raise TypeError("batch_joint must be callable")
        self._scalar = scalar
        self._batch = batch_joint
        self._vocab: int | None = None
        self._dtype: np.dtype | None = None
        self._busy = False
        self.scalar_rows = self.batch_calls = 0

    def _rows(self, t: int, states: tuple[_S, ...]) -> np.ndarray:
        result = None
        for i, state in enumerate(states):
            self.scalar_rows += 1
            row = _array(self._scalar(t, state), "scalar")
            if (
                row.ndim != 1
                or not row.size
                or (self._vocab is not None and row.size != self._vocab)
            ):
                raise ValueError("scalar shape must be a fixed nonempty [vocab]")
            if self._dtype is not None and row.dtype != self._dtype:
                raise TypeError("scalar dtype changed")
            if result is None:
                self._vocab, self._dtype = row.size, row.dtype
                result = np.empty((len(states), row.size), dtype=row.dtype)
            np.copyto(result[i], row, casting="no")
        assert result is not None  # Empty requests are rejected before the loop.
        _validate(result, "scalar")
        return result

    def __call__(self, t: int, states: tuple[_S, ...]) -> np.ndarray:
        if self._busy:
            raise RuntimeError("Cannot reenter a joint callback")
        if type(t) is not int or t < 0:
            raise ValueError("Expected a nonnegative frame index")
        if type(states) is not tuple or not states:
            raise ValueError("Expected a nonempty tuple of states")
        self._busy = True
        try:
            result = self._rows(t, states)
            if self._batch is not None:
                self.batch_calls += 1
                batch = _array(self._batch(t, states), "batch_joint")
                if batch.shape != result.shape:
                    raise ValueError("batch_joint shape differs from scalar rows")
                if batch.dtype != result.dtype:
                    raise TypeError("batch_joint dtype differs from scalar rows")
                _validate(batch, "batch_joint")
                # Logical values compare equal for +0 and -0. Compare their
                # actual encodings, even for strided or column-major results.
                packed = np.ascontiguousarray(batch)
                if not np.array_equal(packed.view(np.uint8), result.view(np.uint8)):
                    raise ValueError("batch_joint logits differ from scalar rows")
            return result
        finally:
            self._busy = False
