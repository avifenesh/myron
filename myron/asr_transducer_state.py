"""Per-utterance predictor state for asr_transducer_beam_search."""

from __future__ import annotations

from collections.abc import Callable
from typing import Generic, TypeVar

from numpy.typing import ArrayLike

_S = TypeVar("_S")
_Prefix = tuple[int, ...]


class TransducerStateScorer(Generic[_S]):
    """Adapt an incremental predictor to the beam's logits callback.

    Pass a fresh scorer as the second argument of asr_transducer_beam_search
    for each utterance. initial() gives the empty-prefix state. step(token,
    parent) gives the state after one nonblank label. Include any projection
    needed by joint(t, states), which returns [len(states), vocab] logits
    in request order. The beam validates the logits. Treat states as immutable,
    even when several children have the same parent. Do not share the scorer
    between threads or searches. Drop it or call close() after use.

    batch_step(tokens, parents) optionally replaces step for cache misses.
    It must return a tuple of independent states in the same order. To check
    a backend, supply fingerprint(state) returning deterministic nonempty
    bytes covering *all* tensors (including shape, dtype and recurrent
    history). This checks inputs for mutation and compares each batched row
    with a scalar transition. It costs extra evaluations and cannot validate
    an incomplete fingerprint or the model's joint function.

    With beam size B and symbol cap K, at most B*(K+1) cache entries remain
    after a call. A boundary can temporarily materialize B more states. These
    counts exclude model workspaces and the variable size of keys and states.
    predictor_rows includes the initial state, and excludes scalar checks.
    cache_hits counts requested states already present. batch_calls counts
    actual calls to batch_step. peak_states measures retained cache entries.
    """

    def __init__(
        self,
        initial: Callable[[], _S],
        step: Callable[[int, _S], _S],
        joint: Callable[[int, tuple[_S, ...]], ArrayLike],
        *,
        batch_step: Callable[[tuple[int, ...], tuple[_S, ...]], tuple[_S, ...]]
        | None = None,
        fingerprint: Callable[[_S], bytes] | None = None,
    ) -> None:
        for name, fn in (("initial", initial), ("step", step), ("joint", joint)):
            if not callable(fn):
                raise TypeError(f"{name} must be callable")
        for name, fn in (("batch_step", batch_step), ("fingerprint", fingerprint)):
            if fn is not None and not callable(fn):
                raise TypeError(f"{name} must be callable")
        self._initial = initial
        self._step = step
        self._joint = joint
        self._batch = batch_step
        self._fingerprint = fingerprint
        self._states: dict[_Prefix, _S] = {}
        self._keys: dict[_Prefix, bytes] = {}
        self._seen: set[_Prefix] = set()
        self._last: set[_Prefix] = set()
        self._frame = -1
        self._busy = self._closed = False
        self.predictor_rows = self.cache_hits = self.batch_calls = self.peak_states = 0

    def close(self) -> None:
        """Release cached states. The scorer cannot be restarted."""
        if self._busy:
            raise RuntimeError("Cannot close a scorer inside its callback")
        self._closed = True
        self._states.clear()
        self._keys.clear()
        self._seen.clear()
        self._last.clear()

    def _key(self, state: _S) -> bytes:
        assert self._fingerprint is not None
        key = self._fingerprint(state)
        if type(key) is not bytes or not key:
            raise TypeError("fingerprint must return nonempty bytes")
        return key

    def _check(self, prefixes: tuple[_Prefix, ...]) -> None:
        if self._fingerprint is not None:
            for p in prefixes:
                if self._key(self._states[p]) != self._keys[p]:
                    raise ValueError("Predictor state mutated")

    def _extend(self, missing: tuple[_Prefix, ...]) -> None:
        parent_keys = tuple(p[:-1] for p in missing)
        self._check(parent_keys)
        parents = tuple(self._states[p] for p in parent_keys)
        tokens = tuple(p[-1] for p in missing)
        if self._batch is None:
            for p, token, parent in zip(missing, tokens, parents, strict=True):
                self._states[p] = child = self._step(token, parent)
                if self._fingerprint is not None:
                    self._keys[p] = self._key(child)
        else:
            if self._fingerprint is not None:
                for p, token, parent in zip(missing, tokens, parents, strict=True):
                    self._keys[p] = self._key(self._step(token, parent))
                self._check(parent_keys)
            children = self._batch(tokens, parents)
            if type(children) is not tuple or len(children) != len(missing):
                raise ValueError(
                    "batch_step must return a tuple with one state per token"
                )
            self.batch_calls += 1
            for p, child in zip(missing, children, strict=True):
                if self._fingerprint is not None and self._key(child) != self._keys[p]:
                    raise ValueError("Batched state differs from scalar transition")
                self._states[p] = child
        self._check(parent_keys)
        self.predictor_rows += len(missing)

    def _advance(self, t: int, ps: tuple[_Prefix, ...]) -> None:
        if type(t) is not int or t < 0 or t not in (self._frame, self._frame + 1):
            raise ValueError("Expected consecutive frames starting at zero")
        if (
            type(ps) is not tuple
            or not ps
            or any(
                type(p) is not tuple or any(type(i) is not int or i < 0 for i in p)
                for p in ps
            )
        ):
            raise ValueError("Expected a nonempty tuple of token ID tuples")
        current = set(ps)
        if len(current) != len(ps):
            raise ValueError("Duplicate prefixes")
        if self._frame == -1:
            if ps != ((),):
                raise ValueError("Expected the empty prefix alone at startup")
            self._states[()] = root = self._initial()
            if self._fingerprint is not None:
                self._keys[()] = self._key(root)
            self.predictor_rows = 1
        else:
            boundary = t != self._frame
            for p in ps:
                # A blank can arrive from any queried depth. A forced
                # child can only come from the last queried depth.
                if boundary and p in self._seen:
                    continue
                if not p or p[:-1] not in self._last:
                    raise ValueError("Missing parent in previous beam")
            missing = tuple(p for p in ps if p not in self._states)
            if missing:
                self._extend(missing)
            self.cache_hits += len(ps) - len(missing)
            if boundary:
                # Materialize cap children before evicting the old frame.
                # A surviving shorter prefix can generate a parent again.
                keep = current | {p[:-1] for p in ps if p}
                self._states = {p: s for p, s in self._states.items() if p in keep}
                if self._fingerprint is not None:
                    self._keys = {p: self._keys[p] for p in self._states}
                self._seen.clear()
        self._seen.update(current)
        self._last = current
        self._frame = t
        self.peak_states = max(self.peak_states, len(self._states))

    def __call__(self, t: int, prefixes: tuple[_Prefix, ...]) -> ArrayLike:
        if self._busy or self._closed:
            raise RuntimeError("Scorer is busy or closed")
        self._busy = True
        try:
            self._advance(t, prefixes)
            self._check(prefixes)
            logits = self._joint(t, tuple(self._states[p] for p in prefixes))
            self._check(prefixes)
            return logits
        except BaseException:
            self._busy = False
            self.close()
            raise
        finally:
            self._busy = False
