"""Time-synchronous N-best generation for a capped RNN transducer."""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable
from dataclasses import dataclass
from itertools import islice, pairwise

import numpy as np
from numpy.typing import ArrayLike

_Prefix = tuple[int, ...]
_Beam = dict[_Prefix, float]


@dataclass(frozen=True)
class TransducerHypothesis:
    """Token sequence and the log mass of its surviving paths."""

    tokens: _Prefix
    pruned_logprob: float


@dataclass(frozen=True)
class TransducerBeam:
    """Search result. Counts describe callback batches, rows and path merges."""

    hypotheses: tuple[TransducerHypothesis, ...]
    omitted_logprob: float
    calls: int
    joint_rows: int
    merges: int


def _mass(values: np.ndarray) -> float:
    """Reduce a nonempty array in log space, consuming the supplied workspace."""
    peak = float(values.max())
    if peak == -math.inf:
        return peak
    values -= peak
    np.exp(values, out=values)
    return peak + math.log(float(values.sum()))


def _expand(
    scores: np.ndarray, parents: tuple[_Prefix, ...], width: int
) -> tuple[_Beam, float]:
    """Keep at most width finite children. Each child has exactly one parent."""
    flat = scores.ravel()
    vocab = scores.shape[1]
    if width >= flat.size:
        cut = -math.inf
    else:
        cut = float(np.partition(flat, -width)[-width])
    selected = []
    for i in np.flatnonzero(flat > cut):
        row, token = divmod(int(i), vocab)
        selected.append((parents[row] + (token,), float(flat[i]), int(i)))
    if cut > -math.inf:
        # A parent's prefix can itself prefix another parent. In a tie,
        # the order of complete children need not match flattened row order.
        room = width - len(selected)
        ties = np.flatnonzero(flat == cut)
        if ties.size <= room:
            for pos in ties:
                row, token = divmod(int(pos), vocab)
                selected.append((parents[row] + (token,), cut, int(pos)))
        else:

            def tied_row(r: int):
                for j in np.flatnonzero(scores[r] == cut):
                    yield parents[r] + (int(j),), cut, r * vocab + int(j)

            ordered = heapq.merge(*(tied_row(i) for i in range(len(parents))))
            selected.extend(islice(ordered, room))
    selected.sort(key=lambda x: (-x[1], x[0]))
    for _, _, i in selected:
        flat[i] = -math.inf
    return {key: value for key, value, _ in selected}, _mass(flat)


def _weighted(
    raw: ArrayLike, weights: _Beam, blank: int, vocab: int | None
) -> np.ndarray:
    if np.ma.isMaskedArray(raw):
        raise ValueError("Use -inf for forbidden tokens")
    values = np.asarray(raw)
    if (
        values.ndim != 2
        or values.shape[0] != len(weights)
        or blank >= values.shape[1]
        or (vocab is not None and values.shape[1] != vocab)
        or values.dtype.kind != "f"
    ):
        raise ValueError(
            "Expected floating logits [prefixes, vocabulary] with a fixed blank"
        )
    # The callback may reuse a view or a buffer on the next invocation.
    z = np.array(values, dtype=np.float64, order="C", copy=True)
    peak = z.max(axis=1)
    if not np.isfinite(peak).all():
        raise ValueError("Each row needs a finite logit, with no NaN or +inf")
    z -= peak[:, None]
    # Exclude one maximum so that a very small competing tail is not
    # prematurely rounded away when adding it to one.
    maximum = np.arange(len(weights)), z.argmax(axis=1)
    z[maximum] = -np.inf
    norm = np.log1p(np.exp(z).sum(axis=1))
    z[maximum] = 0.0
    z += (np.fromiter(weights.values(), dtype=np.float64) - norm)[:, None]
    return z


def _can_stop(active: _Beam, arrivals: _Beam, width: int) -> bool:
    """Certify that no remaining path on this frame can affect the survivors."""
    if len(arrivals) < width:
        return False
    best = max(active.values())
    if sum(v > best for v in arrivals.values()) < width:
        return False

    # A future arrival can be reached only from a prefix of its tokens.
    # Forbid collisions with *all* arrivals and between live subtrees.
    # Lexical order puts each prefix immediately before its first extension.
    # Keep duplicates: a blank may have already delivered a live prefix.
    for p, q in pairwise(sorted((*active, *arrivals))):
        if p in active and q[: len(p)] == p:
            return False
    # Each remaining destination has just one possible suffix and terminal
    # blank or forced advance. Its weight cannot exceed its live parent's.
    return True


def asr_transducer_beam_search(
    frames: int,
    logits: Callable[[int, tuple[_Prefix, ...]], ArrayLike],
    *,
    blank_id: int,
    beam_size: int,
    max_symbols_per_frame: int,
    early_stop: bool = False,
) -> TransducerBeam:
    """Generate candidates using a time-synchronous, forced-advance beam.

    logits(t, prefixes) returns real floating logits [len(prefixes), V]
    for frame t and a batch of complete token prefixes, including the
    empty tuple. Use -inf for forbidden choices. The distribution must
    depend only on t and the prefix. Frames and token IDs start at zero.

    A blank advances the frame. The Kth label on one frame also advances
    immediately, without paying a blank. K is max_symbols_per_frame.
    At each depth keep the best beam_size nonblank extensions globally.
    At the frame boundary, merge all arrivals with identical tokens
    before pruning to beam_size. Scores sort descending, ties by token
    tuple ascending. Even width one can differ from greedy decoding.

    pruned_logprob sums surviving paths only. For full sequence scores,
    recompute candidates with asr_transducer_logprob and the same K.
    omitted_logprob counts all discarded path mass, including paths
    leading to a retained sequence. It is -inf if nothing was pruned.
    No length normalization or terminal bonus is applied.

    With early_stop=True, skip callback rows only when no remaining
    path on this frame can enter or alter the top beam_size arrivals.
    The full mass of each skipped parent counts toward omitted_logprob.
    Its reduction order may change. Counts reflect actual work. Skipped
    rows are never queried or validated, so do not rely on callback
    side effects. The default evaluates the full surviving beam.
    """
    if any(
        type(x) is not int or x < 1 for x in (frames, beam_size, max_symbols_per_frame)
    ):
        raise ValueError(
            "Expected positive integer frame count, beam size and symbol limit"
        )
    if type(blank_id) is not int or blank_id < 0:
        raise ValueError("blank_id must be a nonnegative integer")
    if type(early_stop) is not bool:
        raise TypeError("early_stop must be a bool")
    if not callable(logits):
        raise TypeError("logits must be callable")

    beam: _Beam = {(): 0.0}
    omitted = -math.inf
    calls = rows = merges = 0
    vocab = None
    for t in range(frames):
        arrivals: _Beam = {}
        for depth in range(max_symbols_per_frame):
            parents = tuple(beam)
            raw = logits(t, parents)
            calls += 1
            rows += len(beam)
            try:
                with np.errstate(invalid="raise", over="raise", under="ignore"):
                    z = _weighted(raw, beam, blank_id, vocab)
                    vocab = z.shape[1]
                    for parent, value in zip(parents, z[:, blank_id], strict=True):
                        if value != -math.inf:
                            if parent in arrivals:
                                merges += 1
                                value = np.logaddexp(arrivals[parent], value)
                            arrivals[parent] = float(value)
                    z[:, blank_id] = -math.inf
                    last = depth + 1 == max_symbols_per_frame
                    if last:
                        # Fold even a low-ranked final arc into its earlier
                        # blank arrival before selecting the best new children.
                        index = {p: i for i, p in enumerate(parents)}
                        for child, old in arrivals.items():
                            if not child or (i := index.get(child[:-1])) is None:
                                continue
                            j = child[-1]
                            if z[i, j] != -math.inf:
                                arrivals[child] = float(np.logaddexp(old, z[i, j]))
                                z[i, j] = -math.inf
                                merges += 1
                    beam, lost = _expand(z, parents, beam_size)
                    omitted = float(np.logaddexp(omitted, lost))
            except (FloatingPointError, OverflowError) as e:
                raise ValueError("Score outside the float64 range") from e
            if last:
                arrivals.update(beam)
            if not beam:
                break
            if early_stop and not last and _can_stop(beam, arrivals, beam_size):
                # Every descendant must advance by the cap. Charge the whole
                # subtree once, including any otherwise pruned interior arcs.
                with np.errstate(under="ignore"):
                    for value in beam.values():
                        omitted = float(np.logaddexp(omitted, value))
                break
        ranked = sorted(arrivals.items(), key=lambda pair: (-pair[1], pair[0]))
        beam = dict(ranked[:beam_size])
        with np.errstate(under="ignore"):
            for _, value in ranked[beam_size:]:
                omitted = float(np.logaddexp(omitted, value))
    return TransducerBeam(
        tuple(TransducerHypothesis(p, v) for p, v in beam.items()),
        omitted,
        calls,
        rows,
        merges,
    )
