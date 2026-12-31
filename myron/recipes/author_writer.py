"""Author writer: a causal LM with LoRA that learns p(answer | author tag, optional request, optional companions).

A row is a shared prefix, a target and K candidate authors. Its branch under an author is `prefix | author tag | target`,
and S, the branch's score, is the sum of the target's log-probabilities. The loss of a row is

    cross_entropy(beta * S, correct slot) + alpha * (-S[correct slot] / target tokens)

Without beta there is no contrast and only the correct branch runs. Rows are weighted, so that every author can weigh
the same whatever their row count. Rows are packed end to end and attend to themselves only (`signature_varlen`), and
the branches of a row share one copy of its prefix. To name the author of an answer, compare its candidates' scores.
"""

from __future__ import annotations

import contextlib
import hashlib
import heapq
import json
import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from myron.adapters.lora import LoRALinear
from myron.backends.torch_cuda.kernels.chunked_head import chunked_frozen_head_logprobs
from myron.backends.torch_cuda.kernels.fused_decoder import (
    fp8_backward_supported,
    fuse_decoder_layers,
    unfuse_decoder_layers,
)
from myron.backends.torch_cuda.runner import TorchTrainState, adamw_param_groups
from myron.hf import WrappedCausalLM, fit_activation_checkpointing
from myron.protocol import ParityReport, RunConfig, SliceMetric
from myron.recipes.signature_varlen import _Rows, packed_varlen_hidden

# --- Rows ------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AuthorFormat:
    """How a record becomes tokens. Each piece is tokenized on its own, so a target has the same ids in every branch."""

    authors: tuple[str, ...]
    tag: str = "Author: {author}\n"
    request: str = "Request:\n{prompt}\n"
    companions_open: str = "Other replies:\n"
    companion: str = "Reply {n}:\n"
    companion_close: str = "\n"
    max_answer: int = 288
    companions: int = 3
    max_companion: int = 200
    max_companion_block: int = 492


@dataclass(frozen=True, eq=False)
class AuthorRows:
    """B rows with K candidate authors each. The file format is one .npz with these arrays under these names."""

    ctx_ids: np.ndarray  # int32: shared prefixes end to end, without author tag or target
    ctx_offsets: np.ndarray  # int64 [B + 1]
    target_ids: np.ndarray  # int32
    target_offsets: np.ndarray  # int64 [B + 1]
    candidate_id: np.ndarray  # int32 [B, K]: authors, as rows of the tag table
    correct_slot: np.ndarray  # int32 [B]: which candidate wrote the target
    row_weight: np.ndarray  # float32 [B]
    tag_ids: np.ndarray  # int32: the authors' tags end to end
    tag_offsets: np.ndarray  # int64 [authors + 1]

    def __post_init__(self) -> None:
        kinds = dict.fromkeys(("ctx_offsets", "target_offsets", "tag_offsets"), np.int64) | {"row_weight": np.float32}
        for f in fields(self):
            array = np.asarray(getattr(self, f.name))
            kind = kinds.get(f.name, np.int32)
            if kind is not np.float32 and array.size and not np.issubdtype(array.dtype, np.integer):
                raise ValueError(f"{f.name} must hold integers, not {array.dtype}")
            object.__setattr__(self, f.name, array.astype(kind, copy=False))
        n, authors = len(self.correct_slot), len(self.tag_offsets) - 1
        for name, count in (("ctx", n), ("target", n), ("tag", authors)):
            offsets, ids = getattr(self, f"{name}_offsets"), getattr(self, f"{name}_ids")
            if offsets.shape != (count + 1,) or offsets[0] != 0 or offsets[-1] != len(ids):
                raise ValueError(f"{name}_offsets must split {name}_ids into {count} parts")
            if (np.diff(offsets) < (0 if name == "ctx" else 1)).any():
                raise ValueError(f"every {name} needs tokens")
        c = self.candidate_id
        if n < 1 or c.ndim != 2 or len(c) != n or c.min() < 0 or c.max() >= authors:
            raise ValueError(f"candidate_id must be [{n} rows, K] indices into the {authors} tags")
        if (np.diff(np.sort(c, 1), axis=1) == 0).any():
            raise ValueError("a row names the same candidate twice")
        if self.correct_slot.shape != (n,) or self.correct_slot.min() < 0 or self.correct_slot.max() >= c.shape[1]:
            raise ValueError(f"correct_slot must be one of the {c.shape[1]} candidates of each row")
        w = self.row_weight
        if w.shape != (n,) or not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
            raise ValueError("row_weight must be finite, not negative and not all 0")

    def __len__(self) -> int:
        return len(self.correct_slot)

    @property
    def ctx_tokens(self) -> np.ndarray:
        return np.diff(self.ctx_offsets)

    @property
    def target_tokens(self) -> np.ndarray:
        return np.diff(self.target_offsets)

    @property
    def tag_tokens(self) -> np.ndarray:
        return np.diff(self.tag_offsets)

    @property
    def authors(self) -> np.ndarray:
        """The author of every row."""
        return self.candidate_id[np.arange(len(self)), self.correct_slot]

    def ctx(self, i: int) -> np.ndarray:
        return self.ctx_ids[self.ctx_offsets[i] : self.ctx_offsets[i + 1]]

    def target(self, i: int) -> np.ndarray:
        return self.target_ids[self.target_offsets[i] : self.target_offsets[i + 1]]

    def tag(self, author: int) -> np.ndarray:
        return self.tag_ids[self.tag_offsets[author] : self.tag_offsets[author + 1]]

    def branch(self, i: int, author: int) -> np.ndarray:
        return np.concatenate((self.ctx(i), self.tag(author), self.target(i)))

    def take(self, picks: Sequence[int] | np.ndarray) -> AuthorRows:
        """The picked rows."""
        parts = {}
        for name in ("ctx", "target"):
            pieces = [getattr(self, name)(int(i)) for i in picks]
            parts[f"{name}_ids"] = np.concatenate(pieces)
            parts[f"{name}_offsets"] = np.cumsum([0, *map(len, pieces)])
        chosen = {k: getattr(self, k)[picks] for k in ("candidate_id", "correct_slot", "row_weight")}
        return replace(self, **parts, **chosen)

    def sha256(self) -> str:
        digest = hashlib.sha256()
        for f in fields(self):
            array = getattr(self, f.name)
            digest.update(f"{f.name} {array.dtype} {array.shape}".encode())
            digest.update(np.ascontiguousarray(array).tobytes())
        return digest.hexdigest()

    def save(self, path: str | Path) -> None:
        with Path(path).open("wb") as f:
            np.savez(f, **{k.name: getattr(self, k.name) for k in fields(self)})

    @classmethod
    def load(cls, path: str | Path) -> AuthorRows:
        with np.load(path, allow_pickle=False) as z:
            missing = [f.name for f in fields(cls) if f.name not in z.files]
            if missing:
                raise ValueError(f"{path} lacks {missing}")
            return cls(**{f.name: z[f.name] for f in fields(cls)})


def equal_author_weight(authors: Sequence[int] | np.ndarray) -> np.ndarray:
    """Row weights that sum to 1 and give every author that has rows the same total."""
    a = np.asarray(authors)
    counts = np.bincount(a)
    return 1.0 / (counts[a] * np.count_nonzero(counts))


def encode_author_rows(records: Iterable[Mapping[str, Any]], tokenizer: Any, fmt: AuthorFormat) -> AuthorRows:
    """Rows from records `{"author", "answer", "prompt"?, "companions"?, "rivals"?, "weight"?}`.

    `rivals` names the other candidates, as many in every record. A companion block stops before the first companion
    that would not fit. Without weights every author weighs the same.
    """

    def ids(text: str) -> list[int]:
        out = tokenizer.encode(text, add_special_tokens=False)
        return list(getattr(out, "ids", out))

    index = {name: i for i, name in enumerate(fmt.authors)}
    tags = [ids(fmt.tag.format(author=name)) for name in fmt.authors]
    opening, closing = ids(fmt.companions_open), ids(fmt.companion_close)
    prefixes: list[list[int]] = []
    targets: list[list[int]] = []
    candidates: list[list[int]] = []
    weights: list[float | None] = []
    for n, rec in enumerate(records):
        prefix = ids(fmt.request.format(prompt=rec["prompt"])) if rec.get("prompt") else []
        block: list[int] = []
        for j, text in enumerate((rec.get("companions") or ())[: fmt.companions], 1):
            piece = ids(fmt.companion.format(n=j)) + ids(text)[: fmt.max_companion] + closing
            if len(block or opening) + len(piece) > fmt.max_companion_block:
                break
            block = (block or list(opening)) + piece
        prefixes.append(prefix + block)
        targets.append(ids(rec["answer"])[: fmt.max_answer])
        candidates.append([index[name] for name in (rec["author"], *(rec.get("rivals") or ()))])
        if len(candidates[-1]) != len(candidates[0]):
            raise ValueError(f"record {n} has {len(candidates[-1]) - 1} rivals, record 0 has {len(candidates[0]) - 1}")
        weights.append(rec.get("weight"))
    if any(w is None for w in weights) and any(w is not None for w in weights):
        raise ValueError("give a weight to every record or to none")
    given = bool(weights) and weights[0] is not None
    arrays: dict[str, Any] = {}
    for name, parts in (("ctx", prefixes), ("target", targets), ("tag", tags)):
        arrays[f"{name}_ids"] = np.asarray([t for p in parts for t in p], np.int32)
        arrays[f"{name}_offsets"] = np.cumsum([0, *map(len, parts)])
    return AuthorRows(
        candidate_id=np.asarray(candidates, np.int32),
        correct_slot=np.zeros(len(candidates), np.int32),
        row_weight=np.asarray(weights if given else equal_author_weight([c[0] for c in candidates]), np.float32),
        **arrays,
    )


# --- Packing ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class PackPlan:
    """Which units go into which pack. `group` consecutive packs run at the same time and hold about as many tokens."""

    packs: tuple[np.ndarray, ...]
    tokens: np.ndarray
    capacity: int
    group: int

    @property
    def steps(self) -> int:
        return len(self.packs) // self.group

    @property
    def unused_capacity(self) -> float:
        return 1.0 - float(self.tokens.sum()) / (len(self.packs) * self.capacity)

    @property
    def straggler_share(self) -> float:
        """Share of the compute that waits for the largest pack of its group."""
        widest = self.tokens.reshape(-1, self.group).max(1).sum() * self.group
        return 1.0 - float(self.tokens.sum()) / float(widest)


def _first_fit(lengths: np.ndarray, order: np.ndarray, capacity: int) -> list[list[int]]:
    free = np.full(len(lengths), capacity, np.int64)
    packs: list[list[int]] = []
    for i in order:
        # The first pack never used yet always fits, so a search over it and the used ones ends there at the latest.
        k = int(np.argmax(free[: len(packs) + 1] >= lengths[i]))
        if k == len(packs):
            packs.append([])
        packs[k].append(int(i))
        free[k] -= lengths[i]
    return packs


def _even_fit(lengths: np.ndarray, order: np.ndarray, capacity: int, count: int) -> list[list[int]] | None:
    """Each unit into the emptiest of `count` packs, or None when one overflows."""
    heap = [(0, k) for k in range(count)]
    packs: list[list[int]] = [[] for _ in range(count)]
    for i in order:
        used, k = heap[0]
        if used + lengths[i] > capacity:
            return None
        heapq.heapreplace(heap, (used + int(lengths[i]), k))
        packs[k].append(int(i))
    return packs


def plan_packs(
    lengths: Sequence[int] | np.ndarray, capacity: int, group: int = 1, seed: int | Sequence[int] = 0
) -> PackPlan:
    """Pack units of `lengths` tokens into about the fewest packs that a multiple of `group` allows, the same for a
    seed. Seeds are hashed, so two (seed, epoch) pairs that differ give unrelated plans.

    Longest first, but units whose lengths are within a factor of e of each other can trade places. Without that, the
    lengths alone decide which units share a pack, whatever the seed. It takes up to 1.4% more packs on average, by
    the kind of lengths, and one group more at the worst in a small set. The units are spread evenly over the packs when
    that fits, so that every pack takes about the same time. Otherwise the first pack with room takes each of them, and
    packs that hold about as many tokens are grouped.
    """
    lengths = np.asarray(lengths, np.int64)
    if not len(lengths) or lengths.min() < 1 or lengths.max() > capacity:
        raise ValueError(f"units need 1 to {capacity} tokens, got {lengths.min() if len(lengths) else 'none'} to "
                         f"{lengths.max() if len(lengths) else 'none'}")
    if len(lengths) < group:
        raise ValueError(f"{len(lengths)} units cannot fill {group} packs that run at the same time")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(lengths))
    order = order[np.argsort(-(np.log(lengths[order]) + rng.random(len(order))), kind="stable")]
    packs = _first_fit(lengths, order, capacity)
    fewest = max(1, math.ceil(int(lengths.sum()) / capacity))
    most = math.ceil(len(packs) / group) * group
    for count in range(math.ceil(fewest / group) * group, min(most, len(lengths)) + 1, group):
        even = _even_fit(lengths, order, capacity, count)
        if even is not None:
            packs = even
            break
    if len(packs) % group and most > len(lengths):
        raise ValueError(f"{len(lengths)} units cannot fill {most} packs, {group} at the same time, with one or more in "
                         "each. Use fewer cards, less accumulation or more rows")
    while len(packs) % group:  # Halve the pack with the most units.
        big = max(packs, key=len)
        packs.append(big[1::2])
        del big[1::2]
    totals = np.array([lengths[p].sum() for p in packs])
    ranked = np.lexsort((rng.permutation(len(packs)), totals)).reshape(-1, group)
    ranked = rng.permuted(ranked[rng.permutation(len(ranked))], axis=1).reshape(-1)
    return PackPlan(tuple(rng.permutation(packs[k]) for k in ranked), totals[ranked], capacity, group)


def load_plan(path: str | Path, lengths: Sequence[int] | np.ndarray, capacity: int, group: int = 1) -> PackPlan:
    """A plan made elsewhere: `order` holds every row once, `packet_offsets` where each pack begins and ends in it."""
    with np.load(path, allow_pickle=False) as z:
        order, offsets = z["order"].astype(np.int64), z["packet_offsets"].astype(np.int64)
    lengths = np.asarray(lengths, np.int64)
    if not np.array_equal(np.sort(order), np.arange(len(lengths))):
        raise ValueError(f"{path} does not hold every one of the {len(lengths)} rows once")
    if offsets[0] != 0 or offsets[-1] != len(order) or (np.diff(offsets) < 1).any() or (len(offsets) - 1) % group:
        raise ValueError(f"{path} needs packs that cover its order, as many as a multiple of {group}")
    packs = tuple(np.split(order, offsets[1:-1]))
    tokens = np.array([lengths[p].sum() for p in packs])
    if tokens.max() > capacity:
        raise ValueError(f"{path} has a pack of {tokens.max()} tokens, over the {capacity} of a pack")
    return PackPlan(packs, tokens, capacity, group)


@dataclass(frozen=True, eq=False)
class Watch:
    """Packs of rows whose raw scores a run writes down after `steps` steps."""

    kind: str  # "probe": training rows, listed in the packs' order. "held": rows of their own, listed in file order
    digest: str  # SHA-256 of the file it was read from
    steps: frozenset[int]
    rows: AuthorRows
    ranks: tuple[tuple[tuple[int, ...], ...], ...]  # rows of every pack, for every rank

    @property
    def indices(self) -> list[int]:
        return [i for packs in self.ranks for pack in packs for i in pack]


def load_probe(path: str | Path, rows: AuthorRows, steps: Iterable[int] = (0,)) -> Watch:
    """A .json with `ranks`, a list of packs `{"indices": [row, ...]}` for every rank, and `indices`, all of them in
    that order, which point into `rows`."""
    data = Path(path).read_bytes()
    spec = json.loads(data)
    ranks = tuple(tuple(tuple(p["indices"]) for p in packs) for packs in spec["ranks"])
    got = Watch("probe", hashlib.sha256(data).hexdigest(), frozenset(steps), rows, ranks)
    if got.indices != spec["indices"] or not all(0 <= i < len(rows) for i in got.indices):
        raise ValueError(f"{path}: indices must be the packs' rows in order, each a row of the training file")
    return got


def load_held(
    path: str | Path, plan: str | Path | None, capacity: int, steps: Iterable[int] = (0,), share: bool = False
) -> Watch:
    """All rows of a .npz, in the packs of a `load_plan` file or in packs planned here."""
    rows = AuthorRows.load(path)
    lengths = branch_tokens(rows, rows.candidate_id, share)
    packs = (plan_packs(lengths, capacity) if plan is None else load_plan(plan, lengths, capacity)).packs
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return Watch("held", digest, frozenset(steps), rows, tuple((tuple(pack.tolist()),) for pack in packs))


Items = Sequence[tuple[int, tuple[int, ...]]]  # rows, and the authors each one has a branch for


@dataclass(frozen=True)
class PackedBranches:
    """Branches of rows on the device."""

    input_ids: Tensor  # int64 [1, tokens]
    positions: Tensor  # int64 [1, tokens]
    rows: _Rows
    take: Tensor  # int64 [scored]: tokens whose next token is scored, the last ones of every branch
    tail: _Rows  # those tokens as rows of queries
    targets: Tensor  # int64 [scored]
    counts: tuple[int, ...]  # scored tokens of every branch, in order


def collate(rows: AuthorRows, items: Items, device: torch.device, share: bool = True) -> PackedBranches:
    """Pack a branch for every author of every item, without its last token, which predicts nothing.

    With `share` an item's prefix is in the pack once, and each of its branches, now tag and target only, reads the
    prefix's keys and values from there. An item with one author is one plain row either way.
    """
    ids: list[np.ndarray] = []
    positions: list[np.ndarray] = []
    lengths: list[int] = []
    keys: list[np.ndarray] = []
    take: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    readers: list[int] = []  # rows that are branches, not a shared prefix
    part: list[np.ndarray] = []  # of every key: 0 for a row's own token, j + 1 for a prefix token read by branch j
    at = 0

    def add(tokens: np.ndarray, first: int, borrowed: np.ndarray, branch: int) -> None:
        nonlocal at
        ids.append(tokens)
        positions.append(np.arange(first, first + len(tokens)))
        lengths.append(len(tokens))
        keys.append(np.concatenate((borrowed, np.arange(at, at + len(tokens)))))
        part.append(np.concatenate((np.full(len(borrowed), branch + 1), np.zeros(len(tokens), np.int64))))
        at += len(tokens)

    nothing = np.zeros(0, np.int64)
    for i, authors in items:
        prefix, target = rows.ctx(i), rows.target(i)
        borrowed = nothing
        if share and len(prefix) and len(authors) > 1:
            borrowed = np.arange(at, at + len(prefix))
            add(prefix, 0, nothing, 0)
        for j, author in enumerate(authors):
            skip = len(borrowed)
            add(rows.branch(i, author)[skip:-1], skip, borrowed, j)
            readers.append(len(keys) - 1)
            take.append(np.arange(at - len(target), at))
            targets.append(target)

    def put(parts: Sequence[np.ndarray], dtype: type = np.int64) -> Tensor:
        t = torch.from_numpy(np.concatenate(parts).astype(dtype))
        return t.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else t.to(device)

    def splits(sizes: Sequence[int]) -> Tensor:
        return put([np.cumsum([0, *sizes])], np.int32)

    counts = [len(t) for t in targets]
    packed = _Rows(splits(lengths), max(lengths))
    tail = _Rows(splits(counts), max(counts), key_offsets=packed.offsets, key_maximum=packed.maximum)
    if len(readers) < len(keys):
        for spans, chosen in ((packed, range(len(keys))), (tail, readers)):
            sizes = [len(keys[r]) for r in chosen]
            spans.keys, spans.key_offsets, spans.key_maximum = put([keys[r] for r in chosen]), splits(sizes), max(sizes)
            which = np.concatenate([part[r] for r in chosen])
            spans.key_parts = tuple(put([np.flatnonzero(which == p)]) for p in range(which.max() + 1))
    return PackedBranches(put(ids)[None], put(positions)[None], packed, put(take), tail, put(targets), tuple(counts))


LOG_BETA = "author_writer_log_beta"  # the model's parameter for a learned beta


# --- Model -----------------------------------------------------------------------------------------------------------


def target_states(wrapped: WrappedCausalLM, batch: PackedBranches) -> Tensor:
    """Final states [scored, dim] of the tokens that predict a target token, branch after branch."""
    rows = replace(batch.rows, calls=0)
    if "_myron_fused" in wrapped.trunk.layers[-1].__dict__:
        rows.tail = (batch.take, batch.tail)
    states = packed_varlen_hidden(wrapped.trunk, batch.input_ids, batch.positions, rows)
    hidden = states[max(states)][0]
    return hidden.index_select(0, batch.take) if rows.tail is None else hidden


def target_logprobs(wrapped: WrappedCausalLM, batch: PackedBranches, chunk_size: int = 1024) -> tuple[Tensor, ...]:
    """fp32 log-probabilities of the target tokens, one tensor per branch. The logits stay in fp32."""
    hidden = target_states(wrapped, batch)
    lp = chunked_frozen_head_logprobs(
        hidden, wrapped.lm_head_weight, batch.targets, chunk_size=chunk_size, logit_softcap=wrapped.logit_softcap,
        fp32_logits=True,
    )
    return lp.split(batch.counts)


@dataclass(frozen=True)
class GateLimits:
    mean_nats: float = 0.015
    max_nats: float = 0.03
    grad_cosine: float = 0.99
    grad_error: float = 0.15
    loss_error: float = 1e-3


@dataclass(frozen=True)
class WriterParity:
    """The packed pass against every branch as a full sequence of its own through the unfused model in fp32.

    The contrast adds the branches' gradients with weights that cancel, so while the author tags change little its
    gradient is a small difference, and rounding that a likelihood gradient hides shows here.
    """

    mean_nats: float  # difference of the scores per target token, on every row that the gate looks at
    max_nats: float
    grad_cosine: float  # gradient of the loss with respect to the adapters
    grad_error: float
    leak_across: float
    leak_from_future: float
    loss_error: float  # the loss that trains against the reference scores' own, beyond what the scores explain
    grad_rows: int = 0  # rows behind the gradient
    unsteady_rows: int = 0  # rows drawn for the gradient and left out of it, see `steady_reference`
    unsteady_grad_error: float | None = None  # the worst of those rows by the gradient of its likelihood alone
    all_rows_grad_error: float | None = None  # the gradient's error with those rows in it
    four_rows_grad_error: float | None = None  # when the gradient has rows of its own, what the gate's four give
    limits: GateLimits = field(default_factory=GateLimits)

    @property
    def passed(self) -> bool:
        lim = self.limits
        return (
            self.mean_nats <= lim.mean_nats
            and self.max_nats <= lim.max_nats
            and self.grad_cosine >= lim.grad_cosine
            and self.grad_error <= lim.grad_error
            and self.leak_across == 0.0
            and self.leak_from_future == 0.0
            and self.loss_error <= lim.loss_error
            and 3 * self.unsteady_rows <= self.grad_rows
            and (self.unsteady_grad_error is None or self.unsteady_grad_error <= lim.grad_error)
        )


class _RandomAdapters:
    """Give fresh adapters, whose B is all zero, random values in B, so that A has gradients to compare. Put them back
    afterwards. Adapters with a B of their own stay as they are."""

    def __init__(self, model: nn.Module, std: float = 1e-3) -> None:
        b = {n: p for n, p in model.named_parameters() if p.requires_grad and n.endswith("lora_b")}
        self.params = {} if any(bool(p.any()) for p in b.values()) else b
        self.std = std

    def __enter__(self) -> None:
        self.saved = {n: p.detach().clone() for n, p in self.params.items()}
        gen = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for p in self.params.values():
                p.copy_(torch.randn(p.shape, generator=gen).to(p) * self.std)

    def __exit__(self, *_: Any) -> None:
        with torch.no_grad():
            for name, p in self.params.items():
                p.copy_(self.saved[name])


def _adapters(model: nn.Module) -> list[nn.Parameter]:
    return [p for n, p in model.named_parameters() if p.requires_grad and n != LOG_BETA]


def probe_rows(rows: AuthorRows, count: int = 4) -> list[int]:
    """The shortest and the longest row, and rows with and without a prefix."""
    lengths = rows.ctx_tokens + rows.target_tokens
    picks = [int(lengths.argmin()), int(lengths.argmax())]
    picks += [int(np.flatnonzero(m)[0]) for m in (rows.ctx_tokens > 0, rows.ctx_tokens == 0) if m.any()]
    picks += range(min(count, len(rows)))
    return list(dict.fromkeys(picks))[:count]


@contextlib.contextmanager
def _full_precision(model: nn.Module) -> Iterator[None]:
    """Run the model in fp32 and give it its own dtypes back. The way there and back changes no value."""
    tensors = {id(t): t for t in (*model.parameters(), *model.buffers()) if t.is_floating_point()}
    dtypes = {key: t.dtype for key, t in tensors.items()}
    try:
        for t in tensors.values():
            t.data = t.data.float()
        yield
    finally:
        for key, t in tensors.items():
            t.data = t.data.to(dtypes[key])


def _likelihood(recipe: AuthorWriterRecipe, scores: Tensor, items: Items) -> Tensor:
    """Every item's mean loss per token over its branches. Its gradient has no near ties to turn it."""
    sizes = torch.from_numpy(recipe.rows.target_tokens[[i for i, _ in items]]).to(scores)
    return -scores.view(len(items), -1).mean(1) / sizes


def reference_pass(recipe: AuthorWriterRecipe, items: Items, likelihood: bool = False) -> tuple[Tensor, Tensor]:
    """S of every branch as a sequence of its own, in fp32 with plain causal attention and the model's own layers, and
    the adapters' gradient of the items' mean loss, or of `_likelihood`. Call it before the layers are fused."""
    wrapped, rows = recipe.wrapped, recipe.rows
    model = wrapped.model
    branches = [(i, a) for i, authors in items for a in authors]

    def score(i: int, author: int) -> Tensor:
        ids = torch.from_numpy(rows.branch(i, author).astype(np.int64)).to(recipe.device)[None]
        count = len(rows.target(i))
        logits = wrapped.backbone_fn(ids)[0, -count - 1 : -1] @ wrapped.lm_head_weight.detach().t()
        if wrapped.logit_softcap:
            logits = torch.tanh(logits / wrapped.logit_softcap) * wrapped.logit_softcap
        return -torch.nn.functional.cross_entropy(logits, ids[0, -count:], reduction="sum")

    params = _adapters(model)
    total = [torch.zeros_like(p) for p in params]
    with _full_precision(model), _RandomAdapters(model):
        # One branch's graph at a time: first every score, then each gradient times the loss's derivative by S.
        with torch.no_grad():
            scores = torch.stack([score(i, a) for i, a in branches])
        leaf = scores.clone().requires_grad_()
        losses = _likelihood(recipe, leaf, items) if likelihood else recipe.row_losses(leaf, items)[0]
        weights = torch.autograd.grad(losses.mean(), leaf)[0].tolist()
        for (i, a), weight in zip(branches, weights, strict=True):
            torch._foreach_add_(total, torch.autograd.grad(score(i, a), params), alpha=weight)
    return scores.cpu(), torch.cat([t.reshape(-1).cpu() for t in total])


@contextlib.contextmanager
def _rounding_noise(trunk: nn.Module, dtype: torch.dtype, seed: int) -> Iterator[None]:
    """Move what every layer returns by random amounts as small as rounding to `dtype` moves it. The relative size is
    the smallest that rounding has, at the top of a power of two."""
    size = torch.finfo(dtype).eps / 4 / math.sqrt(3)
    gen = torch.Generator(next(trunk.parameters()).device).manual_seed(seed)

    def moved(x: Tensor) -> Tensor:
        return x * (1 + size * torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype))

    def hook(_module: nn.Module, _args: Any, out: Any) -> Any:
        return moved(out) if torch.is_tensor(out) else (moved(out[0]), *out[1:])

    hooks = [layer.register_forward_hook(hook) for layer in trunk.layers]
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


def steady_reference(
    recipe: AuthorWriterRecipe, items: Items, seeds: int = 3
) -> tuple[list[float], Tensor, dict[int, Tensor]]:
    """How far rounding moves the gradient of every item, the reference gradient of the steady ones, and the likelihood
    gradient of each of the others that this rank measured.

    The contrast's gradient of a row can be so sensitive that rounding alone, on any path, turns it. Such a row says
    nothing about the packed pass, and one of them can outweigh the rest of a mean. A row is left out when noise the
    size of the weights' rounding moves its own fp32 reference by more than the gate allows the packed pass, as the
    root mean square over `seeds` draws. A row that is out whatever the next draws give gets no more of them. The packed
    pass has no part in that choice. Ranks share the work. Call it while the layers are not fused.
    """
    import torch.distributed as dist

    model, dtype = recipe.wrapped.model, recipe.wrapped.lm_head_weight.dtype
    ranks = dist.get_world_size() if recipe.world_size > 1 and dist.is_initialized() else 1
    limit, moved, others = recipe.limits.grad_error, {}, {}
    kept = torch.zeros(sum(p.numel() for p in _adapters(model)))
    with _full_precision(model):
        for u in range(dist.get_rank() if ranks > 1 else 0, len(items), ranks):
            grad, moved[u] = reference_pass(recipe, items[u : u + 1])[1], 0.0
            for seed in range(seeds):
                with _rounding_noise(recipe.wrapped.trunk, dtype, seed):
                    move = _agreement(reference_pass(recipe, items[u : u + 1])[1], grad)[1]
                moved[u] = math.hypot(moved[u], move / math.sqrt(seeds))
                if moved[u] > limit:
                    others[u] = reference_pass(recipe, items[u : u + 1], likelihood=True)[1]
                    break
            else:
                kept += grad
    if ranks > 1:
        parts: list[Any] = [None] * ranks
        dist.all_gather_object(parts, moved)
        moved = {u: move for part in parts for u, move in part.items()}
        there = kept.to(recipe.device)
        dist.all_reduce(there)
        kept = there.cpu()
    moves = [moved[u] for u in range(len(items))]
    return moves, kept / max(sum(m <= limit for m in moves), 1), others


def packed_pass(recipe: AuthorWriterRecipe, items: Items, only: int | None = None) -> tuple[Tensor, Tensor]:
    """What `reference_pass` returns, from packs as in training, at the adapters as they are.

    With `only` the gradient is that of the `_likelihood` of `items[only]`, from its place among the others."""
    model = recipe.wrapped.model
    lengths = recipe.unit_lengths()[[i for i, _ in items]]
    scores = torch.full((len(items), len(items[0][1])), math.nan)
    model.zero_grad(set_to_none=True)
    for pack in plan_packs(lengths, recipe.config.max_tokens).packs:
        if only is not None and only not in pack:
            continue
        part = [items[int(u)] for u in pack]
        batch = collate(recipe.rows, part, recipe.device, recipe.config.share_prefix)
        lp = target_logprobs(recipe.wrapped, batch, recipe.config.chunk_size)
        table = torch.stack([t.sum() for t in lp])
        if only is None:
            (recipe.row_losses(table, part)[0].sum() / len(items)).backward()
        else:
            _likelihood(recipe, table, part)[pack.tolist().index(only)].backward()
        scores[torch.from_numpy(pack)] = table.detach().float().cpu().view(len(part), -1)
    grad = torch.cat([p.grad.reshape(-1).cpu() for p in _adapters(model)])
    model.zero_grad(set_to_none=True)
    return scores.view(-1), grad


def weighted_loss(recipe: AuthorWriterRecipe, items: Items, scores: Tensor) -> float:
    """What `AuthorWriterRecipe.loss` has to return for a pack of `items` with these scores, from the definition."""
    rows, config = recipe.rows, recipe.config
    total = held = 0.0
    for (i, _), row in zip(items, scores.double().view(len(items), -1).numpy(), strict=True):
        own = 0 if config.beta is None else int(rows.correct_slot[i])
        value = -config.alpha * row[own] / len(rows.target(i))
        if config.beta is not None:
            value += np.logaddexp.reduce(recipe.beta * row) - recipe.beta * row[own]
        weight = float(rows.row_weight[i]) / float(rows.row_weight.sum(dtype=np.float64))
        total, held = total + weight * value, held + weight
    return float(total * recipe.pack_count if config.weighting == "pass" else total / max(held, 1e-30))


def _loss_error(recipe: AuthorWriterRecipe, items: Items, scores: Tensor, reference: Tensor) -> float:
    """Relative error of the recipe's loss on one pack of `items` against the reference scores' loss. What the
    packed scores' own distance from the reference explains is not part of it: the limits on nats judge that."""
    lengths = recipe.unit_lengths()[[i for i, _ in items]]
    pack = plan_packs(lengths, recipe.config.max_tokens).packs[0].tolist()
    part = [items[u] for u in pack]
    got = float(recipe.loss(part)[0].detach())  # With a graph, so that it takes the way the packed scores came.
    want, packed = (weighted_loss(recipe, part, s.view(len(items), -1)[pack]) for s in (reference, scores))
    return max(0.0, abs(got - want) - abs(packed - want)) / max(abs(want), 1e-6) if math.isfinite(got) else math.inf


def _nats(recipe: AuthorWriterRecipe, items: Items, scores: Tensor, reference: Tensor) -> Tensor:
    """Difference of every branch's score per target token."""
    sizes = torch.tensor([len(recipe.rows.target(i)) for i, authors in items for _ in authors])
    return (scores - reference).abs() / sizes


def _agreement(g: Tensor, r: Tensor) -> tuple[float, float]:
    """Cosine, and relative error of g against r."""
    g, r = g.double(), r.double()
    return float(torch.dot(g, r) / (g.norm() * r.norm())), float((g - r).norm() / r.norm())


def check_parity(recipe: AuthorWriterRecipe, items: Items, reference: tuple[Tensor, Tensor]) -> WriterParity:
    """Compare `packed_pass` with `reference_pass`, and look for leaks from other rows and from later tokens."""
    wrapped = recipe.wrapped
    alone = collate(recipe.rows, [(i, authors[:1]) for i, authors in items], recipe.device)
    ends = alone.rows.offsets.tolist()

    def hidden(ids: Tensor) -> Tensor:
        states = packed_varlen_hidden(wrapped.trunk, ids, alone.positions, replace(alone.rows, calls=0))
        return states[max(states)][0].float()

    with _RandomAdapters(wrapped.model):
        scores, grad = packed_pass(recipe, items)
        with torch.no_grad():
            before = hidden(alone.input_ids)
            first = ends[1]
            ids = alone.input_ids.clone()
            ids[0, :first] = (ids[0, :first] + 7) % 97
            other = hidden(ids)
            if torch.equal(other[:first], before[:first]):
                raise RuntimeError("the leak check changed a row and its own states did not move")
            across = float((other[first:] - before[first:]).abs().max()) if len(items) > 1 else 0.0
            cut = (ends[-2] + ends[-1]) // 2
            ids = alone.input_ids.clone()
            ids[0, cut:] = (ids[0, cut:] + 7) % 97
            future = float((hidden(ids)[:cut] - before[:cut]).abs().max()) if cut else 0.0
        loss_error = _loss_error(recipe, items, scores, reference[0])
    ref_scores, ref_grad = reference
    delta = _nats(recipe, items, scores, ref_scores)
    cosine, error = _agreement(grad, ref_grad)
    return WriterParity(
        mean_nats=float(delta.mean()),
        max_nats=float(delta.max()),
        grad_cosine=cosine,
        grad_error=error,
        leak_across=across,
        leak_from_future=future,
        loss_error=loss_error,
        grad_rows=len(items),
        limits=recipe.limits,
    )


# --- Training --------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class WriterConfig:
    """What the recipe trains on top of `RunConfig`.

    alpha: weight of the likelihood term.
    beta: inverse temperature of the contrast between a row's candidates. None leaves the contrast out.
    learn_beta: train beta from there, as exp(`LOG_BETA`).
    weighting: "step" divides a step's weighted loss by the weights of all its rows on all ranks. "pass" divides by the
        mean weight of a step, so that a step counts by the weight it holds.
    share_prefix: keep one copy of a row's prefix for all its candidates. The gate decides whether that is exact enough.
    lr_mult: (regular expression on parameter names, multiple of the learning rate) pairs, first match wins.
    """

    max_tokens: int = 8192
    epochs: int = 1
    chunk_size: int = 1024
    alpha: float = 1.0
    beta: float | None = None
    learn_beta: bool = False
    weighting: str = "step"
    share_prefix: bool = False
    lr_mult: tuple[tuple[str, float], ...] = ()
    seed: int = 0

    def __post_init__(self) -> None:
        if self.weighting not in ("step", "pass"):
            raise ValueError('weighting must be "step" or "pass"')
        if self.beta is not None and not self.beta > 0:
            raise ValueError("beta must be positive")
        if self.alpha < 0 or (self.alpha == 0 and self.beta is None):
            raise ValueError("alpha must not be negative, and needs to be positive without a contrast")
        if self.learn_beta and self.beta is None:
            raise ValueError("learn_beta needs a beta to start from")


class _Stream:
    """Items of every pack in order. The runner deals them out to the ranks and starts over at the end."""

    def __init__(self, recipe: AuthorWriterRecipe) -> None:
        self.recipe = recipe

    def __iter__(self) -> Iterator[list[tuple[int, tuple[int, ...]]]]:
        for plan in self.recipe.plans:
            for pack in plan.packs:
                yield [(int(i), self.recipe.branches(int(i))) for i in pack]


class AuthorWriterRecipe:
    """`TaskRecipe` for the torch runner. A pass over the rows is one of `plans`, and takes its `steps`."""

    def __init__(
        self,
        wrapped: WrappedCausalLM,
        rows: AuthorRows,
        config: WriterConfig = WriterConfig(),
        *,
        world_size: int = 1,
        grad_accum: int = 1,
        eval_rows: Mapping[str, AuthorRows] | None = None,
        limits: GateLimits = GateLimits(),
        fuse: bool = True,
        fp8_backward: bool | None = None,
        fp32_sums: bool = False,
        checkpointed_layers: int | None = None,
        plan: str | Path | None = None,
        watch: Sequence[Watch] = (),
        checkpoint: str | Path | None = None,
        gradient_rows: int = 32,
    ) -> None:
        """`plan` is a `load_plan` file to follow in every epoch. `watch`: rows to score on the way, see `on_step`.

        `checkpoint` is the runner's `trainer_state.pt` that the run will resume, if there is one. The gate then
        measures its adapter. It compares the gradient and the scores on `gradient_rows` rows, drawn at random and the
        same in every run, and the scores and the leaks on four picked rows. With 0 the gradient comes from those four
        too. When a contrast's gradient fails on all of the rows, the gate looks again without those that
        `steady_reference` finds too sensitive to judge. Their scores still count, and each has to have the right
        gradient of its likelihood. That finds large errors: a row whose positions are off by a few can still
        pass there. So the gate refuses the run when more than a quarter of the rows are out.
        """
        self.wrapped, self.rows, self.config, self.limits = wrapped, rows, config, limits
        self.world_size, self.watch = world_size, tuple(watch)
        self.eval_rows = dict(eval_rows or {})
        self.device = wrapped.lm_head_weight.device
        if config.beta is not None and rows.candidate_id.shape[1] < 2:
            raise ValueError("the contrast needs rows with at least 2 candidates")
        if config.learn_beta:
            start = torch.tensor(math.log(config.beta), dtype=torch.float32, device=self.device)
            wrapped.model.register_parameter(LOG_BETA, nn.Parameter(start))
        lengths, group = self.unit_lengths(), world_size * grad_accum
        self.plans = [
            load_plan(plan, lengths, config.max_tokens, group) if plan is not None
            else plan_packs(lengths, config.max_tokens, group, (config.seed, e))
            for e in range(config.epochs)
        ]
        self.pack_count = len(self.plans[0].packs)
        self.weights = rows.row_weight / rows.row_weight.sum(dtype=np.float64)
        if config.weighting == "step":
            self.loss_item_count = self._weight
        self.model_identity = self._model_identity()
        if checkpoint is not None and Path(checkpoint).exists():
            self._load_adapter(Path(checkpoint))
        self.probe = [(i, self.branches(i)) for i in probe_rows(rows)]
        self.reference = reference_pass(self, self.probe)
        self.gradient_probe: list[tuple[int, tuple[int, ...]]] = []
        self.unsteady: list[tuple[int, tuple[int, ...]]] = []  # those of them that the last gate left out
        if gradient_rows < 0:
            raise ValueError("gradient_rows must be 0 or more")
        if gradient_rows:
            drawn = np.random.default_rng(0).permutation(len(rows))[:gradient_rows]
            self.gradient_probe = [(int(i), self.branches(int(i))) for i in drawn]
            self.gradient_reference = reference_pass(self, self.gradient_probe)
        self.parity: WriterParity | None = None
        if fp8_backward is None:  # The contrast's gradient is too small a difference for FP8.
            fp8_backward = config.beta is None and fp8_backward_supported(wrapped.trunk)
        self.fp8_backward = fuse and fp8_backward
        if fp32_sums and not fuse:
            raise ValueError("fp32 sums are a mode of the fused layers")
        self.fp32_sums = fp32_sums
        self.fused_layers = fuse_decoder_layers(wrapped.trunk, self.fp8_backward, fp32_sums) if fuse else 0
        self.fp8_backward = self.fp8_backward and self.fused_layers > 0
        self.checkpointed_layers = self._fit_checkpointing(checkpointed_layers)

    @property
    def beta(self) -> float | None:
        return math.exp(getattr(self.wrapped.model, LOG_BETA).item()) if self.config.learn_beta else self.config.beta

    def _model_identity(self) -> dict[str, Any]:
        """The base model, every adapter's place, rank and scaling, and a digest of the values the run starts from."""
        start = hashlib.sha256()
        for p in _adapters(self.wrapped.model):
            start.update(p.detach().float().cpu().contiguous().numpy().tobytes())
        lora = {n: (m.rank, m.scaling) for n, m in self.wrapped.model.named_modules() if isinstance(m, LoRALinear)}
        return {"base_model": self.wrapped.base_model_id, "lora": lora, "start": start.hexdigest()}

    def _load_adapter(self, checkpoint: Path) -> None:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
        live = {n: p for n, p in self.wrapped.model.named_parameters() if p.requires_grad}
        if any(n not in saved or saved[n].shape != p.shape for n, p in live.items()):
            raise ValueError(f"Cannot resume: {checkpoint} has other adapters than this run")
        with torch.no_grad():
            for name, p in live.items():
                p.copy_(saved[name])

    def unit_lengths(self) -> np.ndarray:
        """Tokens that every row puts into its pack."""
        contrast = self.config.beta is not None
        authors = self.rows.candidate_id if contrast else self.rows.authors[:, None]
        return branch_tokens(self.rows, authors, self.config.share_prefix)

    def branches(self, i: int) -> tuple[int, ...]:
        """The authors that row i has a branch for in training."""
        return (int(self.rows.authors[i]),) if self.config.beta is None else tuple(self.rows.candidate_id[i].tolist())

    def _fit_checkpointing(self, count: int | None) -> int:
        from myron.hf import _checkpoint_evenly, _checkpointing_layers

        if count is not None:
            _checkpoint_evenly(_checkpointing_layers(self.wrapped.model), count)
            return count
        plan = max(self.plans, key=lambda p: int(p.tokens.max()))
        widest = [(int(i), self.branches(int(i))) for i in plan.packs[int(plan.tokens.argmax())]]
        return fit_activation_checkpointing(self.wrapped.model, lambda: self.loss(widest)[0].backward(), self.device)

    def row_losses(
        self, scores: Tensor, items: Items, rows: AuthorRows | None = None
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Loss of every item from S of its branches, and what it is made of."""
        rows = self.rows if rows is None else rows
        table = scores.view(len(items), -1)
        picks = [i for i, _ in items]
        sizes = torch.from_numpy(rows.target_tokens[picks]).to(table)
        if self.config.beta is None:
            nll = -table[:, 0] / sizes
            return self.config.alpha * nll, {"nll": nll}
        slot = torch.from_numpy(rows.correct_slot[picks].astype(np.int64)).to(table.device)
        true = table.gather(1, slot[:, None])[:, 0]
        beta = getattr(self.wrapped.model, LOG_BETA).exp() if self.config.learn_beta else self.config.beta
        contrast = torch.nn.functional.cross_entropy(beta * table, slot, reduction="none")
        nll = -true / sizes
        return contrast + self.config.alpha * nll, {"nll": nll, "contrast": contrast, "named": named_share(table, slot)}

    def _weight(self, state: Any, items: Items) -> float:
        return float(sum(self.weights[i] for i, _ in items))

    def loss(self, items: Items) -> tuple[Tensor, dict[str, float]]:
        batch = collate(self.rows, items, self.device, self.config.share_prefix)
        logprobs = target_logprobs(self.wrapped, batch, self.config.chunk_size)
        losses, parts = self.row_losses(torch.stack([lp.sum() for lp in logprobs]), items)
        held = self._weight(None, items)
        w = torch.tensor([self.weights[i] for i, _ in items], dtype=torch.float32, device=losses.device)
        # The runner weighs a pack by what it holds ("step"), or leaves that to the recipe ("pass").
        share = held * self.pack_count
        info = {"weight": share}
        if self.config.beta is not None:
            means = torch.stack([p.detach() for p in parts.values()]) @ w / max(held, 1e-30)
            info |= dict(zip(parts, means.tolist(), strict=True))
        return torch.dot(losses, w) * (self.pack_count if self.config.weighting == "pass" else 1 / max(held, 1e-30)), info

    # The runner's hooks.

    def build_state(self, cfg: RunConfig) -> TorchTrainState:
        self.run_dir, self.peak = Path(cfg.run_dir), cfg.lr
        model = self.wrapped.model
        model.train()
        names = {id(p): n for n, p in model.named_parameters()}
        groups: dict[tuple[float, float], list[nn.Parameter]] = {}
        for group in adamw_param_groups(model, cfg.weight_decay):
            for p in group["params"]:
                name = names[id(p)]
                mult = next((float(m) for pattern, m in self.config.lr_mult if re.search(pattern, name)), 1.0)
                decay = 0.0 if name == LOG_BETA else group["weight_decay"]
                groups.setdefault((mult, decay), []).append(p)
        optimizer = torch.optim.AdamW(
            [{"params": ps, "lr_mult": m, "weight_decay": d} for (m, d), ps in groups.items()],
            lr=cfg.lr, betas=tuple(cfg.adam_betas), fused=self.device.type == "cuda",
        )
        self.optimizer = optimizer
        return TorchTrainState(model=model, optimizer=optimizer)

    def build_data(self, cfg: RunConfig) -> tuple[Iterable[Any], Mapping[str, Iterable[Any]]]:
        return _Stream(self), {name: [rows] for name, rows in self.eval_rows.items()}

    def _highest(self, value: float) -> float:
        """Over the ranks."""
        import torch.distributed as dist

        value = math.inf if math.isnan(value) else value
        if self.world_size == 1 or not dist.is_initialized():
            return value
        there = torch.tensor(value, dtype=torch.float64, device=self.device)
        dist.all_reduce(there, op=dist.ReduceOp.MAX)
        return float(there)

    def _steady_reference(self) -> tuple[list[float], Tensor, dict[int, Tensor]]:
        trunk = self.wrapped.trunk
        unfuse_decoder_layers(trunk)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        try:
            return steady_reference(self, self.gradient_probe)
        finally:
            if self.fused_layers:
                fuse_decoder_layers(trunk, self.fp8_backward, self.fp32_sums)

    def parity_gate(self, state: TorchTrainState) -> ParityReport:
        got = check_parity(self, self.probe, self.reference)
        self.unsteady = []
        if self.gradient_probe:
            four, drawn = got.grad_error, self.gradient_probe
            every, worst, items = None, None, drawn
            with _RandomAdapters(self.wrapped.model):
                scores, grad = packed_pass(self, drawn)
                delta = _nats(self, drawn, scores, self.gradient_reference[0])
                cosine, error = _agreement(grad, self.gradient_reference[1])
                if self.config.beta is not None and self._highest(
                    not (cosine >= self.limits.grad_cosine and error <= self.limits.grad_error)
                ):
                    every, (moves, reference, others) = error, self._steady_reference()
                    steady = [m <= self.limits.grad_error for m in moves]
                    self.unsteady = [item for item, s in zip(drawn, steady, strict=True) if not s]
                    items = [item for item, s in zip(drawn, steady, strict=True) if s]
                    if self.unsteady:  # A defect must not hide in those that are left out.
                        errors = [_agreement(packed_pass(self, drawn, only=u)[1], g)[1] for u, g in others.items()]
                        worst = self._highest(max((math.inf if math.isnan(e) else e for e in errors), default=0.0))
                        if items:
                            cosine, error = _agreement(packed_pass(self, items)[1], reference)
            got = replace(got, mean_nats=max(got.mean_nats, float(delta.mean())),
                          max_nats=max(got.max_nats, float(delta.max())), grad_cosine=cosine, grad_error=error,
                          grad_rows=len(items), unsteady_rows=len(self.unsteady), unsteady_grad_error=worst,
                          all_rows_grad_error=every, four_rows_grad_error=four)
        self.parity = got
        return ParityReport(
            passed=got.passed,
            max_state_abs_err=max(got.leak_across, got.leak_from_future),
            max_top5_logprob_err=got.max_nats,
            greedy_match_rate=1.0,
            max_mismatch_tie_margin=0.0,
            detail=json.dumps(asdict(got)),
        )

    def forward_and_loss(self, state: TorchTrainState, batch: Any) -> tuple[Tensor, Mapping[str, float]]:
        return self.loss(batch)

    def on_step(self, state: TorchTrainState, step: int) -> None:
        """Score the watched packs. The runner calls this on every rank before the first step and after each one.

        `watch/KIND_step_N.json` of the run directory gets S of the rows named by `indices`, from the pass that training
        uses, in eval mode. A probe is scored twice at step 0, which shows the pass's own jitter.
        """
        due = [w for w in self.watch if step in w.steps]
        if not due:
            return
        import torch.distributed as dist

        kept = [t for s in state.optimizer.state.values() for t in s.values() if torch.is_tensor(t)]
        if not all(bool(torch.isfinite(t).all()) for t in (*kept, *_adapters(self.wrapped.model))):
            raise FloatingPointError(f"an adapter or its optimizer state is not finite after step {step}")
        rank = dist.get_rank() if self.world_size > 1 else 0
        for watch, again in ((w, a) for w in due for a in ("", "_again")[: 1 + (step == 0 and w.kind == "probe")]):
            mine = {r: self._watched(watch, r) for r in range(rank, len(watch.ranks), self.world_size)}
            parts: list[Any] = [mine]
            if self.world_size > 1:
                parts = [None] * self.world_size
                dist.all_gather_object(parts, mine)
            if not all(math.isfinite(s) for part in parts for table in part.values() for row in table for s in row):
                raise FloatingPointError(f"scores of the {watch.kind} rows are not finite after step {step}")
            if rank:
                continue
            every = {r: scores for part in parts for r, scores in part.items()}
            listed = list(zip(watch.indices, (row for r in sorted(every) for row in every[r]), strict=True))
            if watch.kind == "held":
                listed.sort()
            out = self.run_dir / "watch" / f"{watch.kind}_step_{step}{again}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({
                watch.kind: watch.digest, "step": step, "peak": self.peak if step else 0,
                "indices": [i for i, _ in listed], "scores": [row for _, row in listed],
                "log_beta": None if self.beta is None else math.log(self.beta),
            }) + "\n", encoding="utf-8")

    @torch.no_grad()
    def _watched(self, watch: Watch, rank: int) -> list[list[float]]:
        model = self.wrapped.model
        training = model.training
        model.eval()
        scores: list[list[float]] = []
        for pack in watch.ranks[rank]:
            items = [(i, tuple(watch.rows.candidate_id[i].tolist())) for i in pack]
            batch = collate(watch.rows, items, self.device, self.config.share_prefix)
            sums = [lp.sum() for lp in target_logprobs(self.wrapped, batch, self.config.chunk_size)]
            scores += torch.stack(sums).view(len(items), -1).tolist()
        model.train(training)
        return scores

    @torch.no_grad()
    def evaluate_slice(self, state: TorchTrainState, slice_name: str, batches: Iterable[AuthorRows]) -> SliceMetric:
        """Score is minus the weighted loss."""
        (rows,) = batches
        contrast = self.config.beta is not None
        authors = rows.candidate_id if contrast else rows.authors[:, None]
        scores = score_authors(self.wrapped, rows, authors, self.config.max_tokens, share=self.config.share_prefix)
        if not np.isfinite(scores).all():
            raise FloatingPointError(f"scores of the {slice_name} rows are not finite")
        items = [(i, tuple(a)) for i, a in enumerate(authors.tolist())]
        losses, parts = self.row_losses(torch.from_numpy(scores).to(self.device), items, rows)
        w = torch.from_numpy(rows.row_weight / rows.row_weight.sum()).to(self.device)
        return SliceMetric(
            score=-float(losses @ w), count=len(rows), aux={k: float(v @ w) for k, v in parts.items()}
        )

    def resume_identity(self) -> str:
        """Binds a checkpoint to the rows, their packing, the loss, the base model and the adapters it started from."""
        packs = hashlib.sha256()
        for plan in self.plans:
            for pack in plan.packs:
                packs.update(np.r_[len(pack), pack].astype(np.int64).tobytes())
        return json.dumps({"rows": self.rows.sha256(), "packs": packs.hexdigest(), **self.model_identity,
                           **asdict(self.config)})


# --- Reading ---------------------------------------------------------------------------------------------------------


def named_share(scores: Tensor, slot: Tensor) -> Tensor:
    """1 where `slot` alone has the best score of its row, 1/n where it shares it with n - 1 others, else 0."""
    best = scores == scores.max(1, keepdim=True).values
    return best.gather(1, slot[:, None])[:, 0].float() / best.sum(1).clamp(min=1)


def branch_tokens(rows: AuthorRows, authors: np.ndarray, share: bool = True) -> np.ndarray:
    """Tokens in a pack for every row with branches for `authors` [rows, any]."""
    k = authors.shape[1]
    prefixes = 1 if share else k
    return prefixes * rows.ctx_tokens + rows.tag_tokens[authors].sum(1) + k * (rows.target_tokens - 1)


@torch.no_grad()
def score_authors(
    wrapped: WrappedCausalLM,
    rows: AuthorRows,
    authors: np.ndarray | None = None,
    max_tokens: int = 16384,
    *,
    share: bool = True,
    rank: int = 0,
    world_size: int = 1,
) -> np.ndarray:
    """S, the summed log-probability of the target, of every row under each of `authors` [rows, any], fp32.

    `authors` defaults to the rows' candidates. `share` keeps one copy of the prefix for all authors of a row. With
    `world_size` a rank scores its share and leaves 0 for the rest, so that the ranks' tables add up. A broken model
    gives NaN, and the caller has to look for it.
    """
    authors = rows.candidate_id if authors is None else np.asarray(authors)
    count = authors.shape[1]
    # Split the authors of a row into n parts when a pack cannot hold them all.
    units: list[tuple[int, int, int]] = []  # row, part, n
    lengths: list[int] = []
    left, n = np.arange(len(rows)), 1
    while len(left):
        sizes = np.stack([branch_tokens(rows, authors[:, p::n], share)[left] for p in range(n)], 1)
        fits = (sizes.max(1) <= max_tokens) | (n == count)
        units += [(int(i), p, n) for i in left[fits] for p in range(n)]
        lengths += sizes[fits].reshape(-1).tolist()
        left, n = left[~fits], n + 1
    plan = plan_packs(lengths, max_tokens)
    training = wrapped.model.training
    wrapped.model.eval()
    pending = []
    for pack in plan.packs[rank::world_size]:
        members = [units[int(u)] for u in pack]
        items = [(i, tuple(authors[i, p::n].tolist())) for i, p, n in members]
        batch = collate(rows, items, wrapped.lm_head_weight.device, share)
        pending.append((members, torch.stack([lp.sum() for lp in target_logprobs(wrapped, batch)])))
    wrapped.model.train(training)
    out = np.zeros(authors.shape, np.float32)
    for members, scores in pending:
        values, at = scores.cpu().numpy(), 0
        for i, p, n in members:
            size = len(range(p, count, n))
            out[i, p::n] = values[at : at + size]
            at += size
    return out
