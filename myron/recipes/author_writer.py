"""Author writer: a causal LM with LoRA that learns p(answer | author tag, optional request, optional companions).

A row is `shared context | author tag | answer`. Only the answer tokens are scored, each row's loss is the mean over
them, and rows are summed by mass, so that every author can weigh the same whatever their row count. Rows are packed end
to end and attend to themselves only (`signature_varlen`). To name the author of an answer, the same answer is scored
under every candidate tag. The candidates then share one copy of the context.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from myron.backends.torch_cuda.kernels.chunked_head import chunked_frozen_head_logprobs
from myron.backends.torch_cuda.kernels.fused_decoder import fp8_backward_supported, fuse_decoder_layers
from myron.backends.torch_cuda.runner import TorchTrainState, adamw_param_groups
from myron.hf import WrappedCausalLM, fit_activation_checkpointing
from myron.protocol import ParityReport, RunConfig, SliceMetric
from myron.recipes.signature_varlen import _Rows, packed_varlen_hidden

# --- Rows ------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AuthorFormat:
    """How a record becomes tokens. Each piece is tokenized on its own, so an answer has the same ids in every row."""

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
    """Rows end to end. Row i is tokens[offsets[i]:offsets[i + 1]]: `shared[i]` context tokens, tag, answer."""

    tokens: np.ndarray  # int32
    offsets: np.ndarray  # int64, rows + 1
    shared: np.ndarray  # int32, context tokens before the author tag
    starts: np.ndarray  # int32, first answer token within the row
    authors: np.ndarray  # int32, index into tags
    mass: np.ndarray  # float64, sums to 1
    tags: tuple[tuple[int, ...], ...]  # token ids of every author's tag

    def __post_init__(self) -> None:
        n = len(self.authors)
        lengths = np.diff(self.offsets)
        if n < 1 or len(self.offsets) != n + 1 or self.offsets[0] != 0 or self.offsets[-1] != len(self.tokens):
            raise ValueError("offsets must split the tokens into the rows")
        if (self.starts >= lengths).any() or (self.shared < 0).any() or (self.starts < 1).any():
            raise ValueError("every row needs at least one token before its answer and one in it")
        if not np.isfinite(self.mass).all() or (self.mass < 0).any() or abs(self.mass.sum() - 1) > 1e-9:
            raise ValueError("row masses must be finite, not negative, and sum to 1")
        for i in range(n):
            tag = self.row(i)[self.shared[i] : self.starts[i]]
            if tuple(tag.tolist()) != self.tags[self.authors[i]]:
                raise ValueError(f"row {i} does not hold the tag of its author before its answer")

    def __len__(self) -> int:
        return len(self.authors)

    @property
    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    def row(self, i: int) -> np.ndarray:
        return self.tokens[self.offsets[i] : self.offsets[i + 1]]

    def sha256(self) -> str:
        digest = hashlib.sha256(json.dumps(self.tags).encode())
        for a in (self.tokens, self.offsets, self.shared, self.starts, self.authors, self.mass):
            digest.update(f"{a.dtype} {a.shape}".encode())
            digest.update(np.ascontiguousarray(a).tobytes())
        return digest.hexdigest()

    def save(self, path: str | Path) -> None:
        arrays = {k: getattr(self, k) for k in ("tokens", "offsets", "shared", "starts", "authors", "mass")}
        with Path(path).open("wb") as f:
            np.savez(f, tags=np.array(json.dumps(self.tags)), **arrays)

    @classmethod
    def load(cls, path: str | Path) -> AuthorRows:
        with np.load(path, allow_pickle=False) as z:
            data = dict(z)
        return cls(tags=tuple(tuple(t) for t in json.loads(data.pop("tags").item())), **data)


def equal_author_mass(authors: Sequence[int] | np.ndarray) -> np.ndarray:
    """Row masses that sum to 1 and give every author that has rows the same total."""
    a = np.asarray(authors)
    counts = np.bincount(a)
    return 1.0 / (counts[a] * np.count_nonzero(counts))


def encode_author_rows(
    records: Iterable[Mapping[str, Any]], tokenizer: Any, fmt: AuthorFormat, mass: Sequence[float] | None = None
) -> AuthorRows:
    """Rows from records `{"author", "answer", "prompt"?, "companions"?, "mass"?}`.

    A companion block stops before the first companion that would not fit. Without masses every author weighs the same.
    """

    def ids(text: str) -> list[int]:
        out = tokenizer.encode(text, add_special_tokens=False)
        return list(getattr(out, "ids", out))

    index = {name: i for i, name in enumerate(fmt.authors)}
    tags = tuple(tuple(ids(fmt.tag.format(author=name))) for name in fmt.authors)
    opening, closing = ids(fmt.companions_open), ids(fmt.companion_close)
    tokens: list[int] = []
    offsets, shared, starts, authors, given = [0], [], [], [], []
    for n, rec in enumerate(records):
        answer = ids(rec["answer"])[: fmt.max_answer]
        if not answer:
            raise ValueError(f"record {n} has an empty answer")
        context = ids(fmt.request.format(prompt=rec["prompt"])) if rec.get("prompt") else []
        block: list[int] = []
        for j, text in enumerate((rec.get("companions") or ())[: fmt.companions], 1):
            piece = ids(fmt.companion.format(n=j)) + ids(text)[: fmt.max_companion] + closing
            if len(block or opening) + len(piece) > fmt.max_companion_block:
                break
            block = (block or list(opening)) + piece
        context += block
        author = index[rec["author"]]
        tokens += [*context, *tags[author], *answer]
        shared.append(len(context))
        starts.append(len(context) + len(tags[author]))
        offsets.append(len(tokens))
        authors.append(author)
        given.append(rec.get("mass"))
    if mass is None and any(m is not None for m in given):
        if any(m is None for m in given):
            raise ValueError("give a mass to every record or to none")
        mass = np.asarray(given, np.float64) / math.fsum(given)
    return AuthorRows(
        tokens=np.asarray(tokens, np.int32),
        offsets=np.asarray(offsets, np.int64),
        shared=np.asarray(shared, np.int32),
        starts=np.asarray(starts, np.int32),
        authors=np.asarray(authors, np.int32),
        mass=equal_author_mass(authors) if mass is None else np.asarray(mass, np.float64),
        tags=tags,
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


def plan_packs(lengths: Sequence[int] | np.ndarray, capacity: int, group: int = 1, seed: int = 0) -> PackPlan:
    """Pack units of `lengths` tokens into the fewest packs that a multiple of `group` allows, the same for a seed.

    Longest first. The units are spread evenly over the packs when that fits, so that every pack takes about the same
    time. Otherwise first-fit decreasing decides, and packs that hold about as many tokens are grouped.
    """
    lengths = np.asarray(lengths, np.int64)
    if not len(lengths) or lengths.min() < 1 or lengths.max() > capacity:
        raise ValueError(f"units need 1 to {capacity} tokens, got {lengths.min() if len(lengths) else 'none'} to "
                         f"{lengths.max() if len(lengths) else 'none'}")
    if len(lengths) < group:
        raise ValueError(f"{len(lengths)} units cannot fill {group} packs that run at the same time")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(lengths))
    order = order[np.argsort(-lengths[order], kind="stable")]
    packs = _first_fit(lengths, order, capacity)
    fewest = max(1, math.ceil(int(lengths.sum()) / capacity))
    most = math.ceil(len(packs) / group) * group
    for count in range(math.ceil(fewest / group) * group, most + 1, group):
        even = _even_fit(lengths, order, capacity, count)
        if even is not None:
            packs = even
            break
    while len(packs) % group:  # Halve the pack with the most units.
        big = max(packs, key=len)
        packs.append(big[1::2])
        big[1::2] = []
    totals = np.array([lengths[p].sum() for p in packs])
    ranked = np.lexsort((rng.permutation(len(packs)), totals)).reshape(-1, group)
    ranked = rng.permuted(ranked[rng.permutation(len(ranked))], axis=1).reshape(-1)
    return PackPlan(tuple(rng.permutation(packs[k]) for k in ranked), totals[ranked], capacity, group)


@dataclass(frozen=True)
class PackedRows:
    """Rows, or candidate versions of rows, on the device."""

    input_ids: Tensor  # int64 [1, tokens]
    positions: Tensor  # int64 [1, tokens]
    rows: _Rows
    take: Tensor  # int64 [scored]: tokens whose next token is scored
    targets: Tensor  # int64 [scored]
    counts: tuple[int, ...]  # scored tokens of every version, in order


def collate(
    rows: AuthorRows,
    items: Sequence[tuple[int, Sequence[int]]],
    device: torch.device,
    share: bool = True,
) -> PackedRows:
    """Pack `(row, authors)` items: the row's answer under each author's tag.

    With `share` an item's context is in the pack once, and each version of the tag and the answer reads its keys and
    values from there. An item with one author is one plain row.
    """
    ids: list[np.ndarray] = []
    positions: list[np.ndarray] = []
    lengths: list[int] = []
    keys: list[np.ndarray] = []
    take: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    at = 0
    branched = False

    def add(tokens: np.ndarray, first: int, context: tuple[int, int] | None) -> int:
        nonlocal at
        own = np.arange(at, at + len(tokens))
        ids.append(tokens)
        positions.append(np.arange(first, first + len(tokens)))
        lengths.append(len(tokens))
        keys.append(own if context is None else np.concatenate((np.arange(*context), own)))
        at += len(tokens)
        return at - len(tokens)

    for i, authors in items:
        row, shared, start = rows.row(i), int(rows.shared[i]), int(rows.starts[i])
        answer = row[start:]
        context = None
        if share and shared and len(authors) > 1:
            begin = add(row[:shared], 0, None)
            context, branched = (begin, begin + shared), True
        for a in authors:
            version = np.concatenate((row[:shared] if context is None else row[:0], rows.tags[a], answer))
            begin = add(version, 0 if context is None else shared, context)
            take.append(np.arange(begin + len(version) - len(answer), begin + len(version)) - 1)
            targets.append(answer)

    def put(parts: Sequence[np.ndarray], dtype: type = np.int64) -> Tensor:
        t = torch.from_numpy(np.concatenate(parts).astype(dtype))
        return t.pin_memory().to(device, non_blocking=True) if device.type == "cuda" else t.to(device)

    packed = _Rows(put([np.cumsum([0, *lengths])], np.int32), max(lengths))
    if branched:
        spans = [len(k) for k in keys]
        packed.keys, packed.key_maximum = put(keys), max(spans)
        packed.key_offsets = put([np.cumsum([0, *spans])], np.int32)
    return PackedRows(put(ids)[None], put(positions)[None], packed, put(take), put(targets), tuple(map(len, targets)))


# --- Model -----------------------------------------------------------------------------------------------------------


def answer_logprobs(wrapped: WrappedCausalLM, batch: PackedRows, chunk_size: int = 1024) -> tuple[Tensor, ...]:
    """fp32 log-probabilities of the answer tokens, one tensor per version. The logits stay in fp32."""
    rows = batch.rows
    rows.calls = 0
    states = packed_varlen_hidden(wrapped.trunk, batch.input_ids, batch.positions, rows)
    hidden = states[max(states)][0].index_select(0, batch.take)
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


@dataclass(frozen=True)
class WriterParity:
    """Packed rows against the same rows one at a time through the unfused model."""

    mean_nats: float
    max_nats: float
    grad_cosine: float
    grad_error: float
    leak_across: float
    leak_from_future: float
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
        )


class _RandomAdapters:
    """Give B random values, so that A has gradients to compare, and put the adapters back afterwards."""

    def __init__(self, model: torch.nn.Module, std: float = 1e-3) -> None:
        self.params = {n: p for n, p in model.named_parameters() if p.requires_grad}
        self.std = std

    def __enter__(self) -> None:
        self.saved = {n: p.detach().clone() for n, p in self.params.items()}
        gen = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for name, p in self.params.items():
                if name.endswith("lora_b"):
                    p.add_(torch.randn(p.shape, generator=gen).to(p) * self.std)

    def __exit__(self, *_: Any) -> None:
        with torch.no_grad():
            for name, p in self.params.items():
                p.copy_(self.saved[name])


def _gradient(model: torch.nn.Module) -> Tensor:
    grad = torch.cat([p.grad.float().reshape(-1).cpu() for p in model.parameters() if p.requires_grad])
    model.zero_grad(set_to_none=True)
    return grad


def probe_rows(rows: AuthorRows, count: int = 4) -> list[int]:
    """The shortest and the longest row, and rows with and without context."""
    picks = [int(rows.lengths.argmin()), int(rows.lengths.argmax())]
    picks += [int(np.flatnonzero(m)[0]) for m in (rows.shared > 0, rows.shared == 0) if m.any()]
    picks += range(min(count, len(rows)))
    return list(dict.fromkeys(picks))[:count]


def reference_pass(wrapped: WrappedCausalLM, rows: AuthorRows, picks: Sequence[int]) -> tuple[Tensor, Tensor]:
    """Loss of each row alone, with plain causal attention, the model's own layers and an fp32 head, and the gradient
    of their mean. Call it before the layers are fused or their weights quantized."""
    model, losses = wrapped.model, []
    model.zero_grad(set_to_none=True)
    head = wrapped.lm_head_weight.detach().float()
    with _RandomAdapters(model):
        for i in picks:
            ids = torch.from_numpy(rows.row(i).astype(np.int64)).to(head.device)[None]
            start = int(rows.starts[i])
            logits = wrapped.backbone_fn(ids)[0, start - 1 : -1].float() @ head.t()
            if wrapped.logit_softcap:
                logits = torch.tanh(logits / wrapped.logit_softcap) * wrapped.logit_softcap
            loss = torch.nn.functional.cross_entropy(logits, ids[0, start:])
            (loss / len(picks)).backward()
            losses.append(loss.detach().cpu())
        return torch.stack(losses), _gradient(model)


def check_parity(
    wrapped: WrappedCausalLM,
    rows: AuthorRows,
    picks: Sequence[int],
    reference: tuple[Tensor, Tensor],
    limits: GateLimits = GateLimits(),
) -> WriterParity:
    """Compare the packed pass with `reference_pass`, and look for leaks from other rows and from later tokens."""
    model, device = wrapped.model, wrapped.lm_head_weight.device
    batch = collate(rows, [(i, (int(rows.authors[i]),)) for i in picks], device)
    model.zero_grad(set_to_none=True)

    def hidden(ids: Tensor) -> Tensor:
        batch.rows.calls = 0
        states = packed_varlen_hidden(wrapped.trunk, ids, batch.positions, batch.rows)
        return states[max(states)][0]

    with _RandomAdapters(model):
        losses = torch.stack([-lp.mean() for lp in answer_logprobs(wrapped, batch)])
        losses.mean().backward()
        grad = _gradient(model)
        with torch.no_grad():
            before = hidden(batch.input_ids)
            first = int(rows.lengths[picks[0]])
            ids = batch.input_ids.clone()
            ids[0, :first] = (ids[0, :first] + 7) % 97
            other = hidden(ids)
            if torch.equal(other[:first], before[:first]):
                raise RuntimeError("the leak check changed a row and its own states did not move")
            across = float((other[first:].float() - before[first:].float()).abs().max()) if len(picks) > 1 else 0.0
            cut = first + int(rows.lengths[picks[1]]) // 2 if len(picks) > 1 else first // 2
            ids = batch.input_ids.clone()
            ids[0, cut:] = (ids[0, cut:] + 7) % 97
            future = float((hidden(ids)[:cut].float() - before[:cut].float()).abs().max())
    ref_loss, ref_grad = reference
    delta = (losses.detach().cpu() - ref_loss).abs()
    norm = float(ref_grad.norm())
    return WriterParity(
        mean_nats=float(delta.mean()),
        max_nats=float(delta.max()),
        grad_cosine=float(torch.dot(grad.double(), ref_grad.double()) / (grad.double().norm() * ref_grad.double().norm())),
        grad_error=float((grad - ref_grad).norm()) / norm,
        leak_across=across,
        leak_from_future=future,
        limits=limits,
    )


# --- Training --------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class WriterConfig:
    """What the recipe trains on top of `RunConfig`.

    lr_mult: (regular expression on parameter names, multiple of the learning rate) pairs, first match wins.
    contrast_weight: adds, per answer, the cross-entropy of its author among `contrast_authors` other random authors by
        the answer's mean log-probability times `contrast_scale`. 0 trains the likelihood alone.
    """

    max_tokens: int = 8192
    epochs: int = 1
    chunk_size: int = 1024
    lr_mult: tuple[tuple[str, float], ...] = ()
    contrast_weight: float = 0.0
    contrast_authors: int = 1
    contrast_scale: float = 20.0
    seed: int = 0


class _Stream:
    """Items of every pack in order. The runner deals them out to the ranks and starts over at the end."""

    def __init__(self, recipe: AuthorWriterRecipe) -> None:
        self.recipe = recipe

    def __iter__(self) -> Iterator[list[tuple[int, tuple[int, ...]]]]:
        for epoch, plan in enumerate(self.recipe.plans):
            for pack in plan.packs:
                yield [(int(i), self.recipe.versions(epoch, int(i))) for i in pack]


class AuthorWriterRecipe:
    """`TaskRecipe` for the torch runner. One pass gives `plans[0].steps` optimizer steps."""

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
        checkpointed_layers: int | None = None,
    ) -> None:
        self.wrapped, self.rows, self.config, self.limits = wrapped, rows, config, limits
        self.eval_rows = dict(eval_rows or {})
        self.device = wrapped.lm_head_weight.device
        if config.contrast_weight and not 0 < config.contrast_authors < len(rows.tags):
            raise ValueError("contrast_authors must be at least 1 and leave the author itself out")
        self.plans = [
            plan_packs(self.unit_lengths(), config.max_tokens, world_size * grad_accum, config.seed + e)
            for e in range(config.epochs)
        ]
        self.pack_count = len(self.plans[0].packs)
        self.picks = probe_rows(rows)
        self.reference = reference_pass(wrapped, rows, self.picks)
        self.parity: WriterParity | None = None
        self.fp8_backward = fuse and (fp8_backward_supported(wrapped.trunk) if fp8_backward is None else fp8_backward)
        self.fused_layers = fuse_decoder_layers(wrapped.trunk, self.fp8_backward) if fuse else 0
        self.checkpointed_layers = self._fit_checkpointing(checkpointed_layers)

    def unit_lengths(self) -> np.ndarray:
        lengths = self.rows.lengths
        if not self.config.contrast_weight:
            return lengths
        # Other tags can be longer than the row's own.
        longest = max(map(len, self.rows.tags))
        return lengths + self.config.contrast_authors * (lengths - self.rows.starts + longest)

    def versions(self, epoch: int, i: int) -> tuple[int, ...]:
        """The row's author, then the authors it is told apart from in this pass."""
        true = int(self.rows.authors[i])
        if not self.config.contrast_weight:
            return (true,)
        rng = np.random.default_rng((self.config.seed, epoch, i))
        others = rng.choice(len(self.rows.tags) - 1, self.config.contrast_authors, replace=False)
        return (true, *(int(o) + (o >= true) for o in others))

    def _fit_checkpointing(self, count: int | None) -> int:
        from myron.hf import _checkpoint_evenly, _checkpointing_layers

        layers = _checkpointing_layers(self.wrapped.model)
        if count is not None:
            _checkpoint_evenly(layers, count)
            return count
        plan = self.plans[0]
        widest = plan.packs[int(plan.tokens.argmax())]
        items = [(int(i), self.versions(0, int(i))) for i in widest]
        return fit_activation_checkpointing(self.wrapped.model, lambda: self.loss(items)[0].backward(), self.device)

    def loss(self, items: Sequence[tuple[int, tuple[int, ...]]]) -> tuple[Tensor, dict[str, float]]:
        """The pack's share of the pass, times the number of packs: its mean over the packs is the loss of the pass."""
        logprobs = answer_logprobs(self.wrapped, collate(self.rows, items, self.device), self.config.chunk_size)
        means = torch.stack([lp.mean() for lp in logprobs])
        mass = torch.tensor([self.rows.mass[i] for i, _ in items], dtype=torch.float32, device=means.device)
        per_row = means.view(len(items), -1)
        loss = -torch.dot(per_row[:, 0], mass)
        if self.config.contrast_weight:
            scores = (per_row * self.config.contrast_scale).log_softmax(1)
            loss = loss - self.config.contrast_weight * torch.dot(scores[:, 0], mass)
        return loss * self.pack_count, {"mass": float(sum(self.rows.mass[i] for i, _ in items)) * self.pack_count}

    # The runner's hooks.

    def build_state(self, cfg: RunConfig) -> TorchTrainState:
        model = self.wrapped.model
        model.train()
        names = {id(p): n for n, p in model.named_parameters()}
        groups: list[dict[str, Any]] = []
        for group in adamw_param_groups(model, cfg.weight_decay):
            split: dict[float, list[Any]] = {}
            for p in group["params"]:
                mult = next((m for pat, m in self.config.lr_mult if re.search(pat, names[id(p)])), 1.0)
                split.setdefault(float(mult), []).append(p)
            groups += [{**group, "params": ps, "lr_mult": m} for m, ps in split.items()]
        optimizer = torch.optim.AdamW(
            groups, lr=cfg.lr, betas=tuple(cfg.adam_betas), fused=self.device.type == "cuda"
        )
        return TorchTrainState(model=model, optimizer=optimizer)

    def build_data(self, cfg: RunConfig) -> tuple[Iterable[Any], Mapping[str, Iterable[Any]]]:
        return _Stream(self), {name: [rows] for name, rows in self.eval_rows.items()}

    def parity_gate(self, state: TorchTrainState) -> ParityReport:
        self.parity = got = check_parity(self.wrapped, self.rows, self.picks, self.reference, self.limits)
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

    def evaluate_slice(self, state: TorchTrainState, slice_name: str, batches: Iterable[AuthorRows]) -> SliceMetric:
        """Score is minus the mass-weighted loss per answer token, in nats."""
        (rows,) = batches
        own = score_authors(self.wrapped, rows, [(int(a),) for a in rows.authors], self.config.max_tokens)
        return SliceMetric(score=float(np.dot([s[0] for s in own], rows.mass)), count=len(rows))

    def resume_identity(self) -> str:
        """Binds a checkpoint to the rows, their packing and the loss."""
        return json.dumps({"rows": self.rows.sha256(), "packs": self.pack_count, **asdict(self.config)})


# --- Reading ---------------------------------------------------------------------------------------------------------


@torch.no_grad()
def score_authors(
    wrapped: WrappedCausalLM,
    rows: AuthorRows,
    candidates: Sequence[Sequence[int]] | None = None,
    max_tokens: int = 16384,
    *,
    share: bool = True,
    rank: int = 0,
    world_size: int = 1,
) -> list[np.ndarray | None]:
    """Mean log-probability per answer token of every row under each of its candidate authors (default: all).

    `share` keeps one copy of the context for all candidates of a row. With `world_size` a rank scores its share of the
    packs and returns None for the other rows.
    """
    every = tuple(range(len(rows.tags)))
    items = [(i, tuple(every if candidates is None else candidates[i])) for i in range(len(rows))]
    lengths = rows.lengths

    def cost(i: int, authors: Sequence[int]) -> int:
        shared, answer = int(rows.shared[i]), int(lengths[i] - rows.starts[i])
        copies = 1 if share else len(authors)
        return copies * shared + sum(len(rows.tags[a]) + answer for a in authors)

    # A row whose candidates do not fit in one pack is scored in several parts.
    units: list[tuple[int, tuple[int, ...], int]] = []
    for i, authors in items:
        parts = 1
        while max(cost(i, authors[p::parts]) for p in range(parts)) > max_tokens and parts < len(authors):
            parts += 1
        units += [(i, authors[p::parts], p * 65536 + parts) for p in range(parts)]
    plan = plan_packs([cost(i, a) for i, a, _ in units], max_tokens, 1, 0)
    out: list[np.ndarray | None] = [None] * len(rows)
    training = wrapped.model.training
    wrapped.model.eval()
    pending: list[tuple[list[tuple[int, tuple[int, ...], int]], Tensor]] = []
    for pack in plan.packs[rank::world_size]:
        members = [units[int(u)] for u in pack]
        batch = collate(rows, [(i, a) for i, a, _ in members], wrapped.lm_head_weight.device, share)
        pending.append((members, torch.stack([lp.mean() for lp in answer_logprobs(wrapped, batch)])))
    wrapped.model.train(training)
    for members, scores in pending:
        values, at = scores.cpu().numpy(), 0
        for i, authors, code in members:
            part, parts = divmod(code, 65536)
            if out[i] is None:
                out[i] = np.full(len(items[i][1]), np.nan, np.float32)
            out[i][part::parts] = values[at : at + len(authors)]
            at += len(authors)
    return out
