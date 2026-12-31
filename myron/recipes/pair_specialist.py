"""Pair specialists: which of two authors wrote a text, from small causal LMs trained on matched pairs of texts.

Author A's and author B's answer to the same question are a pair. A model reads one text, after a fixed start, and
never the question. Three arms learn from the same rows and folds:

    ce    one model per author, trained on that author's texts. Score: log p_A(x) - log p_B(x), per token.
    dpo   each of the two goes on from its ce weights, which stay the reference. With m(x) = log pi(x) - log ref(x)
          its loss on a pair is softplus(-beta * (m(own) - m(other))). An anchor on each text alone, the binary
          cross-entropy with beta * m(x) as the logit of "own", puts the boundary for a single text at 0.
          Score: the ce score + m_A(x) - m_B(x).
    classifier  one model and a linear head on the mean of the final states, trained with binary cross-entropy.

The reference's scores never change, so they are computed once, by the packed pass that trains, and kept. Rates, epochs
and beta come from a search on components held back from the training folds.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from myron.backends.torch_cuda.kernels.fused_decoder import (
    fp8_backward_supported,
    fuse_decoder_layers,
    unfuse_decoder_layers,
)
from myron.hf import WrappedCausalLM, fit_activation_checkpointing
from myron.recipes.author_writer import (
    AuthorRows,
    GateLimits,
    _agreement,
    _full_precision,
    _RandomAdapters,
    _rounding_noise,
    collate,
    plan_packs,
    target_logprobs,
    target_states,
)

ARMS = ("ce", "dpo", "classifier")


@dataclass(frozen=True)
class PairConfig:
    """`lrs` and `betas` are where the search starts. For the rate it goes on past an end that wins."""

    arms: tuple[str, ...] = ARMS
    train: str = "lora"  # "lora", or "full" for every weight
    rank: int = 64
    max_text_tokens: int = 1024  # a longer text loses its end, in training and in scoring
    max_tokens: int = 8192  # of a pack. A pack is a step
    margin: str = "mean"  # m(x) per token, or its "sum"
    anchor: float = 1.0
    epochs: int = 4  # the most. The search picks how many
    lrs: tuple[float, ...] = ()
    betas: tuple[float, ...] = ()
    warmup: float = 0.1
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    search_share: float = 0.25  # of the training components, held back for the search
    first_part: float = 1 / 3  # of its steps, which every rate and beta of the search runs
    keep: int = 2  # how many rates run the rest

    def __post_init__(self) -> None:
        for name in ("arms", "lrs", "betas"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if not self.arms or set(self.arms) - set(ARMS):
            raise ValueError(f"arms must be some of {ARMS}")
        if "dpo" in self.arms and "ce" not in self.arms:
            raise ValueError("the dpo arm starts from the ce arm")
        if self.train not in ("lora", "full") or self.margin not in ("mean", "sum"):
            raise ValueError('train is "lora" or "full", margin is "mean" or "sum"')
        if not self.lrs:
            low, high = (2e-5, 1e-3) if self.train == "lora" else (2e-6, 1e-4)
            object.__setattr__(self, "lrs", tuple(float(x) for x in np.geomspace(low, high, 6)))
        if not self.betas:  # A text has hundreds of tokens, and its mean is that much smaller than its sum.
            object.__setattr__(self, "betas", (5.0, 20.0, 80.0) if self.margin == "mean" else (0.03, 0.1, 0.3))
        if not 0 < self.first_part < 1 or self.keep < 1:
            raise ValueError("first_part must be between 0 and 1, and keep at least 1")
        if min(self.lrs) <= 0 or min(self.betas) <= 0 or self.epochs < 1 or not 0 < self.search_share < 1:
            raise ValueError("rates, betas and epochs must be positive, and search_share between 0 and 1")


# --- Texts -----------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Texts:
    """Texts 2p and 2p + 1 are the a and the b of record p."""

    rows: AuthorRows
    full_tokens: np.ndarray  # of every text before truncation
    records: tuple[Mapping[str, Any], ...]

    @property
    def tokens(self) -> np.ndarray:
        return self.rows.target_tokens


def encode_texts(
    texts: Iterable[str], tokenizer: Any, start: Sequence[int], limit: int
) -> tuple[AuthorRows, np.ndarray]:
    """Rows of the start and at most `limit` tokens of a text, and every text's tokens before that cut."""
    ids = []
    for n, text in enumerate(texts):
        out = tokenizer.encode(text, add_special_tokens=False)
        ids.append(list(getattr(out, "ids", out)))
        if not ids[-1]:
            raise ValueError(f"text {n} has no tokens")
    cut = [t[:limit] for t in ids]
    n = len(cut)
    rows = AuthorRows(
        ctx_ids=np.zeros(0, np.int32), ctx_offsets=np.zeros(n + 1, np.int64),
        target_ids=np.concatenate(cut), target_offsets=np.cumsum([0, *map(len, cut)]),
        candidate_id=np.zeros((n, 1), np.int32), correct_slot=np.zeros(n, np.int32),
        row_weight=np.ones(n, np.float32), tag_ids=np.array(start), tag_offsets=np.array([0, len(start)]),
    )
    return rows, np.array([len(t) for t in ids])


def encode_pairs(records: Iterable[Mapping[str, Any]], tokenizer: Any, start: Sequence[int], limit: int) -> Texts:
    """Records `{pair, fold, component, a, b, ...}`. The pairs of a component must share a fold, so that no split
    has one on both sides."""
    records = tuple(records)
    homes: dict[Any, Any] = {}
    for n, r in enumerate(records):
        if missing := [k for k in ("pair", "fold", "component", "a", "b") if k not in r]:
            raise ValueError(f"record {n} lacks {missing}")
        if homes.setdefault(r["component"], r["fold"]) != r["fold"]:
            raise ValueError(f"component {r['component']!r} is in folds {homes[r['component']]!r} and {r['fold']!r}")
    if len({r["pair"] for r in records}) != len(records):
        raise ValueError("a pair id is there twice")
    rows, full = encode_texts((r[k] for r in records for k in ("a", "b")), tokenizer, start, limit)
    return Texts(rows, full, tuple({k: v for k, v in r.items() if k not in ("a", "b")} for r in records))


def start_tokens(tokenizer: Any) -> list[int]:
    """What every text starts with, so that its first token has a loss as well: the bos or eos token and a line break.

    The line break predicts the first token. The state of the very first position is hundreds of times larger than the
    others in many models, and bf16 rounds what it predicts by whole nats.
    """
    for name in ("bos_token_id", "eos_token_id"):
        if getattr(tokenizer, name, None) is not None:
            out = tokenizer.encode("\n", add_special_tokens=False)
            return [int(getattr(tokenizer, name)), *getattr(out, "ids", out)]
    raise ValueError("the tokenizer has neither a bos nor an eos token to start a text with")


def packed_tokens(rows: AuthorRows, texts: np.ndarray) -> np.ndarray:
    """Tokens in a pack of every text: the start, and all of the text but its last token, which predicts nothing."""
    return rows.target_tokens[texts] + len(rows.tag_ids) - 1


# --- Losses ----------------------------------------------------------------------------------------------------------

# A loss takes the scores of the texts of its units, [units, texts per unit], and gives one value per unit.
Loss = Callable[[Tensor, np.ndarray], Tensor]


def ce_loss(tokens: np.ndarray) -> Loss:
    return lambda s, units: -s[:, 0] / torch.from_numpy(tokens[units[:, 0]]).to(s)


def preference_loss(own: Tensor, other: Tensor, beta: float, anchor: float) -> Tensor:
    """DPO on the log-ratios to the reference, and the anchor on each text alone."""
    plus = torch.nn.functional.softplus
    return plus(-beta * (own - other)) + anchor * 0.5 * (plus(-beta * own) + plus(beta * other))


def dpo_loss(tokens: np.ndarray, reference: np.ndarray, side: int, beta: float, anchor: float, margin: str) -> Loss:
    """`reference` holds every text's summed log-probability under the ce model of author `side`, 0 for A."""

    def loss(s: Tensor, units: np.ndarray) -> Tensor:
        m = s - torch.from_numpy(reference[units]).to(s)
        if margin == "mean":
            m = m / torch.from_numpy(tokens[units]).to(m)
        return preference_loss(m[:, side], m[:, 1 - side], beta, anchor)

    return loss


def classifier_loss(s: Tensor, units: np.ndarray) -> Tensor:
    """The head's logit says A, whose texts are the even ones."""
    sign = torch.from_numpy(1.0 - 2.0 * (units[:, 0] % 2)).to(s)
    return torch.nn.functional.softplus(-sign * s[:, 0])


# --- Model -----------------------------------------------------------------------------------------------------------


def _trained_head_logprobs(hidden: Tensor, weight: Tensor, targets: Tensor, chunk: int = 1024) -> Tensor:
    """Log-probabilities whose backward reaches the head too. The logits of one chunk live at a time."""

    def part(h: Tensor, w: Tensor, t: Tensor) -> Tensor:
        logits = h.to(torch.bfloat16) @ w.to(torch.bfloat16).t() if h.is_cuda else h @ w.t()
        return -torch.nn.functional.cross_entropy(logits.float(), t, reduction="none")

    pieces = zip(hidden.split(chunk), targets.split(chunk), strict=True)
    return torch.cat([checkpoint(part, h, weight, t, use_reentrant=False) for h, t in pieces])


@dataclass
class Progress:
    """Where a training run paused, and what it needs to go on as if it had not."""

    step: int = 0
    weights: list[Tensor] = field(default_factory=list)
    optimizer: dict[str, Any] = field(default_factory=dict)


class GateRefused(RuntimeError):
    """No way to run the layers gives the gradient of the fp32 reference. The argument holds what each one gave."""


class PairModel:
    """One base model on one card. The arms take turns with its trained weights."""

    def __init__(self, wrapped: WrappedCausalLM, config: PairConfig, limits: GateLimits = GateLimits()) -> None:
        self.wrapped, self.config, self.limits = wrapped, config, limits
        self.device = wrapped.lm_head_weight.device
        self.full = config.train == "full"
        if self.full:
            if wrapped.lm_head_weight.dtype != torch.float32:
                raise ValueError("a full fine-tune needs fp32 weights: bf16 ones round small steps away")
            if wrapped.logit_softcap:
                raise ValueError("a full fine-tune of a model with a soft cap on its logits is not supported")
            wrapped.model.requires_grad_(True)
        self.weights = [p for p in wrapped.model.parameters() if p.requires_grad]
        self.base = [p.detach().cpu().clone() for p in self.weights] if self.full else None
        self.head = nn.Linear(wrapped.lm_head_weight.shape[1], 1, device=self.device, dtype=torch.float32)
        self.mode: str | None = None
        self.checkpointed: int | None = None

    # Weights

    @torch.no_grad()
    def reset(self, seed: int) -> None:
        """The start of a training run: the base model, or fresh adapters."""
        gen = torch.Generator().manual_seed(seed)
        if self.base is not None:
            self.load(self.base)
        else:
            for name, p in self.wrapped.model.named_parameters():
                if name.endswith("lora_a"):  # uniform as LoRALinear starts it
                    p.copy_((torch.rand(p.shape, generator=gen) * 2 - 1) / math.sqrt(p.shape[1]))
                elif p.requires_grad:
                    p.zero_()
        self.head.weight.copy_(torch.randn(self.head.weight.shape, generator=gen) * 0.02)
        self.head.bias.zero_()

    def state(self) -> list[Tensor]:
        return [p.detach().cpu().clone() for p in self.weights]

    @torch.no_grad()
    def load(self, state: Sequence[Tensor]) -> None:
        for p, value in zip(self.weights, state, strict=True):
            p.copy_(value)

    # Scores

    def scores(self, rows: AuthorRows, texts: np.ndarray, pooled: bool = False) -> Tensor:
        """Of the texts of one pack: the summed log-probability, or the head's logit."""
        batch = collate(rows, [(int(i), (0,)) for i in texts], self.device)
        if not pooled and not self.full:
            return torch.stack([lp.sum() for lp in target_logprobs(self.wrapped, batch)])
        # Fp32 weights multiply in bf16 and add up in fp32.
        with torch.autocast(self.device.type, torch.bfloat16, enabled=self.full and self.device.type == "cuda"):
            hidden = target_states(self.wrapped, batch)
        if pooled:  # Of every state that predicts a token of the text.
            return self.head(torch.stack([h.float().mean(0) for h in hidden.split(batch.counts)]))[:, 0]
        lp = _trained_head_logprobs(hidden, self.wrapped.lm_head_weight, batch.targets)
        return torch.stack([part.sum() for part in lp.split(batch.counts)])

    @torch.no_grad()
    def read(self, rows: AuthorRows, texts: np.ndarray, pooled: bool = False) -> np.ndarray:
        """`scores` of any number of texts."""
        texts = np.asarray(texts)
        out, pending = np.empty(len(texts)), []
        for pack in plan_packs(packed_tokens(rows, texts), max(self.config.max_tokens, 16384)).packs:
            pending.append((pack, self.scores(rows, texts[pack], pooled)))
        for pack, got in pending:
            out[pack] = got.double().cpu().numpy()
        if not np.isfinite(out).all():
            raise FloatingPointError("scores are not finite")
        return out

    # Gate

    def _trained(self, pooled: bool) -> list[Tensor]:
        return [*self.weights, *(self.head.parameters() if pooled else ())]

    @staticmethod
    def _clear(params: Iterable[Tensor]) -> None:
        for p in params:
            p.grad = None

    def _alone(self, rows: AuthorRows, i: int, pooled: bool) -> Tensor:
        ids = torch.from_numpy(rows.branch(i, 0).astype(np.int64)).to(self.device)[None]
        first = len(rows.tag_ids)
        hidden = self.wrapped.backbone_fn(ids[:, :-1])[0, first - 1 :].float()
        if pooled:
            return self.head(hidden.mean(0))[0]
        logits = hidden @ self.wrapped.lm_head_weight.float().t()
        if cap := self.wrapped.logit_softcap:
            logits = torch.tanh(logits / cap) * cap
        return -torch.nn.functional.cross_entropy(logits, ids[0, first:], reduction="sum")

    def reference(self, rows: AuthorRows, units: np.ndarray, loss: Loss, pooled: bool = False) -> tuple[Tensor, Tensor]:
        """Scores and the gradient of the mean loss from one text at a time, in fp32, through the model's own layers."""
        self.use("plain")
        params, flat = self._trained(pooled), units.reshape(-1)
        total = [torch.zeros_like(p, dtype=torch.float32) for p in params]
        with _full_precision(self.wrapped.model):
            with torch.no_grad():
                scores = torch.stack([self._alone(rows, int(i), pooled) for i in flat])
            leaf = scores.clone().requires_grad_()
            weights = torch.autograd.grad(loss(leaf.view(units.shape), units).mean(), leaf)[0].tolist()
            for i, weight in zip(flat, weights, strict=True):
                got = torch.autograd.grad(self._alone(rows, int(i), pooled), params, allow_unused=True)
                for t, g in zip(total, got, strict=True):
                    if g is not None:
                        t.add_(g, alpha=weight)
        return scores, torch.cat([t.reshape(-1) for t in total])

    def packed(
        self, rows: AuthorRows, units: np.ndarray, loss: Loss, pooled: bool = False, kept: np.ndarray | None = None
    ) -> tuple[Tensor, Tensor]:
        """What `reference` returns, from packs as in training. The gradient is that of the units `kept`, a mask."""
        params, kept = self._trained(pooled), np.ones(len(units), bool) if kept is None else kept
        scores = torch.empty(units.shape, device=self.device)
        self._clear(params)
        for pack in plan_packs(packed_tokens(rows, units).sum(1), self.config.max_tokens).packs:
            got = self.scores(rows, units[pack].reshape(-1), pooled).view(len(pack), -1)
            (loss(got, units[pack]) @ torch.from_numpy(kept[pack] / kept.sum()).to(got)).backward()
            scores[torch.from_numpy(pack).to(self.device)] = got.detach().float()
        grad = torch.cat([(torch.zeros_like(p) if p.grad is None else p.grad).float().reshape(-1) for p in params])
        self._clear(params)
        return scores.view(-1), grad

    def use(self, mode: str) -> None:
        if mode != self.mode:
            unfuse_decoder_layers(self.wrapped.trunk)
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            if mode != "plain":
                fuse_decoder_layers(self.wrapped.trunk, mode.startswith("fp8"), mode.endswith("sums"))
            self.mode = mode

    def modes(self) -> list[str]:
        """Ways to run the layers, fastest first. Fused layers train adapters only."""
        if self.full:
            return ["plain"]
        fp8 = fp8_backward_supported(self.wrapped.trunk)
        return ["fp8", "fused", "fp8_sums", "fp32_sums", "plain"] if fp8 else ["fused", "fp32_sums", "plain"]

    def gate(self, rows: AuthorRows, units: np.ndarray, loss: Loss, pooled: bool = False) -> dict[str, Any]:
        """Take the fastest mode whose scores and gradient agree with `reference` and whose texts do not see each
        other. When there is none, look again at the gradient without the units that `_steady` finds too sensitive to
        judge. Their scores still have to agree. An error that shows in the gradient of such a unit alone, as a shift
        of its positions may, passes. So at most a quarter of the units can be out, and the result says how many are.
        Raise when no mode passes."""
        self.wrapped.model.train()
        with _RandomAdapters(self.wrapped.model):
            scores, grad = self.reference(rows, units, loss, pooled)
            mode, tried = self._try(rows, units, loss, pooled, (scores, grad))
            got = {"mode": mode, "units": len(units), "unsteady_units": 0, "tried": tried}
            if mode is not None:
                return got
            steady, grad = self._steady(rows, units, loss, pooled)
            out = int((~steady).sum())
            got |= {"units": len(units) - out, "unsteady_units": out}
            if 0 < 4 * out <= len(units):
                mode, again = self._try(rows, units, loss, pooled, (scores, grad), steady)
                got |= {"mode": mode, "tried_with_steady_gradient": again}
        if mode is None:
            raise GateRefused(got)
        return got

    def _try(
        self, rows: AuthorRows, units: np.ndarray, loss: Loss, pooled: bool, reference: tuple[Tensor, Tensor],
        kept: np.ndarray | None = None,
    ) -> tuple[str | None, dict[str, Any]]:
        lim, tried = self.limits, {}
        sizes = 1 if pooled else torch.from_numpy(rows.target_tokens[units.reshape(-1)]).to(self.device)
        for mode in self.modes():
            self.use(mode)
            scores, grad = self.packed(rows, units, loss, pooled, kept)
            gap = (scores - reference[0]).abs() / sizes
            cosine, error = _agreement(grad, reference[1])
            leak = self._leak(rows, units.reshape(-1), pooled)
            tried[mode] = {"mean_error": float(gap.mean()), "max_error": float(gap.max()), "grad_cosine": cosine,
                           "grad_error": error, "leak": leak}
            close = pooled or (float(gap.mean()) <= lim.mean_nats and float(gap.max()) <= lim.max_nats)
            if close and cosine >= lim.grad_cosine and error <= lim.grad_error and leak == 0.0:
                return mode, tried
        return None, tried

    def _steady(
        self, rows: AuthorRows, units: np.ndarray, loss: Loss, pooled: bool, seeds: int = 3
    ) -> tuple[np.ndarray, Tensor]:
        """Which units' gradients can be judged, and the reference gradient of those. One cannot when noise as small as
        bf16 rounding moves its own fp32 gradient by more than the limit allows a mode, as the root mean square over
        `seeds` draws. The packed pass has no part in that."""
        kept, total = np.zeros(len(units), bool), torch.zeros(())
        for u in range(len(units)):
            unit, errors = units[u : u + 1], []
            grad = self.reference(rows, unit, loss, pooled)[1]
            for seed in range(seeds):
                with _rounding_noise(self.wrapped.trunk, torch.bfloat16, seed):
                    errors.append(_agreement(self.reference(rows, unit, loss, pooled)[1], grad)[1])
            kept[u] = math.sqrt(sum(e * e for e in errors) / seeds) <= self.limits.grad_error
            if kept[u]:
                total = total.to(grad) + grad
        return kept, total / max(int(kept.sum()), 1)

    @torch.no_grad()
    def _leak(self, rows: AuthorRows, texts: np.ndarray, pooled: bool) -> float:
        """How much the other texts of a pack move when the first one changes."""
        texts = texts[np.cumsum(packed_tokens(rows, texts)) <= self.config.max_tokens]
        if len(texts) < 2:
            return 0.0
        first = slice(int(rows.target_offsets[texts[0]]), int(rows.target_offsets[texts[0] + 1]))
        other = rows.target_ids.copy()
        other[first] = (other[first] + 7) % 97
        a, b = (self.scores(r, texts, pooled) for r in (rows, replace(rows, target_ids=other)))
        if bool(a[0] == b[0]):
            raise RuntimeError("the leak check changed a text and its own score did not move")
        return float((a[1:] - b[1:]).abs().max())

    def fit_memory(self, rows: AuthorRows, units: np.ndarray, loss: Loss, pooled: bool = False) -> None:
        """Checkpoint as many layers as the widest pack of these units needs, or none."""
        plan = plan_packs(packed_tokens(rows, units).sum(1), self.config.max_tokens)
        pack = units[plan.packs[int(plan.tokens.argmax())]]

        def step() -> None:
            loss(self.scores(rows, pack.reshape(-1), pooled).view(pack.shape), pack).mean().backward()

        self.checkpointed = fit_activation_checkpointing(self.wrapped.model, step, self.device)
        self._clear(self._trained(pooled))

    # Training

    def fit(
        self, rows: AuthorRows, units: np.ndarray, loss: Loss, *, lr: float, epochs: int, seed: int,
        stop: int | None = None, pooled: bool = False, on_epoch: Callable[[], None] | None = None,
        progress: Progress | None = None, part: float = 1.0,
    ) -> dict[str, float]:
        """AdamW on a schedule of `epochs` passes, left after `stop` of them.

        With `progress` it goes on from there, up to the share `part` of all steps, and notes there where it paused."""
        c = self.config
        lengths = packed_tokens(rows, units).sum(1)
        plans = [plan_packs(lengths, c.max_tokens, 1, (seed, e)) for e in range(epochs)]
        packs = [pack for p in plans for pack in p.packs]
        ends = np.cumsum([p.steps for p in plans]).tolist()
        total, last = len(packs), ends[-1 if stop is None else stop - 1]
        if part < 1:
            last = min(last, max(1, round(part * total)))
        warm = max(1, round(c.warmup * total))
        trained = self._trained(pooled)
        groups = [{"params": [p for p in trained if (p.ndim > 1) == decay], "weight_decay": c.weight_decay * decay}
                  for decay in (True, False)]
        opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=lr, fused=self.device.type == "cuda")
        first = step = progress.step if progress else 0
        if step:
            with torch.no_grad():
                for p, value in zip(trained, progress.weights, strict=True):
                    p.copy_(value)
            opt.load_state_dict(progress.optimizer)
        self.wrapped.model.train()
        tokens, spent, losses, began = 0, 0.0, [], time.perf_counter()
        for pack in packs[first:last]:
            if step < warm:
                share = (step + 1) / warm
            else:
                done = (step - warm) / max(1, total - warm)
                share = c.min_lr_ratio + (1 - c.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * done))
            for g in opt.param_groups:
                g["lr"] = lr * share
            unit = units[pack]
            value = loss(self.scores(rows, unit.reshape(-1), pooled).view(unit.shape), unit).mean()
            value.backward()
            nn.utils.clip_grad_norm_(trained, c.max_grad_norm)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(value.detach())
            step += 1
            tokens += int(lengths[pack].sum())
            if step == last or step in ends:
                if not math.isfinite(float(torch.stack(losses).sum())):  # This waits for the card: the clock is right.
                    self.wrapped.model.eval()
                    raise FloatingPointError(f"the loss is not finite at a rate of {lr}")
                spent += time.perf_counter() - began
                if step in ends and on_epoch is not None:
                    self.wrapped.model.eval()
                    on_epoch()
                    self.wrapped.model.train()
                began = time.perf_counter()
        self.wrapped.model.eval()
        if progress and part < 1:  # The rest follows, even when it has no steps.
            progress.weights = [p.detach().cpu().clone() for p in trained]
            state = opt.state_dict()
            progress.optimizer = {**state, "state": {
                i: {k: v.cpu() if torch.is_tensor(v) else v for k, v in s.items()} for i, s in state["state"].items()}}
        if progress:
            progress.step = step
        return {"steps": step - first, "tokens": tokens, "seconds": spent}


# --- Figures ---------------------------------------------------------------------------------------------------------


def auc(score: np.ndarray, is_a: np.ndarray) -> float:
    """Chance that a text of A scores above one of B. A tie counts half."""
    _, inverse, counts = np.unique(score, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    n = int(is_a.sum())
    m = len(score) - n
    return float((ranks[is_a].sum() - n * (n + 1) / 2) / (n * m)) if n and m else math.nan


def quality(score: np.ndarray, is_a: np.ndarray) -> tuple[float, float]:
    """AUC, and for equal ones the distance of the two means in units of the spread."""
    a, b = score[is_a], score[~is_a]
    return auc(score, is_a), float((a.mean() - b.mean()) / (math.sqrt((a.var() + b.var()) / 2) + 1e-12))


def length_baseline(tokens: np.ndarray, is_a: np.ndarray, of: np.ndarray, ridge: float = 1e-3) -> np.ndarray:
    """Logits of A for texts of `of` tokens, from a logistic regression on log length and its square."""
    center, scale = np.log(tokens).mean(), np.log(tokens).std() + 1e-6

    def features(n: np.ndarray) -> np.ndarray:
        x = (np.log(n) - center) / scale
        return np.stack([np.ones_like(x), x, x * x], 1)

    x, w = features(tokens), np.zeros(3)
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + ridge * np.eye(3), x.T @ (is_a - p) - ridge * w)
        w += step
        if np.abs(step).max() < 1e-9:
            break
    return features(of) @ w


def calibrate(score: np.ndarray, is_a: np.ndarray, ridge: float = 1e-3) -> tuple[float, float]:
    """(slope, shift) of the logistic regression that turns a score into a logit of A."""
    scale = float(np.abs(score).max()) or 1.0
    x, w = np.stack([score / scale, np.ones_like(score)], 1), np.zeros(2)
    for _ in range(100):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -30, 30)))
        step = np.linalg.solve((x * (p * (1 - p))[:, None]).T @ x + ridge * np.eye(2), x.T @ (is_a - p) - ridge * w)
        w += step
        if np.abs(step).max() < 1e-9:
            break
    return float(w[0] / scale), float(w[1])


# --- Search and folds ------------------------------------------------------------------------------------------------


Rank = tuple[float, float]


@dataclass
class Search:
    """Successive halving over one setting. Keeps what every value scored."""

    is_a: np.ndarray  # of the texts that the scores are for
    table: list[dict[str, Any]] = field(default_factory=list)
    kept: dict[str, tuple[Rank, np.ndarray]] = field(default_factory=dict)  # an arm's best scores, for `calibrate`

    def run(
        self, name: str, grid: Sequence[float], start: Callable[[float], Iterator[list[np.ndarray]]], keep: int = 2,
        further: int = 2, above: Rank | None = None, **fixed: Any,
    ) -> dict[str, Any] | None:
        """The best value. `start(value)` yields the scores after the first part of its steps, then every epoch's.

        All values run the first part and the best `keep` run the rest, if they are `above` what is given. When an end
        of the values wins either stage, up to `further` more follow past it. `at_an_end` says that one won even so. A
        value whose loss or scores are not finite is out, and the next best one takes its place. None when all are."""
        ratio = max(grid) / sorted(grid)[-2] if len(grid) > 1 else 1.0
        mine: list[dict[str, Any]] = []
        paused: list[tuple[Rank, dict[str, Any], Iterator[list[np.ndarray]]]] = []
        arm = fixed["arm"]

        def begin(value: float) -> None:
            trial = start(value)
            mine.append({**fixed, name: value})
            try:
                first = quality(next(trial)[0], self.is_a)
            except FloatingPointError:
                mine[-1]["diverged"] = True
                return
            mine[-1] |= {"first_auc": first[0], "first_separation": first[1]}
            paused.append((first, mine[-1], trial))
            paused.sort(key=lambda x: x[0], reverse=True)
            for *_, trial in paused[keep:]:
                trial.close()  # Its weights are not needed any more.
            del paused[keep:]

        def finish() -> None:
            for first, row, trial in paused:
                if above is not None and first <= above:
                    continue
                try:
                    scores = next(trial)
                except FloatingPointError:
                    row["diverged"] = True
                    continue
                curve = [quality(s, self.is_a) for s in scores]
                epoch = max(range(len(curve)), key=curve.__getitem__)
                row |= {"epochs": epoch + 1, "auc": curve[epoch][0], "separation": curve[epoch][1],
                        "curve": [x[0] for x in curve]}
                if arm not in self.kept or curve[epoch] > self.kept[arm][0]:
                    self.kept[arm] = curve[epoch], scores[epoch]
            paused.clear()

        def past(row: dict[str, Any]) -> float | None:
            """The next value after `row`'s if that is an end."""
            low, high = min(r[name] for r in mine), max(r[name] for r in mine)
            if ratio == 1 or row[name] not in (low, high):
                return None
            return row[name] * ratio if row[name] == high else row[name] / ratio

        for value in sorted(grid):
            begin(value)
        while further and paused and (value := past(paused[0][1])) is not None:
            further -= 1
            begin(value)
        finish()
        while not any("auc" in r for r in mine):
            left = [(r["first_auc"], r["first_separation"], r[name]) for r in mine if "diverged" not in r]
            if not left or (above is not None and max(left)[:2] <= above):
                break
            mine[:] = [r for r in mine if r[name] != max(left)[2]]
            begin(max(left)[2])
            finish()
        while done := [r for r in mine if "auc" in r]:
            best = max(done, key=lambda r: (r["auc"], r["separation"]))
            value = past(best)
            best["at_an_end"] = value is not None
            if value is None or not further:
                break
            further -= 1
            begin(value)
            finish()
        self.table += mine
        return best if done else None


def take_share(texts: Texts, pairs: np.ndarray, share: float) -> np.ndarray:
    """About `share` of the pairs, whole components at a time. A smaller share is part of every larger one."""
    names = np.array([str(texts.records[p]["component"]) for p in pairs])
    unique = np.unique(names)
    kept: list[str] = []
    count = 0
    for i in np.random.default_rng(0).permutation(len(unique)):
        if count >= share * len(pairs):
            break
        kept.append(unique[i])
        count += int((names == unique[i]).sum())
    return pairs[np.isin(names, kept)]


def split_components(texts: Texts, pairs: np.ndarray, share: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Pairs to train on and pairs to choose with. No component is in both."""
    names = [str(texts.records[p]["component"]) for p in pairs]
    unique = sorted(set(names))
    if len(unique) < 2:
        raise ValueError("the search needs at least two components in the training folds")
    order = np.random.default_rng(seed).permutation(len(unique))
    held = {unique[i] for i in order[: min(len(unique) - 1, max(1, round(share * len(unique))))]}
    out = np.array([n in held for n in names])
    return pairs[~out], pairs[out]


def both_texts(pairs: np.ndarray) -> np.ndarray:
    """[pairs, 2]: the texts of A and of B."""
    return np.stack([2 * pairs, 2 * pairs + 1], 1)


States = list[list[Tensor]]


@dataclass(frozen=True)
class Side:
    """One of the models that an arm trains."""

    begin: Callable[[], None]  # sets the weights it starts from
    units: np.ndarray
    loss: Loss
    read: Callable[[np.ndarray], np.ndarray]  # its part of the score of texts


class PairRun:
    """The arms on the pairs of one split, for one seed."""

    def __init__(self, model: PairModel, texts: Texts, seed: int, gates: Mapping[str, Any] | None = None) -> None:
        """`gates`: what another seed's run on the same split found. Its modes then apply here."""
        self.model, self.texts, self.seed = model, texts, seed
        self.rows, self.tokens = texts.rows, texts.tokens
        self.gates: dict[str, Any] = dict(gates or {})
        self.timing: dict[str, dict[str, float]] = {}

    def _gate(self, arm: str, units: np.ndarray, loss: Loss) -> None:
        """Once per arm. Later fits of the arm use the mode it chose."""
        pooled = arm == "classifier"
        if self.model.checkpointed is None:
            self.model.use(self.model.modes()[0])
            self.model.fit_memory(self.rows, units, loss, pooled)
        if arm not in self.gates:
            drawn = np.random.default_rng(0).permutation(len(units))[: 32 // units.shape[1]]
            self.gates[arm] = self.model.gate(self.rows, units[drawn], loss, pooled)
        self.model.use(self.gates[arm]["mode"])

    def _fit(self, arm: str, side: Side, lr: float, stop: int, note: Callable[[], None] | None, **pause: Any) -> None:
        got = self.model.fit(self.rows, side.units, side.loss, lr=lr, epochs=self.model.config.epochs, stop=stop,
                             seed=self.seed, pooled=arm == "classifier", on_epoch=note, **pause)
        total = self.timing.setdefault(arm, dict.fromkeys(got, 0))
        for k in total:
            total[k] += got[k]

    def _train(self, arm: str, sides: Sequence[Side], lr: float, stop: int) -> States:
        out = []
        for side in sides:
            side.begin()
            self._gate(arm, side.units, side.loss)
            self._fit(arm, side, lr, stop, None)
            out.append(self.model.state())
        return out

    def _trial(
        self, arm: str, sides: Sequence[Side], lr: float, read: np.ndarray, join: Callable[..., np.ndarray]
    ) -> Iterator[list[np.ndarray]]:
        """For `Search`: the scores of `read` after the first part of the steps, then those after every epoch."""
        c = self.model.config
        at: list[Progress] = [Progress() for _ in sides]
        curves: list[list[np.ndarray]] = [[] for _ in sides]
        for part in (c.first_part, 1.0):
            now = []
            for side, progress, curve in zip(sides, at, curves, strict=True):
                if not progress.step:
                    side.begin()
                    self._gate(arm, side.units, side.loss)
                self.model.use(self.gates[arm]["mode"])
                self._fit(arm, side, lr, c.epochs, lambda side=side, curve=curve: curve.append(side.read(read)),
                          progress=progress, part=part)
                if part < 1:
                    now.append(side.read(read))
            if part < 1:
                yield [join(*now)]
        yield [join(*x) for x in zip(*curves, strict=True)]

    def _ce_sides(self, pairs: np.ndarray) -> list[Side]:
        return [Side(lambda: self.model.reset(self.seed), both_texts(pairs)[:, s : s + 1], ce_loss(self.tokens),
                     lambda read: self.model.read(self.rows, read) / self.tokens[read]) for s in (0, 1)]

    def ce(self, pairs: np.ndarray, lr: float, stop: int) -> States:
        """Both authors' weights after `stop` epochs."""
        return self._train("ce", self._ce_sides(pairs), lr, stop)

    def _dpo_loss(self, refs: Sequence[np.ndarray], side: int, beta: float) -> Loss:
        c = self.model.config
        return dpo_loss(self.tokens, refs[side], side, beta, c.anchor, c.margin)

    def references(self, states: States, pairs: np.ndarray, beta: float) -> list[np.ndarray]:
        """Every text's summed log-probability under each author's ce model, by the same pass that dpo trains with."""
        texts = both_texts(pairs).reshape(-1)

        def table(state: list[Tensor]) -> np.ndarray:
            self.model.load(state)
            out = np.full(len(self.tokens), np.nan)
            out[texts] = self.model.read(self.rows, texts)
            return out

        if "dpo" not in self.gates:
            self._gate("dpo", both_texts(pairs), self._dpo_loss([table(states[0])], 0, beta))
        self.model.use(self.gates["dpo"]["mode"])
        return [table(state) for state in states]

    def _dpo_sides(self, states: States, refs: Sequence[np.ndarray], pairs: np.ndarray, beta: float) -> list[Side]:
        return [Side(lambda s=s: self.model.load(states[s]), both_texts(pairs), self._dpo_loss(refs, s, beta),
                     lambda read, s=s: (self.model.read(self.rows, read) - refs[s][read]) / self.tokens[read])
                for s in (0, 1)]

    def dpo(self, states: States, refs: Sequence[np.ndarray], pairs: np.ndarray, lr: float, beta: float,
            stop: int) -> States:
        """As `ce`, for the two that go on from `states`."""
        return self._train("dpo", self._dpo_sides(states, refs, pairs, beta), lr, stop)

    def _classifier_sides(self, pairs: np.ndarray) -> list[Side]:
        return [Side(lambda: self.model.reset(self.seed), both_texts(pairs).reshape(-1, 1), classifier_loss,
                     lambda read: self.model.read(self.rows, read, True))]

    def classifier(self, pairs: np.ndarray, lr: float, stop: int) -> list[Tensor]:
        """The classifier's weights, its head's last."""
        weights = self._train("classifier", self._classifier_sides(pairs), lr, stop)[0]
        return [*weights, *(p.detach().cpu().clone() for p in self.model.head.parameters())]

    def choose(self, pairs: np.ndarray) -> dict[str, Any]:
        """Rate, epochs and beta of every arm, by the AUC on single texts of components held back from `pairs`.

        Every rate runs the first part of its steps, and the best ones run the rest. A beta runs on after its first part
        only if it is ahead of what the picked rate had there."""
        c = self.model.config
        inner, held = split_components(self.texts, pairs, c.search_share, self.seed)
        read = both_texts(held).reshape(-1)
        is_a, picks = read % 2 == 0, {}
        search = Search(is_a)

        def rate(arm: str, sides: Callable[[], list[Side]], join: Callable[..., np.ndarray], **fixed: Any) -> Any:
            return search.run("lr", c.lrs, lambda lr: self._trial(arm, sides(), lr, read, join), c.keep, arm=arm,
                              **fixed)

        def ce() -> dict[str, Any]:
            return rate("ce", lambda: self._ce_sides(inner), np.subtract)

        def dpo() -> dict[str, Any] | None:
            states = self.ce(inner, picks["ce"]["lr"], picks["ce"]["epochs"])
            middle = sorted(c.betas)[len(c.betas) // 2]
            refs = self.references(states, pairs, middle)
            base = (refs[0][read] - refs[1][read]) / self.tokens[read]

            def join(a: np.ndarray, b: np.ndarray) -> np.ndarray:
                return base + a - b

            best = rate("dpo", lambda: self._dpo_sides(states, refs, inner, middle), join, beta=middle)
            if best is None:
                return None
            if others := [b for b in c.betas if b != middle]:
                other = search.run(
                    "beta", others, lambda b: self._trial("dpo", self._dpo_sides(states, refs, inner, b), best["lr"],
                                                          read, join),
                    1, 0, (best["first_auc"], best["first_separation"]), arm="dpo", lr=best["lr"])
                best = max((x for x in (best, other) if x), key=lambda r: (r["auc"], r["separation"]))
            return best | {"ce_auc": auc(base, is_a)}

        def classifier() -> dict[str, Any]:
            return rate("classifier", lambda: self._classifier_sides(inner), lambda logits: logits)

        refused: dict[str, Any] = {}
        for arm, pick in (("ce", ce), ("dpo", dpo), ("classifier", classifier)):
            if arm not in c.arms:
                continue
            if arm == "dpo" and "ce" in refused:
                refused[arm] = "it starts from the ce arm"
                continue
            try:  # Without one arm the others go on. The caller has to report it.
                if got := pick():
                    picks[arm] = got
                else:
                    refused[arm] = "no rate kept the loss finite"
            except GateRefused as exc:
                refused[arm] = exc.args[0]
        calibration = {arm: calibrate(scores, is_a) for arm, (_, scores) in search.kept.items() if arm in picks}
        return {"picks": picks, "refused": refused, "calibration": calibration, "table": search.table,
                "train_pairs": len(inner), "held_pairs": len(held)}

    def train(self, pairs: np.ndarray, picks: Mapping[str, Any]) -> dict[str, list[Tensor]]:
        """Every arm on all of `pairs`, with the settings the search picked."""
        out: dict[str, list[Tensor]] = {}
        if "ce" in picks:
            states = self.ce(pairs, picks["ce"]["lr"], picks["ce"]["epochs"])
            out |= {"ce_a": states[0], "ce_b": states[1]}
        if "dpo" in picks:
            p = picks["dpo"]
            refs = self.references(states, pairs, p["beta"])
            after = self.dpo(states, refs, pairs, p["lr"], p["beta"], p["epochs"])
            out |= {"dpo_a": after[0], "dpo_b": after[1]}
        if "classifier" in picks:
            out["classifier"] = self.classifier(pairs, picks["classifier"]["lr"], picks["classifier"]["epochs"])
        return out


def score_texts(
    model: PairModel, rows: AuthorRows, texts: np.ndarray, states: Mapping[str, Sequence[Tensor]],
    modes: Mapping[str, str], beta: float | None = None,
) -> dict[str, np.ndarray]:
    """What the trained models say of single texts. Log-probabilities are per token. Above 0 means A.

    ce_a, ce_b              log p of each author's model
    ce                      ce_a - ce_b
    residual_a, residual_b  log pi - log ref of each model of the dpo arm
    dpo                     ce + residual_a - residual_b
    dpo_logit               the logit of A that the anchor trains, the mean over the two models
    classifier              the classifier's logit of A

    `modes` holds the mode that each arm's gate took, and every arm is read in its own. The reference of the dpo arm is
    the ce models in the dpo arm's mode, as in its training.
    """
    n, out = rows.target_tokens[texts], {}

    def read(arm: str, name: str) -> np.ndarray:
        model.use(modes[arm])
        model.load(states[name])
        return model.read(rows, texts) / n

    if "ce_a" in states:
        out = {name: read("ce", name) for name in ("ce_a", "ce_b")}
        out["ce"] = out["ce_a"] - out["ce_b"]
    if "dpo_a" in states:
        same = modes["dpo"] == modes["ce"]
        ref = [out[name] if same else read("dpo", name) for name in ("ce_a", "ce_b")]
        a, b = (read("dpo", name) - r for name, r in zip(("dpo_a", "dpo_b"), ref, strict=True))
        out |= {"residual_a": a, "residual_b": b, "dpo": ref[0] - ref[1] + a - b}
        if beta is not None:
            out["dpo_logit"] = 0.5 * beta * (a - b) * (n if model.config.margin == "sum" else 1)
    if "classifier" in states:
        *weights, w, bias = states["classifier"]
        model.use(modes["classifier"])
        model.load(weights)
        with torch.no_grad():
            model.head.weight.copy_(w)
            model.head.bias.copy_(bias)
        out["classifier"] = model.read(rows, texts, pooled=True)
    return out
