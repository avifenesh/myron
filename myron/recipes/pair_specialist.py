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
from collections.abc import Callable, Iterable, Mapping, Sequence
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
    screen_pairs: int = 400  # every rate and beta first runs on at most so many pairs. The best go on to all of them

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

    def packed(self, rows: AuthorRows, units: np.ndarray, loss: Loss, pooled: bool = False) -> tuple[Tensor, Tensor]:
        """What `reference` returns, from packs as in training."""
        params = self._trained(pooled)
        scores = torch.empty(units.shape, device=self.device)
        self._clear(params)
        for pack in plan_packs(packed_tokens(rows, units).sum(1), self.config.max_tokens).packs:
            got = self.scores(rows, units[pack].reshape(-1), pooled).view(len(pack), -1)
            (loss(got, units[pack]).sum() / len(units)).backward()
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
        other. When there is none, look again without the units that `_steady` finds too sensitive to judge, and keep
        on record what all of them gave. Raise when that finds none either, or when most units are out."""
        self.wrapped.model.train()
        with _RandomAdapters(self.wrapped.model):
            mode, tried = self._try(rows, units, loss, pooled, self.reference(rows, units, loss, pooled))
            if mode is not None:
                return {"mode": mode, "units": len(units), "unsteady_units": 0, "tried": tried}
            steady, scores, grad = self._steady(rows, units, loss, pooled)
            kept = units[steady]
            again: dict[str, Any] = {}
            if 2 * len(kept) >= len(units):
                mode, again = self._try(rows, kept, loss, pooled, (scores, grad))
            got = {"mode": mode, "units": len(kept), "unsteady_units": len(units) - len(kept), "tried": again,
                   "tried_with_all_units": tried}
        if mode is None:
            raise GateRefused(got)
        return got

    def _try(
        self, rows: AuthorRows, units: np.ndarray, loss: Loss, pooled: bool, reference: tuple[Tensor, Tensor]
    ) -> tuple[str | None, dict[str, Any]]:
        lim, tried = self.limits, {}
        sizes = 1 if pooled else torch.from_numpy(rows.target_tokens[units.reshape(-1)]).to(self.device)
        for mode in self.modes():
            self.use(mode)
            scores, grad = self.packed(rows, units, loss, pooled)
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
    ) -> tuple[np.ndarray, Tensor, Tensor]:
        """Which units can be judged, and the reference for those. One is out when noise as small as bf16 rounding moves
        its own fp32 scores or gradient by more than the limits allow a mode, as the root mean square over `seeds`
        draws. The packed pass has no part in that."""
        lim, out, scores, total = self.limits, np.zeros(len(units), bool), [], None
        for u in range(len(units)):
            unit = units[u : u + 1]
            sizes = 1 if pooled else torch.from_numpy(rows.target_tokens[unit[0]]).to(self.device)
            score, grad = self.reference(rows, unit, loss, pooled)
            gaps, errors = [], []
            for seed in range(seeds):
                with _rounding_noise(self.wrapped.trunk, torch.bfloat16, seed):
                    s, g = self.reference(rows, unit, loss, pooled)
                gaps.append((s - score).abs() / sizes)
                errors.append(_agreement(g, grad)[1])
            moved = float(torch.stack(gaps).square().mean(0).sqrt().max())
            turned = math.sqrt(sum(e * e for e in errors) / seeds)
            out[u] = turned > lim.grad_error or (not pooled and moved > lim.max_nats)
            if not out[u]:
                scores.append(score)
                total = grad if total is None else total.add_(grad)
        kept = ~out
        if total is None:
            return kept, torch.empty(0), torch.empty(0)
        return kept, torch.cat(scores), total / int(kept.sum())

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
    ) -> dict[str, float]:
        """AdamW on a schedule of `epochs` passes, left after `stop` of them."""
        c = self.config
        lengths = packed_tokens(rows, units).sum(1)
        plans = [plan_packs(lengths, c.max_tokens, 1, seed + e) for e in range(epochs)]
        total = sum(p.steps for p in plans)
        warm = max(1, round(c.warmup * total))
        trained = self._trained(pooled)
        groups = [{"params": [p for p in trained if (p.ndim > 1) == decay], "weight_decay": c.weight_decay * decay}
                  for decay in (True, False)]
        opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=lr, fused=self.device.type == "cuda")
        self.wrapped.model.train()
        step = tokens = 0
        spent, losses = 0.0, []
        for plan in plans[: epochs if stop is None else stop]:
            began = time.perf_counter()
            for pack in plan.packs:
                if step < warm:
                    share = (step + 1) / warm
                else:
                    done = (step - warm) / max(1, total - warm)
                    share = c.min_lr_ratio + (1 - c.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * done))
                for g in opt.param_groups:
                    g["lr"] = lr * share
                part = units[pack]
                value = loss(self.scores(rows, part.reshape(-1), pooled).view(part.shape), part).mean()
                value.backward()
                nn.utils.clip_grad_norm_(trained, c.max_grad_norm)
                opt.step()
                opt.zero_grad(set_to_none=True)
                losses.append(value.detach())
                step += 1
            tokens += int(plan.tokens.sum())
            if not math.isfinite(float(torch.stack(losses).sum())):  # This waits for the card, so the clock is right.
                raise FloatingPointError(f"the loss is not finite at a rate of {lr}")
            spent += time.perf_counter() - began
            if on_epoch is not None:
                self.wrapped.model.eval()
                on_epoch()
                self.wrapped.model.train()
        self.wrapped.model.eval()
        return {"steps": step, "tokens": tokens, "seconds": spent}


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


@dataclass
class Search:
    """Tries values of one setting, then values past an end that wins. Keeps what every epoch scored."""

    table: list[dict[str, Any]] = field(default_factory=list)

    kept: dict[str, tuple[tuple[float, float], np.ndarray]] = field(default_factory=dict)  # the best scores of an arm

    @staticmethod
    def rank(result: Mapping[str, Any]) -> tuple[float, float]:
        return result["auc"], result["separation"]

    def judge(self, arm: str, scores: Iterable[np.ndarray], is_a: np.ndarray) -> list[tuple[float, float]]:
        """The quality of every epoch's scores. The scores of the best are kept for `calibrate`."""
        out = []
        for s in scores:
            out.append(quality(s, is_a))
            if arm not in self.kept or out[-1] > self.kept[arm][0]:
                self.kept[arm] = out[-1], s
        return out

    def run(self, name: str, grid: Sequence[float], attempt: Callable[[float], Sequence[tuple[float, float]]],
            further: int = 2, **fixed: Any) -> dict[str, Any]:
        waiting, mine = sorted(grid), []
        ratio = waiting[1] / waiting[0] if len(waiting) > 1 else 1.0
        while waiting:
            value = waiting.pop(0)
            curve = attempt(value)
            epoch = max(range(len(curve)), key=curve.__getitem__)
            mine.append({**fixed, name: value, "epochs": epoch + 1, "auc": curve[epoch][0],
                         "separation": curve[epoch][1], "curve": [c[0] for c in curve]})
            best = max(mine, key=self.rank)
            tried = sorted(r[name] for r in mine)
            if not waiting and further and ratio > 1 and best[name] in (tried[0], tried[-1]):
                further -= 1
                waiting.append(best[name] * ratio if best[name] == tried[-1] else best[name] / ratio)
        self.table += mine
        return best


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
Curves = list[list[np.ndarray]]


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

    def _fit(
        self, arm: str, units: np.ndarray, loss: Loss, lr: float, stop: int, note: Callable[[], None] | None
    ) -> None:
        got = self.model.fit(self.rows, units, loss, lr=lr, epochs=self.model.config.epochs, stop=stop, seed=self.seed,
                             pooled=arm == "classifier", on_epoch=note)
        total = self.timing.setdefault(arm, dict.fromkeys(got, 0))
        for k in total:
            total[k] += got[k]

    def ce(self, pairs: np.ndarray, lr: float, stop: int, read: np.ndarray | None = None) -> tuple[States, Curves]:
        """Both authors' weights after `stop` epochs, and [author][epoch] log-probabilities per token of `read`."""
        states, curves = [], []
        for side in (0, 1):
            units, loss = both_texts(pairs)[:, side : side + 1], ce_loss(self.tokens)
            curve: list[np.ndarray] = []

            def note(curve: list[np.ndarray] = curve) -> None:
                curve.append(self.model.read(self.rows, read) / self.tokens[read])

            self.model.reset(self.seed)
            self._gate("ce", units, loss)
            self._fit("ce", units, loss, lr, stop, note if read is not None else None)
            states.append(self.model.state())
            curves.append(curve)
        return states, curves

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

    def dpo(self, states: States, refs: Sequence[np.ndarray], pairs: np.ndarray, lr: float, beta: float, stop: int,
            read: np.ndarray | None = None) -> tuple[States, Curves]:
        """As `ce`, for the two that go on from `states`. The curves hold log pi - log ref per token."""
        after, curves = [], []
        for side in (0, 1):
            curve: list[np.ndarray] = []

            def note(side: int = side, curve: list[np.ndarray] = curve) -> None:
                curve.append((self.model.read(self.rows, read) - refs[side][read]) / self.tokens[read])

            self.model.load(states[side])
            loss = self._dpo_loss(refs, side, beta)
            self._gate("dpo", both_texts(pairs), loss)
            self._fit("dpo", both_texts(pairs), loss, lr, stop, note if read is not None else None)
            after.append(self.model.state())
            curves.append(curve)
        return after, curves

    def classifier(self, pairs: np.ndarray, lr: float, stop: int, read: np.ndarray | None = None) -> tuple[Any, Any]:
        """The classifier's weights, its head's last, and [epoch] logits of `read`."""
        units, curve = both_texts(pairs).reshape(-1, 1), []
        self.model.reset(self.seed)
        self._gate("classifier", units, classifier_loss)
        self._fit("classifier", units, classifier_loss, lr, stop,
                  (lambda: curve.append(self.model.read(self.rows, read, True))) if read is not None else None)
        return [*self.model.state(), *(p.detach().cpu().clone() for p in self.model.head.parameters())], curve

    def choose(self, pairs: np.ndarray) -> dict[str, Any]:
        """Rate, epochs and beta of every arm, by the AUC on single texts of components held back from `pairs`.

        With many pairs, every rate runs on a few of them first. The best one and the next lower one then run on all:
        more steps favour a lower rate."""
        c = self.model.config
        inner, held = split_components(self.texts, pairs, c.search_share, self.seed)
        few = take_share(self.texts, inner, min(1.0, c.screen_pairs / len(inner)))
        read = both_texts(held).reshape(-1)
        is_a, picks, search = read % 2 == 0, {}, Search()

        def judge(arm: str, curves: Curves, base: float | np.ndarray = 0.0) -> list[tuple[float, float]]:
            return search.judge(arm, (base + a - b for a, b in zip(*curves, strict=True)), is_a)

        def rate(arm: str, attempt: Callable[[np.ndarray, float], Any], screened: Callable[[dict], dict] = dict,
                 **fixed: Any) -> dict[str, Any]:
            best = search.run("lr", c.lrs, lambda lr: attempt(few, lr), arm=arm, pairs=len(few), **fixed)
            best = screened(best)
            if len(few) == len(inner):
                return best
            search.kept.pop(arm)  # The scores of the picked setting come from all of the pairs.
            fixed = {k: best[k] for k in fixed}
            lower = max((r["lr"] for r in search.table if r["arm"] == arm and r["lr"] < best["lr"]), default=None)
            grid = [best["lr"]] if lower is None else [lower, best["lr"]]
            return search.run("lr", grid, lambda lr: attempt(inner, lr, **fixed), 1, arm=arm, pairs=len(inner), **fixed)

        def ce() -> dict[str, Any]:
            return rate("ce", lambda some, lr: judge("ce", self.ce(some, lr, c.epochs, read)[1]))

        def dpo() -> dict[str, Any]:
            states, curves = self.ce(inner, picks["ce"]["lr"], picks["ce"]["epochs"], read)
            middle = sorted(c.betas)[len(c.betas) // 2]
            refs, base = self.references(states, pairs, middle), curves[0][-1] - curves[1][-1]

            def attempt(some: np.ndarray, lr: float, beta: float = middle) -> list[tuple[float, float]]:
                return judge("dpo", self.dpo(states, refs, some, lr, beta, c.epochs, read)[1], base)

            def betas(best: dict[str, Any]) -> dict[str, Any]:
                others = [b for b in c.betas if b != middle]
                if not others:
                    return best
                other = search.run("beta", others, lambda b: attempt(few, best["lr"], b), 0, arm="dpo", pairs=len(few),
                                   lr=best["lr"])
                return max(best, other, key=search.rank)

            return rate("dpo", attempt, betas, beta=middle) | {"ce_auc": auc(base, is_a)}

        def classifier() -> dict[str, Any]:
            return rate("classifier", lambda some, lr: search.judge(
                "classifier", self.classifier(some, lr, c.epochs, read)[1], is_a))

        refused: dict[str, Any] = {}
        for arm, pick in (("ce", ce), ("dpo", dpo), ("classifier", classifier)):
            if arm not in c.arms:
                continue
            if arm == "dpo" and "ce" in refused:
                refused[arm] = "it starts from the ce arm"
                continue
            try:
                picks[arm] = pick()
            except GateRefused as exc:  # The other arms go on. The caller has to report this one.
                refused[arm] = exc.args[0]
        calibration = {arm: calibrate(scores, is_a) for arm, (_, scores) in search.kept.items() if arm in picks}
        return {"picks": picks, "refused": refused, "calibration": calibration, "table": search.table,
                "train_pairs": len(inner), "held_pairs": len(held)}

    def train(self, pairs: np.ndarray, picks: Mapping[str, Any]) -> dict[str, list[Tensor]]:
        """Every arm on all of `pairs`, with the settings the search picked."""
        out: dict[str, list[Tensor]] = {}
        if "ce" in picks:
            states = self.ce(pairs, picks["ce"]["lr"], picks["ce"]["epochs"])[0]
            out |= {"ce_a": states[0], "ce_b": states[1]}
        if "dpo" in picks:
            p = picks["dpo"]
            refs = self.references(states, pairs, p["beta"])
            after = self.dpo(states, refs, pairs, p["lr"], p["beta"], p["epochs"])[0]
            out |= {"dpo_a": after[0], "dpo_b": after[1]}
        if "classifier" in picks:
            out["classifier"] = self.classifier(pairs, picks["classifier"]["lr"], picks["classifier"]["epochs"])[0]
        return out


def score_texts(
    model: PairModel, rows: AuthorRows, texts: np.ndarray, states: Mapping[str, Sequence[Tensor]],
    beta: float | None = None,
) -> dict[str, np.ndarray]:
    """What the trained models say of single texts. Log-probabilities are per token. Above 0 means A.

    ce_a, ce_b              log p of each author's model
    ce                      ce_a - ce_b
    residual_a, residual_b  log pi - log ref of each model of the dpo arm
    dpo                     ce + residual_a - residual_b
    dpo_logit               the logit of A that the anchor trains, the mean over the two models
    classifier              the classifier's logit of A
    """
    n, got, out = rows.target_tokens[texts], {}, {}
    for name in ("ce_a", "ce_b", "dpo_a", "dpo_b"):
        if name in states:
            model.load(states[name])
            got[name] = model.read(rows, texts) / n
    if "ce_a" in got:
        out |= {"ce_a": got["ce_a"], "ce_b": got["ce_b"], "ce": got["ce_a"] - got["ce_b"]}
    if "dpo_a" in got:
        a, b = (got[f"dpo_{s}"] - got[f"ce_{s}"] for s in "ab")
        out |= {"residual_a": a, "residual_b": b, "dpo": out["ce"] + a - b}
        if beta is not None:
            out["dpo_logit"] = 0.5 * beta * (a - b) * (n if model.config.margin == "sum" else 1)
    if "classifier" in states:
        *weights, w, bias = states["classifier"]
        model.load(weights)
        with torch.no_grad():
            model.head.weight.copy_(w)
            model.head.bias.copy_(bias)
        out["classifier"] = model.read(rows, texts, pooled=True)
    return out
