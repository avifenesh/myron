"""Listwise ASR training on frozen hypotheses, or directly on decoder log scores.

The original winner occupies column zero. Build serving inputs from hypotheses
alone. References enter only through the separate supervision builder. To train
a decoder, pass its differentiable sequence scores directly to the loss.
"""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from myron.asr_word_alternatives import WordAlternatives, WordReference
from myron.backends.torch_cuda.runner import TorchTrainState
from myron.protocol import ParityReport, RunConfig, SliceMetric
from myron.recipes.audio_mm import word_edit_count


def _temperature(value: float) -> float:
    if (
        not math.isfinite(value)
        or not torch.finfo(torch.float32).tiny <= value <= torch.finfo(torch.float32).max
    ):
        raise ValueError("temperature must be positive, finite and representable in float32")
    return float(value)


def _log_posterior(scores: Tensor, valid: Tensor, temperature: float) -> Tensor:
    # A finite sentinel can outrank valid, very negative sequence scores.
    # Use zeros on *entirely* masked rows so log_softmax has a finite maximum.
    dtype = torch.float64 if scores.dtype == torch.float64 else torch.float32
    masked = scores.to(dtype).masked_fill(~valid, -torch.inf)
    safe = masked.masked_fill(~valid.any(1, keepdim=True), 0.0)
    centered = safe - safe.amax(1, keepdim=True)
    return (centered / temperature).log_softmax(1).masked_fill(~valid, -torch.inf)


def expected_word_edit_loss(
    scores: Tensor, edits: Tensor, valid: Tensor, *, temperature: float = 1.0
) -> Tensor:
    """Mean expected excess word edits over nonempty rows of a [batch, beam] matrix.

    Subtracting the best feasible error count per utterance leaves the gradient
    unchanged. Use raw edit counts, without dividing by utterance length. Padded
    cells are ignored even when non-finite. A singleton contributes zero risk.
    """
    temperature = _temperature(temperature)
    if scores.ndim != 2 or scores.shape != edits.shape or scores.shape != valid.shape:
        raise ValueError("scores, edits and valid must have matching [batch, beam] shapes")
    if scores.device != edits.device or scores.device != valid.device:
        raise ValueError("scores, edits and valid must be on one device")
    if not scores.is_floating_point() or valid.dtype != torch.bool:
        raise TypeError("scores must be floating point and valid must be boolean")
    if edits.dtype == torch.bool or edits.is_complex() or edits.requires_grad:
        raise TypeError("edits must be constant real counts")
    if not scores.numel():
        return scores.sum()
    if not ((torch.isfinite(scores) & torch.isfinite(edits) & (edits >= 0)) | ~valid).all():
        raise ValueError("valid hypotheses require finite scores and finite nonnegative edit counts")
    posterior = _log_posterior(scores, valid, temperature).exp()
    costs = edits.to(posterior.dtype)
    minimum = costs.masked_fill(~valid, torch.inf).amin(1, keepdim=True)
    excess = (costs - minimum).masked_fill(~valid, 0.0)
    return (posterior * excess).sum() / valid.any(1).sum().clamp_min(1)


@dataclass(frozen=True)
class NBestHypothesis:
    """One candidate with an inference-time log score and reference-free features."""

    text: str
    score: float
    features: tuple[float, ...]
    complete: bool = True


@dataclass(frozen=True)
class NBestInputs:
    features: Tensor  # [B, K, D]
    scores: Tensor  # [B, K]
    valid: Tensor  # [B, K], includes the fallback at index 0


@dataclass(frozen=True)
class NBestBatch:
    inputs: NBestInputs
    edits: Tensor  # [B, K], uncapped counts
    words: Tensor  # [B], reference lengths


def _protected(text: str) -> tuple[str, ...]:
    # Keep whole tokens, including attached prefixes, punctuation, casing,
    # version strings, currency, signed amounts and ordered repetitions.
    def protected_char(c: str) -> bool:
        return (
            c.isnumeric()
            or (c.isalpha() and not "\u0590" <= c <= "\u05ff")
            or unicodedata.category(c) == "Sc"
            or c in "+-−±%‰٪"
        )

    return tuple(token for token in text.split() if any(map(protected_char, token)))


def prepare_nbest_inputs(
    lists: Sequence[Sequence[NBestHypothesis]], *, device: str | torch.device = "cpu"
) -> NBestInputs:
    """Pad Hebrew beams and apply conservative safety checks before using labels.

    An incomplete or empty first choice is frozen. Later choices must be
    complete, nonempty, distinct and preserve the protected tokens. The
    baseline must be the highest-scoring eligible path, ties allowed.
    """
    if not lists or any(not row for row in lists):
        raise ValueError("every utterance needs a fallback hypothesis")
    width = len(lists[0][0].features)
    if not width:
        raise ValueError("expected at least one inference feature")
    shape = len(lists), max(map(len, lists))
    features = torch.zeros((*shape, width), dtype=torch.float32)
    scores = torch.zeros(shape, dtype=torch.float32)
    valid = torch.zeros(shape, dtype=torch.bool)
    for i, row in enumerate(lists):
        first = row[0]
        signature = _protected(first.text)
        seen: set[str] = set()
        for j, hyp in enumerate(row):
            if len(hyp.features) != width or not isinstance(hyp.complete, bool):
                raise ValueError("inconsistent feature width or completion flag")
            text = " ".join(hyp.text.split())
            if j and (
                not first.complete
                or not any(c.isalpha() for c in first.text)
                or "\ufffd" in first.text
                or not hyp.complete
                or not any(c.isalpha() for c in text)
                or "\ufffd" in text
                or text in seen
                or _protected(text) != signature
            ):
                continue
            if hyp.score > first.score:
                raise ValueError("the original winner must rank first")
            seen.add(text)
            valid[i, j] = True
            scores[i, j] = hyp.score
            features[i, j] = torch.as_tensor(hyp.features, dtype=torch.float32)
    if not torch.isfinite(features).all() or not torch.isfinite(scores).all():
        raise ValueError("non-finite features or scores")
    return NBestInputs(features.to(device), scores.to(device), valid.to(device))


def prepare_nbest_batch(
    lists: Sequence[Sequence[NBestHypothesis]],
    references: Sequence[str],
    *,
    tokenize: Callable[[str], Sequence[str]] = str.split,
    reference_alternatives: Sequence[Sequence[WordAlternatives]] | None = None,
    exact_alternatives: bool = False,
    device: str | torch.device = "cpu",
) -> NBestBatch:
    """Attach word costs using exactly the caller's evaluation tokenization.

    Optionally supply one list of spans per tokenized reference, empty for
    literal rows. Variants are already tokenized and affect only edit costs.
    The denominator is always the length of the original tokenized reference.
    Set exact_alternatives to require contiguous, whole matches for extra
    readings. Edits against the original reference are always allowed.
    """
    if type(exact_alternatives) is not bool:
        raise TypeError("exact_alternatives must be a bool")
    if reference_alternatives is not None:
        if isinstance(
            reference_alternatives, (str, bytes, bytearray)
        ) or not isinstance(reference_alternatives, Sequence):
            raise TypeError("expected a sequence of word span lists")
        if len(reference_alternatives) != len(references):
            raise ValueError("expected one word span list per reference")
    if len(lists) != len(references):
        raise ValueError("expected one reference per list")
    inputs = prepare_nbest_inputs(lists, device=device)
    ref_words = [tokenize(text) for text in references]
    edits = torch.zeros(inputs.valid.shape, dtype=torch.long)
    for i, (row, ref) in enumerate(zip(lists, ref_words, strict=True)):
        network = (
            WordReference(ref, reference_alternatives[i])
            if reference_alternatives is not None
            else None
        )
        for j, hyp in enumerate(row):
            tokens = tokenize(hyp.text)
            edits[i, j] = (
                network.edit_count(tokens, exact_alternatives=exact_alternatives)
                if network is not None
                else word_edit_count(ref, tokens)
            )
    lengths = torch.tensor(list(map(len, ref_words)), dtype=torch.long)
    return NBestBatch(inputs, edits.to(device), lengths.to(device))


class NBestRescorer(nn.Module):
    """Zero-initialized residual over a fixed first-pass score."""

    def __init__(self, num_features: int) -> None:
        super().__init__()
        self.residual = nn.Linear(num_features, 1, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.residual.weight)

    def forward(self, inputs: NBestInputs) -> Tensor:
        # Even a zero gradient multiplied by NaN padding poisons a linear weight.
        features = inputs.features.masked_fill(~inputs.valid.unsqueeze(-1), 0.0)
        delta = self.residual(features).squeeze(-1)
        return (inputs.scores + delta).masked_fill(~inputs.valid, -torch.inf)

    @torch.no_grad()
    def select(self, inputs: NBestInputs) -> Tensor:
        """Return indices only, with the first path winning ties and numerical failures."""
        scores = self(inputs)
        finite = (torch.isfinite(scores) | ~inputs.valid).all(1)
        return scores.argmax(1).masked_fill(~finite, 0)


class AsrNBestRecipe:
    """Train a residual selector using Myron's optimizer, resume and slice gates.

    Supply a repeatable stream of prepacked batches in a fixed order, and a
    primary validation slice plus optional overlapping safeguards. Only the
    head is trainable. To train larger networks use expected_word_edit_loss.
    """

    def __init__(
        self,
        train: Sequence[NBestBatch],
        validation: Mapping[str, Sequence[NBestBatch]],
        *,
        temperature: float = 1.0,
    ) -> None:
        self.train = tuple(train)
        self.validation = {name: tuple(batches) for name, batches in validation.items()}
        self.temperature = _temperature(temperature)
        if not self.train or any(not batches for batches in self.validation.values()):
            raise ValueError("empty training or validation stream")
        probe = self.train[0].inputs
        self.width = probe.features.shape[-1]
        self.device = probe.features.device
        for batches in (self.train, *self.validation.values()):
            for batch in batches:
                inputs = batch.inputs
                shape = inputs.valid.shape
                if (
                    len(shape) != 2
                    or min(shape) == 0
                    or inputs.scores.shape != shape
                    or inputs.features.shape != (*shape, self.width)
                    or batch.edits.shape != shape
                    or batch.words.shape != shape[:1]
                    or inputs.valid.dtype != torch.bool
                    or inputs.features.dtype != torch.float32
                    or inputs.scores.dtype != torch.float32
                    or inputs.features.requires_grad
                    or inputs.scores.requires_grad
                    or batch.words.dtype not in (torch.int32, torch.int64)
                    or batch.edits.dtype not in (torch.int32, torch.int64)
                    or any(
                        t.device != self.device
                        for t in (inputs.features, inputs.scores, inputs.valid, batch.edits, batch.words)
                    )
                    or not (
                        inputs.valid[:, 0].all()
                        & (batch.words >= 0).all()
                        & ((batch.edits >= 0) | ~inputs.valid).all()
                        & (torch.isfinite(inputs.features).all(-1) | ~inputs.valid).all()
                        & (torch.isfinite(inputs.scores) | ~inputs.valid).all()
                        & ((inputs.scores <= inputs.scores[:, :1]) | ~inputs.valid).all()
                    )
                ):
                    raise ValueError("invalid N-best batch or missing fallback")

    def resume_identity(self) -> str:
        """Hash the ordered, prepacked streams before consuming the saved cursor."""
        digest = hashlib.sha256()

        def header(*fields: object) -> None:
            digest.update(json.dumps(fields, separators=(",", ":"), allow_nan=False).encode() + b"\n")

        header("asr-nbest", 1, self.temperature)
        for name, batches in ((None, self.train), *sorted(self.validation.items())):
            header(name, len(batches))
            for batch in batches:
                x = batch.inputs
                for tensor in (x.features, x.scores, x.valid, batch.edits, batch.words):
                    array = tensor.detach().contiguous().cpu().numpy()
                    header(array.dtype.str, array.shape, array.nbytes)
                    digest.update(memoryview(array).cast("B"))
        return digest.hexdigest()

    def build_state(self, cfg: RunConfig) -> TorchTrainState:
        if not cfg.higher_is_better:
            raise ValueError("ASR slice scores are higher-is-better")
        return TorchTrainState(model=NBestRescorer(self.width).to(self.device))

    def build_data(self, cfg: RunConfig) -> tuple[Iterable[NBestBatch], Mapping[str, Iterable[NBestBatch]]]:
        if self.validation and cfg.primary_metric not in self.validation:
            raise ValueError("name an explicit primary metric to avoid counting overlapping slices twice")
        return self.train, self.validation

    @torch.no_grad()
    def parity_gate(self, state: TorchTrainState) -> ParityReport:
        """Compare the serving path against the original valid lists on CPU in float64."""
        inputs = self.train[0].inputs
        actual = _log_posterior(state.model(inputs), inputs.valid, self.temperature).double().cpu()
        indices = state.model.select(inputs).cpu()
        valid = inputs.valid.cpu()
        prior = inputs.scores.double().cpu()
        wanted = (prior.masked_fill(~valid, -torch.inf) / self.temperature).log_softmax(1)
        error = float((actual[valid] - wanted[valid]).abs().max())
        match = float((indices == 0).float().mean())
        margin = float((prior[:, 0] - prior.gather(1, indices[:, None]).squeeze(1)).max())
        drift = max(float(p.abs().max()) for p in state.model.parameters())
        return ParityReport(
            passed=drift == 0 and error <= 1e-5 and match == 1.0,
            max_state_abs_err=drift,
            max_top5_logprob_err=error,
            greedy_match_rate=match,
            max_mismatch_tie_margin=margin,
            detail=f"residual={drift:g} logprob={error:g} baseline_match={match:g}",
        )

    def forward_and_loss(
        self, state: TorchTrainState, batch: NBestBatch
    ) -> tuple[Tensor, Mapping[str, float]]:
        scores = state.model(batch.inputs)
        loss = expected_word_edit_loss(
            scores, batch.edits, batch.inputs.valid, temperature=self.temperature
        )
        return loss, {"utterances": float(len(scores))}

    @torch.no_grad()
    def evaluate_slice(
        self, state: TorchTrainState, slice_name: str, batches: Iterable[NBestBatch]
    ) -> SliceMetric:
        """Report 1 - corpus WER, or the clean fraction for an all-silent slice."""
        totals = torch.zeros(8, dtype=torch.long, device=self.device)
        count = 0
        for batch in batches:
            idx = state.model.select(batch.inputs)
            count += len(idx)
            errors = batch.edits.gather(1, idx[:, None]).squeeze(1)
            diff = errors - batch.edits[:, 0]
            silent = batch.words == 0
            totals += torch.stack(
                [
                    errors.sum(),
                    batch.words.sum(),
                    silent.sum(),
                    (silent & (errors > 0)).sum(),
                    (idx != 0).sum(),
                    (-diff).clamp_min(0).sum(),
                    diff.clamp_min(0).sum(),
                    (errors == 0).sum(),
                ]
            )
        if not count:
            raise ValueError(f"empty validation slice {slice_name!r}")
        edits, words, silent, false_speech, changed, saved, added, exact = totals.tolist()
        score = 1.0 - (edits / words if words else false_speech / count)
        return SliceMetric(
            score,
            count,
            {
                "edits": edits,
                "words": words,
                "silent": silent,
                "false_speech": false_speech,
                "changed": changed,
                "saved": saved,
                "added": added,
                "exact": exact,
            },
        )
