"""Audit 2026-12-29, group `speech`: RNN-T loss, streaming encoder, ASR reward, empty slices and the N-best gate."""

from __future__ import annotations

import json
import math
import sys
from types import SimpleNamespace

import pytest
import torch

from myron.backends.torch_cuda.kernels import rnnt_loss as kernel
from myron.backends.torch_cuda.runner import CudaEngineRunner, TorchTrainState
from myron.contracts.val_delta import ValDeltaGate
from myron.protocol import RunConfig, SliceMetric, SliceScores
from myron.recipes.asr_nbest import (
    AsrNBestRecipe,
    NBestHypothesis,
    NBestRescorer,
    prepare_nbest_batch,
)
from myron.recipes.audio_mm import (
    AudioRnntBatch,
    StreamingFastConformerRNNT,
    StreamingRnntRecipe,
    compute_verifiable_asr_reward,
    word_error_rate_tokens,
)
from myron.recipes.drafter_tether import ZeroKvDrafterRecipe

N_MELS = 5
# Clip lengths with every remainder modulo the subsampling stride of 4, and a clip of one mel frame.
LENGTHS = (43, 42, 41, 40, 1)
# 100 encoder frames. The last ones are further from every clip than the 64 frames of left context.
PADDED = 400


def _asr(n_layers: int = 3) -> StreamingFastConformerRNNT:
    """FP64, so that a leak stands out from rounding."""
    torch.manual_seed(0)
    return StreamingFastConformerRNNT(
        vocab_size=7, n_mels=N_MELS, d_encoder=16, d_pred=8, d_joint=8, n_heads=4, n_layers=n_layers
    ).double()


def _clips() -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    return [torch.randn(n, N_MELS, dtype=torch.float64, generator=generator) for n in LENGTHS]


def _batch(clips, texts, frames: int = PADDED, fill: float = 0.0) -> AudioRnntBatch:
    mel = torch.full((len(clips), frames, N_MELS), fill, dtype=torch.float64)
    for row, clip in zip(mel, clips):
        row[: len(clip)] = clip
    width = max(1, *map(len, texts))
    return AudioRnntBatch(
        mel_features=mel,
        mel_lengths=torch.tensor([len(clip) for clip in clips], dtype=torch.int32),
        targets=torch.tensor([text + [0] * (width - len(text)) for text in texts], dtype=torch.int32),
        target_lengths=torch.tensor([len(text) for text in texts], dtype=torch.int32),
    )


def _recipe(model: StreamingFastConformerRNNT, train=(), slices=None) -> StreamingRnntRecipe:
    return StreamingRnntRecipe(lambda: model, train, slices or {}, lookahead_choices=(3,))


# ---------------------------------------------------------------------------
# RC2-3: the loss passed torchaudio the lattice at the padded size of the whole batch.
# ---------------------------------------------------------------------------


def _checked_rnnt_loss(*, logits, targets, logit_lengths, target_lengths, blank, reduction):
    """The checks of torchaudio 2.11 (libtorchaudio/rnnt/cpu/compute.cpp and gpu/compute.cu), then a scalar DP."""
    lengths = (logit_lengths, target_lengths)
    assert logits.dtype == torch.float32 and all(x.dtype == torch.int32 for x in (targets, *lengths))
    assert logits.ndim == 4 and targets.ndim == 2 and all(x.shape == logits.shape[:1] for x in lengths)
    assert len(targets) == len(logits) and all(x.is_contiguous() for x in (logits, targets, *lengths))
    if logits.shape[1] != max(logit_lengths):
        raise RuntimeError("input length mismatch")
    if logits.shape[2] != max(target_lengths) + 1:
        raise RuntimeError("output length mismatch")
    if targets.shape[1] + 1 != logits.shape[2]:
        raise RuntimeError("target length mismatch")
    assert reduction == "sum"
    clips = zip(logits, targets, logit_lengths.tolist(), target_lengths.tolist())
    return torch.stack([kernel._pure_torch_rnnt_loss_single(*clip, blank) for clip in clips]).sum()


@pytest.fixture(params=["stand-in", "installed"])
def torchaudio_calls(request, monkeypatch) -> list[tuple[int, ...]]:
    """Shapes of the logits that reach torchaudio. The stand-in covers machines without torchaudio."""
    if request.param == "installed":
        functional = pytest.importorskip("torchaudio.functional")
    else:
        functional = SimpleNamespace(rnnt_loss=_checked_rnnt_loss)
        monkeypatch.setitem(sys.modules, "torchaudio", SimpleNamespace(functional=functional))
        monkeypatch.setitem(sys.modules, "torchaudio.functional", functional)
    calls, rnnt_loss = [], functional.rnnt_loss

    def record(**kwargs):
        calls.append(tuple(kwargs["logits"].shape))
        return rnnt_loss(**kwargs)

    monkeypatch.setattr(functional, "rnnt_loss", record)
    return calls


@pytest.mark.parametrize(
    ("logit_lengths", "target_lengths", "clips_per_call", "shapes"),
    [
        pytest.param([10, 20, 8], [2, 0, 1], 9, [(2, 10, 3, 8)], id="the longest clip is silent"),
        pytest.param([12, 10, 9], [2, 1, 2], 9, [(3, 12, 3, 8)], id="padded past the longest clip"),
        pytest.param(
            [20, 18, 12, 10, 7], [1, 2, 4, 3, 2], 2, [(2, 20, 3, 8), (2, 12, 5, 8), (1, 7, 3, 8)], id="split"
        ),
    ],
)
def test_each_torchaudio_call_ends_at_its_own_longest_clip(
    torchaudio_calls, monkeypatch, logit_lengths, target_lengths, clips_per_call, shapes
) -> None:
    torch.manual_seed(0)
    n = len(logit_lengths)
    logits, targets = torch.randn(n, 20, 5, 8), torch.randint(1, 8, (n, 4), dtype=torch.int32)

    def loss_and_grad(prefer_torchaudio: bool) -> tuple[torch.Tensor, torch.Tensor]:
        z = logits.clone().requires_grad_()
        lengths = (torch.tensor(x, dtype=torch.int32) for x in (logit_lengths, target_lengths))
        loss = kernel.int32_safe_rnnt_loss(z, targets, *lengths, prefer_torchaudio_cuda=prefer_torchaudio)
        loss.backward()
        return loss.detach(), z.grad

    loss, grad = loss_and_grad(False)
    monkeypatch.setattr(kernel, "_INT32_MAX", 2 * clips_per_call * logits[0].numel())
    for prefer_torchaudio in (True, False):
        split_loss, split_grad = loss_and_grad(prefer_torchaudio)
        torch.testing.assert_close(split_loss, loss, rtol=1e-6, atol=0)
        torch.testing.assert_close(split_grad, grad, rtol=0, atol=1e-5)
    assert torchaudio_calls == shapes


def test_recipe_trains_when_the_longest_clip_is_silent(torchaudio_calls) -> None:
    model = _asr()
    clips = [torch.randn(40, N_MELS), torch.randn(80, N_MELS)]
    loss, _ = _recipe(model).forward_and_loss(TorchTrainState(model=model), _batch(clips, [[2, 3], []], frames=80))
    loss.backward()
    assert torchaudio_calls == [(1, 10, 3, 7)]
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


# ---------------------------------------------------------------------------
# RC2-1: the encoder read the padding of a batch, so a clip's loss and transcript changed with it.
# ---------------------------------------------------------------------------

FILLS = [0.0, 1e4, float("nan")]


@pytest.mark.parametrize("fill", FILLS)
@pytest.mark.parametrize("lookahead", [0, 3, 6, 13])
def test_a_clip_encodes_the_same_alone_and_in_a_padded_batch(lookahead, fill) -> None:
    model, clips = _asr(), _clips()
    batch = _batch(clips, [[]] * len(clips), fill=fill)
    encoded = model.encode(batch.mel_features, lookahead, batch.mel_lengths)
    assert torch.equal(model.encode(batch.mel_features, lookahead, mel_lengths=batch.mel_lengths), encoded)
    for frames, clip, n in zip(encoded, clips, model.subsampled_lengths(batch.mel_lengths).tolist()):
        alone = model.encode(clip[None], lookahead)[0]
        assert len(alone) == n
        torch.testing.assert_close(frames[:n], alone, rtol=0, atol=1e-10)
        assert not frames[n:].any()


def _attention_of_torch_2_4(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False):
    """Plain softmax: a query without any key becomes NaN, also in the gradient. Newer versions return zeros."""
    return (q @ k.mT / math.sqrt(q.shape[-1]) + attn_mask).softmax(-1) @ v


@pytest.mark.parametrize("oldest_torch", [False, True])
@pytest.mark.parametrize("fill", FILLS)
def test_a_training_step_does_not_depend_on_the_padding(monkeypatch, fill, oldest_torch) -> None:
    model, clips, texts = _asr(), _clips(), [[2, 3], [1], [4, 4, 5], [], [6]]
    if oldest_torch:
        monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", _attention_of_torch_2_4)

    def step(batch: AudioRnntBatch) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        model.zero_grad()
        batch.mel_features.requires_grad_()
        loss, _ = _recipe(model).forward_and_loss(TorchTrainState(model=model), batch)
        loss.backward()
        return loss.detach(), [p.grad.clone() for p in model.parameters()], batch.mel_features.grad

    losses, grads, mel_grads = zip(*(step(_batch([c], [t], frames=len(c))) for c, t in zip(clips, texts)))
    loss, grad, mel_grad = step(_batch(clips, texts, fill=fill))
    torch.testing.assert_close(loss, torch.stack(losses).mean(), rtol=1e-6, atol=0)
    for together, alone in zip(grad, zip(*grads)):
        torch.testing.assert_close(together, torch.stack(alone).mean(0), rtol=0, atol=1e-6)
    for together, alone in zip(mel_grad, mel_grads):
        n = alone.shape[1]
        torch.testing.assert_close(together[:n], alone[0] / len(clips), rtol=0, atol=1e-6)
        assert not together[n:].any()


@pytest.mark.parametrize("fill", FILLS)
def test_transcript_and_slice_score_do_not_depend_on_the_padding(fill) -> None:
    model, clips = _asr(), _clips()
    alone = [model.greedy_decode(clip[None], torch.tensor([len(clip)]))[0] for clip in clips]
    assert all(alone)
    # The references are the transcripts of the single clips, so any difference costs score.
    batch = _batch(clips, alone, fill=fill)
    assert model.greedy_decode(batch.mel_features, batch.mel_lengths) == alone
    assert _recipe(model).evaluate_slice(TorchTrainState(model=model), "dev", [batch]).score == 1.0


def test_a_clip_without_frames_does_not_depend_on_the_padding() -> None:
    model, lengths = _asr(), torch.tensor([0, 40])
    mel = torch.randn(2, 40, N_MELS, dtype=torch.float64)
    encoded = model.encode(mel, 3, lengths)
    mel[0] = float("nan")
    assert torch.equal(model.encode(mel, 3, lengths), encoded)
    assert not encoded[0, 1:].any()


def test_lengths_of_a_batch_without_padding_change_nothing() -> None:
    model, mel = _asr(), torch.randn(3, 60, N_MELS, dtype=torch.float64)
    assert torch.equal(model.encode(mel, 3, torch.tensor([60, 60, 60])), model.encode(mel, 3))


# ---------------------------------------------------------------------------
# RC2-4: the look-ahead grew with the depth, on top of a fixed chunk of 4 frames.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_layers", [1, 3])
@pytest.mark.parametrize("lookahead", [0, 3, 6, 13])
def test_a_chunk_needs_four_mel_frames_per_frame_at_any_depth(lookahead, n_layers) -> None:
    model, chunk = _asr(n_layers), lookahead + 1
    mel = torch.randn(1, 240, N_MELS, dtype=torch.float64)
    encoded = model.encode(mel, lookahead)
    for end in range(chunk, 60, chunk):
        later, last = mel.clone(), mel.clone()
        later[:, 4 * end :] = 5 * torch.randn_like(later[:, 4 * end :])
        last[:, 4 * end - 1] += 1
        for heard in (later, mel[:, : 4 * end]):
            torch.testing.assert_close(model.encode(heard, lookahead)[:, :end], encoded[:, :end], rtol=0, atol=1e-10)
        # The first frame of the chunk hears the last mel frame of the chunk.
        assert (model.encode(last, lookahead) - encoded)[0, end - chunk].abs().max() > 1e-6


def test_weights_from_before_the_chunk_change_load() -> None:
    shapes = {
        "subsample.0.weight": (16, 5, 3), "subsample.0.bias": (16,),
        "subsample.2.weight": (16, 16, 3), "subsample.2.bias": (16,),
        "enc_norms1.0.weight": (16,), "enc_norms2.0.weight": (16,),
        "enc_attns.0.in_proj_weight": (48, 16), "enc_attns.0.out_proj.weight": (16, 16),
        "enc_convs.0.weight": (16, 1, 3), "enc_convs.0.bias": (16,),
        "enc_ffns.0.0.weight": (32, 16), "enc_ffns.0.2.weight": (16, 32),
        "pred_emb.weight": (7, 8), "pred_rnn.weight_ih_l0": (24, 8), "pred_rnn.weight_hh_l0": (24, 8),
        "pred_rnn.bias_ih_l0": (24,), "pred_rnn.bias_hh_l0": (24,),
        "enc_proj.weight": (8, 16), "pred_proj.weight": (8, 8), "joint_out.weight": (7, 8), "joint_out.bias": (7,),
    }  # fmt: skip
    _asr(n_layers=1).load_state_dict({name: torch.zeros(shape) for name, shape in shapes.items()})


# ---------------------------------------------------------------------------
# RC2-5: the reward took the loop penalty from an exact transcript of a text that repeats.
# ---------------------------------------------------------------------------


def _without_penalty(ref: str, hyp: str) -> float:
    return 1.0 - min(1.5, word_error_rate_tokens(ref.lower().split(), hyp.lower().split()))


@pytest.mark.parametrize(
    "text",
    [
        "כן כן כן כן כן",
        "no no no no no",
        "המספר הוא 1000000000000",
        "ha ha ha ha ha that is funny",
        "יאללה יאללה יאללה יאללה בואו",
        "no no no no wait no no no no no",
        "1  1  1  1  1",
    ],
)
def test_an_exact_transcript_of_a_text_that_repeats_gets_the_full_reward(text) -> None:
    assert compute_verifiable_asr_reward(text, text) == 1.0
    for words in range(1, len(text.split())):
        assert compute_verifiable_asr_reward(text, " ".join(text.split()[:words])) < 1.0


@pytest.mark.parametrize(
    ("ref", "hyp"),
    [
        ("no no no no no", "oh no no no no no"),
        ("no no no no no", "so no no no no no"),  # the neighbours continue the loop, to the left
        ("no no no no no", "no no no no no note"),  # and to the right
        ("מה לא לא לא לא", "מלא לא לא לא לא"),
        ("no no no no no", "No no no no no stop"),
        ("no no\nno no  no", "no no no no no"),
        ("ha ha ha ha ha that is funny", "ha ha ha ha that is funny"),
    ],
)
def test_a_loop_of_the_reference_is_no_hallucination(ref, hyp) -> None:
    assert compute_verifiable_asr_reward(ref, hyp) == pytest.approx(_without_penalty(ref, hyp))


@pytest.mark.parametrize(
    ("ref", "hyp"),
    [
        ("no no no no no", "no no no no no no"),
        ("כן כן כן כן", "כן כן כן כן כן כן כן כן"),
        ("call 1000000000000", "call 10000000000000"),
        ("0 0 0 0 0 0 0 0", "0 0 0 0 0 0 0 0 0"),
        ("no no no no no", "ha ha ha ha ha"),
        ("no no no no then we left", "no no no no then we left no no no no"),
        ("no no no then we left", "no no no no then we left"),
        ("תודה רבה", "תודה רבה תודה רבה תודה רבה תודה רבה תודה רבה"),
        ("hello world", "hello" + " " * 12 + "world"),
        ("yes", "one two three four five six seven eight nine ten eleven twelve thirteen"),
    ],
)
def test_repetition_beyond_the_reference_keeps_its_penalty(ref, hyp) -> None:
    assert compute_verifiable_asr_reward(ref, hyp) == pytest.approx(_without_penalty(ref, hyp) - 0.6)


# ---------------------------------------------------------------------------
# RC2-7: a slice without a clip scored 0.0 over one clip, and the gate promoted it.
# ---------------------------------------------------------------------------


def _hallucinating() -> StreamingFastConformerRNNT:
    model = _asr(n_layers=1)
    torch.nn.init.constant_(model.joint_out.bias[4:5], 100.0)
    return model


def _assert_held(metric: SliceMetric) -> None:
    assert math.isnan(metric.score) and metric.count == 0 and not metric.aux
    gate = ValDeltaGate()
    for step in (0, 100):
        decision = gate.evaluate(SliceScores(step, metric.score, {"dev": metric}))
        assert [name for name, _, _ in decision.breaches] == ["dev"]
        assert not decision.promote_best and not decision.save_best_raw


def test_an_empty_slice_is_held() -> None:
    model = _asr(n_layers=1)
    _assert_held(_recipe(model).evaluate_slice(TorchTrainState(model=model), "dev", []))


def test_an_empty_slice_of_the_drafter_recipe_is_held() -> None:
    recipe = ZeroKvDrafterRecipe(lambda: None, [], {})
    state = TorchTrainState(model=None, extra={"embed_fn": None, "lm_head_weight": None})
    _assert_held(recipe.evaluate_slice(state, "dev", []))


def test_a_spent_generator_is_an_empty_slice() -> None:
    model = _hallucinating()
    recipe, state = _recipe(model), TorchTrainState(model=model)
    clips = [torch.zeros(16, N_MELS)] * 2
    batches = (batch for batch in [_batch(clips, [[], []], frames=16)])
    metric = recipe.evaluate_slice(state, "dev", batches)
    assert (metric.score, metric.count) == (0.0, 2)
    assert metric.aux == {"nonspeech_clips": 2, "nonspeech_hallucination_rate": 1.0}
    _assert_held(recipe.evaluate_slice(state, "dev", batches))


def test_a_slice_without_silence_has_no_hallucination_rate() -> None:
    model = _hallucinating()
    batch = _batch([torch.zeros(16, N_MELS)] * 3, [[4], [5], [6]], frames=16)
    metric = _recipe(model).evaluate_slice(TorchTrainState(model=model), "dev", [batch])
    assert metric.count == 3 and metric.aux == {"nonspeech_clips": 0}


def test_an_empty_slice_stops_the_run_before_it_trains(tmp_path) -> None:
    """The gate would hold every checkpoint of such a run, and best/ would never be written."""
    batch = _batch(_clips(), [[2, 3], [1], [4, 4, 5], [], [6]])
    cfg = RunConfig(tmp_path, total_steps=2, warmup_steps=0, eval_every=1, ckpt_every=1)
    with pytest.raises(ValueError, match="nothing to score in non_speech,"):
        CudaEngineRunner(cfg).run(_recipe(_asr(n_layers=1), [batch, batch], {"dev": [batch], "non_speech": []}))
    assert (tmp_path / "log.jsonl").read_text() == "" and not list(tmp_path.glob("*/*"))
    receipt = CudaEngineRunner(cfg).run(_recipe(_asr(n_layers=1), [batch, batch], {"dev": [batch]}))
    assert receipt.completed_steps == 2 and (tmp_path / "best" / "weights.pt").exists()


# ---------------------------------------------------------------------------
# RC2-6: the N-best gate refused an untouched model when score spread / temperature was large.
# ---------------------------------------------------------------------------


class _Changed(NBestRescorer):
    """No residual, and scores that differ from the baseline by a function of them."""

    def __init__(self, change) -> None:
        super().__init__(1)
        self.change = change

    def forward(self, inputs):
        return self.change(super().forward(inputs))


def _nbest(scores: list[list[float]], temperature: float) -> AsrNBestRecipe:
    rows = [[NBestHypothesis("א" * (i + 1), score, (float(i),)) for i, score in enumerate(row)] for row in scores]
    batch = prepare_nbest_batch(rows, [row[-1].text for row in rows])
    assert batch.inputs.valid.all()
    return AsrNBestRecipe([batch], {"primary": [batch]}, temperature=temperature)


LOW_TEMPERATURE = ([[-17.31, -24.83, -31.07, -45.5]], 0.1)


@pytest.mark.parametrize("spread", [30.0, 300.0, 3000.0])
@pytest.mark.parametrize("temperature", [1.3, 0.3, 0.05, 0.001])
def test_gate_accepts_the_untouched_model_at_any_spread(tmp_path, spread, temperature) -> None:
    generator = torch.Generator().manual_seed(3)
    scores = (-spread * torch.rand(64, 5, generator=generator) - 7.3).sort(1, descending=True).values
    recipe = _nbest(scores.tolist(), temperature)
    report = recipe.parity_gate(recipe.build_state(RunConfig(tmp_path)))
    assert report.passed, report.detail


def test_a_run_at_a_low_temperature_starts(tmp_path) -> None:
    cfg = RunConfig(tmp_path, total_steps=2, warmup_steps=0, lr=0.05, eval_every=1, ckpt_every=2)
    assert CudaEngineRunner(cfg).run(_nbest(*LOW_TEMPERATURE)).completed_steps == 2


def _second_choice_off(scores: torch.Tensor) -> torch.Tensor:
    return scores - torch.tensor([[0.0, 1e-5, 0.0]])


@pytest.mark.parametrize(
    ("scores", "temperature", "change"),
    [
        pytest.param(*LOW_TEMPERATURE, lambda x: x.half().float(), id="half precision"),
        pytest.param(*LOW_TEMPERATURE, lambda x: x * (1 + 1e-5), id="scaled"),
        pytest.param(*LOW_TEMPERATURE, lambda x: x * float("nan"), id="NaN"),
        # The third choice alone may be off by 0.05 nats here. That allowance is not for the second one.
        pytest.param([[-1.0, -2.0, -1000.0]], 0.01, _second_choice_off, id="one likely choice"),
    ],
)
def test_gate_still_refuses_scores_that_are_off_by_more_than_rounding(tmp_path, scores, temperature, change) -> None:
    recipe = _nbest(scores, temperature)
    assert not recipe.parity_gate(TorchTrainState(model=_Changed(change))).passed
    state = recipe.build_state(RunConfig(tmp_path))
    assert recipe.parity_gate(state).passed
    torch.nn.init.constant_(state.model.residual.weight, 1e-6)
    assert not recipe.parity_gate(state).passed
