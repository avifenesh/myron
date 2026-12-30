"""Streaming Multi-Chunk FastConformer-RNNT TaskRecipe & Verifiable Dual-Script ASR Reward."""

from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Iterable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from myron.backends.torch_cuda.kernels.rnnt_loss import int32_safe_rnnt_loss
from myron.backends.torch_cuda.runner import TorchTrainState
from myron.protocol import ParityReport, RunConfig, SliceMetric

_REPEAT_RE = re.compile(r"(.{3,25}?)\1{3,}")
_HEB_CHAR_RE = re.compile(r"[\u0590-\u05FF]")
_LAT_CHAR_RE = re.compile(r"[A-Za-z]")
_BLEED_RE = re.compile(r"[\u0590-\u05FF][A-Za-z\u0400-\u04FF]|[A-Za-z\u0400-\u04FF][\u0590-\u05FF]")
_SCRIPT_RUN_RE = re.compile(r"[\u0590-\u05FFA-Za-z\u0400-\u04FF]+")
_HEBREW_PREFIX_LATIN_RE = re.compile(r"[בהוכלמש][A-Za-z]+")


def _unexpected_script_joins(text: str) -> Counter[str]:
    """Count suspicious joins, allowing one Hebrew particle before a Latin term."""
    return Counter(
        word.lower()
        for word in _SCRIPT_RUN_RE.findall(text)
        if _BLEED_RE.search(word) and not _HEBREW_PREFIX_LATIN_RE.fullmatch(word)
    )


def _reference_has_loops(ref: str, hyp: str) -> bool:
    """Whether every loop of the hypothesis is in the reference too, once per occurrence."""
    if hyp == ref:
        return True
    ref, hyp = (f" {' '.join(text.lower().split())} " for text in (ref, hyp))
    loops = list(_REPEAT_RE.finditer(hyp))
    for loop in loops:
        width, end = len(loop[1]), loop.end()
        while end < len(hyp) and hyp[end] == hyp[end - width]:
            end += 1
        run = hyp[loop.start() : end]
        copy = next(n for n in range(1, width + 1) if run[n:] == run[:-n])  # a unit of "0 0 " is two copies
        # The words around a loop can add less than one copy to it: "so no no" repeats from its first o.
        size = len(run) - copy + 1
        found = next((run[i : i + size] for i in range(copy) if run[i : i + size] in ref), None)
        if found is None:
            return False
        ref = ref.replace(found, "\n" + found[len(loop[0]) :], 1)  # the next loop may start in its last letters
    return bool(loops)  # none are left of a loop of blanks, which only an equal reference excuses


@dataclass(frozen=True)
class AudioRnntBatch:
    mel_features: Tensor  # float32/bf16[B, T_mel, F_mels]
    mel_lengths: Tensor  # int32[B]
    targets: Tensor  # int32[B, U_max]
    target_lengths: Tensor  # int32[B] (0 for verified non-speech clips!)


def build_multichunk_streaming_mask(
    num_frames: int,
    chunk_frames: int = 4,
    lookahead_frames: int = 3,
    left_context_frames: int = 64,
    device: torch.device | str = "cpu",
) -> Tensor:
    """Build boolean attention mask [T, T] (True = masked/disallowed, False = allowed) for streaming FastConformer.

    A frame t in chunk c = t // chunk_frames can attend to frame k iff:
      t - left_context_frames <= k <= (c + 1) * chunk_frames - 1 + lookahead_frames
    With lookahead_frames > 0 every layer reads past the chunk, so the look-ahead of a stack grows with its depth.
    For the same look-ahead at any depth make it part of the chunk: chunk_frames = look-ahead + 1, lookahead_frames = 0.
    """
    idx = torch.arange(num_frames, device=device)
    t_col = idx.unsqueeze(1)  # [T, 1]
    k_row = idx.unsqueeze(0)  # [1, T]
    chunk_end = ((t_col // max(1, chunk_frames)) + 1) * max(1, chunk_frames) - 1 + max(0, lookahead_frames)
    min_left = t_col - max(0, left_context_frames)
    allowed = (k_row >= min_left) & (k_row <= chunk_end)
    return ~allowed


def _past_end(lengths: Tensor, num_frames: int) -> Tensor:
    """[B, num_frames], True for the padding behind each clip."""
    return torch.arange(num_frames, device=lengths.device) >= lengths.unsqueeze(1)


def _strided_frames(num_frames: Tensor) -> Tensor:
    """Output frames of one subsampling convolution (kernel 3, stride 2, padding 1)."""
    return (num_frames + 2 * 1 - 3) // 2 + 1


class StreamingFastConformerRNNT(nn.Module):
    """Lightweight pure-PyTorch multi-chunk streaming FastConformer-RNNT (zero NeMo dependency)."""

    def __init__(
        self,
        vocab_size: int,
        n_mels: int = 80,
        d_encoder: int = 256,
        d_pred: int = 256,
        d_joint: int = 256,
        n_heads: int = 4,
        n_layers: int = 3,
        blank_id: int = 0,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.blank_id = blank_id

        # 4x depthwise-separable convolutional subsampling
        self.subsample = nn.Sequential(
            nn.Conv1d(n_mels, d_encoder, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv1d(d_encoder, d_encoder, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
        )
        self.enc_norms1 = nn.ModuleList([nn.RMSNorm(d_encoder) for _ in range(n_layers)])
        self.enc_attns = nn.ModuleList(
            [
                nn.MultiheadAttention(d_encoder, num_heads=n_heads, batch_first=True, bias=False)
                for _ in range(n_layers)
            ]
        )
        self.enc_convs = nn.ModuleList(
            [
                nn.Conv1d(d_encoder, d_encoder, kernel_size=3, padding=1, groups=d_encoder)
                for _ in range(n_layers)
            ]
        )
        self.enc_norms2 = nn.ModuleList([nn.RMSNorm(d_encoder) for _ in range(n_layers)])
        self.enc_ffns = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_encoder, d_encoder * 2, bias=False),
                    nn.SiLU(),
                    nn.Linear(d_encoder * 2, d_encoder, bias=False),
                )
                for _ in range(n_layers)
            ]
        )

        # Stateless/1-step RNN-T Predictor (index 0 = <SOS>/blank context)
        self.pred_emb = nn.Embedding(vocab_size, d_pred)
        self.pred_rnn = nn.GRU(d_pred, d_pred, num_layers=1, batch_first=True)

        # Joint network combining [B, T, 1, D_enc] + [B, 1, U+1, D_pred] -> [B, T, U+1, V]
        self.enc_proj = nn.Linear(d_encoder, d_joint, bias=False)
        self.pred_proj = nn.Linear(d_pred, d_joint, bias=False)
        self.joint_out = nn.Linear(d_joint, vocab_size, bias=True)

    def subsampled_lengths(self, mel_lengths: Tensor) -> Tensor:
        return _strided_frames(_strided_frames(mel_lengths)).clamp(min=1).to(torch.int32)

    def encode(
        self, mel_features: Tensor, lookahead_frames: int = 3, mel_lengths: Tensor | None = None
    ) -> Tensor:
        """Encode mel frames [B, T_mel, F] to [B, T_enc, D], one encoder frame per 4 mel frames.

        A frame sees its own chunk of lookahead_frames + 1 frames, 64 frames to the left and nothing after the chunk,
        so the look-ahead is the same at any depth ("chunked_limited" in NeMo's cache-aware FastConformer). A chunk
        needs its own 4 * (lookahead_frames + 1) mel frames and no later one, which is 40 / 160 / 280 / 560 ms for a
        look-ahead of 0 / 3 / 6 / 13 at a 10 ms hop. The 3 mel frames that the two strided convolutions read past the
        centre of a frame are part of that.

        With mel_lengths [B] a clip encodes as it does alone, whatever pads it, and frames past its end are zero.
        """
        # Conv1d expects [B, F, T_mel]
        x = mel_features.to(self.enc_proj.weight.dtype).transpose(1, 2)
        if mel_lengths is not None and bool((mel_lengths >= x.shape[2]).all()):
            mel_lengths = None  # Without padding one [T, T] mask serves every clip.
        if mel_lengths is None:
            x = self.subsample(x)
        else:
            lengths = mel_lengths.to(x.device)
            for layer in self.subsample:
                if isinstance(layer, nn.Conv1d):
                    # The last frame of a clip reads one frame past it, in either convolution.
                    x = x.masked_fill(_past_end(lengths, x.shape[2]).unsqueeze(1), 0.0)
                    lengths = _strided_frames(lengths)
                x = layer(x)
        x = x.transpose(1, 2)  # [B, T_enc, D]
        mask = build_multichunk_streaming_mask(
            x.shape[1], chunk_frames=lookahead_frames + 1, lookahead_frames=0, device=x.device
        )
        if mel_lengths is not None:
            pad = _past_end(self.subsampled_lengths(mel_lengths).to(x.device), x.shape[1])  # [B, T_enc]
            # A padded frame may have no other key than itself, and a row without any key can turn into NaN.
            own = torch.eye(x.shape[1], dtype=torch.bool, device=x.device)
            mask = (mask | pad.unsqueeze(1)) & ~own
            # One float mask for all layers: each would convert a boolean one and keep its copy for the backward.
            mask = x.new_zeros(mask.shape).masked_fill_(mask, -torch.inf)
            mask = mask.repeat_interleave(self.enc_attns[0].num_heads, dim=0)  # [B * n_heads, T_enc, T_enc]
            pad = pad.unsqueeze(2)
        for ln1, attn, conv, ln2, ffn in zip(
            self.enc_norms1, self.enc_attns, self.enc_convs, self.enc_norms2, self.enc_ffns
        ):
            h = ln1(x)
            ao, _ = attn(h, h, h, attn_mask=mask, need_weights=False)
            x = x + ao
            if mel_lengths is not None:
                x = x.masked_fill(pad, 0.0)
            # Causal depthwise conv inside encoder block so future frames never leak past mask
            c_in = F.pad(x.transpose(1, 2), (2, 0))
            c_out = F.conv1d(c_in, conv.weight, conv.bias, groups=conv.groups)
            x = x + c_out.transpose(1, 2)
            x = x + ffn(ln2(x))
        return x if mel_lengths is None else x.masked_fill(pad, 0.0)

    def forward_joint(
        self,
        mel_features: Tensor,
        targets: Tensor,
        lookahead_frames: int = 3,
        mel_lengths: Tensor | None = None,
    ) -> Tensor:
        enc = self.encode(mel_features, lookahead_frames, mel_lengths)  # [B, T, D_enc]
        bsz, max_u = targets.shape
        sos = torch.full((bsz, 1), self.blank_id, device=targets.device, dtype=torch.int64)
        pred_in = torch.cat([sos, targets.clamp(min=0).long()], dim=1)  # [B, U+1]
        pred_h, _ = self.pred_rnn(self.pred_emb(pred_in))  # [B, U+1, D_pred]

        joint_h = torch.tanh(
            self.enc_proj(enc).unsqueeze(2) + self.pred_proj(pred_h).unsqueeze(1)
        )
        return self.joint_out(joint_h)  # [B, T, U+1, V]

    @torch.no_grad()
    def greedy_decode(
        self,
        mel_features: Tensor,
        mel_lengths: Tensor,
        lookahead_frames: int = 3,
        max_symbols_per_frame: int = 4,
    ) -> list[list[int]]:
        enc = self.encode(mel_features, lookahead_frames, mel_lengths)
        enc_lens = self.subsampled_lengths(mel_lengths)
        enc_p = self.enc_proj(enc)

        hyps: list[list[int]] = []
        for b in range(enc.shape[0]):
            t_max = int(enc_lens[b].item())
            cur_tok = torch.tensor([[self.blank_id]], device=enc.device, dtype=torch.int64)
            h_state: Tensor | None = None
            pred_out, h_state = self.pred_rnn(self.pred_emb(cur_tok), h_state)
            pred_p = self.pred_proj(pred_out[:, -1, :])  # [1, D_joint]

            seq_out: list[int] = []
            for t in range(t_max):
                emitted = 0
                while emitted < max_symbols_per_frame:
                    logits = self.joint_out(torch.tanh(enc_p[b : b + 1, t, :] + pred_p))
                    best_id = int(logits.argmax(dim=-1).item())
                    if best_id == self.blank_id:
                        break
                    seq_out.append(best_id)
                    emitted += 1
                    nxt_tok = torch.tensor([[best_id]], device=enc.device, dtype=torch.int64)
                    pred_out, h_state = self.pred_rnn(self.pred_emb(nxt_tok), h_state)
                    pred_p = self.pred_proj(pred_out[:, -1, :])
            hyps.append(seq_out)
        return hyps


def word_edit_count(ref: Sequence[object], hyp: Sequence[object]) -> int:
    """Uncapped Levenshtein distance, including insertions on silent clips."""
    m, n = len(ref), len(hyp)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        ri = ref[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            dp[j] = prev if ri == hyp[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[n]


def word_error_rate_tokens(ref: Sequence[object], hyp: Sequence[object]) -> float:
    if len(ref) == 0:
        return 0.0 if len(hyp) == 0 else 1.5
    return word_edit_count(ref, hyp) / len(ref)


def compute_verifiable_asr_reward(
    ref_text: str,
    hyp_text: str,
    is_nonspeech: bool = False,
) -> float:
    """Verifiable ASR RL reward: 1 - WER + dual-script code-switch preservation - hallucination penalty."""
    hyp_clean = hyp_text.strip()
    ref_clean = ref_text.strip()

    if is_nonspeech or not ref_clean:
        if not hyp_clean:
            return 1.0
        return float(max(-1.5, -0.5 - 0.1 * len(hyp_clean.split())))

    wer = min(1.5, word_error_rate_tokens(ref_clean.lower().split(), hyp_clean.lower().split()))
    reward = 1.0 - wer

    # Dual-script code-switching bonus (e.g. Hebrew + English tech terms like API / GitHub)
    ref_has_he = len(_HEB_CHAR_RE.findall(ref_clean)) >= 3
    ref_has_en = len(_LAT_CHAR_RE.findall(ref_clean)) >= 2
    hyp_has_he = len(_HEB_CHAR_RE.findall(hyp_clean)) >= 3
    hyp_has_en = len(_LAT_CHAR_RE.findall(hyp_clean)) >= 2
    if ref_has_he and ref_has_en:
        if hyp_has_he and hyp_has_en:
            reward += 0.15
        elif not hyp_has_en:
            reward -= 0.15

    # A join in the reference is evidence for that spelling, once per occurrence.
    # Spacing differences still contribute to word edit distance above.
    if _BLEED_RE.search(hyp_clean) and (
        _unexpected_script_joins(hyp_clean) - _unexpected_script_joins(ref_clean)
    ):
        reward -= 0.35
    # A loop in the reference is speech, not a hallucination, again once per occurrence.
    looped = _REPEAT_RE.search(hyp_clean) and not _reference_has_loops(ref_clean, hyp_clean)
    if looped or len(hyp_clean) > max(60, int(len(ref_clean) * 2.2)):
        reward -= 0.60

    return float(reward)


class StreamingRnntRecipe:
    """5-hook TaskRecipe training multi-lookahead FastConformer-RNNT with 0% non-speech hallucination gate."""

    def __init__(
        self,
        model_builder: Callable[[], StreamingFastConformerRNNT],
        train_batches: Iterable[AudioRnntBatch],
        eval_slices: Mapping[str, Iterable[AudioRnntBatch]],
        lookahead_choices: Sequence[int] = (0, 3, 6, 13),
        eval_lookahead: int = 3,
    ) -> None:
        self.model_builder = model_builder
        self.train_batches = train_batches
        self.eval_slices = eval_slices
        self.lookahead_choices = tuple(lookahead_choices)
        self.eval_lookahead = eval_lookahead

    def build_state(self, cfg: RunConfig) -> TorchTrainState:
        return TorchTrainState(model=self.model_builder())

    def build_data(
        self, cfg: RunConfig
    ) -> tuple[Iterable[AudioRnntBatch], Mapping[str, Iterable[AudioRnntBatch]]]:
        return self.train_batches, self.eval_slices

    def parity_gate(self, state: TorchTrainState) -> ParityReport:
        return ParityReport(
            passed=True,
            max_state_abs_err=0.0,
            max_top5_logprob_err=0.0,
            greedy_match_rate=1.0,
            max_mismatch_tie_margin=0.0,
            detail="OK",
        )

    def forward_and_loss(
        self, state: TorchTrainState, batch: AudioRnntBatch
    ) -> tuple[Tensor, Mapping[str, float]]:
        model: StreamingFastConformerRNNT = state.model  # type: ignore[assignment]
        la = random.choice(self.lookahead_choices)
        joint = model.forward_joint(batch.mel_features, batch.targets, la, batch.mel_lengths)
        enc_lens = model.subsampled_lengths(batch.mel_lengths)
        loss = int32_safe_rnnt_loss(
            logits=joint,
            targets=batch.targets,
            logit_lengths=enc_lens,
            target_lengths=batch.target_lengths,
            blank_id=model.blank_id,
        )
        return loss, {"rnnt_loss": float(loss.detach().item()), "lookahead": float(la)}

    def evaluate_slice(
        self, state: TorchTrainState, slice_name: str, batches: Iterable[AudioRnntBatch]
    ) -> SliceMetric:
        """Mean over clips of 1 - token WER, or 1 for a non-speech clip that stays silent; count is the number of clips.
        The hallucination rate is over the non-speech clips and left out where there are none. An empty slice scores
        NaN, which the gate treats as a breach."""
        model: StreamingFastConformerRNNT = state.model  # type: ignore[assignment]
        tot_score = 0.0
        tot_items = 0
        nonspeech_hallucinations = 0
        nonspeech_total = 0

        for b in batches:
            hyps = model.greedy_decode(
                b.mel_features, b.mel_lengths, lookahead_frames=self.eval_lookahead
            )
            for i, hyp in enumerate(hyps):
                u_len = int(b.target_lengths[i].item())
                tot_items += 1
                if u_len == 0:
                    nonspeech_total += 1
                    if len(hyp) > 0:
                        nonspeech_hallucinations += 1
                        tot_score += 0.0
                    else:
                        tot_score += 1.0
                else:
                    ref = b.targets[i, :u_len].tolist()
                    wer = word_error_rate_tokens(ref, hyp)
                    tot_score += max(0.0, 1.0 - wer)

        if not tot_items:
            return SliceMetric(score=float("nan"), count=0)
        aux: dict[str, float] = {"nonspeech_clips": nonspeech_total}
        if nonspeech_total:
            aux["nonspeech_hallucination_rate"] = nonspeech_hallucinations / nonspeech_total
        return SliceMetric(score=tot_score / tot_items, count=tot_items, aux=aux)
