"""Bit-packed Top-K teacher logprob & sequence safetensors shard contract (~985x smaller vs dense fp16).

Row convention (the one `myron.data.capture_topk_shards` writes and every reader follows). For a
sequence `ids[0..L-1]` with SFT `labels` (-100 = unsupervised):

- `tokens = ids[:-1]` (T = L-1 rows): row t is the input token at position t.
- Row t of the top-K arrays is the teacher distribution after reading `ids[0..t]`, i.e. the one
  predicting `ids[t+1]` (the same row as the student's `backbone(ids[:-1])[t]`).
- `asst_mask[t] = labels[t+1] != -100`: already aligned to the target of row t, not to `tokens[t]`.
- The final token `ids[L-1]` is not stored. A capture batch of B rows is stored flattened
  (B * (L-1) rows) with a `<file stem>_meta.npz` sidecar holding the exact `[B, L]` input_ids and
  labels; `myron.data.load_offline_topk_batches` reads it.

`shard_manifest.json` fields read back on load: `format`, `top_k`, `vocab_size`, `logit_softcap`
(teacher final-logit softcap applied before the log-softmax), `temperature` (teacher log-probs are
`log_softmax(z / temperature)`; missing means 1.0; the KD recipe refuses a different training
temperature), `batches` (per-file name, sha256, `[B, L]` shape and replay flags) and provenance
(`teacher_model`, `source_dataset_sha256`, `thinking`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file, save_file

_MAX_DELTA_NATS = 18.0  # Delta below top-1 logprob clamped to [-18.0, 0.0] nats (~1.5e-8 prob ratio)


@dataclass(frozen=True)
class TopKShard:
    tokens: np.ndarray  # int32[T] input tokens ids[:-1]
    asst_mask: np.ndarray  # uint8[T] target-aligned: asst_mask[t] = labels[t+1] != -100
    topk_ids_u24: np.ndarray  # uint8[T, K, 3] little-endian 24-bit vocab index
    topk_qdelta: np.ndarray  # uint8[T, K] quantized delta in [0..255] mapping [0..-18.0] nats
    anchor_and_tail: np.ndarray  # float16[T, 2] -> (top1_logprob, residual_tail_prob)

    @property
    def packed_bytes(self) -> int:
        return int(
            self.topk_ids_u24.nbytes + self.topk_qdelta.nbytes + self.anchor_and_tail.nbytes
        )

    def compression_ratio_vs_fp16(self, vocab_size: int) -> float:
        dense_bytes = int(self.tokens.shape[0]) * int(vocab_size) * 2
        return dense_bytes / max(1, self.packed_bytes)


def encode_u24(ids: np.ndarray) -> np.ndarray:
    """Pack int32[T, K] vocab indices (0 <= id < 16,777,216) into uint8[T, K, 3]."""
    arr = np.asarray(ids, dtype=np.uint32)
    if np.any(arr >= (1 << 24)):
        raise ValueError("Vocab index exceeds uint24 limit (16,777,216)")
    b0 = (arr & 0xFF).astype(np.uint8)
    b1 = ((arr >> 8) & 0xFF).astype(np.uint8)
    b2 = ((arr >> 16) & 0xFF).astype(np.uint8)
    return np.stack([b0, b1, b2], axis=-1)


def decode_u24(packed: np.ndarray) -> np.ndarray:
    p = np.asarray(packed, dtype=np.uint32)
    return (p[..., 0] | (p[..., 1] << 8) | (p[..., 2] << 16)).astype(np.int64)


def pack_topk_logits(
    tokens: np.ndarray,
    asst_mask: np.ndarray,
    topk_ids: np.ndarray,
    topk_logprobs: np.ndarray,
) -> TopKShard:
    """Pack teacher top-K normalized log-probabilities with 1D error-diffusion quantization."""
    tok_i32 = np.asarray(tokens, dtype=np.int32)
    mask_u8 = np.asarray(asst_mask, dtype=np.uint8)
    ids = np.asarray(topk_ids, dtype=np.int64)
    logp = np.asarray(topk_logprobs, dtype=np.float32)

    if ids.shape != logp.shape or ids.ndim != 2 or ids.shape[0] != tok_i32.shape[0]:
        raise ValueError("Mismatched shapes in pack_topk_logits")

    top1 = np.max(logp, axis=-1, keepdims=True)  # [T, 1]
    deltas = np.clip(top1 - logp, 0.0, _MAX_DELTA_NATS)  # [T, K] in [0, 18.0]
    scale = 255.0 / _MAX_DELTA_NATS

    # Error-diffused rounding across rank axis K so cumulative probability mass stays unbiased
    scaled = deltas * scale
    q = np.empty_like(scaled, dtype=np.uint8)
    err = np.zeros((scaled.shape[0],), dtype=np.float32)
    for j in range(scaled.shape[1]):
        val = scaled[:, j] + err
        rounded = np.clip(np.rint(val), 0.0, 255.0)
        q[:, j] = rounded.astype(np.uint8)
        err = val - rounded

    probs_sum = np.sum(np.exp(np.clip(logp, -80.0, 0.0)), axis=-1)
    tail_prob = np.clip(1.0 - probs_sum, 0.0, 1.0)
    anchor_tail = np.stack([top1[:, 0], tail_prob], axis=-1).astype(np.float16)

    return TopKShard(
        tokens=tok_i32,
        asst_mask=mask_u8,
        topk_ids_u24=encode_u24(ids),
        topk_qdelta=q,
        anchor_and_tail=anchor_tail,
    )


def unpack_topk_logits(shard: TopKShard) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (topk_ids int64[T, K], topk_logprobs float32[T, K], tail_prob float32[T])."""
    ids = decode_u24(shard.topk_ids_u24)
    top1 = shard.anchor_and_tail[:, 0:1].astype(np.float32)
    tail_prob = np.clip(shard.anchor_and_tail[:, 1].astype(np.float32), 0.0, 1.0)
    deltas = shard.topk_qdelta.astype(np.float32) * (_MAX_DELTA_NATS / 255.0)
    logp = top1 - deltas

    # Renormalize reconstructed top-K probs to (1 - tail_prob) so probabilities sum to 1.0 exactly
    raw_p = np.exp(np.clip(logp, -80.0, 0.0))
    target_mass = np.clip(1.0 - tail_prob, 1e-7, 1.0)[:, None]
    norm_p = raw_p * (target_mass / np.maximum(np.sum(raw_p, axis=-1, keepdims=True), 1e-12))
    return ids, np.log(np.maximum(norm_p, 1e-30)), tail_prob


def save_topk_shard(shard: TopKShard, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {
            "tokens": shard.tokens,
            "asst_mask": shard.asst_mask,
            "topk_ids_u24": shard.topk_ids_u24,
            "topk_qdelta": shard.topk_qdelta,
            "anchor_and_tail": shard.anchor_and_tail,
        },
        str(path),
    )


def load_topk_shard(path: Path) -> TopKShard:
    d = load_file(str(path))
    return TopKShard(
        tokens=d["tokens"],
        asst_mask=d["asst_mask"],
        topk_ids_u24=d["topk_ids_u24"],
        topk_qdelta=d["topk_qdelta"],
        anchor_and_tail=d["anchor_and_tail"],
    )
