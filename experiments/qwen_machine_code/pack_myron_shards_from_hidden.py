"""Bridge helper for external quantized teachers (e.g., `drinkme` / `ExLlamaV3` streaming) to emit `myron_topk_shards_v1`.

Provides two clean hooks so a layer-streamed teacher never needs full-model VRAM residency:
1. `prepare_myron_kd_token_batches(...)`: pre-tokenizes and length-sorts `train_jsonl` with Myron's exact
   chat template & structured `<|content_thinking|>` handling, returning `(batch_records_in, flat_input_seqs)`
   where each `input_ids[:, :-1]` row can be streamed module-by-module through `ExLlamaV3`.
2. `write_myron_topk_shard_from_logits(...)` / `finalize_myron_topk_manifest(...)`: packs per-batch `[B, L-1, V_unpadded]`
   (or chunked hidden states + `unembed_weight[:V_unpadded]`) with single-application `logit_softcap` into
   bit-packed `batch_XXXX.safetensors` + `batch_XXXX_meta.npz` + `shard_manifest.json`.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from myron.contracts.shard_format import pack_topk_logits, save_topk_shard
from myron.data import (
    _build_length_matched_order,
    _collate_encoded_examples,
    _resolve_pad_and_think_end_id,
    tokenize_chat_dataset,
)


@dataclass
class PreparedKDBatch:
    batch_index: int
    input_ids: torch.Tensor  # int64[B, L]
    attention_mask: torch.Tensor  # int64[B, L]
    labels: torch.Tensor  # int64[B, L]
    is_replay: list[bool]


def prepare_myron_kd_token_batches(
    tokenizer: Any,
    rows_or_path: str | Path | Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 4,
    max_length: int = 1024,
    default_system: str = "",
    world_size: int = 1,
    seed: int = 42,
    chat_template_kwargs: Mapping[str, Any] | None = None,
) -> list[PreparedKDBatch]:
    """Tokenize and length-batch a Myron KD JSONL corpus identically to `capture_topk_shards`."""
    encoded = tokenize_chat_dataset(
        tokenizer,
        rows_or_path,
        max_length=max_length,
        default_system=default_system,
        chat_template_kwargs=chat_template_kwargs,
    )
    if not encoded:
        raise ValueError("prepare_myron_kd_token_batches received 0 valid assistant examples")

    pad_id, _ = _resolve_pad_and_think_end_id(tokenizer)
    lengths = [len(ex.input_ids) for ex in encoded]
    order = _build_length_matched_order(lengths, batch_size=batch_size, world_size=world_size, seed=seed)

    out: list[PreparedKDBatch] = []
    for b_idx, b0 in enumerate(range(0, len(order), batch_size)):
        sub = [encoded[i] for i in order[b0 : b0 + batch_size]]
        ids, att, lbl = _collate_encoded_examples(sub, pad_id=pad_id)
        out.append(
            PreparedKDBatch(
                batch_index=b_idx,
                input_ids=ids,
                attention_mask=att,
                labels=lbl,
                is_replay=[bool(ex.is_replay) for ex in sub],
            )
        )
    return out


@torch.inference_mode()
def write_myron_topk_batch_from_hidden_or_logits(
    prep: PreparedKDBatch,
    out_dir: str | Path,
    *,
    post_norm_hidden: torch.Tensor | None = None,
    unembed_weight: torch.Tensor | None = None,
    precomputed_logits: torch.Tensor | None = None,
    unpadded_vocab_size: int = 200058,
    logit_softcap: float | None = 30.0,
    logits_already_softcapped: bool = False,
    top_k: int = 128,
    tile_tokens: int = 512,
) -> dict[str, Any]:
    """Write one `batch_XXXX.safetensors` + `batch_XXXX_meta.npz` from `[B, L-1, H]` hidden states or `[B, L-1, V]` logits."""
    shard_dir = Path(out_dir)
    shard_dir.mkdir(parents=True, exist_ok=True)

    ids = prep.input_ids
    lbl = prep.labels
    bsz, seq_len = ids.shape
    expected_tokens = bsz * (seq_len - 1)

    id_chunks: list[np.ndarray] = []
    lp_chunks: list[np.ndarray] = []

    if precomputed_logits is not None:
        flat_z = precomputed_logits.reshape(-1, precomputed_logits.shape[-1])[:, :unpadded_vocab_size]
        if flat_z.shape[0] != expected_tokens:
            raise ValueError(f"Expected {expected_tokens} token rows, got {flat_z.shape[0]}")
        eff_k = min(int(top_k), int(unpadded_vocab_size))
        for c0 in range(0, flat_z.shape[0], tile_tokens):
            z_tile = flat_z[c0 : c0 + tile_tokens].float()
            if not logits_already_softcapped and logit_softcap is not None and float(logit_softcap) > 0.0:
                sc = float(logit_softcap)
                z_tile = torch.tanh(z_tile / sc) * sc
            lp_tile = F.log_softmax(z_tile, dim=-1)
            top_lp, top_id = torch.topk(lp_tile, k=eff_k, dim=-1)
            id_chunks.append(top_id.cpu().numpy().astype(np.int32))
            lp_chunks.append(top_lp.cpu().numpy().astype(np.float32))
    else:
        if post_norm_hidden is None or unembed_weight is None:
            raise ValueError("Provide either `precomputed_logits` or `(post_norm_hidden, unembed_weight)`")
        t_w = unembed_weight[:unpadded_vocab_size]
        flat_h = post_norm_hidden.reshape(-1, post_norm_hidden.shape[-1]).to(t_w.device)
        if flat_h.shape[0] != expected_tokens:
            raise ValueError(f"Expected {expected_tokens} token rows, got {flat_h.shape[0]}")
        eff_k = min(int(top_k), int(t_w.shape[0]))
        for c0 in range(0, flat_h.shape[0], tile_tokens):
            z_tile = F.linear(flat_h[c0 : c0 + tile_tokens].to(t_w.dtype), t_w).float()
            if logit_softcap is not None and float(logit_softcap) > 0.0:
                sc = float(logit_softcap)
                z_tile = torch.tanh(z_tile / sc) * sc
            lp_tile = F.log_softmax(z_tile, dim=-1)
            top_lp, top_id = torch.topk(lp_tile, k=eff_k, dim=-1)
            id_chunks.append(top_id.cpu().numpy().astype(np.int32))
            lp_chunks.append(top_lp.cpu().numpy().astype(np.float32))

    all_ids = np.concatenate(id_chunks, axis=0)
    all_lp = np.concatenate(lp_chunks, axis=0)

    flat_toks = ids[:, :-1].reshape(-1).numpy().astype(np.int32)
    flat_mask = (lbl[:, 1:].reshape(-1).numpy() != -100).astype(np.uint8)
    shard = pack_topk_logits(flat_toks, flat_mask, all_ids, all_lp)

    fname = f"batch_{prep.batch_index:04d}.safetensors"
    meta_fname = f"batch_{prep.batch_index:04d}_meta.npz"
    s_path = shard_dir / fname
    save_topk_shard(shard, s_path)

    np.savez_compressed(
        shard_dir / meta_fname,
        input_ids=ids.numpy().astype(np.int32),
        labels=lbl.numpy().astype(np.int32),
        is_replay=np.asarray(prep.is_replay, dtype=np.bool_),
    )
    f_bytes = s_path.stat().st_size
    dense_bytes = expected_tokens * int(unpadded_vocab_size) * 2
    return {
        "batch_index": prep.batch_index,
        "file": fname,
        "meta_file": meta_fname,
        "batch_size": bsz,
        "seq_len": seq_len,
        "is_replay": prep.is_replay,
        "shard_bytes": f_bytes,
        "dense_fp16_bytes": dense_bytes,
    }


def finalize_myron_topk_manifest(
    out_dir: str | Path,
    batch_records: Sequence[Mapping[str, Any]],
    *,
    top_k: int = 128,
    vocab_size: int = 200058,
    logit_softcap: float | None = 30.0,
    elapsed_seconds: float = 0.0,
    teacher_metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Write `shard_manifest.json` compatible with `myron.data.load_offline_topk_batches`."""
    shard_dir = Path(out_dir)
    total_shard_bytes = sum(int(r.get("shard_bytes", 0)) for r in batch_records)
    total_dense_bytes = sum(int(r.get("dense_fp16_bytes", 0)) for r in batch_records)
    num_examples = sum(int(r["batch_size"]) for r in batch_records)
    clean_records = [
        {
            "batch_index": int(r["batch_index"]),
            "file": str(r["file"]),
            "meta_file": str(r["meta_file"]),
            "batch_size": int(r["batch_size"]),
            "seq_len": int(r["seq_len"]),
            "is_replay": [bool(x) for x in r["is_replay"]],
        }
        for r in batch_records
    ]
    manifest: dict[str, Any] = {
        "format": "myron_topk_shards_v1",
        "num_batches": len(clean_records),
        "num_examples": num_examples,
        "top_k": int(top_k),
        "vocab_size": int(vocab_size),
        "logit_softcap": logit_softcap,
        "total_shard_bytes": total_shard_bytes,
        "compression_ratio_vs_fp16": round(total_dense_bytes / max(1, total_shard_bytes), 2),
        "elapsed_seconds": round(float(elapsed_seconds or time.time()), 3),
        "batches": clean_records,
    }
    if teacher_metadata:
        manifest["teacher_metadata"] = dict(teacher_metadata)
    m_path = shard_dir / "shard_manifest.json"
    m_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return m_path
