"""Apple Silicon MLX / oMLX quantized target borrower and server-loadable drafter exporter."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from safetensors.numpy import save_file


def guard_float_activation_dtype(dtype_name: str) -> None:
    """Prevent casting floating-point features to packed uint32 quantized weight dtypes in MLX."""
    if "uint" in dtype_name.lower() or "int" in dtype_name.lower():
        raise TypeError(
            f"Refusing to cast floating-point features to packed quantized dtype '{dtype_name}'; "
            "use dequantized / quantized_matmul pathway with float16/bfloat16/float32 activations."
        )


def compute_unassisted_block_acceptance_numpy(
    predicted_slot_ids: np.ndarray,
    target_greedy_slot_ids: np.ndarray,
) -> dict[str, float]:
    """Compute exact tokens/cycle tau = 1 + sum_{j=1..S} prod_{m<=j} 1[pred_m == gold_m].

    Shared deterministic acceptance evaluator across both CUDA and MLX/oMLX serving paths.
    """
    pred = np.asarray(predicted_slot_ids, dtype=np.int64)
    gold = np.asarray(target_greedy_slot_ids, dtype=np.int64)
    if pred.shape != gold.shape or pred.ndim != 2:
        raise ValueError(f"Expected matching 2D [N_anchors, S] arrays, got {pred.shape} vs {gold.shape}")

    exact = (pred == gold).astype(np.float64)
    cum = np.cumprod(exact, axis=1)
    per_slot = np.mean(cum, axis=0)
    tau = float(1.0 + np.sum(per_slot))
    return {
        "expected_tokens_per_cycle": round(tau, 5),
        "slot1_accept_rate": round(float(per_slot[0]), 5) if per_slot.size > 0 else 0.0,
        "full_block_accept_rate": round(float(per_slot[-1]), 5) if per_slot.size > 0 else 0.0,
    }


def export_omlx_drafter_bundle(
    export_dir: Path,
    numpy_weights: Mapping[str, np.ndarray],
    arch_config: Mapping[str, Any],
) -> Path:
    """Write oMLX / vLLM-loadable model.safetensors + config.json bundle with zero draft KV metadata."""
    export_dir.mkdir(parents=True, exist_ok=True)
    clean_tensors: dict[str, np.ndarray] = {}
    for k, arr in numpy_weights.items():
        guard_float_activation_dtype(str(arr.dtype))
        clean_tensors[k] = np.ascontiguousarray(arr)

    save_file(clean_tensors, str(export_dir / "model.safetensors"))
    cfg_payload = {
        "mtp_drafter_arch": "zero_kv_tether",
        "draft_kv_cache_bytes": 0,
        **dict(arch_config),
    }
    (export_dir / "config.json").write_text(
        json.dumps(cfg_payload, indent=2) + "\n", encoding="utf-8"
    )
    return export_dir
