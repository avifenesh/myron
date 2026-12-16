"""Opt-in, training-only variable-length attention for an isolated Qwen3 encoder.

The Hugging Face backbone still owns RoPE, projections, adapter hooks and layer
outputs. Each row starts at position zero. Only the attention implementation and
the layout of tokens change during this call. Do not run concurrent forwards on
the same backbone. Checkpoint recomputation outside this scope is unsupported.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import Tensor, nn


@dataclass
class _Rows:
    offsets: Tensor
    maximum: int
    calls: int = 0


def _kernel(q, k, v, offsets, maximum, scale):
    from torch.nn.attention.varlen import varlen_attn

    return varlen_attn(
        q,
        k,
        v,
        offsets,
        offsets,
        maximum,
        maximum,
        scale=scale,
        window_size=(-1, 0),
        enable_gqa=q.shape[1] != k.shape[1],
    )


def _attention(
    module, query, key, value, attention_mask, *, scaling=None, dropout=0.0, sliding_window=None, **kwargs
):
    """Consume [1, heads, tokens, dim] and return [1, tokens, heads, dim]."""
    rows = attention_mask
    if (
        not isinstance(rows, _Rows)
        or not module.is_causal
        or dropout != 0
        or sliding_window is not None
        or any(t.ndim != 4 or t.shape[0] != 1 for t in (query, key, value))
        or key.shape != value.shape
        or query.shape[-2:] != key.shape[-2:]
    ):
        raise ValueError("Unsupported packed Qwen3 attention layout")
    q, k, v = (t.squeeze(0).transpose(0, 1) for t in (query, key, value))
    out = _kernel(q, k, v, rows.offsets, rows.maximum, scaling)
    rows.calls += 1
    return out.unsqueeze(0), None


def _packed_forward(backbone: nn.Module, ids: Tensor, positions: Tensor, rows: _Rows):
    from transformers.models.qwen3.modeling_qwen3 import (
        ALL_ATTENTION_FUNCTIONS,
        Qwen3Attention,
        Qwen3Model,
    )

    trunk = backbone.get_base_model() if hasattr(backbone, "get_base_model") else backbone
    if not isinstance(trunk, Qwen3Model):
        raise TypeError("Packed training requires Qwen3Model")
    checkpointing = (
        trunk.is_activation_checkpointing
        if hasattr(trunk, "is_activation_checkpointing")
        else trunk.is_gradient_checkpointing
    )
    if checkpointing:
        raise ValueError("Packed training requires Qwen3Model without gradient checkpointing")
    cfg = trunk.config
    if (
        getattr(cfg, "attention_dropout", 0.0) != 0
        or getattr(cfg, "sliding_window", None) is not None
        or getattr(trunk, "has_sliding_layers", False)
        or getattr(cfg, "output_attentions", False)
    ):
        raise ValueError(
            "Packed Qwen3 requires full causal attention without attention dropout or introspection"
        )
    blocks = [layer.self_attn for layer in trunk.layers]
    if not blocks or any(not isinstance(block, Qwen3Attention) or block.config is not cfg for block in blocks):
        raise ValueError("Unrecognized Qwen3 attention layers")
    implementation = f"myron_signature_{id(rows)}"
    if implementation in ALL_ATTENTION_FUNCTIONS:
        raise RuntimeError("Packed attention registration collision")
    # MutableMapping assignments are local to this interface. Never replace
    # the user's selected implementation, mutate a shared config or register a
    # process-wide implementation. Clean up even when a kernel rejects a shape.
    selected = copy.copy(cfg)
    selected._attn_implementation = implementation
    ALL_ATTENTION_FUNCTIONS[implementation] = _attention
    try:
        for block in blocks:
            block.config = selected
        states = backbone(
            input_ids=ids,
            position_ids=positions,
            attention_mask={"full_attention": rows},
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        ).hidden_states
        if rows.calls != len(blocks) or len(states) != len(blocks) + 1:
            raise RuntimeError("Packed attention did not cover every Qwen3 layer")
        return states
    finally:
        for block in blocks:
            block.config = cfg
        del ALL_ATTENTION_FUNCTIONS[implementation]


def packed_qwen3_states(
    backbone: nn.Module,
    ids: Tensor,
    mask: Tensor,
    depths: tuple[int, ...],
    min_saved_fraction: float,
) -> tuple[Tensor, ...] | None:
    """Repad only the hidden states consumed by the multi-depth readout.

    Returns None for a dense fallback on valid, near-uniform inputs. The
    non-selected tuple entries remain packed and must not be pooled.
    """
    host = mask.detach().cpu()
    batch, width = host.shape
    lengths = host.long().sum(1)
    columns = torch.arange(width, device="cpu").expand(batch, -1)
    if (
        not batch
        or not width
        or int(lengths.min()) < 1
        or int(lengths.max()) > width
        or not torch.equal(host, columns < lengths[:, None])
    ):
        raise ValueError("Packed Qwen3 requires nonempty, contiguous right-padded rows")
    total = int(lengths.sum())
    if total == ids.numel() or total > ids.numel() * (1 - min_saved_fraction):
        return None
    if total >= 2**31:
        raise ValueError("Packed Qwen3 cumulative lengths must fit int32")
    flat = host.flatten().nonzero().flatten()
    positions = columns.reshape(-1).index_select(0, flat).unsqueeze(0).to(ids.device)
    offsets = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)]).to(device=ids.device, dtype=torch.int32)
    index = flat.to(ids.device)
    packed_ids = ids.reshape(-1).index_select(0, index).unsqueeze(0)
    states = _packed_forward(backbone, packed_ids, positions, _Rows(offsets, int(lengths.max())))
    last = len(states) - 1
    needed = {min(max(0, i), last) for i in depths} | {last}
    result = list(states)
    for i in needed:
        part = states[i].squeeze(0)
        dense = part.new_zeros((batch * width, part.shape[-1])).index_copy_(0, index, part)
        result[i] = dense.view(batch, width, -1)
    return tuple(result)
