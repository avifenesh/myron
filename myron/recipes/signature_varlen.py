"""Opt-in, training-only variable-length attention and selective multi-depth capture.

The Hugging Face backbone still owns RoPE, projections, MoE routers/experts,
adapter hooks and layer outputs. Each row starts at position zero. Only the
attention implementation and token layout change during a packed call.

`packed_qwen3_states` preserves the strict legacy Qwen3Model contract (without
activation checkpointing). `packed_varlen_states` extends zero-pad causal
variable-length attention across the dense and sparse-MoE HF trunks in
`PACKED_VARLEN_TRUNKS`, combining selective forward-hook depth capture with
activation checkpointing.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

# Decoder trunks in which tokens meet only through plain causal attention on (q, k, v), so that packing rows into one
# sequence changes nothing. tests/audit_1229/test_adapters.py checks every entry against unpadded rows.
PACKED_VARLEN_TRUNKS = frozenset(
    {
        "Apertus1p5TextModel",
        "ApertusModel",
        "ArceeModel",
        "AriaTextModel",
        "BitNetModel",
        "CohereModel",
        "Ernie4_5Model",
        "Ernie4_5_MoeModel",
        "FlexOlmoModel",
        "GemmaModel",
        "Glm4Model",
        "Glm4MoeModel",
        "GlmModel",
        "GraniteDoclingTextModel",
        "GraniteModel",
        "GraniteMoeModel",
        "GraniteMoeSharedModel",
        "HYV3Model",
        "HeliumModel",
        "HunYuanDenseV1Model",
        "HunYuanMoEV1Model",
        "HyperCLOVAXModel",
        "Jais2Model",
        "LlamaModel",
        "MellumModel",
        "MiniCPM5MoeModel",
        "MiniMaxM2Model",
        "MiniMaxM3VLTextModel",
        "Ministral3Model",
        "MistralModel",
        "MixtralModel",
        "Molmo2TextModel",
        "Molmo3TextModel",
        "NanoChatModel",
        "Olmo2Model",
        "OlmoModel",
        "OlmoeModel",
        "PersimmonModel",
        "Phi3Model",
        "PhiModel",
        "PhimoeModel",
        "Qwen2Model",
        "Qwen3Model",
        "Qwen3MoeModel",
        "Qwen3VLMoeTextModel",
        "Qwen3VLTextModel",
        "SeedOssModel",
        "SmolLM3Model",
        "SolarOpenModel",
        "Starcoder2Model",
    }
)
# Keyword arguments that reach every attention function and do not change its result.
_INERT_KWARGS = frozenset(
    {"cache_position", "output_attentions", "output_hidden_states", "position_ids", "return_dict", "use_cache"}
)


def is_packed_varlen_trunk(trunk: nn.Module) -> bool:
    cls = type(trunk)
    return cls.__module__.startswith("transformers.models.") and cls.__name__ in PACKED_VARLEN_TRUNKS


@dataclass(frozen=True)
class VarlenProbeResult:
    """Empirical 3-row parity and zero-leak gate verdict for packed variable-length attention."""

    passed: bool
    trunk_class: str
    reason: str
    unpacked_max_err: float = 0.0
    leak_across: float = 0.0
    leak_from_future: float = 0.0


@dataclass
class _Rows:
    """Rows of one packed sequence. With `keys` a row reads keys and values from other tokens as well as its own.

    `keys` lists the key tokens of every row in order and `key_offsets` splits it by row. The last keys of a row are its
    own tokens, so causal attention, aligned at the last token of both sides, sees all of the keys before them.

    `tail` names the tokens, the last ones of each row, whose final states are wanted: their indices and their rows.
    A last layer that knows it (`fused_decoder`) returns the states of those tokens only.
    """

    offsets: Tensor
    maximum: int
    calls: int = 0
    keys: Tensor | None = None
    key_offsets: Tensor | None = None
    key_maximum: int = 0
    # When tokens are keys of several rows: positions in `keys`, split so that no part holds a token twice.
    key_parts: tuple[Tensor, ...] = ()
    tail: tuple[Tensor, _Rows] | None = None


class _ReadKeys(torch.autograd.Function):
    """t[keys]. Backward adds the parts one after the other, so that the sum has the same bits every time."""

    @staticmethod
    def forward(ctx: Any, t: Tensor, keys: Tensor, *parts: Tensor) -> Tensor:
        ctx.count = len(t)
        ctx.save_for_backward(keys, *parts)
        return t.index_select(0, keys)

    @staticmethod
    def backward(ctx: Any, g: Tensor) -> tuple[Tensor | None, ...]:
        keys, *parts = ctx.saved_tensors
        total = torch.zeros((ctx.count, *g.shape[1:]), dtype=torch.float32, device=g.device)
        for part in parts:
            total.index_add_(0, keys[part], g[part].float())
        return (total.to(g.dtype), *(None,) * (1 + len(parts)))


def _kernel(q, k, v, offsets, maximum, scale, key_offsets=None, key_maximum=0):
    if not q.is_cuda:
        key_offsets = offsets if key_offsets is None else key_offsets
        parts = []
        for i in range(len(offsets) - 1):
            a, b, c, d = int(offsets[i]), int(offsets[i + 1]), int(key_offsets[i]), int(key_offsets[i + 1])
            mask = torch.ones((b - a, d - c), dtype=torch.bool, device=q.device).tril((d - c) - (b - a))
            x, y, z = (t.transpose(0, 1) for t in (q[a:b], k[c:d], v[c:d]))
            repeats = len(x) // len(y)
            if repeats > 1:
                y, z = (t.repeat_interleave(repeats, 0) for t in (y, z))
            parts.append(torch.nn.functional.scaled_dot_product_attention(x, y, z, mask, scale=scale).transpose(0, 1))
        return torch.cat(parts)

    from torch.nn.attention.varlen import varlen_attn

    return varlen_attn(
        q,
        k,
        v,
        offsets,
        offsets if key_offsets is None else key_offsets,
        maximum,
        maximum if key_offsets is None else key_maximum,
        scale=scale,
        window_size=(-1, 0),
        enable_gqa=q.shape[1] != k.shape[1],
    )


def _attention(
    module, query, key, value, attention_mask, *, scaling=None, dropout=0.0, sliding_window=None, **kwargs
):
    """Consume [1, heads, tokens, dim] and return [1, tokens, heads, dim]."""
    rows = kwargs.pop("myron_varlen_rows", attention_mask)
    in_tail = kwargs.pop("myron_varlen_tail", False)
    # Attention sinks (s_aux), sparse indices or a module's own mask change the result: refuse them, never drop them.
    ignored = sorted(k for k, v in kwargs.items() if v is not None and k not in _INERT_KWARGS)
    if attention_mask is not None and attention_mask is not rows:
        ignored.append("attention_mask")
    if ignored:
        raise ValueError(f"{type(module).__name__} passes {ignored}, which packed varlen attention does not implement")
    if (
        not isinstance(rows, _Rows)
        or not getattr(module, "is_causal", False)
        or dropout != 0
        or sliding_window is not None
        or any(t.ndim != 4 or t.shape[0] != 1 for t in (query, key, value))
        or key.shape != value.shape
        or query.shape[-1] != key.shape[-1]
        or (query.shape[-2] != key.shape[-2] and not in_tail)
    ):
        raise ValueError("Unsupported packed varlen attention layout")
    q, k, v = (t.squeeze(0).transpose(0, 1) for t in (query, key, value))
    dtype = q.dtype
    if q.is_cuda and torch.is_autocast_enabled("cuda"):  # The kernel has no fp32, which is what rotary gives here.
        q, k, v = (t.to(torch.get_autocast_dtype("cuda")) for t in (q, k, v))
    spans = rows.tail[1] if in_tail else rows
    if spans.keys is not None:
        k, v = (_ReadKeys.apply(t, spans.keys, *spans.key_parts) for t in (k, v))
    if spans.key_offsets is None:
        out = _kernel(q, k, v, spans.offsets, spans.maximum, scaling)
    else:
        out = _kernel(q, k, v, spans.offsets, spans.maximum, scaling, spans.key_offsets, spans.key_maximum)
    rows.calls += 1
    return out.to(dtype).unsqueeze(0), None


class _EnterVarlen(torch.autograd.Function):
    """Ensure frozen-embedding trunks carry gradients into checkpointed blocks and tear down varlen after layer 0."""

    @staticmethod
    def forward(ctx: Any, embeds: Tensor, trigger: Tensor, cleanup: Callable[[], None]) -> Tensor:
        ctx.cleanup = cleanup
        return embeds.clone()

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor, None, None]:
        ctx.cleanup()
        return grad_out, None, None


class _ExitVarlen(torch.autograd.Function):
    """Re-install varlen dispatch immediately before activation-checkpointing backward recomputation starts."""

    @staticmethod
    def forward(ctx: Any, activate: Callable[[], None], *tensors: Tensor) -> tuple[Tensor, ...]:
        ctx.activate = activate
        return tuple(t.clone() for t in tensors)

    @staticmethod
    def backward(ctx: Any, *grads: Tensor) -> tuple[None, ...]:
        ctx.activate()
        return (None, *grads)


def _unwrap_hf_trunk(backbone: nn.Module) -> nn.Module:
    trunk = backbone.get_base_model() if hasattr(backbone, "get_base_model") else backbone
    if not hasattr(trunk, "layers") and not hasattr(trunk, "encoder"):
        for attr in ("model", "language_model", "llm", "text_model"):
            inner = getattr(trunk, attr, None)
            if isinstance(inner, nn.Module):
                if hasattr(inner, "layers") or hasattr(inner, "encoder"):
                    trunk = inner
                    break
                nested = getattr(inner, "model", None) or getattr(inner, "language_model", None)
                if isinstance(nested, nn.Module) and (hasattr(nested, "layers") or hasattr(nested, "encoder")):
                    trunk = nested
                    break
    return trunk


def _discover_block_list_and_embeddings(trunk: nn.Module) -> tuple[nn.ModuleList | None, nn.Module | None]:
    layers: nn.ModuleList | None = None
    if isinstance(getattr(trunk, "layers", None), nn.ModuleList):
        layers = trunk.layers
    elif hasattr(trunk, "encoder") and isinstance(getattr(trunk.encoder, "layer", None), nn.ModuleList):
        layers = trunk.encoder.layer

    emb: nn.Module | None = None
    if callable(getattr(trunk, "get_input_embeddings", None)):
        cand = trunk.get_input_embeddings()
        if isinstance(cand, nn.Module):
            emb = cand
    if emb is None and isinstance(getattr(trunk, "embeddings", None), nn.Module):
        emb = trunk.embeddings
    if emb is None and isinstance(getattr(trunk, "embed_tokens", None), nn.Module):
        emb = trunk.embed_tokens
    return layers, emb


def _capture_input(layer: nn.Module, captured: dict[int, Tensor], depth: int) -> Any:
    """Depth d is what layer d receives. A trunk may scale or normalize its embeddings before the first layer."""

    def hook(_module: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        captured[depth] = args[0] if args else kwargs["hidden_states"]

    return layer.register_forward_pre_hook(hook, with_kwargs=True)


def _is_checkpointing_enabled(trunk: nn.Module) -> bool:
    if hasattr(trunk, "is_activation_checkpointing"):
        return bool(trunk.is_activation_checkpointing)
    return bool(getattr(trunk, "is_gradient_checkpointing", False))


def selective_trunk_states(
    backbone: nn.Module,
    ids: Tensor,
    mask: Tensor,
    depths: tuple[int, ...],
) -> Sequence[Tensor]:
    """Capture only the requested multi-depth states + final hidden state without `output_hidden_states=True`.

    Depth d is what layer d receives. The output of layer d - 1 is not always that: DeBERTa-v2 puts a
    convolution after its first layer, and ELECTRA projects its embeddings before the first one.

    Falls back cleanly to `output_hidden_states=True` on custom backbones that do
    not expose a standard HF `.layers` / `.encoder.layer` stack.
    """
    stale = getattr(backbone, "_myron_varlen_cleanup", None)
    if callable(stale):
        stale()

    trunk = _unwrap_hf_trunk(backbone)
    stale_t = getattr(trunk, "_myron_varlen_cleanup", None)
    if callable(stale_t):
        stale_t()

    layers, emb_mod = _discover_block_list_and_embeddings(trunk)
    cfg = getattr(trunk, "config", None)
    num_layers = int(getattr(cfg, "num_hidden_layers", len(layers) if layers is not None else 0))
    if layers is None or num_layers < 1 or len(layers) < num_layers:
        return backbone(
            input_ids=ids,
            attention_mask=mask,
            output_hidden_states=True,
            return_dict=True,
        ).hidden_states

    needed = {min(max(0, int(d)), num_layers) for d in depths}
    captured: dict[int, Tensor] = {}
    handles: list[Any] = []

    for d in sorted(needed - {num_layers}):
        handles.append(_capture_input(layers[d], captured, d))

    # Ensure frozen-embedding LoRA/QLoRA trunks propagate gradients under activation checkpointing.
    need_emb_grad = (
        torch.is_grad_enabled()
        and _is_checkpointing_enabled(trunk)
        and isinstance(emb_mod, nn.Module)
        and not any(p.requires_grad for p in emb_mod.parameters())
    )
    if need_emb_grad and isinstance(emb_mod, nn.Module):
        handles.append(
            emb_mod.register_forward_hook(
                lambda _m, _i, out: out.requires_grad_(True)
                if isinstance(out, Tensor) and out.is_floating_point() and not out.requires_grad
                else out
            )
        )

    call_kw: dict[str, Any] = {
        "input_ids": ids,
        "attention_mask": mask,
        "output_hidden_states": False,
        "return_dict": True,
    }
    try:
        try:
            out = backbone(**call_kw, use_cache=False)
        except TypeError:
            out = backbone(**call_kw)
    finally:
        for h in handles:
            h.remove()

    last = getattr(out, "last_hidden_state", None)
    if not isinstance(last, Tensor):
        return backbone(
            input_ids=ids,
            attention_mask=mask,
            output_hidden_states=True,
            return_dict=True,
        ).hidden_states

    captured[num_layers] = last
    missing = [d for d in needed if d not in captured]
    if missing:
        raise RuntimeError(f"Selective depth capture missed layer indices: {missing}")

    # Fill unused positions with `last` reference (0 extra bytes) so index arithmetic matches len == num_layers + 1.
    return tuple(captured.get(i, last) for i in range(num_layers + 1))


def _packed_forward(backbone: nn.Module, ids: Tensor, positions: Tensor, rows: _Rows):
    from transformers.models.qwen3.modeling_qwen3 import (
        ALL_ATTENTION_FUNCTIONS,
        Qwen3Attention,
        Qwen3Model,
    )

    trunk = backbone.get_base_model() if hasattr(backbone, "get_base_model") else backbone
    if not isinstance(trunk, Qwen3Model):
        raise TypeError("Packed training requires Qwen3Model")
    if _is_checkpointing_enabled(trunk):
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


def _validate_and_pack_mask(
    ids: Tensor, mask: Tensor, min_saved_fraction: float, label: str
) -> tuple[int, int, Tensor, Tensor, Tensor, int] | None:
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
        raise ValueError(f"{label} requires nonempty, contiguous right-padded rows")
    total = int(lengths.sum())
    if total == ids.numel() or total > ids.numel() * (1 - min_saved_fraction):
        return None
    if total >= 2**31:
        raise ValueError(f"{label} cumulative lengths must fit int32")
    flat = host.flatten().nonzero().flatten()
    positions = columns.reshape(-1).index_select(0, flat).unsqueeze(0).to(ids.device)
    offsets = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)]).to(device=ids.device, dtype=torch.int32)
    index = flat.to(ids.device)
    return batch, width, index, positions, offsets, int(lengths.max())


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
    packed = _validate_and_pack_mask(ids, mask, min_saved_fraction, "Packed Qwen3")
    if packed is None:
        return None
    batch, width, index, positions, offsets, max_len = packed
    packed_ids = ids.reshape(-1).index_select(0, index).unsqueeze(0)
    states = _packed_forward(backbone, packed_ids, positions, _Rows(offsets, max_len))
    last = len(states) - 1
    needed = {min(max(0, i), last) for i in depths} | {last}
    result = list(states)
    for i in needed:
        part = states[i].squeeze(0)
        dense = part.new_zeros((batch * width, part.shape[-1])).index_copy_(0, index, part)
        result[i] = dense.view(batch, width, -1)
    return tuple(result)


def _structural_varlen_error(trunk: nn.Module) -> str:
    layers, emb_mod = _discover_block_list_and_embeddings(trunk)
    cfg = getattr(trunk, "config", None)
    if layers is None or emb_mod is None or cfg is None or len(layers) < 1:
        return "trunk must expose .layers, .config, and input embeddings"
    num_layers = int(getattr(cfg, "num_hidden_layers", len(layers)))
    if num_layers < 1 or len(layers) < num_layers:
        return "trunk has fewer decoder layers than config.num_hidden_layers"
    if (
        not getattr(cfg, "is_causal", True)
        or getattr(cfg, "attention_dropout", 0.0) != 0
        or getattr(cfg, "sliding_window", None) is not None
        or getattr(trunk, "has_sliding_layers", False)
        or getattr(cfg, "output_attentions", False)
    ):
        return "requires full causal attention without sliding windows, dropout, or output_attentions"
    active_layers = list(layers[:num_layers])
    blocks = [getattr(layer, "self_attn", None) for layer in active_layers]
    if not blocks or any(
        block is None or not getattr(block, "is_causal", False) or getattr(block, "config", None) is not cfg
        for block in blocks
    ):
        return "unrecognized causal self_attn layers or unshared attention config"
    return ""


def _packed_varlen_hidden_core(
    backbone: nn.Module,
    trunk: nn.Module,
    packed_ids: Tensor,
    positions: Tensor,
    rows: _Rows,
    depths: Sequence[int] = (),
) -> dict[int, Tensor]:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    stale = getattr(backbone, "_myron_varlen_cleanup", None)
    if callable(stale):
        stale()
    stale_t = getattr(trunk, "_myron_varlen_cleanup", None)
    if callable(stale_t):
        stale_t()

    layers, emb_mod = _discover_block_list_and_embeddings(trunk)
    cfg = getattr(trunk, "config", None)
    if layers is None or emb_mod is None or cfg is None or len(layers) < 1:
        raise TypeError("Packed varlen requires an HF decoder trunk exposing .layers, .config, and input embeddings")
    num_layers = int(getattr(cfg, "num_hidden_layers", len(layers)))
    active_layers = list(layers[:num_layers])
    if err := _structural_varlen_error(trunk):
        raise ValueError(f"Packed varlen rejected on {type(trunk).__name__}: {err}")

    blocks = [layer.self_attn for layer in active_layers]
    implementation = f"myron_varlen_{id(rows)}"
    if implementation in ALL_ATTENTION_FUNCTIONS:
        raise RuntimeError("Packed varlen attention registration collision")

    selected = copy.copy(cfg)
    selected._attn_implementation = implementation

    def activate() -> None:
        ALL_ATTENTION_FUNCTIONS[implementation] = _attention
        trunk.config = selected
        for block in blocks:
            block.config = selected  # type: ignore[union-attr]

    def cleanup() -> None:
        trunk.config = cfg
        for block in blocks:
            block.config = cfg  # type: ignore[union-attr]
        ALL_ATTENTION_FUNCTIONS.pop(implementation, None)

    trunk._myron_varlen_cleanup = cleanup  # type: ignore[attr-defined]
    backbone._myron_varlen_cleanup = cleanup  # type: ignore[attr-defined]

    needed = sorted({min(max(0, int(d)), num_layers) for d in depths} | {num_layers})
    captured: dict[int, Tensor] = {}
    handles: list[Any] = []
    for d in needed:
        if d < num_layers:
            handles.append(_capture_input(active_layers[d], captured, d))

    checkpointed = _is_checkpointing_enabled(trunk) and torch.is_grad_enabled()
    activate()
    try:
        raw_embeds = emb_mod(packed_ids)
        if checkpointed:
            trigger = torch.zeros((), device=packed_ids.device, dtype=raw_embeds.dtype, requires_grad=True)
            inputs_embeds = _EnterVarlen.apply(raw_embeds, trigger, cleanup)
        else:
            inputs_embeds = raw_embeds

        call_kw: dict[str, Any] = {
            "inputs_embeds": inputs_embeds,
            "position_ids": positions,
            "use_cache": False,
            "output_hidden_states": False,
            "return_dict": True,
            "myron_varlen_rows": rows,
        }
        # Qwen3Model bypasses create_causal_mask cleanly when attention_mask is a mapping.
        if type(trunk).__name__ == "Qwen3Model":
            call_kw["attention_mask"] = {"full_attention": None}

        out = trunk(**call_kw)
        captured[num_layers] = out.last_hidden_state
        if rows.calls != num_layers or any(d not in captured for d in needed):
            raise RuntimeError(
                f"Packed varlen covered {rows.calls}/{num_layers} layers; captured={sorted(captured)}"
            )
    finally:
        for h in handles:
            h.remove()
        cleanup()

    ordered_tensors = [captured[d] for d in needed]
    if checkpointed:
        ordered_tensors = list(_ExitVarlen.apply(activate, *ordered_tensors))
    return dict(zip(needed, ordered_tensors, strict=True))


@torch.no_grad()
def probe_packed_varlen(backbone: nn.Module, *, force: bool = False) -> VarlenProbeResult:
    """Empirically test 3-row unpacked parity, cross-row isolation, and causal suffix isolation."""
    trunk = _unwrap_hf_trunk(backbone)
    cls_name = type(trunk).__name__
    cached = getattr(trunk, "_myron_varlen_probe", None)
    if not force and isinstance(cached, VarlenProbeResult):
        return cached

    if any(p.is_meta for p in trunk.parameters()) or any(b.is_meta for b in trunk.buffers()):
        return VarlenProbeResult(False, cls_name, "trunk has unmaterialized meta tensors")

    if err := _structural_varlen_error(trunk):
        res = VarlenProbeResult(False, cls_name, err)
        trunk._myron_varlen_probe = res  # type: ignore[attr-defined]
        return res

    layers, emb_mod = _discover_block_list_and_embeddings(trunk)
    assert layers is not None and emb_mod is not None
    cfg = trunk.config
    num_layers = int(getattr(cfg, "num_hidden_layers", len(layers)))
    first_p = next(trunk.parameters(), None)
    dev = first_p.device if first_p is not None else torch.device("cpu")
    float_p = next((p for p in trunk.parameters() if p.is_floating_point()), None)
    dtype = float_p.dtype if float_p is not None else torch.float32
    vocab = max(16, int(getattr(cfg, "vocab_size", None) or getattr(emb_mod, "num_embeddings", 64)))

    r0 = [1 % vocab, 2 % vocab, 3 % vocab, 4 % vocab]
    r1 = [5 % vocab, 6 % vocab]
    r2 = [7 % vocab, 8 % vocab, 9 % vocab, 10 % vocab, 11 % vocab]
    offsets = torch.tensor([0, 4, 6, 11], dtype=torch.int32, device=dev)
    positions = torch.tensor([[0, 1, 2, 3, 0, 1, 0, 1, 2, 3, 4]], dtype=torch.long, device=dev)

    was_training = trunk.training
    trunk.eval()
    try:
        packed_a = torch.tensor([r0 + r1 + r2], dtype=torch.long, device=dev)
        states_a = _packed_varlen_hidden_core(
            trunk, trunk, packed_a, positions, _Rows(offsets, 5), depths=(0, num_layers)
        )
        last_a = states_a[num_layers][0]
        if not torch.isfinite(last_a).all():
            res = VarlenProbeResult(False, cls_name, "non-finite packed hidden states")
            trunk._myron_varlen_probe = res  # type: ignore[attr-defined]
            return res

        unpacked_max_err = 0.0
        for start, row_vals in ((0, r0), (4, r1), (6, r2)):
            s_ids = torch.tensor([row_vals], dtype=torch.long, device=dev)
            try:
                s_out = trunk(input_ids=s_ids, use_cache=False, return_dict=True)
            except TypeError:
                s_out = trunk(input_ids=s_ids)
            ref_h = s_out.last_hidden_state[0] if hasattr(s_out, "last_hidden_state") else s_out[0][0]
            diff = float((last_a[start : start + len(row_vals)].float() - ref_h.float()).abs().max().item())
            unpacked_max_err = max(unpacked_max_err, diff)

        r0_mut = [(x + 3) % vocab for x in r0]
        r1_mut = [(x + 5) % vocab for x in r1]
        packed_b = torch.tensor([r0_mut + r1_mut + r2], dtype=torch.long, device=dev)
        last_b = _packed_varlen_hidden_core(
            trunk, trunk, packed_b, positions, _Rows(offsets, 5), depths=(num_layers,)
        )[num_layers][0]
        leak_across = float((last_b[6:11].float() - last_a[6:11].float()).abs().max().item())

        r2_fut = r2[:3] + [(r2[3] + 4) % vocab, (r2[4] + 6) % vocab]
        packed_c = torch.tensor([r0 + r1 + r2_fut], dtype=torch.long, device=dev)
        last_c = _packed_varlen_hidden_core(
            trunk, trunk, packed_c, positions, _Rows(offsets, 5), depths=(num_layers,)
        )[num_layers][0]
        leak_from_future = float((last_c[6:9].float() - last_a[6:9].float()).abs().max().item())
    except (ValueError, TypeError, RuntimeError) as exc:
        res = VarlenProbeResult(False, cls_name, str(exc))
        trunk._myron_varlen_probe = res  # type: ignore[attr-defined]
        return res
    finally:
        if was_training:
            trunk.train()

    parity_tol = 2e-2 if dtype in (torch.bfloat16, torch.float16) else 1e-4
    leak_tol = 1e-3 if dtype in (torch.bfloat16, torch.float16) else 1e-6
    reasons: list[str] = []
    if unpacked_max_err > parity_tol:
        reasons.append(f"unpacked parity diff {unpacked_max_err:.3e} > {parity_tol:.1e}")
    if leak_across > leak_tol:
        reasons.append(f"cross-row leak {leak_across:.3e} > {leak_tol:.1e}")
    if leak_from_future > leak_tol:
        reasons.append(f"future-token leak {leak_from_future:.3e} > {leak_tol:.1e}")

    passed = not reasons
    res = VarlenProbeResult(
        passed=passed,
        trunk_class=cls_name,
        reason="ok" if passed else "; ".join(reasons),
        unpacked_max_err=unpacked_max_err,
        leak_across=leak_across,
        leak_from_future=leak_from_future,
    )
    trunk._myron_varlen_probe = res  # type: ignore[attr-defined]
    return res


def supports_packed_varlen(backbone: nn.Module) -> bool:
    """Return True if `backbone` is a verified causal trunk (allowlisted or probe-verified)."""
    trunk = _unwrap_hf_trunk(backbone)
    if _structural_varlen_error(trunk):
        return False
    if is_packed_varlen_trunk(trunk):
        return True
    return probe_packed_varlen(trunk).passed


def packed_varlen_hidden(
    backbone: nn.Module,
    packed_ids: Tensor,
    positions: Tensor,
    rows: _Rows,
    depths: Sequence[int] = (),
) -> dict[int, Tensor]:
    """States [1, tokens, dim] of rows that lie end to end in one sequence, at `depths` and after the last layer.

    `packed_ids` and `positions` are [1, tokens]. Every row starts at position 0 and attends to itself only. Works with
    activation checkpointing on any of the layers: attention is switched back on for the recomputation.
    """
    trunk = _unwrap_hf_trunk(backbone)
    if not supports_packed_varlen(trunk):
        reason = probe_packed_varlen(trunk).reason
        raise ValueError(
            f"Packed varlen is not supported on {type(trunk).__name__} ({reason}); "
            f"built-in allowlist is {sorted(PACKED_VARLEN_TRUNKS)}"
        )
    return _packed_varlen_hidden_core(backbone, trunk, packed_ids, positions, rows, depths)


def packed_varlen_states(
    backbone: nn.Module,
    ids: Tensor,
    mask: Tensor,
    depths: tuple[int, ...],
    min_saved_fraction: float,
) -> tuple[Tensor, ...] | None:
    """Zero-pad causal varlen forward across dense & sparse-MoE HF trunks, supporting activation checkpointing.

    Captures and repads only the requested readout depths (`output_hidden_states=False`),
    so padded tokens never enter self-attention or MoE routers/experts and unused
    layer activations are never retained across the trunk.
    """
    trunk = _unwrap_hf_trunk(backbone)
    if not supports_packed_varlen(trunk):
        reason = probe_packed_varlen(trunk).reason
        raise ValueError(
            f"Packed varlen is not supported on {type(trunk).__name__} ({reason}); "
            f"built-in allowlist is {sorted(PACKED_VARLEN_TRUNKS)}"
        )
    packed = _validate_and_pack_mask(ids, mask, min_saved_fraction, "Packed varlen")
    if packed is None:
        return None
    batch, width, index, positions, offsets, max_len = packed
    packed_ids = ids.reshape(-1).index_select(0, index).unsqueeze(0)
    states = packed_varlen_hidden(backbone, packed_ids, positions, _Rows(offsets, max_len), depths)

    repadded: dict[int, Tensor] = {}
    for d, tensor in states.items():
        part = tensor.squeeze(0)
        dense = part.new_zeros((batch * width, part.shape[-1])).index_copy_(0, index, part)
        repadded[d] = dense.view(batch, width, -1)

    num_layers = max(states)
    fallback_ref = repadded[num_layers]
    return tuple(repadded.get(i, fallback_ref) for i in range(num_layers + 1))
