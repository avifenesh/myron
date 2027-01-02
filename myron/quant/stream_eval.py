"""Single-device layer-streaming teacher-vs-candidate KL evaluator for arbitrary causal LMs.

Streams decoder layers one at a time (`O(1 layer)` resident weights) across dense,
Sparse-MoE, hybrid, MLA, and VLM text trunks, evaluating one or more `RoleQuantPolicy`
arms against the unquantized teacher in a single pass with exact chunked full-vocabulary
KL, top-1/top-5 agreement, and perplexity.
"""

from __future__ import annotations

import contextlib
import gc
import inspect
import json
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor, nn

from .topology import (
    ModelTopology,
    RoleQuantPolicy,
    classify_tensor_role,
    inspect_model_topology,
    resolve_role_policy,
)

_E4M3_MAX = 448.0
_E2M1_MAX = 6.0
_E2M1_LEVELS: tuple[float, ...] = (
    -6.0, -4.0, -3.0, -2.0, -1.5, -1.0, -0.5, 0.0,
    0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
)
_NF4_LEVELS: tuple[float, ...] = (
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453,
    -0.28444138169288635, -0.18477343022823334, -0.09105003625154495, 0.0,
    0.07958029955625534, 0.16093020141124725, 0.24611230194568634, 0.33791524171829224,
    0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
)

_THINK_START_STRINGS = ("<think>", "<|thought|>", "[THINK]", "<|think|>")
_THINK_END_STRINGS = ("</think>", "<|end_thought|>", "[/THINK]", "<|/think|>")
_TOOL_STRINGS = ("<tool_call>", "</tool_call>", "<|tool_call|>", "[TOOL_CALLS]", "<|plugin|>", "<function=")


@dataclass(frozen=True)
class SpecialTokenMap:
    """Dynamically discovered control and reasoning token IDs for any tokenizer or checkpoint."""

    all_special_ids: tuple[int, ...]
    eos_ids: tuple[int, ...]
    bos_id: int | None
    pad_id: int | None
    think_start_id: int | None
    think_end_id: int | None
    tool_call_ids: tuple[int, ...]
    named_tokens: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_special_token_map(tokenizer_or_dir: Any) -> SpecialTokenMap:
    """Extract special, reasoning, and tool-call token IDs without hardcoded model constants."""
    named: dict[str, int] = {}
    special_ids: set[int] = set()
    eos_ids: list[int] = []
    bos_id: int | None = None
    pad_id: int | None = None

    if isinstance(tokenizer_or_dir, (str, Path)):
        root = Path(tokenizer_or_dir)
        base = root.parent if root.is_file() else root
        tok_cfg_path = base / "tokenizer_config.json"
        tok_json_path = base / "tokenizer.json"
        cfg_path = base / "config.json"

        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8")) if tok_cfg_path.is_file() else {}
        if isinstance(tok_cfg.get("added_tokens_decoder"), Mapping):
            for raw_id, meta in tok_cfg["added_tokens_decoder"].items():
                tid = int(raw_id)
                content = str(meta.get("content", "")) if isinstance(meta, Mapping) else str(meta)
                if content:
                    named[content] = tid
                if not isinstance(meta, Mapping) or meta.get("special", False):
                    special_ids.add(tid)

        if tok_json_path.is_file():
            tok_data = json.loads(tok_json_path.read_text(encoding="utf-8"))
            for entry in tok_data.get("added_tokens", ()) or ():
                if isinstance(entry, Mapping) and "id" in entry and "content" in entry:
                    tid = int(entry["id"])
                    named[str(entry["content"])] = tid
                    if entry.get("special", False):
                        special_ids.add(tid)
            vocab = (tok_data.get("model") or {}).get("vocab")
            if isinstance(vocab, Mapping):
                for tok_str in (*_THINK_START_STRINGS, *_THINK_END_STRINGS, *_TOOL_STRINGS):
                    if tok_str in vocab:
                        named.setdefault(tok_str, int(vocab[tok_str]))

        def _resolve_tok_field(val: Any) -> int | None:
            if isinstance(val, int):
                return val
            if isinstance(val, Mapping):
                val = val.get("content")
            if isinstance(val, str) and val in named:
                return named[val]
            return None

        bos_id = _resolve_tok_field(tok_cfg.get("bos_token"))
        pad_id = _resolve_tok_field(tok_cfg.get("pad_token"))
        eos_from_tok = _resolve_tok_field(tok_cfg.get("eos_token"))
        if eos_from_tok is not None:
            eos_ids.append(eos_from_tok)

        if cfg_path.is_file():
            raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            text_cfg = raw_cfg.get("text_config") if isinstance(raw_cfg.get("text_config"), Mapping) else raw_cfg
            raw_eos = text_cfg.get("eos_token_id", raw_cfg.get("eos_token_id"))
            if isinstance(raw_eos, int):
                eos_ids.append(raw_eos)
            elif isinstance(raw_eos, list):
                eos_ids.extend(int(x) for x in raw_eos if isinstance(x, int))
            if bos_id is None and isinstance(text_cfg.get("bos_token_id"), int):
                bos_id = int(text_cfg["bos_token_id"])
            if pad_id is None and isinstance(text_cfg.get("pad_token_id"), int):
                pad_id = int(text_cfg["pad_token_id"])
    else:
        tok = tokenizer_or_dir
        for tid in getattr(tok, "all_special_ids", ()) or ():
            special_ids.add(int(tid))
        for tok_str, tid in zip(
            getattr(tok, "all_special_tokens", ()) or (),
            getattr(tok, "all_special_ids", ()) or (),
        ):
            named[str(tok_str)] = int(tid)
        added_dec = getattr(tok, "added_tokens_decoder", None)
        if isinstance(added_dec, Mapping):
            for raw_id, meta in added_dec.items():
                tid = int(raw_id)
                content = str(getattr(meta, "content", meta))
                named[content] = tid
                if getattr(meta, "special", True):
                    special_ids.add(tid)
        raw_eos = getattr(tok, "eos_token_id", None)
        if isinstance(raw_eos, int):
            eos_ids.append(raw_eos)
        elif isinstance(raw_eos, (list, tuple)):
            eos_ids.extend(int(x) for x in raw_eos if isinstance(x, int))
        if isinstance(getattr(tok, "bos_token_id", None), int):
            bos_id = int(tok.bos_token_id)
        if isinstance(getattr(tok, "pad_token_id", None), int):
            pad_id = int(tok.pad_token_id)
        conv = getattr(tok, "convert_tokens_to_ids", None)
        unk_id = getattr(tok, "unk_token_id", None)
        if callable(conv):
            for candidate in (*_THINK_START_STRINGS, *_THINK_END_STRINGS, *_TOOL_STRINGS):
                cid = conv(candidate)
                if isinstance(cid, int) and cid >= 0 and cid != unk_id:
                    named.setdefault(candidate, cid)

    for x in (*eos_ids, bos_id, pad_id):
        if x is not None:
            special_ids.add(x)

    think_start = next((named[s] for s in _THINK_START_STRINGS if s in named), None)
    think_end = next((named[s] for s in _THINK_END_STRINGS if s in named), None)
    tool_ids = sorted({tid for s, tid in named.items() if s in _TOOL_STRINGS or "tool_call" in s.lower()})
    special_ids.update(x for x in (think_start, think_end, *tool_ids) if x is not None)

    dedup_eos = tuple(dict.fromkeys(eos_ids))
    return SpecialTokenMap(
        all_special_ids=tuple(sorted(special_ids)),
        eos_ids=dedup_eos,
        bos_id=bos_id,
        pad_id=pad_id,
        think_start_id=think_start,
        think_end_id=think_end,
        tool_call_ids=tuple(tool_ids),
        named_tokens=dict(sorted(named.items(), key=lambda kv: kv[1])),
    )


def _pad_last_dim(x: Tensor, block: int) -> tuple[Tensor, int]:
    cols = x.shape[-1]
    rem = cols % block
    if rem == 0:
        return x, cols
    return F.pad(x, (0, block - rem)), cols


def _quantize_codebook(normed: Tensor, levels: Sequence[float]) -> Tensor:
    cb = torch.tensor(levels, device=normed.device, dtype=torch.float32)
    mids = 0.5 * (cb[:-1] + cb[1:])
    idx = torch.bucketize(normed.clamp(cb[0], cb[-1]), mids)
    return cb.index_select(0, idx.reshape(-1)).view_as(normed)


def _walsh_hadamard_32(blocks: Tensor) -> Tensor:
    """Orthogonal 32-point Walsh-Hadamard transform along the last dimension."""
    y = blocks
    step = 1
    while step < 32:
        y = y.view(*blocks.shape[:-1], 32 // (2 * step), 2, step)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(blocks.shape)
        step *= 2
    return y * (32.0 ** -0.5)


def simulate_quantize_tensor(weight: Tensor, precision: str) -> Tensor:
    """Simulate weight quantization round-trip for a 2D or 3D parameter tensor."""
    if precision == "fp32" or weight.ndim < 2 or not weight.is_floating_point():
        return weight
    if precision in ("bf16", "bf12"):
        return weight if weight.dtype == torch.bfloat16 else weight.to(torch.bfloat16).to(weight.dtype)
    if precision == "fp16":
        return weight.to(torch.float16).to(weight.dtype)
    if precision == "drop":
        return torch.zeros_like(weight)

    orig_shape = weight.shape
    orig_dtype = weight.dtype
    flat = weight.detach().float().reshape(-1, orig_shape[-1])

    if precision == "mxfp8":
        padded, cols = _pad_last_dim(flat, 32)
        blocks = padded.view(padded.shape[0], -1, 32)
        amax = blocks.abs().amax(dim=-1)
        nz = amax > 0
        exp = torch.ones_like(amax, dtype=torch.int32)
        exp[nz] = torch.ceil(torch.log2(amax[nz] / _E4M3_MAX)).to(torch.int32) + 127
        exp = exp.clamp(1, 254)
        scale = torch.where(nz, torch.exp2((exp - 127).float()), torch.ones_like(amax)).unsqueeze(-1)
        q = (blocks / scale).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn).float() * scale
        return q.reshape(padded.shape[0], -1)[:, :cols].reshape(orig_shape).to(orig_dtype)

    if precision == "fp8":
        amax = flat.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        scale = amax / _E4M3_MAX
        q = (flat / scale).clamp(-_E4M3_MAX, _E4M3_MAX).to(torch.float8_e4m3fn).float() * scale
        return q.reshape(orig_shape).to(orig_dtype)

    if precision == "w8":
        padded, cols = _pad_last_dim(flat, 128)
        blocks = padded.view(padded.shape[0], -1, 128)
        scale = (blocks.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-12)
        q = torch.round(blocks / scale).clamp(-127.0, 127.0) * scale
        return q.reshape(padded.shape[0], -1)[:, :cols].reshape(orig_shape).to(orig_dtype)

    if precision == "mxfp4":
        padded, cols = _pad_last_dim(flat, 32)
        blocks = padded.view(padded.shape[0], -1, 32)
        amax = blocks.abs().amax(dim=-1)
        nz = amax > 0
        exp = torch.ones_like(amax, dtype=torch.int32)
        exp[nz] = torch.ceil(torch.log2(amax[nz] / _E2M1_MAX)).to(torch.int32) + 127
        exp = exp.clamp(1, 254)
        scale = torch.where(nz, torch.exp2((exp - 127).float()), torch.ones_like(amax)).unsqueeze(-1)
        q = _quantize_codebook(blocks / scale, _E2M1_LEVELS) * scale
        return q.reshape(padded.shape[0], -1)[:, :cols].reshape(orig_shape).to(orig_dtype)

    if precision == "nvfp4":
        padded, cols = _pad_last_dim(flat, 16)
        blocks = padded.view(padded.shape[0], -1, 16)
        g_amax = blocks.abs().amax().clamp_min(1e-12)
        g_scale = g_amax / (_E2M1_MAX * _E4M3_MAX)
        local_raw = (blocks.abs().amax(dim=-1) / (_E2M1_MAX * g_scale)).clamp(0.0, _E4M3_MAX)
        local_fp8 = local_raw.to(torch.float8_e4m3fn).float()
        eff_scale = (local_fp8 * g_scale).clamp_min(1e-12).unsqueeze(-1)
        q = _quantize_codebook(blocks / eff_scale, _E2M1_LEVELS) * eff_scale
        return q.reshape(padded.shape[0], -1)[:, :cols].reshape(orig_shape).to(orig_dtype)

    if precision in ("int4_g128", "int4_g64", "oq6e"):
        group = 64 if precision in ("int4_g64", "oq6e") else 128
        bits = 6 if precision == "oq6e" else 4
        qmax = float((1 << bits) - 1)
        padded, cols = _pad_last_dim(flat, group)
        blocks = padded.view(padded.shape[0], -1, group)
        lo = blocks.amin(dim=-1, keepdim=True)
        hi = blocks.amax(dim=-1, keepdim=True)
        scale = (hi - lo) / qmax
        safe_scale = scale.clamp_min(1e-12)
        q = torch.round((blocks - lo) / safe_scale).clamp(0.0, qmax)
        deq = lo + q * scale
        return deq.reshape(padded.shape[0], -1)[:, :cols].reshape(orig_shape).to(orig_dtype)

    if precision == "exl3_4bpw":
        padded, cols = _pad_last_dim(flat, 32)
        blocks = padded.view(padded.shape[0], -1, 32)
        rot = _walsh_hadamard_32(blocks)
        scale = rot.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        q_rot = _quantize_codebook(rot / scale, _NF4_LEVELS) * scale
        deq = _walsh_hadamard_32(q_rot)
        return deq.reshape(padded.shape[0], -1)[:, :cols].reshape(orig_shape).to(orig_dtype)

    raise ValueError(f"Unsupported simulation precision {precision!r}")


def _discover_decoder_components(model: nn.Module) -> tuple[nn.Module, nn.ModuleList, nn.Module, nn.Module | None, nn.Linear]:
    from myron.hf import discover_hf_trunk_and_head

    trunk, head = discover_hf_trunk_and_head(model)
    if not hasattr(trunk, "layers") and hasattr(trunk, "language_model") and hasattr(trunk.language_model, "layers"):
        trunk = trunk.language_model

    layers: nn.ModuleList | None = None
    for attr in ("layers", "h", "blocks"):
        cand = getattr(trunk, attr, None)
        if isinstance(cand, nn.ModuleList):
            layers = cand
            break
    if layers is None and hasattr(trunk, "decoder") and isinstance(getattr(trunk.decoder, "layers", None), nn.ModuleList):
        layers = trunk.decoder.layers
    if layers is None:
        raise ValueError(f"Could not find decoder nn.ModuleList (.layers / .h / .blocks) on {type(trunk).__name__}")

    emb: nn.Module | None = None
    if callable(getattr(trunk, "get_input_embeddings", None)):
        cand_e = trunk.get_input_embeddings()
        if isinstance(cand_e, nn.Module):
            emb = cand_e
    if emb is None:
        for attr in ("embed_tokens", "wte", "tok_embeddings", "embeddings"):
            cand_e = getattr(trunk, attr, None)
            if isinstance(cand_e, nn.Module):
                emb = cand_e
                break
    if emb is None:
        raise ValueError(f"Could not find input embeddings on {type(trunk).__name__}")

    final_norm: nn.Module | None = None
    for attr in ("norm", "final_layernorm", "ln_f", "final_layer_norm"):
        cand_n = getattr(trunk, attr, None)
        if isinstance(cand_n, nn.Module):
            final_norm = cand_n
            break

    return trunk, layers, emb, final_norm, head


def _build_row_context(
    trunk: nn.Module,
    sample_embeds: Tensor,
    position_ids: Tensor,
) -> tuple[Any, dict[str, Any]]:
    rotary_emb = getattr(trunk, "rotary_emb", None)
    pos_emb = None
    if isinstance(rotary_emb, nn.Module):
        try:
            pos_emb = rotary_emb(sample_embeds, position_ids)
        except TypeError:
            pos_emb = rotary_emb(sample_embeds, seq_len=sample_embeds.shape[1])

    masks: dict[str, Any] = {"full_attention": None}
    cfg = getattr(trunk, "config", None)
    if cfg is not None:
        try:
            from transformers.masking_utils import (
                create_causal_mask,
                create_sliding_window_causal_mask,
            )

            sig = inspect.signature(create_causal_mask)
            raw_kw: dict[str, Any] = {
                "config": cfg,
                "inputs_embeds": sample_embeds,
                "attention_mask": None,
                "position_ids": position_ids,
            }
            if "cache" in sig.parameters:
                raw_kw["cache"] = None
            elif "past_key_values" in sig.parameters:
                raw_kw["past_key_values"] = None
            if "cache_position" in sig.parameters:
                raw_kw["cache_position"] = position_ids[0]
            masks["full_attention"] = create_causal_mask(**raw_kw)
            ltypes = getattr(cfg, "layer_types", None) or ()
            if getattr(trunk, "has_sliding_layers", False) or "sliding_attention" in ltypes:
                masks["sliding_attention"] = create_sliding_window_causal_mask(**raw_kw)
        except (AttributeError, ImportError, KeyError, RuntimeError, TypeError, ValueError):
            t_len = sample_embeds.shape[1]
            neg_inf = torch.finfo(sample_embeds.dtype).min
            causal = torch.triu(
                torch.full((1, 1, t_len, t_len), neg_inf, device=sample_embeds.device, dtype=sample_embeds.dtype),
                diagonal=1,
            )
            masks["full_attention"] = causal
    return pos_emb, masks


def _forward_decoder_layer(
    layer: nn.Module,
    hidden_states: Tensor,
    *,
    layer_idx: int,
    trunk_cfg: Any,
    position_ids: Tensor,
    position_embeddings: Any,
    masks: Mapping[str, Any],
) -> Tensor:
    ltypes = getattr(trunk_cfg, "layer_types", None)
    if isinstance(ltypes, (list, tuple)) and layer_idx < len(ltypes) and ltypes[layer_idx] in masks:
        attn_mask = masks[ltypes[layer_idx]]
    else:
        attn_mask = masks.get("full_attention")

    sig = inspect.signature(layer.forward)
    params = sig.parameters
    has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())

    candidates: dict[str, Any] = {
        "attention_mask": attn_mask,
        "position_ids": position_ids,
        "use_cache": False,
    }
    if position_embeddings is not None:
        candidates["position_embeddings"] = position_embeddings
    if "cache" in params:
        candidates["cache"] = None
    elif "past_key_values" in params:
        candidates["past_key_values"] = None
    if "cache_position" in params:
        candidates["cache_position"] = position_ids[0]

    call_kw = {k: v for k, v in candidates.items() if k in params or (has_var_kw and k in ("attention_mask", "position_ids", "position_embeddings", "use_cache"))}
    out = layer(hidden_states, **call_kw)
    return out[0] if isinstance(out, tuple) else out


def _module_resident_bytes(mod: nn.Module) -> int:
    total = 0
    for p in mod.parameters():
        if not p.is_meta:
            total += p.numel() * p.element_size()
    for b in mod.buffers():
        if not b.is_meta:
            total += b.numel() * b.element_size()
    return total


def _materialize_submodule(
    submod: nn.Module,
    prefix: str,
    ckpt: Any,
    device: torch.device,
    compute_dtype: torch.dtype,
    in_fp32: Any,
) -> None:
    for rel_mod, mod in submod.named_modules():
        mod_prefix = f"{prefix}.{rel_mod}" if (prefix and rel_mod) else (prefix or rel_mod)
        for p_name, param in list(mod.named_parameters(recurse=False)):
            if not param.is_meta:
                continue
            full_name = f"{mod_prefix}.{p_name}" if mod_prefix else p_name
            dtype = torch.float32 if in_fp32(full_name) else compute_dtype
            t_val = ckpt.tensor(full_name).to(device=device, dtype=dtype).contiguous()
            setattr(mod, p_name, nn.Parameter(t_val, requires_grad=False))
        for b_name, buf in list(mod.named_buffers(recurse=False)):
            if not buf.is_meta or b_name in mod._non_persistent_buffers_set:
                continue
            full_name = f"{mod_prefix}.{b_name}" if mod_prefix else b_name
            if full_name in ckpt:
                b_val = ckpt.tensor(full_name).to(device=device)
                if b_val.is_floating_point():
                    b_val = b_val.to(dtype=torch.float32 if in_fp32(full_name) else compute_dtype)
                mod.register_buffer(b_name, b_val.contiguous())


def _read_raw_head_tensors(
    ckpt_dir: Path,
    file_map: Mapping[str, Path],
    head_shape: tuple[int, int],
    has_bias: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[Tensor, Tensor | None]:
    weight_candidates = (
        "lm_head.weight",
        "language_model.lm_head.weight",
        "model.language_model.lm_head.weight",
        "output.weight",
        "embed_out.weight",
        "model.embed_tokens.weight",
        "model.language_model.embed_tokens.weight",
        "language_model.model.embed_tokens.weight",
        "gpt_neox.embed_in.weight",
        "embed_in.weight",
        "tok_embeddings.weight",
        "word_embeddings.weight",
        "transformer.wte.weight",
    )
    w_key = next((k for k in weight_candidates if k in file_map), None)
    if w_key is None:
        w_key = next(
            (k for k in file_map if k.endswith(("lm_head.weight", "embed_tokens.weight", "embed_in.weight", "word_embeddings.weight"))),
            None,
        )
    if w_key is None:
        raise KeyError(f"Could not locate lm_head or tied embed_tokens tensor in {ckpt_dir}")
    with safe_open(str(file_map[w_key]), framework="pt", device="cpu") as f:
        w = f.get_tensor(w_key).to(device=device, dtype=dtype).contiguous()
    if tuple(w.shape) != tuple(head_shape):
        raise ValueError(f"Head tensor {w_key} has shape {tuple(w.shape)}, expected {head_shape}")
    b_val: Tensor | None = None
    if has_bias:
        b_key = w_key.removesuffix(".weight") + ".bias"
        if b_key in file_map:
            with safe_open(str(file_map[b_key]), framework="pt", device="cpu") as f:
                b_val = f.get_tensor(b_key).to(device=device, dtype=dtype).contiguous()
    return w, b_val


def _normalize_rows(
    token_rows: Sequence[Sequence[int]] | Tensor,
    device: torch.device,
) -> list[Tensor]:
    if isinstance(token_rows, Tensor):
        if token_rows.ndim == 1:
            rows_list = [token_rows.tolist()]
        elif token_rows.ndim == 2:
            rows_list = token_rows.tolist()
        else:
            raise ValueError(f"Expected 1D or 2D token tensor, got shape {tuple(token_rows.shape)}")
    else:
        rows_list = [list(r) for r in token_rows]
    tensors = [torch.tensor(r, dtype=torch.long, device=device).unsqueeze(0) for r in rows_list if len(r) >= 2]
    if not tensors:
        raise ValueError("evaluate_streaming_kl requires at least one token row of length >= 2")
    return tensors


def _normalize_policies(
    policies: Mapping[str, str | RoleQuantPolicy] | Sequence[str | RoleQuantPolicy],
) -> list[tuple[str, RoleQuantPolicy]]:
    if isinstance(policies, Mapping):
        items = [(str(name), resolve_role_policy(p)) for name, p in policies.items()]
    else:
        items = []
        for p in policies:
            pol = resolve_role_policy(p)
            items.append((pol.name, pol))
    if not items:
        raise ValueError("evaluate_streaming_kl requires at least one RoleQuantPolicy")
    return items


@torch.no_grad()
def evaluate_streaming_kl(
    model_or_ckpt: nn.Module | str | Path,
    token_rows: Sequence[Sequence[int]] | Tensor,
    policies: Mapping[str, str | RoleQuantPolicy] | Sequence[str | RoleQuantPolicy] = ("balanced-mxfp8",),
    *,
    device: str | torch.device = "cpu",
    compute_dtype: torch.dtype | None = None,
    token_chunk_size: int = 256,
    logit_softcap: float | None = None,
    topology: ModelTopology | None = None,
) -> dict[str, Any]:
    """Evaluate teacher vs quantized candidate KL streaming one decoder layer at a time."""
    if token_chunk_size < 1:
        raise ValueError("token_chunk_size must be >= 1")
    dev = torch.device(device)
    arm_specs = _normalize_policies(policies)
    row_ids = _normalize_rows(token_rows, dev)
    topo = topology or inspect_model_topology(model_or_ckpt)

    if isinstance(model_or_ckpt, nn.Module):
        return _eval_live_module(
            model_or_ckpt,
            topo=topo,
            row_ids=row_ids,
            arm_specs=arm_specs,
            dev=dev,
            compute_dtype=compute_dtype,
            token_chunk_size=token_chunk_size,
            logit_softcap=logit_softcap,
        )
    return _eval_checkpoint_stream(
        Path(model_or_ckpt),
        topo=topo,
        row_ids=row_ids,
        arm_specs=arm_specs,
        dev=dev,
        compute_dtype=compute_dtype,
        token_chunk_size=token_chunk_size,
        logit_softcap=logit_softcap,
    )


def _apply_layer_policy_inplace(
    layer: nn.Module,
    layer_idx: int,
    layer_types: Sequence[str],
    policy: RoleQuantPolicy,
    orig_weights: Mapping[str, Tensor],
) -> None:
    for p_name, param in layer.named_parameters():
        base = orig_weights[p_name]
        role, _ = classify_tensor_role(
            f"model.layers.{layer_idx}.{p_name}",
            shape=tuple(base.shape),
            layer_types=layer_types,
        )
        prec = policy.precision_for_role(role)
        q_val = simulate_quantize_tensor(base, prec)
        param.data.copy_(q_val)


def _restore_layer_inplace(layer: nn.Module, orig_weights: Mapping[str, Tensor]) -> None:
    for p_name, param in layer.named_parameters():
        param.data.copy_(orig_weights[p_name])


def _extract_model_logit_scale(model: nn.Module) -> float:
    """Read multiplicative (`logit_scale`, Cohere) or divisive (`logits_scaling`, Granite) post-head logit scaling."""
    cfg = getattr(model, "config", None)
    for c_obj in (cfg, getattr(cfg, "text_config", None)):
        if c_obj is None:
            continue
        mul_s = getattr(c_obj, "logit_scale", None)
        if mul_s is not None and float(mul_s) != 1.0 and float(mul_s) > 0.0:
            return float(mul_s)
        div_s = getattr(c_obj, "logits_scaling", None)
        if div_s is not None and float(div_s) != 1.0 and float(div_s) > 0.0:
            return 1.0 / float(div_s)
    mul_attr = getattr(model, "logit_scale", None)
    if isinstance(mul_attr, (float, int)) and float(mul_attr) > 0.0 and float(mul_attr) != 1.0:
        return float(mul_attr)
    return 1.0


def _score_chunked_heads(
    row_ids: Sequence[Tensor],
    teacher_states: Sequence[Tensor],
    arm_states: Sequence[Sequence[Tensor]],
    arm_specs: Sequence[tuple[str, RoleQuantPolicy]],
    head_weight: Tensor,
    head_bias: Tensor | None,
    *,
    token_chunk_size: int,
    logit_softcap: float | None,
    logit_scale: float = 1.0,
) -> dict[str, dict[str, Any]]:
    arm_heads = [
        simulate_quantize_tensor(head_weight, pol.precision_for_role("lm_head")).float()
        for _, pol in arm_specs
    ]
    t_head_f = head_weight.float()
    t_bias_f = head_bias.float() if head_bias is not None else None

    per_arm_token_kls: list[list[float]] = [[] for _ in arm_specs]
    per_arm_row_kls: list[list[float]] = [[] for _ in arm_specs]
    per_arm_nll_sum = [0.0 for _ in arm_specs]
    per_arm_top1 = [0 for _ in arm_specs]
    per_arm_top5 = [0 for _ in arm_specs]
    teacher_nll_sum = 0.0
    total_eval_tokens = 0
    vocab_size = int(head_weight.shape[0])
    top5_k = min(5, vocab_size)

    def _cap(logits: Tensor) -> Tensor:
        if logit_scale != 1.0:
            logits = logits * logit_scale
        if logit_softcap is not None and logit_softcap > 0.0:
            return logit_softcap * torch.tanh(logits / logit_softcap)
        return logits

    for r_idx, ids_1t in enumerate(row_ids):
        targets = ids_1t[0, 1:]
        n_tok = int(targets.numel())
        total_eval_tokens += n_tok
        t_h = teacher_states[r_idx][0, :-1].float()
        row_kl_sums = [0.0 for _ in arm_specs]

        for s0 in range(0, n_tok, token_chunk_size):
            s1 = min(s0 + token_chunk_size, n_tok)
            tgt_c = targets[s0:s1]
            t_logits = _cap(F.linear(t_h[s0:s1], t_head_f, t_bias_f)).double()
            t_logp = F.log_softmax(t_logits, dim=-1)
            t_prob = t_logp.exp()
            t_top1 = t_logits.argmax(dim=-1)
            teacher_nll_sum += float((-t_logp.gather(-1, tgt_c.unsqueeze(-1)).squeeze(-1)).sum().item())

            for a_idx in range(len(arm_specs)):
                c_h = arm_states[a_idx][r_idx][0, s0:s1].float()
                c_logits = _cap(F.linear(c_h, arm_heads[a_idx], t_bias_f)).double()
                c_logp = F.log_softmax(c_logits, dim=-1)
                kl_vec = (t_prob * (t_logp - c_logp)).sum(dim=-1).clamp_min(0.0)
                kl_list = kl_vec.detach().cpu().tolist()
                per_arm_token_kls[a_idx].extend(kl_list)
                row_kl_sums[a_idx] += float(sum(kl_list))
                per_arm_nll_sum[a_idx] += float((-c_logp.gather(-1, tgt_c.unsqueeze(-1)).squeeze(-1)).sum().item())
                per_arm_top1[a_idx] += int((c_logits.argmax(dim=-1) == t_top1).sum().item())
                c_top5 = c_logits.topk(top5_k, dim=-1).indices
                per_arm_top5[a_idx] += int((c_top5 == t_top1.unsqueeze(-1)).any(dim=-1).sum().item())

        for a_idx in range(len(arm_specs)):
            per_arm_row_kls[a_idx].append(row_kl_sums[a_idx] / n_tok)

    t_mean_nll = teacher_nll_sum / max(1, total_eval_tokens)
    teacher_ppl = math.exp(min(50.0, t_mean_nll))

    out: dict[str, dict[str, Any]] = {}
    for a_idx, (arm_name, pol) in enumerate(arm_specs):
        tok_kls = sorted(per_arm_token_kls[a_idx])
        p99_idx = min(len(tok_kls) - 1, max(0, math.ceil(0.99 * len(tok_kls)) - 1))
        c_mean_nll = per_arm_nll_sum[a_idx] / max(1, total_eval_tokens)
        cand_ppl = math.exp(min(50.0, c_mean_nll))
        out[arm_name] = {
            "policy": pol.to_dict(),
            "evaluated_rows": len(row_ids),
            "evaluated_tokens": total_eval_tokens,
            "mean_kl": float(sum(tok_kls) / max(1, len(tok_kls))),
            "median_row_kl": float(statistics.median(per_arm_row_kls[a_idx])),
            "p99_token_kl": float(tok_kls[p99_idx]),
            "max_token_kl": float(tok_kls[-1]),
            "top1_agreement": float(per_arm_top1[a_idx] / max(1, total_eval_tokens)),
            "top5_agreement": float(per_arm_top5[a_idx] / max(1, total_eval_tokens)),
            "teacher_ppl": float(teacher_ppl),
            "cand_ppl": float(cand_ppl),
            "ppl_ratio": float(cand_ppl / max(1e-12, teacher_ppl)),
        }
    return out


def _module_device(mod: nn.Module, fallback: torch.device) -> torch.device:
    first = next(mod.parameters(), next(mod.buffers(), None))
    return first.device if first is not None else fallback


def _eval_live_module(
    model: nn.Module,
    *,
    topo: ModelTopology,
    row_ids: list[Tensor],
    arm_specs: list[tuple[str, RoleQuantPolicy]],
    dev: torch.device,
    compute_dtype: torch.dtype | None,
    token_chunk_size: int,
    logit_softcap: float | None,
) -> dict[str, Any]:
    from myron.hf import extract_model_logit_softcap

    was_training = model.training
    model.eval()
    try:
        trunk, layers, emb_mod, final_norm, head_mod = _discover_decoder_components(model)
        softcap = logit_softcap if logit_softcap is not None else extract_model_logit_softcap(model)
        lscale = _extract_model_logit_scale(model)
        first_p = next(model.parameters(), None)
        eff_dtype = compute_dtype or (first_p.dtype if first_p is not None else torch.float32)
        orig_emb_dev = _module_device(emb_mod, dev)

        emb_mod.to(dev)
        try:
            peak_bytes = _module_resident_bytes(emb_mod)
            teacher_states = [emb_mod(ids).to(eff_dtype) for ids in row_ids]
            arm_states: list[list[Tensor]] = []
            emb_w = getattr(emb_mod, "weight", None)
            orig_emb = emb_w.data.clone() if isinstance(emb_w, Tensor) else None
            for _, pol in arm_specs:
                if orig_emb is not None and isinstance(emb_w, Tensor):
                    emb_w.data.copy_(simulate_quantize_tensor(orig_emb, pol.precision_for_role("embedding")))
                    arm_states.append([emb_mod(ids).to(eff_dtype) for ids in row_ids])
                    emb_w.data.copy_(orig_emb)
                else:
                    arm_states.append([t.clone() for t in teacher_states])
            del orig_emb
        finally:
            if orig_emb_dev != dev:
                emb_mod.to(orig_emb_dev)

        trunk_cfg = getattr(trunk, "config", None)
        rotary_mod = getattr(trunk, "rotary_emb", None)
        orig_rot_dev = _module_device(rotary_mod, dev) if isinstance(rotary_mod, nn.Module) else dev
        if isinstance(rotary_mod, nn.Module):
            rotary_mod.to(dev)
        try:
            row_pos = [torch.arange(ids.shape[1], device=dev).unsqueeze(0) for ids in row_ids]
            row_ctx = [_build_row_context(trunk, teacher_states[r], row_pos[r]) for r in range(len(row_ids))]
        finally:
            if isinstance(rotary_mod, nn.Module) and orig_rot_dev != dev:
                rotary_mod.to(orig_rot_dev)

        num_layers = min(len(layers), topo.num_layers)
        for l_idx in range(num_layers):
            raw_layer = layers[l_idx]
            orig_layer_dev = _module_device(raw_layer, dev)
            layer = raw_layer.to(dev)
            peak_bytes = max(peak_bytes, _module_resident_bytes(layer))
            orig_w = {n: p.data.clone() for n, p in layer.named_parameters()}
            try:
                for r in range(len(row_ids)):
                    pe, masks = row_ctx[r]
                    teacher_states[r] = _forward_decoder_layer(
                        layer,
                        teacher_states[r],
                        layer_idx=l_idx,
                        trunk_cfg=trunk_cfg,
                        position_ids=row_pos[r],
                        position_embeddings=pe,
                        masks=masks,
                    )
                for a_idx, (_, pol) in enumerate(arm_specs):
                    _apply_layer_policy_inplace(layer, l_idx, topo.layer_types, pol, orig_w)
                    for r in range(len(row_ids)):
                        pe, masks = row_ctx[r]
                        arm_states[a_idx][r] = _forward_decoder_layer(
                            layer,
                            arm_states[a_idx][r],
                            layer_idx=l_idx,
                            trunk_cfg=trunk_cfg,
                            position_ids=row_pos[r],
                            position_embeddings=pe,
                            masks=masks,
                        )
            finally:
                _restore_layer_inplace(layer, orig_w)
                del orig_w
                if orig_layer_dev != dev:
                    layer.to(orig_layer_dev)

        if final_norm is not None:
            orig_norm_dev = _module_device(final_norm, dev)
            final_norm.to(dev)
            try:
                teacher_states = [final_norm(h) for h in teacher_states]
                arm_states = [[final_norm(h) for h in states] for states in arm_states]
            finally:
                if orig_norm_dev != dev:
                    final_norm.to(orig_norm_dev)

        head_w = head_mod.weight.detach().to(device=dev, dtype=eff_dtype)
        head_b = head_mod.bias.detach().to(device=dev, dtype=eff_dtype) if head_mod.bias is not None else None
        peak_bytes = max(peak_bytes, head_w.numel() * head_w.element_size())

        arms_report = _score_chunked_heads(
            row_ids,
            teacher_states,
            arm_states,
            arm_specs,
            head_w,
            head_b,
            token_chunk_size=token_chunk_size,
            logit_softcap=softcap,
            logit_scale=lscale,
        )
        return {
            "model_id": topo.model_id,
            "streaming_mode": "live_layer_stream",
            "num_layers": num_layers,
            "vocab_size": topo.vocab_size,
            "peak_stage_weight_bytes": peak_bytes,
            "total_checkpoint_bytes": topo.total_bytes,
            "arms": arms_report,
        }
    finally:
        if was_training:
            model.train()


def _instantiate_meta_causal_model(ckpt_dir: Path) -> nn.Module:
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(str(ckpt_dir), local_files_only=True)
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    with torch.device("meta"):
        try:
            model = AutoModelForCausalLM.from_config(cfg)
        except ValueError:
            auto_vlm = getattr(transformers, "AutoModelForImageTextToText", None)
            if auto_vlm is None:
                raise
            model = auto_vlm.from_config(cfg)
    model.to("meta")
    model.eval()
    return model


def _eval_checkpoint_stream(
    ckpt_dir: Path,
    *,
    topo: ModelTopology,
    row_ids: list[Tensor],
    arm_specs: list[tuple[str, RoleQuantPolicy]],
    dev: torch.device,
    compute_dtype: torch.dtype | None,
    token_chunk_size: int,
    logit_softcap: float | None,
) -> dict[str, Any]:
    from myron.adapters.moe_qlora import (
        _kept_in_fp32,
        _reinit_meta_buffer_submodules,
        _resolve_safetensors_map,
        _TrunkCheckpoint,
    )
    from myron.hf import extract_model_logit_softcap

    eff_dtype = compute_dtype or (torch.bfloat16 if dev.type == "cuda" else torch.float32)
    model = _instantiate_meta_causal_model(ckpt_dir)
    softcap = logit_softcap if logit_softcap is not None else extract_model_logit_softcap(model)
    lscale = _extract_model_logit_scale(model)
    trunk, layers, emb_mod, final_norm, head_mod = _discover_decoder_components(model)
    head_shape = (int(head_mod.weight.shape[0]), int(head_mod.weight.shape[1]))
    head_has_bias = head_mod.bias is not None

    in_fp32 = _kept_in_fp32(trunk, eff_dtype)
    _reinit_meta_buffer_submodules(trunk, trunk.config, dev, eff_dtype)

    named_mods = {id(mod): name for name, mod in trunk.named_modules()}
    emb_prefix = named_mods[id(emb_mod)]
    layers_prefix = named_mods[id(layers)]
    norm_prefix = named_mods[id(final_norm)] if final_norm is not None else ""
    file_map = _resolve_safetensors_map(ckpt_dir)

    peak_stage_bytes = 0
    with contextlib.closing(_TrunkCheckpoint(ckpt_dir, trunk)) as ckpt:
        # Stage 1: Materialize input embeddings only, embed rows, then release to meta.
        _materialize_submodule(emb_mod, emb_prefix, ckpt, dev, eff_dtype, in_fp32)
        peak_stage_bytes = max(peak_stage_bytes, _module_resident_bytes(emb_mod))
        teacher_states = [emb_mod(ids).to(eff_dtype) for ids in row_ids]
        arm_states: list[list[Tensor]] = []
        emb_w = getattr(emb_mod, "weight", None)
        orig_emb = emb_w.data.clone() if isinstance(emb_w, Tensor) else None
        for _, pol in arm_specs:
            if orig_emb is not None and isinstance(emb_w, Tensor):
                emb_w.data.copy_(simulate_quantize_tensor(orig_emb, pol.precision_for_role("embedding")))
                arm_states.append([emb_mod(ids).to(eff_dtype) for ids in row_ids])
                emb_w.data.copy_(orig_emb)
            else:
                arm_states.append([t.clone() for t in teacher_states])
        del orig_emb
        emb_mod.to("meta")

        row_pos = [torch.arange(ids.shape[1], device=dev).unsqueeze(0) for ids in row_ids]
        row_ctx = [_build_row_context(trunk, teacher_states[r], row_pos[r]) for r in range(len(row_ids))]
        trunk_cfg = getattr(trunk, "config", None)
        num_layers = min(len(layers), topo.num_layers)

        # Stage 2: Stream one decoder layer at a time onto device, evaluate all arms, then release.
        for l_idx in range(num_layers):
            layer = layers[l_idx]
            l_prefix = f"{layers_prefix}.{l_idx}" if layers_prefix else str(l_idx)
            _materialize_submodule(layer, l_prefix, ckpt, dev, eff_dtype, in_fp32)
            peak_stage_bytes = max(peak_stage_bytes, _module_resident_bytes(layer))
            orig_w = {n: p.data.clone() for n, p in layer.named_parameters()}
            try:
                for r in range(len(row_ids)):
                    pe, masks = row_ctx[r]
                    teacher_states[r] = _forward_decoder_layer(
                        layer,
                        teacher_states[r],
                        layer_idx=l_idx,
                        trunk_cfg=trunk_cfg,
                        position_ids=row_pos[r],
                        position_embeddings=pe,
                        masks=masks,
                    )
                for a_idx, (_, pol) in enumerate(arm_specs):
                    _apply_layer_policy_inplace(layer, l_idx, topo.layer_types, pol, orig_w)
                    for r in range(len(row_ids)):
                        pe, masks = row_ctx[r]
                        arm_states[a_idx][r] = _forward_decoder_layer(
                            layer,
                            arm_states[a_idx][r],
                            layer_idx=l_idx,
                            trunk_cfg=trunk_cfg,
                            position_ids=row_pos[r],
                            position_embeddings=pe,
                            masks=masks,
                        )
            finally:
                del orig_w
                layer.to("meta")
                gc.collect()

        # Stage 3: Final norm + chunked LM head KL/PPL evaluation.
        if final_norm is not None:
            _materialize_submodule(final_norm, norm_prefix, ckpt, dev, eff_dtype, in_fp32)
            peak_stage_bytes = max(peak_stage_bytes, _module_resident_bytes(final_norm))
            teacher_states = [final_norm(h) for h in teacher_states]
            arm_states = [[final_norm(h) for h in states] for states in arm_states]
            final_norm.to("meta")

    head_w, head_b = _read_raw_head_tensors(ckpt_dir, file_map, head_shape, head_has_bias, dev, eff_dtype)
    peak_stage_bytes = max(peak_stage_bytes, head_w.numel() * head_w.element_size())
    arms_report = _score_chunked_heads(
        row_ids,
        teacher_states,
        arm_states,
        arm_specs,
        head_w,
        head_b,
        token_chunk_size=token_chunk_size,
        logit_softcap=softcap,
        logit_scale=lscale,
    )
    del head_w, head_b
    return {
        "model_id": topo.model_id,
        "streaming_mode": "checkpoint_layer_stream",
        "num_layers": num_layers,
        "vocab_size": topo.vocab_size,
        "peak_stage_weight_bytes": peak_stage_bytes,
        "total_checkpoint_bytes": topo.total_bytes,
        "special_tokens": extract_special_token_map(ckpt_dir).to_dict(),
        "arms": arms_report,
    }
