"""Mistral 5 Flash v2 quantization for two DGX Sparks (256 GiB unified memory).

Extends ``myron.quant.flash`` with:
1. Integrated exact zero-column trimming before per-expert ReLU² energy budgeting.
2. Zero-fallback lossless E8M0 scale packing (4-bit deltas + sparse overflow high nibbles)
   so outlier rows never force an entire 512-expert bank back to uncompressed uint8.
3. Per-module OCP MXFP8 dense quantization (``float8_e4m3fn`` + block-32 UE8M0 scales)
   paired with bit-exact lossless BF12+CSR packing (``encode_bf16``) for sensitive or
   vocabulary projections, plus 100% lossless Pixtral Vision and native 3-token MTP.
"""
from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from .artifacts import FileIdentities, sha, verify_file
from .flash import (
    EXPERTS,
    LATENT,
    MODEL,
    PARTS,
    REVISION,
    WIDTH,
    _pack,
    _unpack,
    allocate,
    compact,
    decode,
    decode_bf16,
    encode_bf16,
    energy,
    project,
    select,
)
from .flash_pack import GIB, SOURCE, Source, _commit, _layer_name, _resume, _write, check_memory, limit_cuda
from .flash_probe import environment

FORMAT_V2 = "myron.flash.mxfp4.2"
E4M3_MAX = 448.0

_GDP_LAYERS = frozenset({
    0, 2, 4, 7, 9, 11, 14, 16, 18, 21, 23, 25, 28, 30, 32, 35, 37, 39, 42, 44,
    46, 49, 51, 53, 55, 58, 60, 62, 65, 67, 69, 72, 74, 76, 79, 81, 83, 86, 88, 90,
})
_ATTN_LAYERS = frozenset({5, 12, 19, 26, 33, 40, 47, 56, 63, 70, 77, 84})
_LAYER_RE = re.compile(r"layers\.(\d+)\.(.+)")
_ROUTED_RE = re.compile(r"layers\.(\d+)\.experts\.(\d+)\.(.+)")


@dataclass(frozen=True)
class DensePolicy:
    """Per-module dense storage policy: 'mxfp8', 'bf12' (lossless), or 'bf16' (raw lossless)."""

    gdp: str = "mxfp8"
    shared_experts: str = "mxfp8"
    dense_ffn: str = "mxfp8"
    attention: str = "bf12"
    moe_latent: str = "bf12"
    lm_head: str = "bf12"
    embeddings: str = "bf12"
    mtp_dense: str = "mxfp8"
    vision: str = "bf16"
    control: str = "bf16"

    def __post_init__(self) -> None:
        allowed = {"mxfp8", "bf12", "bf16"}
        for name in (
            "gdp", "shared_experts", "dense_ffn", "attention", "moe_latent",
            "lm_head", "embeddings", "mtp_dense", "vision", "control",
        ):
            val = getattr(self, name)
            if val not in allowed:
                raise ValueError(f"invalid precision {val!r} for {name}")
        if self.control != "bf16":
            raise ValueError("control tensors must remain lossless bf16/fp32")

    def to_dict(self) -> dict[str, str]:
        return {
            "gdp": self.gdp,
            "shared_experts": self.shared_experts,
            "dense_ffn": self.dense_ffn,
            "attention": self.attention,
            "moe_latent": self.moe_latent,
            "lm_head": self.lm_head,
            "embeddings": self.embeddings,
            "mtp_dense": self.mtp_dense,
            "vision": self.vision,
            "control": self.control,
        }


PRESETS: dict[str, DensePolicy] = {
    # Conservative: only GDP in MXFP8, everything else lossless BF12/BF16.
    "gdp-mxfp8": DensePolicy(
        gdp="mxfp8", shared_experts="bf12", dense_ffn="bf12",
        attention="bf12", moe_latent="bf12", lm_head="bf12",
        embeddings="bf12", mtp_dense="bf12", vision="bf16",
    ),
    # Balanced: GDP + shared experts + dense FFN + MTP dense in MXFP8;
    # Sparse MQA attention, MoE latent bottlenecks, lm_head, embeddings lossless BF12; vision BF16.
    "balanced-mxfp8": DensePolicy(
        gdp="mxfp8", shared_experts="mxfp8", dense_ffn="mxfp8",
        attention="bf12", moe_latent="bf12", lm_head="bf12",
        embeddings="bf12", mtp_dense="mxfp8", vision="bf16",
    ),
    # Aggressive dense: all trunk linear projections (including MQA & latent) in MXFP8,
    # keeping lm_head & embeddings lossless BF12 and vision lossless BF16.
    "full-trunk-mxfp8": DensePolicy(
        gdp="mxfp8", shared_experts="mxfp8", dense_ffn="mxfp8",
        attention="mxfp8", moe_latent="mxfp8", lm_head="bf12",
        embeddings="bf12", mtp_dense="mxfp8", vision="bf16",
    ),
    # Reference lossless dense (all BF12 packed, 0.0000 dense KL).
    "lossless-bf12": DensePolicy(
        gdp="bf12", shared_experts="bf12", dense_ffn="bf12",
        attention="bf12", moe_latent="bf12", lm_head="bf12",
        embeddings="bf12", mtp_dense="bf12", vision="bf16",
    ),
}


def classify_dense_tensor(key: str) -> str:
    """Map any non-routed Mistral 5 Flash tensor key to its squeezing group."""
    if key.startswith(("vision_encoder.", "vision_language_adapter.", "patch_merger.")):
        return "vision"
    if key == "tok_embeddings.weight":
        return "embeddings"
    if key == "output.weight":
        return "lm_head"
    if key.startswith("mtp"):
        if ".experts." in key:
            return "mtp_routed"
        if key.endswith(".weight") and any(
            tok in key for tok in (
                ".attention.wq.", ".attention.wk.", ".attention.wv.", ".attention.wo.",
                ".shared_experts.", "routed_expert_down_proj", "routed_expert_up_proj",
                "mtp_linear.weight",
            )
        ) and "indexer" not in key and "norm" not in key:
            return "mtp_dense"
        return "control"

    m = _LAYER_RE.fullmatch(key)
    if m is None:
        return "control"
    layer_idx = int(m[1])
    rest = m[2]
    if not rest.endswith(".weight"):
        return "control"
    if "norm" in rest or "indexer" in rest or "conv1d" in rest or rest == "gate.weight":
        return "control"
    if rest in ("attention.w_beta.weight", "attention.w_decay.weight"):
        return "control"
    if rest in ("attention.wq.weight", "attention.wk.weight", "attention.wv.weight",
                "attention.wo.weight", "attention.wo_gate.weight"):
        return "gdp" if layer_idx in _GDP_LAYERS else "attention"
    if rest.startswith("shared_experts."):
        return "shared_experts"
    if rest.startswith("ffn.ffn."):
        return "dense_ffn"
    if rest in ("routed_expert_down_proj.weight", "routed_expert_up_proj.weight"):
        return "moe_latent"
    return "control"


def quantize_mxfp8(weight: Tensor) -> tuple[Tensor, Tensor]:
    """OCP MXFP8 quantization (float8_e4m3fn + block-32 UE8M0 scales along dim -1)."""
    if weight.ndim != 2 or weight.shape[1] % 32 != 0:
        raise ValueError(f"MXFP8 requires 2D tensor with 32-aligned K, got {tuple(weight.shape)}")
    if not torch.isfinite(weight).all():
        raise ValueError("MXFP8 requires finite weights")
    rows, cols = weight.shape
    blocks = weight.float().view(rows, cols // 32, 32)
    amax = blocks.abs().amax(dim=-1)
    # Power-of-two UE8M0 scale >= amax / 448.0 in normal range [1, 254] (0 and 255 are
    # rejected by b12x/ExactMX; all-zero blocks store q=0.0 with scale exp=1 -> exact 0.0).
    nonzero = amax > 0
    exp = torch.ones_like(amax, dtype=torch.int32)
    exp[nonzero] = torch.ceil(torch.log2(amax[nonzero] / E4M3_MAX)).to(torch.int32) + 127
    exp = exp.clamp(1, 254)
    scale_u8 = exp.to(torch.uint8)
    scale_f32 = torch.where(nonzero, torch.exp2((exp - 127).float()), torch.ones_like(amax))
    q = (blocks / scale_f32.unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return q.view(rows, cols), scale_u8


def dequantize_mxfp8(q: Tensor, scale_u8: Tensor, *, dtype: torch.dtype = torch.bfloat16) -> Tensor:
    """Dequantize OCP MXFP8 (float8_e4m3fn + uint8 UE8M0 block-32 scales) back to BF16/FP32."""
    if q.ndim != 2 or scale_u8.ndim != 2 or q.shape[0] != scale_u8.shape[0] or q.shape[1] != scale_u8.shape[1] * 32:
        raise ValueError("mismatched MXFP8 weight and scale shapes")
    if (scale_u8 == 255).any():
        raise ValueError("reserved UE8M0 NaN exponent 255")
    factors = torch.exp2(scale_u8.to(torch.float32) - 127.0)
    out = q.to(torch.float32).view(q.shape[0], -1, 32) * factors.unsqueeze(-1)
    return out.view_as(q).to(dtype)


def encode_dense_tensor(key: str, tensor: Tensor, policy: DensePolicy) -> dict[str, Tensor]:
    """Encode one dense tensor under ``policy`` with verified round-trip for lossless modes."""
    group = classify_dense_tensor(key)
    if group == "mtp_routed":
        return {key: tensor}
    mode = getattr(policy, group)
    if mode == "bf16" or tensor.dtype != torch.bfloat16 or tensor.ndim != 2:
        return {key: tensor}
    if mode == "mxfp8":
        if tensor.shape[1] % 32 != 0:
            return {key: tensor}
        q, sc = quantize_mxfp8(tensor)
        return {f"{key}::mxfp8_q": q.contiguous(), f"{key}::mxfp8_scale": sc.contiguous()}
    # mode == "bf12" (exact lossless 12-bit + sparse exceptions)
    if tensor.numel() < (1 << 20) or tensor.shape[1] % 2 != 0:
        return {key: tensor}
    packed = encode_bf16(tensor)
    if not torch.equal(decode_bf16(packed).view(torch.int16), tensor.view(torch.int16)):
        raise ValueError(f"lossless BF12 verification failed: {key}")
    return {f"{key}::{k}": v.contiguous() for k, v in packed.items()}


def decode_dense_tensor(shard, key: str, device: str = "cpu") -> Tensor:
    """Restore any v2 dense tensor (raw BF16, lossless BF12, or MXFP8 -> BF16).

    Handles both Flare-direct MXFP8 layout (``<base>.weight`` + ``<base>.qscale_weight``,
    or ``<key>`` + ``<key>_scale``) and Myron-namespaced layout (``<key>::mxfp8_q`` +
    ``<key>::mxfp8_scale``).
    """
    keys = set(shard.keys())
    if key in keys:
        t = shard.get_tensor(key).to(device)
        if t.dtype == torch.float8_e4m3fn:
            scale_key = (
                key.removesuffix(".weight") + ".qscale_weight"
                if key.endswith(".weight")
                else key + "_scale"
            )
            if scale_key in keys:
                sc = shard.get_tensor(scale_key).to(device)
                return dequantize_mxfp8(t, sc, dtype=torch.bfloat16)
        return t
    q_key = f"{key}::mxfp8_q"
    if q_key in keys:
        q = shard.get_tensor(q_key).to(device)
        sc = shard.get_tensor(f"{key}::mxfp8_scale").to(device)
        return dequantize_mxfp8(q, sc, dtype=torch.bfloat16)
    prefix = key + "::"
    fields = {k[len(prefix):]: shard.get_tensor(k).to(device) for k in keys if k.startswith(prefix)}
    if not fields:
        raise KeyError(key)
    return decode_bf16(fields)


def encode_scales_v2(scales: Tensor, group: int) -> dict[str, Tensor]:
    """Zero-fallback lossless E8M0 scale compression.

    Every row group stores 4-bit low deltas + 1 base byte. Rows whose max delta exceeds 15
    store ONLY their sparse high-nibble rows (``overflow_rows`` + ``overflow_high``) instead
    of forcing the entire 512-expert bank back to uncompressed uint8.
    """
    if scales.dtype != torch.uint8 or (scales == 255).any():
        raise ValueError("expected valid E8M0 uint8 scales")
    orig_shape = scales.shape
    rows = scales.reshape(-1, group)
    base = rows.amin(-1, keepdim=True)
    delta = rows - base
    low_d = delta & 15
    high_d = delta >> 4
    overflow_rows = (high_d.amax(-1) > 0).nonzero().flatten()

    if group == 128:
        # Pair rows 64 apart so a warp reads contiguous 4-row scale vectors.
        a, b = low_d.chunk(2, -1)
        packed_low = a | (b << 4)
        encoded = torch.cat(
            (packed_low.view(len(scales.flatten(0, -2)), -1),
             base.view(len(scales.flatten(0, -2)), -1)),
            -1,
        ).view(*orig_shape[:-1], -1)
    else:
        encoded = torch.cat((_pack(low_d), base), -1).view(*orig_shape[:-1], -1)

    out: dict[str, Tensor] = {"packed": encoded.contiguous()}
    if len(overflow_rows) > 0:
        hi_sel = high_d.index_select(0, overflow_rows)
        if group == 128:
            ha, hb = hi_sel.chunk(2, -1)
            packed_hi = ha | (hb << 4)
        else:
            packed_hi = _pack(hi_sel)
        out["overflow_rows"] = overflow_rows.to(torch.int32).contiguous()
        out["overflow_high"] = packed_hi.contiguous()

    restored = decode_scales_v2(out, orig_shape, group)
    if not torch.equal(restored, scales):
        raise ValueError("encode_scales_v2 round-trip mismatch")
    return out


def decode_scales_v2(encoded: dict[str, Tensor], orig_shape: tuple[int, ...], group: int) -> Tensor:
    """Exact inverse of ``encode_scales_v2``."""
    packed = encoded["packed"]
    width = orig_shape[-1]
    if group == 128:
        low_bytes = packed[..., : width // 2].reshape(-1, 64)
        base = packed[..., width // 2 :].reshape(-1, 1)
        delta = torch.cat((low_bytes & 15, low_bytes >> 4), -1)
    else:
        rows = packed.reshape(-1, 1 + group // 2)
        delta = _unpack(rows[:, :-1])
        base = rows[:, -1:]
    if "overflow_rows" in encoded:
        ov_rows = encoded["overflow_rows"].long()
        hi_packed = encoded["overflow_high"]
        if group == 128:
            hi = torch.cat((hi_packed & 15, hi_packed >> 4), -1)
        else:
            hi = _unpack(hi_packed)
        delta = delta.clone()
        delta[ov_rows] |= hi << 4
    return (delta + base).reshape(orig_shape)


def active_down_mask(down: Tensor) -> Tensor:
    """Boolean mask of intermediate channels with at least one nonzero E2M1 magnitude in w2."""
    return torch.stack(((down & 7).amax(-2), (down & 112).amax(-2)), -1).flatten(-2) != 0


def energy_v2(bank: tuple[Tensor, ...]) -> Tensor:
    """ReLU² output-energy proxy with exact zero-column masking (zero-w2 columns get 0.0)."""
    scores = energy(bank)
    mask = active_down_mask(bank[2])
    return scores * mask.to(scores.dtype)


def curve_v2(bank: tuple[Tensor, ...], *, alignment: int = 256) -> tuple[Tensor, Tensor]:
    """Discarded energy and exact TP2 resident bytes at each aligned width, using zero-fallback scales."""
    scores = energy_v2(bank)
    order = scores.argsort(dim=-1, descending=True, stable=True)
    n, k = bank[0].shape[-2], bank[2].shape[-2]
    kept = torch.arange(alignment, n + 1, alignment, device=scores.device)
    tail = scores.gather(-1, order).flip(-1).double().cumsum(-1)
    total_e = tail[..., -1:].clamp_min(1e-300)
    loss = torch.nn.functional.pad(tail, (1, 0))[..., n - kept] / total_e
    su, sd = bank[1], bank[3]
    # Exact zero-fallback packed scale size (4-bit delta + base + sparse high rows)
    up_ov = (su.amax(-1) - su.amin(-1) > 15).long().gather(-1, order)
    down_ov = (sd.amax(-1) - sd.amin(-1) > 15).long().sum(-1, keepdim=True)
    up_bytes = kept * (k // 64 + 1) + up_ov.cumsum(-1)[..., kept - 1] * (k // 64 + 4)
    down_bytes = k * (n // 64 + 1) + down_ov * (n // 64 + 4)
    # Full-width splits cleanly across ranks; narrowed experts carry per-rank down scales + 1B/ch groups
    size = kept * k + up_bytes + down_bytes * (1 + (kept < n).long()) + kept * (kept < n)
    return loss, size


def partition_v2(banks, percent: int = 50) -> list[dict[str, Tensor]]:
    """Build balanced TP2 resident expert banks with zero-fallback lossless scale packing."""
    if not 50 <= percent <= 56:
        raise ValueError("rank-zero share must be 50 to 56 percent")
    parts: list[list[tuple[Tensor, ...]]] = [[], []]
    total = assigned = 0
    for bank in banks:
        up, su, down, sd, *mapping = bank
        groups = mapping[0] if mapping else (torch.arange(len(up), device=up.device) // 32).byte()
        # Trim any residual all-zero down columns down to 128-channel alignment
        active = active_down_mask(down)
        count = int(active.sum())
        if count == 0:
            raise ValueError("expert has no active columns")
        width = max(256, (count + 127) // 128 * 128)
        if width < len(up):
            keep = active.clone()
            keep[(~active).nonzero().flatten()[: width - count]] = True
            ids = keep.nonzero().flatten()
            raw = _unpack(down)
            if (raw[:, ~keep] & 7).any():
                raise ValueError("nonzero expert column discarded")
            up, su, down, groups = up[ids], su[ids], _pack(raw.index_select(1, ids)), groups[ids]

        n = len(up)
        total += n
        boundary = ((total * percent + 6400) // 12800) * 128 - assigned
        boundary = min(n - 128, 4096, max(128, n - 3584, boundary))
        assigned += boundary
        for rank, (a, b) in enumerate(((0, boundary), (boundary, n))):
            source_g, local_ids = torch.unique_consecutive(groups[a:b], return_inverse=True)
            scale = sd.mT.index_select(0, source_g.long())
            if not torch.equal(source_g[local_ids], groups[a:b]) or len(source_g) > WIDTH // 32:
                raise ValueError("expert scale map changed")
            codes = down[:, a // 2 : b // 2].unflatten(-1, (-1, 64)).transpose(0, 1)
            parts[rank].append((up[a:b], su[a:b], codes, scale, local_ids.byte()))

    result: list[dict[str, Tensor]] = []
    for pieces in parts:
        up_l, su_l, down_l, sd_l, ids_l = zip(*pieces, strict=True)
        offsets = torch.tensor([0, *map(len, up_l)]).cumsum(0).int()
        su_cat = torch.cat(su_l)
        sd_pad = torch.nn.utils.rnn.pad_sequence(sd_l, batch_first=True, padding_value=127)
        up_sc = encode_scales_v2(su_cat, 48)
        dn_sc = encode_scales_v2(sd_pad, 128)
        entry: dict[str, Tensor] = {
            "offsets": offsets,
            "up": torch.cat(up_l).contiguous(),
            "up_scale": up_sc["packed"],
            "down": torch.cat(down_l).contiguous(),
            "down_scale": dn_sc["packed"],
            "groups": torch.cat(ids_l).contiguous(),
        }
        if "overflow_rows" in up_sc:
            entry["up_scale_overflow_rows"] = up_sc["overflow_rows"]
            entry["up_scale_overflow_high"] = up_sc["overflow_high"]
        if "overflow_rows" in dn_sc:
            entry["down_scale_overflow_rows"] = dn_sc["overflow_rows"]
            entry["down_scale_overflow_high"] = dn_sc["overflow_high"]
        result.append(entry)
    return result


def estimate_dense_bytes(mapping_shapes: dict[str, tuple[tuple[int, ...], str]], policy: DensePolicy) -> dict[str, int]:
    """Compute exact dense byte breakdown under ``policy`` for planning."""
    totals: dict[str, int] = {}
    for key, (shape, dtype_str) in mapping_shapes.items():
        if _ROUTED_RE.fullmatch(key):
            continue
        group = classify_dense_tensor(key)
        numel = 1
        for d in shape:
            numel *= d
        bpe = 2 if dtype_str in ("BF16", "F16") else (4 if dtype_str == "F32" else 1)
        native = numel * bpe
        mode = "bf16" if group == "mtp_routed" else getattr(policy, group)
        if mode == "mxfp8" and dtype_str == "BF16" and len(shape) == 2 and shape[1] % 32 == 0:
            est = numel + numel // 32  # 1 byte E4M3 + 1/32 byte UE8M0
        elif mode == "bf12" and dtype_str == "BF16" and len(shape) == 2 and numel >= (1 << 20):
            est = (numel * 3) // 2  # ~12 bits/wt lossless
        else:
            est = native
        totals[group] = totals.get(group, 0) + est
    return totals


def _pack_dense_v2(
    source: Source,
    out: Path,
    identity: dict,
    policy: DensePolicy,
    *,
    flare_direct: bool = False,
) -> dict[str, dict]:
    """Stream non-routed tensors into dense.safetensors, mtp.safetensors, vision.safetensors.

    When ``flare_direct=True``, MXFP8 weights are written as standard ``<key>`` (fp8_e4m3fn) +
    ``<key>_scale`` (uint8 UE8M0) and BF12/BF16 tensors are written as BF16 so Flare can
    apply BF12+CSR / PackedEmbedding cleanly at load time with zero decompression overhead.
    """
    result: dict[str, dict] = {}
    for name in ("dense", "mtp", "vision"):
        path = out / f"{name}.safetensors"
        info = _resume(path, identity)
        if not info:
            data: dict[str, Tensor] = {}
            native_bytes = 0
            count = 0
            mode_counts: dict[str, int] = {}
            for key in source.mapping:
                if _ROUTED_RE.fullmatch(key):
                    continue
                group = "mtp" if key.startswith("mtp") else (
                    "vision" if key.startswith(("vision", "patch")) else "dense"
                )
                if group != name:
                    continue
                check_memory(f"v2:{key}", report=count % 256 == 0)
                tensor = source.get(key)
                native_bytes += tensor.nbytes
                count += 1
                sub_group = classify_dense_tensor(key)
                mode = "bf16" if sub_group == "mtp_routed" else getattr(policy, sub_group)
                mode_counts[f"{sub_group}:{mode}"] = mode_counts.get(f"{sub_group}:{mode}", 0) + 1

                if mode == "mxfp8" and tensor.dtype == torch.bfloat16 and tensor.ndim == 2 and tensor.shape[1] % 32 == 0:
                    q, sc = quantize_mxfp8(tensor.cuda())
                    if flare_direct:
                        data[key] = q.contiguous().cpu()
                        # Mistral/Flare convention: qscale_weight alongside weight
                        scale_key = key.removesuffix(".weight") + ".qscale_weight" if key.endswith(".weight") else key + "_scale"
                        data[scale_key] = sc.contiguous().cpu()
                    else:
                        data[f"{key}::mxfp8_q"] = q.contiguous().cpu()
                        data[f"{key}::mxfp8_scale"] = sc.contiguous().cpu()
                    del q, sc
                elif (not flare_direct and mode == "bf12" and tensor.dtype == torch.bfloat16
                      and tensor.ndim == 2 and tensor.numel() >= (1 << 20) and tensor.shape[1] % 2 == 0):
                    native_t = tensor.cuda()
                    packed = encode_bf16(native_t)
                    if not torch.equal(decode_bf16(packed).view(torch.int16), native_t.view(torch.int16)):
                        raise ValueError(f"BF12 lossless verification failed: {key}")
                    data.update({f"{key}::{k}": v.contiguous().cpu() for k, v in packed.items()})
                    del packed, native_t
                else:
                    data[key] = tensor
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            check_memory(f"v2:{name}", report=True)
            info = _commit(path, data, identity, tensors=count, native_bytes=native_bytes, modes=mode_counts)
            del data
        result[path.name] = info
    return result


def _scan_v2(source: Source, out: Path, identity: dict) -> tuple[Tensor, Tensor]:
    """Compute or resume exact zero-masked rate-distortion curves for all 36 MoE layers."""
    losses, sizes = [], []
    for layer in source.layers:
        path = out / "curves" / _layer_name(layer)
        if not _resume(path, identity):
            rows = []
            for first in range(0, EXPERTS, 8):
                check_memory(f"scan_v2 {layer}:{first}", report=first == 0)
                batch = [source.bank(layer, e) for e in range(first, first + 8)]
                rows.append(curve_v2(tuple(torch.stack(part) for part in zip(*batch))))
                del batch
            loss, size = [torch.cat(t).cpu() for t in zip(*rows)]
            _commit(path, {"loss": loss, "size": size}, identity)
        profile = load_file(path)
        losses.append(profile["loss"])
        sizes.append(profile["size"])
        print("profiled_v2", layer, "experts", len(losses) * EXPERTS, flush=True)
    return torch.cat(losses), torch.cat(sizes)


@torch.inference_mode()
def convert_and_export_tp2_v2(
    source_path: Path,
    out: Path,
    *,
    policy: DensePolicy,
    max_energy_loss: float = 0.0,
    routed_gib: float | None = None,
    percent: int = 50,
    existing_curves: Path | None = None,
) -> dict:
    """One-pass streaming Mistral 5 Flash v2 conversion directly into a balanced TP2 Spark checkpoint.

    Produces a self-contained Hugging Face / Hyperflare TP2 directory containing:
    - ``dense.safetensors`` (per-module OCP MXFP8 + BF16/BF12 lossless dense weights)
    - ``vision.safetensors`` (100% bit-exact lossless Pixtral vision tower + adapter)
    - ``mtp.safetensors`` (native 3-token MTP with intact 512 routed experts + MXFP8 MTP dense)
    - ``experts-05..86.safetensors`` (balanced TP2 compact variable-width banks with zero-fallback
      lossless E8M0 scale packing and exact zero-column trimming)
    - ``params.json``, ``config.json``, ``consolidated.safetensors.index.json``,
      ``widths.json``, ``myron-flash-v2.json``, ``SHA256SUMS``, ``tekken.json``, ``LICENSE.md``.
    """
    if out.resolve() == source_path.resolve():
        raise ValueError("choose a separate output directory")
    out.mkdir(parents=True, exist_ok=True)
    (out / "curves").mkdir(exist_ok=True)
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    torch.set_float32_matmul_precision("highest")
    limit_cuda(18)
    start = time.monotonic()

    with contextlib.ExitStack() as stack:
        lock = stack.enter_context((out / ".lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        source = Source(source_path, stack)
        base_id = dict(
            format=FORMAT_V2,
            revision=REVISION,
            source_sha256=sha(SOURCE),
            policy=policy.to_dict(),
            codec=sha(Path(__file__).with_name("flash.py")),
            converter=sha(Path(__file__)),
        )

        # 1. Stream dense + vision + MTP directly in Flare-ready layout
        files = _pack_dense_v2(source, out, base_id, policy, flare_direct=True)

        # 2. Compute or reuse rate-distortion curves across all 36 MoE layers
        if existing_curves is not None and existing_curves.is_dir():
            losses_l, sizes_l = [], []
            for layer in source.layers:
                prof = load_file(existing_curves / _layer_name(layer))
                losses_l.append(prof["loss"])
                sizes_l.append(prof["size"])
            loss, sizes = torch.cat(losses_l), torch.cat(sizes_l)
        else:
            loss, sizes = _scan_v2(source, out, base_id)

        frontier = {}
        for tol in (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3):
            req = sizes.masked_fill(loss > tol, torch.iinfo(torch.int64).max).min(-1).values.sum()
            frontier[str(tol)] = int(req)
        _write(out / "frontier.json", frontier)

        if routed_gib is not None:
            budget_bytes = int(routed_gib * GIB)
            chosen, actual_eps = allocate(loss, sizes, budget_bytes, max_loss=max_energy_loss)
        else:
            # Choose minimum byte width meeting max_energy_loss for every expert
            cost = sizes.masked_fill(loss > max_energy_loss, torch.iinfo(torch.int64).max)
            idx = cost.argmin(-1)
            chosen = (idx + 1) * 256
            actual_eps = float(loss.gather(1, idx[:, None]).max())

        plan = dict(zip(map(str, source.layers), chosen.view(-1, EXPERTS).tolist()))
        plan_path = out / "widths.json"
        _write(plan_path, plan)
        layer_id = dict(**base_id, widths_sha256=sha(plan_path), percent=percent)

        # 3. Stream each MoE layer directly into TP2 compact banks with zero-fallback lossless scales
        ranks = [0, 0]
        layout = dict(format=FORMAT_V2, manifest="", policy=policy.to_dict(), widths={}, partitions={})
        weight_map: dict[str, str] = {}
        total_bytes = 0

        for layer in source.layers:
            name = _layer_name(layer)
            path = out / name
            info = _resume(path, layer_id)
            if info is None:
                check_memory(f"pack_v2 {layer}", report=True)
                rng = torch.Generator(device="cuda").manual_seed(2026 + layer)
                x_test = torch.randn((32, LATENT), device="cuda", generator=rng)
                layer_widths = plan[str(layer)]
                banks_cpu = []
                max_err = 0.0
                for e_idx, w_target in enumerate(layer_widths):
                    bank_gpu = source.bank(layer, e_idx)
                    if w_target < WIDTH:
                        ids = select(energy_v2(bank_gpu), w_target)
                        cand = compact(bank_gpu, ids)
                    else:
                        cand = bank_gpu
                    # Quick parity spot-check on first 8 experts per layer
                    if e_idx < 8:
                        ref_y = project(x_test, bank_gpu)
                        cand_y = project(x_test, cand)
                        err = float((ref_y - cand_y).norm() / ref_y.norm().clamp_min(1e-30))
                        max_err = max(max_err, err)
                    banks_cpu.append(tuple(t.cpu() for t in cand))
                    del bank_gpu, cand
                torch.cuda.empty_cache()
                tp2_banks = partition_v2(banks_cpu, percent=percent)
                del banks_cpu
                tensors = {f"layers.{layer}.compact.{r}.{k}": v for r, b in enumerate(tp2_banks) for k, v in b.items()}
                parts_desc = [
                    dict(
                        widths=b["offsets"].diff().tolist(),
                        groups=int(b["down_scale"].shape[1]),
                        up_bytes=int(b["up_scale"].shape[-1]),
                        down_bytes=int(b["down_scale"].shape[-1]),
                        up_overflow=int(len(b["up_scale_overflow_rows"])) if "up_scale_overflow_rows" in b else 0,
                        down_overflow=int(len(b["down_scale_overflow_rows"])) if "down_scale_overflow_rows" in b else 0,
                        payload=sum(v.nbytes for v in b.values()),
                    )
                    for b in tp2_banks
                ]
                info = _commit(path, tensors, layer_id, partitions=parts_desc, max_spot_l2=max_err)
                del tp2_banks, tensors
            files[name] = info
            parts = info["partitions"]
            for r_i, p_d in enumerate(parts):
                ranks[r_i] += p_d["payload"]
            layout["partitions"][str(layer)] = parts
            layout["widths"][str(layer)] = [a + b for a, b in zip(*(p["widths"] for p in parts), strict=True)]
            with safe_open(path, framework="pt") as sh:
                for k in sh.keys():
                    weight_map[k] = name
                    total_bytes += sh.get_slice(k).get_shape().__len__() * 0  # updated below via payload
            total_bytes += info["payload_bytes"]
            print(f"[v2] layer {layer:02d} packed: rank0={ranks[0]/GIB:.2f} GiB rank1={ranks[1]/GIB:.2f} GiB", flush=True)

        # Register dense, mtp, vision keys into weight_map
        for shard_name in ("dense.safetensors", "mtp.safetensors", "vision.safetensors"):
            with safe_open(out / shard_name, framework="pt") as sh:
                for k in sh.keys():
                    if k in weight_map:
                        raise ValueError(f"duplicate tensor key: {k}")
                    weight_map[k] = shard_name
            total_bytes += files[shard_name]["payload_bytes"]

        # Copy static metadata files
        for static_name in ("tekken.json", "LICENSE.md"):
            shutil.copyfile(source_path / static_name, out / static_name)
            files[static_name] = {"sha256": sha(out / static_name), "file_bytes": (out / static_name).stat().st_size}

        params = json.loads((source_path / "params.json").read_text())
        # Record per-module MXFP8 metadata so Flare/Myron readers auto-detect exact dense dtypes
        params["myron_v2"] = {
            "format": FORMAT_V2,
            "policy": policy.to_dict(),
            "worst_energy_fraction": actual_eps,
            "percent": percent,
            "routed_rank_bytes": ranks,
            "dense_bytes": files["dense.safetensors"]["payload_bytes"],
            "mtp_bytes": files["mtp.safetensors"]["payload_bytes"],
            "vision_bytes": files["vision.safetensors"]["payload_bytes"],
            "total_payload_bytes": total_bytes,
        }
        params["myron_tp2"] = layout

        report = dict(
            **layer_id,
            **environment(),
            model=MODEL,
            files=files,
            worst_energy_fraction=actual_eps,
            routed_rank_bytes=ranks,
            total_payload_bytes=total_bytes,
            elapsed_seconds=time.monotonic() - start,
        )
        _write(out / "myron-flash-v2.json", report)
        layout["manifest"] = sha(out / "myron-flash-v2.json")
        _write(out / "params.json", params)
        _write(out / "config.json", {"architectures": ["Mistral5ForConditionalGeneration"]})
        _write(out / "consolidated.safetensors.index.json", {"metadata": {"total_size": total_bytes}, "weight_map": weight_map})

        # Write canonical SHA256SUMS for every deliverable file
        sha_lines = []
        for p in sorted(out.iterdir()):
            if p.is_file() and p.name not in (".lock", "SHA256SUMS") and not p.name.endswith(".partial"):
                sha_lines.append(f"{sha(p)}  {p.name}")
        (out / "SHA256SUMS").write_text("\n".join(sha_lines) + "\n")
        source.pins.check_unchanged()
        print(f"[v2] DONE total={total_bytes/GIB:.2f} GiB (routed={sum(ranks)/GIB:.2f} GiB, "
              f"dense={files['dense.safetensors']['payload_bytes']/GIB:.2f} GiB, "
              f"mtp={files['mtp.safetensors']['payload_bytes']/GIB:.2f} GiB, "
              f"vision={files['vision.safetensors']['payload_bytes']/GIB:.2f} GiB)", flush=True)
        return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert Mistral 5 Flash into Myron v2 Spark TP2 checkpoint.")
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="balanced-mxfp8")
    parser.add_argument("--max-energy-loss", type=float, default=0.0)
    parser.add_argument("--routed-gib", type=float, default=None)
    parser.add_argument("--percent", type=int, default=50)
    parser.add_argument("--existing-curves", type=Path, default=None)
    args = parser.parse_args()
    convert_and_export_tp2_v2(
        args.source,
        args.out,
        policy=PRESETS[args.preset],
        max_energy_loss=args.max_energy_loss,
        routed_gib=args.routed_gib,
        percent=args.percent,
        existing_curves=args.existing_curves,
    )

