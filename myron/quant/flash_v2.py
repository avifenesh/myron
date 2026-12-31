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
import time
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch import Tensor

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
from .flash_pack import (
    GIB,
    SOURCE,
    Source,
    _commit,
    _completed,
    _copy_metadata,
    _layer_name,
    _publish_manifest,
    _resume,
    _write,
    check_memory,
    limit_cuda,
)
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


def _variable_bytes(su: Tensor, sd: Tensor, kept: Tensor, order: Tensor | None = None) -> Tensor:
    """Codes, group map, up scales, sparse high rows and TP2 offsets, before down-scale padding."""
    k = sd.shape[-2]
    up_flags = (su.amax(-1) - su.amin(-1) > 15).long()
    if order is None:
        # An imported v1 curve does not say which selected up rows overflowed.
        up_high = up_flags.sum(-1, keepdim=True).minimum(kept)
    else:
        up_high = up_flags.gather(-1, order).cumsum(-1)[..., kept - 1]
    # Down scales are transposed before encoding. Each group has k/128 rows.
    rows = sd.mT.unflatten(-1, (-1, 128))
    overflow = (rows.amax(-1) - rows.amin(-1) > 15).sum(-1)
    # Channels stay in order, so at most one source group crosses the cut.
    down_high = overflow.sum(-1, keepdim=True) + overflow.amax(-1, keepdim=True)
    # Charge two int32 offsets per rank even though neighbors share one.
    return kept * (k + 1 + k // 64 + 1) + up_high * (k // 64 + 4) + down_high * (64 + 4) + 16


def _padding_bytes(width: Tensor, n: int, k: int, percent: int | None = None) -> Tensor:
    """Per-expert upper bound on two rank-local, layer-padded down scale tables.

    The opposite rank consumes at least floor(share * width/128) tiles.
    Those channels cannot belong to this rank's ordered source span. Where
    the minimum is 256, either rank still has to take at least one tile.
    """
    tiles = width // 128
    left = (tiles * (50 if percent is None else percent) // 100).clamp_min(1)
    right = (tiles * (44 if percent is None else 100 - percent) // 100).clamp_min(1)
    groups = 2 * (n // 32) - (left + right) * 4
    return groups * (k // 128) * 65


def _width_floor(loss: Tensor, alignment: int = 256) -> Tensor:
    # A positive tail after j channels implies at least j+1 active columns.
    # The first lossless width can shrink on the final 128-channel trim.
    return ((loss > 0).sum(-1, keepdim=True) * alignment + 128).clamp_min(256)


def _split_width(width: int, total: int, assigned: int, percent: int) -> int:
    """Rank zero gets the next tiles up to the cumulative rounded cut."""
    boundary = ((total * percent + 6400) // 12800) * 128 - assigned
    return min(width - 128, 4096, max(128, width - 3584, boundary))


def _layout_terms(bank: tuple[Tensor, ...], order: Tensor) -> tuple[Tensor, Tensor]:
    """Retain the source ordering needed to price a budget without storing codes.

    The low five bits are the first 256-channel tile count minus one at
    which this channel survives. Keep the active and up-overflow bits too.
    Down overflow counts belong to source groups, before the rank cut.
    """
    _, su, down, sd = bank
    tiles = torch.arange(order.shape[-1], device=order.device) // 256
    channels = torch.empty_like(order, dtype=torch.uint8)
    channels.scatter_(-1, order, tiles.byte().expand_as(order))
    channels |= active_down_mask(down).byte() << 5
    channels |= (su.amax(-1) - su.amin(-1) > 15).byte() << 6
    rows = sd.mT.unflatten(-1, (-1, 128))
    high = (rows.amax(-1) - rows.amin(-1) > 15).sum(-1)
    return channels.cpu(), high.byte().cpu()


def _expert_layout(channels: Tensor, high: Tensor, index: int):
    """One aligned width, before the cumulative rank cut for the layer."""
    eligible = (channels & 31) <= index
    zeros = eligible & ((channels & 32) == 0)
    active = eligible & ~zeros
    count = int(active.sum())
    width = max(256, (count + 127) // 128 * 128)
    use = active | (zeros & (zeros.cumsum(0) <= width - count))
    groups = use.view(-1, 32).sum(-1)
    used = groups > 0
    ends = groups[used].cumsum(0).tolist()
    if not ends or ends[-1] != width:
        raise ValueError("invalid TP2 channel count")
    up_high = int((use & ((channels & 64) != 0)).sum())
    fixed = width * (LATENT + 1 + LATENT // 64 + 1) + up_high * (LATENT // 64 + 4)
    return width, fixed, ends, [0, *high[used].cumsum(0).tolist()]


def _layout_bytes(experts, percent: int) -> int:
    """Each rank takes the groups intersecting its interval, then pads to its layer maximum."""
    total = assigned = left = right = 0
    size = 8 * (len(experts) + 1)
    for width, fixed, ends, high in experts:
        total += width
        cut = _split_width(width, total, assigned, percent)
        assigned += cut
        # A source group crossing the cut contributes to both ranks.
        a, b = bisect_left(ends, cut) + 1, bisect_right(ends, cut)
        left = max(left, a)
        right = max(right, len(ends) - b)
        size += fixed + (high[a] + high[-1] - high[b]) * 68
    return size + (left + right) * len(experts) * (LATENT // 128) * 65


def _budget_plan(loss: Tensor, layouts, limit: float, budget: int, percent: int):
    """Test common tail cutoffs in order. Padding can cost more at a smaller width."""
    def placement(i, index):
        layer, e = divmod(i, EXPERTS)
        tiles, high = layouts[layer]
        return _expert_layout(tiles[e], high[e], index)

    indices = (loss > 0).sum(-1).tolist()
    layers = [[placement(i, indices[i]) for i in range(start, start + EXPERTS)]
              for start in range(0, len(indices), EXPERTS)]
    prices = [_layout_bytes(layer, percent) for layer in layers]
    tails = loss.tolist()
    if sum(prices) > budget:
        # Visit only widths the cap allows. Change equal tails together
        # and keep the cheapest configuration seen for each layer. A layer
        # can keep an earlier cutoff when another needs a looser one.
        current = [layer.copy() for layer in layers]
        active = indices.copy()
        events = sorted((value, i, j) for i, row in enumerate(tails)
                        for j, value in enumerate(row) if 0 < value <= limit)
        for _, changes in groupby(events, key=lambda item: item[0]):
            touched = set()
            for _, i, j in changes:
                if j < active[i]:
                    layer, e = divmod(i, EXPERTS)
                    current[layer][e] = placement(i, j)
                    active[i] = j
                    touched.add(layer)
            for layer in touched:
                size = _layout_bytes(current[layer], percent)
                if size < prices[layer]:
                    span = slice(layer * EXPERTS, (layer + 1) * EXPERTS)
                    indices[span] = active[span]
                    layers[layer] = current[layer].copy()
                    prices[layer] = size
            if sum(prices) <= budget:
                break

        def widen(i, j):
            layer, e = divmod(i, EXPERTS)
            trial = layers[layer].copy()
            trial[e] = placement(i, j)
            size = _layout_bytes(trial, percent)
            if size < prices[layer] or sum(prices) - prices[layer] + size <= budget:
                layers[layer], prices[layer], indices[i] = trial, size, j

        # One expert can set a large scale-table stride for the whole
        # layer. A wider cut can shrink that stride, even at the same cap.
        if sum(prices) > budget:
            for i in range(len(indices)):
                if tails[i][indices[i]] == 0:
                    continue
                for j in range(indices[i] + 1, len(tails[i])):
                    widen(i, j)
                    if tails[i][j] == 0 or sum(prices) <= budget:
                        break
                if sum(prices) <= budget:
                    break
            if sum(prices) > budget:
                raise ValueError(f"no TP2 layout found within the routed budget at energy cap {limit:g}")

        # Give a spare tile to the largest remaining tails first, as in v1.
        for i in sorted(range(len(indices)), key=lambda i: -tails[i][indices[i]]):
            if tails[i][indices[i]] == 0:
                break
            widen(i, indices[i] + 1)
    worst = max(row[j] for row, j in zip(tails, indices, strict=True))
    return (torch.tensor(indices) + 1) * 256, worst, torch.tensor(prices)


def _curve_terms(bank: tuple[Tensor, ...], alignment: int, layouts=None) -> tuple[Tensor, Tensor]:
    scores = energy_v2(bank)
    order = scores.argsort(dim=-1, descending=True, stable=True)
    if layouts is not None:
        layouts.append(_layout_terms(bank, order))
    n = bank[0].shape[-2]
    kept = torch.arange(alignment, n + 1, alignment, device=scores.device)
    tail = scores.gather(-1, order).flip(-1).double().cumsum(-1)
    total_e = tail[..., -1:].clamp_min(1e-300)
    loss = torch.nn.functional.pad(tail, (1, 0))[..., n - kept] / total_e
    return loss, _variable_bytes(bank[1], bank[3], kept, order)


def curve_v2(bank: tuple[Tensor, ...], *, alignment: int = 256) -> tuple[Tensor, Tensor]:
    """Energy loss and an upper bound for each uniform TP2 width in this batch."""
    loss, variable = _curve_terms(bank, alignment)
    n, k = bank[0].shape[-2], bank[2].shape[-2]
    kept = torch.arange(alignment, n + 1, alignment, device=loss.device)
    minimum = _width_floor(loss, alignment).amin().minimum(kept)
    return loss, variable + _padding_bytes(minimum, n, k)


def _layer_prices(loss: Tensor, variable: Tensor, limit: float, percent: int) -> Tensor:
    """Reprice for mixed widths. Both ranks pad every expert to a layer maximum."""
    feasible = ((loss > limit).sum(-1, keepdim=True) + 1) * 256
    minimum = feasible.minimum(_width_floor(loss)).view(-1, EXPERTS).amin(-1, keepdim=True)
    padding = _padding_bytes(minimum, WIDTH, LATENT, percent).repeat_interleave(EXPERTS, dim=0)
    return variable + padding


def plan_widths(loss: Tensor, sizes: Tensor, max_energy_loss: float, routed_gib: float | None):
    """Respect the caller's cap even when the byte budget is tight."""
    if not 0 <= max_energy_loss <= 1:
        raise ValueError("max_energy_loss must be in [0, 1]")
    if routed_gib is not None:
        if not math.isfinite(routed_gib) or routed_gib <= 0:
            raise ValueError("invalid routed budget")
        return allocate(loss, sizes, int(routed_gib * GIB), max_loss=max_energy_loss)
    idx = sizes.masked_fill(loss > max_energy_loss, torch.iinfo(torch.int64).max).argmin(-1)
    return (idx + 1) * 256, float(loss.gather(1, idx[:, None]).max())


def check_routed_bytes(written: int, budget: int | None) -> None:
    if budget is not None and written > budget:
        raise ValueError(f"routed payload {written} exceeds budget {budget}")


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
        boundary = _split_width(n, total, assigned, percent)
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


def _unpack_rank(piece: dict[str, Tensor], count: int, latent: int):
    offsets = piece["offsets"]
    width = len(piece["up"])
    if (len(offsets) != count + 1 or offsets[0] != 0 or offsets[-1] != width
            or (offsets.diff() <= 0).any() or (offsets % 128).any()
            or piece["groups"].shape != (width,)
            or piece["down"].shape != (width // 128, latent, 64)):
        raise ValueError("invalid expert offsets or tensors")

    def scales(name, shape, group):
        encoded = {"packed": piece[name]}
        for key in ("overflow_rows", "overflow_high"):
            if f"{name}_{key}" in piece:
                encoded[key] = piece[f"{name}_{key}"]
        return decode_scales_v2(encoded, shape, group)

    su = scales("up_scale", (width, latent // 32), 48)
    sd = scales("down_scale", (count, piece["down_scale"].shape[1], latent), 128)
    for i in range(count):
        a, b = offsets[i:i + 2].tolist()
        down = piece["down"][a // 128:b // 128].transpose(0, 1).flatten(1)
        yield piece["up"][a:b], su[a:b], down, sd[i].mT, piece["groups"][a:b]


_TP2_L2_LIMIT = 0.002  # Retained-weight parity limit used by the v1 converter.


def verify_partitions(banks, pieces, x: Tensor, originals=None, *, max_energy_loss=0.0) -> tuple[float, float]:
    """Compare every retained code, scale and map, then the FP32 sum against the unsplit source."""
    from .flash_resident import trim

    if len(pieces) != 2:
        raise ValueError("expected two expert partitions")
    ranks = [_unpack_rank(piece, len(banks), x.shape[-1]) for piece in pieces]
    worst = worst_original = 0.0
    for i, (bank, left, right) in enumerate(zip(banks, *ranks, strict=True)):
        up, su, down, sd, groups = trim(bank)
        halves = (left, right)
        if len(left[0]) + len(right[0]) != len(up):
            raise ValueError(f"expert {i}: changed width")
        a = 0
        for rank, (u, us, d, ds, local) in enumerate(halves):
            b = a + len(u)
            source_ids, inverse = torch.unique_consecutive(groups[a:b], return_inverse=True)
            n = len(source_ids)
            if (not torch.equal(u, up[a:b]) or not torch.equal(us, su[a:b])
                    or not torch.equal(d, down[:, a // 2:b // 2])
                    or not torch.equal(local, inverse.byte())
                    or not torch.equal(ds[:, :n], sd.index_select(1, source_ids.long()))
                    or (ds[:, n:] != 127).any()):
                raise ValueError(f"expert {i} rank {rank}: retained channel or scale changed")
            a = b

        def forward(part):
            return project(x, tuple(t.to(x.device) for t in part))

        ref = forward(bank)
        y = forward(left) + forward(right)
        error = float((ref - y).norm() / ref.norm().clamp_min(1e-30))
        if not error <= _TP2_L2_LIMIT:
            raise ValueError(f"expert {i}: TP2 relative L2 error {error}")
        worst = max(worst, error)
        original, loss = (originals or {}).get(i, (ref, 0.0))
        full_error = float((original - y).norm() / original.norm().clamp_min(1e-30))
        # The energy proxy is not a bound on the output. Gate the actual
        # relative norm against the corresponding RMS budget plus TP2 error.
        limit = _TP2_L2_LIMIT + (math.sqrt(max_energy_loss) if loss > 0 else 0)
        if not full_error <= limit:
            raise ValueError(f"expert {i}: source relative L2 error {full_error}")
        worst_original = max(worst_original, full_error)
    return worst, worst_original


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


def _read_curve(path: Path, identity: dict) -> tuple[dict[str, Tensor], str]:
    """Verify an imported profile before it can influence any width decision."""
    record = path.with_suffix(".json")
    if not path.is_file() or not record.is_file():
        raise ValueError(f"missing curve or sidecar: {path}")
    info = json.loads(record.read_text())
    for key in ("revision", "source_sha256", "codec"):
        if info.get("identity", {}).get(key) != identity[key]:
            raise ValueError(f"curve {key} mismatch: {path}")
    pins = FileIdentities()
    pins.pin(path)
    if info.get("file_bytes") != path.stat().st_size or not info.get("sha256"):
        raise ValueError(f"invalid curve size or SHA-256: {path}")
    verify_file(path, info)
    profile = load_file(path)
    pins.check_unchanged()
    loss, size = profile.get("loss"), profile.get("size")
    if (loss is None or size is None or loss.shape != (EXPERTS, WIDTH // 256)
            or not loss.is_floating_point() or not torch.isfinite(loss).all()
            or (loss < 0).any() or (loss > 1).any() or (loss[:, -1] != 0).any()
            or (loss.diff(dim=-1) > 0).any() or size.shape != loss.shape
            or size.dtype != torch.int64 or (size <= 0).any()):
        raise ValueError(f"invalid rate curve: {path}")
    return profile, info["sha256"]


def _import_prices(source: Source, layer: int) -> Tensor:
    """Older curves priced v1 scales. Only reread the scale tensors, never the codes."""
    kept = torch.arange(256, WIDTH + 1, 256)
    def scales(first, part):
        return torch.stack([source.get(f"layers.{layer}.experts.{e}.{part}")
                            for e in range(first, min(EXPERTS, first + 8))])

    rows = []
    for first in range(0, EXPERTS, 8):
        rows.append(_variable_bytes(scales(first, PARTS[1]), scales(first, PARTS[3]), kept))
    return torch.cat(rows)


def _scan_v2(source: Source, directory: Path, identity: dict, *, reuse: bool, layouts=None):
    """Compute or import verified loss profiles and the variable portion of the TP2 cost."""
    losses, costs, digests = [], [], {}
    for layer in source.layers:
        path = directory / _layer_name(layer)
        fresh = not reuse and not _resume(path, identity)
        profile = {}
        if not fresh:
            profile, digests[str(layer)] = _read_curve(path, identity)
        # An older curve has no placement information. Reconstruct it only
        # if a budget requires a real rank cut. Leave imported files intact.
        need_layout = layouts is not None and (fresh or "channel_tiles" not in profile)
        if fresh or need_layout:
            rows = []
            parts = [] if need_layout else None
            for first in range(0, EXPERTS, 8):
                check_memory(f"scan_v2 {layer}:{first}", report=first == 0)
                batch = [source.bank(layer, e) for e in range(first, min(EXPERTS, first + 8))]
                banks = tuple(torch.stack(part) for part in zip(*batch, strict=True))
                rows.append(tuple(t.cpu() for t in _curve_terms(banks, 256, parts)))
                del banks, batch
            loss, variable = [torch.cat(t) for t in zip(*rows, strict=True)]
            if fresh:
                kept = torch.arange(256, WIDTH + 1, 256)
                size = variable + _padding_bytes(_width_floor(loss).amin().minimum(kept), WIDTH, LATENT)
                profile = {"loss": loss, "size": size, "variable_bytes": variable}
            if need_layout:
                profile["channel_tiles"], profile["group_high"] = (
                    torch.cat(column) for column in zip(*parts, strict=True)
                )
                profile["variable_bytes"] = variable
            if fresh:
                _commit(path, profile, identity)
                profile, digests[str(layer)] = _read_curve(path, identity)
        if layouts is not None:
            tiles, high = profile.get("channel_tiles"), profile.get("group_high")
            if (tiles is None or high is None or tiles.dtype != torch.uint8 or high.dtype != torch.uint8
                    or tiles.shape != (EXPERTS, WIDTH) or high.shape != (EXPERTS, WIDTH // 32)
                    or (tiles >= 128).any() or (tiles & 31).max() >= WIDTH // 256 or high.max() > LATENT // 128):
                raise ValueError(f"invalid TP2 layout: {path}")
            layouts.append((tiles, high))
        variable = profile.get("variable_bytes")
        if variable is None:
            variable = _import_prices(source, layer)
        if (variable.shape != profile["loss"].shape or variable.dtype != torch.int64
                or (variable <= 0).any()):
            raise ValueError(f"invalid curve byte counts: {path}")
        losses.append(profile["loss"])
        costs.append(variable)
        print("profiled_v2", layer, "experts", len(losses) * EXPERTS, flush=True)
    return torch.cat(losses), torch.cat(costs), digests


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
    if existing_curves is not None and not existing_curves.is_dir():
        raise ValueError(f"expected an existing curves directory: {existing_curves}")
    if not 50 <= percent <= 56:
        raise ValueError("rank-zero share must be 50 to 56 percent")
    if not 0 <= max_energy_loss <= 1:
        raise ValueError("max_energy_loss must be in [0, 1]")
    if routed_gib is not None and (not math.isfinite(routed_gib) or routed_gib <= 0):
        raise ValueError("invalid routed budget")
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
        base_id = {
            "format": FORMAT_V2, "revision": REVISION, "source_sha256": sha(SOURCE),
            "policy": policy.to_dict(), "codec": sha(Path(__file__).with_name("flash.py")),
            "converter": sha(Path(__file__)),
        }

        budget = None if routed_gib is None else int(routed_gib * GIB)
        options = {
            "model": MODEL, "percent": percent, "max_energy_loss": max_energy_loss,
            "routed_budget_bytes": budget,
        }
        manifest = out / "myron-flash-v2.json"
        previous = _completed(manifest, **base_id, **options)

        # Price layer padding at each cap. Legacy v1 sizes cannot price a v2 layout.
        layouts = [] if budget is not None else None
        loss, variable, digests = _scan_v2(
            source, existing_curves or out / "curves", base_id, reuse=existing_curves is not None,
            layouts=layouts,
        )
        if previous is not None and previous["curves_sha256"] != digests:
            raise ValueError("different curves from finished manifest")
        frontier = {}
        for tol in (0.0, 1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3):
            costs = _layer_prices(loss, variable, tol, percent)
            req = costs.masked_fill(loss > tol, torch.iinfo(torch.int64).max).min(-1).values.sum()
            frontier[str(tol)] = int(req)
        if budget is None:
            sizes = _layer_prices(loss, variable, max_energy_loss, percent)
            chosen, actual_eps = plan_widths(loss, sizes, max_energy_loss, None)
            prices = sizes.gather(1, chosen[:, None] // 256 - 1).view(-1, EXPERTS).sum(1)
        else:
            chosen, actual_eps, prices = _budget_plan(loss, layouts, max_energy_loss, budget, percent)
        plan = dict(zip(map(str, source.layers), chosen.view(-1, EXPERTS).tolist(), strict=True))
        plan_path = out / "widths.json"
        if plan_path.exists():
            if json.loads(plan_path.read_text()) != plan:
                raise ValueError("different plan: use a fresh output directory")
        else:
            _write(plan_path, plan)
        # An interrupted layer must have passed the same full-source L2 gate,
        # even if changing its energy cap would select identical widths.
        layer_id = dict(**base_id, widths_sha256=sha(plan_path), percent=percent,
                        max_energy_loss=max_energy_loss)
        if previous is not None and previous["widths_sha256"] != layer_id["widths_sha256"]:
            raise ValueError("different widths from finished manifest")
        _write(out / "frontier.json", frontier)
        files = _pack_dense_v2(source, out, base_id, policy, flare_direct=True)

        # Stream each layer into the two resident banks.
        ranks = [0, 0]
        layout = {"format": FORMAT_V2, "manifest": "", "policy": policy.to_dict(), "widths": {}, "partitions": {}}
        weight_map: dict[str, str] = {}
        total_bytes = 0

        for layer, upper_bound in zip(source.layers, prices.tolist(), strict=True):
            name = _layer_name(layer)
            path = out / name
            info = _resume(path, layer_id)
            if info is None:
                check_memory(f"pack_v2 {layer}", report=True)
                rng = torch.Generator(device="cuda").manual_seed(2026 + layer)
                x_test = torch.randn((32, LATENT), device="cuda", generator=rng)
                layer_widths = plan[str(layer)]
                banks_cpu = []
                originals = {}
                for e_idx, w_target in enumerate(layer_widths):
                    bank_gpu = source.bank(layer, e_idx)
                    if w_target < WIDTH:
                        scores = energy_v2(bank_gpu)
                        ids = select(scores, w_target)
                        tail = scores.clone()
                        tail[ids] = 0
                        dropped = float(tail.sum() / scores.sum())
                        if not dropped <= max_energy_loss:
                            raise ValueError(f"layer {layer} expert {e_idx}: energy loss {dropped} above cap")
                        originals[e_idx] = (project(x_test, bank_gpu), dropped)
                        cand = compact(bank_gpu, ids)
                        if (not torch.equal(decode(*cand[:2]), decode(*bank_gpu[:2])[ids])
                                or not torch.equal(decode(*cand[2:]), decode(*bank_gpu[2:])[:, ids])):
                            raise ValueError(f"layer {layer} expert {e_idx}: compacted channel changed")
                    else:
                        cand = bank_gpu
                    banks_cpu.append(tuple(t.cpu() for t in cand))
                    del bank_gpu, cand
                torch.cuda.empty_cache()
                tp2_banks = partition_v2(banks_cpu, percent=percent)
                max_err, source_err = verify_partitions(
                    banks_cpu, tp2_banks, x_test, originals, max_energy_loss=max_energy_loss,
                )
                measured_loss = max((d for _, d in originals.values()), default=0.0)
                del banks_cpu, originals
                tensors = {f"layers.{layer}.compact.{r}.{k}": v for r, b in enumerate(tp2_banks) for k, v in b.items()}
                parts_desc = [
                    {
                        "widths": b["offsets"].diff().tolist(),
                        "groups": int(b["down_scale"].shape[1]),
                        "up_bytes": int(b["up_scale"].shape[-1]),
                        "down_bytes": int(b["down_scale"].shape[-1]),
                        "up_overflow": len(b["up_scale_overflow_rows"]) if "up_scale_overflow_rows" in b else 0,
                        "down_overflow": len(b["down_scale_overflow_rows"]) if "down_scale_overflow_rows" in b else 0,
                        "payload": sum(v.nbytes for v in b.values()),
                    }
                    for b in tp2_banks
                ]
                payload = sum(part["payload"] for part in parts_desc)
                check_routed_bytes(total_bytes + payload, budget)
                if payload > upper_bound or (budget is not None and payload != upper_bound):
                    raise ValueError(f"layer {layer} differs from its TP2 ledger")
                info = _commit(path, tensors, layer_id, partitions=parts_desc,
                               max_tp2_relative_l2=max_err, max_source_relative_l2=source_err,
                               worst_energy_fraction=measured_loss, verified_experts=len(layer_widths))
                del tp2_banks, tensors
            files[name] = info
            parts = info["partitions"]
            written = info["payload_bytes"]
            if (written != sum(p["payload"] for p in parts) or written > upper_bound
                    or (budget is not None and written != upper_bound)):
                raise ValueError(f"layer {layer} exceeds or differs from its TP2 ledger")
            check_routed_bytes(total_bytes + written, budget)
            for r_i, p_d in enumerate(parts):
                ranks[r_i] += p_d["payload"]
            layout["partitions"][str(layer)] = parts
            layout["widths"][str(layer)] = [a + b for a, b in zip(*(p["widths"] for p in parts), strict=True)]
            with safe_open(path, framework="pt") as sh:
                names = sh.keys()
                for k in names:
                    weight_map[k] = name
            total_bytes += info["payload_bytes"]
            print(f"[v2] layer {layer:02d} packed: rank0={ranks[0]/GIB:.2f} GiB rank1={ranks[1]/GIB:.2f} GiB", flush=True)

        measured_loss = max(files[_layer_name(i)]["worst_energy_fraction"] for i in source.layers)
        if measured_loss > max_energy_loss:
            raise ValueError(f"resumed expert energy loss {measured_loss} above cap")

        # Register dense, mtp, vision keys into weight_map
        for shard_name in ("dense.safetensors", "mtp.safetensors", "vision.safetensors"):
            with safe_open(out / shard_name, framework="pt") as sh:
                names = sh.keys()
                for k in names:
                    if k in weight_map:
                        raise ValueError(f"duplicate tensor key: {k}")
                    weight_map[k] = shard_name
            total_bytes += files[shard_name]["payload_bytes"]

        # Copy static metadata files
        for static_name in ("tekken.json", "LICENSE.md"):
            files[static_name] = _copy_metadata(source_path / static_name, out / static_name)

        params = json.loads((source_path / "params.json").read_text())
        # Record per-module MXFP8 metadata so Flare/Myron readers auto-detect exact dense dtypes
        params["myron_v2"] = {
            "format": FORMAT_V2,
            "policy": policy.to_dict(),
            "worst_energy_fraction": measured_loss,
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
            routed_budget_bytes=budget,
            routed_upper_bound_bytes=int(prices.sum()),
            curves_sha256=digests,
            retained_l2_limit=_TP2_L2_LIMIT,
            lossy_source_l2_limit=_TP2_L2_LIMIT + math.sqrt(max_energy_loss),
            max_tp2_relative_l2=max(files[_layer_name(i)]["max_tp2_relative_l2"] for i in source.layers),
            max_source_relative_l2=max(files[_layer_name(i)]["max_source_relative_l2"] for i in source.layers),
            files=files,
            planned_energy_fraction=actual_eps,
            worst_energy_fraction=measured_loss,
            routed_rank_bytes=ranks,
            total_payload_bytes=total_bytes,
            elapsed_seconds=time.monotonic() - start,
        )
        source.pins.check_unchanged()
        report = _publish_manifest(manifest, report, previous)
        layout["manifest"] = sha(manifest)
        _write(out / "params.json", params)
        _write(out / "config.json", {"architectures": ["Mistral5ForConditionalGeneration"]})
        _write(out / "consolidated.safetensors.index.json", {"metadata": {"total_size": total_bytes}, "weight_map": weight_map})

        # Write canonical SHA256SUMS for every deliverable file
        outputs = FileIdentities()
        expected = {name: record["sha256"] for name, record in files.items()}
        expected[manifest.name] = layout["manifest"]
        expected[plan_path.name] = layer_id["widths_sha256"]
        sha_lines = []
        for p in sorted(out.iterdir()):
            if p.is_file() and p.name not in (".lock", "SHA256SUMS") and not p.name.endswith(".partial"):
                outputs.pin(p)
                digest = sha(p)
                if expected.pop(p.name, digest) != digest:
                    raise ValueError(f"SHA-256 differs from manifest: {p.name}")
                sha_lines.append(f"{digest}  {p.name}")
        if expected:
            raise ValueError(f"missing files from manifest: {sorted(expected)}")
        outputs.check_unchanged()
        source.pins.check_unchanged()
        tmp = out / "SHA256SUMS.partial"
        tmp.write_text("\n".join(sha_lines) + "\n")
        tmp.replace(out / "SHA256SUMS")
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
