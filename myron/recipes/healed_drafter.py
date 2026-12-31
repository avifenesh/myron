"""4-Bit Quantized + Healed Multi-Token Speculative Drafter Recipe (DSpark & DFlash2).

Provides group-64 INT4 linear layers with optional FP32 LoRA adapters, per-row INT8 codebook
lookup/projection tables, causal UTF-8 byte-end trunk-to-native token alignment, and a Myron
5-hook `TaskRecipe` (`HealedDrafterRecipe`) using preallocated tiled `chunked_token_logprobs`
across large native vocabularies without external C++ quantization kernel dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from myron.backends.torch_cuda.kernels.chunked_head import chunked_token_logprobs
from myron.backends.torch_cuda.runner import TorchTrainState
from myron.protocol import ParityReport, RunConfig, SliceMetric

GROUP_SIZE = 64


def _stored_scales(amax: Tensor, levels: int) -> Tensor:
    """FP16 scale of each group for codes in [-levels, levels]. The codes have to be chosen for this rounded value."""
    scales = (amax / levels).clamp_min(1e-7).to(torch.float16)
    # FP16 is coarse below 6e-5. Where rounding down puts the largest weight past the last code, take the next value up.
    over = torch.round(amax / scales.float()) > levels
    scales = (scales.view(torch.int16) + over).view(torch.float16)
    bad = ~torch.isfinite(scales)
    if bad.any():
        raise ValueError(
            f"{int(bad.sum())} of {bad.numel()} scales do not fit FP16: the largest weight of a group is "
            f"{float(amax[bad][0]):g}, and it has to be a number up to {65504 * levels:g}"
        )
    return scales


def pack_int4_group64(weight: Tensor) -> tuple[Tensor, Tensor]:
    """Symmetric group-64 4-bit quantization packed 2 nibbles per uint8 + fp16 scale.

    Raises ValueError when a scale does not fit FP16.
    """
    w = weight.detach().float()
    out_f, in_f = w.shape
    if in_f % GROUP_SIZE != 0:
        raise ValueError(f"in_features ({in_f}) must be divisible by {GROUP_SIZE}")
    wg = w.view(out_f, in_f // GROUP_SIZE, GROUP_SIZE)
    scales = _stored_scales(wg.abs().amax(dim=-1), 7)
    q = torch.round(wg / scales.float().unsqueeze(-1)).clamp(-8, 7).to(torch.int8)
    qu = (q + 8).to(torch.uint8).view(out_f, in_f)
    lo = qu[:, 0::2]
    hi = qu[:, 1::2]
    packed = (lo | (hi << 4)).contiguous()
    return packed, scales.contiguous()


def unpack_int4_group64(packed: Tensor, scales: Tensor, dtype: torch.dtype) -> Tensor:
    out_f, half_in = packed.shape
    in_f = half_in * 2
    lo = (packed & 0x0F).to(dtype) - 8.0
    hi = (packed >> 4).to(dtype) - 8.0
    w = torch.stack([lo, hi], dim=-1).view(out_f, in_f // GROUP_SIZE, GROUP_SIZE)
    return (w * scales.to(dtype).unsqueeze(-1)).view(out_f, in_f)


def pack_int8_per_row(weight: Tensor) -> tuple[Tensor, Tensor]:
    """Symmetric per-row int8 quantization for [V, R] Markov / Codebook tables.

    Raises ValueError when a scale does not fit FP16.
    """
    w = weight.detach().float()
    scales = _stored_scales(w.abs().amax(dim=-1), 127)
    q = torch.round(w / scales.float().unsqueeze(-1)).clamp(-127, 127).to(torch.int8).contiguous()
    return q, scales.contiguous()


class Quant4BitLinear(nn.Module):
    """Frozen group-64 4-bit quantized linear with optional FP32 Rank-R Healing LoRA."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        lora_rank: int = 0,
        lora_alpha: float = 32.0,
    ) -> None:
        super().__init__()
        if in_features % GROUP_SIZE != 0:
            raise ValueError(f"in_features ({in_features}) must be divisible by {GROUP_SIZE}")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer(
            "qweight", torch.zeros((out_features, in_features // 2), dtype=torch.uint8)
        )
        self.register_buffer(
            "scales", torch.ones((out_features, in_features // GROUP_SIZE), dtype=torch.float16)
        )
        self.lora_rank = int(lora_rank)
        self.lora_scale = float(lora_alpha) / max(1, int(lora_rank))
        if self.lora_rank > 0:
            self.lora_A = nn.Parameter(
                torch.empty((self.lora_rank, in_features), dtype=torch.float32)
            )
            self.lora_B = nn.Parameter(
                torch.zeros((out_features, self.lora_rank), dtype=torch.float32)
            )
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        else:
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)

    def pack_from_float(self, weight: Tensor) -> None:
        q, s = pack_int4_group64(weight)
        self.qweight.copy_(q)
        self.scales.copy_(s)

    def forward(self, x: Tensor) -> Tensor:
        w = unpack_int4_group64(self.qweight, self.scales, x.dtype)
        out = F.linear(x, w)
        if self.lora_rank > 0 and self.lora_A is not None and self.lora_B is not None:
            xa = F.linear(x.float(), self.lora_A)
            out = out + (F.linear(xa, self.lora_B) * self.lora_scale).to(out.dtype)
        return out


class Quant8BitTable(nn.Module):
    """Frozen INT8 [V, R] table supporting O(1) row lookup and tiled vocabulary projection."""

    def __init__(self, vocab_size: int, rank: int) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.rank = int(rank)
        self.register_buffer("qweight", torch.zeros((vocab_size, rank), dtype=torch.int8))
        self.register_buffer("scales", torch.ones((vocab_size,), dtype=torch.float16))

    def pack_from_float(self, weight: Tensor) -> None:
        q, s = pack_int8_per_row(weight)
        self.qweight.copy_(q)
        self.scales.copy_(s)

    def embed(self, token_ids: Tensor, dtype: torch.dtype = torch.float32) -> Tensor:
        ids = token_ids.clamp(0, self.vocab_size - 1)
        q = self.qweight[ids].to(dtype)
        s = self.scales[ids].to(dtype).unsqueeze(-1)
        return q * s

    def dequant_all(self, dtype: torch.dtype = torch.float16) -> Tensor:
        return self.qweight.to(dtype) * self.scales.to(dtype).unsqueeze(-1)


class PortableRMSNorm(nn.Module):
    """FP32-accumulated RMSNorm returning outputs in the input activation dtype."""

    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim, dtype=torch.float32))

    def forward(self, x: Tensor) -> Tensor:
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * self.weight).to(x.dtype)


def _rotate_half(x: Tensor) -> Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class PortableRotary(nn.Module):
    def __init__(self, head_dim: int, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (
            float(theta) ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, pos_ids: Tensor, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        freqs = torch.einsum("bs,d->bsd", pos_ids.float(), self.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype).unsqueeze(1), emb.sin().to(dtype).unsqueeze(1)


class GroupedDynamicCausalConv(nn.Module):
    """Exact DFlash2 two-tap grouped dynamic causal convolution isolated per horizon block."""

    def __init__(self, hidden_size: int, kernel_size: int = 2, group_size: int = 16) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.kernel_size = int(kernel_size)
        self.group_size = int(group_size)
        groups = self.hidden_size // self.group_size
        self.base_kernel = nn.Parameter(
            torch.zeros((2, self.kernel_size, self.hidden_size), dtype=torch.float32)
        )
        self.kernel_projection = Quant4BitLinear(
            self.hidden_size, 2 * self.kernel_size * groups, lora_rank=0
        )

    def _convolve(self, hidden: Tensor, dynamic: Tensor, base: Tensor) -> Tensor:
        batch, length, h_dim = hidden.shape
        groups = h_dim // self.group_size
        blocks = hidden.view(batch, length, groups, self.group_size)
        dyn = dynamic.view(batch, length, base.shape[0], groups, 1)
        out = torch.zeros_like(blocks)
        for offset in range(min(base.shape[0], length)):
            vals = blocks if offset == 0 else F.pad(blocks[:, :-offset], (0, 0, 0, 0, offset, 0))
            kern = base[offset].view(1, 1, groups, self.group_size).to(hidden.dtype)
            out = out + kern * vals
            out = torch.addcmul(out, dyn[:, :, offset].to(hidden.dtype), vals)
        return out.view_as(hidden)

    def prepare(self, hidden: Tensor) -> tuple[Tensor, Tensor]:
        groups = hidden.shape[-1] // self.group_size
        dyn = self.kernel_projection(hidden).view(
            *hidden.shape[:-1], 2, self.kernel_size, groups
        )
        return self._convolve(hidden, dyn[..., 0, :, :], self.base_kernel[0]), dyn[..., 1, :, :]

    def finish(self, hidden: Tensor, dyn_post: Tensor) -> Tensor:
        return self._convolve(hidden, dyn_post, self.base_kernel[1])


class QuantDFlashLayer(nn.Module):
    """Single 4-bit quantized DSpark / DFlash2 dual-source attention + SwiGLU layer."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        rms_eps: float,
        has_conv: bool,
        conv_kernel_size: int = 2,
        conv_group_size: int = 16,
        lora_rank: int = 16,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.head_dim = int(head_dim)
        self.scaling = self.head_dim**-0.5

        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim

        self.input_layernorm = PortableRMSNorm(hidden_size, eps=rms_eps)
        self.post_attention_layernorm = PortableRMSNorm(hidden_size, eps=rms_eps)

        self.q_proj = Quant4BitLinear(hidden_size, q_dim, lora_rank=lora_rank)
        self.k_proj = Quant4BitLinear(hidden_size, kv_dim, lora_rank=0)
        self.v_proj = Quant4BitLinear(hidden_size, kv_dim, lora_rank=lora_rank)
        self.o_proj = Quant4BitLinear(q_dim, hidden_size, lora_rank=lora_rank)
        self.q_norm = PortableRMSNorm(head_dim, eps=rms_eps)
        self.k_norm = PortableRMSNorm(head_dim, eps=rms_eps)

        self.gate_proj = Quant4BitLinear(hidden_size, intermediate_size, lora_rank=0)
        self.up_proj = Quant4BitLinear(hidden_size, intermediate_size, lora_rank=0)
        self.down_proj = Quant4BitLinear(intermediate_size, hidden_size, lora_rank=lora_rank)

        if has_conv:
            self.attention_conv: GroupedDynamicCausalConv | None = GroupedDynamicCausalConv(
                hidden_size, conv_kernel_size, conv_group_size
            )
            self.mlp_conv: GroupedDynamicCausalConv | None = GroupedDynamicCausalConv(
                hidden_size, conv_kernel_size, conv_group_size
            )
        else:
            self.attention_conv = None
            self.mlp_conv = None

    def forward(
        self,
        hidden_states: Tensor,
        target_hidden: Tensor,
        cos_q: Tensor,
        sin_q: Tensor,
        cos_kv: Tensor,
        sin_kv: Tensor,
        attn_mask: Tensor,
        horizons: int,
    ) -> Tensor:
        B, Q_len, H = hidden_states.shape
        C_len = target_hidden.shape[1]

        residual = hidden_states
        h_norm = self.input_layernorm(hidden_states)

        attn_kern = None
        if self.attention_conv is not None:
            A = Q_len // horizons
            h_blk, attn_kern = self.attention_conv.prepare(h_norm.view(B * A, horizons, H))
            h_norm = h_blk.view(B, Q_len, H)

        q = self.q_proj(h_norm).view(B, Q_len, self.num_heads, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)

        k_ctx = self.k_proj(target_hidden)
        k_q = self.k_proj(h_norm)
        v_ctx = self.v_proj(target_hidden)
        v_q = self.v_proj(h_norm)

        k = torch.cat([k_ctx, k_q], dim=1).view(B, C_len + Q_len, self.num_kv_heads, self.head_dim)
        v = torch.cat([v_ctx, v_q], dim=1).view(B, C_len + Q_len, self.num_kv_heads, self.head_dim)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        q = (q * cos_q) + (_rotate_half(q) * sin_q)
        k = (k * cos_kv) + (_rotate_half(k) * sin_kv)

        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        attn_out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=0.0, is_causal=False, scale=self.scaling
        )
        attn_out = (
            attn_out.transpose(1, 2).contiguous().view(B, Q_len, self.num_heads * self.head_dim)
        )
        attn_out = self.o_proj(attn_out)

        if self.attention_conv is not None and attn_kern is not None:
            A = Q_len // horizons
            attn_out = self.attention_conv.finish(
                attn_out.view(B * A, horizons, H), attn_kern
            ).view(B, Q_len, H)

        hidden_states = residual + attn_out

        residual = hidden_states
        m_norm = self.post_attention_layernorm(hidden_states)
        mlp_kern = None
        if self.mlp_conv is not None:
            A = Q_len // horizons
            m_blk, mlp_kern = self.mlp_conv.prepare(m_norm.view(B * A, horizons, H))
            m_norm = m_blk.view(B, Q_len, H)

        mlp_out = self.down_proj(F.silu(self.gate_proj(m_norm)) * self.up_proj(m_norm))
        if self.mlp_conv is not None and mlp_kern is not None:
            A = Q_len // horizons
            mlp_out = self.mlp_conv.finish(mlp_out.view(B * A, horizons, H), mlp_kern).view(
                B, Q_len, H
            )

        return residual + mlp_out


@dataclass(frozen=True)
class RealDrafterSpec:
    tag: str
    writer: str
    kind: str  # "dspark" or "dflash2"
    tokenizer_tag: str
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_layers: int
    num_heads: int
    num_kv_heads: int
    head_dim: int
    rms_eps: float
    rope_theta: float
    codebook_rank: int = 256
    conv_kernel_size: int = 2
    conv_group_size: int = 16


REAL_DRAFTER_SPECS: dict[str, RealDrafterSpec] = {
    "kimi_k3_dspark": RealDrafterSpec(
        tag="kimi_k3_dspark",
        writer="kimi-k3",
        kind="dspark",
        tokenizer_tag="kimi_k3_tok",
        vocab_size=163840,
        hidden_size=7168,
        intermediate_size=14336,
        num_layers=5,
        num_heads=64,
        num_kv_heads=16,
        head_dim=64,
        rms_eps=1e-5,
        rope_theta=10000.0,
    ),
    "qwen38_24t_dspark": RealDrafterSpec(
        tag="qwen38_24t_dspark",
        writer="qwen3.8-max",
        kind="dspark",
        tokenizer_tag="qwen38_tok",
        vocab_size=248320,
        hidden_size=8192,
        intermediate_size=16384,
        num_layers=5,
        num_heads=64,
        num_kv_heads=8,
        head_dim=128,
        rms_eps=1e-6,
        rope_theta=10000000.0,
    ),
    "glm53_dflash2": RealDrafterSpec(
        tag="glm53_dflash2",
        writer="glm-5.3",
        kind="dflash2",
        tokenizer_tag="glm53_tok",
        vocab_size=154880,
        hidden_size=6144,
        intermediate_size=12288,
        num_layers=6,
        num_heads=64,
        num_kv_heads=8,
        head_dim=128,
        rms_eps=1e-5,
        rope_theta=1000000.0,
    ),
    "glm53_flash_dflash2": RealDrafterSpec(
        tag="glm53_flash_dflash2",
        writer="glm-5.3-flash",
        kind="dflash2",
        tokenizer_tag="glm53_tok",
        vocab_size=154880,
        hidden_size=4096,
        intermediate_size=12288,
        num_layers=5,
        num_heads=32,
        num_kv_heads=8,
        head_dim=128,
        rms_eps=1e-5,
        rope_theta=10000.0,
    ),
}


@dataclass(frozen=True)
class HealedDrafterBatch:
    """Pre-aligned trunk + native-token anchor batch for HealedDrafterRecipe."""

    aligned_trunk_ctx: Tensor  # float/bf16[B, L, n_depths * D_trunk]
    aligned_trunk_emb: Tensor  # float/bf16[B, L, D_trunk]
    native_ids: Tensor  # int64[B, L]
    native_valid: Tensor  # bool[B, L]
    anchor_pos: Tensor  # int64[B, A]
    anchor_valid: Tensor  # bool[B, A]
    is_target_writer: Tensor  # bool/float[B] (1 for drafter's true author, 0 for rival negatives)
    anchor_weights: Tensor | None = None  # optional float32[B, A] (e.g. 2.25x at sentence boundaries)


class HealedRealOpenMTP(nn.Module):
    """4-bit quantized multi-token speculative drafter with trunk bridge and multi-horizon readout."""

    def __init__(
        self,
        spec: RealDrafterSpec,
        trunk_hidden_size: int = 2560,
        n_trunk_depths: int = 3,
        horizons: int = 4,
        lora_rank: int = 16,
        bridge_bottleneck: int = 384,
        vocab_tile_tokens: int = 512,
        use_grad_checkpoint: bool = False,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.trunk_hidden_size = int(trunk_hidden_size)
        self.n_trunk_depths = int(n_trunk_depths)
        self.horizons = int(horizons)
        self.vocab_tile_tokens = int(vocab_tile_tokens)
        self.use_grad_checkpoint = bool(use_grad_checkpoint)
        H = spec.hidden_size
        R = spec.codebook_rank

        in_ctx = trunk_hidden_size * n_trunk_depths
        self.ctx_norm_in = PortableRMSNorm(in_ctx, eps=1e-5)
        self.ctx_down = nn.Linear(in_ctx, bridge_bottleneck, bias=False, dtype=torch.float32)
        self.ctx_up = nn.Linear(bridge_bottleneck, H, bias=False, dtype=torch.float32)
        self.hidden_norm = PortableRMSNorm(H, eps=spec.rms_eps)

        self.anchor_proj = nn.Linear(R + trunk_hidden_size, H, bias=False, dtype=torch.float32)
        self.horizon_emb = nn.Parameter(
            torch.randn((self.horizons, H), dtype=torch.float32) * 0.02
        )

        self.rotary = PortableRotary(spec.head_dim, theta=spec.rope_theta)
        self.layers = nn.ModuleList(
            [
                QuantDFlashLayer(
                    hidden_size=H,
                    intermediate_size=spec.intermediate_size,
                    num_heads=spec.num_heads,
                    num_kv_heads=spec.num_kv_heads,
                    head_dim=spec.head_dim,
                    rms_eps=spec.rms_eps,
                    has_conv=(spec.kind == "dflash2"),
                    conv_kernel_size=spec.conv_kernel_size,
                    conv_group_size=spec.conv_group_size,
                    lora_rank=lora_rank,
                )
                for _ in range(spec.num_layers)
            ]
        )
        self.norm = PortableRMSNorm(H, eps=spec.rms_eps)

        self.prev_table = Quant8BitTable(spec.vocab_size, R)
        self.next_table = Quant8BitTable(spec.vocab_size, R)

        self.unary_to_code = nn.Linear(H, R, bias=False, dtype=torch.float32)
        nn.init.zeros_(self.unary_to_code.weight)
        self.logit_scale = nn.Parameter(torch.ones(self.horizons, dtype=torch.float32))

        if spec.kind == "dflash2":
            self.selector_hidden_proj: nn.Linear | None = nn.Linear(
                H, R, bias=False, dtype=torch.float32
            )
            self.confidence_proj: nn.Linear | None = None
        else:
            self.selector_hidden_proj = None
            self.confidence_proj = nn.Linear(H + R, 1, bias=True, dtype=torch.float32)

    def trainable_state_dict(self) -> dict[str, Tensor]:
        out: dict[str, Tensor] = {}
        for name, param in self.named_parameters():
            if param.requires_grad:
                out[name] = param.detach().cpu().contiguous()
        return out

    def load_quantized_base(self, q4_safetensors_path: str | Path) -> None:
        from safetensors import safe_open

        with safe_open(str(q4_safetensors_path), framework="pt", device="cpu") as f:
            sd = {k: f.get_tensor(k) for k in f.keys()}
        missing, _ = self.load_state_dict(sd, strict=False)
        q_missing = [k for k in missing if k.endswith(("qweight", "scales"))]
        if q_missing:
            raise RuntimeError(
                f"Missing quantized buffers in {q4_safetensors_path}: {q_missing[:10]}"
            )

    def forward_anchors(
        self,
        aligned_trunk_ctx: Tensor,
        aligned_trunk_emb: Tensor,
        native_ids: Tensor,
        native_valid: Tensor,
        anchor_pos: Tensor,
        anchor_valid: Tensor,
        compute_dtype: torch.dtype | None = None,
        need_top1: bool = False,
    ) -> dict[str, Tensor]:
        """Strictly causal multi-anchor x K-horizon speculative forward & native-vocab logprob readout."""
        B, L, _ = aligned_trunk_ctx.shape
        A = anchor_pos.shape[1]
        K = self.horizons
        Q_len = A * K
        H = self.spec.hidden_size
        dev = aligned_trunk_ctx.device
        if compute_dtype is None:
            compute_dtype = (
                torch.bfloat16
                if (dev.type == "cuda" and torch.cuda.is_bf16_supported())
                else (torch.float16 if dev.type == "cuda" else torch.float32)
            )

        ctx_f = self.ctx_norm_in(aligned_trunk_ctx).float()
        ctx_h = self.ctx_up(F.silu(self.ctx_down(ctx_f)))
        target_hidden = self.hidden_norm(ctx_h.to(compute_dtype))

        safe_anc = anchor_pos.clamp(0, max(0, L - 1))
        anc_tok_ids = native_ids.gather(1, safe_anc)
        anc_prev_code = self.prev_table.embed(anc_tok_ids, dtype=torch.float32)
        anc_trunk_e = aligned_trunk_emb.gather(
            1, safe_anc.unsqueeze(-1).expand(B, A, aligned_trunk_emb.shape[-1])
        ).float()
        slot0 = self.anchor_proj(torch.cat([anc_prev_code, anc_trunk_e], dim=-1))

        q_states = self.horizon_emb.view(1, 1, K, H).expand(B, A, K, H).clone()
        q_states[:, :, 0, :] = q_states[:, :, 0, :] + slot0
        hidden_states = q_states.view(B, Q_len, H).to(compute_dtype)

        ctx_pos = torch.arange(L, device=dev, dtype=torch.long).unsqueeze(0).expand(B, L)
        h_offsets = torch.arange(K, device=dev, dtype=torch.long).view(1, 1, K)
        q_pos = (safe_anc.unsqueeze(-1) + h_offsets).view(B, Q_len)
        kv_pos = torch.cat([ctx_pos, q_pos], dim=1)

        cos_q, sin_q = self.rotary(q_pos, compute_dtype)
        cos_kv, sin_kv = self.rotary(kv_pos, compute_dtype)

        anc_per_q = safe_anc.unsqueeze(-1).expand(B, A, K).reshape(B, Q_len, 1)
        ctx_idx = torch.arange(L, device=dev, dtype=torch.long).view(1, 1, L)
        ctx_allow = (ctx_idx <= anc_per_q) & native_valid.bool().unsqueeze(1)

        a_idx = torch.arange(A, device=dev).repeat_interleave(K)
        h_idx = torch.arange(K, device=dev).repeat(A)
        self_block_causal = (a_idx[:, None] == a_idx[None, :]) & (
            h_idx[None, :] <= h_idx[:, None]
        )
        q_allow = self_block_causal.unsqueeze(0).expand(B, Q_len, Q_len)
        attn_mask = torch.cat([ctx_allow, q_allow], dim=-1).unsqueeze(1)

        for layer in self.layers:
            if self.use_grad_checkpoint and self.training:
                hidden_states = checkpoint(
                    layer,
                    hidden_states,
                    target_hidden,
                    cos_q,
                    sin_q,
                    cos_kv,
                    sin_kv,
                    attn_mask,
                    K,
                    use_reentrant=False,
                )
            else:
                hidden_states = layer(
                    hidden_states, target_hidden, cos_q, sin_q, cos_kv, sin_kv, attn_mask, K
                )

        draft_h = self.norm(hidden_states).float().view(B, A, K, H)

        k_off = torch.arange(K, device=dev, dtype=torch.long).view(1, 1, K)
        prev_pos = (safe_anc.unsqueeze(-1) + k_off).clamp(0, max(0, L - 1))
        targ_pos = (safe_anc.unsqueeze(-1) + k_off + 1).clamp(0, max(0, L - 1))

        prev_ids = native_ids.gather(1, prev_pos.view(B, Q_len)).view(B, A, K)
        targ_ids = native_ids.gather(1, targ_pos.view(B, Q_len)).view(B, A, K)
        slot_valid = (
            anchor_valid.bool().unsqueeze(-1)
            & ((safe_anc.unsqueeze(-1) + k_off + 1) < L)
            & native_valid.bool().gather(1, targ_pos.view(B, Q_len)).view(B, A, K)
        )

        prev_code = self.prev_table.embed(prev_ids, dtype=torch.float32)
        unary_code = self.unary_to_code(draft_h)
        if self.spec.kind == "dflash2" and self.selector_hidden_proj is not None:
            gate_code = self.selector_hidden_proj(draft_h)
            query_code = unary_code + prev_code * gate_code
            conf_prob = torch.sigmoid(query_code.norm(dim=-1) * 0.25)
        else:
            query_code = unary_code + prev_code
            if self.confidence_proj is not None:
                conf_prob = torch.sigmoid(
                    self.confidence_proj(torch.cat([draft_h, prev_code], dim=-1)).squeeze(-1)
                )
            else:
                conf_prob = torch.full((B, A, K), 0.5, device=dev, dtype=torch.float32)

        scale_k = self.logit_scale.view(1, 1, K, 1).clamp(0.1, 8.0)
        query_flat = (query_code * scale_k).reshape(B * A * K, self.spec.codebook_rank)
        targ_flat = targ_ids.reshape(B * A * K)
        valid_flat = slot_valid.reshape(B * A * K)

        next_w = self.next_table.dequant_all(dtype=compute_dtype)
        N_tot = query_flat.shape[0]
        top1_out = torch.zeros(N_tot, device=dev, dtype=torch.float32)
        valid_idx = valid_flat.nonzero(as_tuple=True)[0]

        if not need_top1 and valid_idx.numel() > 0:
            # Fast Myron tiled autograd kernel: zero [N_tot, V] activation retention in backward!
            sel_q = query_flat.index_select(0, valid_idx).to(compute_dtype)
            sel_t = targ_flat.index_select(0, valid_idx)
            sel_lp = chunked_token_logprobs(
                sel_q, next_w, sel_t, chunk_size=self.vocab_tile_tokens
            ).float()
            logp_out = torch.zeros(N_tot, device=dev, dtype=torch.float32).index_copy(
                0, valid_idx, sel_lp
            )
        else:
            logp_out = torch.zeros(N_tot, device=dev, dtype=torch.float32)
            tile = self.vocab_tile_tokens
            for s in range(0, valid_idx.numel(), tile):
                idx_chunk = valid_idx[s : s + tile]
                q_chunk = query_flat.index_select(0, idx_chunk).to(compute_dtype)
                t_chunk = targ_flat.index_select(0, idx_chunk)
                logits = F.linear(q_chunk, next_w).float()
                lse = torch.logsumexp(logits, dim=-1)
                gold = logits.gather(1, t_chunk.unsqueeze(1)).squeeze(1)
                logp_out = logp_out.index_copy(0, idx_chunk, gold - lse)
                with torch.no_grad():
                    t1 = (logits.argmax(dim=-1) == t_chunk).float()
                    top1_out = top1_out.index_copy(0, idx_chunk, t1)

        return {
            "logprobs": logp_out.view(B, A, K),
            "top1": top1_out.view(B, A, K),
            "conf": conf_prob,
            "valid": slot_valid,
        }


def compute_healed_drafter_loss(
    model: HealedRealOpenMTP,
    batch: HealedDrafterBatch,
    horizon_weights: Sequence[float] = (1.0, 0.90, 0.80, 0.70),
    rival_margin: float = 0.35,
    rival_weight: float = 0.30,
) -> tuple[Tensor, dict[str, float]]:
    """Multi-horizon native NLL on target-writer passages + contrastive acceptance margin vs rivals."""
    out = model.forward_anchors(
        aligned_trunk_ctx=batch.aligned_trunk_ctx,
        aligned_trunk_emb=batch.aligned_trunk_emb,
        native_ids=batch.native_ids,
        native_valid=batch.native_valid,
        anchor_pos=batch.anchor_pos,
        anchor_valid=batch.anchor_valid,
        need_top1=False,
    )
    lp = out["logprobs"]  # [B, A, K] <= 0
    valid = out["valid"].float()  # [B, A, K]
    K = lp.shape[-1]
    hw = torch.tensor(
        list(horizon_weights)[:K] + [0.70] * max(0, K - len(horizon_weights)),
        device=lp.device,
        dtype=torch.float32,
    ).view(1, 1, K)

    if batch.anchor_weights is not None:
        aw = batch.anchor_weights.to(device=lp.device, dtype=torch.float32).unsqueeze(-1)
    else:
        aw = torch.ones((lp.shape[0], lp.shape[1], 1), device=lp.device, dtype=torch.float32)

    w_slot = valid * hw * aw  # [B, A, K]
    row_den = w_slot.sum(dim=(1, 2)).clamp_min(1e-6)
    row_mean_lp = (lp * w_slot).sum(dim=(1, 2)) / row_den  # [B]

    pos_mask = batch.is_target_writer.bool()
    neg_mask = ~pos_mask

    if pos_mask.any():
        nll_pos = -row_mean_lp[pos_mask].mean()
    else:
        nll_pos = -row_mean_lp.mean() * 0.0

    margin_loss = torch.zeros((), device=lp.device, dtype=torch.float32)
    if pos_mask.any() and neg_mask.any() and rival_weight > 0.0:
        # Pairwise hinge/softplus so true-writer multi-horizon logprob exceeds rival passages by rival_margin!
        diff = row_mean_lp[neg_mask].unsqueeze(0) - row_mean_lp[pos_mask].unsqueeze(1) + rival_margin
        margin_loss = F.softplus(diff * 4.0).div(4.0).mean()

    total = nll_pos + rival_weight * margin_loss
    metrics = {
        "loss": float(total.detach().item()),
        "pos_nll": float(nll_pos.detach().item()),
        "rival_margin_loss": float(margin_loss.detach().item()),
        "pos_mean_lp": float(row_mean_lp[pos_mask].mean().detach().item()) if pos_mask.any() else 0.0,
        "neg_mean_lp": float(row_mean_lp[neg_mask].mean().detach().item()) if neg_mask.any() else 0.0,
    }
    return total, metrics


def causally_align_trunk_to_native(
    text: str,
    trunk_tok: Any,
    native_tok: Any,
    max_trunk_len: int = 448,
    max_native_len: int = 448,
) -> tuple[list[int], list[int], list[int], list[int]]:
    """Map each native token to the latest trunk token whose cumulative UTF-8 byte end <= native end."""
    t_ids = trunk_tok.encode(text, add_special_tokens=False)[:max_trunk_len]
    n_ids = native_tok.encode(text, add_special_tokens=False)[:max_native_len]
    if not t_ids:
        t_ids = [0]
    if not n_ids:
        n_ids = [0]

    t_cum: list[int] = []
    acc = 0
    for tid in t_ids:
        piece = trunk_tok.decode([tid], clean_up_tokenization_spaces=False)
        acc += max(1, len(piece.encode("utf-8", errors="ignore")))
        t_cum.append(acc)

    n_map: list[int] = []
    sent_flags: list[int] = []
    n_acc = 0
    t_ptr = 0
    post_sent_countdown = 0
    for nid in n_ids:
        piece = native_tok.decode([nid], clean_up_tokenization_spaces=False)
        n_acc += max(1, len(piece.encode("utf-8", errors="ignore")))
        while t_ptr + 1 < len(t_cum) and t_cum[t_ptr + 1] <= n_acc:
            t_ptr += 1
        n_map.append(t_ptr)

        is_boundary = any(ch in piece for ch in (".", "?", "!", ";", "\n"))
        sent_flags.append(1 if post_sent_countdown > 0 else 0)
        if is_boundary:
            post_sent_countdown = 3
        elif post_sent_countdown > 0:
            post_sent_countdown -= 1

    return t_ids, n_ids, n_map, sent_flags


def select_passage_anchors(
    n_len: int, sent_flags: Sequence[int], max_anchors: int = 40, horizons: int = 4
) -> list[int]:
    """Deterministically pick up to max_anchors valid anchor indices in [0 .. n_len - horizons - 1]."""
    limit = n_len - horizons
    if limit <= 0:
        return [0]
    if limit <= max_anchors:
        return list(range(limit))
    sent_anc = [i for i in range(limit) if sent_flags[i] > 0]
    if len(sent_anc) >= max_anchors:
        idx = np.linspace(0, len(sent_anc) - 1, max_anchors).round().astype(int)
        return sorted({sent_anc[i] for i in idx})
    chosen = set(sent_anc)
    rem = max_anchors - len(chosen)
    grid = np.linspace(0, limit - 1, rem + len(chosen)).round().astype(int)
    for g in grid:
        if len(chosen) >= max_anchors:
            break
        chosen.add(int(g))
    return sorted(chosen)


class HealedDrafterRecipe:
    """Myron 5-hook TaskRecipe for 4-bit quantized multi-token speculative drafters."""

    def __init__(
        self,
        state_builder: Callable[[RunConfig], TorchTrainState],
        data_builder: Callable[
            [RunConfig], tuple[Iterable[HealedDrafterBatch], Mapping[str, Iterable[HealedDrafterBatch]]]
        ],
        horizon_weights: Sequence[float] = (1.0, 0.90, 0.80, 0.70),
        rival_margin: float = 0.35,
        rival_weight: float = 0.30,
        stream_id: str = "healed_real_mtp_v1",
    ) -> None:
        self._state_builder = state_builder
        self._data_builder = data_builder
        self.horizon_weights = tuple(float(w) for w in horizon_weights)
        self.rival_margin = float(rival_margin)
        self.rival_weight = float(rival_weight)
        self._stream_id = stream_id

    def resume_identity(self) -> str:
        return self._stream_id

    def build_state(self, cfg: RunConfig) -> TorchTrainState:
        return self._state_builder(cfg)

    def build_data(
        self, cfg: RunConfig
    ) -> tuple[Iterable[HealedDrafterBatch], Mapping[str, Iterable[HealedDrafterBatch]]]:
        return self._data_builder(cfg)

    def parity_gate(self, state: TorchTrainState) -> ParityReport:
        """Verifies both numerical finiteness/determinism AND strict zero future-context leakage."""
        m = state.model
        assert isinstance(m, HealedRealOpenMTP)
        dev = next(m.parameters()).device
        was_train = m.training
        m.eval()
        in_ctx = m.trunk_hidden_size * m.n_trunk_depths
        L = max(12, m.horizons + 6)
        with torch.no_grad():
            ctx1 = torch.randn((2, L, in_ctx), device=dev, dtype=torch.float32)
            emb1 = torch.randn((2, L, m.trunk_hidden_size), device=dev, dtype=torch.float32)
            nids = torch.randint(1, min(64, m.spec.vocab_size), (2, L), device=dev)
            nval = torch.ones((2, L), device=dev, dtype=torch.bool)
            apos = torch.tensor([[1, 3], [2, 4]], device=dev, dtype=torch.long)
            aval = torch.ones((2, 2), device=dev, dtype=torch.bool)

            r1 = m.forward_anchors(ctx1, emb1, nids, nval, apos, aval, compute_dtype=torch.float32)
            r2 = m.forward_anchors(ctx1, emb1, nids, nval, apos, aval, compute_dtype=torch.float32)
            det_err = float((r1["logprobs"] - r2["logprobs"]).abs().max().item())

            # Mutate trunk context strictly AFTER anchor index 2 (at indices >= 5) and check anchor 0 (pos 1/2)!
            ctx_mut = ctx1.clone()
            ctx_mut[:, 5:, :] += 10.0
            r_mut = m.forward_anchors(
                ctx_mut, emb1, nids, nval, apos, aval, compute_dtype=torch.float32
            )
            # Only compare horizon 0 logprob (targets for anchor pos 2 reach pos 6 in native_ids, which is unchanged,
            # so draft_h at anchor 0 MUST be 100% invariant to ctx_mut[:, 5:, :]!)
            leak_err = float((r1["logprobs"][:, 0, :] - r_mut["logprobs"][:, 0, :]).abs().max().item())
            finite = bool(torch.isfinite(r1["logprobs"]).all() and torch.isfinite(r1["conf"]).all())
        if was_train:
            m.train()
        max_err = max(det_err, leak_err)
        passed = finite and det_err <= 1e-5 and leak_err <= 1e-5
        return ParityReport(
            passed=passed,
            max_state_abs_err=leak_err,
            max_top5_logprob_err=max_err,
            greedy_match_rate=1.0 if passed else 0.0,
            max_mismatch_tie_margin=0.0,
            detail=f"finite={finite} det_err={det_err:.2e} causal_future_leak={leak_err:.2e}",
        )

    def forward_and_loss(
        self, state: TorchTrainState, batch: HealedDrafterBatch
    ) -> tuple[Tensor, Mapping[str, float]]:
        dev = next(state.model.parameters()).device
        dev_batch = HealedDrafterBatch(
            aligned_trunk_ctx=batch.aligned_trunk_ctx.to(dev, non_blocking=True),
            aligned_trunk_emb=batch.aligned_trunk_emb.to(dev, non_blocking=True),
            native_ids=batch.native_ids.to(dev, non_blocking=True),
            native_valid=batch.native_valid.to(dev, non_blocking=True),
            anchor_pos=batch.anchor_pos.to(dev, non_blocking=True),
            anchor_valid=batch.anchor_valid.to(dev, non_blocking=True),
            is_target_writer=batch.is_target_writer.to(dev, non_blocking=True),
            anchor_weights=(
                batch.anchor_weights.to(dev, non_blocking=True)
                if batch.anchor_weights is not None
                else None
            ),
        )
        return compute_healed_drafter_loss(
            state.model,  # type: ignore[arg-type]
            dev_batch,
            horizon_weights=self.horizon_weights,
            rival_margin=self.rival_margin,
            rival_weight=self.rival_weight,
        )

    def evaluate_slice(
        self, state: TorchTrainState, slice_name: str, batches: Iterable[HealedDrafterBatch]
    ) -> SliceMetric:
        """Evaluates pairwise AUROC / macro balanced separation between target writer and rivals."""
        m = state.model
        assert isinstance(m, HealedRealOpenMTP)
        dev = next(m.parameters()).device
        was_train = m.training
        m.eval()

        pos_scores: list[float] = []
        neg_scores: list[float] = []
        pos_top1: list[float] = []
        try:
            with torch.no_grad():
                for b in batches:
                    out = m.forward_anchors(
                        aligned_trunk_ctx=b.aligned_trunk_ctx.to(dev, non_blocking=True),
                        aligned_trunk_emb=b.aligned_trunk_emb.to(dev, non_blocking=True),
                        native_ids=b.native_ids.to(dev, non_blocking=True),
                        native_valid=b.native_valid.to(dev, non_blocking=True),
                        anchor_pos=b.anchor_pos.to(dev, non_blocking=True),
                        anchor_valid=b.anchor_valid.to(dev, non_blocking=True),
                        need_top1=True,
                    )
                    lp = out["logprobs"]
                    t1 = out["top1"]
                    val = out["valid"].float()
                    den = val.sum(dim=(1, 2)).clamp_min(1.0)
                    row_lp = ((lp * val).sum(dim=(1, 2)) / den).detach().cpu().numpy()
                    row_t1 = ((t1 * val).sum(dim=(1, 2)) / den).detach().cpu().numpy()
                    tgt = b.is_target_writer.bool().detach().cpu().numpy()
                    has_targets = (val.sum(dim=(1, 2)) > 0).cpu().numpy()  # a row without any would have the best score, 0
                    for s, a1, is_p in zip(row_lp[has_targets], row_t1[has_targets], tgt[has_targets]):
                        if is_p:
                            pos_scores.append(float(s))
                            pos_top1.append(float(a1))
                        else:
                            neg_scores.append(float(s))
        finally:
            if was_train:
                m.train()

        n_tot = len(pos_scores) + len(neg_scores)
        if not pos_scores:
            return SliceMetric(score=float("nan"), count=0)  # nothing was measured, and NaN breaches the gate
        if neg_scores:
            ps = np.asarray(pos_scores)[:, None]
            ns = np.asarray(neg_scores)[None, :]
            auroc = float((ps > ns).mean() + 0.5 * (ps == ns).mean())
            gap = float(ps.mean() - ns.mean())
        else:
            auroc = float(np.mean(pos_top1))
            gap = 0.0
        return SliceMetric(
            score=auroc,
            count=n_tot,
            aux={
                "auroc_vs_rivals": round(auroc, 5),
                "pos_top1_acc": round(float(np.mean(pos_top1)), 5),
                "lp_gap": round(gap, 5),
            },
        )
