"""True 4-bit NF4 QLoRA and coalesced 3D sparse-MoE adapters for single-GPU stylistic training.

In Transformers >= 5.0, sparse MoE blocks (`Qwen3MoeExperts`, `OlmoeExperts`,
`MixtralExperts`) fuse expert MLPs into 3D `nn.Parameter` banks (`gate_up_proj`
`[E, 2*I, H]` and `down_proj` `[E, H, I]`). Standard `BitsAndBytesConfig(load_in_4bit=True)`
only quantizes 2D `nn.Linear` attention projections (~4% of parameters) and leaves
96% of MoE weights in uncompressed BF16, while `peft` `all-linear` adapts `.gate`
routers and puts classification heads in BF16.

This module provides:
1. `QuantizedLinear4bit`: Blockwise 16-level NormalFloat4 (`NF4`) linear layer with
   zero-saved-weight `_FrozenDequantLinear` autograd (pure-PyTorch fallback when
   `bitsandbytes` or CUDA is unavailable; CUDA uses `bitsandbytes.nn.Linear4bit`).
2. `MoeExpertsLoRA`: True 4-bit NF4 double-quantized (or BF16 frozen) 3D MoE expert
   bank with coalesced `argsort` + `bincount` token routing (eliminating `[E+1, K, N]`
   `one_hot` and per-expert `torch.where` synchronizations), on-demand single-expert
   dequantization, and FP32-master per-expert low-rank LoRA adapters.
3. `load_hf_signature_classifier`: Meta-skeleton + `safetensors.safe_open` shard-streaming
   loader that quantizes 7B–30B+ dense and MoE trunks directly onto a single 22.5 GB L4
   or 40 GB A100 in `< 1 GiB` host RAM, preserving BF16 MoE routers, stripping unused
   `lm_head` weights, and enabling zero-pad `packed_varlen` + activation checkpointing +
   selective multi-depth readout.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch import Tensor, nn

from myron.adapters.lora import LoRALinear

if TYPE_CHECKING:
    from myron.recipes.orthogonal_signature import OrthogonalSignatureClassifier

# Exact 16-level NormalFloat4 codebook (Dettmers et al., NeurIPS 2023 QLoRA).
NF4_CODEBOOK_VALUES: tuple[float, ...] = (
    -1.0,
    -0.6961928009986877,
    -0.5250730514526367,
    -0.39491748809814453,
    -0.28444138169288635,
    -0.18477343022823334,
    -0.09105003625154495,
    0.0,
    0.07958029955625534,
    0.16093020141124725,
    0.24611230194568634,
    0.33791524171829224,
    0.44070982933044434,
    0.5626170039176941,
    0.7229568362236023,
    1.0,
)

_ROUTER_NAMES: frozenset[str] = frozenset({"gate", "router"})


def _has_bnb_cuda(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        import bitsandbytes as bnb  # noqa: F401

        return True
    except (ImportError, OSError, RuntimeError):
        return False


def quantize_nf4_portable(
    weight: Tensor,
    blocksize: int = 64,
) -> tuple[Tensor, Tensor]:
    """Pack a 2D tensor into portable uint8 NF4 nibbles + per-block FP32 absmax."""
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape={tuple(weight.shape)}")
    if blocksize < 8 or blocksize % 2 != 0:
        raise ValueError("NF4 blocksize must be an even integer >= 8")
    flat = weight.detach().float().contiguous().view(-1)
    numel = flat.numel()
    rem = numel % blocksize
    if rem != 0:
        flat = F.pad(flat, (0, blocksize - rem))
    blocks = flat.view(-1, blocksize)
    absmax = blocks.abs().amax(dim=1)
    safe_scale = absmax.clamp_min(1e-12).unsqueeze(1)
    normed = blocks / safe_scale

    codebook = torch.tensor(NF4_CODEBOOK_VALUES, device=flat.device, dtype=torch.float32)
    thresholds = 0.5 * (codebook[:-1] + codebook[1:])
    idx = torch.bucketize(normed, thresholds).to(torch.uint8).view(-1)
    packed = (idx[0::2] << 4) | idx[1::2]
    return packed.contiguous(), absmax.contiguous()


def dequantize_nf4_portable(
    packed: Tensor,
    absmax: Tensor,
    shape: tuple[int, int],
    blocksize: int = 64,
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Unpack portable uint8 NF4 nibbles + per-block absmax into `shape`."""
    numel = shape[0] * shape[1]
    codebook = torch.tensor(NF4_CODEBOOK_VALUES, device=packed.device, dtype=torch.float32)
    hi = (packed >> 4) & 0x0F
    lo = packed & 0x0F
    idx = torch.stack((hi, lo), dim=1).reshape(-1).long()
    vals = codebook.index_select(0, idx).view(-1, blocksize) * absmax.float().unsqueeze(1)
    return vals.reshape(-1)[:numel].view(shape).to(dtype=dtype)


class _FrozenDequantLinear(torch.autograd.Function):
    """Matmul against a frozen quantized weight saving zero tensors (`0` bytes) on the autograd tape."""

    @staticmethod
    def forward(
        ctx: Any,
        x: Tensor,
        bias: Tensor | None,
        dequant_fn: Callable[[torch.dtype], Tensor],
    ) -> Tensor:
        ctx.dequant_fn = dequant_fn
        w = dequant_fn(x.dtype)
        b = bias.to(x.dtype) if bias is not None else None
        return F.linear(x, w, b)

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Tensor | None, None, None]:
        if not ctx.needs_input_grad[0]:
            return None, None, None
        w = ctx.dequant_fn(grad_out.dtype)
        grad_x = torch.matmul(grad_out, w)
        return grad_x, None, None


class QuantizedLinear4bit(nn.Module):
    """Portable 4-bit NF4 frozen linear projection compatible with `LoRALinear` and `PartialResume`."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        blocksize: int = 64,
        compute_dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.blocksize = int(blocksize)
        self.compute_dtype = compute_dtype
        dev = torch.device(device) if device is not None else torch.device("cpu")
        n_blocks = math.ceil((self.in_features * self.out_features) / self.blocksize)
        packed_len = (n_blocks * self.blocksize) // 2
        self.weight = nn.Parameter(
            torch.zeros(packed_len, dtype=torch.uint8, device=dev),
            requires_grad=False,
        )
        self.absmax = nn.Parameter(
            torch.ones(n_blocks, dtype=torch.float32, device=dev),
            requires_grad=False,
        )
        if bias:
            self.bias = nn.Parameter(
                torch.zeros(self.out_features, dtype=compute_dtype, device=dev),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)

    @classmethod
    def from_float(
        cls,
        weight: Tensor,
        bias: Tensor | None = None,
        *,
        blocksize: int = 64,
        compute_dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> QuantizedLinear4bit:
        dev = torch.device(device) if device is not None else weight.device
        out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
        mod = cls(
            in_f,
            out_f,
            bias=bias is not None,
            blocksize=blocksize,
            compute_dtype=compute_dtype,
            device=dev,
        )
        packed, scales = quantize_nf4_portable(weight.to(device=dev), blocksize=blocksize)
        mod.weight.data.copy_(packed)
        mod.absmax.data.copy_(scales)
        if bias is not None and mod.bias is not None:
            mod.bias.data.copy_(bias.detach().to(device=dev, dtype=compute_dtype))
        return mod

    def dequantize_weight(self, dtype: torch.dtype | None = None) -> Tensor:
        target = dtype or self.compute_dtype
        return dequantize_nf4_portable(
            self.weight,
            self.absmax,
            (self.out_features, self.in_features),
            blocksize=self.blocksize,
            dtype=target,
        )

    def forward(self, x: Tensor) -> Tensor:
        work_dtype = x.dtype if x.is_floating_point() else self.compute_dtype
        return _FrozenDequantLinear.apply(x.to(work_dtype), self.bias, self.dequantize_weight).to(x.dtype)


def make_4bit_linear(
    weight: Tensor,
    bias: Tensor | None = None,
    *,
    compute_dtype: torch.dtype = torch.bfloat16,
    blocksize: int = 64,
    device: torch.device | str | None = None,
) -> nn.Module:
    """Create a CUDA `bitsandbytes.nn.Linear4bit` (double-quant NF4) or portable `QuantizedLinear4bit`."""
    dev = torch.device(device) if device is not None else weight.device
    if _has_bnb_cuda(dev):
        import bitsandbytes as bnb

        out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
        lin = bnb.nn.Linear4bit(
            in_f,
            out_f,
            bias=bias is not None,
            compute_dtype=compute_dtype,
            compress_statistics=True,
            quant_type="nf4",
        )
        lin.weight = bnb.nn.Params4bit(
            weight.detach().to(dtype=compute_dtype, device="cpu").contiguous(),
            requires_grad=False,
            compress_statistics=True,
            quant_type="nf4",
            blocksize=blocksize,
        ).cuda(dev)
        if bias is not None and lin.bias is not None:
            lin.bias = nn.Parameter(
                bias.detach().to(device=dev, dtype=compute_dtype).contiguous(),
                requires_grad=False,
            )
        return lin
    return QuantizedLinear4bit.from_float(
        weight, bias, blocksize=blocksize, compute_dtype=compute_dtype, device=dev
    )


class _PackedExpertBank4bit(nn.Module):
    """Stores `[E, Out, In]` expert weights in 4-bit NF4 with frozen `nn.Parameter` storage."""

    def __init__(
        self,
        num_experts: int,
        out_features: int,
        in_features: int,
        *,
        blocksize: int = 64,
        compute_dtype: torch.dtype = torch.bfloat16,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.out_features = int(out_features)
        self.in_features = int(in_features)
        self.blocksize = int(blocksize)
        self.compute_dtype = compute_dtype
        self._use_bnb = _has_bnb_cuda(device)
        self._bnb_template: Any = None

        if self._use_bnb:
            import bitsandbytes.functional as bnb_F

            dummy = torch.zeros((self.out_features, self.in_features), device=device, dtype=compute_dtype)
            q0, st0 = bnb_F.quantize_4bit(
                dummy,
                blocksize=self.blocksize,
                compress_statistics=True,
                quant_type="nf4",
                quant_storage=torch.uint8,
            )
            self._bnb_template = st0
            self.qweight = nn.Parameter(
                torch.zeros((self.num_experts, q0.numel()), dtype=torch.uint8, device=device),
                requires_grad=False,
            )
            self.absmax = nn.Parameter(
                torch.zeros((self.num_experts, st0.absmax.numel()), dtype=st0.absmax.dtype, device=device),
                requires_grad=False,
            )
            assert st0.state2 is not None and st0.offset is not None
            self.s2_absmax = nn.Parameter(
                torch.zeros(
                    (self.num_experts, st0.state2.absmax.numel()),
                    dtype=st0.state2.absmax.dtype,
                    device=device,
                ),
                requires_grad=False,
            )
            self.s2_offset = nn.Parameter(
                torch.zeros((self.num_experts, st0.offset.numel()), dtype=st0.offset.dtype, device=device),
                requires_grad=False,
            )
        else:
            n_blocks = math.ceil((self.out_features * self.in_features) / self.blocksize)
            packed_len = (n_blocks * self.blocksize) // 2
            self.qweight = nn.Parameter(
                torch.zeros((self.num_experts, packed_len), dtype=torch.uint8, device=device),
                requires_grad=False,
            )
            self.absmax = nn.Parameter(
                torch.ones((self.num_experts, n_blocks), dtype=torch.float32, device=device),
                requires_grad=False,
            )
            self.register_parameter("s2_absmax", None)
            self.register_parameter("s2_offset", None)

    @torch.no_grad()
    def set_expert(self, expert_idx: int, weight_2d: Tensor) -> None:
        dev = self.qweight.device
        if tuple(weight_2d.shape) != (self.out_features, self.in_features):
            raise ValueError(
                f"Expected expert weight shape {(self.out_features, self.in_features)}, got {tuple(weight_2d.shape)}"
            )
        if self._use_bnb:
            import bitsandbytes.functional as bnb_F

            q, st = bnb_F.quantize_4bit(
                weight_2d.to(device=dev, dtype=self.compute_dtype).contiguous(),
                blocksize=self.blocksize,
                compress_statistics=True,
                quant_type="nf4",
                quant_storage=torch.uint8,
            )
            self.qweight.data[expert_idx].copy_(q.view(-1))
            self.absmax.data[expert_idx].copy_(st.absmax.view(-1))
            assert st.state2 is not None and st.offset is not None
            assert self.s2_absmax is not None and self.s2_offset is not None
            self.s2_absmax.data[expert_idx].copy_(st.state2.absmax.view(-1))
            self.s2_offset.data[expert_idx].copy_(st.offset.view(-1))
        else:
            q, scales = quantize_nf4_portable(weight_2d.to(device=dev), blocksize=self.blocksize)
            self.qweight.data[expert_idx].copy_(q)
            self.absmax.data[expert_idx].copy_(scales)

    def dequantize_expert(self, expert_idx: int, dtype: torch.dtype) -> Tensor:
        if self._use_bnb:
            import bitsandbytes.functional as bnb_F

            tmpl = self._bnb_template
            assert tmpl is not None and tmpl.state2 is not None
            assert self.s2_absmax is not None and self.s2_offset is not None
            st2 = bnb_F.QuantState(
                absmax=self.s2_absmax[expert_idx].view(tmpl.state2.absmax.shape),
                shape=tmpl.state2.shape,
                code=tmpl.state2.code.to(self.qweight.device),
                blocksize=tmpl.state2.blocksize,
                quant_type=tmpl.state2.quant_type,
                dtype=tmpl.state2.dtype,
            )
            st = bnb_F.QuantState(
                absmax=self.absmax[expert_idx].view(tmpl.absmax.shape),
                shape=torch.Size((self.out_features, self.in_features)),
                code=tmpl.code.to(self.qweight.device),
                blocksize=self.blocksize,
                quant_type="nf4",
                dtype=self.compute_dtype,
                offset=self.s2_offset[expert_idx].view(tmpl.offset.shape),
                state2=st2,
            )
            out = bnb_F.dequantize_4bit(self.qweight[expert_idx].view(-1, 1), st)
            return out.to(dtype=dtype)
        return dequantize_nf4_portable(
            self.qweight[expert_idx],
            self.absmax[expert_idx],
            (self.out_features, self.in_features),
            blocksize=self.blocksize,
            dtype=dtype,
        )


class MoeExpertsLoRA(nn.Module):
    """Coalesced 3D sparse-MoE expert bank with optional 4-bit NF4 double-quant and FP32-master LoRA."""

    def __init__(
        self,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        act_fn: Callable[[Tensor], Tensor],
        *,
        load_in_4bit: bool = True,
        blocksize: int = 64,
        compute_dtype: torch.dtype = torch.bfloat16,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
        use_rslora: bool = False,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if rank < 0:
            raise ValueError("Expert LoRA rank must be >= 0")
        self.num_experts = int(num_experts)
        self.hidden_dim = int(hidden_dim)
        self.intermediate_dim = int(intermediate_dim)
        self.act_fn = act_fn
        self.load_in_4bit = bool(load_in_4bit)
        self.compute_dtype = compute_dtype
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.use_rslora = bool(use_rslora)
        self.scaling = (
            self.alpha / (math.sqrt(self.rank) if self.use_rslora else float(self.rank))
            if self.rank > 0
            else 0.0
        )
        self.adapter_enabled = True
        dev = torch.device(device) if device is not None else torch.device("cpu")

        if self.load_in_4bit:
            self.gate_up_4bit: _PackedExpertBank4bit | None = _PackedExpertBank4bit(
                self.num_experts,
                2 * self.intermediate_dim,
                self.hidden_dim,
                blocksize=blocksize,
                compute_dtype=compute_dtype,
                device=dev,
            )
            self.down_4bit: _PackedExpertBank4bit | None = _PackedExpertBank4bit(
                self.num_experts,
                self.hidden_dim,
                self.intermediate_dim,
                blocksize=blocksize,
                compute_dtype=compute_dtype,
                device=dev,
            )
            self.register_parameter("gate_up_proj", None)
            self.register_parameter("down_proj", None)
        else:
            self.gate_up_4bit = None
            self.down_4bit = None
            self.gate_up_proj = nn.Parameter(
                torch.zeros(
                    (self.num_experts, 2 * self.intermediate_dim, self.hidden_dim),
                    dtype=compute_dtype,
                    device=dev,
                ),
                requires_grad=False,
            )
            self.down_proj = nn.Parameter(
                torch.zeros(
                    (self.num_experts, self.hidden_dim, self.intermediate_dim),
                    dtype=compute_dtype,
                    device=dev,
                ),
                requires_grad=False,
            )

        if self.rank > 0:
            self.gate_up_lora_a = nn.Parameter(
                torch.empty((self.num_experts, self.rank, self.hidden_dim), device=dev, dtype=torch.float32)
            )
            self.gate_up_lora_b = nn.Parameter(
                torch.zeros(
                    (self.num_experts, 2 * self.intermediate_dim, self.rank), device=dev, dtype=torch.float32
                )
            )
            self.down_lora_a = nn.Parameter(
                torch.empty(
                    (self.num_experts, self.rank, self.intermediate_dim), device=dev, dtype=torch.float32
                )
            )
            self.down_lora_b = nn.Parameter(
                torch.zeros((self.num_experts, self.hidden_dim, self.rank), device=dev, dtype=torch.float32)
            )
            for e in range(self.num_experts):
                nn.init.kaiming_uniform_(self.gate_up_lora_a.data[e], a=math.sqrt(5))
                nn.init.kaiming_uniform_(self.down_lora_a.data[e], a=math.sqrt(5))
            self.drop: nn.Module = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        else:
            self.register_parameter("gate_up_lora_a", None)
            self.register_parameter("gate_up_lora_b", None)
            self.register_parameter("down_lora_a", None)
            self.register_parameter("down_lora_b", None)
            self.drop = nn.Identity()

    @classmethod
    def from_hf_experts(
        cls,
        experts_mod: nn.Module,
        *,
        load_in_4bit: bool = True,
        blocksize: int = 64,
        compute_dtype: torch.dtype = torch.bfloat16,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
        use_rslora: bool = False,
        device: torch.device | str | None = None,
    ) -> MoeExpertsLoRA:
        gu = getattr(experts_mod, "gate_up_proj", None)
        dn = getattr(experts_mod, "down_proj", None)
        act_fn = getattr(experts_mod, "act_fn", None)
        if not isinstance(gu, Tensor) or not isinstance(dn, Tensor) or not callable(act_fn):
            raise TypeError(f"{type(experts_mod).__name__} is not a 3D fused HF Experts module")
        num_e, gu_out, h_dim = int(gu.shape[0]), int(gu.shape[1]), int(gu.shape[2])
        inter_dim = gu_out // 2
        dev = torch.device(device) if device is not None else (gu.device if not gu.is_meta else torch.device("cpu"))
        wrapped = cls(
            num_e,
            h_dim,
            inter_dim,
            act_fn,
            load_in_4bit=load_in_4bit,
            blocksize=blocksize,
            compute_dtype=compute_dtype,
            rank=rank,
            alpha=alpha,
            dropout=dropout,
            use_rslora=use_rslora,
            device=dev,
        )
        if not gu.is_meta and not dn.is_meta:
            for e in range(num_e):
                wrapped.set_expert_weights(e, gu.data[e], dn.data[e])
        return wrapped

    @torch.no_grad()
    def set_expert_weights(self, expert_idx: int, gate_up_2d: Tensor, down_2d: Tensor) -> None:
        if self.load_in_4bit:
            assert self.gate_up_4bit is not None and self.down_4bit is not None
            self.gate_up_4bit.set_expert(expert_idx, gate_up_2d)
            self.down_4bit.set_expert(expert_idx, down_2d)
        else:
            assert self.gate_up_proj is not None and self.down_proj is not None
            dev = self.gate_up_proj.device
            self.gate_up_proj.data[expert_idx].copy_(gate_up_2d.to(device=dev, dtype=self.compute_dtype))
            self.down_proj.data[expert_idx].copy_(down_2d.to(device=dev, dtype=self.compute_dtype))

    def _linear_gate_up(self, x_e: Tensor, expert_idx: int) -> Tensor:
        if self.load_in_4bit:
            bank = self.gate_up_4bit
            assert bank is not None
            base_gu = _FrozenDequantLinear.apply(
                x_e, None, lambda dt, b=bank, idx=expert_idx: b.dequantize_expert(idx, dt)
            )
        else:
            assert self.gate_up_proj is not None
            w = self.gate_up_proj[expert_idx]
            base_gu = _FrozenDequantLinear.apply(x_e, None, lambda dt, wt=w: wt.to(dtype=dt))

        if self.rank > 0 and self.adapter_enabled:
            assert self.gate_up_lora_a is not None and self.gate_up_lora_b is not None
            x_d = self.drop(x_e)
            a = self.gate_up_lora_a[expert_idx].to(dtype=x_d.dtype)
            b = self.gate_up_lora_b[expert_idx].to(dtype=x_d.dtype)
            delta = F.linear(F.linear(x_d, a), b) * self.scaling
            return base_gu + delta.to(base_gu.dtype)
        return base_gu

    def _linear_down(self, mid_e: Tensor, expert_idx: int) -> Tensor:
        if self.load_in_4bit:
            bank = self.down_4bit
            assert bank is not None
            base_dn = _FrozenDequantLinear.apply(
                mid_e, None, lambda dt, b=bank, idx=expert_idx: b.dequantize_expert(idx, dt)
            )
        else:
            assert self.down_proj is not None
            w = self.down_proj[expert_idx]
            base_dn = _FrozenDequantLinear.apply(mid_e, None, lambda dt, wt=w: wt.to(dtype=dt))

        if self.rank > 0 and self.adapter_enabled:
            assert self.down_lora_a is not None and self.down_lora_b is not None
            m_d = self.drop(mid_e)
            a = self.down_lora_a[expert_idx].to(dtype=m_d.dtype)
            b = self.down_lora_b[expert_idx].to(dtype=m_d.dtype)
            delta = F.linear(F.linear(m_d, a), b) * self.scaling
            return base_dn + delta.to(base_dn.dtype)
        return base_dn

    def forward(
        self,
        hidden_states: Tensor,
        top_k_index: Tensor,
        top_k_weights: Tensor,
    ) -> Tensor:
        orig_shape = hidden_states.shape
        flat_hidden = hidden_states.reshape(-1, self.hidden_dim)
        n_tokens = flat_hidden.shape[0]
        if n_tokens == 0:
            return torch.zeros_like(hidden_states)

        k = int(top_k_index.shape[-1])
        with torch.no_grad():
            flat_experts = top_k_index.reshape(-1)
            valid = (flat_experts >= 0) & (flat_experts < self.num_experts)
            clamped = torch.where(valid, flat_experts, torch.full_like(flat_experts, self.num_experts))
            order = torch.argsort(clamped, stable=True)
            counts = torch.bincount(clamped, minlength=self.num_experts + 1)[: self.num_experts].tolist()
            token_idx = torch.div(order, k, rounding_mode="floor")

        sorted_weights = top_k_weights.reshape(-1).index_select(0, order)
        out = torch.zeros_like(flat_hidden)
        offset = 0
        for expert_idx, cnt in enumerate(counts):
            if cnt == 0:
                continue
            sl = slice(offset, offset + cnt)
            offset += cnt
            tok_e = token_idx[sl]
            x_e = flat_hidden.index_select(0, tok_e)
            gate, up = self._linear_gate_up(x_e, expert_idx).chunk(2, dim=-1)
            mid_e = self.act_fn(gate) * up
            dn_e = self._linear_down(mid_e, expert_idx)
            weighted = dn_e * sorted_weights[sl].unsqueeze(-1).to(dn_e.dtype)
            out.index_add_(0, tok_e, weighted.to(out.dtype))

        return out.view(orig_shape)


def is_hf_3d_experts_module(mod: nn.Module) -> bool:
    gu = getattr(mod, "gate_up_proj", None)
    dn = getattr(mod, "down_proj", None)
    return (
        not isinstance(mod, MoeExpertsLoRA)
        and isinstance(gu, Tensor)
        and isinstance(dn, Tensor)
        and gu.ndim == 3
        and dn.ndim == 3
        and callable(getattr(mod, "act_fn", None))
    )


def _is_router_module(mod_name: str) -> bool:
    parts = mod_name.split(".")
    leaf = parts[-1]
    parent = parts[-2] if len(parts) >= 2 else ""
    return leaf in _ROUTER_NAMES or parent in _ROUTER_NAMES


def _resolve_safetensors_map(snapshot_dir: Path) -> dict[str, Path]:
    """Map every tensor key in a local HF directory to its `.safetensors` shard path."""
    index_file = snapshot_dir / "model.safetensors.index.json"
    if index_file.is_file():
        weight_map = json.loads(index_file.read_text(encoding="utf-8"))["weight_map"]
        return {str(k): snapshot_dir / str(v) for k, v in weight_map.items()}
    single = snapshot_dir / "model.safetensors"
    if single.is_file():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            return {k: single for k in f.keys()}  # noqa: SIM118
    shards = sorted(snapshot_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {snapshot_dir}")
    mapping: dict[str, Path] = {}
    for sh in shards:
        with safe_open(str(sh), framework="pt", device="cpu") as f:
            for k in f.keys():  # noqa: SIM118
                mapping[k] = sh
    return mapping


def _match_ckpt_key(trunk_key: str, ckpt_map: Mapping[str, Path]) -> str | None:
    for prefix in ("", "model.", "language_model.model.", "language_model.", "deberta.", "roberta.", "bert."):
        cand = f"{prefix}{trunk_key}"
        if cand in ckpt_map:
            return cand
    return None


def _reinit_meta_buffer_submodules(root: nn.Module, cfg: Any, device: torch.device) -> None:
    """Re-initialize leaf submodules owning non-persistent computed buffers (e.g. `rotary_emb.inv_freq`)."""
    for name, sub in list(root.named_modules()):
        local_bufs = list(sub.named_buffers(recurse=False))
        if not local_bufs or not any(b.is_meta for _, b in local_bufs):
            continue
        parent_path, _, attr = name.rpartition(".")
        parent = root.get_submodule(parent_path) if parent_path else root
        cls = type(sub)
        rebuilt: nn.Module | None = None
        for call in (
            lambda c=cls: c(config=cfg, device=device),
            lambda c=cls: c(cfg, device=device),
            lambda c=cls: c(config=cfg).to(device),
            lambda c=cls: c(cfg).to(device),
        ):
            try:
                rebuilt = call()
                break
            except TypeError:
                continue
        if rebuilt is None:
            raise RuntimeError(f"Could not materialize meta buffers on {name} ({cls.__name__})")
        setattr(parent, attr, rebuilt)


def _supports_packed_varlen(trunk: nn.Module) -> bool:
    """Whether packed variable-length attention computes what this trunk computes on padded rows."""
    from myron.recipes.signature_varlen import is_packed_varlen_trunk

    if not is_packed_varlen_trunk(trunk):
        return False
    cfg = getattr(trunk, "config", None)
    layers = getattr(trunk, "layers", None)
    if (
        cfg is None
        or not isinstance(layers, nn.ModuleList)
        or len(layers) == 0
        or not callable(getattr(trunk, "get_input_embeddings", None))
    ):
        return False
    if (
        not getattr(cfg, "is_causal", True)
        or getattr(cfg, "attention_dropout", 0.0) != 0
        or getattr(cfg, "sliding_window", None) is not None
        or getattr(trunk, "has_sliding_layers", False)
        or getattr(cfg, "output_attentions", False)
    ):
        return False
    return all(
        getattr(ly, "self_attn", None) is not None
        and getattr(ly.self_attn, "is_causal", False)
        and getattr(ly.self_attn, "config", None) is cfg
        for ly in layers
    )


def _stream_load_quantized_trunk(
    snapshot_dir: Path,
    *,
    load_in_4bit: bool,
    compute_dtype: torch.dtype,
    blocksize: int,
    lora_r: int,
    lora_alpha: float,
    lora_dropout: float,
    lora_moe_experts: bool,
    use_rslora: bool,
    device: torch.device,
) -> nn.Module:
    """Instantiate an HF trunk on `meta` and stream-quantize safetensors weights onto `device`."""
    from transformers import AutoConfig, AutoModel

    cfg = AutoConfig.from_pretrained(str(snapshot_dir), local_files_only=True)
    if hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    with torch.device("meta"):
        trunk = AutoModel.from_config(cfg)

    ckpt_map = _resolve_safetensors_map(snapshot_dir)
    open_handles: dict[Path, Any] = {}

    def get_handle(path: Path) -> Any:
        h = open_handles.get(path)
        if h is None:
            h = safe_open(str(path), framework="pt", device="cpu")
            open_handles[path] = h
        return h

    def read_tensor(ckpt_key: str) -> Tensor:
        return get_handle(ckpt_map[ckpt_key]).get_tensor(ckpt_key)

    expert_rank = lora_r if lora_moe_experts else 0

    try:
        # 1. Replace 3D fused MoE expert modules and stream expert weights one expert at a time (< 16 MiB RAM).
        moe_Replacements: list[tuple[str, nn.Module, str, nn.Module]] = []
        for mod_name, mod in trunk.named_modules():
            if is_hf_3d_experts_module(mod):
                parent_path, _, attr = mod_name.rpartition(".")
                parent = trunk.get_submodule(parent_path) if parent_path else trunk
                moe_Replacements.append((mod_name, parent, attr, mod))

        for mod_name, parent, attr, raw_experts in moe_Replacements:
            wrapped_exp = MoeExpertsLoRA.from_hf_experts(
                raw_experts,
                load_in_4bit=load_in_4bit,
                blocksize=blocksize,
                compute_dtype=compute_dtype,
                rank=expert_rank,
                alpha=lora_alpha,
                dropout=lora_dropout,
                use_rslora=use_rslora,
                device=device,
            )
            fused_gu_key = _match_ckpt_key(f"{mod_name}.gate_up_proj", ckpt_map)
            fused_dn_key = _match_ckpt_key(f"{mod_name}.down_proj", ckpt_map)
            if fused_gu_key is not None and fused_dn_key is not None:
                gu_slice = get_handle(ckpt_map[fused_gu_key]).get_slice(fused_gu_key)
                dn_slice = get_handle(ckpt_map[fused_dn_key]).get_slice(fused_dn_key)
                for e in range(wrapped_exp.num_experts):
                    wrapped_exp.set_expert_weights(e, gu_slice[e], dn_slice[e])
            else:
                for e in range(wrapped_exp.num_experts):
                    g_key = _match_ckpt_key(f"{mod_name}.{e}.gate_proj.weight", ckpt_map)
                    u_key = _match_ckpt_key(f"{mod_name}.{e}.up_proj.weight", ckpt_map)
                    d_key = _match_ckpt_key(f"{mod_name}.{e}.down_proj.weight", ckpt_map)
                    if g_key is None or u_key is None or d_key is None:
                        raise KeyError(
                            f"Missing MoE expert {e} weights for {mod_name} in {snapshot_dir}"
                        )
                    gu_2d = torch.cat((read_tensor(g_key), read_tensor(u_key)), dim=0)
                    dn_2d = read_tensor(d_key)
                    wrapped_exp.set_expert_weights(e, gu_2d, dn_2d)
                    del gu_2d, dn_2d
            setattr(parent, attr, wrapped_exp)

        # 2. Replace 2D trunk nn.Linear projections (excluding MoE routers, which stay unquantized in compute_dtype).
        lin_replacements: list[tuple[str, nn.Module, str, nn.Linear]] = []
        for mod_name, mod in trunk.named_modules():
            if isinstance(mod, nn.Linear) and not _is_router_module(mod_name):
                parent_path, _, attr = mod_name.rpartition(".")
                parent = trunk.get_submodule(parent_path) if parent_path else trunk
                lin_replacements.append((mod_name, parent, attr, mod))

        for mod_name, parent, attr, lin in lin_replacements:
            w_key = _match_ckpt_key(f"{mod_name}.weight", ckpt_map)
            if w_key is None:
                raise KeyError(f"Missing linear weight {mod_name}.weight in {snapshot_dir}")
            b_key = _match_ckpt_key(f"{mod_name}.bias", ckpt_map)
            w_val = read_tensor(w_key)
            b_val = read_tensor(b_key) if (lin.bias is not None and b_key is not None) else None
            if load_in_4bit:
                new_lin: nn.Module = make_4bit_linear(
                    w_val, b_val, compute_dtype=compute_dtype, blocksize=blocksize, device=device
                )
            else:
                dense_lin = nn.Linear(
                    lin.in_features,
                    lin.out_features,
                    bias=b_val is not None,
                    device=device,
                    dtype=compute_dtype,
                )
                dense_lin.weight.data.copy_(w_val.to(device=device, dtype=compute_dtype))
                if b_val is not None and dense_lin.bias is not None:
                    dense_lin.bias.data.copy_(b_val.to(device=device, dtype=compute_dtype))
                dense_lin.requires_grad_(False)
                new_lin = dense_lin
            setattr(parent, attr, new_lin)
            del w_val, b_val

        # 3. Materialize remaining unquantized trunk parameters (embeddings, RMSNorm/LayerNorm, MoE routers) & buffers.
        for mod_name, mod in trunk.named_modules():
            for p_name, param in list(mod.named_parameters(recurse=False)):
                if not param.is_meta:
                    continue
                full_name = f"{mod_name}.{p_name}" if mod_name else p_name
                c_key = _match_ckpt_key(full_name, ckpt_map)
                if c_key is None:
                    raise KeyError(f"Missing parameter {full_name} in {snapshot_dir}")
                t_val = read_tensor(c_key).to(device=device, dtype=compute_dtype).contiguous()
                setattr(mod, p_name, nn.Parameter(t_val, requires_grad=False))

            for b_name, buf in list(mod.named_buffers(recurse=False)):
                if not buf.is_meta:
                    continue
                full_name = f"{mod_name}.{b_name}" if mod_name else b_name
                c_key = _match_ckpt_key(full_name, ckpt_map)
                if c_key is not None:
                    b_val = read_tensor(c_key).to(device=device)
                    if b_val.is_floating_point():
                        b_val = b_val.to(dtype=compute_dtype)
                    mod.register_buffer(b_name, b_val.contiguous())
    finally:
        open_handles.clear()

    _reinit_meta_buffer_submodules(trunk, cfg, device)

    meta_params = [n for n, p in trunk.named_parameters() if p.is_meta]
    meta_bufs = [n for n, b in trunk.named_buffers() if b.is_meta]
    if meta_params or meta_bufs:
        raise RuntimeError(f"Unmaterialized meta tensors after streaming load: params={meta_params} bufs={meta_bufs}")

    return trunk


def _inject_2d_lora_adapters(
    trunk: nn.Module,
    *,
    lora_r: int,
    lora_alpha: float,
    lora_dropout: float,
    lora_targets: Sequence[str] | str,
    use_rslora: bool,
    use_dora: bool,
) -> int:
    """Inject FP32-master `LoRALinear` onto 2D trunk projections (both `nn.Linear` and `QuantizedLinear4bit`)."""
    if lora_r <= 0:
        return 0
    from myron.adapters.lora import matches_lora_target
    from myron.hf import _canonical_lora_target_name

    # Freeze non-MoE-expert parameters first while preserving already-created MoeExpertsLoRA FP32 adapters.
    moe_lora_params = {
        id(p)
        for m in trunk.modules()
        if isinstance(m, MoeExpertsLoRA)
        for p in (m.gate_up_lora_a, m.gate_up_lora_b, m.down_lora_a, m.down_lora_b)
        if p is not None
    }
    for p in trunk.parameters():
        if id(p) not in moe_lora_params:
            p.requires_grad_(False)

    is_all = lora_targets == "all-linear"
    replacements: list[tuple[nn.Module, str, nn.Module]] = []
    for name, mod in trunk.named_modules():
        if isinstance(mod, LoRALinear) or _is_router_module(name):
            continue
        if isinstance(mod, (nn.Linear, QuantizedLinear4bit)):
            t_name = _canonical_lora_target_name(name)
            if is_all or matches_lora_target(name, lora_targets) or matches_lora_target(t_name, lora_targets):
                parent_path, _, attr = name.rpartition(".")
                parent = trunk.get_submodule(parent_path) if parent_path else trunk
                replacements.append((parent, attr, mod))

    for parent, attr, lin in replacements:
        setattr(
            parent,
            attr,
            LoRALinear(
                lin,  # type: ignore[arg-type]
                rank=lora_r,
                alpha=lora_alpha,
                dropout=lora_dropout,
                use_rslora=use_rslora,
                use_dora=use_dora,
            ),
        )
    return len(replacements)


def wrap_hf_signature_backbone(
    backbone: nn.Module,
    *,
    load_in_4bit: bool = False,
    compute_dtype: torch.dtype = torch.bfloat16,
    blocksize: int = 64,
    lora_r: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.05,
    lora_targets: Sequence[str] | str = "all-linear",
    lora_moe_experts: bool = True,
    use_rslora: bool = False,
    use_dora: bool = False,
    gradient_checkpointing: bool = True,
    device: torch.device | str | None = None,
) -> nn.Module:
    """Adapt an already-instantiated HF trunk (dense or sparse MoE) with optional NF4 + FP32-master LoRA."""
    dev = (
        torch.device(device)
        if device is not None
        else next(backbone.parameters(), torch.empty(0)).device
    )
    expert_rank = lora_r if lora_moe_experts else 0

    moe_list: list[tuple[nn.Module, str, nn.Module]] = []
    for name, mod in backbone.named_modules():
        if is_hf_3d_experts_module(mod):
            parent_path, _, attr = name.rpartition(".")
            parent = backbone.get_submodule(parent_path) if parent_path else backbone
            moe_list.append((parent, attr, mod))
    for parent, attr, raw_exp in moe_list:
        setattr(
            parent,
            attr,
            MoeExpertsLoRA.from_hf_experts(
                raw_exp,
                load_in_4bit=load_in_4bit,
                blocksize=blocksize,
                compute_dtype=compute_dtype,
                rank=expert_rank,
                alpha=lora_alpha,
                dropout=lora_dropout,
                use_rslora=use_rslora,
                device=dev,
            ),
        )

    if load_in_4bit:
        lin_list: list[tuple[nn.Module, str, nn.Linear]] = []
        for name, mod in backbone.named_modules():
            if isinstance(mod, nn.Linear) and not _is_router_module(name):
                parent_path, _, attr = name.rpartition(".")
                parent = backbone.get_submodule(parent_path) if parent_path else backbone
                lin_list.append((parent, attr, mod))
        for parent, attr, lin in lin_list:
            setattr(
                parent,
                attr,
                make_4bit_linear(
                    lin.weight.data,
                    lin.bias.data if lin.bias is not None else None,
                    compute_dtype=compute_dtype,
                    blocksize=blocksize,
                    device=dev,
                ),
            )

    moe_owned = {
        id(p)
        for m in backbone.modules()
        if isinstance(m, (MoeExpertsLoRA, QuantizedLinear4bit))
        for p in m.parameters()
    }
    for name, mod in backbone.named_modules():
        for p_name, p in list(mod.named_parameters(recurse=False)):
            if id(p) in moe_owned or p.dtype == torch.uint8:
                continue
            setattr(mod, p_name, nn.Parameter(p.data.to(device=dev, dtype=compute_dtype), requires_grad=False))
        for b_name, b in list(mod.named_buffers(recurse=False)):
            b_new = b.to(device=dev)
            if b_new.is_floating_point() and "inv_freq" not in b_name:
                b_new = b_new.to(dtype=compute_dtype)
            mod.register_buffer(b_name, b_new)

    _inject_2d_lora_adapters(
        backbone,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        lora_targets=lora_targets,
        use_rslora=use_rslora,
        use_dora=use_dora,
    )

    cfg = getattr(backbone, "config", None)
    if cfg is not None and hasattr(cfg, "use_cache"):
        cfg.use_cache = False
    if gradient_checkpointing:
        if hasattr(backbone, "activation_checkpointing_enable"):
            backbone.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        elif hasattr(backbone, "gradient_checkpointing_enable"):
            backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return backbone


def load_hf_signature_classifier(
    model_or_id: str | Path | nn.Module,
    *,
    n_target_classes: int = 18,
    n_sibling_classes: int = 0,
    depths: Sequence[int] | int = 6,
    load_in_4bit: bool = True,
    compute_dtype: torch.dtype | None = None,
    blocksize: int = 64,
    lora_r: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.05,
    lora_targets: Sequence[str] | str = "all-linear",
    lora_moe_experts: bool = True,
    use_rslora: bool = False,
    use_dora: bool = False,
    sig_dim: int = 384,
    prompt_dim: int = 256,
    sub_centers: int = 3,
    drop_first_token: bool = True,
    head_dropout: float = 0.10,
    gradient_checkpointing: bool = True,
    packed_varlen: bool | None = None,
    max_chunks: int = 3,
    min_saved_fraction: float = 0.15,
    selective_hidden_states: bool = True,
    device: torch.device | str | None = None,
    revision: str | None = None,
    local_files_only: bool = False,
) -> OrthogonalSignatureClassifier:
    """Turnkey Dense & Sparse-MoE QLoRA / BF16-LoRA `OrthogonalSignatureClassifier` builder.

    `packed_varlen=None` packs training batches only on the trunks in `signature_varlen.PACKED_VARLEN_TRUNKS`, where
    the packed and the padded forward were checked to agree; `True` on any other trunk is an error.
    """
    from myron.recipes.orthogonal_signature import OrthogonalSignatureClassifier
    from myron.recipes.signature_batching import SignatureBatching

    if device is None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    if compute_dtype is None:
        eff_dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    else:
        eff_dtype = compute_dtype

    if isinstance(model_or_id, nn.Module):
        trunk = wrap_hf_signature_backbone(
            model_or_id,
            load_in_4bit=load_in_4bit,
            compute_dtype=eff_dtype,
            blocksize=blocksize,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lora_targets=lora_targets,
            lora_moe_experts=lora_moe_experts,
            use_rslora=use_rslora,
            use_dora=use_dora,
            gradient_checkpointing=gradient_checkpointing,
            device=dev,
        )
    else:
        path_cand = Path(model_or_id)
        if path_cand.is_dir():
            snap_dir = path_cand
        else:
            from huggingface_hub import snapshot_download

            snap_dir = Path(
                snapshot_download(
                    str(model_or_id),
                    revision=revision,
                    local_files_only=local_files_only,
                    ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
                )
            )
        trunk = _stream_load_quantized_trunk(
            snap_dir,
            load_in_4bit=load_in_4bit,
            compute_dtype=eff_dtype,
            blocksize=blocksize,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lora_moe_experts=lora_moe_experts,
            use_rslora=use_rslora,
            device=dev,
        )
        _inject_2d_lora_adapters(
            trunk,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            lora_targets=lora_targets,
            use_rslora=use_rslora,
            use_dora=use_dora,
        )
        if gradient_checkpointing:
            if hasattr(trunk, "activation_checkpointing_enable"):
                trunk.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
            elif hasattr(trunk, "gradient_checkpointing_enable"):
                trunk.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    cfg = trunk.config
    hidden_size = int(cfg.hidden_size)
    num_layers = int(cfg.num_hidden_layers)
    if isinstance(depths, int):
        if depths < 1:
            raise ValueError("depths count must be >= 1")
        resolved_depths = tuple(
            sorted({round(x) for x in np.linspace(max(1, num_layers // max(1, depths)), num_layers, depths)})
        )
    else:
        resolved_depths = tuple(int(d) for d in depths)

    use_varlen = packed_varlen is not False and _supports_packed_varlen(trunk)
    if packed_varlen and not use_varlen:
        raise ValueError(
            f"packed_varlen=True is not supported on this {type(trunk).__name__}: packed attention is plain causal "
            "attention without dropout or a sliding window, on the trunks in signature_varlen.PACKED_VARLEN_TRUNKS"
        )
    use_bf16_amp = eff_dtype == torch.bfloat16
    if use_varlen:
        batch_policy = SignatureBatching(
            max_chunks=1,
            min_saved_fraction=min_saved_fraction,
            backbone_bf16=use_bf16_amp,
            packed_varlen=True,
        )
    else:
        batch_policy = SignatureBatching(
            max_chunks=max_chunks,
            min_saved_fraction=min_saved_fraction,
            backbone_bf16=use_bf16_amp,
            packed_varlen=False,
        )

    clf = OrthogonalSignatureClassifier(
        backbone=trunk,
        hidden_size=hidden_size,
        depths=resolved_depths,
        n_target_classes=n_target_classes,
        n_sibling_classes=n_sibling_classes,
        sig_dim=sig_dim,
        prompt_dim=prompt_dim,
        sub_centers=sub_centers,
        drop_first_token=drop_first_token,
        dropout=head_dropout,
        training_batching=batch_policy,
        selective_hidden_states=selective_hidden_states,
    )
    clf.readout.to(dev)
    clf.head.to(dev)
    return clf


def save_signature_pretrained(
    classifier: OrthogonalSignatureClassifier,
    out_dir: str | Path,
    *,
    base_model_name_or_path: str = "",
) -> Path:
    """Atomically save 2D PEFT LoRA, 3D MoE expert LoRA, and FP32 readout/orthogonal head weights."""
    from myron.hf import save_peft_pretrained

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    has_2d_lora = any(isinstance(m, LoRALinear) for m in classifier.backbone.modules())
    if has_2d_lora:
        save_peft_pretrained(
            classifier.backbone,
            dest,
            base_model_name_or_path=base_model_name_or_path,
            save_dtype=torch.float32,
        )

    moe_tensors: dict[str, Tensor] = {}
    for mod_name, mod in classifier.backbone.named_modules():
        if isinstance(mod, MoeExpertsLoRA) and mod.rank > 0:
            for attr in ("gate_up_lora_a", "gate_up_lora_b", "down_lora_a", "down_lora_b"):
                p = getattr(mod, attr)
                if isinstance(p, Tensor):
                    moe_tensors[f"{mod_name}.{attr}"] = p.detach().cpu().float().contiguous()
    if moe_tensors:
        save_file(moe_tensors, str(dest / "moe_experts_lora.safetensors"))

    head_tensors: dict[str, Tensor] = {}
    for prefix, sub in (("readout", classifier.readout), ("head", classifier.head)):
        for k, v in sub.state_dict().items():
            head_tensors[f"{prefix}.{k}"] = v.detach().cpu().float().contiguous()
    save_file(head_tensors, str(dest / "signature_head.safetensors"))
    return dest


def load_signature_pretrained(
    classifier: OrthogonalSignatureClassifier,
    adapter_dir: str | Path,
) -> int:
    """Restore 2D PEFT LoRA, 3D MoE expert LoRA, and FP32 readout/orthogonal head weights."""
    from myron.hf import load_peft_pretrained

    adir = Path(adapter_dir)
    loaded = 0
    if (adir / "adapter_model.safetensors").is_file():
        loaded += load_peft_pretrained(classifier.backbone, adir, trunk=classifier.backbone)

    moe_path = adir / "moe_experts_lora.safetensors"
    if moe_path.is_file():
        moe_sd = load_file(str(moe_path), device="cpu")
        params = dict(classifier.backbone.named_parameters())
        with torch.no_grad():
            for k, v in moe_sd.items():
                if k not in params:
                    raise KeyError(f"Unexpected MoE expert LoRA key {k} in {moe_path}")
                params[k].copy_(v.to(device=params[k].device, dtype=params[k].dtype))
                loaded += 1

    head_path = adir / "signature_head.safetensors"
    if not head_path.is_file():
        raise FileNotFoundError(f"Expected signature_head.safetensors in {adir}")
    head_sd = load_file(str(head_path), device="cpu")
    readout_sd = {k.removeprefix("readout."): v for k, v in head_sd.items() if k.startswith("readout.")}
    ortho_sd = {k.removeprefix("head."): v for k, v in head_sd.items() if k.startswith("head.")}
    classifier.readout.load_state_dict(readout_sd, strict=True)
    classifier.head.load_state_dict(ortho_sd, strict=True)
    loaded += len(readout_sd) + len(ortho_sd)
    return loaded
