"""LoRA / RsLoRA / DoRA linear adapters with zero-VRAM disable_adapters() context manager."""

from __future__ import annotations

import contextlib
import math
import re
from typing import Iterator, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


def _materialize_base_weight_fp32(base: nn.Module) -> Tensor:
    """Return detached [out_features, in_features] FP32 base weights (supporting 4-bit quantized base layers)."""
    if callable(getattr(base, "dequantize_weight", None)):
        return base.dequantize_weight().detach().float()  # type: ignore[operator]
    w = base.weight
    qs = getattr(w, "quant_state", None)
    if qs is not None:
        import bitsandbytes.functional as bnb_F

        return bnb_F.dequantize_4bit(w.detach(), qs).float()
    return w.detach().float()


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with LoRA, RsLoRA (alpha / sqrt(r)), or DoRA magnitude scaling."""

    def __init__(
        self,
        base: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
        use_rslora: bool = False,
        use_dora: bool = False,
    ) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("LoRA rank must be >= 1")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)

        self.in_features = base.in_features
        self.out_features = base.out_features
        self.rank = rank
        self.alpha = float(alpha)
        self.use_rslora = use_rslora
        self.use_dora = use_dora
        self.scaling = self.alpha / (math.sqrt(rank) if use_rslora else float(rank))
        self.adapter_enabled = True

        dev = base.weight.device
        # Keep trainable adapter weights in fp32 so small LR updates (1e-5) never round away in bf16
        self.lora_a = nn.Parameter(torch.empty((rank, self.in_features), device=dev, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros((self.out_features, rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        if use_dora:
            with torch.no_grad():
                col_norm = _materialize_base_weight_fp32(base).norm(p=2, dim=1)
            self.dora_m = nn.Parameter(col_norm.to(device=dev, dtype=torch.float32))
        else:
            self.register_parameter("dora_m", None)

    def delta_weight(self, dtype: torch.dtype | None = None) -> Tensor:
        dw = (self.lora_b @ self.lora_a) * self.scaling
        return dw.to(dtype=dtype) if dtype is not None else dw

    def forward(self, x: Tensor) -> Tensor:
        base_out = self.base(x)
        if not self.adapter_enabled:
            return base_out

        # Cast tiny [rank, D] fp32 master adapter weights to x.dtype rather than casting giant [B, T, D] activations!
        x_d = self.drop(x)
        a_cast = self.lora_a.to(dtype=x_d.dtype)
        b_cast = self.lora_b.to(dtype=x_d.dtype)
        delta = F.linear(F.linear(x_d, a_cast), b_cast) * self.scaling
        if not self.use_dora:
            return base_out + delta.to(base_out.dtype)

        # DoRA (Liu et al., ICML 2024 Sec. 4.2 & PEFT DoraLinearLayer): detach ||W_0 + s B A||_2 so
        # [D_out, D_in] is never retained on the autograd tape, preserving LoRA-level VRAM on 7B+ models.
        with torch.no_grad():
            w_eff = _materialize_base_weight_fp32(self.base) + self.delta_weight(dtype=torch.float32).detach()
            weight_norm = w_eff.norm(p=2, dim=1).clamp(min=1e-8)
        mag_norm_scale = (self.dora_m / weight_norm).to(dtype=base_out.dtype)
        if self.base.bias is not None:
            base_no_bias = base_out - self.base.bias.to(base_out.dtype)
            return mag_norm_scale * (base_no_bias + delta.to(base_out.dtype)) + self.base.bias.to(base_out.dtype)
        return mag_norm_scale * (base_out + delta.to(base_out.dtype))


def matches_lora_target(mod_name: str, target_suffixes: Sequence[str] | str) -> bool:
    """Match module path using exact HuggingFace PEFT target semantics (dotted suffix or regex)."""
    if isinstance(target_suffixes, str):
        return bool(re.fullmatch(target_suffixes, mod_name) or re.search(target_suffixes, mod_name))
    for pat in target_suffixes:
        if not pat:
            continue
        if mod_name == pat or mod_name.endswith(f".{pat}"):
            return True
        if any(ch in pat for ch in "^$*+?[]()|\\") and (
            re.fullmatch(pat, mod_name) or re.search(pat, mod_name)
        ):
            return True
    return False


def inject_lora(
    model: nn.Module,
    target_suffixes: Sequence[str] | str = ("q_proj", "k_proj", "v_proj", "o_proj"),
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.0,
    use_rslora: bool = False,
    use_dora: bool = False,
    exclude_modules: Sequence[str] = (),
) -> int:
    """Replace matching nn.Linear modules in-place with LoRALinear and freeze all base parameters."""
    for p in model.parameters():
        p.requires_grad_(False)

    replacements: list[tuple[nn.Module, str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and matches_lora_target(name, target_suffixes):
            if exclude_modules and matches_lora_target(name, exclude_modules):
                continue
            parent_path, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            replacements.append((parent, attr, mod))

    for parent, attr, lin in replacements:
        setattr(
            parent,
            attr,
            LoRALinear(
                lin,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                use_rslora=use_rslora,
                use_dora=use_dora,
            ),
        )
    return len(replacements)


@contextlib.contextmanager
def disable_adapters(model: nn.Module) -> Iterator[None]:
    """Zero-VRAM teacher / reference pass reusing frozen base weights in-place."""
    toggled: list[tuple[nn.Module, bool]] = []
    for mod in model.modules():
        if hasattr(mod, "adapter_enabled"):
            prev = bool(getattr(mod, "adapter_enabled"))
            toggled.append((mod, prev))
            setattr(mod, "adapter_enabled", False)
    try:
        yield
    finally:
        for mod, prev in toggled:
            setattr(mod, "adapter_enabled", prev)


@contextlib.contextmanager
def merged_lora(model: nn.Module) -> Iterator[None]:
    """Temporarily fold active LoRALinear / DoRA weights into base nn.Linear for fast KV-cached generation."""
    saved: list[tuple[LoRALinear, Tensor, bool]] = []
    with torch.no_grad():
        for mod in model.modules():
            if isinstance(mod, LoRALinear) and mod.adapter_enabled:
                orig_w = mod.base.weight.data.detach().clone()
                saved.append((mod, orig_w, mod.adapter_enabled))
                w_eff = mod.base.weight.detach().float() + mod.delta_weight(dtype=torch.float32)
                if mod.use_dora and mod.dora_m is not None:
                    norm = w_eff.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8)
                    w_eff = mod.dora_m.detach().float().unsqueeze(1) * (w_eff / norm)
                mod.base.weight.data.copy_(w_eff.to(dtype=mod.base.weight.dtype))
                mod.adapter_enabled = False
    try:
        yield
    finally:
        with torch.no_grad():
            for mod, orig_w, prev_en in saved:
                mod.base.weight.data.copy_(orig_w)
                mod.adapter_enabled = prev_en


def extract_trainable_state_dict(model: nn.Module) -> dict[str, Tensor]:
    """Return CPU state_dict containing only trainable parameters (e.g., LoRA/DoRA/Sidecar weights)."""
    trainable_keys = {name for name, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in trainable_keys}
