"""LoRA / RsLoRA / DoRA linear adapters with zero-VRAM disable_adapters() context manager."""

from __future__ import annotations

import contextlib
import math
import re
from typing import Iterable, Iterator, Mapping, Sequence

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


class _LoRAEpilogue(torch.autograd.Function):
    """base_out += x A^T (s B)^T inside the GEMM (beta = 1), in place on the base output.

    The scaling lands on the small [out, r] matrix, so no full-size [tokens, out] scale or add runs in forward or
    backward; the base output's gradient passes straight through. `base_out` must not be saved by the base layer's
    backward (true for a frozen linear); mark_dirty makes autograd raise if it was.
    """

    @staticmethod
    def forward(ctx, x: Tensor, base_out: Tensor, lora_a: Tensor, lora_b: Tensor, scaling: float) -> Tensor:
        a = lora_a.to(dtype=x.dtype)
        b_s = (lora_b * scaling).to(dtype=x.dtype)
        x2 = x.reshape(-1, x.shape[-1])
        h = x2 @ a.t()
        base_out.view(-1, base_out.shape[-1]).addmm_(h, b_s.t())
        ctx.mark_dirty(base_out)
        ctx.save_for_backward(x2, h, a, b_s)
        ctx.scaling = scaling
        ctx.x_shape = x.shape
        ctx.param_dtypes = (lora_a.dtype, lora_b.dtype)
        return base_out

    @staticmethod
    def backward(ctx, g: Tensor):  # type: ignore[override]
        x2, h, a, b_s = ctx.saved_tensors
        g2 = g.reshape(-1, g.shape[-1]).to(dtype=x2.dtype)
        g_h = g2 @ b_s
        grad_x = (g_h @ a).view(ctx.x_shape) if ctx.needs_input_grad[0] else None
        grad_a = (g_h.t() @ x2).to(dtype=ctx.param_dtypes[0]) if ctx.needs_input_grad[2] else None
        grad_b = (g2.t() @ h).to(dtype=ctx.param_dtypes[1]) * ctx.scaling if ctx.needs_input_grad[3] else None
        return grad_x, (g if ctx.needs_input_grad[1] else None), grad_a, grad_b, None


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
        if not self.use_dora and base_out.dtype == x_d.dtype and base_out.is_contiguous():
            if not torch.is_grad_enabled():
                a = self.lora_a.to(dtype=x_d.dtype)
                b_s = (self.lora_b * self.scaling).to(dtype=x_d.dtype)
                base_out.view(-1, base_out.shape[-1]).addmm_(x_d.reshape(-1, x_d.shape[-1]) @ a.t(), b_s.t())
                return base_out
            return _LoRAEpilogue.apply(x_d, base_out, self.lora_a, self.lora_b, self.scaling)
        a_cast = self.lora_a.to(dtype=x_d.dtype)
        b_cast = self.lora_b.to(dtype=x_d.dtype)
        delta = F.linear(F.linear(x_d, a_cast), b_cast) * self.scaling
        if not self.use_dora:
            return base_out + delta.to(base_out.dtype)

        # DoRA (Liu et al., ICML 2024 Sec. 4.2 & PEFT DoraLinearLayer): detach ||W_0 + s B A||_2 so
        # [D_out, D_in] is never retained on the autograd tape, preserving LoRA-level VRAM on 7B+ models.
        with torch.no_grad():
            w_base = _materialize_base_weight_fp32(self.base)
            w_eff = w_base + self.delta_weight(dtype=torch.float32).detach()
            weight_norm = w_eff.norm(p=2, dim=1).clamp(min=1e-8)
        mag_norm_scale = (self.dora_m / weight_norm).to(dtype=base_out.dtype)
        if self.training and not isinstance(self.drop, nn.Identity):
            # PEFT DoraLinearVariant with active dropout: the magnitude correction acts on W_0 drop(x),
            # not on the undropped base output: base(x) + (m/n - 1) W_0 drop(x) + (m/n) s B A drop(x).
            base_drop = F.linear(x_d, w_base.to(dtype=x_d.dtype)).to(base_out.dtype)
            return base_out + (mag_norm_scale - 1.0) * base_drop + mag_norm_scale * delta.to(base_out.dtype)
        if self.base.bias is not None:
            base_no_bias = base_out - self.base.bias.to(base_out.dtype)
            return mag_norm_scale * (base_no_bias + delta.to(base_out.dtype)) + self.base.bias.to(base_out.dtype)
        return mag_norm_scale * (base_out + delta.to(base_out.dtype))

    @torch.no_grad()
    def reset_adapter(
        self,
        *,
        alpha: float,
        dropout: float,
        use_rslora: bool,
        use_dora: bool,
    ) -> None:
        """Reconfigure this adapter in place (same rank) for a new adapter: scaling, dropout and DoRA state.

        Existing `lora_a` / `lora_b` parameter objects are kept so optimizers holding them stay valid; the
        caller overwrites their values. A newly enabled DoRA magnitude starts at the base row norms.
        """
        self.alpha = float(alpha)
        self.use_rslora = bool(use_rslora)
        self.scaling = self.alpha / (math.sqrt(self.rank) if self.use_rslora else float(self.rank))
        self.drop = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.drop.train(self.training)
        self.use_dora = bool(use_dora)
        if self.use_dora:
            if self.dora_m is None:
                col_norm = _materialize_base_weight_fp32(self.base).norm(p=2, dim=1)
                self.dora_m = nn.Parameter(col_norm.to(device=self.lora_a.device, dtype=torch.float32))
        else:
            self.dora_m = None


def get_pattern_key(pattern_keys: Iterable[str], key_to_match: str) -> str:
    r"""PEFT `get_pattern_key`: first pattern `p` with `re.match(rf"(.*\.)?({p})$", key)`, else the key itself."""
    for pat in pattern_keys:
        if re.match(rf"(.*\.)?({pat})$", key_to_match):
            return pat
    return key_to_match


def pattern_value(pattern: Mapping[str, float] | None, full_name: str, default: float) -> float:
    """PEFT `rank_pattern` / `alpha_pattern` lookup: `pattern.get(get_pattern_key(pattern, name), default)`."""
    if not pattern:
        return default
    return pattern.get(get_pattern_key(pattern.keys(), full_name), default)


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
    rank_pattern: Mapping[str, int] | None = None,
    alpha_pattern: Mapping[str, float] | None = None,
    name_prefix: str = "",
) -> int:
    """Replace matching nn.Linear modules in-place with LoRALinear and freeze all base parameters.

    `rank_pattern` / `alpha_pattern` override rank and alpha per module with PEFT's `get_pattern_key` matching
    on the module's full name (`name_prefix` + its name inside `model`).
    """
    for p in model.parameters():
        p.requires_grad_(False)

    replacements: list[tuple[nn.Module, str, nn.Linear, str]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and matches_lora_target(name, target_suffixes):
            if exclude_modules and matches_lora_target(name, exclude_modules):
                continue
            parent_path, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            full_name = f"{name_prefix}.{name}" if name_prefix and name else (name_prefix or name)
            replacements.append((parent, attr, mod, full_name))

    for parent, attr, lin, full_name in replacements:
        r_i = int(pattern_value(rank_pattern, full_name, rank))
        a_i = float(pattern_value(alpha_pattern, full_name, alpha))
        setattr(
            parent,
            attr,
            LoRALinear(
                lin,
                rank=r_i,
                alpha=a_i,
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


def _check_foldable(name: str, mod: LoRALinear) -> None:
    """Raise unless the base weight is the plain float [out_features, in_features] matrix the forward multiplies by."""
    base, w = mod.base, mod.base.weight
    if (
        w.dtype not in (torch.bfloat16, torch.float16, torch.float32, torch.float64)
        or tuple(w.shape) != (mod.out_features, mod.in_features)
        or callable(getattr(base, "dequantize_weight", None))
        or getattr(w, "quant_state", None) is not None
    ):
        raise TypeError(
            f"merged_lora cannot fold the adapter of {name!r} into its {type(base).__name__} base: the weight is stored "
            f"as {w.dtype} {tuple(w.shape)}, not as a float [{mod.out_features}, {mod.in_features}] matrix. Run the "
            "model with its adapters live, or load the base unquantized"
        )


@contextlib.contextmanager
def merged_lora(model: nn.Module) -> Iterator[None]:
    """Temporarily fold active LoRALinear / DoRA weights into base nn.Linear for fast KV-cached generation.

    Raises TypeError, before any module changes, when a base is quantized or packed. The merged matrix takes the
    place of the base parameter instead of being written into it: a weight tied to it (the input embedding) is not
    changed, and leaving the context, or a failure while folding, puts the original parameters back.
    """
    active = [(n, m) for n, m in model.named_modules() if isinstance(m, LoRALinear) and m.adapter_enabled]
    for name, mod in active:
        _check_foldable(name, mod)
    replaced: list[tuple[LoRALinear, nn.Parameter]] = []
    try:
        with torch.no_grad():
            for _, mod in active:
                base_w = mod.base.weight
                w_eff = base_w.detach().float() + mod.delta_weight(dtype=torch.float32)
                if mod.use_dora and mod.dora_m is not None:
                    norm = w_eff.norm(p=2, dim=1, keepdim=True).clamp(min=1e-8)
                    w_eff = mod.dora_m.detach().float().unsqueeze(1) * (w_eff / norm)
                merged = nn.Parameter(w_eff.to(dtype=base_w.dtype), requires_grad=False)
                replaced.append((mod, base_w))
                mod.base.weight = merged
                mod.adapter_enabled = False
        yield
    finally:
        for mod, base_w in replaced:
            mod.base.weight = base_w
            mod.adapter_enabled = True


def extract_trainable_state_dict(model: nn.Module) -> dict[str, Tensor]:
    """Return CPU state_dict containing only trainable parameters (e.g., LoRA/DoRA/Sidecar weights), and the buffer that
    names the rule of a signature readout: without it, the weights are taken for those of an older version."""
    keep = {name for name, p in model.named_parameters() if p.requires_grad}
    keep |= {name for name, _ in model.named_buffers() if name.rpartition(".")[2] == "first_token_of_row"}
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if k in keep}
