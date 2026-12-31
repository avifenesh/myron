"""Turnkey HuggingFace CausalLM & bidirectional PEFT / vLLM / SGLang interoperability bridge."""

from __future__ import annotations

import gc
import inspect
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import Tensor

from myron.adapters.lora import LoRALinear, inject_lora, matches_lora_target, merged_lora, pattern_value
from myron.adapters.moe_qlora import _kept_in_fp32, _why_no_lora
from myron.adapters.sidecars import DeltaSidecar

DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "qkv_proj",
    "gate_up_proj",
    "c_attn",
    "c_proj",
    "query_key_value",
    "dense",
    "dense_h_to_4h",
    "dense_4h_to_h",
    "fc1",
    "fc2",
)


@dataclass
class WrappedCausalLM:
    """Zero-glue wrapper exposing separated `(model, backbone_fn, lm_head_weight)` + PEFT I/O."""

    model: nn.Module
    trunk: nn.Module
    backbone_fn: Callable[..., Tensor]
    lm_head_weight: Tensor
    tokenizer: Any | None = None
    base_model_id: str = ""
    trainable_params: int = 0
    split_parity_max_err: float = 0.0
    logit_softcap: float | None = None
    hub_kernels: bool = False
    checkpointed_layers: int = 0

    def as_builder(self) -> Callable[[], tuple[nn.Module, Callable[..., Tensor], Tensor]]:
        """Return a `model_builder` closure directly consumable by any Myron `TaskRecipe`."""
        return lambda: (self.model, self.backbone_fn, self.lm_head_weight)

    def save_peft_pretrained(
        self,
        out_dir: str | Path,
        save_dtype: torch.dtype = torch.float32,
        base_model_name_or_path: str | None = None,
    ) -> Path:
        return save_peft_pretrained(
            self.model,
            out_dir=out_dir,
            base_model_name_or_path=base_model_name_or_path or self.base_model_id,
            save_dtype=save_dtype,
        )

    def load_peft_pretrained(self, adapter_dir: str | Path) -> int:
        loaded = load_peft_pretrained(self.model, adapter_dir=adapter_dir, trunk=self.trunk)
        # A `modules_to_save` lm_head gets its own trainable weight; keep the split head pointing at the live one.
        _, head_linear = discover_hf_trunk_and_head(self.model)
        self.lm_head_weight = head_linear.weight
        self.trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return loaded

    def merge_and_save_pretrained(self, out_dir: str | Path) -> Path:
        return merge_and_save_pretrained(self.model, out_dir=out_dir, tokenizer=self.tokenizer)


def discover_hf_trunk_and_head(model: nn.Module) -> tuple[nn.Module, nn.Linear]:
    """Auto-discover `(transformer_trunk, lm_head_linear)` across Qwen, Llama, Gemma, Mistral, GPT-2, Pythia, Phi, and VLM text trunks."""
    head_mod: nn.Module | None = None
    if hasattr(model, "get_output_embeddings") and callable(getattr(model, "get_output_embeddings")):
        cand_h = model.get_output_embeddings()
        if isinstance(cand_h, nn.Linear):
            head_mod = cand_h
    if head_mod is None:
        for h_attr in ("lm_head", "embed_out", "head", "output_layer"):
            cand_h = getattr(model, h_attr, None)
            if isinstance(cand_h, nn.Linear):
                head_mod = cand_h
                break
    # Check nested `language_model` on multimodal / VLM conditional generation wrappers
    if head_mod is None and hasattr(model, "language_model"):
        lm_sub = getattr(model, "language_model")
        return discover_hf_trunk_and_head(lm_sub)

    if not isinstance(head_mod, nn.Linear):
        raise ValueError(
            f"Could not auto-discover nn.Linear classifier head on {type(model).__name__}; "
            "pass an explicit `(model, backbone_fn, lm_head_weight)` builder."
        )

    trunk_mod: nn.Module | None = None
    for t_attr in ("model", "transformer", "gpt_neox", "backbone", "decoder"):
        cand_t = getattr(model, t_attr, None)
        if isinstance(cand_t, nn.Module) and cand_t is not head_mod:
            trunk_mod = cand_t
            break

    if trunk_mod is None:
        if callable(getattr(model, "backbone", None)):
            # Custom lightweight module exposing `.backbone(ids)` method and `.head` Linear
            trunk_mod = model
        else:
            raise ValueError(
                f"Could not auto-discover transformer trunk (.model / .transformer / .gpt_neox) on {type(model).__name__}."
            )

    return trunk_mod, head_mod


def extract_model_logit_softcap(model: nn.Module) -> float | None:
    """Read `final_logit_softcapping` from top-level `config` or nested VLM `config.text_config` (Gemma-2, Inkling-2)."""
    cfg = getattr(model, "config", None)
    for c_obj in (cfg, getattr(cfg, "text_config", None)):
        if c_obj is None:
            continue
        sc = getattr(c_obj, "final_logit_softcapping", None)
        if sc is not None and float(sc) > 0.0:
            return float(sc)
    return None


def _resolve_lora_text_root(trunk: nn.Module) -> nn.Module:
    """On multimodal VLM trunks (e.g. Gemma3Model, Qwen2_5_VLModel, Inkling2LoopModel), scope LoRA injection to `.language_model` / `.llm`."""
    for attr in ("language_model", "llm"):
        lm_sub = getattr(trunk, attr, None)
        if isinstance(lm_sub, nn.Module):
            return lm_sub
    return trunk


def _canonical_lora_target_name(mod_name: str) -> str:
    """Derive PEFT-compatible target suffix (preserving parent on generic `.linear` wrapper modules such as Inkling-2 `q_proj.linear`)."""
    parts = mod_name.split(".")
    leaf = parts[-1]
    if leaf in ("linear", "proj", "fc", "dense") and len(parts) >= 2 and not parts[-2].isdigit():
        return f"{parts[-2]}.{leaf}"
    return leaf


def _discover_all_linear_leaf_names(
    trunk: nn.Module,
    exclude_Module: nn.Module | None = None,
) -> tuple[str, ...]:
    """Collect all linear projection target suffixes inside text trunk (excluding MoE routers, vision towers, & heads)."""
    scan_root = _resolve_lora_text_root(trunk)
    banned = {"gate", "router", "lm_head", "embed_out", "head", "mm_input_projection_weight"}
    leaves: list[str] = []
    for name, mod in scan_root.named_modules():
        if mod is exclude_Module or not isinstance(mod, nn.Linear):
            continue
        parts = name.split(".")
        leaf = parts[-1]
        parent = parts[-2] if len(parts) >= 2 else ""
        if leaf in banned or parent in banned:
            continue
        target_name = _canonical_lora_target_name(name)
        if target_name not in leaves:
            leaves.append(target_name)
    return tuple(leaves) if leaves else DEFAULT_LORA_TARGETS


def _from_pretrained_with_attn_fallback(loader: Any, model_id: str, kwargs: Mapping[str, Any]) -> nn.Module:
    eff_kw = dict(kwargs)
    auto_added_experts = False
    if "experts_implementation" not in eff_kw and torch.cuda.is_available() and hasattr(torch, "_grouped_mm"):
        eff_kw["experts_implementation"] = "auto"
        auto_added_experts = True

    while True:
        try:
            return loader.from_pretrained(model_id, **eff_kw)
        except TypeError as exc:
            if auto_added_experts and "experts_implementation" in str(exc):
                eff_kw.pop("experts_implementation", None)
                auto_added_experts = False
                continue
            raise
        except ValueError as exc:
            msg = str(exc)
            if auto_added_experts and "experts_implementation" in msg:
                eff_kw.pop("experts_implementation", None)
                auto_added_experts = False
                continue
            if (
                "does not support an attention implementation" in msg
                and eff_kw.get("attn_implementation") not in (None, "eager")
            ):
                eff_kw["attn_implementation"] = "eager"
                continue
            raise


def load_hf_causal_or_vlm_pretrained(model_id: str | Path, **kwargs: Any) -> nn.Module:
    """Load a HuggingFace causal LM or multimodal VLM (`Inkling-2`, `Qwen2.5-VL`, `Pixtral`, etc.) transparently."""
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM

    m_str = str(model_id)
    try:
        return _from_pretrained_with_attn_fallback(AutoModelForCausalLM, m_str, kwargs)
    except ValueError as exc:
        if "Unrecognized configuration class" not in str(exc):
            raise
        auto_vlm = getattr(transformers, "AutoModelForImageTextToText", None)
        if auto_vlm is not None:
            try:
                return _from_pretrained_with_attn_fallback(auto_vlm, m_str, kwargs)
            except ValueError as vlm_exc:
                if "Unrecognized configuration class" not in str(vlm_exc):
                    raise
        cfg = AutoConfig.from_pretrained(m_str)
        archs = getattr(cfg, "architectures", None) or []
        for arch_name in archs:
            cls = getattr(transformers, str(arch_name), None)
            if cls is not None and hasattr(cls, "from_pretrained"):
                return _from_pretrained_with_attn_fallback(cls, m_str, kwargs)
        raise


def wrap_hf_causal_lm(
    model_or_id: str | Path | nn.Module,
    *,
    lora_r: int = 16,
    lora_alpha: float = 32.0,
    lora_dropout: float = 0.0,
    lora_targets: Sequence[str] | str = "all-linear",
    use_rslora: bool = False,
    use_dora: bool = False,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str | None = None,
    attn_implementation: str | None = "sdpa",
    gradient_checkpointing: bool | float = True,
    verify_split: bool = True,
    load_tokenizer: bool = True,
    from_pretrained_kwargs: Mapping[str, Any] | None = None,
    lora_rank_pattern: Mapping[str, int] | None = None,
    lora_alpha_pattern: Mapping[str, float] | None = None,
) -> WrappedCausalLM:
    """Load or wrap any HuggingFace CausalLM/VLM, auto-split trunk vs `lm_head` for chunked-vocab kernels, verify split parity, and inject LoRA/RsLoRA/DoRA."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    tok = None
    base_model_id = ""
    if isinstance(model_or_id, (str, Path)):
        from transformers import AutoTokenizer

        base_model_id = str(model_or_id)
        if load_tokenizer:
            tok = AutoTokenizer.from_pretrained(base_model_id)
            if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
                tok.pad_token_id = tok.eos_token_id

        kw = dict(from_pretrained_kwargs or {})
        if attn_implementation is not None and "attn_implementation" not in kw:
            kw["attn_implementation"] = attn_implementation
        model = load_hf_causal_or_vlm_pretrained(base_model_id, dtype=dtype, **kw).to(device)
    else:
        if lora_r > 0 and any(isinstance(m, LoRALinear) for m in model_or_id.modules()):
            raise ValueError(
                "the model already carries LoRA adapters: new ones would train on top of them, and PEFT cannot load the "
                "nested export. Pass a freshly loaded model, or keep the first wrapper and give it another adapter with "
                "load_peft_pretrained()"
            )
        model = model_or_id.to(device)
        cfg = getattr(model, "config", None)
        base_model_id = str(getattr(cfg, "_name_or_path", "") or "")

    hub_kernels = bool(getattr(model, "use_kernels", False))
    if hub_kernels:
        # transformers swaps in Hub kernels (RMSNorm, SiLU-mul, rotary) when `kernels` is installed and
        # fetches the training-mode set at the first train(). Kernelize now so a kernel that cannot be
        # fetched (offline and not cached) fails at load, not after data preparation.
        was_train = model.training
        try:
            model.train()
        except ValueError as exc:
            raise RuntimeError(
                f"transformers Hub kernels could not be loaded for training ({exc}). Fetch them once online, "
                "or pass from_pretrained_kwargs={'use_kernels': False} for plain PyTorch layers (slower)."
            ) from exc
        model.train(was_train)

    trunk, head_linear = discover_hf_trunk_and_head(model)
    softcap = extract_model_logit_softcap(model)
    if head_linear.bias is not None and float(head_linear.bias.detach().abs().max().item()) > 0.0:
        raise ValueError("Classifier head has non-zero bias; chunked linear head kernels require bias-free lm_head.")

    backbone_method = getattr(model, "backbone", None) if trunk is model else None
    if not callable(backbone_method):
        backbone_method = None
    backbone_takes_mask = False
    if backbone_method is not None:
        try:
            bb_params = inspect.signature(backbone_method).parameters
        except (TypeError, ValueError):
            bb_params = {}
        backbone_takes_mask = "attention_mask" in bb_params or any(
            p.kind is inspect.Parameter.VAR_KEYWORD for p in bb_params.values()
        )

    def backbone_fn(input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        if backbone_method is not None:
            if attention_mask is not None:
                if backbone_takes_mask:
                    return backbone_method(input_ids, attention_mask=attention_mask)
                if not bool(attention_mask.bool().all().item()):
                    raise ValueError(
                        f"{type(model).__name__}.backbone() takes no attention_mask, but the mask has padded "
                        "positions; they would be attended. Add an attention_mask argument to backbone()."
                    )
            return backbone_method(input_ids)
        call_kw: dict[str, Any] = {"input_ids": input_ids}
        if attention_mask is not None:
            call_kw["attention_mask"] = attention_mask
        # Pass use_cache=False when supported by HF trunks so activation checkpointing never retains KV caches
        try:
            out = trunk(**call_kw, use_cache=False)
        except TypeError:
            out = trunk(**call_kw)
        if isinstance(out, Tensor):
            return out
        if hasattr(out, "last_hidden_state"):
            return out.last_hidden_state
        return out[0]

    # Pre-injection split parity self-check: guarantees `F.linear(backbone_fn(ids), lm_head.weight) == model(ids).logits`
    split_err = 0.0
    if verify_split:
        was_train = model.training
        model.eval()
        with torch.no_grad():
            vocab_n = int(head_linear.weight.shape[0])
            probe = torch.randint(0, max(2, min(vocab_n, 256)), (1, 4), device=device, dtype=torch.long)
            h_probe = backbone_fn(probe)
            z_split = F.linear(h_probe.to(head_linear.weight.dtype), head_linear.weight).float()
            if softcap is not None:
                z_split = torch.tanh(z_split / softcap) * softcap
            full_out = model(probe)
            z_full = full_out.logits if hasattr(full_out, "logits") else full_out
            split_err = float(torch.max(torch.abs(z_split - z_full.float())).item())
            tol = 5e-2 if {head_linear.weight.dtype, z_full.dtype} & {torch.bfloat16, torch.float16} else 1e-4
            if split_err > tol:
                raise RuntimeError(
                    f"wrap_hf_causal_lm split parity check failed (max_logit_err={split_err:.5f} > {tol}): "
                    f"{type(model).__name__} applies extra post-trunk transformations."
                )
        if was_train:
            model.train()

    model.requires_grad_(False)
    lora_root = _resolve_lora_text_root(trunk)
    if lora_r > 0:
        plain: list[str] = []
        if lora_targets == "all-linear":
            resolved_targets: Sequence[str] | str = _discover_all_linear_leaf_names(
                lora_root, exclude_Module=head_linear
            )
            in_fp32 = _kept_in_fp32(lora_root)
            linear = ((name, mod) for name, mod in lora_root.named_modules() if isinstance(mod, nn.Linear))
            plain = [name for name, mod in linear if _why_no_lora(name, mod, in_fp32)]
        elif isinstance(lora_targets, str):
            resolved_targets = lora_targets
        else:
            resolved_targets = tuple(lora_targets)
        n_inj = inject_lora(
            lora_root,
            target_suffixes=resolved_targets,
            rank=lora_r,
            alpha=lora_alpha,
            dropout=lora_dropout,
            use_rslora=use_rslora,
            use_dora=use_dora,
            exclude_modules=plain,
            rank_pattern=lora_rank_pattern,
            alpha_pattern=lora_alpha_pattern,
        )
        if n_inj == 0:
            raise ValueError(
                f"inject_lora matched 0 linear layers inside {type(lora_root).__name__} for targets={resolved_targets}"
            )

    if gradient_checkpointing:
        cfg_obj = getattr(model, "config", None)
        for c_sub in (cfg_obj, getattr(cfg_obj, "text_config", None)):
            if c_sub is not None and hasattr(c_sub, "use_cache"):
                c_sub.use_cache = False
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        elif hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    checkpointed_layers = _apply_checkpoint_fraction(model, gradient_checkpointing)

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return WrappedCausalLM(
        model=model,
        trunk=trunk,
        backbone_fn=backbone_fn,
        lm_head_weight=head_linear.weight,
        tokenizer=tok,
        base_model_id=base_model_id,
        trainable_params=n_trainable,
        split_parity_max_err=split_err,
        logit_softcap=softcap,
        hub_kernels=hub_kernels,
        checkpointed_layers=checkpointed_layers,
    )


def _checkpointing_layers(model: nn.Module) -> list[nn.Module]:
    from transformers.modeling_layers import GradientCheckpointingLayer

    return [m for m in model.modules() if isinstance(m, GradientCheckpointingLayer)]


def _checkpoint_evenly(layers: Sequence[nn.Module], count: int) -> None:
    """Turn activation checkpointing on for `count` evenly spread layers and off for the others."""
    on = {int(i * len(layers) / count) for i in range(count)} if count else set()
    for i, m in enumerate(layers):
        m.gradient_checkpointing = i in on


def checkpoint_every_layer(model: nn.Module) -> bool:
    """Turn activation checkpointing on for every decoder layer. False when it already was."""
    layers = _checkpointing_layers(model)
    changed = not all(m.gradient_checkpointing for m in layers)
    _checkpoint_evenly(layers, len(layers))
    return changed


def _apply_checkpoint_fraction(model: nn.Module, setting: bool | float) -> int:
    """Keep activation checkpointing on round(f * L) evenly spread decoder layers; return how many are on.

    `True` / `False` mean all / none. A float in [0, 1] trades memory for speed: an uncheckpointed layer keeps its
    activations and skips the backward-time recompute of its forward.
    """
    layers = _checkpointing_layers(model)
    on = [m for m in layers if m.gradient_checkpointing]
    if isinstance(setting, bool) or setting is None:
        return len(on) if setting else 0
    frac = float(setting)
    if not 0.0 <= frac <= 1.0:
        raise ValueError(f"gradient_checkpointing fraction must be in [0, 1], got {frac}")
    if on:
        _checkpoint_evenly(layers, round(frac * len(layers)))
    return sum(1 for m in layers if m.gradient_checkpointing)


def _largest_that_fits(fits: Callable[[int], bool], most: int) -> int:
    """The largest n in [0, most] that fits, trying `most` first. 0 is taken to fit and is not tried."""
    low, high, n = 0, most, most
    while low < high:
        if fits(n):
            low = n
        else:
            high = n - 1
        n = (low + high + 1) // 2
    return low


# Share of the available memory that the tries below leave alone. Training sees batches of many widths, and the allocator
# holds on to blocks of the earlier ones. With 14 GiB available, a Qwen3-1.7B adapter run without this share ran out of
# memory. With a twentieth or a tenth it did not, and a tenth costs 1% of the speed.
_SPARE_MEMORY = 0.1


def fit_activation_checkpointing(model: nn.Module, widest_step: Callable[[], None], device: torch.device) -> int:
    """Checkpoint only as many decoder layers as the available GPU memory requires, and return how many.

    A layer that keeps its activations skips a second forward during the backward pass, so training is fastest when no
    layer is checkpointed. `widest_step` runs the forward and backward of the largest micro-batch. It is tried for
    real, first with no layer checkpointed and then by bisection. A teacher server on the same card keeps what it
    holds. The tries leave no gradients and no random draws behind.
    """
    layers = _checkpointing_layers(model)
    if device.type != "cuda" or not all(m.gradient_checkpointing for m in layers):
        return sum(1 for m in layers if m.gradient_checkpointing)
    from myron.backends.torch_cuda.memory import available_share, is_out_of_memory, memory_limit

    # AdamW will hold two moments per trainable parameter during every backward pass but the first.
    moments = 2 * sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)

    def fits(kept: int) -> bool:
        _checkpoint_evenly(layers, len(layers) - kept)
        try:
            held = torch.empty(moments, dtype=torch.uint8, device=device)
            widest_step()
            del held
            fitted = True
        except RuntimeError as exc:
            if not is_out_of_memory(exc):
                raise
            fitted = False
        # The exception is gone here, and with it the frames that held the activations of a failed try.
        model.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        return fitted

    index = torch.cuda.current_device() if device.index is None else device.index
    share = available_share(index) * (1.0 - _SPARE_MEMORY)
    training = model.training
    with torch.random.fork_rng(devices=[index]), memory_limit(share, index):
        model.train()
        kept = _largest_that_fits(fits, len(layers))
    model.train(training)
    _checkpoint_evenly(layers, len(layers) - kept)
    torch.cuda.reset_peak_memory_stats(index)
    return len(layers) - kept


# Every file save_peft_pretrained can write, in the order a reader may see them change.
_PEFT_EXPORT_FILES = (
    "adapter_model.safetensors",
    "myron_sidecars.safetensors",
    "myron_meta.json",
    "adapter_config.json",
)


def save_peft_pretrained(
    model: nn.Module,
    out_dir: str | Path,
    *,
    base_model_name_or_path: str = "",
    save_dtype: torch.dtype = torch.float32,
    extra_meta: Mapping[str, Any] | None = None,
) -> Path:
    """Export `LoRALinear` (LoRA / RsLoRA / DoRA) weights in canonical HuggingFace PEFT format (`adapter_config.json` + `adapter_model.safetensors`).

    The export is complete before it touches `out_dir`, and then replaces each of its files atomically. Like PEFT's own
    `save_pretrained` it leaves every other file in `out_dir` alone.
    """
    if not base_model_name_or_path:
        cfg = getattr(model, "config", None)
        base_model_name_or_path = str(getattr(cfg, "_name_or_path", "") or "")

    peft_tensors: dict[str, Tensor] = {}
    sidecar_tensors: dict[str, Tensor] = {}
    rank = 16
    alpha = 32.0
    use_rslora = False
    use_dora = False
    dropout_p = 0.0
    targets: list[str] = []
    modules_to_save: list[str] = []
    per_module_rank_alpha: dict[str, tuple[int, float]] = {}

    for mod_name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            per_module_rank_alpha[mod_name] = (int(mod.rank), float(mod.alpha))
            use_rslora = mod.use_rslora
            use_dora = mod.use_dora
            if isinstance(mod.drop, nn.Dropout):
                dropout_p = float(mod.drop.p)
            t_name = _canonical_lora_target_name(mod_name)
            if t_name not in targets:
                targets.append(t_name)
            prefix = f"base_model.model.{mod_name}"
            peft_tensors[f"{prefix}.lora_A.weight"] = (
                mod.lora_a.detach().to(device="cpu", dtype=save_dtype).contiguous()
            )
            peft_tensors[f"{prefix}.lora_B.weight"] = (
                mod.lora_b.detach().to(device="cpu", dtype=save_dtype).contiguous()
            )
            if mod.use_dora and mod.dora_m is not None:
                peft_tensors[f"{prefix}.lora_magnitude_vector"] = (
                    mod.dora_m.detach().to(device="cpu", dtype=save_dtype).contiguous()
                )
        if getattr(mod, "_myron_mts_orig", None) is not None:
            # `modules_to_save` copy loaded from a PEFT adapter: export in PEFT's saved layout `<module>.<param>`.
            modules_to_save.append(mod_name.rpartition(".")[2])
            for pname, p in mod.named_parameters(recurse=False):
                peft_tensors[f"base_model.model.{mod_name}.{pname}"] = (
                    p.detach().to(device="cpu", dtype=save_dtype).contiguous()
                )
        if isinstance(mod, DeltaSidecar):
            for sc_k, sc_p in mod.named_parameters():
                if sc_p.requires_grad:
                    sidecar_tensors[f"{mod_name}.{sc_k}"] = (
                        sc_p.detach().to(device="cpu", dtype=save_dtype).contiguous()
                    )

    if not peft_tensors and not sidecar_tensors:
        raise ValueError("save_peft_pretrained found 0 LoRALinear or DeltaSidecar modules on model.")

    # Most common (rank, alpha) becomes `r` / `lora_alpha`; other modules go to PEFT `rank_pattern` /
    # `alpha_pattern` keyed by their full module path (an adapter loaded with patterns round-trips exactly).
    rank_pattern: dict[str, int] = {}
    alpha_pattern: dict[str, float] = {}
    if per_module_rank_alpha:
        counts: dict[tuple[int, float], int] = {}
        for ra in per_module_rank_alpha.values():
            counts[ra] = counts.get(ra, 0) + 1
        rank, alpha = max(counts, key=lambda ra: counts[ra])
        for mod_name, (r_m, a_m) in per_module_rank_alpha.items():
            if r_m != rank:
                rank_pattern[f"^{re.escape(mod_name)}"] = r_m
            if a_m != alpha:
                alpha_pattern[f"^{re.escape(mod_name)}"] = a_m

    # Detect un-adapted linear layers matching `targets` (e.g. VLM `vision_tower` / `multi_modal_projector`)
    # so `peft.PeftModel.from_pretrained` excludes them cleanly with zero missing-key warnings.
    adapted_base_ids = {id(m.base) for m in model.modules() if isinstance(m, LoRALinear)}
    excluded_paths: list[str] = []
    for mod_name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and id(mod) not in adapted_base_ids:
            if matches_lora_target(mod_name, targets):
                excluded_paths.append(mod_name)

    # Pure HuggingFace `peft.LoraConfig` schema (no extraneous keys that break `LoraConfig(**cfg)`)
    adapter_cfg: dict[str, Any] = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model_name_or_path,
        "r": int(rank),
        "lora_alpha": float(alpha),
        "lora_dropout": float(dropout_p),
        "bias": "none",
        "fan_in_fan_out": False,
        "inference_mode": True,
        "target_modules": targets,
        "use_rslora": bool(use_rslora),
        "use_dora": bool(use_dora),
    }
    if excluded_paths:
        adapter_cfg["exclude_modules"] = excluded_paths
    if rank_pattern:
        adapter_cfg["rank_pattern"] = rank_pattern
    if alpha_pattern:
        adapter_cfg["alpha_pattern"] = alpha_pattern
    if modules_to_save:
        adapter_cfg["modules_to_save"] = sorted(set(modules_to_save))
    final_dir = Path(out_dir)
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    # Beside a new directory, which then appears only with a complete export. Inside one that is there already.
    with tempfile.TemporaryDirectory(prefix=".tmp_peft_", dir=final_dir if final_dir.exists() else final_dir.parent) as tmp:
        tmp_dir = Path(tmp)
        save_file(peft_tensors or sidecar_tensors, str(tmp_dir / "adapter_model.safetensors"))
        if peft_tensors and sidecar_tensors:
            save_file(sidecar_tensors, str(tmp_dir / "myron_sidecars.safetensors"))
        if extra_meta:
            (tmp_dir / "myron_meta.json").write_text(json.dumps(dict(extra_meta), indent=2) + "\n", encoding="utf-8")
        (tmp_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8")
        final_dir.mkdir(exist_ok=True)
        for name in _PEFT_EXPORT_FILES:
            if (tmp_dir / name).exists():
                os.replace(tmp_dir / name, final_dir / name)
            else:
                # Left by an earlier export; load_peft_pretrained would read it as part of this one.
                (final_dir / name).unlink(missing_ok=True)
    return final_dir


# Adapter config fields whose semantics Myron's loader does not implement; a truthy value is refused.
_UNSUPPORTED_LORA_CFG_FIELDS = (
    "fan_in_fan_out",
    "layers_to_transform",
    "layers_pattern",
    "layer_replication",
    "target_parameters",
    "trainable_token_indices",
    "alora_invocation_tokens",
    "use_qalora",
    "use_bdlora",
    "lora_bias",
    "ensure_weight_tying",
)

_LORA_KEY_SUFFIXES: tuple[tuple[str, str], ...] = (
    (".lora_A.default.weight", "lora_a"),
    (".lora_A.weight", "lora_a"),
    (".lora_a", "lora_a"),
    (".lora_B.default.weight", "lora_b"),
    (".lora_B.weight", "lora_b"),
    (".lora_b", "lora_b"),
    (".lora_magnitude_vector.default.weight", "dora_m"),
    (".lora_magnitude_vector.weight", "dora_m"),
    (".lora_magnitude_vector", "dora_m"),
    (".dora_m", "dora_m"),
)


def _check_supported_lora_cfg(cfg: Mapping[str, Any], adir: Path) -> None:
    peft_type = cfg.get("peft_type", "LORA")
    if str(peft_type).upper() != "LORA":
        raise ValueError(f"{adir}: peft_type={peft_type!r} is not a LoRA adapter")
    bad = [f for f in _UNSUPPORTED_LORA_CFG_FIELDS if cfg.get(f)]
    if str(cfg.get("bias", "none")) != "none":
        bad.append(f"bias={cfg.get('bias')!r}")
    if bad:
        raise ValueError(f"{adir}: adapter_config.json uses settings Myron's LoRA loader does not implement: {bad}")


def _full_module_name(prefix: str, name: str) -> str:
    if prefix and name:
        return f"{prefix}.{name}"
    return prefix or name


def _restore_modules_to_save(model: nn.Module) -> None:
    """Put back the original parameters of modules a previous adapter load replaced (`modules_to_save`)."""
    for mod in model.modules():
        orig = getattr(mod, "_myron_mts_orig", None)
        if orig is None:
            continue
        for pname, p_orig in orig.items():
            setattr(mod, pname, p_orig)
        for handle in mod._myron_mts_hooks:
            handle.remove()
        del mod._myron_mts_orig, mod._myron_mts_hooks


def _cast_floats(value: Any, dtype: torch.dtype) -> Any:
    if isinstance(value, Tensor):
        return value.to(dtype) if value.is_floating_point() else value
    if type(value) in (tuple, list):
        return type(value)(_cast_floats(v, dtype) for v in value)
    return value


def _cast_inputs(dtype: torch.dtype, _mod: nn.Module, args: tuple, kwargs: dict[str, Any]) -> tuple[tuple, dict[str, Any]]:
    return _cast_floats(args, dtype), {k: _cast_floats(v, dtype) for k, v in kwargs.items()}


def _cast_output(dtype: torch.dtype, _mod: nn.Module, _args: tuple, output: Any) -> Any:
    return _cast_floats(output, dtype)


def _reconcile_lora_modules(model: nn.Module, text_root: nn.Module, cfg: Mapping[str, Any]) -> dict[str, LoRALinear]:
    """Make the model's LoRALinear set exactly the adapter's: targeted modules wrapped with the adapter's per-module
    rank / alpha (PEFT `rank_pattern` / `alpha_pattern`), dropout and DoRA setting; LoRA modules it lacks unwrapped."""
    root_prefix = next((n for n, m in model.named_modules() if m is text_root), "")
    raw_targets = cfg.get("target_modules", DEFAULT_LORA_TARGETS)
    if raw_targets == "all-linear":
        targets: Sequence[str] | str = _discover_all_linear_leaf_names(text_root)
    elif isinstance(raw_targets, str):
        targets = raw_targets
    else:
        targets = tuple(raw_targets or ())
    raw_excl = cfg.get("exclude_modules", ())
    excl: Sequence[str] = (raw_excl,) if isinstance(raw_excl, str) else tuple(raw_excl or ())
    r_default = int(cfg["r"])
    alpha_default = float(cfg["lora_alpha"])
    rank_pattern = dict(cfg.get("rank_pattern") or {})
    alpha_pattern = dict(cfg.get("alpha_pattern") or {})
    dropout = float(cfg.get("lora_dropout", 0.0))
    use_rslora = bool(cfg.get("use_rslora", False))
    use_dora = bool(cfg.get("use_dora", False))

    def _matches(full: str, pats: Sequence[str] | str) -> bool:
        if isinstance(pats, str):
            return re.fullmatch(pats, full) is not None
        return matches_lora_target(full, pats)

    wanted: dict[str, tuple[nn.Module, str, nn.Module]] = {}
    skip_prefixes: list[str] = []
    for name, mod in text_root.named_modules():
        if any(name.startswith(p) for p in skip_prefixes):
            continue
        if isinstance(mod, LoRALinear):
            skip_prefixes.append(f"{name}.")
        elif not isinstance(mod, nn.Linear):
            continue
        full = _full_module_name(root_prefix, name)
        if not _matches(full, targets) or (excl and _matches(full, excl)):
            continue
        parent_path, _, attr = name.rpartition(".")
        wanted[full] = (text_root.get_submodule(parent_path) if parent_path else text_root, attr, mod)

    # Unwrap LoRA modules the new adapter does not target (anywhere in the model).
    for name, mod in list(model.named_modules()):
        if isinstance(mod, LoRALinear) and name not in wanted:
            parent_path, _, attr = name.rpartition(".")
            setattr(model.get_submodule(parent_path) if parent_path else model, attr, mod.base)

    out: dict[str, LoRALinear] = {}
    for full, (parent, attr, mod) in wanted.items():
        r_i = int(pattern_value(rank_pattern, full, r_default))
        a_i = float(pattern_value(alpha_pattern, full, alpha_default))
        if isinstance(mod, LoRALinear) and mod.rank == r_i:
            mod.reset_adapter(alpha=a_i, dropout=dropout, use_rslora=use_rslora, use_dora=use_dora)
            new_mod = mod
        else:
            base_lin = mod.base if isinstance(mod, LoRALinear) else mod
            for p in base_lin.parameters():
                p.requires_grad_(False)
            new_mod = LoRALinear(
                base_lin, rank=r_i, alpha=a_i, dropout=dropout, use_rslora=use_rslora, use_dora=use_dora
            )
            new_mod.train(mod.training)
            setattr(parent, attr, new_mod)
        out[full] = new_mod
    return out


def _load_modules_to_save(model: nn.Module, tensors: Mapping[str, Tensor], names: Sequence[str]) -> set[str]:
    """Load PEFT `modules_to_save` tensors (saved as `<module>.<param>`) into private trainable copies of the
    matching modules, like PEFT's ModulesToSaveWrapper: the original parameters stay untouched (a tied embedding
    keeps its weight) and are restored by the next adapter load. Returns the consumed keys.

    The copies are fp32 on a bf16 or fp16 base too, where most optimizer steps would round away. Such a module
    computes in fp32 and hands its result back in the base's dtype."""
    modules = dict(model.named_modules())
    consumed: set[str] = set()
    targets: dict[str, nn.Module] = {
        mname: m
        for mname, m in modules.items()
        if mname and any(mname == t or mname.endswith(f".{t}") for t in names)
    }
    if not targets:
        raise ValueError(f"modules_to_save={list(names)} matched no module of {type(model).__name__}")
    for mname, mod in targets.items():
        own = dict(mod.named_parameters(recurse=False))
        if not own:
            raise ValueError(f"modules_to_save module {mname!r} has no parameters of its own")
        new_vals: dict[str, Tensor] = {}
        for pname in own:
            hits = [k for k in (f"{mname}.{pname}", f"model.{mname}.{pname}") if k in tensors]
            if mname.startswith("model.") and f"{mname[len('model.'):]}.{pname}" in tensors:
                hits.append(f"{mname[len('model.'):]}.{pname}")
            if not hits:
                raise KeyError(f"modules_to_save module {mname!r}: adapter has no tensor for parameter {pname!r}")
            new_vals[pname] = tensors[hits[0]]
            consumed.add(hits[0])
        mod._myron_mts_orig, mod._myron_mts_hooks = dict(own), ()
        for pname, p_old in own.items():
            src = new_vals[pname]
            if tuple(src.shape) != tuple(p_old.shape):
                raise ValueError(f"modules_to_save {mname}.{pname}: shape {tuple(src.shape)} != {tuple(p_old.shape)}")
            if not p_old.is_floating_point():
                raise ValueError(f"modules_to_save {mname}.{pname}: the base weight is quantized ({p_old.dtype})")
            dtype = torch.promote_types(p_old.dtype, torch.float32)
            setattr(mod, pname, nn.Parameter(src.detach().to(device=p_old.device, dtype=dtype).clone(), requires_grad=True))
        half = [p.dtype for p in own.values() if p.dtype in (torch.bfloat16, torch.float16)]
        if half:
            mod._myron_mts_hooks = (
                mod.register_forward_pre_hook(partial(_cast_inputs, torch.float32), with_kwargs=True),
                mod.register_forward_hook(partial(_cast_output, half[0])),
            )
    return consumed


def load_peft_pretrained(
    model: nn.Module,
    adapter_dir: str | Path,
    *,
    trunk: nn.Module | None = None,
) -> int:
    """Load a HuggingFace PEFT LoRA / RsLoRA / DoRA directory (or a Myron export) into `model`, exactly.

    The model ends up carrying exactly this adapter, whether or not it already had LoRA modules: targeted linears
    get `LoRALinear` with the adapter's per-module rank and alpha (`rank_pattern` / `alpha_pattern`), dropout and
    DoRA setting; LoRA modules the adapter does not target are unwrapped; `modules_to_save` tensors are loaded into
    trainable fp32 copies of their modules. Every adapter tensor must be consumed and every targeted module must receive
    its A, B (and DoRA magnitude) tensors, otherwise this raises.
    """
    adir = Path(adapter_dir)
    cfg_path = adir / "adapter_config.json"
    st_path = adir / "adapter_model.safetensors"
    if not cfg_path.exists() or not st_path.exists():
        raise FileNotFoundError(f"Expected adapter_config.json and adapter_model.safetensors in {adir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    _check_supported_lora_cfg(cfg, adir)
    target_root = trunk
    if target_root is None:
        try:
            target_root, _ = discover_hf_trunk_and_head(model)
        except ValueError:
            target_root = model
    text_root = _resolve_lora_text_root(target_root)

    _restore_modules_to_save(model)
    if not any(isinstance(m, LoRALinear) for m in model.modules()):
        # First adapter on a plain model: freeze the text trunk like inject_lora / PEFT do.
        for p in text_root.parameters():
            p.requires_grad_(False)
    lora_mods = _reconcile_lora_modules(model, text_root, cfg)

    raw_sd = load_file(str(st_path))
    sd: dict[str, Tensor] = {}
    for raw_k, tensor in raw_sd.items():
        k = raw_k[len("base_model.model.") :] if raw_k.startswith("base_model.model.") else raw_k
        sd[k] = tensor

    loaded_tensors = 0
    consumed: set[str] = set()
    filled: dict[str, set[str]] = {name: set() for name in lora_mods}
    with torch.no_grad():
        for k, tensor in sd.items():
            for suf, attr in _LORA_KEY_SUFFIXES:
                if not k.endswith(suf):
                    continue
                mod_path = k[: -len(suf)]
                if mod_path not in lora_mods and f"model.{mod_path}" in lora_mods:
                    mod_path = f"model.{mod_path}"
                if mod_path not in lora_mods:
                    raise KeyError(f"{adir}: adapter tensor {k!r} has no matching LoRA module in the model")
                dst = getattr(lora_mods[mod_path], attr)
                if dst is None:
                    raise ValueError(f"{adir}: DoRA magnitude {k!r} in an adapter with use_dora=False")
                if tuple(tensor.shape) != tuple(dst.shape):
                    raise ValueError(f"{adir}: {k!r} has shape {tuple(tensor.shape)}, module expects {tuple(dst.shape)}")
                dst.copy_(tensor.to(device=dst.device, dtype=dst.dtype))
                filled[mod_path].add(attr)
                consumed.add(k)
                loaded_tensors += 1
                break

    for name, mod in lora_mods.items():
        need = {"lora_a", "lora_b"} | ({"dora_m"} if mod.use_dora else set())
        missing = need - filled[name]
        if missing:
            raise KeyError(f"{adir}: adapter has no {sorted(missing)} tensor for targeted module {name!r}")

    rest = {k: v for k, v in sd.items() if k not in consumed}
    mts = cfg.get("modules_to_save") or ()
    if rest and mts:
        mts_keys = _load_modules_to_save(model, rest, (mts,) if isinstance(mts, str) else tuple(mts))
        loaded_tensors += len(mts_keys)
        rest = {k: v for k, v in rest.items() if k not in mts_keys}
    elif mts:
        raise KeyError(f"{adir}: modules_to_save={mts} but the adapter carries no tensors for them")

    # Myron exports a sidecar-only adapter (no LoRA) as raw `<module>.<param>` DeltaSidecar tensors.
    sidecar_params = {
        f"{mname}.{pname}": p
        for mname, m in model.named_modules()
        if isinstance(m, DeltaSidecar)
        for pname, p in m.named_parameters()
    }
    sc_path = adir / "myron_sidecars.safetensors"
    sc_sd = dict(load_file(str(sc_path))) if sc_path.exists() else {}
    for k in list(rest):
        if k in sidecar_params:
            sc_sd[k] = rest.pop(k)
    if rest:
        raise KeyError(f"{adir}: adapter tensors not consumed by any LoRA, modules_to_save or sidecar: {sorted(rest)[:8]}")
    with torch.no_grad():
        for sc_k, sc_v in sc_sd.items():
            if sc_k not in sidecar_params:
                raise KeyError(f"{sc_path}: sidecar tensor {sc_k!r} has no matching DeltaSidecar parameter")
            dst = sidecar_params[sc_k]
            dst.copy_(sc_v.to(device=dst.device, dtype=dst.dtype))
            loaded_tensors += 1

    if loaded_tensors == 0:
        raise RuntimeError(f"load_peft_pretrained matched 0 adapter tensors from {adir}")
    return loaded_tensors


def merge_and_save_pretrained(
    model: nn.Module,
    out_dir: str | Path,
    tokenizer: Any | None = None,
) -> Path:
    """Fold active LoRA/DoRA weights permanently into a standalone HuggingFace `save_pretrained` directory."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    if not hasattr(model, "save_pretrained"):
        raise ValueError(f"{type(model).__name__} does not implement HuggingFace save_pretrained()")

    with merged_lora(model):
        # Temporarily unwrap LoRALinear modules to plain nn.Linear so HF save_pretrained writes standard base keys,
        # and give trained `modules_to_save` weights the dtype of the checkpoint around them.
        swapped: list[tuple[nn.Module, str, nn.Module | nn.Parameter]] = []
        for name, mod in list(model.named_modules()):
            if isinstance(mod, LoRALinear):
                parent_path, _, attr = name.rpartition(".")
                parent = model.get_submodule(parent_path) if parent_path else model
                swapped.append((parent, attr, mod))
                setattr(parent, attr, mod.base)
            for pname, p_orig in getattr(mod, "_myron_mts_orig", {}).items():
                live = getattr(mod, pname)
                swapped.append((mod, pname, live))
                setattr(mod, pname, nn.Parameter(live.detach().to(p_orig.dtype), requires_grad=False))
        try:
            model.save_pretrained(str(dest))
        finally:
            for owner, attr, original in swapped:
                setattr(owner, attr, original)

    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(dest))
    return dest


def _lora_cfg_scaling(cfg: Mapping[str, Any], module_path: str = "") -> float:
    """PEFT scaling of one module: alpha / r (or / sqrt(r) for RsLoRA) after `rank_pattern` / `alpha_pattern`."""
    r = max(1, int(pattern_value(cfg.get("rank_pattern") or {}, module_path, int(cfg.get("r", 16)))))
    alpha = float(pattern_value(cfg.get("alpha_pattern") or {}, module_path, float(cfg.get("lora_alpha", 32.0))))
    use_rslora = bool(cfg.get("use_rslora", False))
    return alpha / (math.sqrt(r) if use_rslora else float(r))


def _lora_cfg_rank(cfg: Mapping[str, Any], module_path: str) -> int:
    return int(pattern_value(cfg.get("rank_pattern") or {}, module_path, int(cfg.get("r", 16))))


def _thin_qr_svd_project_lora(
    factors: Sequence[tuple[float, Tensor, Tensor]],
    rank_out: int,
    out_dtype: torch.dtype,
) -> tuple[Tensor, Tensor, float]:
    """Compute exact optimal rank-`rank_out` Frobenius projection of `sum_j c_j (B_j @ A_j)` via thin-QR + `[R, R]` SVD (`0` `[D_out, D_in]` allocation)."""
    b_list: list[Tensor] = []
    a_list: list[Tensor] = []
    for coef, b_t, a_t in factors:
        if abs(coef) < 1e-15:
            continue
        b_list.append(b_t.detach().to(device="cpu", dtype=torch.float64) * float(coef))
        a_list.append(a_t.detach().to(device="cpu", dtype=torch.float64))

    d_out = int(factors[0][1].shape[0])
    d_in = int(factors[0][2].shape[1])
    if not b_list:
        return (
            torch.zeros((d_out, rank_out), dtype=out_dtype),
            torch.zeros((rank_out, d_in), dtype=out_dtype),
            1.0,
        )

    if (
        all(int(a.shape[0]) == rank_out and int(b.shape[1]) == rank_out for b, a in zip(b_list, a_list))
        and all(torch.allclose(a, a_list[0], atol=1e-7, rtol=1e-6) for a in a_list[1:])
    ):
        b_sum = torch.stack(b_list, dim=0).sum(dim=0)
        return (
            b_sum.to(dtype=out_dtype).contiguous(),
            a_list[0].to(dtype=out_dtype).contiguous(),
            1.0,
        )

    b_cat = torch.cat(b_list, dim=1)  # [D_out, R_tot]
    a_cat = torch.cat(a_list, dim=0)  # [R_tot, D_in]
    q_b, r_b = torch.linalg.qr(b_cat, mode="reduced")  # [D_out, K1], [K1, R_tot]
    q_a, r_a = torch.linalg.qr(a_cat.t(), mode="reduced")  # [D_in, K2], [K2, R_tot]
    core = r_b @ r_a.t()  # [K1, K2] (tiny, e.g. 32x32 or 48x48!)
    u_c, s_c, vh_c = torch.linalg.svd(core, full_matrices=False)

    tot_energy = float((s_c * s_c).sum().item())
    r_eff = min(rank_out, int(s_c.numel()))
    kept_energy = float((s_c[:r_eff] * s_c[:r_eff]).sum().item())
    retained = (kept_energy / tot_energy) if tot_energy > 1e-30 else 1.0

    sqrt_s = torch.sqrt(s_c[:r_eff].clamp(min=0.0))
    b_proj = (q_b @ u_c[:, :r_eff]) * sqrt_s.unsqueeze(0)  # [D_out, r_eff]
    a_proj = sqrt_s.unsqueeze(1) * (vh_c[:r_eff, :] @ q_a.t())  # [r_eff, D_in]

    if r_eff < rank_out:
        b_proj = F.pad(b_proj, (0, rank_out - r_eff))
        a_proj = F.pad(a_proj, (0, 0, 0, rank_out - r_eff))

    return (
        b_proj.to(dtype=out_dtype).contiguous(),
        a_proj.to(dtype=out_dtype).contiguous(),
        retained,
    )


def _wise_ft_base_lookup(base: str | Path | nn.Module | Mapping[str, Tensor]) -> Callable[[str], Tensor | None]:
    """Return `get(param_key) -> fp64 CPU tensor | None` over the base model's weights.

    `base` is the base model module (LoRA-injected or not: `LoRALinear.base` and dequantized 4-bit weights are
    used), a state dict, a local HF model directory, or a Hub id (safetensors read lazily, only the keys needed).
    """
    # A tied checkpoint stores no lm_head.weight: the head is the input embedding. Modules expose the tied tensor
    # directly; state dicts and checkpoint files fall back to the embedding when the head is absent.
    tied_head_keys: list[str] = []
    if isinstance(base, nn.Module):
        modules = dict(base.named_modules())

        def _get_module(key: str) -> Tensor | None:
            mod_path, _, pname = key.rpartition(".")
            mod = modules.get(mod_path)
            if mod is None:
                return None
            if isinstance(mod, LoRALinear):
                mod = mod.base
            orig = getattr(mod, "_myron_mts_orig", None)
            if orig is not None and pname in orig:
                return orig[pname].detach().to(device="cpu", dtype=torch.float64)
            if pname == "weight" and (
                callable(getattr(mod, "dequantize_weight", None))
                or getattr(getattr(mod, "weight", None), "quant_state", None) is not None
            ):
                from myron.adapters.lora import _materialize_base_weight_fp32

                return _materialize_base_weight_fp32(mod).to(device="cpu", dtype=torch.float64)
            t = getattr(mod, pname, None)
            return t.detach().to(device="cpu", dtype=torch.float64) if isinstance(t, Tensor) else None

        raw_get: Callable[[str], Tensor | None] = _get_module
    elif isinstance(base, Mapping):

        def _get_map(key: str) -> Tensor | None:
            t = base.get(key)
            return t.detach().to(device="cpu", dtype=torch.float64) if t is not None else None

        raw_get = _get_map
        if not any(k.endswith("lm_head.weight") for k in base):
            tied_head_keys = [k for k in base if k.endswith("embed_tokens.weight")]
    else:
        from safetensors import safe_open

        base_dir = Path(base)
        if not base_dir.is_dir():
            from huggingface_hub import snapshot_download

            base_dir = Path(snapshot_download(str(base), allow_patterns=["*.safetensors", "*.json"]))
        files = sorted(base_dir.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"merge_peft_wise_ft base {base!r}: no *.safetensors weights in {base_dir}")
        key_file: dict[str, Path] = {}
        for f in files:
            with safe_open(str(f), framework="pt") as fh:
                for k in fh.keys():
                    key_file[k] = f

        def _get_file(key: str) -> Tensor | None:
            f = key_file.get(key)
            if f is None:
                return None
            with safe_open(str(f), framework="pt") as fh:
                t = fh.get_tensor(key)
            if not t.is_floating_point():
                raise ValueError(f"merge_peft_wise_ft base {base!r}: {key} is {t.dtype} (quantized checkpoint?)")
            return t.to(dtype=torch.float64)

        raw_get = _get_file
        cfg_path = base_dir / "config.json"
        cfg_json = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
        tied = bool(cfg_json.get("tie_word_embeddings", (cfg_json.get("text_config") or {}).get("tie_word_embeddings", False)))
        if tied and not any(k.endswith("lm_head.weight") for k in key_file):
            tied_head_keys = [k for k in key_file if k.endswith("embed_tokens.weight")]

    def get(key: str) -> Tensor | None:
        cands = [key, f"model.{key}"]
        if key.startswith("model."):
            cands.append(key[len("model.") :])
        for c in cands:
            t = raw_get(c)
            if t is not None:
                return t
        if key.endswith("lm_head.weight") and len(tied_head_keys) == 1:
            return raw_get(tied_head_keys[0])
        return None

    return get


def merge_peft_wise_ft(
    adapter_dirs: Sequence[str | Path],
    out_dir: str | Path,
    *,
    attn_alpha: float = 0.94,
    mlp_alpha: float = 0.88,
    anchor_dir: str | Path | None = None,
    adapter_weights: Sequence[float] | None = None,
    attn_tokens: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "c_attn", "query_key_value"),
    base: str | Path | nn.Module | Mapping[str, Tensor] | None = None,
) -> Path:
    """Merge 1+ PEFT adapters in exact effective weight space: `W = (1 - alpha_g) W_anchor + alpha_g sum_i w_i W_i`,
    with `W_anchor = W_0` (the base) when `anchor_dir` is None.

    - LoRA, 1 adapter, no anchor: scales `lora_B` by `alpha_g` (exact, no base needed).
    - LoRA, 2+ adapters (SWA soup) or stage-anchored: projects the exact weight-space delta back to rank `r` via
      Thin-QR + `[R, R]` core SVD (Eckart-Young optimal, no `[D_out, D_in]` allocation).
    - DoRA (any input with `use_dora`): needs `base` (the base model module, a state dict, a model directory or Hub
      id). Each DoRA input is `W_j = diag(c_j) (W_0 + s_j B_j A_j)` with `c_j = m_j / ||W_0 + s_j B_j A_j||`, so
      the combination is `diag(k) (W_0 + s sum_j B'_j A_j)` with `k = sum_j coef_j c_j` and
      `B'_j = diag(coef_j c_j / k) (s_j / s) B_j`. The inner delta is rank-projected as above (exact for one
      adapter) and the magnitude is `m' = k ||W_0 + s B' A'||`, so alpha=0 gives the base exactly.
    - Other tensors (e.g. `modules_to_save`) are interpolated the same way; with no anchor they need `base`.
    """
    if not adapter_dirs:
        raise ValueError("adapter_dirs must contain at least one PEFT directory")

    dirs = [Path(p) for p in adapter_dirs]
    cfgs = [json.loads((d / "adapter_config.json").read_text(encoding="utf-8")) for d in dirs]
    base_cfg = dict(cfgs[0])
    sds = [load_file(str(d / "adapter_model.safetensors")) for d in dirs]

    if adapter_weights is not None:
        if len(adapter_weights) != len(sds):
            raise ValueError("adapter_weights length must match adapter_dirs")
        w_sum = sum(float(w) for w in adapter_weights)
        if w_sum <= 0.0:
            raise ValueError("adapter_weights must sum to > 0")
        norm_weights = [float(w) / w_sum for w in adapter_weights]
    else:
        norm_weights = [1.0 / float(len(sds))] * len(sds)

    anc_path = Path(anchor_dir) if anchor_dir is not None else None
    anc_cfg = (
        json.loads((anc_path / "adapter_config.json").read_text(encoding="utf-8"))
        if anc_path is not None
        else None
    )
    anc_sd = load_file(str(anc_path / "adapter_model.safetensors")) if anc_path is not None else None

    all_cfgs = cfgs + ([anc_cfg] if anc_cfg is not None else [])
    for c in all_cfgs:
        if c.get("lora_bias") or c.get("fan_in_fan_out"):
            raise ValueError("merge_peft_wise_ft does not support lora_bias or fan_in_fan_out adapters")
    any_dora = any(bool(c.get("use_dora", False)) for c in all_cfgs)
    if any_dora and base is None:
        raise ValueError(
            "merge_peft_wise_ft: DoRA adapters need the base weights for an exact WiSE-FT merge "
            "(W(alpha) = (1 - alpha) W_0 + alpha W_DoRA is not reachable by scaling lora_B). Pass base=<base model "
            "module, state dict, model directory or Hub id>."
        )
    base_get = _wise_ft_base_lookup(base) if base is not None else None
    if any_dora:
        base_cfg["use_dora"] = True

    def _alpha_for(key: str) -> float:
        return float(attn_alpha if any(tok in key for tok in attn_tokens) else mlp_alpha)

    def _module_path(stem: str) -> str:
        return stem[len("base_model.model.") :] if stem.startswith("base_model.model.") else stem

    pair_suffixes = (
        (".lora_B.weight", ".lora_A.weight"),
        (".lora_B.default.weight", ".lora_A.default.weight"),
        (".lora_b", ".lora_a"),
    )
    mag_suffixes = (".lora_magnitude_vector", ".lora_magnitude_vector.weight", ".lora_magnitude_vector.default.weight", ".dora_m")

    def _mag(sd: Mapping[str, Tensor], stem: str) -> tuple[str, Tensor] | None:
        for suf in mag_suffixes:
            if stem + suf in sd:
                return stem + suf, sd[stem + suf]
        return None

    merged: dict[str, Tensor] = {}
    retained_energies: list[float] = []
    use_svd = len(sds) > 1 or anc_sd is not None
    handled_keys: set[str] = set()

    for key in sds[0]:
        if key in handled_keys:
            continue
        b_suf = a_suf = None
        for cand_b, cand_a in pair_suffixes:
            if key.endswith(cand_b) and (key[: -len(cand_b)] + cand_a) in sds[0]:
                b_suf, a_suf = cand_b, cand_a
                break
        if b_suf is None or a_suf is None:
            continue
        stem = key[: -len(b_suf)]
        key_b, key_a = stem + b_suf, stem + a_suf
        handled_keys.update((key_b, key_a))
        mpath = _module_path(stem)
        alpha_g = _alpha_for(stem)
        orig_dtype = sds[0][key_b].dtype
        rank_out = _lora_cfg_rank(base_cfg, mpath)
        s_out = _lora_cfg_scaling(base_cfg, mpath)

        # Components (coef, cfg, sd) of W = sum coef_j W_j; the base W_0 itself is a component with no delta.
        comps: list[tuple[float, Mapping[str, Any], Mapping[str, Tensor] | None]] = [
            (alpha_g * norm_weights[i], cfgs[i], sd) for i, sd in enumerate(sds)
        ]
        comps.append((1.0 - alpha_g, anc_cfg, anc_sd) if anc_sd is not None else (1.0 - alpha_g, base_cfg, None))
        for coef, c_cfg, c_sd in comps:
            if c_sd is not None and (key_b not in c_sd or key_a not in c_sd):
                raise KeyError(f"merge_peft_wise_ft: {key_b} / {key_a} missing from one of the adapters")

        if not any_dora:
            if not use_svd:
                merged[key_b] = (sds[0][key_b].float() * alpha_g).to(dtype=orig_dtype).contiguous()
                merged[key_a] = sds[0][key_a].clone().contiguous()
                continue
            factors = [
                (coef * (_lora_cfg_scaling(c_cfg, mpath) / s_out), c_sd[key_b], c_sd[key_a])
                for coef, c_cfg, c_sd in comps
                if c_sd is not None
            ]
            b_out, a_out, e_ret = _thin_qr_svd_project_lora(factors, rank_out=rank_out, out_dtype=orig_dtype)
            merged[key_b], merged[key_a] = b_out, a_out
            retained_energies.append(e_ret)
            continue

        w0 = base_get(f"{mpath}.weight") if base_get is not None else None
        if w0 is None:
            raise KeyError(f"merge_peft_wise_ft: base weights have no tensor for {mpath}.weight")
        k_rows = torch.zeros(w0.shape[0], dtype=torch.float64)
        scaled: list[tuple[Tensor, float, Tensor, Tensor]] = []  # (c_j, coef_j, s_j/s_out * B_j, A_j)
        mag_key: str | None = None
        for coef, c_cfg, c_sd in comps:
            if c_sd is None:
                k_rows += coef
                continue
            s_j = _lora_cfg_scaling(c_cfg, mpath)
            b_j = c_sd[key_b].to(dtype=torch.float64)
            a_j = c_sd[key_a].to(dtype=torch.float64)
            mag = _mag(c_sd, stem) if c_cfg.get("use_dora", False) else None
            if c_cfg.get("use_dora", False) and mag is None:
                raise KeyError(f"merge_peft_wise_ft: DoRA adapter has no magnitude vector for {stem}")
            if mag is not None:
                mag_key = mag_key or (mag[0] if c_sd is sds[0] else None)
                n_j = (w0 + s_j * (b_j @ a_j)).norm(p=2, dim=1).clamp(min=1e-30)
                c_j = mag[1].to(dtype=torch.float64) / n_j
            else:
                c_j = torch.ones(w0.shape[0], dtype=torch.float64)
            k_rows += coef * c_j
            scaled.append((c_j, coef, (s_j / s_out) * b_j, a_j))
        # k = 0 makes a row a pure LoRA delta with no W_0 component: not expressible as a DoRA row.
        if bool((k_rows.abs() < 1e-12).any()):
            raise ValueError(f"merge_peft_wise_ft: DoRA row scale k = 0 for {stem}; the merge is not a DoRA adapter")
        factors = [
            (1.0, ((coef * c_j) / k_rows).unsqueeze(1) * b_sc, a_j) for c_j, coef, b_sc, a_j in scaled
        ]
        b_out, a_out, e_ret = _thin_qr_svd_project_lora(factors, rank_out=rank_out, out_dtype=torch.float64)
        retained_energies.append(e_ret)
        m_out = k_rows * (w0 + s_out * (b_out @ a_out)).norm(p=2, dim=1)
        mag_key = mag_key or f"{stem}.lora_magnitude_vector"
        mag_dtype = sds[0][mag_key].dtype if mag_key in sds[0] else orig_dtype
        merged[key_b] = b_out.to(dtype=orig_dtype).contiguous()
        merged[key_a] = a_out.to(dtype=orig_dtype).contiguous()
        merged[mag_key] = m_out.to(dtype=mag_dtype).contiguous()
        m0 = _mag(sds[0], stem)
        if m0 is not None:
            handled_keys.add(m0[0])

    # Every remaining tensor (modules_to_save copies) interpolates in weight space toward the anchor or the base.
    for key in sds[0]:
        if key in handled_keys:
            continue
        if any(key.endswith(suf) for suf in mag_suffixes):
            if not any_dora:
                raise ValueError(f"merge_peft_wise_ft: magnitude {key} in an adapter without use_dora")
            continue
        alpha_g = _alpha_for(key)
        orig_dtype = sds[0][key].dtype
        soup = torch.zeros_like(sds[0][key], dtype=torch.float64)
        for idx, sd in enumerate(sds):
            soup.add_(sd[key].to(dtype=torch.float64), alpha=norm_weights[idx])
        if alpha_g == 1.0:
            out_t = soup
        else:
            if anc_sd is not None:
                if key not in anc_sd:
                    raise KeyError(f"merge_peft_wise_ft: anchor adapter has no tensor {key}")
                ref = anc_sd[key].to(dtype=torch.float64)
            else:
                ref = base_get(_module_path(key)) if base_get is not None else None
                if ref is None:
                    raise ValueError(
                        f"merge_peft_wise_ft: {key} is a full tensor (modules_to_save); interpolating it toward the "
                        "base needs base=<base model> or anchor_dir"
                    )
            out_t = (1.0 - alpha_g) * ref + alpha_g * soup
        merged[key] = out_t.to(dtype=orig_dtype).contiguous()
        handled_keys.add(key)

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    if dest.resolve() not in {d.resolve() for d in dirs}:
        # Left by an earlier export; load_peft_pretrained would read it as part of the merge.
        (dest / "myron_sidecars.safetensors").unlink(missing_ok=True)
    save_file(merged, str(dest / "adapter_model.safetensors"))
    (dest / "adapter_config.json").write_text(
        json.dumps(base_cfg, indent=2) + "\n", encoding="utf-8"
    )
    mean_ret = (sum(retained_energies) / len(retained_energies)) if retained_energies else 1.0
    if any_dora:
        method = "dora_exact_weight_space" if not use_svd else "dora_thin_qr_svd_weight_space"
    else:
        method = "thin_qr_svd_weight_space" if use_svd else "exact_linear_scale"
    (dest / "myron_meta.json").write_text(
        json.dumps(
            {
                "source_adapters": [str(d) for d in dirs],
                "anchor_adapter": str(anc_path) if anc_path is not None else None,
                "swa_count": len(dirs),
                "attn_alpha": attn_alpha,
                "mlp_alpha": mlp_alpha,
                "merge_method": method,
                "mean_svd_retained_energy": round(mean_ret, 6),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return dest
