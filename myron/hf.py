"""Turnkey HuggingFace CausalLM & bidirectional PEFT / vLLM / SGLang interoperability bridge."""

from __future__ import annotations

import json
import math
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import Tensor

from myron.adapters.lora import LoRALinear, inject_lora, matches_lora_target, merged_lora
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
    gradient_checkpointing: bool = True,
    verify_split: bool = True,
    load_tokenizer: bool = True,
    from_pretrained_kwargs: Mapping[str, Any] | None = None,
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

    def backbone_fn(input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        if trunk is model and callable(getattr(model, "backbone", None)):
            return model.backbone(input_ids)  # type: ignore[operator]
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
            z_full = (full_out.logits if hasattr(full_out, "logits") else full_out).float()
            split_err = float(torch.max(torch.abs(z_split - z_full)).item())
            tol = 5e-2 if head_linear.weight.dtype in (torch.bfloat16, torch.float16) else 1e-4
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
        if lora_targets == "all-linear":
            resolved_targets: Sequence[str] | str = _discover_all_linear_leaf_names(
                lora_root, exclude_Module=head_linear
            )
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
    )


def save_peft_pretrained(
    model: nn.Module,
    out_dir: str | Path,
    *,
    base_model_name_or_path: str = "",
    save_dtype: torch.dtype = torch.float32,
    extra_meta: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically export `LoRALinear` (LoRA / RsLoRA / DoRA) weights in canonical HuggingFace PEFT format (`adapter_config.json` + `adapter_model.safetensors`)."""
    final_dir = Path(out_dir)
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = final_dir.parent / f".tmp_peft_{final_dir.name}_{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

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

    for mod_name, mod in model.named_modules():
        if isinstance(mod, LoRALinear):
            rank = mod.rank
            alpha = mod.alpha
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
        elif isinstance(mod, DeltaSidecar):
            for sc_k, sc_p in mod.named_parameters():
                if sc_p.requires_grad:
                    sidecar_tensors[f"{mod_name}.{sc_k}"] = (
                        sc_p.detach().to(device="cpu", dtype=save_dtype).contiguous()
                    )

    if not peft_tensors and not sidecar_tensors:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise ValueError("save_peft_pretrained found 0 LoRALinear or DeltaSidecar modules on model.")

    if peft_tensors:
        save_file(peft_tensors, str(tmp_dir / "adapter_model.safetensors"))
    else:
        save_file(sidecar_tensors, str(tmp_dir / "adapter_model.safetensors"))

    if peft_tensors and sidecar_tensors:
        save_file(sidecar_tensors, str(tmp_dir / "myron_sidecars.safetensors"))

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
    (tmp_dir / "adapter_config.json").write_text(
        json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8"
    )
    if extra_meta:
        (tmp_dir / "myron_meta.json").write_text(
            json.dumps(dict(extra_meta), indent=2) + "\n", encoding="utf-8"
        )

    if final_dir.exists():
        shutil.rmtree(final_dir)
    tmp_dir.rename(final_dir)
    return final_dir


def load_peft_pretrained(
    model: nn.Module,
    adapter_dir: str | Path,
    *,
    trunk: nn.Module | None = None,
) -> int:
    """Load any HuggingFace PEFT or Myron `adapter_model.safetensors` directory into `model` (injecting `LoRALinear` if not yet injected)."""
    adir = Path(adapter_dir)
    cfg_path = adir / "adapter_config.json"
    st_path = adir / "adapter_model.safetensors"
    if not cfg_path.exists() or not st_path.exists():
        raise FileNotFoundError(f"Expected adapter_config.json and adapter_model.safetensors in {adir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    has_lora = any(isinstance(m, LoRALinear) for m in model.modules())
    if not has_lora:
        target_root = trunk
        if target_root is None:
            try:
                target_root, _ = discover_hf_trunk_and_head(model)
            except ValueError:
                target_root = model
        target_root = _resolve_lora_text_root(target_root)
        raw_targets = cfg.get("target_modules", DEFAULT_LORA_TARGETS)
        parsed_targets: Sequence[str] | str = (
            raw_targets if isinstance(raw_targets, str) else tuple(raw_targets)
        )
        raw_excl = cfg.get("exclude_modules", ())
        parsed_excl: Sequence[str] = (raw_excl,) if isinstance(raw_excl, str) else tuple(raw_excl or ())
        inject_lora(
            target_root,
            target_suffixes=parsed_targets,
            rank=int(cfg["r"]),
            alpha=float(cfg["lora_alpha"]),
            dropout=float(cfg.get("lora_dropout", 0.0)),
            use_rslora=bool(cfg.get("use_rslora", False)),
            use_dora=bool(cfg.get("use_dora", False)),
            exclude_modules=parsed_excl,
        )

    raw_sd = load_file(str(st_path))
    lora_mods: dict[str, LoRALinear] = {
        name: mod for name, mod in model.named_modules() if isinstance(mod, LoRALinear)
    }
    if has_lora and lora_mods:
        new_alpha = float(cfg.get("lora_alpha", 32.0))
        new_rslora = bool(cfg.get("use_rslora", False))
        for mod in lora_mods.values():
            if "r" in cfg and int(cfg["r"]) != mod.rank:
                raise ValueError(f"Cannot hot-load rank-{cfg['r']} adapter into rank-{mod.rank} LoRALinear")
            mod.alpha = new_alpha
            mod.use_rslora = new_rslora
            mod.scaling = mod.alpha / (math.sqrt(mod.rank) if mod.use_rslora else float(mod.rank))

    loaded_tensors = 0
    with torch.no_grad():
        for raw_k, tensor in raw_sd.items():
            k = raw_k
            if k.startswith("base_model.model."):
                k = k[len("base_model.model.") :]
            # Support both `.lora_A.weight` and `.lora_A.default.weight`
            for suf, attr in (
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
            ):
                if k.endswith(suf):
                    mod_path = k[: -len(suf)]
                    if mod_path not in lora_mods and f"model.{mod_path}" in lora_mods:
                        mod_path = f"model.{mod_path}"
                    if mod_path in lora_mods:
                        dst = getattr(lora_mods[mod_path], attr)
                        if dst is not None:
                            dst.copy_(tensor.to(device=dst.device, dtype=dst.dtype).view_as(dst))
                            loaded_tensors += 1
                    break

    sc_path = adir / "myron_sidecars.safetensors"
    if sc_path.exists():
        sc_sd = load_file(str(sc_path))
        params = dict(model.named_parameters())
        with torch.no_grad():
            for sc_k, sc_v in sc_sd.items():
                if sc_k in params:
                    params[sc_k].copy_(sc_v.to(device=params[sc_k].device, dtype=params[sc_k].dtype))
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
        # Temporarily unwrap LoRALinear modules to plain nn.Linear so HF save_pretrained writes standard base keys
        swapped: list[tuple[nn.Module, str, LoRALinear]] = []
        for name, mod in list(model.named_modules()):
            if isinstance(mod, LoRALinear):
                parent_path, _, attr = name.rpartition(".")
                parent = model.get_submodule(parent_path) if parent_path else model
                swapped.append((parent, attr, mod))
                setattr(parent, attr, mod.base)
        try:
            model.save_pretrained(str(dest))
        finally:
            for parent, attr, lora_mod in swapped:
                setattr(parent, attr, lora_mod)

    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(dest))
    return dest


def _lora_cfg_scaling(cfg: Mapping[str, Any]) -> float:
    r = max(1, int(cfg.get("r", 16)))
    alpha = float(cfg.get("lora_alpha", 32.0))
    use_rslora = bool(cfg.get("use_rslora", False))
    return alpha / (math.sqrt(r) if use_rslora else float(r))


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


def merge_peft_wise_ft(
    adapter_dirs: Sequence[str | Path],
    out_dir: str | Path,
    *,
    attn_alpha: float = 0.94,
    mlp_alpha: float = 0.88,
    anchor_dir: str | Path | None = None,
    adapter_weights: Sequence[float] | None = None,
    attn_tokens: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "c_attn", "query_key_value"),
) -> Path:
    """Merge 1+ PEFT adapters in exact effective weight space (`ΔW = (1 - alpha_g) ΔW_anchor + alpha_g sum_i w_i ΔW_i`).

    - For 1 adapter with `anchor_dir=None` (`ΔW_anchor = 0`), scales `lora_B` by `alpha_g` linearly.
    - For 2+ adapters (SWA soup) or stage-anchored WiSE-FT (`anchor_dir` set, e.g. Stage-A KD anchor), projects the
      exact effective weight-space combination back to rank `r` via Thin-QR + `[R, R]` core SVD, eliminating the
      bilinear `(mean B)(mean A)` cross-term attenuation bug with zero `[D_out, D_in]` memory allocation.
    """
    if not adapter_dirs:
        raise ValueError("adapter_dirs must contain at least one PEFT directory")

    dirs = [Path(p) for p in adapter_dirs]
    cfgs = [json.loads((d / "adapter_config.json").read_text(encoding="utf-8")) for d in dirs]
    base_cfg = dict(cfgs[0])
    rank_out = int(base_cfg.get("r", 16))
    s_out = _lora_cfg_scaling(base_cfg)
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
    s_anc = _lora_cfg_scaling(anc_cfg) if anc_cfg is not None else s_out

    merged: dict[str, Tensor] = {}
    retained_energies: list[float] = []
    use_svd = len(sds) > 1 or anc_sd is not None

    if not use_svd:
        for key, t0 in sds[0].items():
            orig_dtype = t0.dtype
            acc = t0.float().clone()
            if ".lora_B." in key or key.endswith(".lora_b"):
                is_attn = any(tok in key for tok in attn_tokens)
                alpha_g = float(attn_alpha if is_attn else mlp_alpha)
                acc.mul_(alpha_g)
            merged[key] = acc.to(dtype=orig_dtype).contiguous()
    else:
        handled_keys: set[str] = set()
        for key in sds[0]:
            if key in handled_keys:
                continue
            b_suf: str | None = None
            a_suf: str | None = None
            for cand_b, cand_a in (
                (".lora_B.weight", ".lora_A.weight"),
                (".lora_B.default.weight", ".lora_A.default.weight"),
                (".lora_b", ".lora_a"),
            ):
                if key.endswith(cand_b) and (key[: -len(cand_b)] + cand_a) in sds[0]:
                    b_suf, a_suf = cand_b, cand_a
                    break

            if b_suf is not None and a_suf is not None:
                stem = key[: -len(b_suf)]
                key_b = stem + b_suf
                key_a = stem + a_suf
                handled_keys.add(key_b)
                handled_keys.add(key_a)

                is_attn = any(tok in stem for tok in attn_tokens)
                alpha_g = float(attn_alpha if is_attn else mlp_alpha)
                orig_dtype = sds[0][key_b].dtype

                factors: list[tuple[float, Tensor, Tensor]] = []
                for idx, sd in enumerate(sds):
                    s_i = _lora_cfg_scaling(cfgs[idx])
                    coef_i = alpha_g * norm_weights[idx] * (s_i / s_out)
                    factors.append((coef_i, sd[key_b], sd[key_a]))
                if anc_sd is not None and key_b in anc_sd and key_a in anc_sd:
                    coef_anc = (1.0 - alpha_g) * (s_anc / s_out)
                    factors.append((coef_anc, anc_sd[key_b], anc_sd[key_a]))

                b_out, a_out, e_ret = _thin_qr_svd_project_lora(factors, rank_out=rank_out, out_dtype=orig_dtype)
                merged[key_b] = b_out
                merged[key_a] = a_out
                retained_energies.append(e_ret)
            else:
                orig_dtype = sds[0][key].dtype
                acc = torch.zeros_like(sds[0][key], dtype=torch.float32)
                for idx, sd in enumerate(sds):
                    acc.add_(sd[key].float(), alpha=norm_weights[idx])
                if anc_sd is not None and key in anc_sd:
                    is_attn = any(tok in key for tok in attn_tokens)
                    alpha_g = float(attn_alpha if is_attn else mlp_alpha)
                    acc = (1.0 - alpha_g) * anc_sd[key].float() + alpha_g * acc
                merged[key] = acc.to(dtype=orig_dtype).contiguous()
                handled_keys.add(key)

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(dest / "adapter_model.safetensors"))
    (dest / "adapter_config.json").write_text(
        json.dumps(base_cfg, indent=2) + "\n", encoding="utf-8"
    )
    mean_ret = (sum(retained_energies) / len(retained_energies)) if retained_energies else 1.0
    (dest / "myron_meta.json").write_text(
        json.dumps(
            {
                "source_adapters": [str(d) for d in dirs],
                "anchor_adapter": str(anc_path) if anc_path is not None else None,
                "swa_count": len(dirs),
                "attn_alpha": attn_alpha,
                "mlp_alpha": mlp_alpha,
                "merge_method": "thin_qr_svd_weight_space" if use_svd else "exact_linear_scale",
                "mean_svd_retained_energy": round(mean_ret, 6),
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return dest
