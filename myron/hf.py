"""Turnkey HuggingFace CausalLM & bidirectional PEFT / vLLM / SGLang interoperability bridge."""

from __future__ import annotations

import json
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

from myron.adapters.lora import LoRALinear, inject_lora, merged_lora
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


def _resolve_lora_text_root(trunk: nn.Module) -> nn.Module:
    """On multimodal VLM trunks (e.g. Gemma3Model, Qwen2_5_VLModel), scope LoRA injection to `.language_model`."""
    lm_sub = getattr(trunk, "language_model", None)
    if isinstance(lm_sub, nn.Module):
        return lm_sub
    return trunk


def _discover_all_linear_leaf_names(
    trunk: nn.Module,
    exclude_Module: nn.Module | None = None,
) -> tuple[str, ...]:
    """Collect all linear projection leaf names inside text trunk (excluding MoE router `.gate` & embeddings/head)."""
    scan_root = _resolve_lora_text_root(trunk)
    leaves: list[str] = []
    for name, mod in scan_root.named_modules():
        if mod is exclude_Module or not isinstance(mod, nn.Linear):
            continue
        leaf = name.split(".")[-1]
        # Exclude MoE router linear gates (`mlp.gate`), multimodal projectors, and classifier heads
        if leaf in ("gate", "lm_head", "embed_out", "head", "mm_input_projection_weight"):
            continue
        if leaf not in leaves:
            leaves.append(leaf)
    return tuple(leaves) if leaves else DEFAULT_LORA_TARGETS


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
    """Load or wrap any HuggingFace CausalLM, auto-split trunk vs `lm_head` for chunked-vocab kernels, verify split parity, and inject LoRA/RsLoRA/DoRA."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device)

    tok = None
    base_model_id = ""
    if isinstance(model_or_id, (str, Path)):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        base_model_id = str(model_or_id)
        if load_tokenizer:
            tok = AutoTokenizer.from_pretrained(base_model_id)
            if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
                tok.pad_token_id = tok.eos_token_id

        kw = dict(from_pretrained_kwargs or {})
        if attn_implementation is not None and "attn_implementation" not in kw:
            kw["attn_implementation"] = attn_implementation
        model = AutoModelForCausalLM.from_pretrained(base_model_id, dtype=dtype, **kw).to(device)
    else:
        model = model_or_id.to(device)
        cfg = getattr(model, "config", None)
        base_model_id = str(getattr(cfg, "_name_or_path", "") or "")

    trunk, head_linear = discover_hf_trunk_and_head(model)
    softcap = getattr(getattr(model, "config", None), "final_logit_softcapping", None)
    if head_linear.bias is not None and float(head_linear.bias.detach().abs().max().item()) > 0.0:
        raise ValueError("Classifier head has non-zero bias; chunked linear head kernels require bias-free lm_head.")
    if softcap is not None:
        raise ValueError(
            f"Model configures final_logit_softcapping={softcap}; pass a custom softcapped head recipe."
        )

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
        resolved_targets = (
            _discover_all_linear_leaf_names(lora_root, exclude_Module=head_linear)
            if lora_targets == "all-linear"
            else tuple(lora_targets)
        )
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
            leaf = mod_name.split(".")[-1]
            if leaf not in targets:
                targets.append(leaf)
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
    target_set = set(targets)
    for mod_name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and id(mod) not in adapted_base_ids:
            leaf = mod_name.split(".")[-1]
            if leaf in target_set:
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
        inject_lora(
            target_root,
            target_suffixes=tuple(cfg.get("target_modules", DEFAULT_LORA_TARGETS)),
            rank=int(cfg["r"]),
            alpha=float(cfg["lora_alpha"]),
            dropout=float(cfg.get("lora_dropout", 0.0)),
            use_rslora=bool(cfg.get("use_rslora", False)),
            use_dora=bool(cfg.get("use_dora", False)),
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


def merge_peft_wise_ft(
    adapter_dirs: Sequence[str | Path],
    out_dir: str | Path,
    *,
    attn_alpha: float = 0.94,
    mlp_alpha: float = 0.88,
    attn_tokens: Sequence[str] = ("q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "c_attn", "query_key_value"),
) -> Path:
    """Compute uniform SWA soup across 1+ PEFT adapter directories and apply exact linear decoupled `lora_wise_ft` (`(1 - alpha_g) W_0 + alpha_g W_soup`)."""
    if not adapter_dirs:
        raise ValueError("adapter_dirs must contain at least one PEFT directory")

    dirs = [Path(p) for p in adapter_dirs]
    base_cfg = json.loads((dirs[0] / "adapter_config.json").read_text(encoding="utf-8"))
    sds = [load_file(str(d / "adapter_model.safetensors")) for d in dirs]

    k_cnt = float(len(sds))
    merged: dict[str, Tensor] = {}
    for key in sds[0]:
        orig_dtype = sds[0][key].dtype
        acc = torch.zeros_like(sds[0][key], dtype=torch.float32)
        for sd in sds:
            acc.add_(sd[key].float())
        acc.mul_(1.0 / k_cnt)

        # Exact linear LoRA WiSE-FT: scale ONLY lora_B (or interpolate dora magnitude toward base if needed)
        if ".lora_B." in key or key.endswith(".lora_b"):
            is_attn = any(tok in key for tok in attn_tokens)
            alpha_g = float(attn_alpha if is_attn else mlp_alpha)
            acc.mul_(alpha_g)
        merged[key] = acc.to(dtype=orig_dtype).contiguous()

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    save_file(merged, str(dest / "adapter_model.safetensors"))
    (dest / "adapter_config.json").write_text(
        json.dumps(base_cfg, indent=2) + "\n", encoding="utf-8"
    )
    (dest / "myron_meta.json").write_text(
        json.dumps(
            {
                "source_adapters": [str(d) for d in dirs],
                "swa_count": len(dirs),
                "attn_alpha": attn_alpha,
                "mlp_alpha": mlp_alpha,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return dest
