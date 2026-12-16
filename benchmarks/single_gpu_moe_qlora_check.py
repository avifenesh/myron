"""Single-GPU (L4 22.5 GB & A100 40 GB) QLoRA-16 / MoE 18-way stylistic classification benchmark.

Compares Hugging Face Transformers + BitsAndBytes 4-bit NF4 + PEFT `SequenceClassification`
against Myron `load_hf_signature_classifier` (true 2D + 3D MoE NF4 double-quantization,
FP32-master rank-16 LoRA excluding MoE routers, zero-pad `packed_varlen` `varlen_attn`
with activation checkpointing, and selective 6-depth `MultiDepthSpanReadout` +
`OrthogonalSignatureHead`) across context lengths 512, 1024, and 2048 using synthetic
token streams only (zero private data).

Usage:
    PYTHONPATH=. python benchmarks/single_gpu_moe_qlora_check.py \
        --output benchmarks/receipts/single_gpu_moe_qlora_l4.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import bitsandbytes as bnb
import numpy as np
import peft
import torch
import torch.nn.functional as F
import transformers
from torch import nn
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForSequenceClassification,
    BitsAndBytesConfig,
)

from myron.adapters.moe_qlora import load_hf_signature_classifier
from myron.backends.torch_cuda.dist import DistContext
from myron.backends.torch_cuda.finite_update import check_and_clip
from myron.backends.torch_cuda.runner import CudaEngineRunner, TorchTrainState
from myron.protocol import RunConfig
from myron.recipes.orthogonal_signature import (
    OrthogonalSignatureRecipe,
    SignatureBatch,
    compute_orthogonal_signature_loss,
    macro_balanced_accuracy,
)

MODELS: dict[str, dict[str, Any]] = {
    "qwen3_embedding_4b": {
        "repo": "Qwen/Qwen3-Embedding-4B",
        "revision": "5cf2132abc99cad020ac570b19d031efec650f2b",
        "arch_kind": "dense_4b",
        "batch_size": 8,
        "test_bf16_lora": True,
    },
    "olmoe_1b_7b": {
        "repo": "allenai/OLMoE-1B-7B-0125",
        "revision": "9b0c1aa87e34a20052389dce1f0cf01da783f654",
        "arch_kind": "sparse_moe_7b_64e_top8",
        "batch_size": 8,
        "test_bf16_lora": True,
    },
    "qwen3_30b_a3b": {
        "repo": "Qwen/Qwen3-30B-A3B-Base",
        "revision": "1b75feb79f60b8dc6c5bc769a898c206a1c6a4f9",
        "arch_kind": "sparse_moe_30b_128e_top8",
        "batch_size": 4,
        "test_bf16_lora": False,
    },
}


def _cleanup_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _make_batch(
    batch_size: int,
    width: int,
    vocab_size: int,
    *,
    skew: bool,
    device: torch.device,
    seed: int = 107,
) -> tuple[SignatureBatch, int]:
    gen = torch.Generator().manual_seed(seed + width)
    if skew:
        lo = max(64, width // 5)
        lengths = (lo + (width - lo) * torch.linspace(0.0, 1.0, batch_size).pow(1.7)).round().long()
        lengths = lengths[torch.randperm(batch_size, generator=gen)]
    else:
        lengths = torch.full((batch_size,), width, dtype=torch.long)

    hi_tok = min(max(vocab_size - 8, 512), 32000)
    ids = torch.randint(32, hi_tok, (batch_size, width), generator=gen)
    valid = torch.arange(width)[None, :] < lengths[:, None]
    ids.masked_fill_(~valid, 0)
    labels = torch.arange(batch_size, dtype=torch.long) % min(18, max(2, batch_size // 2))
    families = labels // 3
    groups = torch.arange(batch_size, dtype=torch.long) // 2
    valid_tokens = int(lengths.sum().item())
    batch = SignatureBatch(
        input_ids=ids.to(device),
        attention_mask=valid.long().to(device),
        labels=labels.to(device),
        family_ids=families.to(device),
        prompt_group_ids=groups.to(device),
    )
    return batch, valid_tokens


def _host_ram_gib() -> float:
    pages = os.sysconf("SC_PHYS_PAGES")
    page_size = os.sysconf("SC_PAGE_SIZE")
    return float(pages * page_size) / (1024.0**3)


class _LastTokenSeqClsWrapper(nn.Module):
    """Standard HF last-non-pad-token 18-way head for trunks lacking AutoModelForSequenceClassification."""

    def __init__(self, trunk: nn.Module, num_labels: int = 18) -> None:
        super().__init__()
        self.model = trunk
        self.config = trunk.config
        dev = next(trunk.parameters()).device
        self.score = nn.Linear(int(trunk.config.hidden_size), num_labels, bias=False, device=dev, dtype=torch.bfloat16)

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs: dict[str, Any] | None = None) -> None:
        if hasattr(self.model, "activation_checkpointing_enable"):
            self.model.activation_checkpointing_enable(activation_checkpointing_kwargs=gradient_checkpointing_kwargs)
        elif hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Any:
        out = self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True)
        h = out.last_hidden_state
        last_idx = (attention_mask.long().sum(dim=1) - 1).clamp_min(0)
        pooled = h[torch.arange(h.shape[0], device=h.device), last_idx]
        logits = self.score(pooled.to(self.score.weight.dtype))
        return type("_SeqClsOut", (), {"logits": logits})()


def _load_hf_peft_seqcls_model(
    repo: str,
    revision: str,
    num_labels: int,
    device: torch.device,
    *,
    use_checkpointing: bool,
    target_modules: list[str],
) -> tuple[nn.Module, bool]:
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    auto_supported = True
    try:
        base: nn.Module = AutoModelForSequenceClassification.from_pretrained(
            repo,
            revision=revision,
            local_files_only=True,
            num_labels=num_labels,
            quantization_config=bnb_cfg,
            dtype=torch.bfloat16,
            device_map={"": device.index or 0},
        )
        task_type: str | None = "SEQ_CLS"
        modules_to_save: list[str] | None = None
    except ValueError as exc:
        if "Unrecognized configuration class" not in str(exc):
            raise
        auto_supported = False
        trunk = AutoModel.from_pretrained(
            repo,
            revision=revision,
            local_files_only=True,
            quantization_config=bnb_cfg,
            dtype=torch.bfloat16,
            device_map={"": device.index or 0},
        )
        if getattr(trunk.config, "pad_token_id", None) is None:
            trunk.config.pad_token_id = 0
        if hasattr(trunk.config, "use_cache"):
            trunk.config.use_cache = False
        trunk = peft.prepare_model_for_kbit_training(
            trunk,
            use_gradient_checkpointing=use_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
        peft_trunk = peft.get_peft_model(
            trunk,
            peft.LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0.05,
                bias="none",
                target_modules=target_modules,
            ),
        )
        wrapped = _LastTokenSeqClsWrapper(peft_trunk, num_labels=num_labels)
        wrapped.score.requires_grad_(True)
        return wrapped, auto_supported

    if getattr(base.config, "pad_token_id", None) is None:
        base.config.pad_token_id = 0
    if hasattr(base.config, "use_cache"):
        base.config.use_cache = False
    base = peft.prepare_model_for_kbit_training(
        base,
        use_gradient_checkpointing=use_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    lora_cfg = peft.LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type=task_type,
        target_modules=target_modules,
        modules_to_save=modules_to_save,
    )
    return peft.get_peft_model(base, lora_cfg), auto_supported


def _measure_hf_peft_seqcls(
    repo: str,
    revision: str,
    batch_size: int,
    regimes: list[tuple[str, int, bool]],
    device: torch.device,
    warmup: int,
    steps: int,
) -> dict[str, Any]:
    _cleanup_cuda()
    vram_total_gib = torch.cuda.get_device_properties(device).total_memory / (1024.0**3)
    host_ram = _host_ram_gib()

    # Check whether Transformers 5.x unquantized 3D MoE experts exceed host RAM / GPU VRAM before OS OOM.
    cfg = AutoConfig.from_pretrained(repo, revision=revision, local_files_only=True)
    num_experts = int(getattr(cfg, "num_experts", getattr(cfg, "num_local_experts", 0)) or 0)
    if num_experts > 0:
        num_layers = int(cfg.num_hidden_layers)
        h_dim = int(cfg.hidden_size)
        inter = int(getattr(cfg, "moe_intermediate_size", getattr(cfg, "intermediate_size", 0)))
        expert_bf16_gib = (num_layers * num_experts * 3 * h_dim * inter * 2) / (1024.0**3)
    else:
        expert_bf16_gib = 0.0

    if expert_bf16_gib > vram_total_gib * 0.96 or expert_bf16_gib > host_ram * 0.90:
        return {
            "loaded": False,
            "reason": (
                f"Transformers BitsAndBytesConfig leaves 3D MoE experts in BF16 "
                f"({expert_bf16_gib:.2f} GiB > available {min(vram_total_gib, host_ram):.2f} GiB)"
            ),
            "unquantized_3d_experts_bf16_gib": round(expert_bf16_gib, 3),
            "regimes": {},
        }

    t_load = time.perf_counter()
    try:
        t_mods = (
            ["q_proj", "k_proj", "v_proj", "o_proj"]
            if num_experts > 0
            else ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        )
        model, auto_supported = _load_hf_peft_seqcls_model(
            repo,
            revision,
            18,
            device,
            use_checkpointing=True,
            target_modules=t_mods,
        )
        model.train()
    except (torch.cuda.OutOfMemoryError, RuntimeError, MemoryError, ValueError) as exc:
        _cleanup_cuda()
        return {"loaded": False, "reason": str(exc)[:240], "regimes": {}}

    load_s = time.perf_counter() - t_load
    torch.cuda.synchronize()
    static_gib = torch.cuda.memory_allocated(device) / (1024.0**3)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_uint8_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.dtype == torch.uint8)
    n_bf16_frozen_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
        if not p.requires_grad and p.dtype in (torch.bfloat16, torch.float16, torch.float32)
    )

    out_regimes: dict[str, Any] = {}
    vocab_size = int(model.config.vocab_size)
    for r_name, width, skew in regimes:
        _cleanup_cuda()
        batch, valid_toks = _make_batch(batch_size, width, vocab_size, skew=skew, device=device)
        opt = torch.optim.AdamW(trainable, lr=0.0, betas=(0.9, 0.95), fused=True)
        samples_ms: list[float] = []
        try:
            for step_i in range(warmup + steps):
                opt.zero_grad(set_to_none=True)
                if step_i == warmup:
                    torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = model(input_ids=batch.input_ids, attention_mask=batch.attention_mask).logits
                    loss = F.cross_entropy(logits.float(), batch.labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step()
                torch.cuda.synchronize(device)
                dt_ms = (time.perf_counter() - t0) * 1e3
                if step_i >= warmup:
                    samples_ms.append(dt_ms)
            peak_gib = torch.cuda.max_memory_allocated(device) / (1024.0**3)
            med_ms = statistics.median(samples_ms)
            out_regimes[r_name] = {
                "fits": True,
                "width": width,
                "skew": skew,
                "batch_size": batch_size,
                "valid_tokens": valid_toks,
                "padded_tokens": batch_size * width,
                "median_ms": round(med_ms, 3),
                "samples_ms": [round(x, 3) for x in samples_ms],
                "rows_per_s": round(batch_size / (med_ms / 1e3), 2),
                "valid_tokens_per_s": round(valid_toks / (med_ms / 1e3), 1),
                "padded_tokens_per_s": round((batch_size * width) / (med_ms / 1e3), 1),
                "peak_gib": round(peak_gib, 3),
            }
        except torch.cuda.OutOfMemoryError as exc:
            out_regimes[r_name] = {
                "fits": False,
                "width": width,
                "skew": skew,
                "batch_size": batch_size,
                "reason": str(exc)[:200],
            }
        finally:
            del opt
            model.zero_grad(set_to_none=True)
            _cleanup_cuda()

    del model, trainable
    _cleanup_cuda()
    return {
        "loaded": True,
        "auto_model_for_seqcls_supported": auto_supported,
        "load_seconds": round(load_s, 2),
        "static_gib": round(static_gib, 3),
        "trainable_params": n_trainable,
        "quantized_uint8_gib": round(n_uint8_bytes / (1024.0**3), 3),
        "unquantized_frozen_float_gib": round(n_bf16_frozen_bytes / (1024.0**3), 3),
        "regimes": out_regimes,
    }


def _measure_myron_signature(
    repo: str,
    revision: str,
    batch_size: int,
    regimes: list[tuple[str, int, bool]],
    device: torch.device,
    *,
    load_in_4bit: bool,
    warmup: int,
    steps: int,
) -> dict[str, Any]:
    _cleanup_cuda()
    vram_total_gib = torch.cuda.get_device_properties(device).total_memory / (1024.0**3)
    if not load_in_4bit:
        cfg = AutoConfig.from_pretrained(repo, revision=revision, local_files_only=True)
        num_experts = int(getattr(cfg, "num_experts", getattr(cfg, "num_local_experts", 0)) or 0)
        if num_experts > 0:
            est_gib = (
                int(cfg.num_hidden_layers)
                * num_experts
                * 3
                * int(cfg.hidden_size)
                * int(getattr(cfg, "moe_intermediate_size", getattr(cfg, "intermediate_size", 0)))
                * 2
            ) / (1024.0**3) + 1.5
            if est_gib > vram_total_gib * 0.90:
                return {
                    "loaded": False,
                    "reason": f"BF16 unquantized trunk ({est_gib:.2f} GiB) exceeds {vram_total_gib:.2f} GiB GPU",
                    "regimes": {},
                }

    t_load = time.perf_counter()
    try:
        model = load_hf_signature_classifier(
            repo,
            revision=revision,
            local_files_only=True,
            n_target_classes=18,
            depths=6,
            load_in_4bit=load_in_4bit,
            compute_dtype=torch.bfloat16,
            lora_r=16,
            lora_alpha=32.0,
            lora_dropout=0.05,
            lora_moe_experts=True,
            gradient_checkpointing=True,
            packed_varlen=True,
            selective_hidden_states=True,
            device=device,
        )
        model.train()
    except (torch.cuda.OutOfMemoryError, RuntimeError, MemoryError) as exc:
        _cleanup_cuda()
        return {"loaded": False, "reason": str(exc)[:240], "regimes": {}}

    load_s = time.perf_counter() - t_load
    torch.cuda.synchronize(device)
    static_gib = torch.cuda.memory_allocated(device) / (1024.0**3)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert all(p.dtype == torch.float32 for p in trainable), "Expected FP32 master trainable weights"
    n_trainable = sum(p.numel() for p in trainable)
    n_uint8_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.dtype == torch.uint8)
    n_bf16_frozen_bytes = sum(
        p.numel() * p.element_size()
        for p in model.parameters()
        if not p.requires_grad and p.dtype in (torch.bfloat16, torch.float16, torch.float32)
    )

    ctx = DistContext()
    vocab_size = int(model.backbone.config.vocab_size)
    out_regimes: dict[str, Any] = {}

    for r_name, width, skew in regimes:
        _cleanup_cuda()
        batch, valid_toks = _make_batch(batch_size, width, vocab_size, skew=skew, device=device)
        opt = torch.optim.AdamW(trainable, lr=0.0, betas=(0.9, 0.95), fused=True)
        samples_ms: list[float] = []
        try:
            for step_i in range(warmup + steps):
                opt.zero_grad(set_to_none=True)
                if step_i == warmup:
                    torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                loss, _ = compute_orthogonal_signature_loss(model, batch)
                loss.backward()
                check_and_clip(trainable, float(loss.detach().item()), 1.0, ctx)
                opt.step()
                torch.cuda.synchronize(device)
                dt_ms = (time.perf_counter() - t0) * 1e3
                if step_i >= warmup:
                    samples_ms.append(dt_ms)
            peak_gib = torch.cuda.max_memory_allocated(device) / (1024.0**3)
            med_ms = statistics.median(samples_ms)
            out_regimes[r_name] = {
                "fits": True,
                "width": width,
                "skew": skew,
                "batch_size": batch_size,
                "valid_tokens": valid_toks,
                "padded_tokens": batch_size * width,
                "median_ms": round(med_ms, 3),
                "samples_ms": [round(x, 3) for x in samples_ms],
                "rows_per_s": round(batch_size / (med_ms / 1e3), 2),
                "valid_tokens_per_s": round(valid_toks / (med_ms / 1e3), 1),
                "padded_tokens_per_s": round((batch_size * width) / (med_ms / 1e3), 1),
                "peak_gib": round(peak_gib, 3),
            }
        except torch.cuda.OutOfMemoryError as exc:
            out_regimes[r_name] = {
                "fits": False,
                "width": width,
                "skew": skew,
                "batch_size": batch_size,
                "reason": str(exc)[:200],
            }
        finally:
            del opt
            model.zero_grad(set_to_none=True)
            _cleanup_cuda()

    del model, trainable
    _cleanup_cuda()
    return {
        "loaded": True,
        "load_seconds": round(load_s, 2),
        "static_gib": round(static_gib, 3),
        "trainable_params": n_trainable,
        "fp32_master_adapters_and_head": True,
        "quantized_uint8_gib": round(n_uint8_bytes / (1024.0**3), 3),
        "unquantized_frozen_float_gib": round(n_bf16_frozen_bytes / (1024.0**3), 3),
        "regimes": out_regimes,
    }


def _stylistic_prompt_confound_probe(device: torch.device) -> dict[str, Any]:
    """Synthetic prompt-confounded stylistic generalization probe + strict QLoRA CUDA resume gate.

    Constructs 18 synthetic authors across 6 prompt templates where training correlates each
    prompt prefix & trailing EOS marker strongly with 3 dominant authors (85% correlation),
    while true author identity resides in early/mid-sequence cadence bigrams and positional spans.
    Evaluates on a prompt-swapped held-out synthetic split (unseen author x prompt pairings).
    """
    _cleanup_cuda()
    repo = MODELS["olmoe_1b_7b"]["repo"]
    rev = MODELS["olmoe_1b_7b"]["revision"]

    gen = torch.Generator().manual_seed(20261216)
    n_classes = 18
    n_prompts = 6
    seq_len = 128

    prompt_headers = torch.randint(200, 900, (n_prompts, 28), generator=gen)
    prompt_footers = torch.randint(900, 1600, (n_prompts, 28), generator=gen)
    author_open_motifs = torch.randint(1600, 4000, (n_classes, 16), generator=gen)
    author_mid_motifs = torch.randint(4000, 7000, (n_classes, 16), generator=gen)

    def make_split(n_per_class: int, swapped: bool, seed_off: int) -> SignatureBatch:
        g = torch.Generator().manual_seed(9000 + seed_off)
        rows_ids: list[torch.Tensor] = []
        rows_mask: list[torch.Tensor] = []
        labels: list[int] = []
        fams: list[int] = []
        pgs: list[int] = []
        for c in range(n_classes):
            for j in range(n_per_class):
                if not swapped:
                    # 85% correlated prompt shortcut in training!
                    p_id = (c // 3) if (j % 7 != 0) else ((c // 3 + 1 + (j % 5)) % n_prompts)
                else:
                    # Held-out evaluation swaps every author onto a DIFFERENT prompt topic!
                    p_id = (c // 3 + 1 + (j % (n_prompts - 1))) % n_prompts

                actual_len = int(torch.randint(96, seq_len + 1, (1,), generator=g).item())
                noise = torch.randint(7000, 15000, (actual_len,), generator=g)
                # Place prompt topic at both start (tokens 1..20) and end (last 24 tokens before EOS)!
                # Vanilla last-token SequenceClassification looks right at the prompt-correlated tail!
                noise[1:21] = prompt_headers[p_id, :20]
                noise[actual_len - 24 : actual_len] = prompt_footers[p_id, :24]
                # Place true stylistic signature in early-body & middle positional thirds!
                noise[22:34] = author_open_motifs[c, :12]
                mid_pos = actual_len // 2 - 6
                noise[mid_pos : mid_pos + 12] = author_mid_motifs[c, :12]

                padded = torch.zeros(seq_len, dtype=torch.long)
                padded[:actual_len] = noise
                m = torch.zeros(seq_len, dtype=torch.long)
                m[:actual_len] = 1
                rows_ids.append(padded)
                rows_mask.append(m)
                labels.append(c)
                fams.append(c // 3)
                pgs.append(p_id)

        perm = torch.randperm(len(labels), generator=g)
        return SignatureBatch(
            input_ids=torch.stack(rows_ids)[perm],
            attention_mask=torch.stack(rows_mask)[perm],
            labels=torch.tensor(labels, dtype=torch.long)[perm],
            family_ids=torch.tensor(fams, dtype=torch.long)[perm],
            prompt_group_ids=torch.tensor(pgs, dtype=torch.long)[perm],
        )

    train_full = make_split(12, swapped=False, seed_off=1)  # 216 rows
    test_swapped = make_split(8, swapped=True, seed_off=2)  # 144 rows
    bs = 36
    n_steps = 24

    # 1. Baseline: HF PEFT QLoRA-16 last-token SequenceClassification
    hf_ba_swapped: float | None = None
    hf_oom_reason: str | None = None
    try:
        hf_model, _ = _load_hf_peft_seqcls_model(
            repo,
            rev,
            n_classes,
            device,
            use_checkpointing=True,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        )
        hf_model.train()
        hf_trainable = [p for p in hf_model.parameters() if p.requires_grad]
        hf_opt = torch.optim.AdamW(hf_trainable, lr=4e-4, weight_decay=0.01)
        for s in range(n_steps):
            idx0 = (s * bs) % len(train_full.labels)
            sl = slice(idx0, idx0 + bs)
            hf_opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = hf_model(
                    input_ids=train_full.input_ids[sl].to(device),
                    attention_mask=train_full.attention_mask[sl].to(device),
                ).logits
                loss = F.cross_entropy(out.float(), train_full.labels[sl].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(hf_trainable, 1.0)
            hf_opt.step()

        hf_model.eval()
        hf_preds: list[np.ndarray] = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(test_swapped.labels), bs):
                sl = slice(i, i + bs)
                lg = hf_model(
                    input_ids=test_swapped.input_ids[sl].to(device),
                    attention_mask=test_swapped.attention_mask[sl].to(device),
                ).logits
                hf_preds.append(lg.float().argmax(dim=-1).cpu().numpy())
        hf_ba_swapped = round(
            macro_balanced_accuracy(test_swapped.labels.numpy(), np.concatenate(hf_preds), n_classes=n_classes),
            5,
        )
        del hf_model, hf_trainable, hf_opt
    except (torch.cuda.OutOfMemoryError, RuntimeError, MemoryError) as exc:
        hf_oom_reason = str(exc)[:220]
    _cleanup_cuda()

    # 2. Myron: True 3D+2D NF4 QLoRA-16 + 6-depth MultiDepthSpanReadout + OrthogonalSignatureHead
    myron_clf = load_hf_signature_classifier(
        repo,
        revision=rev,
        local_files_only=True,
        n_target_classes=n_classes,
        depths=6,
        load_in_4bit=True,
        compute_dtype=torch.bfloat16,
        lora_r=16,
        lora_alpha=32.0,
        lora_dropout=0.05,
        lora_moe_experts=True,
        gradient_checkpointing=True,
        packed_varlen=True,
        selective_hidden_states=True,
        device=device,
    )
    myron_clf.train()
    m_params = [p for p in myron_clf.parameters() if p.requires_grad]
    m_opt = torch.optim.AdamW(m_params, lr=4e-4, weight_decay=0.01)
    for s in range(n_steps):
        idx0 = (s * bs) % len(train_full.labels)
        sl = slice(idx0, idx0 + bs)
        sub_b = SignatureBatch(
            input_ids=train_full.input_ids[sl].to(device),
            attention_mask=train_full.attention_mask[sl].to(device),
            labels=train_full.labels[sl].to(device),
            family_ids=train_full.family_ids[sl].to(device),
            prompt_group_ids=train_full.prompt_group_ids[sl].to(device),
        )
        m_opt.zero_grad(set_to_none=True)
        loss_m, _ = compute_orthogonal_signature_loss(myron_clf, sub_b)
        loss_m.backward()
        torch.nn.utils.clip_grad_norm_(m_params, 1.0)
        m_opt.step()

    myron_clf.eval()
    eval_batches = [
        SignatureBatch(
            input_ids=test_swapped.input_ids[i : i + bs],
            attention_mask=test_swapped.attention_mask[i : i + bs],
            labels=test_swapped.labels[i : i + bs],
            family_ids=test_swapped.family_ids[i : i + bs],
            prompt_group_ids=test_swapped.prompt_group_ids[i : i + bs],
        )
        for i in range(0, len(test_swapped.labels), bs)
    ]
    dummy_recipe = OrthogonalSignatureRecipe(
        state_builder=lambda _c, m=myron_clf: TorchTrainState(model=m),
        data_builder=lambda _c: ([], {}),
    )
    slice_metric = dummy_recipe.evaluate_slice(TorchTrainState(model=myron_clf), "swapped", eval_batches)
    del myron_clf, m_params, m_opt
    _cleanup_cuda()

    # 3. Strict CUDA QLoRA 2+2-step restart gate (deterministic algorithms)
    prev_det = torch.are_deterministic_algorithms_enabled()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        mini_batch = SignatureBatch(
            input_ids=train_full.input_ids[:8],
            attention_mask=train_full.attention_mask[:8],
            labels=train_full.labels[:8],
            family_ids=train_full.family_ids[:8],
            prompt_group_ids=train_full.prompt_group_ids[:8],
        )

        def build_det_clf() -> TorchTrainState:
            torch.manual_seed(5150)
            c = load_hf_signature_classifier(
                repo,
                revision=rev,
                local_files_only=True,
                n_target_classes=n_classes,
                depths=6,
                load_in_4bit=True,
                compute_dtype=torch.bfloat16,
                lora_r=16,
                lora_alpha=32.0,
                lora_dropout=0.0,
                head_dropout=0.0,
                lora_moe_experts=True,
                gradient_checkpointing=True,
                packed_varlen=True,
                selective_hidden_states=True,
                device=device,
            )
            return TorchTrainState(model=c)

        class _Stop2(RuntimeError):
            pass

        with tempfile.TemporaryDirectory() as td:
            tpath = Path(td)
            holder_full: list[nn.Module] = []
            holder_res: list[nn.Module] = []

            def sb_full(_c: RunConfig, out: list[nn.Module] = holder_full) -> TorchTrainState:
                st = build_det_clf()
                out.append(st.model)
                return st

            def sb_res(_c: RunConfig, out: list[nn.Module] = holder_res) -> TorchTrainState:
                st = build_det_clf()
                out.append(st.model)
                return st

            def db_full(_c: RunConfig):
                def s():
                    while True:
                        yield mini_batch

                return s(), {"val": [mini_batch]}

            def db_stop2(_c: RunConfig):
                def s():
                    for k in range(10):
                        if k == 2:
                            raise _Stop2()
                        yield mini_batch

                return s(), {"val": [mini_batch]}

            rc_full = RunConfig(
                run_dir=tpath / "full",
                total_steps=4,
                warmup_steps=1,
                lr=2e-4,
                eval_every=4,
                ckpt_every=2,
                primary_metric="val",
                higher_is_better=True,
                save_trainable_only=True,
                torch_strict_partial_resume=True,
                torch_rank_rng=True,
            )
            CudaEngineRunner(rc_full).run(OrthogonalSignatureRecipe(sb_full, db_full))

            rc_res = RunConfig(
                run_dir=tpath / "res",
                total_steps=4,
                warmup_steps=1,
                lr=2e-4,
                eval_every=4,
                ckpt_every=2,
                primary_metric="val",
                higher_is_better=True,
                save_trainable_only=True,
                torch_strict_partial_resume=True,
                torch_rank_rng=True,
            )
            try:
                CudaEngineRunner(rc_res).run(OrthogonalSignatureRecipe(sb_res, db_stop2))
            except _Stop2:
                pass
            CudaEngineRunner(rc_res).run(OrthogonalSignatureRecipe(sb_res, db_full))

            m_full = holder_full[-1]
            m_res = holder_res[-1]
            max_diff = max(
                float((p1.detach().float() - p2.detach().float()).abs().max().item())
                for (_, p1), (_, p2) in zip(
                    m_full.named_parameters(), m_res.named_parameters(), strict=True
                )
                if p1.requires_grad
            )
            ckpt_bytes = (tpath / "res" / "ckpt" / "latest" / "trainer_state.pt").stat().st_size
            del holder_full, holder_res, m_full, m_res
    finally:
        torch.use_deterministic_algorithms(prev_det)
        _cleanup_cuda()

    out_probe: dict[str, Any] = {
        "task": (
            "Synthetic 18-author stylistic classification under 85% prompt-shortcut confound, "
            "evaluated on prompt-swapped test split"
        ),
        "backbone": repo,
        "steps": n_steps,
        "batch_size": bs,
        "hf_peft_qlora16_last_token_seqcls_swapped_ba": hf_ba_swapped,
        "myron_qlora16_multidepth_ortho_swapped_ba_raw": slice_metric.aux.get("ba_raw"),
        "myron_qlora16_multidepth_ortho_swapped_ba_sinkhorn": slice_metric.aux.get("ba_sinkhorn"),
        "myron_qlora16_multidepth_ortho_swapped_ba_ortho_dp": slice_metric.aux.get("ba_ortho_dp"),
        "strict_partial_qlora_cuda_restart_2plus2_max_param_diff": max_diff,
        "strict_partial_qlora_checkpoint_mib": round(ckpt_bytes / (1024.0**2), 3),
    }
    if hf_oom_reason is not None:
        out_probe["hf_peft_qlora16_oom_reason"] = hf_oom_reason
    return out_probe


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-partial", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["qwen3_embedding_4b", "olmoe_1b_7b", "qwen3_30b_a3b"],
        choices=list(MODELS),
    )
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for single_gpu_moe_qlora_check")

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    regimes: list[tuple[str, int, bool]] = [
        ("skewed_512", 512, True),
        ("skewed_1024", 1024, True),
        ("skewed_2048", 2048, True),
        ("uniform_1024", 1024, False),
    ]

    results: dict[str, Any] = {}
    if args.resume_partial and args.output.is_file():
        prior = json.loads(args.output.read_text(encoding="utf-8"))
        if isinstance(prior.get("models"), dict):
            results.update(prior["models"])
            print(f"Resumed completed models from {args.output}: {list(results)}", flush=True)

    for m_key in args.models:
        if m_key in results:
            print(f"=== Skipping already-completed {m_key} ===", flush=True)
            continue
        spec = MODELS[m_key]
        repo = spec["repo"]
        rev = spec["revision"]
        bs = int(spec["batch_size"])
        print(f"=== Benchmarking {m_key} ({repo}) B={bs} ===", flush=True)

        hf_res = _measure_hf_peft_seqcls(repo, rev, bs, regimes, device, args.warmup, args.steps)
        print(
            f"  [HF PEFT QLoRA-16 SeqCls] loaded={hf_res.get('loaded')} static={hf_res.get('static_gib')}",
            flush=True,
        )

        myron_q4 = _measure_myron_signature(
            repo, rev, bs, regimes, device, load_in_4bit=True, warmup=args.warmup, steps=args.steps
        )
        print(
            f"  [Myron QLoRA-16 Varlen]   loaded={myron_q4.get('loaded')} static={myron_q4.get('static_gib')}",
            flush=True,
        )

        arms: dict[str, Any] = {
            "hf_peft_qlora16_seqcls": hf_res,
            "myron_qlora16_packed_varlen": myron_q4,
        }
        if spec["test_bf16_lora"]:
            myron_bf16 = _measure_myron_signature(
                repo, rev, bs, regimes, device, load_in_4bit=False, warmup=args.warmup, steps=args.steps
            )
            print(
                "  [Myron BF16 LoRA-16 Varlen] "
                f"loaded={myron_bf16.get('loaded')} static={myron_bf16.get('static_gib')}",
                flush=True,
            )
            arms["myron_bf16_lora16_packed_varlen"] = myron_bf16

        speedups: dict[str, Any] = {}
        for r_name, _, _ in regimes:
            r_hf = hf_res.get("regimes", {}).get(r_name, {})
            r_my = myron_q4.get("regimes", {}).get(r_name, {})
            if r_hf.get("fits") and r_my.get("fits"):
                speedups[r_name] = {
                    "myron_qlora16_vs_hf_peft_speedup": round(r_hf["median_ms"] / r_my["median_ms"], 3),
                    "peak_gib_delta": round(r_my["peak_gib"] - r_hf["peak_gib"], 3),
                }
            elif r_my.get("fits") and not r_hf.get("fits"):
                speedups[r_name] = {"myron_qlora16_fits_where_hf_peft_failed": True}
        results[m_key] = {
            "repo": repo,
            "revision": rev,
            "arch_kind": spec["arch_kind"],
            "batch_size": bs,
            "arms": arms,
            "comparisons": speedups,
        }
        # Flush incremental checkpoint after each model completes.
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps({"partial": True, "models": results}, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    print("=== Running synthetic prompt-confound stylistic probe & strict QLoRA CUDA resume gate ===", flush=True)
    probe = _stylistic_prompt_confound_probe(device)

    payload = {
        "benchmark": "single_gpu_moe_qlora_stylistic_classification_18way",
        "device": props.name,
        "device_total_gib": round(props.total_memory / (1024.0**3), 3),
        "host_ram_gib": round(_host_ram_gib(), 2),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "bitsandbytes": bnb.__version__,
        "numpy": np.__version__,
        "notes": (
            "Synthetic token IDs only (zero private data). Zero-LR AdamW timed across forward, loss, "
            "backward, gradient clipping, and fused AdamW step after warmup. Prompt-confound probe uses "
            "synthetic token motifs only."
        ),
        "models": results,
        "stylistic_and_resume_gate": probe,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"WROTE {args.output}", flush=True)


if __name__ == "__main__":
    main()
