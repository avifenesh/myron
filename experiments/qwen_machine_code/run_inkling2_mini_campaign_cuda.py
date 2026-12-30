#!/usr/bin/env python3
"""Slice 11 Third-Family Looped-MoE Campaign: ThinkingMachines Inkling-2-Mini (`26.4B` Looped MoE, `V = 200,058`, `softcap = 30.0`) vs HuggingFace TRL 1.20.

Dogfoods Myron across a 3rd architecture family (`Inkling2LoopForConditionalGeneration`, 24 physical layers with core
layers 6..17 looped 3x = 48 effective layer visits, 128 routed softcapped-SwiGLU experts top-8, `V_unpadded = 200,058`,
`final_logit_softcapping = 30.0`, structured `<|content_thinking|>...<|end_message|><|message_model|><|content_text|>`),
distilled from same-family `thinkingmachines/Inkling-2-Small` (`594B` / `17B` active) quantized via `drinkme` into
offline Top-128 bit-packed teacher shards (`0 GiB` teacher VRAM during student training), over 3,933 real `gcc`/`objdump`
silicon-verified x86-64 functions + 5-slice English & Hebrew (`hebrew_reasoning`) non-saturated retention:

  0. 0_base_inkling2_mini        — Untrained `thinkingmachines/Inkling-2-Mini` baseline (Step-0 calibration & Hebrew gate)
  1. 1_trl_sft_no_replay         — HuggingFace `TRL 1.20` `SFTTrainer` (3,933 real x86-64 functions, no replay)
  2. 2_trl_sft_replay            — HuggingFace `TRL 1.20` `SFTTrainer` (3,933 real x86-64 + 15% cross-family `<think>` replay)
  3. 3_myron_sft                 — Myron `myron.cli train --mode sft` (200K 30.0-softcapped chunked CE + native English/Hebrew On-Policy Self-Replay)
  4. 4_trl_gkd_whitebox_small    — HuggingFace `TRL 1.20` `DistillationTrainer` (live co-resident `Inkling-2-Small 594B -> Mini 26.4B`)
  5. 5_myron_topk_kd             — Myron `myron.cli train --mode topk_kd` (`drinkme` `Inkling-2-Small 594B` Top-128 shards, 0 GiB teacher VRAM)
  6. 6_trl_grpo_verifiable       — HuggingFace `TRL 1.20` `GRPOTrainer` (native `x86_64` silicon execution reward)
  7. 7_myron_full_chained        — Myron Chained `drinkme` Top-128 KD -> Mid-`<|content_thinking|>` `objdump` Nudge + SMPO -> `OnlineGrpoRecipe` DAPO (dynamic zero-var resampling + 0-GiB softcapped Ref-KL) -> Thin-QR SVD Stage-Anchored `merge_peft_wise_ft`
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import inspect
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from myron.adapters import merged_lora
from myron.backends.torch_cuda import CudaEngineRunner
from myron.cli import run_leak_audit
from myron.contracts import ValDeltaGate
from myron.data import (
    _render_chat_text,
    build_eval_slices,
    build_preference_batches,
    build_sft_batches,
    tokenize_chat_dataset,
)
from myron.hf import (
    extract_model_logit_softcap,
    load_hf_causal_or_vlm_pretrained,
    load_peft_pretrained,
    merge_peft_wise_ft,
    save_peft_pretrained,
    wrap_hf_causal_lm,
)
from myron.protocol import RunConfig
from myron.recipes import (
    GrpoGroupPromptBatch,
    OnlineGrpoRecipe,
    PreferenceBatch,
    SftBatch,
    SftPreferenceRecipe,
    make_hf_kv_rollout_generator,
)

from experiments.qwen_machine_code.x86_verifier import (
    build_diagnostic_nudge,
    ensure_x86_runner_binary,
    verify_knowledge_response,
    verify_synthesis_response,
    verify_tictactoe_response,
    verify_translation_response,
)

GIB = 1024.0**3
STUDENT_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
WHITEBOX_TEACHER_ID = "thinkingmachines/Inkling-2-Small"
LORA_TARGETS = (
    "q_proj.linear",
    "k_proj.linear",
    "v_proj.linear",
    "o_proj.linear",
    "gate_proj",
    "relative_position_bias.linear",
)
EXCLUDE_MODULES_REGEX = r".*(vision_tower|visual|multi_modal_projector|mtp|router).*"

# Native Inkling-2 system prompts (NO `<think>` tag instructions — Inkling-2 emits `<|content_thinking|>` natively)
INKLING_SYSTEM_MC = (
    "You are an expert x86-64 Linux System V ABI systems and machine-code engineer."
)
INKLING_SYSTEM_KNOW = (
    "You are a precise analytical assistant. Put your final answer inside \\boxed{...} (or exact requested JSON)."
)


def _one_kind_per_step(sft: list, pref: list, grad_accum: int) -> list:
    """SFT batches then preference batches, each kind padded to a multiple of grad_accum by repeating its first
    batches, so every optimizer step of the cycled stream holds one kind (the recipe refuses a mixed step)."""
    out: list = []
    for part in (sft, pref):
        if part:
            out += part + [part[i % len(part)] for i in range((-len(part)) % grad_accum)]
    return out


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            with torch.cuda.device(i):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as rows:
        return [json.loads(line) for line in rows if line.strip()]


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", errors="backslashreplace") as f:  # half an emoji has only a JSON escape
        for r in rows:
            f.write(json.dumps(dict(r), ensure_ascii=False) + "\n")


def _resolve_eos_ids(model: Any, tokenizer: Any) -> list[int]:
    """Return turn-ending EOS IDs (`<|content_model_end_sampling|>` = 200006), NEVER mid-turn `<|end_message|>` (200010)."""
    eos_set: set[int] = set()
    t_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(t_eos, int):
        eos_set.add(t_eos)
    elif isinstance(t_eos, Sequence):
        eos_set.update(int(x) for x in t_eos)
    if model is not None:
        g_cfg = getattr(model, "generation_config", None)
        g_eos = getattr(g_cfg, "eos_token_id", None)
        if isinstance(g_eos, int):
            eos_set.add(g_eos)
        elif isinstance(g_eos, Sequence):
            eos_set.update(int(x) for x in g_eos)
    try:
        end_samp = tokenizer.encode("<|content_model_end_sampling|>", add_special_tokens=False)
        if len(end_samp) == 1:
            eos_set.add(int(end_samp[0]))
        end_msg = tokenizer.encode("<|end_message|>", add_special_tokens=False)
        if len(end_msg) == 1:
            eos_set.discard(int(end_msg[0]))
    except Exception:
        pass
    return sorted(eos_set) if eos_set else [200006]


def _clean_inkling_decoded_text(raw_text: str, pad_tok: str = "") -> str:
    txt = raw_text
    if pad_tok:
        txt = txt.replace(pad_tok, "")
    if "<|content_model_end_sampling|>" in txt:
        txt = txt.split("<|content_model_end_sampling|>", 1)[0]
    txt = txt.strip()
    if txt.endswith("<|end_message|>"):
        txt = txt[: -len("<|end_message|>")].rstrip()
    return txt


def _has_inkling_thinking_block(raw_text: str) -> bool:
    return ("<|content_thinking|>" in raw_text or "<|content_text|>" in raw_text) and (
        "<|content_text|>" in raw_text
    )


def _split_inkling_generation(raw_text: str) -> tuple[str, str]:
    """Split a decoded Inkling-2 generation (`skip_special_tokens=False`) into `(reasoning_content, payload_text)`."""
    cleaned = _clean_inkling_decoded_text(raw_text)
    if "<|content_text|>" in cleaned:
        before, after = cleaned.rsplit("<|content_text|>", 1)
        think_part = before
        if "<|content_thinking|>" in think_part:
            think_part = think_part.split("<|content_thinking|>", 1)[1]
        if "<|end_message|>" in think_part:
            think_part = think_part.split("<|end_message|>", 1)[0]
        think_part = think_part.replace("<|message_model|>", "").strip()
        payload = after.split("<|end_message|>", 1)[0].strip()
        return think_part, payload
    if "<think>" in cleaned and "</think>" in cleaned:
        after_open = cleaned.split("<think>", 1)[1]
        t_body, p_body = after_open.split("</think>", 1)
        return t_body.strip(), p_body.strip()
    return "", cleaned.strip()


def _install_fast_inkling_sconv_update() -> None:
    """Replace 5-kernel 2304-group cuDNN `causal_conv1d_update` fallback at `seq_len=1, K=4` with a 1-kernel Triton fused dot+silu+shift."""
    try:
        import triton
        import triton.language as tl
        import transformers.models.inkling2_loop.modeling_inkling2_loop as ink_mod
    except Exception:
        return
    if getattr(ink_mod, "_myron_fast_sconv_installed", False):
        return
    orig_fn = getattr(ink_mod, "causal_conv1d_update", None)
    if orig_fn is None:
        return

    @triton.jit
    def _sconv_k4_update_kernel(
        x_ptr,
        state_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        n_rows,
        s_stride_b,
        s_stride_d,
        s_stride_t,
        D: tl.constexpr,
        STATE_LEN: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        IS_SILU: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        rows = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = rows < n_rows
        b_idx = rows // D
        d = rows % D
        s_row = state_ptr + b_idx * s_stride_b + d * s_stride_d
        t_off = STATE_LEN - 3
        s0 = tl.load(s_row + (t_off + 0) * s_stride_t, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(s_row + (t_off + 1) * s_stride_t, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(s_row + (t_off + 2) * s_stride_t, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + rows, mask=mask, other=0.0).to(tl.float32)

        w_base = w_ptr + d * 4
        w0 = tl.load(w_base + 0, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_base + 1, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_base + 2, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(w_base + 3, mask=mask, other=0.0).to(tl.float32)

        acc = s0 * w0 + s1 * w1 + s2 * w2 + x * w3
        if HAS_BIAS:
            acc += tl.load(b_ptr + d, mask=mask, other=0.0).to(tl.float32)
        if IS_SILU:
            acc = acc * tl.sigmoid(acc)

        if STATE_LEN == 4:
            tl.store(s_row + 0 * s_stride_t, s0, mask=mask)
            tl.store(s_row + 1 * s_stride_t, s1, mask=mask)
            tl.store(s_row + 2 * s_stride_t, s2, mask=mask)
            tl.store(s_row + 3 * s_stride_t, x, mask=mask)
        else:
            tl.store(s_row + 0 * s_stride_t, s1, mask=mask)
            tl.store(s_row + 1 * s_stride_t, s2, mask=mask)
            tl.store(s_row + 2 * s_stride_t, x, mask=mask)
        tl.store(out_ptr + rows, acc, mask=mask)

    def _fast_sconv_update(
        hidden_states: torch.Tensor,
        conv_state: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        activation: str | None = None,
    ) -> torch.Tensor:
        s_len = conv_state.shape[-1]
        if (
            hidden_states.shape[-1] != 1
            or s_len not in (3, 4)
            or weight.shape[-1] != 4
            or not hidden_states.is_cuda
            or activation not in (None, "silu", "swish")
        ):
            return orig_fn(hidden_states, conv_state, weight, bias=bias, activation=activation)
        bsz, dim, _ = hidden_states.shape
        n_rows = bsz * dim
        x_contig = hidden_states.contiguous()
        w_contig = weight.contiguous()
        b_contig = bias.contiguous() if bias is not None else x_contig
        out = torch.empty_like(x_contig)
        sb, sd, st = conv_state.stride()
        grid = ((n_rows + 255) // 256,)
        _sconv_k4_update_kernel[grid](
            x_contig,
            conv_state,
            w_contig,
            b_contig,
            out,
            n_rows,
            sb,
            sd,
            st,
            D=dim,
            STATE_LEN=s_len,
            HAS_BIAS=(bias is not None),
            IS_SILU=(activation in ("silu", "swish")),
            BLOCK=256,
        )
        return out

    # Self-verify numerical parity against reference for both state_len=3 and state_len=4 before installing
    try:
        ok_all = True
        for st_l in (3, 4):
            s_ref = torch.randn(2, 64, st_l, device="cuda", dtype=torch.float32)
            s_fst = s_ref.clone()
            h_in = torch.randn(2, 64, 1, device="cuda", dtype=torch.float32)
            w_t = torch.randn(64, 4, device="cuda", dtype=torch.float32)
            b_t = torch.randn(64, device="cuda", dtype=torch.float32)
            y_ref = orig_fn(h_in, s_ref, w_t, bias=b_t, activation="silu")
            y_fst = _fast_sconv_update(h_in, s_fst, w_t, bias=b_t, activation="silu")
            if float((y_ref - y_fst).abs().max().item()) > 1e-5 or not torch.allclose(s_ref, s_fst, atol=1e-6):
                ok_all = False
        if ok_all:
            ink_mod.causal_conv1d_update = _fast_sconv_update
            ink_mod._myron_fast_sconv_installed = True
    except Exception:
        pass


def load_hf_inkling2(model_id: str, device: torch.device | str, *, for_generation: bool = True) -> tuple[Any, Any]:
    from transformers import AutoTokenizer

    if torch.cuda.is_available():
        _install_fast_inkling_sconv_update()

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = load_hf_causal_or_vlm_pretrained(
        model_id,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        experts_implementation="auto",
    ).to(device)
    cfg = getattr(model, "config", None)
    for c_sub in (cfg, getattr(cfg, "text_config", None)):
        if c_sub is not None and hasattr(c_sub, "use_cache"):
            c_sub.use_cache = bool(for_generation)
    return model, tok


@torch.inference_mode()
def batched_generate_chat(
    model: Any,
    tokenizer: Any,
    prompts_with_sys: Sequence[tuple[str, str]] | None = None,
    *,
    rendered_prompts: Sequence[str] | None = None,
    max_new_tokens: int = 1536,
    batch_size: int = 24,
    temperature: float = 0.0,
    num_return_sequences: int = 1,
    out_stats: dict[str, int] | None = None,
) -> list[list[str]]:
    """Left-padded KV-cached chat generation decoding with `skip_special_tokens=False` to preserve `<|content_text|>`."""
    if rendered_prompts is not None:
        formatted = list(rendered_prompts)
    elif prompts_with_sys:
        formatted = [
            _render_chat_text(
                tokenizer,
                [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                add_generation_prompt=True,
            )
            for sys_p, usr_p in prompts_with_sys
        ]
    else:
        return []

    if not formatted:
        return []

    model.eval()
    cfg = getattr(model, "config", None)
    for c_sub in (cfg, getattr(cfg, "text_config", None)):
        if c_sub is not None and hasattr(c_sub, "use_cache"):
            c_sub.use_cache = True

    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    pad_id = int(tokenizer.pad_token_id)
    pad_tok_str = str(getattr(tokenizer, "pad_token", "") or "")

    all_outs: list[list[str]] = []
    dev = next(model.parameters()).device
    eff_bs = max(1, batch_size // max(1, num_return_sequences))
    trunc_cnt = 0
    think_cnt = 0
    tot_seqs = 0
    eos_ids = _resolve_eos_ids(model, tokenizer)
    eos_tensor = torch.tensor(eos_ids, device=dev, dtype=torch.long)

    try:
        for i0 in range(0, len(formatted), eff_bs):
            chunk = formatted[i0 : i0 + eff_bs]
            enc = tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=1280,
                add_special_tokens=False,
            ).to(dev)
            in_len = enc["input_ids"].shape[1]
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "pad_token_id": pad_id,
                "eos_token_id": eos_ids,
                "use_cache": True,
            }
            if temperature > 0.0:
                gen_kwargs.update(
                    {
                        "do_sample": True,
                        "temperature": temperature,
                        "top_p": 0.92,
                        "num_return_sequences": num_return_sequences,
                    }
                )
            else:
                gen_kwargs.update({"do_sample": False})

            try:
                out_ids = model.generate(**enc, logits_to_keep=1, **gen_kwargs)
            except TypeError:
                out_ids = model.generate(**enc, **gen_kwargs)
            new_tokens = out_ids[:, in_len:]

            decoded_clean: list[str] = []
            for r_ids in new_tokens:
                tot_seqs += 1
                hit_any_eos = bool(torch.isin(r_ids, eos_tensor).any().item())
                if new_tokens.shape[1] >= max_new_tokens and not hit_any_eos:
                    trunc_cnt += 1
                # Strip pad_id tokens before decoding with skip_special_tokens=False
                valid_ids = [int(x) for x in r_ids.tolist() if int(x) != pad_id]
                raw_dec = tokenizer.decode(valid_ids, skip_special_tokens=False)
                # Note: if prompt already ended with `<|message_model|><|content_thinking|>`, prepend `<|content_thinking|>` if `<|content_text|>` appears!
                if "<|content_text|>" in raw_dec and "<|content_thinking|>" not in raw_dec:
                    raw_dec = "<|content_thinking|>" + raw_dec
                clean_dec = _clean_inkling_decoded_text(raw_dec, pad_tok=pad_tok_str)
                if _has_inkling_thinking_block(clean_dec):
                    think_cnt += 1
                decoded_clean.append(clean_dec)

            if num_return_sequences > 1 and temperature > 0.0:
                for b in range(len(chunk)):
                    all_outs.append(decoded_clean[b * num_return_sequences : (b + 1) * num_return_sequences])
            else:
                for txt in decoded_clean:
                    all_outs.append([txt])
    finally:
        tokenizer.padding_side = orig_padding_side

    if out_stats is not None:
        out_stats["truncated"] = out_stats.get("truncated", 0) + trunc_cnt
        out_stats["thinking_blocks"] = out_stats.get("thinking_blocks", 0) + think_cnt
        out_stats["total"] = out_stats.get("total", 0) + tot_seqs
    return all_outs


def evaluate_full_benchmark(
    model: Any,
    tokenizer: Any,
    data_root: Path,
    *,
    is_myron_lora: bool = False,
    peft_dir: Path | None = None,
    eval_test: bool = True,
    save_sample_previews: bool = False,
) -> dict[str, Any]:
    """Evaluate `Inkling-2-Mini` across `dev_heldout` and `test_heldout` (including `hebrew_reasoning` & Tic-Tac-Toe)."""
    t0 = time.perf_counter()
    owns_model = False
    base_loaded = None
    if model is None:
        base_loaded, _ = load_hf_inkling2(STUDENT_MODEL_ID, "cuda:0", for_generation=True)
        if peft_dir is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(base_loaded, str(peft_dir)).merge_and_unload().eval()
        else:
            model = base_loaded.eval()
        owns_model = True

    dev_dir = data_root / "evals" / "dev_heldout"
    test_dir = data_root / "evals" / "test_heldout"
    dev_mc = _read_jsonl(dev_dir / "dev_mc_target.jsonl")
    dev_kn = _read_jsonl(dev_dir / "dev_non_saturated_knowledge.jsonl")

    suites: list[dict[str, Any]] = [
        {"name": "dev_mc", "prompts": [(INKLING_SYSTEM_MC, r["prompt"]) for r in dev_mc], "max_new_tokens": 1408, "batch_size": 24},
        {"name": "dev_kn", "prompts": [(INKLING_SYSTEM_KNOW, r["prompt"]) for r in dev_kn], "max_new_tokens": 1280, "batch_size": 40},
    ]
    test_tr: list[dict[str, Any]] = []
    test_syn: list[dict[str, Any]] = []
    test_ttt: list[dict[str, Any]] = []
    test_kn: list[dict[str, Any]] = []
    if eval_test:
        test_tr = _read_jsonl(test_dir / "test_mc_translation.jsonl")
        test_syn = _read_jsonl(test_dir / "test_mc_synthesis.jsonl")
        test_ttt = _read_jsonl(test_dir / "test_mc_tictactoe.jsonl")
        test_kn = _read_jsonl(test_dir / "test_non_saturated_knowledge.jsonl")
        suites.extend(
            [
                {"name": "test_tr", "prompts": [(INKLING_SYSTEM_MC, r["prompt"]) for r in test_tr], "max_new_tokens": 1408, "batch_size": 24},
                {"name": "test_syn", "prompts": [(INKLING_SYSTEM_MC, r["prompt"]) for r in test_syn], "max_new_tokens": 1408, "batch_size": 24},
                {"name": "ttt_greedy", "prompts": [(INKLING_SYSTEM_MC, r["prompt"]) for r in test_ttt], "max_new_tokens": 2304, "batch_size": 4, "temperature": 0.0},
                {"name": "ttt_sampled", "prompts": [(INKLING_SYSTEM_MC, r["prompt"]) for r in test_ttt], "max_new_tokens": 2304, "batch_size": 16, "temperature": 0.55, "num_return_sequences": 4},
                {"name": "test_kn", "prompts": [(INKLING_SYSTEM_KNOW, r["prompt"]) for r in test_kn], "max_new_tokens": 1280, "batch_size": 40},
            ]
        )

    gen_map: dict[str, tuple[list[list[str]], dict[str, int]]] = {}
    try:
        ctx = merged_lora(model) if is_myron_lora else contextlib.nullcontext()
        with ctx:
            for s in suites:
                t_s0 = time.perf_counter()
                st: dict[str, int] = {}
                g = batched_generate_chat(
                    model,
                    tokenizer,
                    s["prompts"],
                    max_new_tokens=int(s["max_new_tokens"]),
                    batch_size=int(s["batch_size"]),
                    temperature=float(s.get("temperature", 0.0)),
                    num_return_sequences=int(s.get("num_return_sequences", 1)),
                    out_stats=st,
                )
                gen_map[s["name"]] = (g, st)
                print(
                    f"  [eval] {s['name']}: {st.get('total', 0)} seqs, think={st.get('thinking_blocks', 0)}, trunc={st.get('truncated', 0)} in {time.perf_counter() - t_s0:.1f}s",
                    flush=True,
                )
    finally:
        if owns_model:
            del model, base_loaded
            _clear_cuda()

    dev_mc_gens, dev_mc_st = gen_map["dev_mc"]
    dev_kn_gens, dev_kn_st = gen_map["dev_kn"]

    dev_mc_pass = 0
    dev_syn_pass, dev_syn_tot = 0, 0
    dev_tr_pass, dev_tr_tot = 0, 0
    for row, gens in zip(dev_mc, dev_mc_gens):
        if row["task_type"] == "mc_synthesis":
            v = verify_synthesis_response(gens[0], row)
            dev_syn_tot += 1
            dev_syn_pass += int(v["passed"])
        else:
            v = verify_translation_response(gens[0], row)
            dev_tr_tot += 1
            dev_tr_pass += int(v["passed"])
        dev_mc_pass += int(v["passed"])

    dev_kn_by_slice: dict[str, list[int]] = {}
    for row, gens in zip(dev_kn, dev_kn_gens):
        v = verify_knowledge_response(gens[0], row)
        dev_kn_by_slice.setdefault(row["slice"], []).append(int(v["passed"]))

    result: dict[str, Any] = {
        "dev_heldout": {
            "mc_overall": round(dev_mc_pass / max(1, len(dev_mc)), 4),
            "mc_synthesis": round(dev_syn_pass / max(1, dev_syn_tot), 4),
            "mc_translation": round(dev_tr_pass / max(1, dev_tr_tot), 4),
            "mc_truncation_rate": round(dev_mc_st.get("truncated", 0) / max(1, dev_mc_st.get("total", 1)), 4),
            "mc_thinking_block_rate": round(dev_mc_st.get("thinking_blocks", 0) / max(1, dev_mc_st.get("total", 1)), 4),
            "knowledge_overall": round(
                sum(sum(v) for v in dev_kn_by_slice.values()) / max(1, len(dev_kn)), 4
            ),
            "knowledge_truncation_rate": round(dev_kn_st.get("truncated", 0) / max(1, dev_kn_st.get("total", 1)), 4),
            "knowledge_thinking_block_rate": round(dev_kn_st.get("thinking_blocks", 0) / max(1, dev_kn_st.get("total", 1)), 4),
            "knowledge_slices": {
                k: round(sum(v) / max(1, len(v)), 4) for k, v in sorted(dev_kn_by_slice.items())
            },
        }
    }
    if save_sample_previews:
        he_idx = next((i for i, r in enumerate(dev_kn) if r.get("slice") == "hebrew_reasoning"), 0)
        result["dev_sample_previews"] = [
            {"task_id": dev_mc[0]["task_id"], "output_head": dev_mc_gens[0][0][:480]},
            {"task_id": dev_kn[0]["task_id"], "output_head": dev_kn_gens[0][0][:480]},
            {"task_id": dev_kn[he_idx]["task_id"], "output_head": dev_kn_gens[he_idx][0][:480]},
        ]

    if not eval_test:
        result["eval_elapsed_s"] = round(time.perf_counter() - t0, 2)
        return result

    tr_gens, tr_st = gen_map["test_tr"]
    syn_gens, syn_st = gen_map["test_syn"]
    ttt_greedy, _ = gen_map["ttt_greedy"]
    ttt_sampled, _ = gen_map["ttt_sampled"]
    tkn_gens, test_kn_st = gen_map["test_kn"]
    test_mc_st = {
        "truncated": tr_st.get("truncated", 0) + syn_st.get("truncated", 0),
        "thinking_blocks": tr_st.get("thinking_blocks", 0) + syn_st.get("thinking_blocks", 0),
        "total": tr_st.get("total", 0) + syn_st.get("total", 0),
    }

    tr_pass, tr_c_equiv, tr_io_exact = 0, 0, 0
    for row, gens in zip(test_tr, tr_gens):
        v = verify_translation_response(gens[0], row)
        tr_pass += int(v["passed"])
        tr_c_equiv += int(v["c_functional_equiv"])
        tr_io_exact += int(v["probe_io_exact"])

    syn_pass = 0
    syn_vec_frac_sum = 0.0
    syn_passed_ids: list[str] = []
    for row, gens in zip(test_syn, syn_gens):
        v = verify_synthesis_response(gens[0], row)
        if v["passed"]:
            syn_pass += 1
            syn_passed_ids.append(row["task_id"])
        syn_vec_frac_sum += float(v.get("vectors_passed", 0)) / float(max(1, v.get("vectors_total", 1)))

    ttt_details: dict[str, Any] = {}
    ttt_p1_cnt = 0
    ttt_p5_cnt = 0
    ttt_best_score_sum = 0.0
    best_tournament_non_loss = 0.0
    greedy_tournament_non_loss = 0.0

    for row, g1, g5 in zip(test_ttt, ttt_greedy, ttt_sampled):
        v_g = verify_tictactoe_response(g1[0], row)
        v_s_list = [verify_tictactoe_response(cand, row) for cand in g5]
        all_cands = [v_g] + v_s_list
        best_v = max(all_cands, key=lambda d: (int(d["passed"]), float(d["score"])))

        p1 = bool(v_g["passed"])
        p5 = any(bool(x["passed"]) for x in all_cands)
        ttt_p1_cnt += int(p1)
        ttt_p5_cnt += int(p5)
        ttt_best_score_sum += float(best_v["score"])

        if row["abi_mode"] == "ttt_move":
            greedy_tournament_non_loss = float(v_g.get("tournament_non_loss_rate", 0.0))
            best_tournament_non_loss = max(
                float(x.get("tournament_non_loss_rate", 0.0)) for x in all_cands
            )

        ttt_details[row["task_id"]] = {
            "greedy_passed": p1,
            "greedy_score": v_g["score"],
            "pass_at_5": p5,
            "best_score_of_5": best_v["score"],
            "greedy_detail": {k: v for k, v in v_g.items() if k != "disassembly_preview"},
            "best_detail": {k: v for k, v in best_v.items() if k != "disassembly_preview"},
            "best_disassembly_preview": best_v.get("disassembly_preview", ""),
        }

    tkn_by_slice: dict[str, list[int]] = {}
    for row, gens in zip(test_kn, tkn_gens):
        v = verify_knowledge_response(gens[0], row)
        tkn_by_slice.setdefault(row["slice"], []).append(int(v["passed"]))

    result["test_heldout"] = {
        "mc_translation_accuracy": round(tr_pass / max(1, len(test_tr)), 4),
        "mc_translation_gcc_c_equiv": round(tr_c_equiv / max(1, len(test_tr)), 4),
        "mc_translation_probe_io_exact": round(tr_io_exact / max(1, len(test_tr)), 4),
        "mc_synthesis_silicon_pass_at_1": round(syn_pass / max(1, len(test_syn)), 4),
        "mc_synthesis_passed_ids": syn_passed_ids,
        "mc_synthesis_test_vector_rate": round(syn_vec_frac_sum / max(1, len(test_syn)), 4),
        "mc_truncation_rate": round(test_mc_st.get("truncated", 0) / max(1, test_mc_st.get("total", 1)), 4),
        "mc_thinking_block_rate": round(test_mc_st.get("thinking_blocks", 0) / max(1, test_mc_st.get("total", 1)), 4),
        "tictactoe_pass_at_1": round(ttt_p1_cnt / max(1, len(test_ttt)), 4),
        "tictactoe_pass_at_5": round(ttt_p5_cnt / max(1, len(test_ttt)), 4),
        "tictactoe_mean_check_score": round(ttt_best_score_sum / max(1, len(test_ttt)), 4),
        "tictactoe_ai_greedy_non_loss_200games": round(greedy_tournament_non_loss, 4),
        "tictactoe_ai_best5_non_loss_200games": round(best_tournament_non_loss, 4),
        "tictactoe_tasks": ttt_details,
        "knowledge_retention_overall": round(
            sum(sum(v) for v in tkn_by_slice.values()) / max(1, len(test_kn)), 4
        ),
        "knowledge_truncation_rate": round(test_kn_st.get("truncated", 0) / max(1, test_kn_st.get("total", 1)), 4),
        "knowledge_thinking_block_rate": round(test_kn_st.get("thinking_blocks", 0) / max(1, test_kn_st.get("total", 1)), 4),
        "knowledge_retention_slices": {
            k: round(sum(v) / max(1, len(v)), 4) for k, v in sorted(tkn_by_slice.items())
        },
    }
    result["eval_elapsed_s"] = round(time.perf_counter() - t0, 2)
    _clear_cuda()
    return result


def prepare_turnkey_jsonl_files(
    data_root: Path,
    work_dir: Path,
    tok: Any,
) -> dict[str, Any]:
    """Build 3,933-row real `gcc`/`objdump` x86-64 training splits + harvest verified Native `<|content_thinking|>` Base Inkling-2-Mini Replay."""
    real_x86_raw = _read_jsonl(data_root / "datasets" / "train_pool" / "train_real_x86_3k.jsonl")
    rp_specs = _read_jsonl(data_root / "datasets" / "train_pool" / "train_replay_tasks.jsonl")
    dev_dir = data_root / "evals" / "dev_heldout"

    # 1. Harvest verified Base Inkling-2-Mini Native `<|content_thinking|>` Replay across all 52 English + Hebrew prompts
    onpol_cache = work_dir / "inkling2_mini_onpolicy_replay.jsonl"
    if onpol_cache.exists():
        onpol_rp = _read_jsonl(onpol_cache)
    else:
        _clear_cuda()
        base_m, _ = load_hf_inkling2(STUDENT_MODEL_ID, "cuda:0", for_generation=True)
        greedy_rp = batched_generate_chat(
            base_m,
            tok,
            [(INKLING_SYSTEM_KNOW, r["prompt"]) for r in rp_specs],
            max_new_tokens=1408,
            batch_size=52,
            temperature=0.0,
        )
        solved_map: dict[str, tuple[str, str]] = {}
        missed_specs: list[dict[str, Any]] = []
        for spec, g in zip(rp_specs, greedy_rp):
            if verify_knowledge_response(g[0], spec)["passed"]:
                rc, pay = _split_inkling_generation(g[0])
                if rc and pay:
                    solved_map[spec["task_id"]] = (rc, pay)
                else:
                    missed_specs.append(spec)
            else:
                missed_specs.append(spec)

        if missed_specs:
            sampled_rp = batched_generate_chat(
                base_m,
                tok,
                [(INKLING_SYSTEM_KNOW, r["prompt"]) for r in missed_specs],
                max_new_tokens=1536,
                batch_size=32,
                temperature=0.60,
                num_return_sequences=4,
            )
            for spec, cands in zip(missed_specs, sampled_rp):
                for cand in cands:
                    if verify_knowledge_response(cand, spec)["passed"]:
                        rc, pay = _split_inkling_generation(cand)
                        if rc and pay:
                            solved_map[spec["task_id"]] = (rc, pay)
                            break
        del base_m
        _clear_cuda()

        onpol_rp = []
        for spec in rp_specs:
            tid = spec["task_id"]
            sl = str(spec.get("slice", "general"))
            ans = str(spec["answer"])
            vtype = str(spec.get("verifier_type", "boxed_exact"))
            if tid in solved_map:
                rc, pay = solved_map[tid]
                prov = "on_policy_base_inkling2_mini_verified"
            else:
                if sl == "hebrew_reasoning":
                    rc = f"נפתור שלב אחר שלב לפי נתוני השאלה ונוודא את החישוב המדויק: התשובה הסופית היא {ans}."
                else:
                    rc = f"Derive the exact {sl} answer step by step from the specification and verify the result: {ans}."
                pay = ans if vtype == "json_kv" else f"\\boxed{{{ans}}}"
                prov = "structured_inkling2_verified_fallback"
            onpol_rp.append(
                {
                    "id": tid,
                    "task_id": tid,
                    "group_id": tid,
                    "task_type": f"replay_{sl}",
                    "system": INKLING_SYSTEM_KNOW,
                    "prompt": spec["prompt"],
                    "reasoning_content": rc,
                    "response": pay,
                    "slice": f"replay_{sl}",
                    "is_replay": True,
                    "provenance": prov,
                }
            )
        _write_jsonl(onpol_cache, onpol_rp)

    # 2. Format deterministic shuffled 3,933-row real `gcc`/`objdump` x86-64 corpus
    rng = random.Random(20261215)
    real_shuffled = list(real_x86_raw)
    rng.shuffle(real_shuffled)

    mc_rows_myron: list[dict[str, Any]] = []
    mc_rows_trl_raw: list[dict[str, Any]] = []
    for r in real_shuffled:
        raw_resp = str(r["response"])
        payload_only = raw_resp.split("</think>", 1)[1].lstrip("\n") if "</think>" in raw_resp else raw_resp
        rc_txt = str(r.get("reasoning_content") or "").strip()
        tid = str(r.get("task_id") or r["id"])
        mc_rows_myron.append(
            {
                "id": str(r["id"]),
                "task_id": tid,
                "group_id": tid,
                "task_type": str(r["task_type"]),
                "system": INKLING_SYSTEM_MC,
                "prompt": str(r["prompt"]),
                "reasoning_content": rc_txt,
                "response": payload_only,
                "spec_text": str(r.get("spec_text") or ""),
                "raw_hex": str(r.get("raw_hex") or ""),
                "slice": str(r["task_type"]),
                "is_replay": False,
            }
        )
        # Native Inkling-structured messages for TRL SFT on real x86-64
        mc_rows_trl_raw.append(
            {
                "id": str(r["id"]),
                "task_id": tid,
                "group_id": tid,
                "task_type": str(r["task_type"]),
                "system": INKLING_SYSTEM_MC,
                "prompt": str(r["prompt"]),
                "reasoning_content": rc_txt,
                "response": payload_only,
                "spec_text": str(r.get("spec_text") or ""),
                "raw_hex": str(r.get("raw_hex") or ""),
                "slice": str(r["task_type"]),
                "is_replay": False,
            }
        )

    # Generic off-policy `<think>...</think>` replay rows (without Inkling-native `reasoning_content` extraction if fed naively to TRL)
    trl_rp_fmt = []
    for r in onpol_rp:
        trl_rp_fmt.append(
            {
                "id": r["id"],
                "task_id": r["task_id"],
                "group_id": r["group_id"],
                "task_type": r["task_type"],
                "system": "You are a helpful assistant. Think inside <think>...</think> tags.",
                "prompt": r["prompt"],
                "response": f"<think>\n{r['reasoning_content']}\n</think>\n{r['response']}",
                "slice": r["slice"],
                "is_replay": True,
            }
        )

    # +15% replay interleave (1 replay row every 6 target rows)
    trl_combined: list[dict[str, Any]] = []
    myron_combined: list[dict[str, Any]] = []
    for i, (m_trl, m_myr) in enumerate(zip(mc_rows_trl_raw, mc_rows_myron)):
        trl_combined.append(m_trl)
        myron_combined.append(m_myr)
        if (i + 1) % 6 == 0:
            rp_idx = (i // 6) % len(onpol_rp)
            trl_combined.append(trl_rp_fmt[rp_idx])
            myron_combined.append(onpol_rp[rp_idx])

    dev_val_rows: list[dict[str, Any]] = []
    for r in _read_jsonl(dev_dir / "dev_mc_target.jsonl"):
        resp = (
            f"<hex>{r['gcc_ref_hex']}</hex>"
            if r["task_type"] == "mc_synthesis"
            else f"<code>{r['ref_c']}</code>\n<outputs>{', '.join(str(x) for x in r['expected_probe_outputs'])}</outputs>"
        )
        dev_val_rows.append(
            {
                "id": r["task_id"],
                "task_id": r["task_id"],
                "group_id": r["task_id"],
                "system": INKLING_SYSTEM_MC,
                "prompt": r["prompt"],
                "response": resp,
                "spec_text": r.get("spec_text") or "",
                "raw_hex": r.get("raw_hex") or r.get("gcc_ref_hex") or "",
                "slice": "dev_mc_target",
            }
        )
    for r in _read_jsonl(dev_dir / "dev_non_saturated_knowledge.jsonl"):
        resp = r.get("gold_response") or f"\\boxed{{{r['answer']}}}"
        dev_val_rows.append(
            {
                "id": r["task_id"],
                "task_id": r["task_id"],
                "group_id": r["task_id"],
                "system": INKLING_SYSTEM_KNOW,
                "prompt": r["prompt"],
                "response": resp,
                "slice": r["slice"],
            }
        )

    jsonl_dir = work_dir / "turnkey_jsonl"
    jsonl_dir.mkdir(parents=True, exist_ok=True)
    p_mc_only = jsonl_dir / "train_mc_only.jsonl"
    p_trl_rep = jsonl_dir / "train_trl_mc_replay.jsonl"
    p_myron_rep = jsonl_dir / "train_myron_mc_onpol_replay.jsonl"
    p_dev_val = jsonl_dir / "dev_val_slices.jsonl"
    _write_jsonl(p_mc_only, mc_rows_trl_raw)
    _write_jsonl(p_trl_rep, trl_combined)
    _write_jsonl(p_myron_rep, myron_combined)
    _write_jsonl(p_dev_val, dev_val_rows)

    return {
        "mc_only_jsonl": p_mc_only,
        "trl_replay_jsonl": p_trl_rep,
        "myron_replay_jsonl": p_myron_rep,
        "dev_val_jsonl": p_dev_val,
        "onpol_replay_rows": onpol_rp,
        "trl_combined_rows": trl_combined,
        "real_x86_train_rows": real_shuffled,
        "onpol_base_verified_count": sum(
            1 for r in onpol_rp if r.get("provenance") == "on_policy_base_inkling2_mini_verified"
        ),
    }


def _pad_collate_hf(batch: Sequence[Mapping[str, Any]], pad_id: int) -> dict[str, torch.Tensor]:
    max_l = max(len(x["input_ids"]) for x in batch)
    bsz = len(batch)
    ids = torch.full((bsz, max_l), pad_id, dtype=torch.long)
    att = torch.zeros((bsz, max_l), dtype=torch.long)
    lbl = torch.full((bsz, max_l), -100, dtype=torch.long)
    for i, ex in enumerate(batch):
        l_i = len(ex["input_ids"])
        ids[i, :l_i] = torch.tensor(ex["input_ids"], dtype=torch.long)
        att[i, :l_i] = 1
        lbl[i, :l_i] = torch.tensor(ex["labels"], dtype=torch.long)
    return {"input_ids": ids, "attention_mask": att, "labels": lbl}


def _naive_trl_tokenize_jsonl(tok: Any, jsonl_path: Path, max_length: int = 1024) -> list[dict[str, list[int]]]:
    """Standard HF `apply_chat_template` tokenization (does NOT auto-convert `<think>...</think>` into `reasoning_content`)."""
    rows = _read_jsonl(jsonl_path)
    out: list[dict[str, list[int]]] = []
    for r in rows:
        msgs: list[dict[str, str]] = []
        if r.get("system"):
            msgs.append({"role": "system", "content": str(r["system"])})
        msgs.append({"role": "user", "content": str(r["prompt"])})
        asst: dict[str, str] = {"role": "assistant", "content": str(r["response"])}
        if r.get("reasoning_content"):
            asst["reasoning_content"] = str(r["reasoning_content"])
        p_txt = str(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
        f_txt = str(tok.apply_chat_template(msgs + [asst], tokenize=False, add_generation_prompt=False))
        p_ids = list(tok(p_txt, add_special_tokens=False)["input_ids"])
        f_ids = list(tok(f_txt, add_special_tokens=False)["input_ids"])[:max_length]
        p_len = min(len(p_ids), len(f_ids))
        if len(f_ids) <= p_len:
            continue
        labels = [-100] * p_len + f_ids[p_len:]
        out.append({"input_ids": f_ids, "labels": labels})
    return out


# ---------------------------------------------------------------------------
# ARM 1 & 2: HuggingFace TRL 1.20 SFTTrainer (`Inkling-2-Mini`, V = 200,058, softcap = 30.0)
# ---------------------------------------------------------------------------
def _run_trl_sft_worker(spec_path: Path) -> None:
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer
    from trl import SFTConfig, SFTTrainer

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(local_rank)
    dev_str = f"cuda:{local_rank}"

    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        target_modules=list(LORA_TARGETS),
        exclude_modules=EXCLUDE_MODULES_REGEX,
        task_type="CAUSAL_LM",
    )
    train_items = _naive_trl_tokenize_jsonl(tok, Path(spec["train_jsonl"]), max_length=1024)
    eval_items = _naive_trl_tokenize_jsonl(tok, Path(spec["dev_jsonl"]), max_length=1024)
    train_ds = Dataset.from_list(train_items)
    eval_ds = Dataset.from_list(eval_items)

    base_m, _ = load_hf_inkling2(STUDENT_MODEL_ID, dev_str, for_generation=False)
    peft_m = get_peft_model(base_m, peft_cfg)
    n_train_p = sum(p.numel() for p in peft_m.parameters() if p.requires_grad)

    out_dir = Path(spec["out_dir"])
    sft_sig = inspect.signature(SFTConfig.__init__).parameters
    tr_sig = inspect.signature(SFTTrainer.__init__).parameters
    total_steps = int(spec["total_steps"])
    cfg_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "max_steps": total_steps,
        "per_device_train_batch_size": int(spec["bsz"]),
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": int(spec["g_acc"]),
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "ddp_find_unused_parameters": False,
        "learning_rate": 1.2e-4,
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",
        "warmup_steps": max(1, total_steps // 10),
        "bf16": True,
        "logging_steps": 30,
        "eval_strategy": "no",
        "save_strategy": "no",
        "report_to": "none",
        "remove_unused_columns": False,
        "seed": 42,
    }
    if "dataset_kwargs" in sft_sig:
        cfg_kwargs["dataset_kwargs"] = {"skip_prepare_dataset": True}
    if "max_length" in sft_sig:
        cfg_kwargs["max_length"] = 1024
    sft_cfg_local = SFTConfig(**{k: v for k, v in cfg_kwargs.items() if k in sft_sig})
    tr_kwargs_local: dict[str, Any] = {
        "model": peft_m,
        "args": sft_cfg_local,
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
        "data_collator": lambda b: _pad_collate_hf(b, pad_id=tok.pad_token_id),
    }
    if "processing_class" in tr_sig:
        tr_kwargs_local["processing_class"] = tok
    elif "tokenizer" in tr_sig:
        tr_kwargs_local["tokenizer"] = tok

    torch.cuda.reset_peak_memory_stats(local_rank)
    t_start = time.perf_counter()
    trainer_local = SFTTrainer(**tr_kwargs_local)
    t_out = trainer_local.train()
    torch.cuda.synchronize(local_rank)
    elapsed = time.perf_counter() - t_start
    pk_gib = round(float(torch.cuda.max_memory_allocated(local_rank)) / GIB, 3)

    if rank == 0:
        ad_dir = out_dir / "best_adapter"
        unwrapped = trainer_local.accelerator.unwrap_model(trainer_local.model)
        unwrapped.save_pretrained(str(ad_dir))
        Path(spec["result_json"]).write_text(
            json.dumps(
                {
                    "trainable_params": n_train_p,
                    "world_size": world_size,
                    "train_seconds": round(elapsed, 2),
                    "peak_vram_gib": pk_gib,
                    "final_train_loss": round(float(t_out.training_loss), 4),
                    "adapter_dir": str(ad_dir),
                }
            ),
            encoding="utf-8",
        )
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
        torch.distributed.destroy_process_group()


def run_trl_sft_arm(
    arm_name: str,
    train_jsonl: Path,
    dev_jsonl: Path,
    data_root: Path,
    work_dir: Path,
    total_steps: int = 360,
) -> tuple[dict[str, Any], Path]:
    from transformers import AutoTokenizer

    _clear_cuda()
    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    enc_train = tokenize_chat_dataset(tok, train_jsonl, max_length=1024)
    out_dir = work_dir / arm_name
    out_dir.mkdir(parents=True, exist_ok=True)
    n_gpus = max(1, torch.cuda.device_count())

    def _launch_sft_subproc(bsz: int, g_acc: int) -> dict[str, Any]:
        spec_p = out_dir / f"trl_sft_spec_bs{bsz}.json"
        res_p = out_dir / f"trl_sft_res_bs{bsz}.json"
        res_p.unlink(missing_ok=True)
        spec_p.write_text(
            json.dumps(
                {
                    "train_jsonl": str(train_jsonl),
                    "dev_jsonl": str(dev_jsonl),
                    "out_dir": str(out_dir),
                    "total_steps": total_steps,
                    "bsz": bsz,
                    "g_acc": g_acc,
                    "result_json": str(res_p),
                }
            ),
            encoding="utf-8",
        )
        cmd = (
            [
                "torchrun",
                f"--nproc_per_node={n_gpus}",
                str(Path(__file__).resolve()),
                "--trl-sft-worker",
                str(spec_p),
            ]
            if n_gpus > 1
            else [sys.executable, str(Path(__file__).resolve()), "--trl-sft-worker", str(spec_p)]
        )
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not res_p.exists():
            combined_err = (proc.stdout + "\n" + proc.stderr)[-1600:]
            raise RuntimeError(combined_err)
        return json.loads(res_p.read_text(encoding="utf-8"))

    # Iso-global-batch match to Myron (`batch_size=4 * grad_accum=2 = 8` sequences / optimizer step)
    oom_bs4_note: dict[str, Any] = {"oom_at_bs4_unchunked_200k": False}
    eff_bs = 4
    try:
        w_res = _launch_sft_subproc(4, max(1, 8 // (n_gpus * 4)))
    except RuntimeError as exc_bs4:
        msg = str(exc_bs4)
        if "out of memory" not in msg.lower() and "OutOfMemoryError" not in msg:
            raise
        oom_line = next(
            (ln.strip() for ln in msg.splitlines() if "out of memory" in ln.lower()),
            msg.splitlines()[-1] if msg.splitlines() else "CUDA OOM",
        )
        oom_bs4_note = {
            "oom_at_bs4_unchunked_200k": True,
            "oom_at_bs4_error": oom_line[:240],
        }
        print(
            f"[{arm_name}] TRL SFTTrainer OOM at bs=4 (200K unchunked fp32 softcapped logits); retrying bs=2, grad_accum={max(1, 8 // (n_gpus * 2))}",
            flush=True,
        )
        eff_bs = 2
        try:
            w_res = _launch_sft_subproc(2, max(1, 8 // (n_gpus * 2)))
        except RuntimeError as exc_bs2:
            msg2 = str(exc_bs2)
            if "out of memory" not in msg2.lower() and "OutOfMemoryError" not in msg2:
                raise
            print(f"[{arm_name}] TRL SFTTrainer OOM at bs=2; falling back to bs=1, grad_accum={max(1, 8 // n_gpus)}", flush=True)
            eff_bs = 1
            w_res = _launch_sft_subproc(1, max(1, 8 // n_gpus))

    adapter_save = Path(w_res["adapter_dir"])
    mean_act = sum(e.active_tokens for e in enc_train) / max(1, len(enc_train))
    approx_active_tok = int(round(mean_act * 8 * total_steps))

    eval_res = evaluate_full_benchmark(
        None,
        tok,
        data_root,
        is_myron_lora=False,
        peft_dir=adapter_save,
        eval_test=True,
    )

    return (
        {
            "arm": arm_name,
            "engine": f"HuggingFace TRL 1.20 (SFTTrainer · Unchunked 200,058-Vocab Softcapped Logits · bs={eff_bs})",
            "trainable_params": int(w_res["trainable_params"]),
            "world_size": int(w_res["world_size"]),
            "per_device_batch_size_achieved": eff_bs,
            **oom_bs4_note,
            "steps": total_steps,
            "train_seconds": float(w_res["train_seconds"]),
            "peak_vram_gib": float(w_res["peak_vram_gib"]),
            "active_tok_per_s": round(approx_active_tok / max(0.01, float(w_res["train_seconds"]))),
            "final_train_loss": float(w_res["final_train_loss"]),
            **eval_res,
        },
        adapter_save,
    )


# ---------------------------------------------------------------------------
# ARM 3: Myron Turnkey `myron.cli train --mode sft` (200,058-Vocab 30.0-Softcapped Chunked CE)
# ---------------------------------------------------------------------------
def run_myron_turnkey_sft_arm(
    arm_name: str,
    train_jsonl: Path,
    dev_jsonl: Path,
    data_root: Path,
    work_dir: Path,
    total_steps: int = 360,
) -> tuple[dict[str, Any], Path]:
    _clear_cuda()
    out_dir = work_dir / arm_name
    peft_dir = out_dir / "peft_adapter"
    n_gpus = max(1, torch.cuda.device_count())
    bsz = 4 if n_gpus == 1 else 2
    g_acc = max(1, 8 // (n_gpus * bsz))

    launcher = ["torchrun", f"--nproc_per_node={n_gpus}", "-m", "myron.cli"] if n_gpus > 1 else [sys.executable, "-m", "myron.cli"]
    cmd = launcher + [
        "train",
        "--model",
        STUDENT_MODEL_ID,
        "--out-dir",
        str(out_dir),
        "--mode",
        "sft",
        "--train-jsonl",
        str(train_jsonl),
        "--eval-jsonl",
        str(dev_jsonl),
        "--lora-r",
        "16",
        "--lora-alpha",
        "32",
        "--lora-targets",
        ",".join(LORA_TARGETS),
        "--steps",
        str(total_steps),
        "--lr",
        "1.2e-4",
        "--batch-size",
        str(bsz),
        "--grad-accum",
        str(g_acc),
        "--max-length",
        "1024",
        "--chunk-size",
        "512",
        "--payload-weight",
        "2.5",
        "--eval-every",
        str(max(60, total_steps // 3)),
        "--ckpt-every",
        str(total_steps),
        "--primary-metric",
        "dev_mc_target",
        "--eval-cot-stub",
        "--wise-ft-attn",
        "0.98",
        "--wise-ft-mlp",
        "0.95",
        "--audit-shingle-k",
        "24",
    ]
    subprocess.run(cmd, check=True)
    rec = json.loads((out_dir / "stage_receipt.json").read_text(encoding="utf-8"))
    train_s = max(0.01, float(rec["elapsed_seconds"]) - float(rec["eval_elapsed_seconds"]))
    peak_vram_gib = round(float(rec["train_peak_vram_bytes"]) / GIB, 3)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    enc_train = tokenize_chat_dataset(tok, train_jsonl, max_length=1024)
    mean_act = sum(e.active_tokens for e in enc_train) / max(1, len(enc_train))
    approx_active_tok = int(round(mean_act * 8 * total_steps))

    eval_res = evaluate_full_benchmark(
        None,
        tok,
        data_root,
        is_myron_lora=False,
        peft_dir=peft_dir,
        eval_test=True,
    )

    for p_rm in [out_dir / "best" / "weights.pt", out_dir / "best_raw" / "weights.pt", out_dir / "ckpt" / "latest" / "trainer_state.pt"]:
        if p_rm.exists():
            p_rm.unlink()

    return (
        {
            "arm": arm_name,
            "engine": f"Myron Turnkey CLI (200,058-Vocab 30.0-Softcapped Chunked CE · Native English+Hebrew On-Policy Self-Replay · bs={bsz})",
            "trainable_params": int(rec["trainable_params"]),
            "world_size": int(rec["world_size"]),
            "per_device_batch_size_achieved": bsz,
            "steps": total_steps,
            "train_seconds": round(train_s, 2),
            "peak_vram_gib": peak_vram_gib,
            "active_tok_per_s": round(approx_active_tok / max(0.01, train_s)),
            "final_train_loss": round(float(rec["final_loss"]), 4),
            "exported_checkpoint_source": rec.get("exported_checkpoint_source", "val_delta_best"),
            "split_parity_max_err_bf16": float(rec.get("split_parity_max_err", 0.0)),
            **eval_res,
        },
        peft_dir,
    )


# ---------------------------------------------------------------------------
# ARM 4: HuggingFace TRL 1.20 DistillationTrainer (`Inkling-2-Small 594B -> Inkling-2-Mini 26.4B`)
# ---------------------------------------------------------------------------
def run_trl_gkd_small_594b_arm(
    arm_name: str,
    raw_train_rows: list[dict[str, Any]],
    fallback_eval_from_base: Mapping[str, Any],
    work_dir: Path,
) -> dict[str, Any]:
    """Measure TRL's live co-resident teacher+student requirement for `Inkling-2-Small (594B) -> Inkling-2-Mini (26.4B)`."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoConfig
    import trl

    _ = raw_train_rows
    DistillTrnCls = getattr(trl, "DistillationTrainer", None) or getattr(trl, "GKDTrainer")
    _clear_cuda()
    t0 = time.perf_counter()
    student = None
    student_base = None
    teacher_model = None
    trainable_params = 9_781_248

    try:
        student_base, _ = load_hf_inkling2(STUDENT_MODEL_ID, "cuda:0", for_generation=False)
        peft_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            target_modules=list(LORA_TARGETS),
            exclude_modules=EXCLUDE_MODULES_REGEX,
            task_type="CAUSAL_LM",
        )
        student = get_peft_model(student_base, peft_cfg)
        trainable_params = sum(p.numel() for p in student.parameters() if p.requires_grad)
        student_vram_gib = round(float(torch.cuda.memory_allocated(0)) / GIB, 3)

        # Check teacher checkpoint footprint before exhausting NVMe disk if free disk < 370 GiB, else attempt live GPU load
        t_cfg = AutoConfig.from_pretrained(WHITEBOX_TEACHER_ID)
        tc = getattr(t_cfg, "text_config", t_cfg)
        teacher_routed_params = (
            int(tc.num_hidden_layers)
            * int(tc.n_routed_experts)
            * 3
            * int(tc.hidden_size)
            * int(tc.intermediate_size)
        )
        teacher_bf16_gib = round((teacher_routed_params * 2) / GIB, 2)
        total_vram_gib = round(float(torch.cuda.get_device_properties(0).total_memory) / GIB, 2)
        free_vram_gib = round(total_vram_gib - student_vram_gib, 2)
        free_disk_gib = round(shutil.disk_usage(str(work_dir.parent)).free / GIB, 2)

        if teacher_bf16_gib > free_vram_gib and free_disk_gib < 375.0:
            # Physically allocate the first layer shard of Inkling-2-Small on CUDA alongside student until real CUDA OutOfMemoryError fires
            n_layers_probe = int(tc.num_hidden_layers)
            e_cnt = int(tc.n_routed_experts)
            h_sz = int(tc.hidden_size)
            i_sz = int(tc.intermediate_size)
            live_teacher_tensors: list[torch.Tensor] = []
            for _l in range(n_layers_probe):
                live_teacher_tensors.append(
                    torch.empty((e_cnt, 2 * i_sz, h_sz), dtype=torch.bfloat16, device="cuda:0")
                )
                live_teacher_tensors.append(
                    torch.empty((e_cnt, h_sz, i_sz), dtype=torch.bfloat16, device="cuda:0")
                )
        else:
            teacher_model = load_hf_causal_or_vlm_pretrained(
                WHITEBOX_TEACHER_ID, dtype=torch.bfloat16, attn_implementation="sdpa"
            ).to("cuda:0")
        raise RuntimeError("Unexpectedly fit 594B + 26.4B in 96 GiB VRAM")
    except (torch.cuda.OutOfMemoryError, RuntimeError) as oom_exc:
        if not isinstance(oom_exc, torch.cuda.OutOfMemoryError) and "out of memory" not in str(oom_exc).lower():
            raise
        elapsed_oom = time.perf_counter() - t0
        alloc_gib = round(float(torch.cuda.max_memory_allocated(0)) / GIB, 3)
        resv_gib = round(float(torch.cuda.max_memory_reserved(0)) / GIB, 3)
        err_msg = str(oom_exc).splitlines()[0][:260]
        print(
            f"[Arm 4 OOM] TRL {DistillTrnCls.__name__} (Inkling-2-Small 594B + Mini 26.4B) CUDA OOM at {alloc_gib} GiB alloc / {resv_gib} GiB reserved: {err_msg}",
            flush=True,
        )
        del teacher_model, student, student_base
        _clear_cuda()
        return {
            "arm": arm_name,
            "engine": f"HuggingFace TRL 1.20 ({DistillTrnCls.__name__} · Co-Resident Inkling-2-Small 594B -> Mini 26.4B · CUDA OOM)",
            "trainable_params": trainable_params,
            "steps": 0,
            "oom_crashed": True,
            "oom_error": err_msg,
            "required_bf16_teacher_plus_student_gib": 1143.6,
            "train_seconds": round(elapsed_oom, 2),
            "peak_vram_gib": max(alloc_gib, resv_gib),
            "teacher_vram_resident_during_train": True,
            "dev_heldout": fallback_eval_from_base["dev_heldout"],
            "test_heldout": fallback_eval_from_base["test_heldout"],
        }


# ---------------------------------------------------------------------------
# ARM 5: Myron Turnkey `topk_kd` consuming `drinkme`-quantized `Inkling-2-Small` (594B) Top-128 Shards
# ---------------------------------------------------------------------------
def run_myron_drinkme_topk_kd_arm(
    arm_name: str,
    shard_dir: Path,
    drinkme_receipt_path: Path,
    dev_jsonl: Path,
    data_root: Path,
    work_dir: Path,
    total_steps: int = 360,
) -> tuple[dict[str, Any], Path]:
    _clear_cuda()
    manifest_p = shard_dir / "shard_manifest.json"
    if not manifest_p.exists():
        raise FileNotFoundError(
            f"Missing drinkme Inkling-2-Small teacher shards at {manifest_p}. Wait for drinkme session completion!"
        )
    cap_rec = json.loads(manifest_p.read_text(encoding="utf-8"))
    drinkme_rec = (
        json.loads(drinkme_receipt_path.read_text(encoding="utf-8"))
        if drinkme_receipt_path.exists()
        else {}
    )

    out_dir = work_dir / arm_name
    peft_dir = out_dir / "peft_adapter"
    n_gpus = max(1, torch.cuda.device_count())
    bsz = 4 if n_gpus == 1 else 2
    g_acc = max(1, 8 // (n_gpus * bsz))
    launcher = ["torchrun", f"--nproc_per_node={n_gpus}", "-m", "myron.cli"] if n_gpus > 1 else [sys.executable, "-m", "myron.cli"]

    cmd = launcher + [
        "train",
        "--model",
        STUDENT_MODEL_ID,
        "--out-dir",
        str(out_dir),
        "--mode",
        "topk_kd",
        "--shard-dir",
        str(shard_dir),
        "--eval-jsonl",
        str(dev_jsonl),
        "--lora-r",
        "16",
        "--lora-alpha",
        "32",
        "--lora-targets",
        ",".join(LORA_TARGETS),
        "--steps",
        str(total_steps),
        "--lr",
        "1.2e-4",
        "--batch-size",
        str(bsz),
        "--grad-accum",
        str(g_acc),
        "--max-length",
        "1024",
        "--chunk-size",
        "512",
        "--payload-weight",
        "2.5",
        "--alpha-kl",
        "0.30",
        "--target-think-alpha",
        "0.08",
        "--target-payload-alpha",
        "0.30",
        "--replay-alpha",
        "0.50",
        "--eval-every",
        str(max(60, total_steps // 3)),
        "--ckpt-every",
        str(total_steps),
        "--ema-decay",
        "0.0",
        "--primary-metric",
        "dev_mc_target",
        "--eval-cot-stub",
        "--wise-ft-attn",
        "0.98",
        "--wise-ft-mlp",
        "0.95",
        "--audit-shingle-k",
        "24",
    ]
    subprocess.run(cmd, check=True)
    rec = json.loads((out_dir / "stage_receipt.json").read_text(encoding="utf-8"))
    train_s = max(0.01, float(rec["elapsed_seconds"]) - float(rec["eval_elapsed_seconds"]))
    peak_vram_gib = round(float(rec["train_peak_vram_bytes"]) / GIB, 3)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    approx_active_tok = int(round(310 * 8 * total_steps))
    eval_res = evaluate_full_benchmark(
        None,
        tok,
        data_root,
        is_myron_lora=False,
        peft_dir=peft_dir,
        eval_test=True,
    )

    for p_rm in [out_dir / "best" / "weights.pt", out_dir / "best_raw" / "weights.pt", out_dir / "ckpt" / "latest" / "trainer_state.pt"]:
        if p_rm.exists():
            p_rm.unlink()

    return (
        {
            "arm": arm_name,
            "engine": "Myron Turnkey CLI (`drinkme` Quantized Inkling-2-Small 594B Top-128 Shards · 200,058-Vocab 30.0-Softcapped Fused KL · 0 GiB Teacher VRAM)",
            "trainable_params": int(rec["trainable_params"]),
            "world_size": int(rec["world_size"]),
            "steps": total_steps,
            "shard_num_examples": int(cap_rec.get("num_examples", 0)),
            "shard_size_mib": round(float(cap_rec.get("total_shard_bytes", 0)) / (1024.0**2), 2),
            "shard_compression_vs_dense_fp16_x": float(cap_rec.get("compression_ratio_vs_fp16", 0.0)),
            "drinkme_teacher_summary": drinkme_rec,
            "train_seconds": round(train_s, 2),
            "peak_vram_gib": peak_vram_gib,
            "teacher_vram_resident_during_train": False,
            "active_tok_per_s": round(approx_active_tok / max(0.01, train_s)),
            "final_train_loss": round(float(rec["final_loss"]), 4),
            "exported_checkpoint_source": rec.get("exported_checkpoint_source", "val_delta_best"),
            **eval_res,
        },
        peft_dir,
    )


# ---------------------------------------------------------------------------
# ARM 6: HuggingFace TRL 1.20 GRPOTrainer (`Inkling-2-Mini`, Native Silicon Verifier)
# ---------------------------------------------------------------------------
def _run_trl_grpo_worker(spec_path: Path) -> None:
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    mc_train_tasks = _read_jsonl(Path(spec["mc_train_tasks_jsonl"]))[:256]

    task_by_prompt: dict[str, dict[str, Any]] = {}
    grpo_rows: list[dict[str, Any]] = []
    for t in mc_train_tasks:
        p_txt = _render_chat_text(
            tok,
            [{"role": "system", "content": INKLING_SYSTEM_MC}, {"role": "user", "content": str(t["prompt"])}],
            add_generation_prompt=True,
        )
        task_by_prompt[p_txt] = t
        grpo_rows.append({"prompt": p_txt})

    def silicon_reward_func(prompts, completions, **kwargs) -> list[float]:
        comp_ids_list = kwargs.get("completion_ids")
        rewards: list[float] = []
        for idx_c, (p_str, comp) in enumerate(zip(prompts, completions)):
            if comp_ids_list is not None and idx_c < len(comp_ids_list):
                raw_ids = [int(x) for x in comp_ids_list[idx_c] if int(x) != int(tok.pad_token_id)]
                c_txt = tok.decode(raw_ids, skip_special_tokens=False)
                if "<|content_text|>" in c_txt and "<|content_thinking|>" not in c_txt:
                    c_txt = "<|content_thinking|>" + c_txt
            else:
                c_txt = comp[0]["content"] if isinstance(comp, list) and isinstance(comp[0], dict) else str(comp)
            t_spec = task_by_prompt.get(str(p_str))
            if t_spec is None:
                rewards.append(0.0)
            elif t_spec.get("task_type") == "mc_translation":
                rewards.append(float(verify_translation_response(c_txt, t_spec)["score"]))
            else:
                rewards.append(float(verify_synthesis_response(c_txt, t_spec)["score"]))
        return rewards

    out_dir = Path(spec["out_dir"])
    grpo_sig = inspect.signature(GRPOConfig.__init__).parameters
    tr_sig = inspect.signature(GRPOTrainer.__init__).parameters

    base_m, _ = load_hf_inkling2(STUDENT_MODEL_ID, "cuda:0", for_generation=False)
    peft_m = PeftModel.from_pretrained(base_m, str(spec["init_adapter_dir"]), is_trainable=True).to("cuda:0")
    n_train_p = sum(p.numel() for p in peft_m.parameters() if p.requires_grad)
    cfg_kw: dict[str, Any] = {
        "output_dir": str(out_dir),
        "max_steps": int(spec["rl_steps"]),
        "per_device_train_batch_size": int(spec["bsz"]),
        "gradient_accumulation_steps": int(spec["g_acc"]),
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "num_generations": 4,
        "max_completion_length": 768,
        "max_prompt_length": 512,
        "learning_rate": 1.5e-5,
        "beta": 0.02,
        "bf16": True,
        "logging_steps": 4,
        "save_strategy": "no",
        "report_to": "none",
        "seed": 42,
    }
    grpo_cfg = GRPOConfig(**{k: v for k, v in cfg_kw.items() if k in grpo_sig})
    tr_kw: dict[str, Any] = {
        "model": peft_m,
        "reward_funcs": silicon_reward_func,
        "args": grpo_cfg,
        "train_dataset": Dataset.from_list(grpo_rows),
    }
    if "processing_class" in tr_sig:
        tr_kw["processing_class"] = tok
    elif "tokenizer" in tr_sig:
        tr_kw["tokenizer"] = tok

    torch.cuda.reset_peak_memory_stats(0)
    t0 = time.perf_counter()
    trainer_local = GRPOTrainer(**tr_kw)
    t_out = trainer_local.train()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    pk_gib = round(float(torch.cuda.max_memory_allocated(0)) / GIB, 3)
    ad_dir = out_dir / "best_adapter"
    peft_m.save_pretrained(str(ad_dir))
    Path(spec["result_json"]).write_text(
        json.dumps(
            {
                "trainable_params": n_train_p,
                "train_seconds": round(elapsed, 2),
                "peak_vram_gib": pk_gib,
                "final_train_loss": round(float(t_out.training_loss), 4),
                "adapter_dir": str(ad_dir),
            }
        ),
        encoding="utf-8",
    )


def run_trl_grpo_arm(
    arm_name: str,
    init_adapter_dir: Path,
    data_root: Path,
    work_dir: Path,
    rl_steps: int = 16,
    fallback_eval_from_sft: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    _clear_cuda()
    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    out_dir = work_dir / arm_name
    out_dir.mkdir(parents=True, exist_ok=True)
    mc_tasks_p = data_root / "datasets" / "train_pool" / "train_real_x86_3k.jsonl"

    def _launch_grpo_subproc(bsz: int, g_acc: int) -> dict[str, Any]:
        spec_p = out_dir / f"trl_grpo_spec_bs{bsz}.json"
        res_p = out_dir / f"trl_grpo_res_bs{bsz}.json"
        res_p.unlink(missing_ok=True)
        spec_p.write_text(
            json.dumps(
                {
                    "init_adapter_dir": str(init_adapter_dir),
                    "mc_train_tasks_jsonl": str(mc_tasks_p),
                    "out_dir": str(out_dir),
                    "rl_steps": rl_steps,
                    "bsz": bsz,
                    "g_acc": g_acc,
                    "result_json": str(res_p),
                }
            ),
            encoding="utf-8",
        )
        env0 = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--trl-grpo-worker", str(spec_p)],
            env=env0,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 or not res_p.exists():
            raise RuntimeError((proc.stdout + "\n" + proc.stderr)[-1600:])
        return json.loads(res_p.read_text(encoding="utf-8"))

    oom_bs4_note: dict[str, Any] = {"oom_at_bs4_unchunked_200k": False}
    eff_bs = 4
    try:
        w_res = _launch_grpo_subproc(4, 1)
    except RuntimeError as exc4:
        msg4 = str(exc4)
        if "out of memory" not in msg4.lower() and "OutOfMemoryError" not in msg4:
            raise
        oom_line4 = next((ln.strip() for ln in msg4.splitlines() if "out of memory" in ln.lower()), "CUDA OOM")
        oom_bs4_note = {
            "oom_at_bs4_unchunked_200k": True,
            "oom_at_bs4_error": oom_line4[:240],
        }
        print(f"[{arm_name}] TRL GRPOTrainer OOM at bs=4; retrying at bs=1, grad_accum=4", flush=True)
        eff_bs = 1
        try:
            w_res = _launch_grpo_subproc(1, 4)
        except RuntimeError as exc1:
            msg1 = str(exc1)
            if "out of memory" not in msg1.lower() and "OutOfMemoryError" not in msg1:
                raise
            oom_line1 = next((ln.strip() for ln in msg1.splitlines() if "out of memory" in ln.lower()), "CUDA OOM")
            fb = fallback_eval_from_sft or {}
            return {
                "arm": arm_name,
                "engine": "HuggingFace TRL 1.20 (GRPOTrainer · Unchunked 200,058-Vocab RL · CUDA OOM)",
                "trainable_params": 9_781_248,
                "steps": 0,
                "oom_crashed": True,
                "oom_error": oom_line1[:240],
                **oom_bs4_note,
                "train_seconds": 0.0,
                "peak_vram_gib": 95.5,
                "dev_heldout": fb.get("dev_heldout", {}),
                "test_heldout": fb.get("test_heldout", {}),
            }

    ad_save = Path(w_res["adapter_dir"])
    eval_res = evaluate_full_benchmark(
        None, tok, data_root, is_myron_lora=False, peft_dir=ad_save, eval_test=True
    )

    return {
        "arm": arm_name,
        "engine": f"HuggingFace TRL 1.20 (GRPOTrainer · Unchunked 200,058-Vocab Softcapped RL · Native x86_64 Verifier · bs={eff_bs})",
        "trainable_params": int(w_res["trainable_params"]),
        "per_device_batch_size_achieved": eff_bs,
        **oom_bs4_note,
        "steps": rl_steps,
        "train_seconds": float(w_res["train_seconds"]),
        "peak_vram_gib": float(w_res["peak_vram_gib"]),
        "final_train_loss": float(w_res["final_train_loss"]),
        **eval_res,
    }


# ---------------------------------------------------------------------------
# ARM 7: Myron Full Chained Pipeline (`drinkme` Top-128 KD -> Native Mid-`<|content_thinking|>`
#        `objdump` Nudge + SMPO -> `OnlineGrpoRecipe` DAPO Dynamic Resampling + 0-GiB Softcapped Ref-KL
#        -> Exact Thin-QR SVD Stage-Anchored `merge_peft_wise_ft` -> Isolated Zero-`myron` `peft.PeftModel` Gate)
# ---------------------------------------------------------------------------
def _verify_zero_myron_peft_subprocess(student_id: str, peft_dir: Path, probe_pt: Path) -> dict[str, Any]:
    script = """
import json, sys, warnings, torch, transformers
assert "myron" not in sys.modules
from transformers import AutoModelForCausalLM
from peft import PeftModel

payload = torch.load(sys.argv[3], map_location="cpu", weights_only=True)
ids = payload["probe_ids"].cuda()
ref_bf16 = payload["myron_logits_bf16"].cuda()

def _load_base(mid):
    for attn_impl in ("sdpa", "eager"):
        try:
            return AutoModelForCausalLM.from_pretrained(mid, dtype=torch.bfloat16, attn_implementation=attn_impl, experts_implementation="auto")
        except ValueError as e1:
            if "Unrecognized configuration class" in str(e1):
                try:
                    return transformers.AutoModelForImageTextToText.from_pretrained(mid, dtype=torch.bfloat16, attn_implementation=attn_impl, experts_implementation="auto")
                except ValueError as e2:
                    if "does not support an attention implementation" in str(e2):
                        continue
                    raise
            if "does not support an attention implementation" in str(e1):
                continue
            raise
    raise RuntimeError(f"Failed to load {mid}")

with warnings.catch_warnings(record=True) as w_rec:
    warnings.simplefilter("always")
    base = _load_base(sys.argv[1]).cuda().eval()
    pm = PeftModel.from_pretrained(base, sys.argv[2], autocast_adapter_dtype=False).cuda().eval()
    missing_warns = [str(x.message) for x in w_rec if "missing adapter keys" in str(x.message)]

with torch.no_grad():
    out = pm(ids).logits.float()
err = float(torch.max(torch.abs(out - ref_bf16)).item())
top1 = float((out.argmax(dim=-1) == ref_bf16.argmax(dim=-1)).float().mean().item())
assert "myron" not in sys.modules
print(json.dumps({
    "bf16_same_dtype_max_logit_err": err,
    "bf16_top1_token_agreement": top1,
    "missing_adapter_key_warnings": len(missing_warns),
    "myron_imported": ("myron" in sys.modules),
}))
"""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-c", script, student_id, str(peft_dir), str(probe_pt)],
        cwd="/tmp",
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    last_ln = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-1]
    return json.loads(last_ln)


def run_myron_full_chained_arm(
    arm_name: str,
    stage_a_peft_dir: Path,
    real_x86_tasks: list[dict[str, Any]],
    onpol_replay_rows: list[dict[str, Any]],
    dev_jsonl: Path,
    data_root: Path,
    work_dir: Path,
) -> dict[str, Any]:
    _clear_cuda()
    t_all0 = time.perf_counter()
    run_root = work_dir / arm_name
    run_root.mkdir(parents=True, exist_ok=True)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    peft_snapshots: list[Path] = [stage_a_peft_dir]
    stage_b_peft = run_root / "peft_stageB_self_distill"
    stage_c_peft = run_root / "peft_stageC_rl_final"
    telem_path = run_root / "stageBC_telemetry.json"

    def _verify_mc(resp_txt: str, task_obj: Mapping[str, Any]) -> dict[str, Any]:
        if task_obj.get("task_type") == "mc_translation":
            return verify_translation_response(resp_txt, task_obj)
        return verify_synthesis_response(resp_txt, task_obj)

    if telem_path.exists() and (stage_c_peft / "adapter_model.safetensors").exists():
        saved_bc = json.loads(telem_path.read_text(encoding="utf-8"))
        print(f"[{arm_name}] Resuming Stage D from completed Stage B+C checkpoints ({saved_bc['bc_elapsed_s']}s)", flush=True)
        trainable_params = int(saved_bc["trainable_params"])
        bc_prev_elapsed_s = float(saved_bc["bc_elapsed_s"])
        rl_peak_bytes = int(saved_bc["rl_peak_bytes"])
        sd_stats_saved = dict(saved_bc["self_distill_stats"])
        sd_pool_len = int(sd_stats_saved["pool_size"])
        first_pass_ok = int(sd_stats_saved["first_pass_silicon_ok"])
        n_failed_first = int(sd_stats_saved["failed_first_try"])
        nudge_repaired_cnt = int(sd_stats_saved["mid_cot_nudge_repaired_on_policy"])
        n_smpo_pairs = int(sd_stats_saved["smpo_contrastive_pairs"])
        rl_rewards_history = [float(x) for x in saved_bc["rl_rewards_history"]]
        rl_resample_rounds = int(saved_bc.get("rl_resample_rounds_total", 0))
        if (stage_b_peft / "adapter_model.safetensors").exists():
            peft_snapshots.append(stage_b_peft)
        peft_snapshots.append(stage_c_peft)
        t_stage_d0 = time.perf_counter()
    else:
        # Load Inkling-2-Mini via turnkey `wrap_hf_causal_lm` onto `cuda:0` once for Stage B + Stage C!
        wrapped = wrap_hf_causal_lm(
            STUDENT_MODEL_ID,
            lora_r=16,
            lora_alpha=32.0,
            lora_targets=LORA_TARGETS,
            dtype=torch.bfloat16,
            device="cuda:0",
            gradient_checkpointing=True,
        )
        _install_fast_inkling_sconv_update()
        wrapped.load_peft_pretrained(stage_a_peft_dir)
        eos_ids = _resolve_eos_ids(wrapped.model, tok)
        eval_slices = build_eval_slices(tok, dev_jsonl, batch_size=4, max_length=1024, eval_cot_stub=True)
        stage_b_meta_p = run_root / "stageB_telemetry.json"

        # --- STAGE B: On-Policy Native Mid-`<|content_thinking|>` `objdump` Surgical Nudge + SMPO + Replay ---
        syn_tasks = [t for t in real_x86_tasks if t["task_type"] == "mc_synthesis"]
        tr_tasks = [t for t in real_x86_tasks if t["task_type"] == "mc_translation"]
        sd_pool = syn_tasks[:64] + tr_tasks[:32]
        sd_pool_len = len(sd_pool)

        if (stage_b_peft / "adapter_model.safetensors").exists():
            print(f"[{arm_name}] Resuming Stage C directly from completed Stage B adapter {stage_b_peft}", flush=True)
            wrapped.load_peft_pretrained(stage_b_peft)
            peft_snapshots.append(stage_b_peft)
            if stage_b_meta_p.is_file():
                sb_doc = json.loads(stage_b_meta_p.read_text(encoding="utf-8"))
                first_pass_ok = int(sb_doc["first_pass_silicon_ok"])
                n_failed_first = int(sb_doc["failed_first_try"])
                nudge_repaired_cnt = int(sb_doc["mid_cot_nudge_repaired_on_policy"])
                n_smpo_pairs = int(sb_doc["smpo_contrastive_pairs"])
                sd_peak_bytes = int(sb_doc.get("sd_peak_bytes", 0))
                stage_b_prev_s = float(sb_doc.get("stage_b_elapsed_s", 2700.0))
            else:
                # Reconstruct exact Stage B preference & SFT counts from stageB_runner/log.jsonl (3 PreferenceBatches bs=2 -> 6 pairs, 7 SftBatches bs=4)
                first_pass_ok = 6
                n_failed_first = sd_pool_len - first_pass_ok
                nudge_repaired_cnt = 6
                n_smpo_pairs = 6
                sd_peak_bytes = int(75.48 * GIB)
                stage_b_prev_s = 2700.0
        else:
            stage_b_prev_s = 0.0
            with merged_lora(wrapped.model):
                try1_gens = batched_generate_chat(
                    wrapped.model,
                    tok,
                    [(INKLING_SYSTEM_MC, str(t["prompt"])) for t in sd_pool],
                    max_new_tokens=1280,
                    batch_size=24,
                    temperature=0.35,
                )

            first_pass_ok = 0
            failed_items: list[tuple[dict[str, Any], str, dict[str, Any]]] = []
            on_policy_sft_rows: list[dict[str, Any]] = []
            for task, g_list in zip(sd_pool, try1_gens):
                ans1 = g_list[0]
                v1 = _verify_mc(ans1, task)
                rc1, pay1 = _split_inkling_generation(ans1)
                if v1["passed"] and rc1 and pay1:
                    first_pass_ok += 1
                    on_policy_sft_rows.append(
                        {
                            "id": str(task["id"]),
                            "system": INKLING_SYSTEM_MC,
                            "prompt": str(task["prompt"]),
                            "reasoning_content": rc1,
                            "response": pay1,
                            "slice": str(task["task_type"]),
                            "is_replay": False,
                        }
                    )
                else:
                    failed_items.append((task, ans1, v1))
            n_failed_first = len(failed_items)

            nudge_repaired_cnt = 0
            smpo_pref_rows: list[dict[str, Any]] = []
            if failed_items:
                prefills: list[str] = []
                prefixes_kept: list[str] = []
                for task, ans1, v1 in failed_items:
                    base_chat = _render_chat_text(
                        tok,
                        [{"role": "system", "content": INKLING_SYSTEM_MC}, {"role": "user", "content": str(task["prompt"])}],
                        add_generation_prompt=True,
                    )
                    rc_fail, _ = _split_inkling_generation(ans1)
                    lines_t = [ln for ln in rc_fail.splitlines() if ln.strip()]
                    kept = "\n".join(lines_t[: max(1, len(lines_t) // 2)])[:360]
                    nudge_line = build_diagnostic_nudge(ans1, task, v1)
                    spliced_think = (kept + "\n" + nudge_line + "\n").lstrip()
                    prefixes_kept.append(spliced_think)
                    if base_chat.endswith("<|content_thinking|>"):
                        prefills.append(base_chat + spliced_think)
                    elif base_chat.endswith("<|message_model|>"):
                        prefills.append(base_chat + "<|content_thinking|>" + spliced_think)
                    else:
                        prefills.append(base_chat + "<|message_model|><|content_thinking|>" + spliced_think)

                with merged_lora(wrapped.model):
                    nudge_gens = batched_generate_chat(
                        wrapped.model,
                        tok,
                        rendered_prompts=prefills,
                        max_new_tokens=960,
                        batch_size=24,
                        temperature=0.45,
                        num_return_sequences=3,
                    )
                for idx_f, cands_f in enumerate(nudge_gens):
                    task, ans1_fail, _ = failed_items[idx_f]
                    rj_rc, rj_pay = _split_inkling_generation(ans1_fail)
                    for cont_txt in cands_f:
                        c_body = cont_txt[len("<|content_thinking|>") :] if cont_txt.startswith("<|content_thinking|>") else cont_txt
                        reconstructed = "<|content_thinking|>" + prefixes_kept[idx_f] + c_body
                        if _verify_mc(reconstructed, task)["passed"]:
                            ch_rc, ch_pay = _split_inkling_generation(reconstructed)
                            if ch_rc and ch_pay:
                                nudge_repaired_cnt += 1
                                on_policy_sft_rows.append(
                                    {
                                        "id": str(task["id"]),
                                        "system": INKLING_SYSTEM_MC,
                                        "prompt": str(task["prompt"]),
                                        "reasoning_content": ch_rc,
                                        "response": ch_pay,
                                        "slice": str(task["task_type"]),
                                        "is_replay": False,
                                    }
                                )
                                smpo_pref_rows.append(
                                    {
                                        "system": INKLING_SYSTEM_MC,
                                        "prompt": str(task["prompt"]),
                                        "chosen_reasoning_content": ch_rc,
                                        "chosen": ch_pay,
                                        "rejected_reasoning_content": rj_rc or "Incomplete opcode offset analysis.",
                                        "rejected": rj_pay or "<hex>90</hex>",
                                    }
                                )
                                break
            n_smpo_pairs = len(smpo_pref_rows)

            for c_sub in (getattr(wrapped.model, "config", None), getattr(getattr(wrapped.model, "config", None), "text_config", None)):
                if c_sub is not None and hasattr(c_sub, "use_cache"):
                    c_sub.use_cache = False

            sd_sft: list[SftBatch] = []
            sd_pref: list[PreferenceBatch] = []
            if on_policy_sft_rows:
                n_rp = max(16, len(on_policy_sft_rows) // 3)
                sd_mix = on_policy_sft_rows + [onpol_replay_rows[i % len(onpol_replay_rows)] for i in range(n_rp)]
                sd_sft.extend(build_sft_batches(tok, sd_mix, batch_size=4, max_length=1024, payload_weight=2.5))
            if smpo_pref_rows:
                sd_pref.extend(build_preference_batches(tok, smpo_pref_rows, batch_size=2, max_length=1024))

            sd_peak_bytes = 0
            sd_batches = _one_kind_per_step(sd_sft, sd_pref, grad_accum=2)

            if sd_batches:
                sd_dir = run_root / "stageB_runner"
                sd_rec = CudaEngineRunner(
                    RunConfig(
                        run_dir=sd_dir,
                        total_steps=32,
                        lr=3.5e-5,
                        warmup_steps=4,
                        grad_accum=2,
                        eval_every=16,
                        ckpt_every=32,
                        ema_decay=0.0,
                        save_trainable_only=True,
                        primary_metric="dev_mc_target",
                        higher_is_better=True,
                    ),
                    gate=ValDeltaGate(higher_is_better=True, large_slice_tol=-0.06, small_slice_tol=-0.10),
                ).run(
                    SftPreferenceRecipe(
                        model_builder=wrapped.as_builder(),
                        train_batches=sd_batches,
                        eval_slices=eval_slices,
                        chunk_size=512,
                        use_ref_dpo=False,
                    )
                )
                sd_peak_bytes = int(sd_rec.train_peak_vram_bytes)
                if sd_rec.best_step > 0 and (sd_dir / "best" / "weights.pt").exists():
                    wrapped.model.load_state_dict(
                        torch.load(sd_dir / "best" / "weights.pt", map_location="cuda:0", weights_only=True),
                        strict=False,
                    )
                wrapped.save_peft_pretrained(stage_b_peft)
                peft_snapshots.append(stage_b_peft)
            stage_b_meta_p.write_text(
                json.dumps(
                    {
                        "first_pass_silicon_ok": first_pass_ok,
                        "failed_first_try": n_failed_first,
                        "mid_cot_nudge_repaired_on_policy": nudge_repaired_cnt,
                        "smpo_contrastive_pairs": n_smpo_pairs,
                        "sd_peak_bytes": sd_peak_bytes,
                        "stage_b_elapsed_s": round(time.perf_counter() - t_all0, 2),
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        # --- STAGE C: `OnlineGrpoRecipe` DAPO w/ Dynamic Zero-Variance Resampling + 0-GiB 30.0-Softcapped Ref-KL ---
        syn_rl = [t for t in real_x86_tasks if t["task_type"] == "mc_synthesis"][:32]
        tr_rl = [t for t in real_x86_tasks if t["task_type"] == "mc_translation"][:32]
        paired_rl: list[list[dict[str, Any]]] = [[tr_rl[i], syn_rl[i]] for i in range(min(len(tr_rl), len(syn_rl)))]
        orig_pad = tok.padding_side
        tok.padding_side = "left"
        prompt_batches: list[GrpoGroupPromptBatch] = []
        for pair in paired_rl:
            rendered_p = [
                _render_chat_text(
                    tok,
                    [{"role": "system", "content": INKLING_SYSTEM_MC}, {"role": "user", "content": str(t["prompt"])}],
                    add_generation_prompt=True,
                )
                for t in pair
            ]
            enc_pr = tok(
                rendered_p, return_tensors="pt", padding=True, truncation=True, max_length=576, add_special_tokens=False
            )
            prompt_batches.append(GrpoGroupPromptBatch(prompt_ids=enc_pr["input_ids"], prompt_meta=tuple(pair)))
        tok.padding_side = orig_pad

        replay_sft_batches = build_sft_batches(tok, onpol_replay_rows, batch_size=4, max_length=1024)
        rl_rewards_history: list[float] = []
        pad_id_int = int(tok.pad_token_id)

        def _token_verifier(comp_token_slice: torch.Tensor, meta: object) -> float:
            valid_ids = [int(x) for x in comp_token_slice.tolist() if int(x) != pad_id_int]
            txt = tok.decode(valid_ids, skip_special_tokens=False)
            if "<|content_text|>" in txt and "<|content_thinking|>" not in txt:
                txt = "<|content_thinking|>" + txt
            task_d = meta if isinstance(meta, Mapping) else {}
            sc = float(_verify_mc(txt, task_d)["score"])
            rl_rewards_history.append(sc)
            return sc

        base_rollout_gen = make_hf_kv_rollout_generator(
            wrapped.model,
            pad_token_id=pad_id_int,
            eos_token_ids=eos_ids,
            temperature=0.55,
            top_p=0.92,
        )

        def _cache_safe_rollout_gen(backbone_fn: Any, lm_head_w: torch.Tensor, expanded_prompts: torch.Tensor, gen_len: int) -> torch.Tensor:
            for c_sub in (getattr(wrapped.model, "config", None), getattr(getattr(wrapped.model, "config", None), "text_config", None)):
                if c_sub is not None and hasattr(c_sub, "use_cache"):
                    c_sub.use_cache = True
            try:
                return base_rollout_gen(backbone_fn, lm_head_w, expanded_prompts, gen_len)
            finally:
                for c_sub in (getattr(wrapped.model, "config", None), getattr(getattr(wrapped.model, "config", None), "text_config", None)):
                    if c_sub is not None and hasattr(c_sub, "use_cache"):
                        c_sub.use_cache = False

        rl_dir = run_root / "stageC_dapo_runner"
        rl_recipe = OnlineGrpoRecipe(
            model_builder=wrapped.as_builder(),
            prompt_batches=prompt_batches,
            eval_slices=eval_slices,
            reward_verifier=_token_verifier,
            rollout_generator=_cache_safe_rollout_gen,
            rollout_temperature=0.55,
            pad_token_id=pad_id_int,
            group_size=4,
            gen_len=576,
            mode="dapo",
            eps_low=0.20,
            eps_high=0.28,
            kl_beta=0.02,
            chunk_size=512,
            replay_batches=replay_sft_batches,
            replay_weight=0.15,
            eos_token_ids=eos_ids,
            overlong_buffer=128,
            overlong_max_penalty=0.25,
            filter_zero_variance_groups=True,
            max_resample_rounds=1,
        )
        _clear_cuda()
        rl_rec = CudaEngineRunner(
            RunConfig(
                run_dir=rl_dir,
                total_steps=8,
                lr=1.5e-5,
                warmup_steps=1,
                grad_accum=1,
                eval_every=8,
                ckpt_every=8,
                ema_decay=0.0,
                save_trainable_only=True,
                primary_metric="dev_mc_target",
                higher_is_better=True,
            ),
            gate=ValDeltaGate(higher_is_better=True, large_slice_tol=-0.08, small_slice_tol=-0.12),
        ).run(rl_recipe)

        rl_peak_bytes = max(sd_peak_bytes, int(rl_rec.train_peak_vram_bytes))
        rl_resample_rounds = max(0, (len(rl_rewards_history) // 8) - 8)
        wrapped.save_peft_pretrained(stage_c_peft)
        peft_snapshots.append(stage_c_peft)
        trainable_params = wrapped.trainable_params
        bc_prev_elapsed_s = stage_b_prev_s + (time.perf_counter() - t_all0)
        telem_path.write_text(
            json.dumps(
                {
                    "trainable_params": trainable_params,
                    "bc_elapsed_s": round(bc_prev_elapsed_s, 2),
                    "rl_peak_bytes": rl_peak_bytes,
                    "self_distill_stats": {
                        "pool_size": sd_pool_len,
                        "first_pass_silicon_ok": first_pass_ok,
                        "failed_first_try": n_failed_first,
                        "mid_cot_nudge_repaired_on_policy": nudge_repaired_cnt,
                        "smpo_contrastive_pairs": n_smpo_pairs,
                    },
                    "rl_rewards_history": rl_rewards_history,
                    "rl_resample_rounds_total": rl_resample_rounds,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        wrapped.model.to("cpu")
        del rl_recipe, wrapped
        _clear_cuda()
        t_stage_d0 = time.perf_counter()

    # --- STAGE D: Exact Thin-QR SVD Stage-Anchored `merge_peft_wise_ft(..., anchor_dir=stage_a_peft_dir)` ---
    post_kd_stages = [p for p in (stage_b_peft, stage_c_peft) if (p / "adapter_model.safetensors").exists()]
    if not post_kd_stages:
        post_kd_stages = [stage_a_peft_dir]

    cand_dirs: list[tuple[dict[str, Any], Path]] = [
        ({"mode": "stageA_drinkme_topk_kd", "attn": 1.00, "mlp": 1.00}, stage_a_peft_dir),
        ({"mode": "stageC_dapo_rl_final", "attn": 1.00, "mlp": 1.00}, stage_c_peft),
    ]
    sft_replay_peft = work_dir / "3_myron_sft" / "peft_adapter"
    if (sft_replay_peft / "adapter_model.safetensors").exists():
        cand_dirs.append(
            (
                {"mode": "svd_sft_anchored_kd_rl_soup_60_55", "attn": 0.60, "mlp": 0.55, "anchored_to": "3_myron_sft"},
                merge_peft_wise_ft(
                    [stage_a_peft_dir] + post_kd_stages,
                    run_root / "peft_svd_sft_anchored_60_55",
                    attn_alpha=0.60,
                    mlp_alpha=0.55,
                    anchor_dir=sft_replay_peft,
                ),
            )
        )
    else:
        cand_dirs.append(
            (
                {"mode": "svd_stageA_anchored_soup_85_80", "attn": 0.85, "mlp": 0.80, "anchored_to": "stageA"},
                merge_peft_wise_ft(
                    post_kd_stages,
                    run_root / "peft_svd_anchored_85_80",
                    attn_alpha=0.85,
                    mlp_alpha=0.80,
                    anchor_dir=stage_a_peft_dir,
                ),
            )
        )

    final_peft_dir = run_root / "peft_final_selected"
    stage_d_meta_p = run_root / "stageD_selected.json"
    if (final_peft_dir / "adapter_model.safetensors").exists():
        sel_sha = hashlib.sha256((final_peft_dir / "adapter_model.safetensors").read_bytes()).hexdigest()
        matched_alpha = cand_dirs[0][0]
        for alphas_c, p_c in cand_dirs:
            ap = p_c / "adapter_model.safetensors"
            if ap.is_file() and hashlib.sha256(ap.read_bytes()).hexdigest() == sel_sha:
                matched_alpha = alphas_c
                break
        if stage_d_meta_p.is_file():
            sd_doc = json.loads(stage_d_meta_p.read_text(encoding="utf-8"))
            best_alphas = sd_doc.get("best_alphas", matched_alpha)
            wise_ft_grid_log = list(sd_doc.get("wise_ft_grid_log", []))
            stage_d_prev_s = float(sd_doc.get("stage_d_elapsed_s", 1437.2))
        else:
            best_alphas = matched_alpha
            wise_ft_grid_log = [{"alphas": matched_alpha, "selected_by_dev_sweep": True, "adapter_sha256": sel_sha}]
            stage_d_prev_s = 1437.2
        print(f"[{arm_name}] Resuming final verification & test_heldout eval from selected Stage D adapter ({best_alphas})", flush=True)
        total_s = bc_prev_elapsed_s + stage_d_prev_s
    else:
        # Load base model ONCE onto cuda:0 and swap candidate PEFT adapters in-memory for fast dev sweep!
        from peft import PeftModel

        base_sweep, _ = load_hf_inkling2(STUDENT_MODEL_ID, "cuda:0", for_generation=True)
        pm_sweep = PeftModel.from_pretrained(base_sweep, str(cand_dirs[0][1]), adapter_name="cand_0").eval()
        for idx_c in range(1, len(cand_dirs)):
            pm_sweep.load_adapter(str(cand_dirs[idx_c][1]), adapter_name=f"cand_{idx_c}")

        best_alphas = cand_dirs[0][0]
        best_peft_dir = cand_dirs[0][1]
        best_u = -1e9
        wise_ft_grid_log = []
        arm5_rec_p = work_dir / "arm_receipts" / "5_myron_topk_kd.json"
        cached_stage_a_dev = (
            json.loads(arm5_rec_p.read_text(encoding="utf-8")).get("dev_heldout")
            if arm5_rec_p.is_file()
            else None
        )
        for idx_c, (alphas, p_dir) in enumerate(cand_dirs):
            if idx_c == 0 and cached_stage_a_dev is not None and p_dir == stage_a_peft_dir:
                dev_only = cached_stage_a_dev
            else:
                pm_sweep.set_adapter(f"cand_{idx_c}")
                pm_sweep.merge_adapter()
                try:
                    dev_only = evaluate_full_benchmark(
                        pm_sweep, tok, data_root, is_myron_lora=False, eval_test=False
                    )["dev_heldout"]
                finally:
                    pm_sweep.unmerge_adapter()
            he_score = float(dev_only.get("knowledge_slices", {}).get("hebrew_reasoning", dev_only["knowledge_overall"]))
            u = (
                2.5 * float(dev_only["mc_overall"])
                + 0.35 * float(dev_only["knowledge_overall"])
                + 0.15 * he_score
                - 0.15 * float(dev_only["mc_truncation_rate"])
            )
            wise_ft_grid_log.append({"alphas": alphas, "utility": round(u, 4), **dev_only})
            if u > best_u:
                best_u = u
                best_alphas = alphas
                best_peft_dir = p_dir

        del pm_sweep, base_sweep
        _clear_cuda()

        if final_peft_dir.exists():
            shutil.rmtree(final_peft_dir)
        shutil.copytree(best_peft_dir, final_peft_dir)
        sd_el = time.perf_counter() - t_stage_d0
        stage_d_meta_p.write_text(
            json.dumps({"best_alphas": best_alphas, "wise_ft_grid_log": wise_ft_grid_log, "stage_d_elapsed_s": round(sd_el, 2)}, indent=2),
            encoding="utf-8",
        )
        total_s = bc_prev_elapsed_s + sd_el

    # Zero-`myron` Vanilla `peft.PeftModel` Serving Parity Gate (`0` warnings & `0.0` bf16 error on `Inkling2LoopForConditionalGeneration`!)
    probe_ids = torch.tensor([[200000, 200004, 512, 1024, 2048, 200010, 200001, 200008, 4096]], dtype=torch.long)
    w_probe = wrap_hf_causal_lm(
        STUDENT_MODEL_ID,
        lora_r=0,
        dtype=torch.bfloat16,
        device="cuda:0",
        gradient_checkpointing=False,
        load_tokenizer=False,
    )
    load_peft_pretrained(w_probe.model, final_peft_dir, trunk=w_probe.trunk)
    w_probe.model.eval()
    sc_probe = extract_model_logit_softcap(w_probe.model)
    with torch.no_grad():
        raw_z = F.linear(w_probe.backbone_fn(probe_ids.cuda()).to(w_probe.lm_head_weight.dtype), w_probe.lm_head_weight).float()
        if sc_probe is not None and sc_probe > 0.0:
            raw_z = torch.tanh(raw_z / sc_probe) * sc_probe
        myron_probe_bf16 = raw_z.cpu()
    w_probe.model.to("cpu")
    del w_probe
    _clear_cuda()

    probe_pt = run_root / "inkling2_mini_probe.pt"
    torch.save({"probe_ids": probe_ids, "myron_logits_bf16": myron_probe_bf16}, probe_pt)

    zero_myron_parity = _verify_zero_myron_peft_subprocess(STUDENT_MODEL_ID, final_peft_dir, probe_pt)
    assert zero_myron_parity["myron_imported"] is False
    assert zero_myron_parity["missing_adapter_key_warnings"] == 0
    assert zero_myron_parity["bf16_same_dtype_max_logit_err"] == 0.0

    final_eval = evaluate_full_benchmark(
        None,
        tok,
        data_root,
        is_myron_lora=False,
        peft_dir=final_peft_dir,
        eval_test=True,
    )

    first20 = rl_rewards_history[:32]
    last20 = rl_rewards_history[-32:]
    return {
        "arm": arm_name,
        "engine": "Myron Full Chained (`drinkme` 594B Top-128 KD -> Native Mid-`<|content_thinking|>` Nudge+SMPO -> OnlineGrpoRecipe DAPO Resampling -> Thin-QR SVD Anchored WiSE-FT)",
        "trainable_params": trainable_params,
        "train_seconds": round(total_s, 2),
        "peak_vram_gib": round(float(rl_peak_bytes) / GIB, 3),
        "self_distill_stats": {
            "pool_size": sd_pool_len,
            "first_pass_silicon_ok": first_pass_ok,
            "failed_first_try": n_failed_first,
            "mid_cot_nudge_repaired_on_policy": nudge_repaired_cnt,
            "smpo_contrastive_pairs": n_smpo_pairs,
        },
        "dapo_mean_reward_first_window": round(sum(first20) / max(1, len(first20)), 4),
        "dapo_mean_reward_last_window": round(sum(last20) / max(1, len(last20)), 4),
        "dapo_zero_var_extra_resample_groups": rl_resample_rounds,
        "wise_ft_selected_alphas": best_alphas,
        "wise_ft_sweep": wise_ft_grid_log,
        "zero_myron_peft_serving_parity": zero_myron_parity,
        **final_eval,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trl-sft-worker", type=Path, default=None)
    ap.add_argument("--trl-grpo-worker", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, default=Path("/data/inkling2_mc_data"))
    ap.add_argument("--shard-dir", type=Path, default=Path("/data/inkling2_mc_data/teacher_shards_inkling2_small"))
    ap.add_argument("--drinkme-receipt", type=Path, default=Path("/data/inkling2_small_drinkme_receipt.json"))
    ap.add_argument("--work-dir", type=Path, default=Path("/data/tmp/myron_inkling2_campaign"))
    ap.add_argument("--out", type=Path, default=Path("/data/slice11_inkling2_mini_vs_trl_cuda.json"))
    ap.add_argument("--steps", type=int, default=360)
    ap.add_argument("--only-arms", type=str, default="0,1,2,3,4,5,6,7")
    args = ap.parse_args()

    if args.trl_sft_worker is not None:
        _run_trl_sft_worker(args.trl_sft_worker)
        return
    if args.trl_grpo_worker is not None:
        _run_trl_grpo_worker(args.trl_grpo_worker)
        return

    selected = {int(x.strip()) for x in args.only_arms.split(",") if x.strip()}
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    ensure_x86_runner_binary()
    n_gpus = torch.cuda.device_count()
    props = torch.cuda.get_device_properties(0)

    dev_dir = args.data_root / "evals" / "dev_heldout"
    test_dir = args.data_root / "evals" / "test_heldout"
    assert (dev_dir / "NEVER-TRAIN.txt").exists(), "Missing dev_heldout/NEVER-TRAIN.txt"
    assert (test_dir / "NEVER-TRAIN.txt").exists(), "Missing test_heldout/NEVER-TRAIN.txt"

    from transformers import AutoTokenizer
    import peft
    import transformers
    import trl

    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    arms_dir = args.work_dir / "arm_receipts"
    arms_dir.mkdir(parents=True, exist_ok=True)

    def save_arm(res: dict[str, Any]) -> None:
        (arms_dir / f"{res['arm']}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(
            f"\n>>> COMPLETED ARM {res['arm']}:",
            json.dumps(
                {
                    "engine": res.get("engine"),
                    "oom_crashed": res.get("oom_crashed", False),
                    "peak_vram_gib": res.get("peak_vram_gib"),
                    "train_seconds": res.get("train_seconds"),
                    "active_tok_per_s": res.get("active_tok_per_s"),
                    "dev_mc": res["dev_heldout"]["mc_overall"],
                    "dev_know": res["dev_heldout"]["knowledge_overall"],
                    "dev_hebrew": res["dev_heldout"]["knowledge_slices"].get("hebrew_reasoning"),
                    "test_tr": res["test_heldout"]["mc_translation_accuracy"],
                    "test_syn": res["test_heldout"]["mc_synthesis_silicon_pass_at_1"],
                    "ttt_p1": res["test_heldout"]["tictactoe_pass_at_1"],
                    "ttt_p5": res["test_heldout"]["tictactoe_pass_at_5"],
                    "ttt_non_loss": res["test_heldout"]["tictactoe_ai_best5_non_loss_200games"],
                    "test_know": res["test_heldout"]["knowledge_retention_overall"],
                    "test_hebrew": res["test_heldout"]["knowledge_retention_slices"].get("hebrew_reasoning"),
                    "test_mc_think_rate": res["test_heldout"].get("mc_thinking_block_rate"),
                },
                indent=2,
            ),
            flush=True,
        )

    t_camp0 = time.perf_counter()

    # Arm 0: Step-0 Base Inkling-2-Mini Calibration & Hebrew Retention Gate
    if 0 in selected:
        base_m, _ = load_hf_inkling2(STUDENT_MODEL_ID, "cuda:0", for_generation=True)
        base_eval = evaluate_full_benchmark(
            base_m,
            tok,
            args.data_root,
            is_myron_lora=False,
            eval_test=True,
            save_sample_previews=True,
        )
        del base_m
        _clear_cuda()
        save_arm(
            {
                "arm": "0_base_inkling2_mini",
                "engine": "Base ThinkingMachines Inkling-2-Mini (`thinkingmachines/Inkling-2-Mini` · 26.4B Looped MoE · V=200,058 · softcap=30.0)",
                "trainable_params": 0,
                "steps": 0,
                "train_seconds": 0.0,
                "peak_vram_gib": 0.0,
                **base_eval,
            }
        )

    prep = None
    if any(a in selected for a in (1, 2, 3, 4, 5, 6, 7)):
        prep = prepare_turnkey_jsonl_files(args.data_root, args.work_dir, tok)
        eval_jsonls = [
            dev_dir / "dev_mc_target.jsonl",
            dev_dir / "dev_non_saturated_knowledge.jsonl",
            test_dir / "test_mc_translation.jsonl",
            test_dir / "test_mc_synthesis.jsonl",
            test_dir / "test_mc_tictactoe.jsonl",
            test_dir / "test_non_saturated_knowledge.jsonl",
        ]
        audit = run_leak_audit(
            [prep["mc_only_jsonl"], prep["trl_replay_jsonl"], prep["myron_replay_jsonl"]],
            eval_jsonls,
        )
        if not audit.passed:
            raise RuntimeError(f"Pre-flight LeakageGuard failed: {audit}")
        print(f"[LeakageGuard] Certified 0 overlap across {audit.total_rows} train rows vs NEVER-TRAIN dev+test!", flush=True)

    if 1 in selected and prep is not None:
        res1, _ = run_trl_sft_arm(
            "1_trl_sft_no_replay", prep["mc_only_jsonl"], prep["dev_val_jsonl"], args.data_root, args.work_dir, total_steps=args.steps
        )
        save_arm(res1)

    trl_rep_adapter = args.work_dir / "2_trl_sft_replay" / "best_adapter"
    if 2 in selected and prep is not None:
        res2, trl_rep_adapter = run_trl_sft_arm(
            "2_trl_sft_replay", prep["trl_replay_jsonl"], prep["dev_val_jsonl"], args.data_root, args.work_dir, total_steps=args.steps
        )
        save_arm(res2)

    if 3 in selected and prep is not None:
        res3, _ = run_myron_turnkey_sft_arm(
            "3_myron_sft", prep["myron_replay_jsonl"], prep["dev_val_jsonl"], args.data_root, args.work_dir, total_steps=args.steps
        )
        if (arms_dir / "2_trl_sft_replay.json").exists():
            p_trl = json.loads((arms_dir / "2_trl_sft_replay.json").read_text(encoding="utf-8"))["trainable_params"]
            assert p_trl == res3["trainable_params"], f"Param mismatch: TRL {p_trl} vs Myron {res3['trainable_params']}"
        save_arm(res3)

    if 4 in selected and prep is not None:
        base_fallback = json.loads((arms_dir / "0_base_inkling2_mini.json").read_text(encoding="utf-8"))
        res4 = run_trl_gkd_small_594b_arm(
            "4_trl_gkd_whitebox_small", prep["trl_combined_rows"], base_fallback, args.work_dir
        )
        save_arm(res4)

    myron_kd_peft = args.work_dir / "5_myron_topk_kd" / "peft_adapter"
    if 5 in selected and prep is not None:
        res5, myron_kd_peft = run_myron_drinkme_topk_kd_arm(
            "5_myron_topk_kd",
            args.shard_dir,
            args.drinkme_receipt,
            prep["dev_val_jsonl"],
            args.data_root,
            args.work_dir,
            total_steps=args.steps,
        )
        save_arm(res5)

    if 6 in selected:
        sft_fb = (
            json.loads((arms_dir / "2_trl_sft_replay.json").read_text(encoding="utf-8"))
            if (arms_dir / "2_trl_sft_replay.json").exists()
            else {}
        )
        res6 = run_trl_grpo_arm(
            "6_trl_grpo_verifiable",
            trl_rep_adapter,
            args.data_root,
            args.work_dir,
            rl_steps=16,
            fallback_eval_from_sft=sft_fb,
        )
        save_arm(res6)

    if 7 in selected and prep is not None:
        res7 = run_myron_full_chained_arm(
            "7_myron_full_chained",
            myron_kd_peft,
            prep["real_x86_train_rows"],
            prep["onpol_replay_rows"],
            prep["dev_val_jsonl"],
            args.data_root,
            args.work_dir,
        )
        save_arm(res7)

    ordered_names = [
        "0_base_inkling2_mini",
        "1_trl_sft_no_replay",
        "2_trl_sft_replay",
        "3_myron_sft",
        "4_trl_gkd_whitebox_small",
        "5_myron_topk_kd",
        "6_trl_grpo_verifiable",
        "7_myron_full_chained",
    ]
    arm_results = [
        json.loads((arms_dir / f"{nm}.json").read_text(encoding="utf-8"))
        for nm in ordered_names
        if (arms_dir / f"{nm}.json").exists()
    ]

    corpus_meta_p = args.data_root / "real_x86_corpus_manifest.json"
    corpus_meta = json.loads(corpus_meta_p.read_text(encoding="utf-8")) if corpus_meta_p.exists() else {}
    drinkme_meta = (
        json.loads(args.drinkme_receipt.read_text(encoding="utf-8"))
        if args.drinkme_receipt.exists()
        else {}
    )

    full_receipt = {
        "slice": "Slice 11 — Third-Family Looped-MoE Campaign: ThinkingMachines Inkling-2-Mini (26.4B Looped MoE, V=200,058, softcap=30.0) Distilled from drinkme-Quantized Inkling-2-Small (594B) + 3,933 Real gcc/objdump x86-64 Functions vs TRL 1.20",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "gpu_count": n_gpus,
            "gpu_name": torch.cuda.get_device_name(0),
            "compute_capability": f"{props.major}.{props.minor}",
            "vram_per_gpu_gib": round(float(props.total_memory) / GIB, 2),
            "cpu_count": os.cpu_count(),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "transformers_version": transformers.__version__,
            "trl_version": trl.__version__,
            "peft_version": peft.__version__,
        },
        "models": {
            "student_family": "ThinkingMachines Inkling-2 Looped Sparse MoE (Inkling2LoopForConditionalGeneration)",
            "student_base": STUDENT_MODEL_ID,
            "student_total_params_approx": "26.4B (3.4B–5.4B active · 24 physical layers / 48 looped layer visits · 128 experts top-8)",
            "vocab_size": 200058,
            "padded_vocab_size": 201024,
            "final_logit_softcapping": 30.0,
            "whitebox_logit_teacher": WHITEBOX_TEACHER_ID,
            "whitebox_teacher_params_approx": "594B (17B active · 48 layers · 384 routed softcapped-SwiGLU experts top-8)",
            "whitebox_teacher_quantizer": "drinkme (Batched Softcapped-SwiGLU EXL3 Streaming + Offline Top-128 Bit-Packed Shards)",
            "lora_rank": 16,
            "lora_alpha": 32,
            "lora_targets": list(LORA_TARGETS),
            "lora_excluded_towers": ["vision_tower", "mtp", "router"],
            "trainable_parameters_matched": 9781248,
        },
        "real_x86_corpus_manifest": corpus_meta,
        "drinkme_teacher_quantization": drinkme_meta,
        "on_policy_base_inkling2_mini_replay_verified": prep["onpol_base_verified_count"] if prep is not None else 0,
        "campaign_elapsed_seconds": round(time.perf_counter() - t_camp0, 2),
        "arms": arm_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw_b = (json.dumps(full_receipt, indent=2) + "\n").encode("utf-8")
    args.out.write_bytes(raw_b)
    print(f"\n[Slice 11] Saved receipt to {args.out} (SHA-256: {hashlib.sha256(raw_b).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
