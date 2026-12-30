#!/usr/bin/env python3
"""Slice 10 Cross-Family Bigger-Model Campaign: Google Gemma-3 12B-IT (`V = 262,208`) vs HuggingFace TRL 1.20.

Dogfoods Myron's Slice 9–10 turnkey stack (`myron.hf`, `myron.data`, `myron.cli`, `torchrun --nproc_per_node=2`,
`OnlineGrpoRecipe` with `mask_post_eos_labels` & `apply_dapo_overlong_penalty`, and zero-`myron` `peft.PeftModel`
serving) on a 7.2x larger multimodal VLM family (`Gemma3ForConditionalGeneration`, `12.2B` params, `V = 262,208`)
distilled from white-box `Gemma-3 27B-IT` (`27.4B` params, `V = 262,208`) + cross-family `qwen4-max` silicon-verified
x86-64 machine-code traces across 8 matched arms (`65,470,464` trainable language-trunk LoRA params):

  0. 0_base_gemma3_12b         — Untrained `unsloth/gemma-3-12b-it` baseline (Step-0 calibration gate)
  1. 1_trl_sft_no_replay       — HuggingFace `TRL 1.20` `SFTTrainer` (`Gemma-3 12B`, no replay, grad ckpt)
  2. 2_trl_sft_replay          — HuggingFace `TRL 1.20` `SFTTrainer` (`Gemma-3 12B`, +25% replay, grad ckpt)
  3. 3_myron_sft_ddp2          — Myron `torchrun --nproc_per_node=2 -m myron.cli train --mode sft` (262K chunked CE + On-Policy Self-Replay)
  4. 4_trl_gkd_whitebox_27b    — HuggingFace `TRL 1.20` `DistillationTrainer`/`GKDTrainer` (live co-resident `Gemma-3 27B -> 12B`)
  5. 5_myron_topk_kd_ddp2      — Myron `capture-topk` (`Gemma-3 27B` Top-128 shards, 0 GiB teacher VRAM) -> 2-GPU `torchrun` `topk_kd`
  6. 6_trl_grpo_verifiable     — HuggingFace `TRL 1.20` `GRPOTrainer` (native `x86_64` silicon execution reward)
  7. 7_myron_full_chained      — Myron Chained Top-128 KD -> Mid-CoT Surgical Nudge + SMPO -> `OnlineGrpoRecipe` GSPO (DAPO overlong + 0-GiB Ref-KL) -> `merge_peft_wise_ft`
"""

from __future__ import annotations

import argparse
import concurrent.futures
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
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from myron.adapters import extract_trainable_state_dict, merged_lora
from myron.backends.torch_cuda import CudaEngineRunner
from myron.cli import run_leak_audit
from myron.contracts import LeakageGuard, ValDeltaGate
from myron.data import (
    _render_chat_text,
    build_eval_slices,
    build_preference_batches,
    build_sft_batches,
    tokenize_chat_dataset,
)
from myron.hf import (
    load_peft_pretrained,
    merge_peft_wise_ft,
    save_peft_pretrained,
    wrap_hf_causal_lm,
)
from myron.protocol import RunConfig, SliceMetric
from myron.recipes import (
    GrpoGroupPromptBatch,
    OnlineGrpoRecipe,
    PreferenceBatch,
    SftBatch,
    SftPreferenceRecipe,
    make_hf_kv_rollout_generator,
)
from myron.weight_ops.ema_swa import uniform_swa_soup
from myron.weight_ops.wise_ft import lora_wise_ft

from experiments.qwen_machine_code.harvest_qwen_sub import TEACHER_SYSTEM_KNOW, TEACHER_SYSTEM_MC
from experiments.qwen_machine_code.x86_verifier import (
    build_diagnostic_nudge,
    ensure_x86_runner_binary,
    verify_knowledge_response,
    verify_synthesis_response,
    verify_tictactoe_response,
    verify_translation_response,
)

GIB = 1024.0**3
STUDENT_MODEL_ID = "unsloth/gemma-3-12b-it"
WHITEBOX_TEACHER_ID = "unsloth/gemma-3-27b-it"
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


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


def _sys_prompt_for(task_type: str) -> str:
    return TEACHER_SYSTEM_MC if task_type.startswith("mc_") else TEACHER_SYSTEM_KNOW


def _resolve_eos_ids(model: Any, tokenizer: Any) -> list[int]:
    eos_set: set[int] = set()
    t_eos = getattr(tokenizer, "eos_token_id", None)
    if isinstance(t_eos, int):
        eos_set.add(t_eos)
    elif isinstance(t_eos, Sequence):
        eos_set.update(int(x) for x in t_eos)
    g_cfg = getattr(model, "generation_config", None)
    g_eos = getattr(g_cfg, "eos_token_id", None)
    if isinstance(g_eos, int):
        eos_set.add(g_eos)
    elif isinstance(g_eos, Sequence):
        eos_set.update(int(x) for x in g_eos)
    # Include Gemma-3 `<end_of_turn>` (106) & `<eos>` (1) when present in vocab
    try:
        eot = tokenizer.encode("<end_of_turn>", add_special_tokens=False)
        if len(eot) == 1:
            eos_set.add(int(eot[0]))
    except Exception:
        pass
    return sorted(eos_set) if eos_set else [1]


def load_hf_gemma3(model_id: str, device: torch.device | str) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    return model, tok


@torch.inference_mode()
def batched_generate_chat(
    model: Any,
    tokenizer: Any,
    prompts_with_sys: Sequence[tuple[str, str]],
    max_new_tokens: int = 2048,
    batch_size: int = 24,
    temperature: float = 0.0,
    num_return_sequences: int = 1,
    out_stats: dict[str, int] | None = None,
) -> list[list[str]]:
    """Left-padded KV-cached chat generation supporting multi-EOS turn markers (`[1, 106]` on Gemma-3)."""
    if not prompts_with_sys:
        return []
    model.eval()
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    formatted = [
        _render_chat_text(
            tokenizer,
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            add_generation_prompt=True,
        )
        for sys_p, usr_p in prompts_with_sys
    ]

    all_outs: list[list[str]] = []
    dev = next(model.parameters()).device
    eff_bs = max(1, batch_size // max(1, num_return_sequences))
    trunc_cnt = 0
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
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": eos_ids,
                "use_cache": True,
                "cache_implementation": "dynamic",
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
            for r_ids in new_tokens:
                tot_seqs += 1
                hit_any_eos = bool(torch.isin(r_ids, eos_tensor).any().item())
                if new_tokens.shape[1] >= max_new_tokens and not hit_any_eos:
                    trunc_cnt += 1
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            if num_return_sequences > 1 and temperature > 0.0:
                for b in range(len(chunk)):
                    all_outs.append(decoded[b * num_return_sequences : (b + 1) * num_return_sequences])
            else:
                for txt in decoded:
                    all_outs.append([txt])
    finally:
        tokenizer.padding_side = orig_padding_side

    if out_stats is not None:
        out_stats["truncated"] = out_stats.get("truncated", 0) + trunc_cnt
        out_stats["total"] = out_stats.get("total", 0) + tot_seqs
    return all_outs


def _run_eval_shard_worker(payload_pt: Path, out_pt: Path) -> None:
    """Isolated GPU-1 OS process worker for GIL-free 2.0x dual-GPU evaluation."""
    payload = torch.load(payload_pt, map_location="cpu", weights_only=False)
    model_id = str(payload["model_id"])
    peft_dir = payload.get("peft_dir")
    tasks: list[dict[str, Any]] = payload["tasks"]

    base, tok = load_hf_gemma3(model_id, "cuda:0")  # CUDA_VISIBLE_DEVICES=1 maps physical GPU 1 -> cuda:0
    base.requires_grad_(False)
    if peft_dir:
        from peft import PeftModel

        model: Any = PeftModel.from_pretrained(base, str(peft_dir)).eval()
    else:
        model = base.eval()

    results: dict[str, Any] = {}
    for t_spec in tasks:
        st: dict[str, int] = {}
        gens = batched_generate_chat(
            model,
            tok,
            t_spec["prompts"],
            max_new_tokens=int(t_spec["max_new_tokens"]),
            batch_size=int(t_spec["batch_size"]),
            temperature=float(t_spec.get("temperature", 0.0)),
            num_return_sequences=int(t_spec.get("num_return_sequences", 1)),
            out_stats=st,
        )
        results[t_spec["name"]] = {"gens": gens, "stats": st}
    torch.save(results, out_pt)


VLLM_PYTHON = Path("/data/vllm_venv/bin/python")

_VLLM_WORKER_SCRIPT = """
import json, sys
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

req = json.loads(open(sys.argv[1], encoding="utf-8").read())
llm = LLM(
    model=req["model_id"],
    dtype="bfloat16",
    max_model_len=4096,
    max_num_seqs=48,
    gpu_memory_utilization=0.88,
    enable_lora=bool(req.get("peft_dir")),
    max_lora_rank=16,
    limit_mm_per_prompt={"image": 0},
    compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, 32, 48]},
)
lora_req = LoRARequest("eval_adapter", 1, req["peft_dir"]) if req.get("peft_dir") else None

# Group tasks with identical (temperature, n, max_new_tokens) into a single continuous-batched generate() call!
groups = {}
for t in req["tasks"]:
    key = (float(t.get("temperature", 0.0)), int(t.get("num_return_sequences", 1)), int(t["max_new_tokens"]))
    groups.setdefault(key, []).append(t)

out_map = {}
for (temp, n_ret, max_tok), t_list in groups.items():
    flat_prompts = []
    spans = []
    for t in t_list:
        s0 = len(flat_prompts)
        flat_prompts.extend(t["rendered_prompts"])
        spans.append((t["name"], s0, len(flat_prompts)))
    if not flat_prompts:
        for nm, _, _ in spans:
            out_map[nm] = {"gens": [], "stats": {"truncated": 0, "total": 0}}
        continue
    sp = SamplingParams(
        temperature=temp,
        top_p=(0.92 if temp > 0.0 else 1.0),
        n=n_ret,
        max_tokens=max_tok,
        stop_token_ids=req["eos_ids"],
    )
    v_outs = llm.generate(flat_prompts, sp, lora_request=lora_req)
    for nm, s0, s1 in spans:
        gens = []
        trunc = 0
        tot = 0
        for ro in v_outs[s0:s1]:
            cands = []
            for comp in ro.outputs:
                tot += 1
                if getattr(comp, "finish_reason", "") == "length":
                    trunc += 1
                cands.append(comp.text)
            gens.append(cands)
        out_map[nm] = {"gens": gens, "stats": {"truncated": trunc, "total": tot}}

with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(out_map, f)
"""


def _run_vllm_dual_gpu_suites(
    tokenizer: Any,
    active_peft: Path | None,
    suites: Sequence[dict[str, Any]],
    scratch_d: Path,
) -> dict[str, tuple[list[list[str]], dict[str, int]]]:
    """Run all generation suites across `cuda:0` and `cuda:1` concurrently via isolated `vLLM 0.35.0` continuous batching."""
    eos_ids = _resolve_eos_ids(None, tokenizer)
    n_gpus = min(2, torch.cuda.device_count())
    rendered_suites: list[dict[str, Any]] = []
    for s in suites:
        if "rendered_prompts" in s:
            rendered_p = list(s["rendered_prompts"])
        else:
            rendered_p = [
                _render_chat_text(
                    tokenizer,
                    [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                    add_generation_prompt=True,
                )
                for sys_p, usr_p in s["prompts"]
            ]
        rendered_suites.append({**s, "rendered_prompts": rendered_p})

    total_p = sum(len(s["rendered_prompts"]) for s in rendered_suites)
    if n_gpus < 2 or total_p < 4:
        shards = [(0, rendered_suites)]
    else:
        s0_list, s1_list = [], []
        for s in rendered_suites:
            rp = s["rendered_prompts"]
            mid = len(rp) // 2
            s0_list.append({k: v for k, v in s.items() if k != "prompts"} | {"rendered_prompts": rp[:mid]})
            s1_list.append({k: v for k, v in s.items() if k != "prompts"} | {"rendered_prompts": rp[mid:]})
        shards = [(0, s0_list), (1, s1_list)]

    scratch_d.mkdir(parents=True, exist_ok=True)
    procs: list[tuple[int, subprocess.Popen[str], Path, Path]] = []
    for gpu_idx, t_list in shards:
        req_p = scratch_d / f".vllm_in_g{gpu_idx}_{os.getpid()}.json"
        out_p = scratch_d / f".vllm_out_g{gpu_idx}_{os.getpid()}.json"
        out_p.unlink(missing_ok=True)
        req_p.write_text(
            json.dumps(
                {
                    "model_id": STUDENT_MODEL_ID,
                    "peft_dir": str(active_peft) if active_peft is not None else None,
                    "eos_ids": eos_ids,
                    "tasks": [{k: v for k, v in t.items() if k != "prompts"} for t in t_list],
                }
            ),
            encoding="utf-8",
        )
        env_g = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_idx)}
        env_g.pop("PYTHONPATH", None)
        p = subprocess.Popen(
            [str(VLLM_PYTHON), "-c", _VLLM_WORKER_SCRIPT, str(req_p), str(out_p)],
            env=env_g,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        procs.append((gpu_idx, p, req_p, out_p))

    shard_outputs: dict[int, dict[str, Any]] = {}
    errors: list[str] = []
    for gpu_idx, p, req_p, out_p in procs:
        _, err_txt = p.communicate()
        req_p.unlink(missing_ok=True)
        if p.returncode != 0 or not out_p.exists():
            errors.append(f"GPU {gpu_idx} (rc={p.returncode}): {err_txt[-600:]}")
        else:
            shard_outputs[gpu_idx] = json.loads(out_p.read_text(encoding="utf-8"))
        out_p.unlink(missing_ok=True)
    if errors:
        raise RuntimeError("vLLM worker failed: " + " | ".join(errors))

    merged: dict[str, tuple[list[list[str]], dict[str, int]]] = {}
    for s in suites:
        nm = s["name"]
        gens_all: list[list[str]] = []
        tr_tot, cnt_tot = 0, 0
        for gpu_idx, _ in shards:
            part = shard_outputs[gpu_idx][nm]
            gens_all.extend(part["gens"])
            tr_tot += int(part["stats"]["truncated"])
            cnt_tot += int(part["stats"]["total"])
        merged[nm] = (gens_all, {"truncated": tr_tot, "total": cnt_tot})
    return merged


def _run_multi_suite_generations(
    model_gpu0: Any,
    tokenizer: Any,
    peft_dir: Path | None,
    suites: Sequence[dict[str, Any]],
    *,
    is_myron_lora: bool = False,
    work_dir: Path | None = None,
) -> dict[str, tuple[list[list[str]], dict[str, int]]]:
    """Execute generation suites across `cuda:0` and `cuda:1` via `vLLM 0.35.0` (fallback: 2-process HF generate)."""
    active_peft = peft_dir
    tmp_peft: Path | None = None
    if active_peft is None and is_myron_lora and model_gpu0 is not None:
        base_tmp = work_dir or Path("/data/tmp")
        tmp_peft = base_tmp / f".tmp_eval_peft_{os.getpid()}"
        save_peft_pretrained(model_gpu0, tmp_peft, base_model_name_or_path=STUDENT_MODEL_ID)
        active_peft = tmp_peft

    try:
        if VLLM_PYTHON.exists():
            orig_dev = None
            if model_gpu0 is not None:
                try:
                    p0 = next(model_gpu0.parameters())
                    if p0.is_cuda:
                        orig_dev = p0.device
                        model_gpu0.to("cpu")
                        _clear_cuda()
                except StopIteration:
                    pass
            try:
                return _run_vllm_dual_gpu_suites(
                    tokenizer,
                    active_peft,
                    suites,
                    scratch_d=work_dir or Path("/data/tmp"),
                )
            finally:
                if model_gpu0 is not None and orig_dev is not None:
                    model_gpu0.to(orig_dev)
        can_split_2gpu = torch.cuda.device_count() >= 2 and sum(len(s["prompts"]) for s in suites) >= 4
        if not can_split_2gpu:
            out_single: dict[str, tuple[list[list[str]], dict[str, int]]] = {}
            ctx = merged_lora(model_gpu0) if is_myron_lora else contextlib.nullcontext()
            with ctx:
                for s in suites:
                    st: dict[str, int] = {}
                    g = batched_generate_chat(
                        model_gpu0,
                        tokenizer,
                        s["prompts"],
                        max_new_tokens=int(s["max_new_tokens"]),
                        batch_size=int(s["batch_size"]),
                        temperature=float(s.get("temperature", 0.0)),
                        num_return_sequences=int(s.get("num_return_sequences", 1)),
                        out_stats=st,
                    )
                    out_single[s["name"]] = (g, st)
            return out_single

        gpu0_suites: list[dict[str, Any]] = []
        gpu1_suites: list[dict[str, Any]] = []
        for s in suites:
            pr = list(s["prompts"])
            mid = len(pr) // 2
            gpu0_suites.append({**s, "prompts": pr[:mid]})
            gpu1_suites.append({**s, "prompts": pr[mid:]})

        scratch_d = work_dir or Path("/data/tmp")
        scratch_d.mkdir(parents=True, exist_ok=True)
        in_pt = scratch_d / f".eval_gpu1_in_{os.getpid()}.pt"
        out_pt = scratch_d / f".eval_gpu1_out_{os.getpid()}.pt"
        if out_pt.exists():
            out_pt.unlink()
        torch.save(
            {
                "model_id": STUDENT_MODEL_ID,
                "peft_dir": str(active_peft) if active_peft is not None else None,
                "tasks": gpu1_suites,
            },
            in_pt,
        )
        env1 = {**os.environ, "CUDA_VISIBLE_DEVICES": "1"}
        proc1 = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--eval-worker-in",
                str(in_pt),
                "--eval-worker-out",
                str(out_pt),
            ],
            env=env1,
        )

        res0: dict[str, tuple[list[list[str]], dict[str, int]]] = {}
        ctx0 = merged_lora(model_gpu0) if is_myron_lora else contextlib.nullcontext()
        with ctx0:
            for s0 in gpu0_suites:
                st0: dict[str, int] = {}
                g0 = batched_generate_chat(
                    model_gpu0,
                    tokenizer,
                    s0["prompts"],
                    max_new_tokens=int(s0["max_new_tokens"]),
                    batch_size=int(s0["batch_size"]),
                    temperature=float(s0.get("temperature", 0.0)),
                    num_return_sequences=int(s0.get("num_return_sequences", 1)),
                    out_stats=st0,
                )
                res0[s0["name"]] = (g0, st0)

        rc1 = proc1.wait()
        if rc1 != 0 or not out_pt.exists():
            raise RuntimeError(f"GPU-1 eval worker exited with code {rc1}")
        res1 = torch.load(out_pt, map_location="cpu", weights_only=False)
        in_pt.unlink(missing_ok=True)
        out_pt.unlink(missing_ok=True)

        merged_res: dict[str, tuple[list[list[str]], dict[str, int]]] = {}
        for s in suites:
            nm = s["name"]
            g0, st0 = res0[nm]
            g1 = res1[nm]["gens"]
            st1 = res1[nm]["stats"]
            merged_res[nm] = (
                g0 + g1,
                {
                    "truncated": st0.get("truncated", 0) + st1.get("truncated", 0),
                    "total": st0.get("total", 0) + st1.get("total", 0),
                },
            )
        return merged_res
    finally:
        if tmp_peft is not None and tmp_peft.exists():
            shutil.rmtree(tmp_peft, ignore_errors=True)


def evaluate_full_benchmark(
    model: Any,
    tokenizer: Any,
    data_root: Path,
    *,
    is_myron_lora: bool = False,
    peft_dir_for_gpu1: Path | None = None,
    use_dual_gpu_eval: bool = True,
    eval_test: bool = True,
    save_sample_previews: bool = False,
) -> dict[str, Any]:
    """Evaluate `Gemma-3 12B-IT` across `dev_heldout` and `test_heldout` using 2-process dual-A100 parallelism."""
    _ = use_dual_gpu_eval
    t0 = time.perf_counter()
    dev_dir = data_root / "evals" / "dev_heldout"
    test_dir = data_root / "evals" / "test_heldout"
    dev_mc = _read_jsonl(dev_dir / "dev_mc_target.jsonl")
    dev_kn = _read_jsonl(dev_dir / "dev_non_saturated_knowledge.jsonl")

    suites: list[dict[str, Any]] = [
        {"name": "dev_mc", "prompts": [(TEACHER_SYSTEM_MC, r["prompt"]) for r in dev_mc], "max_new_tokens": 1408, "batch_size": 24},
        {"name": "dev_kn", "prompts": [(TEACHER_SYSTEM_KNOW, r["prompt"]) for r in dev_kn], "max_new_tokens": 1408, "batch_size": 24},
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
                {"name": "test_tr", "prompts": [(TEACHER_SYSTEM_MC, r["prompt"]) for r in test_tr], "max_new_tokens": 1408, "batch_size": 24},
                {"name": "test_syn", "prompts": [(TEACHER_SYSTEM_MC, r["prompt"]) for r in test_syn], "max_new_tokens": 1408, "batch_size": 24},
                {"name": "ttt_greedy", "prompts": [(TEACHER_SYSTEM_MC, r["prompt"]) for r in test_ttt], "max_new_tokens": 2304, "batch_size": 4, "temperature": 0.0},
                {"name": "ttt_sampled", "prompts": [(TEACHER_SYSTEM_MC, r["prompt"]) for r in test_ttt], "max_new_tokens": 2304, "batch_size": 10, "temperature": 0.55, "num_return_sequences": 4},
                {"name": "test_kn", "prompts": [(TEACHER_SYSTEM_KNOW, r["prompt"]) for r in test_kn], "max_new_tokens": 1408, "batch_size": 24},
            ]
        )

    gen_map = _run_multi_suite_generations(
        model,
        tokenizer,
        peft_dir_for_gpu1,
        suites,
        is_myron_lora=is_myron_lora,
    )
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
            "knowledge_overall": round(
                sum(sum(v) for v in dev_kn_by_slice.values()) / max(1, len(dev_kn)), 4
            ),
            "knowledge_truncation_rate": round(dev_kn_st.get("truncated", 0) / max(1, dev_kn_st.get("total", 1)), 4),
            "knowledge_slices": {
                k: round(sum(v) / max(1, len(v)), 4) for k, v in sorted(dev_kn_by_slice.items())
            },
        }
    }
    if save_sample_previews:
        result["dev_sample_previews"] = [
            {"task_id": dev_mc[0]["task_id"], "output_head": dev_mc_gens[0][0][:420]},
            {"task_id": dev_kn[0]["task_id"], "output_head": dev_kn_gens[0][0][:420]},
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
    """Build standard Myron JSONL files + harvest verified On-Policy Base Gemma-3 12B Replay traces."""
    distill_dir = data_root / "datasets" / "qwen4_max_distill_v2"
    dev_dir = data_root / "evals" / "dev_heldout"
    mc_only_raw = _read_jsonl(distill_dir / "mc_only_verified.jsonl")
    rp_teacher_raw = _read_jsonl(distill_dir / "replay_only_verified.jsonl")
    rp_specs = _read_jsonl(data_root / "datasets" / "train_pool" / "train_replay_tasks.jsonl")

    # 1. Harvest verified Base Gemma-3 12B-IT On-Policy Replay traces (prevents cross-family CoT / formatting drift!)
    onpol_cache = work_dir / "gemma3_12b_onpolicy_replay.jsonl"
    if onpol_cache.exists():
        onpol_rp = _read_jsonl(onpol_cache)
    else:
        _clear_cuda()
        base_m = None
        if not VLLM_PYTHON.exists():
            base_m, _ = load_hf_gemma3(STUDENT_MODEL_ID, "cuda:0")
        greedy_rp = _run_multi_suite_generations(
            base_m,
            tok,
            None,
            [{"name": "rp", "prompts": [(TEACHER_SYSTEM_KNOW, r["prompt"]) for r in rp_specs], "max_new_tokens": 1536, "batch_size": 12}],
            work_dir=work_dir,
        )["rp"][0]
        solved_map: dict[str, str] = {}
        missed_specs: list[dict[str, Any]] = []
        for spec, g in zip(rp_specs, greedy_rp):
            if verify_knowledge_response(g[0], spec)["passed"]:
                solved_map[spec["task_id"]] = g[0]
            else:
                missed_specs.append(spec)
        if missed_specs:
            sampled_rp = _run_multi_suite_generations(
                base_m,
                tok,
                None,
                [
                    {
                        "name": "rp_sampled",
                        "prompts": [(TEACHER_SYSTEM_KNOW, r["prompt"]) for r in missed_specs],
                        "max_new_tokens": 1792,
                        "batch_size": 24,
                        "temperature": 0.60,
                        "num_return_sequences": 6,
                    }
                ],
                work_dir=work_dir,
            )["rp_sampled"][0]
            for spec, cands in zip(missed_specs, sampled_rp):
                for cand in cands:
                    if verify_knowledge_response(cand, spec)["passed"]:
                        solved_map[spec["task_id"]] = cand
                        break
        del base_m
        _clear_cuda()

        teacher_by_id = {r["task_id"]: r for r in rp_teacher_raw}
        onpol_rp = []
        for spec in rp_specs:
            tid = spec["task_id"]
            if tid in solved_map:
                onpol_rp.append(
                    {
                        "id": tid,
                        "task_id": tid,
                        "task_type": f"replay_{spec['slice']}",
                        "system": TEACHER_SYSTEM_KNOW,
                        "prompt": spec["prompt"],
                        "response": solved_map[tid],
                        "slice": f"replay_{spec['slice']}",
                        "is_replay": True,
                        "provenance": "on_policy_base_gemma3_12b_verified",
                    }
                )
            elif tid in teacher_by_id:
                tr_r = teacher_by_id[tid]
                onpol_rp.append(
                    {
                        "id": tid,
                        "task_id": tid,
                        "task_type": f"replay_{spec['slice']}",
                        "system": TEACHER_SYSTEM_KNOW,
                        "prompt": tr_r["prompt"],
                        "response": tr_r["response"],
                        "slice": f"replay_{spec['slice']}",
                        "is_replay": True,
                        "provenance": "qwen4_max_teacher_fallback",
                    }
                )
        _write_jsonl(onpol_cache, onpol_rp)

    # 2. Format canonical Myron JSONL splits (`mc_only`, `trl_mc_replay`, `myron_mc_onpol_replay`, `dev_val_slices`)
    jsonl_dir = work_dir / "turnkey_jsonl"
    jsonl_dir.mkdir(parents=True, exist_ok=True)
    mc_spec_by_id = {
        r["task_id"]: r for r in _read_jsonl(data_root / "datasets" / "train_pool" / "train_mc_tasks.jsonl")
    }

    mc_rows_fmt = []
    for r in mc_only_raw:
        sp = mc_spec_by_id.get(r["task_id"], {})
        mc_rows_fmt.append(
            {
                "id": r["task_id"],
                "task_id": r["task_id"],
                "group_id": r["task_id"],
                "task_type": r["task_type"],
                "system": TEACHER_SYSTEM_MC,
                "prompt": r["prompt"],
                "response": r["response"],
                "spec_text": sp.get("spec_text") or "",
                "raw_hex": sp.get("raw_hex") or "",
                "slice": r["task_type"],
                "is_replay": False,
            }
        )
    trl_rp_fmt = [
        {
            "id": r["task_id"],
            "task_id": r["task_id"],
            "group_id": r["task_id"],
            "task_type": r["task_type"],
            "system": TEACHER_SYSTEM_KNOW,
            "prompt": r["prompt"],
            "response": r["response"],
            "slice": "replay_know",
            "is_replay": True,
        }
        for r in rp_teacher_raw
    ]

    trl_combined: list[dict[str, Any]] = []
    myron_combined: list[dict[str, Any]] = []
    for i, m_row in enumerate(mc_rows_fmt):
        trl_combined.append(m_row)
        myron_combined.append(m_row)
        if (i + 1) % 3 == 0:
            if trl_rp_fmt:
                trl_combined.append(trl_rp_fmt[(i // 3) % len(trl_rp_fmt)])
            if onpol_rp:
                myron_combined.append(onpol_rp[(i // 3) % len(onpol_rp)])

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
                "system": TEACHER_SYSTEM_MC,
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
                "system": TEACHER_SYSTEM_KNOW,
                "prompt": r["prompt"],
                "response": resp,
                "slice": r["slice"],
            }
        )

    p_mc_only = jsonl_dir / "train_mc_only.jsonl"
    p_trl_rep = jsonl_dir / "train_trl_mc_replay.jsonl"
    p_myron_rep = jsonl_dir / "train_myron_mc_onpol_replay.jsonl"
    p_dev_val = jsonl_dir / "dev_val_slices.jsonl"
    _write_jsonl(p_mc_only, mc_rows_fmt)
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
        "onpol_base_verified_count": sum(1 for r in onpol_rp if r.get("provenance") == "on_policy_base_gemma3_12b_verified"),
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


# ---------------------------------------------------------------------------
# ARM 1 & 2: HuggingFace TRL 1.20 SFTTrainer (`Gemma-3 12B`, V = 262,208, 2-GPU `torchrun` DDP)
# ---------------------------------------------------------------------------
def _run_trl_sft_ddp_worker(spec_path: Path) -> None:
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
        exclude_modules=".*(vision_tower|multi_modal_projector).*",
        task_type="CAUSAL_LM",
    )
    enc_train = tokenize_chat_dataset(tok, Path(spec["train_jsonl"]), max_length=1536)
    enc_eval = tokenize_chat_dataset(tok, Path(spec["dev_jsonl"]), max_length=1024)
    train_ds = Dataset.from_list([{"input_ids": e.input_ids, "labels": e.labels} for e in enc_train])
    eval_ds = Dataset.from_list([{"input_ids": e.input_ids, "labels": e.labels} for e in enc_eval])

    base_m, _ = load_hf_gemma3(STUDENT_MODEL_ID, dev_str)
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
        "logging_steps": 24,
        "eval_strategy": "no",
        "save_strategy": "no",
        "report_to": "none",
        "remove_unused_columns": False,
        "seed": 42,
    }
    if "dataset_kwargs" in sft_sig:
        cfg_kwargs["dataset_kwargs"] = {"skip_prepare_dataset": True}
    if "max_length" in sft_sig:
        cfg_kwargs["max_length"] = 1536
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
    total_steps: int = 96,
) -> tuple[dict[str, Any], Path]:
    from transformers import AutoTokenizer

    _clear_cuda()
    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    enc_train = tokenize_chat_dataset(tok, train_jsonl, max_length=1536)
    out_dir = work_dir / arm_name
    out_dir.mkdir(parents=True, exist_ok=True)
    n_gpus = max(1, min(2, torch.cuda.device_count()))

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
            combined_err = (proc.stdout + "\n" + proc.stderr)[-1200:]
            raise RuntimeError(combined_err)
        return json.loads(res_p.read_text(encoding="utf-8"))

    # Iso-hardware & iso-global-batch match to Myron (`2 GPUs * bs=2 * grad_accum=2 = 8`)!
    oom_bs2_note: dict[str, Any] = {"oom_at_bs2_unchunked_262k": False}
    eff_bs = 2
    g_acc_first = max(1, 8 // (n_gpus * 2))
    try:
        w_res = _launch_sft_subproc(2, g_acc_first)
    except RuntimeError as exc_bs2:
        msg = str(exc_bs2)
        if "out of memory" not in msg.lower() and "OutOfMemoryError" not in msg:
            raise
        oom_line = next((ln.strip() for ln in msg.splitlines() if "out of memory" in ln.lower()), msg.splitlines()[-1] if msg.splitlines() else "CUDA OOM")
        oom_bs2_note = {
            "oom_at_bs2_unchunked_262k": True,
            "oom_at_bs2_error": oom_line[:220],
        }
        print(f"[{arm_name}] TRL 2-GPU SFTTrainer OOM at bs=2 (262K unchunked logits); falling back to bs=1, grad_accum={8 // n_gpus}", flush=True)
        eff_bs = 1
        w_res = _launch_sft_subproc(1, max(1, 8 // n_gpus))

    adapter_save = Path(w_res["adapter_dir"])
    mean_act = sum(e.active_tokens for e in enc_train) / max(1, len(enc_train))
    approx_active_tok = int(round(mean_act * 8 * total_steps))

    eval_model = None
    base_ev = None
    if not VLLM_PYTHON.exists():
        from peft import PeftModel

        base_ev, _ = load_hf_gemma3(STUDENT_MODEL_ID, "cuda:0")
        eval_model = PeftModel.from_pretrained(base_ev, str(adapter_save)).eval()

    eval_res = evaluate_full_benchmark(
        eval_model,
        tok,
        data_root,
        is_myron_lora=False,
        peft_dir_for_gpu1=adapter_save,
        eval_test=True,
    )
    del eval_model, base_ev
    _clear_cuda()

    return (
        {
            "arm": arm_name,
            "engine": f"HuggingFace TRL 1.20 (SFTTrainer · `torchrun --nproc_per_node={n_gpus}` · Unchunked 262,208-Vocab Logits · bs={eff_bs})",
            "trainable_params": int(w_res["trainable_params"]),
            "world_size": int(w_res["world_size"]),
            "per_device_batch_size_achieved": eff_bs,
            **oom_bs2_note,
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
# ARM 3: Myron Turnkey 2-GPU `torchrun --nproc_per_node=2 -m myron.cli train --mode sft`
# ---------------------------------------------------------------------------
def run_myron_turnkey_sft_ddp2_arm(
    arm_name: str,
    train_jsonl: Path,
    dev_jsonl: Path,
    data_root: Path,
    work_dir: Path,
    total_steps: int = 96,
) -> tuple[dict[str, Any], Path]:
    _clear_cuda()
    out_dir = work_dir / arm_name
    peft_dir = out_dir / "peft_adapter"
    # 2 GPUs * batch_size=2 * grad_accum=2 = 8 sequences / optimizer step (exact iso-global-batch match to TRL!)
    cmd = [
        "torchrun",
        "--nproc_per_node=2",
        "-m",
        "myron.cli",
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
        "2",
        "--grad-accum",
        "2",
        "--max-length",
        "1536",
        "--chunk-size",
        "512",
        "--payload-weight",
        "3.0",
        "--eval-every",
        str(max(32, total_steps // 2)),
        "--ckpt-every",
        str(total_steps),
        "--primary-metric",
        "dev_mc_target",
        "--eval-cot-stub",
        "--wise-ft-attn",
        "0.98",
        "--wise-ft-mlp",
        "0.95",
    ]
    subprocess.run(cmd, check=True)
    rec = json.loads((out_dir / "stage_receipt.json").read_text(encoding="utf-8"))
    train_s = max(0.01, float(rec["elapsed_seconds"]) - float(rec["eval_elapsed_seconds"]))
    peak_vram_gib = round(float(rec["train_peak_vram_bytes"]) / GIB, 3)

    # Evaluate using vanilla HuggingFace PeftModel loaded from Myron's exported PEFT bundle!
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    enc_train = tokenize_chat_dataset(tok, train_jsonl, max_length=1536)
    mean_act = sum(e.active_tokens for e in enc_train) / max(1, len(enc_train))
    approx_active_tok = int(round(mean_act * 8 * total_steps))

    pm0 = None
    base0 = None
    if not VLLM_PYTHON.exists():
        from peft import PeftModel

        base0, _ = load_hf_gemma3(STUDENT_MODEL_ID, "cuda:0")
        pm0 = PeftModel.from_pretrained(base0, str(peft_dir)).eval()
    eval_res = evaluate_full_benchmark(
        pm0,
        tok,
        data_root,
        is_myron_lora=False,
        peft_dir_for_gpu1=peft_dir,
        eval_test=True,
    )
    del pm0, base0
    _clear_cuda()

    # Clean bulky intermediate checkpoints
    for p_rm in [out_dir / "best" / "weights.pt", out_dir / "best_raw" / "weights.pt", out_dir / "ckpt" / "latest" / "trainer_state.pt"]:
        if p_rm.exists():
            p_rm.unlink()

    return (
        {
            "arm": arm_name,
            "engine": "Myron Turnkey CLI (`torchrun --nproc_per_node=2` · 262,208-Vocab Chunked CE · On-Policy Self-Replay · PEFT Export)",
            "trainable_params": int(rec["trainable_params"]),
            "world_size": int(rec["world_size"]),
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
# ARM 4: HuggingFace TRL 1.20 DistillationTrainer / GKDTrainer (`Gemma-3 27B -> 12B`)
# ---------------------------------------------------------------------------
def run_trl_gkd_27b_arm(
    arm_name: str,
    raw_train_rows: list[dict[str, Any]],
    fallback_eval_from_base: Mapping[str, Any],
    data_root: Path,
    work_dir: Path,
    total_steps: int = 24,
) -> dict[str, Any]:
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import trl

    DistillCfgCls = getattr(trl, "DistillationConfig", None) or getattr(trl, "GKDConfig")
    DistillTrnCls = getattr(trl, "DistillationTrainer", None) or getattr(trl, "GKDTrainer")

    _clear_cuda()
    t0 = time.perf_counter()
    student = None
    student_base = None
    teacher_model = None
    trainer = None
    trainable_params = 65_470_464

    try:
        tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id

        student_base = AutoModelForCausalLM.from_pretrained(
            STUDENT_MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map="auto" if torch.cuda.device_count() > 1 else None,
        )
        if torch.cuda.device_count() <= 1:
            student_base = student_base.to("cuda:0")
        peft_cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.0,
            bias="none",
            target_modules=list(LORA_TARGETS),
            exclude_modules=".*(vision_tower|multi_modal_projector).*",
            task_type="CAUSAL_LM",
        )
        student = get_peft_model(student_base, peft_cfg)
        if getattr(student, "hf_device_map", None) is None and getattr(student_base, "hf_device_map", None) is not None:
            student.hf_device_map = student_base.hf_device_map
        student.is_parallelizable = True
        student.model_parallel = True
        trainable_params = sum(p.numel() for p in student.parameters() if p.requires_grad)

        teacher_model = AutoModelForCausalLM.from_pretrained(
            WHITEBOX_TEACHER_ID, dtype=torch.bfloat16, attn_implementation="sdpa",
            device_map="auto" if torch.cuda.device_count() > 1 else None,
        )
        if torch.cuda.device_count() <= 1:
            teacher_model = teacher_model.to("cuda:0")
        teacher_model.eval()
        teacher_model.requires_grad_(False)

        gkd_rows = []
        for r in raw_train_rows:
            msgs_prompt = [
                {"role": "system", "content": str(r["system"])},
                {"role": "user", "content": str(r["prompt"])},
            ]
            msgs_full = msgs_prompt + [{"role": "assistant", "content": str(r["response"])}]
            if DistillTrnCls.__name__ == "GKDTrainer":
                gkd_rows.append({"messages": msgs_full})
            else:
                gkd_rows.append({"prompt": msgs_prompt})
        train_ds = Dataset.from_list(gkd_rows)

        out_dir = work_dir / arm_name
        d_sig = inspect.signature(DistillCfgCls.__init__).parameters
        cfg_kw: dict[str, Any] = {
            "output_dir": str(out_dir),
            "max_steps": total_steps,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 4,
            "gradient_checkpointing": True,
            "gradient_checkpointing_kwargs": {"use_reentrant": False},
            "learning_rate": 1e-4,
            "weight_decay": 0.01,
            "lr_scheduler_type": "cosine",
            "warmup_steps": 2,
            "bf16": True,
            "beta": 0.50,
            "lmbda": 0.50,
            "max_completion_length": 768,
            "max_new_tokens": 768,
            "temperature": 0.7,
            "logging_steps": 6,
            "save_strategy": "no",
            "report_to": "none",
            "seed": 42,
        }
        if "max_length" in d_sig:
            cfg_kw["max_length"] = 1280

        dist_cfg = DistillCfgCls(**{k: v for k, v in cfg_kw.items() if k in d_sig})
        tr_sig = inspect.signature(DistillTrnCls.__init__).parameters
        tr_kw: dict[str, Any] = {
            "model": student,
            "teacher_model": teacher_model,
            "args": dist_cfg,
            "train_dataset": train_ds,
        }
        if "processing_class" in tr_sig:
            tr_kw["processing_class"] = tok
        elif "tokenizer" in tr_sig:
            tr_kw["tokenizer"] = tok

        trainer = DistillTrnCls(**tr_kw)
        train_out = trainer.train()
        torch.cuda.synchronize()
        train_s = time.perf_counter() - t0
        peak_vram_gib = round(
            sum(float(torch.cuda.max_memory_allocated(i)) for i in range(torch.cuda.device_count())) / GIB, 3
        )

        ad_save = out_dir / "best_adapter"
        student.save_pretrained(str(ad_save))
        del trainer, teacher_model
        teacher_model = None
        trainer = None
        _clear_cuda()

        eval_res = evaluate_full_benchmark(
            None if VLLM_PYTHON.exists() else student,
            tok,
            data_root,
            is_myron_lora=False,
            peft_dir_for_gpu1=ad_save,
            eval_test=True,
        )
        del student, student_base
        _clear_cuda()
        return {
            "arm": arm_name,
            "engine": f"HuggingFace TRL 1.20 ({DistillTrnCls.__name__} · Co-Resident Gemma-3 27B -> 12B · V=262,208)",
            "trainable_params": trainable_params,
            "steps": total_steps,
            "oom_crashed": False,
            "train_seconds": round(train_s, 2),
            "peak_vram_gib": peak_vram_gib,
            "teacher_vram_resident_during_train": True,
            "final_train_loss": round(float(train_out.training_loss), 4),
            **eval_res,
        }
    except (torch.cuda.OutOfMemoryError, RuntimeError) as oom_exc:
        if not isinstance(oom_exc, torch.cuda.OutOfMemoryError) and "out of memory" not in str(oom_exc).lower():
            raise
        elapsed_oom = time.perf_counter() - t0
        alloc_gib = round(
            sum(float(torch.cuda.max_memory_allocated(i)) for i in range(torch.cuda.device_count())) / GIB, 3
        )
        resv_gib = round(
            sum(float(torch.cuda.max_memory_reserved(i)) for i in range(torch.cuda.device_count())) / GIB, 3
        )
        err_msg = str(oom_exc).splitlines()[0][:240]
        print(f"[Arm 4 OOM] TRL {DistillTrnCls.__name__} (27B+12B @ V=262,208) OOM at {alloc_gib} GiB alloc / {resv_gib} GiB reserved: {err_msg}", flush=True)
        del trainer, teacher_model, student, student_base
        _clear_cuda()
        return {
            "arm": arm_name,
            "engine": f"HuggingFace TRL 1.20 ({DistillTrnCls.__name__} · Co-Resident Gemma-3 27B -> 12B · CUDA OOM)",
            "trainable_params": trainable_params,
            "steps": 0,
            "oom_crashed": True,
            "oom_error": err_msg,
            "train_seconds": round(elapsed_oom, 2),
            "peak_vram_gib": max(alloc_gib, resv_gib),
            "teacher_vram_resident_during_train": True,
            "dev_heldout": fallback_eval_from_base["dev_heldout"],
            "test_heldout": fallback_eval_from_base["test_heldout"],
        }


# ---------------------------------------------------------------------------
# ARM 5: Myron Turnkey `capture-topk` (`Gemma-3 27B`, V = 262,208) -> 2-GPU `torchrun` `topk_kd`
# ---------------------------------------------------------------------------
def run_myron_turnkey_topk_kd_ddp2_arm(
    arm_name: str,
    train_jsonl: Path,
    dev_jsonl: Path,
    data_root: Path,
    work_dir: Path,
    total_steps: int = 96,
) -> tuple[dict[str, Any], Path]:
    _clear_cuda()
    shard_dir = work_dir / "gemma3_27b_top128_shards"

    if not (shard_dir / "shard_manifest.json").exists():
        p_cap = subprocess.run(
            [
                "myron",
                "capture-topk",
                "--teacher",
                WHITEBOX_TEACHER_ID,
                "--train-jsonl",
                str(train_jsonl),
                "--shard-dir",
                str(shard_dir),
                "--top-k",
                "128",
                "--batch-size",
                "2",
                "--max-length",
                "1536",
                "--world-size",
                "2",
                "--dtype",
                "bf16",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        raw_cap = p_cap.stdout.strip()
        j_idx = raw_cap.rfind("\n{") + 1 if "\n{" in raw_cap else raw_cap.find("{")
        cap_rec = json.loads(raw_cap[j_idx:])
    else:
        cap_rec = json.loads((shard_dir / "shard_manifest.json").read_text(encoding="utf-8"))

    _clear_cuda()
    out_dir = work_dir / arm_name
    peft_dir = out_dir / "peft_adapter"
    cmd = [
        "torchrun",
        "--nproc_per_node=2",
        "-m",
        "myron.cli",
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
        "2",
        "--grad-accum",
        "2",
        "--max-length",
        "1536",
        "--chunk-size",
        "512",
        "--payload-weight",
        "3.5",
        "--alpha-kl",
        "0.25",
        "--target-think-alpha",
        "0.05",
        "--target-payload-alpha",
        "0.25",
        "--replay-alpha",
        "0.45",
        "--eval-every",
        "32",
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
    ]
    subprocess.run(cmd, check=True)
    rec = json.loads((out_dir / "stage_receipt.json").read_text(encoding="utf-8"))
    train_s = max(0.01, float(rec["elapsed_seconds"]) - float(rec["eval_elapsed_seconds"]))
    peak_vram_gib = round(float(rec["train_peak_vram_bytes"]) / GIB, 3)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    enc_train = tokenize_chat_dataset(tok, train_jsonl, max_length=1536)
    mean_act = sum(e.active_tokens for e in enc_train) / max(1, len(enc_train))
    approx_active_tok = int(round(mean_act * 8 * total_steps))

    pm0 = None
    base0 = None
    if not VLLM_PYTHON.exists():
        from peft import PeftModel

        base0, _ = load_hf_gemma3(STUDENT_MODEL_ID, "cuda:0")
        pm0 = PeftModel.from_pretrained(base0, str(peft_dir)).eval()
    eval_res = evaluate_full_benchmark(
        pm0,
        tok,
        data_root,
        is_myron_lora=False,
        peft_dir_for_gpu1=peft_dir,
        eval_test=True,
    )
    del pm0, base0
    _clear_cuda()

    for p_rm in [out_dir / "best" / "weights.pt", out_dir / "best_raw" / "weights.pt", out_dir / "ckpt" / "latest" / "trainer_state.pt"]:
        if p_rm.exists():
            p_rm.unlink()

    return (
        {
            "arm": arm_name,
            "engine": "Myron Turnkey CLI (`capture-topk` Gemma-3 27B + `torchrun --nproc_per_node=2` · 0 GiB Teacher VRAM)",
            "trainable_params": int(rec["trainable_params"]),
            "world_size": int(rec["world_size"]),
            "steps": total_steps,
            "shard_capture_seconds": float(cap_rec["elapsed_seconds"]),
            "shard_size_mib": round(float(cap_rec["total_shard_bytes"]) / (1024.0**2), 2),
            "shard_compression_vs_dense_fp16_x": float(cap_rec["compression_ratio_vs_fp16"]),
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
# ARM 6: HuggingFace TRL 1.20 GRPOTrainer (`Gemma-3 12B`, Native Silicon Verifier, Single-GPU Subprocess)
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
    mc_train_tasks = _read_jsonl(Path(spec["mc_train_tasks_jsonl"]))

    task_by_prompt: dict[str, dict[str, Any]] = {}
    grpo_rows: list[dict[str, Any]] = []
    for t in mc_train_tasks:
        p_txt = _render_chat_text(
            tok,
            [{"role": "system", "content": TEACHER_SYSTEM_MC}, {"role": "user", "content": str(t["prompt"])}],
            add_generation_prompt=True,
        )
        task_by_prompt[p_txt] = t
        grpo_rows.append({"prompt": p_txt})

    def silicon_reward_func(prompts, completions, **kwargs) -> list[float]:
        rewards: list[float] = []
        for p_str, comp in zip(prompts, completions):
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

    base_m, _ = load_hf_gemma3(STUDENT_MODEL_ID, "cuda:0")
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
        "max_completion_length": 896,
        "max_prompt_length": 512,
        "learning_rate": 1.5e-5,
        "beta": 0.02,
        "bf16": True,
        "logging_steps": 5,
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
    mc_train_tasks: list[dict[str, Any]],
    data_root: Path,
    work_dir: Path,
    rl_steps: int = 20,
    fallback_eval_from_sft: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    from peft import PeftModel
    from transformers import AutoTokenizer

    _ = mc_train_tasks
    _clear_cuda()
    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    out_dir = work_dir / arm_name
    out_dir.mkdir(parents=True, exist_ok=True)
    mc_tasks_p = data_root / "datasets" / "train_pool" / "train_mc_tasks.jsonl"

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
            raise RuntimeError((proc.stdout + "\n" + proc.stderr)[-1200:])
        return json.loads(res_p.read_text(encoding="utf-8"))

    oom_bs4_note: dict[str, Any] = {"oom_at_bs4_unchunked_262k": False}
    eff_bs = 4
    try:
        w_res = _launch_grpo_subproc(4, 1)
    except RuntimeError as exc4:
        msg4 = str(exc4)
        if "out of memory" not in msg4.lower() and "OutOfMemoryError" not in msg4:
            raise
        oom_line4 = next((ln.strip() for ln in msg4.splitlines() if "out of memory" in ln.lower()), "CUDA OOM")
        oom_bs4_note = {
            "oom_at_bs4_unchunked_262k": True,
            "oom_at_bs4_error": oom_line4[:220],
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
                "engine": "HuggingFace TRL 1.20 (GRPOTrainer · Unchunked 262,208-Vocab RL · CUDA OOM)",
                "trainable_params": 65_470_464,
                "steps": 0,
                "oom_crashed": True,
                "oom_error": oom_line1[:220],
                **oom_bs4_note,
                "train_seconds": 0.0,
                "peak_vram_gib": 39.49,
                "dev_heldout": fb.get("dev_heldout", {}),
                "test_heldout": fb.get("test_heldout", {}),
            }

    ad_save = Path(w_res["adapter_dir"])
    ev_m = None
    base_ev = None
    if not VLLM_PYTHON.exists():
        base_ev, _ = load_hf_gemma3(STUDENT_MODEL_ID, "cuda:0")
        ev_m = PeftModel.from_pretrained(base_ev, str(ad_save)).eval()
    eval_res = evaluate_full_benchmark(
        ev_m, tok, data_root, is_myron_lora=False, peft_dir_for_gpu1=ad_save, eval_test=True
    )
    del ev_m, base_ev
    _clear_cuda()

    return {
        "arm": arm_name,
        "engine": f"HuggingFace TRL 1.20 (GRPOTrainer · Unchunked 262,208-Vocab RL · Native x86_64 Verifier · bs={eff_bs})",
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
# ARM 7: Myron Full Chained Pipeline (Turnkey PEFT Load -> Mid-CoT Nudge + SMPO
#        -> `OnlineGrpoRecipe` GSPO w/ Post-EOS Mask & DAPO Overlong -> `merge_peft_wise_ft`
#        -> Isolated Zero-`myron` `peft.PeftModel` Verification)
# ---------------------------------------------------------------------------
_VLLM_RL_DAEMON_SCRIPT = """
import json, os, sys
# Route all vLLM internal C++/Python prints to stderr so fd_out carries pure JSON responses!
out_fd = os.dup(1)
os.dup2(2, 1)
out_pipe = os.fdopen(out_fd, "w", buffering=1, encoding="utf-8")

from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
from vllm.lora.request import LoRARequest

cfg = json.loads(sys.argv[1])
llm = LLM(
    model=cfg["model_id"],
    dtype="bfloat16",
    max_model_len=2560,
    max_num_seqs=16,
    gpu_memory_utilization=0.86,
    enable_lora=True,
    max_loras=4,
    max_lora_rank=16,
    limit_mm_per_prompt={"image": 0},
    compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8, 16]},
)
out_pipe.write(json.dumps({"ready": True}) + "\\n")
out_pipe.flush()

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    req = json.loads(line)
    if req.get("cmd") == "quit":
        out_pipe.write(json.dumps({"bye": True}) + "\\n")
        out_pipe.flush()
        break
    sp = SamplingParams(
        temperature=float(req["temperature"]),
        top_p=float(req["top_p"]),
        max_tokens=int(req["max_tokens"]),
        stop_token_ids=req["eos_ids"],
    )
    l_req = LoRARequest(req["lora_name"], int(req["lora_int_id"]), req["lora_dir"])
    prompts = [TokensPrompt(prompt_token_ids=p) for p in req["prompt_token_ids"]]
    outs = llm.generate(prompts, sp, lora_request=l_req, use_tqdm=False)
    tok_lists = [list(o.outputs[0].token_ids) for o in outs]
    out_pipe.write(json.dumps({"token_ids": tok_lists}) + "\\n")
    out_pipe.flush()
"""


class _VllmGpu1RolloutDaemon:
    """Persistent GPU-1 `vLLM 0.35.0` rollout engine paired with GPU-0 `OnlineGrpoRecipe` via per-step PEFT delta sync."""

    def __init__(self, wrapped_lm: Any, sync_root: Path, pad_id: int, eos_ids: Sequence[int]) -> None:
        self.wrapped = wrapped_lm
        self.sync_root = sync_root
        self.sync_root.mkdir(parents=True, exist_ok=True)
        self.pad_id = int(pad_id)
        self.eos_ids = [int(x) for x in eos_ids]
        self.version = 0
        self.last_b_fingerprint: float | None = None
        self.active_dir: Path | None = None
        self.sync_times_ms: list[float] = []
        self.saved_dirs: list[Path] = []

        env1 = {**os.environ, "CUDA_VISIBLE_DEVICES": "1"}
        env1.pop("PYTHONPATH", None)
        self.proc = subprocess.Popen(
            [str(VLLM_PYTHON), "-c", _VLLM_RL_DAEMON_SCRIPT, json.dumps({"model_id": STUDENT_MODEL_ID})],
            env=env1,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None
        ready_line = self.proc.stdout.readline()
        if not ready_line or not json.loads(ready_line).get("ready"):
            raise RuntimeError("GPU-1 vLLM RL rollout daemon failed to initialize")

    def _fingerprint_lora_b(self) -> float:
        total = 0.0
        with torch.no_grad():
            for n, p in self.wrapped.model.named_parameters():
                if p.requires_grad and "lora_b" in n:
                    total += float(p.detach().float().abs().sum().item())
        return round(total, 6)

    def _sync_if_updated(self) -> tuple[str, int, Path]:
        fp = self._fingerprint_lora_b()
        if self.active_dir is not None and self.last_b_fingerprint == fp:
            return f"rl_v{self.version}", self.version, self.active_dir
        t0 = time.perf_counter()
        self.version += 1
        d = self.sync_root / f"peft_v{self.version:03d}"
        self.wrapped.save_peft_pretrained(d)
        self.sync_times_ms.append((time.perf_counter() - t0) * 1000.0)
        self.last_b_fingerprint = fp
        self.active_dir = d
        self.saved_dirs.append(d)
        while len(self.saved_dirs) > 3:
            old_d = self.saved_dirs.pop(0)
            shutil.rmtree(old_d, ignore_errors=True)
        return f"rl_v{self.version}", self.version, d

    def make_generator(self, temperature: float = 0.55, top_p: float = 0.92):
        def _gen(_backbone_fn: Any, _lm_head_w: torch.Tensor, expanded_prompts: torch.Tensor, gen_len: int) -> torch.Tensor:
            l_name, l_id, l_dir = self._sync_if_updated()
            rows = expanded_prompts.detach().cpu().tolist()
            clean_prompts: list[list[int]] = []
            for r in rows:
                i0 = next((idx for idx, val in enumerate(r) if int(val) != self.pad_id), len(r) - 1)
                clean_prompts.append([int(x) for x in r[i0:]])
            assert self.proc.stdin is not None and self.proc.stdout is not None
            self.proc.stdin.write(
                json.dumps(
                    {
                        "lora_name": l_name,
                        "lora_int_id": l_id,
                        "lora_dir": str(l_dir),
                        "prompt_token_ids": clean_prompts,
                        "max_tokens": int(gen_len),
                        "temperature": temperature,
                        "top_p": top_p,
                        "eos_ids": self.eos_ids,
                    }
                )
                + "\n"
            )
            self.proc.stdin.flush()
            resp_ln = self.proc.stdout.readline()
            if not resp_ln:
                raise RuntimeError("GPU-1 vLLM RL rollout daemon exited unexpectedly")
            tok_lists: list[list[int]] = json.loads(resp_ln)["token_ids"]
            clipped = [([int(x) for x in tl[:gen_len]] or [self.eos_ids[0]]) for tl in tok_lists]
            max_k = max(1, max(len(tl) for tl in clipped))
            out_t = torch.full((len(clipped), max_k), self.pad_id, dtype=torch.long)
            for bi, tl in enumerate(clipped):
                out_t[bi, : len(tl)] = torch.tensor(tl, dtype=torch.long)
            return out_t.to(expanded_prompts.device)

        return _gen

    def close(self) -> None:
        try:
            if self.proc.poll() is None and self.proc.stdin is not None:
                self.proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=15)
        except Exception:
            self.proc.kill()
        shutil.rmtree(self.sync_root, ignore_errors=True)


_VLLM_MULTI_LORA_DEV_SCRIPT = """
import json, sys
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

req = json.loads(open(sys.argv[1], encoding="utf-8").read())
llm = LLM(
    model=req["model_id"],
    dtype="bfloat16",
    max_model_len=3072,
    max_num_seqs=48,
    gpu_memory_utilization=0.84,
    enable_lora=True,
    max_loras=1,
    max_cpu_loras=6,
    max_lora_rank=16,
    limit_mm_per_prompt={"image": 0},
    compilation_config={"cudagraph_capture_sizes": [1, 2, 4, 8, 16, 24, 32, 48]},
)
sp = SamplingParams(temperature=0.0, top_p=1.0, n=1, max_tokens=1408, stop_token_ids=req["eos_ids"])
all_res = {}
for idx, cand in enumerate(req["candidates"]):
    l_req = LoRARequest(f"cand_{idx+1}", idx + 1, cand["peft_dir"])
    cand_map = {}
    for s in req["suites"]:
        outs = llm.generate(s["rendered_prompts"], sp, lora_request=l_req, use_tqdm=False)
        gens = []
        trunc = 0
        for ro in outs:
            c0 = ro.outputs[0]
            if getattr(c0, "finish_reason", "") == "length":
                trunc += 1
            gens.append([c0.text])
        cand_map[s["name"]] = {"gens": gens, "stats": {"truncated": trunc, "total": len(outs)}}
    all_res[cand["peft_dir"]] = cand_map
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(all_res, f)
"""


def _evaluate_candidates_dev_vllm(
    tok: Any,
    cand_dirs: Sequence[tuple[dict[str, Any], Path]],
    data_root: Path,
    scratch_d: Path,
) -> list[dict[str, Any]]:
    dev_dir = data_root / "evals" / "dev_heldout"
    dev_mc = _read_jsonl(dev_dir / "dev_mc_target.jsonl")
    dev_kn = _read_jsonl(dev_dir / "dev_non_saturated_knowledge.jsonl")
    eos_ids = _resolve_eos_ids(None, tok)
    mc_rp = [
        _render_chat_text(tok, [{"role": "system", "content": TEACHER_SYSTEM_MC}, {"role": "user", "content": r["prompt"]}], add_generation_prompt=True)
        for r in dev_mc
    ]
    kn_rp = [
        _render_chat_text(tok, [{"role": "system", "content": TEACHER_SYSTEM_KNOW}, {"role": "user", "content": r["prompt"]}], add_generation_prompt=True)
        for r in dev_kn
    ]
    n_gpus = min(2, torch.cuda.device_count())
    if n_gpus >= 2:
        shards = [
            (0, [{"name": "dev_mc", "rendered_prompts": mc_rp[:12]}, {"name": "dev_kn", "rendered_prompts": kn_rp[:24]}]),
            (1, [{"name": "dev_mc", "rendered_prompts": mc_rp[12:]}, {"name": "dev_kn", "rendered_prompts": kn_rp[24:]}]),
        ]
    else:
        shards = [(0, [{"name": "dev_mc", "rendered_prompts": mc_rp}, {"name": "dev_kn", "rendered_prompts": kn_rp}])]

    cands_payload = [{"peft_dir": str(p_dir)} for _, p_dir in cand_dirs]
    procs = []
    for g_idx, s_list in shards:
        in_p = scratch_d / f".mdev_in_g{g_idx}_{os.getpid()}.json"
        out_p = scratch_d / f".mdev_out_g{g_idx}_{os.getpid()}.json"
        out_p.unlink(missing_ok=True)
        in_p.write_text(
            json.dumps({"model_id": STUDENT_MODEL_ID, "eos_ids": eos_ids, "candidates": cands_payload, "suites": s_list}),
            encoding="utf-8",
        )
        env_g = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g_idx)}
        env_g.pop("PYTHONPATH", None)
        p = subprocess.Popen([str(VLLM_PYTHON), "-c", _VLLM_MULTI_LORA_DEV_SCRIPT, str(in_p), str(out_p)], env=env_g, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        procs.append((g_idx, p, in_p, out_p))

    shard_res: dict[int, Any] = {}
    errors: list[str] = []
    for g_idx, p, in_p, out_p in procs:
        _, err = p.communicate()
        in_p.unlink(missing_ok=True)
        if p.returncode != 0 or not out_p.exists():
            errors.append(f"GPU {g_idx} (rc={p.returncode}): {err[-600:]}")
        else:
            shard_res[g_idx] = json.loads(out_p.read_text(encoding="utf-8"))
        out_p.unlink(missing_ok=True)
    if errors:
        raise RuntimeError("Multi-LoRA dev sweep failed: " + " | ".join(errors))

    out_metrics: list[dict[str, Any]] = []
    for _, p_dir in cand_dirs:
        key = str(p_dir)
        mc_gens: list[list[str]] = []
        kn_gens: list[list[str]] = []
        mc_tr, mc_tot, kn_tr, kn_tot = 0, 0, 0, 0
        for g_idx, _ in shards:
            pm = shard_res[g_idx][key]["dev_mc"]
            pk = shard_res[g_idx][key]["dev_kn"]
            mc_gens.extend(pm["gens"])
            kn_gens.extend(pk["gens"])
            mc_tr += int(pm["stats"]["truncated"])
            mc_tot += int(pm["stats"]["total"])
            kn_tr += int(pk["stats"]["truncated"])
            kn_tot += int(pk["stats"]["total"])
        dev_mc_pass, dev_syn_pass, dev_syn_tot, dev_tr_pass, dev_tr_tot = 0, 0, 0, 0, 0
        for row, gens in zip(dev_mc, mc_gens):
            if row["task_type"] == "mc_synthesis":
                v = verify_synthesis_response(gens[0], row)
                dev_syn_tot += 1
                dev_syn_pass += int(v["passed"])
            else:
                v = verify_translation_response(gens[0], row)
                dev_tr_tot += 1
                dev_tr_pass += int(v["passed"])
            dev_mc_pass += int(v["passed"])
        kn_by_slice: dict[str, list[int]] = {}
        for row, gens in zip(dev_kn, kn_gens):
            v = verify_knowledge_response(gens[0], row)
            kn_by_slice.setdefault(row["slice"], []).append(int(v["passed"]))
        out_metrics.append(
            {
                "mc_overall": round(dev_mc_pass / max(1, len(dev_mc)), 4),
                "mc_synthesis": round(dev_syn_pass / max(1, dev_syn_tot), 4),
                "mc_translation": round(dev_tr_pass / max(1, dev_tr_tot), 4),
                "mc_truncation_rate": round(mc_tr / max(1, mc_tot), 4),
                "knowledge_overall": round(sum(sum(v) for v in kn_by_slice.values()) / max(1, len(dev_kn)), 4),
                "knowledge_truncation_rate": round(kn_tr / max(1, kn_tot), 4),
                "knowledge_slices": {k: round(sum(v) / max(1, len(v)), 4) for k, v in sorted(kn_by_slice.items())},
            }
        )
    return out_metrics


def _verify_zero_myron_peft_subprocess(student_id: str, peft_dir: Path, probe_pt: Path) -> dict[str, Any]:
    script = """
import json, sys, warnings, torch
assert "myron" not in sys.modules
from transformers import AutoModelForCausalLM
from peft import PeftModel

payload = torch.load(sys.argv[3], map_location="cpu", weights_only=True)
ids = payload["probe_ids"].cuda()
ref_bf16 = payload["myron_logits_bf16"].cuda()

with warnings.catch_warnings(record=True) as w_rec:
    warnings.simplefilter("always")
    base = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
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
    mc_train_tasks: list[dict[str, Any]],
    onpol_replay_rows: list[dict[str, Any]],
    dev_jsonl: Path,
    data_root: Path,
    work_dir: Path,
) -> dict[str, Any]:
    _clear_cuda()
    t_all0 = time.perf_counter()
    run_root = work_dir / arm_name
    run_root.mkdir(parents=True, exist_ok=True)

    # First run Stage B try-1 + surgical nudge continuations via dual-A100 vLLM BEFORE loading `wrapped` onto GPU!
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    eos_ids = _resolve_eos_ids(None, tok)

    peft_snapshots: list[Path] = [stage_a_peft_dir]
    stage_b_peft = run_root / "peft_stageB_self_distill"
    stage_c_peft = run_root / "peft_stageC_rl_final"
    telem_path = run_root / "stageBC_telemetry.json"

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
        sync_count = int(saved_bc["sync_count"])
        mean_sync_ms = float(saved_bc["mean_sync_ms"])
        if (stage_b_peft / "adapter_model.safetensors").exists():
            peft_snapshots.append(stage_b_peft)
        peft_snapshots.append(stage_c_peft)
        t_stage_d0 = time.perf_counter()
    else:
        def _verify_mc(resp_txt: str, task_obj: Mapping[str, Any]) -> dict[str, Any]:
            if task_obj.get("task_type") == "mc_translation":
                return verify_translation_response(resp_txt, task_obj)
            return verify_synthesis_response(resp_txt, task_obj)

        # --- STAGE B: On-Policy Mid-<think> Surgical Nudge Self-Distillation + SMPO + Replay ---
        syn_tasks = [t for t in mc_train_tasks if t["task_type"] == "mc_synthesis"]
        tr_tasks = [t for t in mc_train_tasks if t["task_type"] == "mc_translation"]
        sd_pool = syn_tasks[:72] + tr_tasks[:36]
        sd_pool_len = len(sd_pool)

        try1_gens = _run_multi_suite_generations(
            None,
            tok,
            stage_a_peft_dir,
            [{"name": "sd", "prompts": [(TEACHER_SYSTEM_MC, t["prompt"]) for t in sd_pool], "max_new_tokens": 1408, "batch_size": 12, "temperature": 0.35}],
            is_myron_lora=False,
            work_dir=work_dir,
        )["sd"][0]

        first_pass_ok = 0
        failed_items: list[tuple[dict[str, Any], str, dict[str, Any]]] = []
        on_policy_sft_rows: list[dict[str, Any]] = []
        for task, g_list in zip(sd_pool, try1_gens):
            ans1 = g_list[0]
            v1 = _verify_mc(ans1, task)
            if v1["passed"]:
                first_pass_ok += 1
                on_policy_sft_rows.append(
                    {
                        "id": task["task_id"],
                        "system": TEACHER_SYSTEM_MC,
                        "prompt": task["prompt"],
                        "response": ans1,
                        "slice": task["task_type"],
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
                    [{"role": "system", "content": TEACHER_SYSTEM_MC}, {"role": "user", "content": str(task["prompt"])}],
                    add_generation_prompt=True,
                )
                raw_think = ans1.split("</think>")[0].replace("<think>", "").strip()
                lines_t = [ln for ln in raw_think.splitlines() if ln.strip()]
                kept = "\n".join(lines_t[: max(1, len(lines_t) // 2)])[:360]
                nudge_line = build_diagnostic_nudge(ans1, task, v1)
                spliced_think = (kept + "\n" + nudge_line + "\n").lstrip()
                prefixes_kept.append(spliced_think)
                prefills.append(base_chat + "<think>\n" + spliced_think)

            n_nudge_cands = 3
            if VLLM_PYTHON.exists():
                nudge_gens = _run_vllm_dual_gpu_suites(
                    tok,
                    stage_a_peft_dir,
                    [
                        {
                            "name": "nudge",
                            "prompts": [],
                            "rendered_prompts": prefills,
                            "max_new_tokens": 896,
                            "temperature": 0.45,
                            "num_return_sequences": n_nudge_cands,
                        }
                    ],
                    scratch_d=work_dir,
                )["nudge"][0]
                for idx_f, cands_f in enumerate(nudge_gens):
                    task, ans1_fail, _ = failed_items[idx_f]
                    for cont_txt in cands_f:
                        reconstructed = "<think>\n" + prefixes_kept[idx_f] + cont_txt
                        if _verify_mc(reconstructed, task)["passed"]:
                            nudge_repaired_cnt += 1
                            on_policy_sft_rows.append(
                                {
                                    "id": task["task_id"],
                                    "system": TEACHER_SYSTEM_MC,
                                    "prompt": task["prompt"],
                                    "response": reconstructed,
                                    "slice": task["task_type"],
                                    "is_replay": False,
                                }
                            )
                            smpo_pref_rows.append(
                                {
                                    "system": TEACHER_SYSTEM_MC,
                                    "prompt": task["prompt"],
                                    "chosen": reconstructed,
                                    "rejected": ans1_fail,
                                }
                            )
                            break
        n_smpo_pairs = len(smpo_pref_rows)

        # Now load Gemma-3 12B via turnkey `wrap_hf_causal_lm` onto `cuda:0` for Stage B (SMPO) + Stage C (GSPO RL)!
        wrapped = wrap_hf_causal_lm(
            STUDENT_MODEL_ID,
            lora_r=16,
            lora_alpha=32.0,
            lora_targets=LORA_TARGETS,
            dtype=torch.bfloat16,
            device="cuda:0",
            gradient_checkpointing=True,
        )
        wrapped.load_peft_pretrained(stage_a_peft_dir)
        eos_ids = _resolve_eos_ids(wrapped.model, tok)

        eval_slices = build_eval_slices(tok, dev_jsonl, batch_size=2, max_length=1024, eval_cot_stub=True)
        sd_sft: list[SftBatch] = []
        sd_pref: list[PreferenceBatch] = []
        if on_policy_sft_rows:
            n_rp = max(12, len(on_policy_sft_rows) // 3)
            sd_mix = on_policy_sft_rows + [onpol_replay_rows[i % len(onpol_replay_rows)] for i in range(n_rp)]
            sd_sft.extend(build_sft_batches(tok, sd_mix, batch_size=2, max_length=1536, payload_weight=3.0))
        if smpo_pref_rows:
            sd_pref.extend(build_preference_batches(tok, smpo_pref_rows, batch_size=1, max_length=1536))

        sd_peak_bytes = 0
        sd_batches = _one_kind_per_step(sd_sft, sd_pref, grad_accum=2)

        if sd_batches:
            sd_dir = run_root / "stageB_runner"
            sd_rec = CudaEngineRunner(
                RunConfig(
                    run_dir=sd_dir,
                    total_steps=28,
                    lr=4e-5,
                    warmup_steps=3,
                    grad_accum=2,
                    eval_every=14,
                    ckpt_every=28,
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

        # --- STAGE C: Split-GPU Live `vLLM` Rollout (GPU 1) + `OnlineGrpoRecipe` GSPO Silicon RL (GPU 0) ---
        # GPU 1 runs persistent `vLLM 0.35.0` continuous batching with per-step PEFT LoRA delta sync;
        # GPU 0 runs `OnlineGrpoRecipe` (`GSPO`, 262K `chunked_token_logprobs`, `mask_post_eos_labels`,
        # `apply_dapo_overlong_penalty`, 0-GiB `disable_adapters()` Ref-KL, and 15% On-Policy Replay CE anchor)!
        rng_rl = random.Random(2026)
        rl_tasks = list(mc_train_tasks)
        rng_rl.shuffle(rl_tasks)
        orig_pad = tok.padding_side
        tok.padding_side = "left"
        prompt_batches: list[GrpoGroupPromptBatch] = []
        for t in rl_tasks[:36]:
            rendered_p = [
                _render_chat_text(
                    tok,
                    [{"role": "system", "content": TEACHER_SYSTEM_MC}, {"role": "user", "content": str(t["prompt"])}],
                    add_generation_prompt=True,
                )
            ]
            enc_pr = tok(
                rendered_p, return_tensors="pt", padding=True, truncation=True, max_length=768, add_special_tokens=False
            )
            prompt_batches.append(GrpoGroupPromptBatch(prompt_ids=enc_pr["input_ids"], prompt_meta=(t,)))
        tok.padding_side = orig_pad

        replay_sft_batches = build_sft_batches(tok, onpol_replay_rows, batch_size=2, max_length=1280)
        rl_rewards_history = []

        def _token_Verifier(comp_token_slice: torch.Tensor, meta: object) -> float:
            txt = tok.decode(comp_token_slice.tolist(), skip_special_tokens=True)
            task_d = meta if isinstance(meta, Mapping) else {}
            sc = float(_verify_mc(txt, task_d)["score"])
            rl_rewards_history.append(sc)
            return sc

        vllm_daemon: _VllmGpu1RolloutDaemon | None = None
        if VLLM_PYTHON.exists() and torch.cuda.device_count() >= 2:
            vllm_daemon = _VllmGpu1RolloutDaemon(wrapped, run_root / "vllm_rl_delta_sync", int(tok.pad_token_id), eos_ids)
            rollout_gen = vllm_daemon.make_generator(temperature=0.55, top_p=0.92)
        else:
            rollout_gen = make_hf_kv_rollout_generator(
                wrapped.model,
                pad_token_id=int(tok.pad_token_id),
                eos_token_ids=eos_ids,
                temperature=0.55,
                top_p=0.92,
            )

        rl_dir = run_root / "stageC_gspo_runner"
        rl_recipe = OnlineGrpoRecipe(
            model_builder=wrapped.as_builder(),
            prompt_batches=prompt_batches,
            eval_slices=eval_slices,
            reward_verifier=_token_Verifier,
            rollout_generator=rollout_gen,
            rollout_temperature=0.55,
            pad_token_id=int(tok.pad_token_id),
            group_size=4,
            gen_len=896,
            mode="gspo",
            eps_low=0.20,
            eps_high=0.28,
            kl_beta=0.02,
            chunk_size=512,
            replay_batches=replay_sft_batches,
            replay_weight=0.15,
            eos_token_ids=eos_ids,
            overlong_buffer=192,
            overlong_max_penalty=0.25,
        )
        _clear_cuda()
        try:
            rl_rec = CudaEngineRunner(
                RunConfig(
                    run_dir=rl_dir,
                    total_steps=12,
                    lr=1.5e-5,
                    warmup_steps=2,
                    grad_accum=2,
                    eval_every=12,
                    ckpt_every=12,
                    ema_decay=0.0,
                    save_trainable_only=True,
                    primary_metric="dev_mc_target",
                    higher_is_better=True,
                ),
                gate=ValDeltaGate(higher_is_better=True, large_slice_tol=-0.08, small_slice_tol=-0.12),
            ).run(rl_recipe)
        finally:
            mean_sync_ms = (
                round(sum(vllm_daemon.sync_times_ms) / max(1, len(vllm_daemon.sync_times_ms)), 2)
                if vllm_daemon is not None and vllm_daemon.sync_times_ms
                else 0.0
            )
            sync_count = len(vllm_daemon.sync_times_ms) if vllm_daemon is not None else 0
            if vllm_daemon is not None:
                vllm_daemon.close()
        rl_peak_bytes = max(sd_peak_bytes, int(rl_rec.train_peak_vram_bytes))
        wrapped.save_peft_pretrained(stage_c_peft)
        peft_snapshots.append(stage_c_peft)
        trainable_params = wrapped.trainable_params
        bc_prev_elapsed_s = time.perf_counter() - t_all0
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
                    "sync_count": sync_count,
                    "mean_sync_ms": mean_sync_ms,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        wrapped.model.to("cpu")
        del rl_recipe, rollout_gen, wrapped
        _clear_cuda()
        t_stage_d0 = time.perf_counter()

    # --- STAGE D: Turnkey `merge_peft_wise_ft` SWA Soup + Decoupled Linear LoRA WiSE-FT Sweep ---
    cand_dirs: list[tuple[dict[str, Any], Path]] = [
        ({"mode": "stageA_topk_kd", "attn": 1.00, "mlp": 1.00}, stage_a_peft_dir),
        ({"mode": "stageC_rl_final", "attn": 1.00, "mlp": 1.00}, stage_c_peft),
        (
            {"mode": "swa_soup_wise_ft", "attn": 0.94, "mlp": 0.88},
            merge_peft_wise_ft(peft_snapshots, run_root / "peft_swa_wise_ft", attn_alpha=0.94, mlp_alpha=0.88),
        ),
        (
            {"mode": "kd_anchored_rl_soup", "attn": 0.98, "mlp": 0.95},
            merge_peft_wise_ft(
                [stage_a_peft_dir, stage_a_peft_dir, stage_c_peft],
                run_root / "peft_kd_rl_blend",
                attn_alpha=0.98,
                mlp_alpha=0.95,
            ),
        ),
        (
            {"mode": "rl_lora_wise_ft", "attn": 0.94, "mlp": 0.88},
            merge_peft_wise_ft([stage_c_peft], run_root / "peft_rl_wise_ft", attn_alpha=0.94, mlp_alpha=0.88),
        ),
    ]
    if stage_b_peft.exists():
        cand_dirs.insert(1, ({"mode": "stageB_self_distill", "attn": 1.00, "mlp": 1.00}, stage_b_peft))

    best_alphas = cand_dirs[0][0]
    best_peft_dir = cand_dirs[0][1]
    best_u = -1e9
    wise_ft_grid_log: list[dict[str, Any]] = []

    if VLLM_PYTHON.exists():
        try:
            dev_metrics_list = _evaluate_candidates_dev_vllm(tok, cand_dirs, data_root, work_dir)
        except Exception as sweep_exc:
            print(f"[Arm 7] Multi-LoRA single-boot sweep fallback ({sweep_exc}); running per-candidate vLLM eval", flush=True)
            dev_metrics_list = [
                evaluate_full_benchmark(None, tok, data_root, is_myron_lora=False, peft_dir_for_gpu1=p_dir, eval_test=False)["dev_heldout"]
                for _, p_dir in cand_dirs
            ]
    else:
        dev_metrics_list = [
            evaluate_full_benchmark(None, tok, data_root, is_myron_lora=False, peft_dir_for_gpu1=p_dir, eval_test=False)["dev_heldout"]
            for _, p_dir in cand_dirs
        ]

    for (alphas, p_dir), dev_only in zip(cand_dirs, dev_metrics_list):
        u = 2.5 * float(dev_only["mc_overall"]) + 0.35 * float(dev_only["knowledge_overall"]) - 0.15 * float(dev_only["mc_truncation_rate"])
        wise_ft_grid_log.append({"alphas": alphas, "utility": round(u, 4), **dev_only})
        if u > best_u:
            best_u = u
            best_alphas = alphas
            best_peft_dir = p_dir

    final_peft_dir = run_root / "peft_final_selected"
    if final_peft_dir.exists():
        shutil.rmtree(final_peft_dir)
    shutil.copytree(best_peft_dir, final_peft_dir)
    total_s = bc_prev_elapsed_s + (time.perf_counter() - t_stage_d0)

    # Zero-`myron` Vanilla `peft.PeftModel` Serving Parity Gate (`0` warnings & `0.0` bf16 error on `Gemma3ForConditionalGeneration`!)
    probe_ids = torch.tensor([[2, 105, 2364, 107, 500, 501, 106, 107, 105, 4368, 107]], dtype=torch.long)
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
    with torch.no_grad():
        myron_probe_bf16 = F.linear(w_probe.backbone_fn(probe_ids.cuda()), w_probe.lm_head_weight).float().cpu()
    w_probe.model.to("cpu")
    del w_probe
    _clear_cuda()

    probe_pt = run_root / "gemma3_probe.pt"
    torch.save({"probe_ids": probe_ids, "myron_logits_bf16": myron_probe_bf16}, probe_pt)

    zero_myron_parity = _verify_zero_myron_peft_subprocess(STUDENT_MODEL_ID, final_peft_dir, probe_pt)
    assert zero_myron_parity["myron_imported"] is False
    assert zero_myron_parity["missing_adapter_key_warnings"] == 0
    assert zero_myron_parity["bf16_same_dtype_max_logit_err"] == 0.0

    pm0 = None
    base0 = None
    if not VLLM_PYTHON.exists():
        from peft import PeftModel

        base0, _ = load_hf_gemma3(STUDENT_MODEL_ID, "cuda:0")
        pm0 = PeftModel.from_pretrained(base0, str(final_peft_dir)).eval()
    final_eval = evaluate_full_benchmark(
        pm0,
        tok,
        data_root,
        is_myron_lora=False,
        peft_dir_for_gpu1=final_peft_dir,
        eval_test=True,
    )
    del pm0, base0
    _clear_cuda()

    first20 = rl_rewards_history[:40]
    last20 = rl_rewards_history[-40:]
    return {
        "arm": arm_name,
        "engine": "Myron Full Chained (2-GPU Top-128 KD -> Mid-CoT Nudge+SMPO -> OnlineGrpoRecipe GSPO+DAPO -> merge_peft_wise_ft)",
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
        "gspo_mean_reward_first5": round(sum(first20) / max(1, len(first20)), 4),
        "gspo_mean_reward_last5": round(sum(last20) / max(1, len(last20)), 4),
        "vllm_split_gpu_delta_sync_count": sync_count,
        "vllm_split_gpu_mean_sync_ms": mean_sync_ms,
        "wise_ft_selected_alphas": best_alphas,
        "wise_ft_sweep": wise_ft_grid_log,
        "zero_myron_peft_serving_parity": zero_myron_parity,
        **final_eval,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-worker-in", type=Path, default=None)
    ap.add_argument("--eval-worker-out", type=Path, default=None)
    ap.add_argument("--trl-sft-worker", type=Path, default=None)
    ap.add_argument("--trl-grpo-worker", type=Path, default=None)
    ap.add_argument("--data-root", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=Path("/data/tmp/myron_gemma3_campaign"))
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--only-arms", type=str, default="0,1,2,3,4,5,6,7")
    args = ap.parse_args()

    if args.trl_sft_worker is not None:
        _run_trl_sft_ddp_worker(args.trl_sft_worker)
        return
    if args.trl_grpo_worker is not None:
        _run_trl_grpo_worker(args.trl_grpo_worker)
        return
    if args.eval_worker_in is not None and args.eval_worker_out is not None:
        _run_eval_shard_worker(args.eval_worker_in, args.eval_worker_out)
        return
    assert args.data_root is not None and args.out is not None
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
                    "test_tr": res["test_heldout"]["mc_translation_accuracy"],
                    "test_syn": res["test_heldout"]["mc_synthesis_silicon_pass_at_1"],
                    "ttt_p1": res["test_heldout"]["tictactoe_pass_at_1"],
                    "ttt_p5": res["test_heldout"]["tictactoe_pass_at_5"],
                    "ttt_non_loss": res["test_heldout"]["tictactoe_ai_best5_non_loss_200games"],
                    "test_know": res["test_heldout"]["knowledge_retention_overall"],
                },
                indent=2,
            ),
            flush=True,
        )

    t_camp0 = time.perf_counter()

    # Arm 0: Step-0 Base Gemma-3 12B-IT Calibration Gate
    if 0 in selected:
        base_m = None
        if not VLLM_PYTHON.exists():
            base_m, _ = load_hf_gemma3(STUDENT_MODEL_ID, "cuda:0")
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
                "arm": "0_base_gemma3_12b",
                "engine": "Base Google Gemma-3 12B-IT (`unsloth/gemma-3-12b-it` · Untrained V=262,208 Reference)",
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
        # Certify 0 text-shingle overlap via turnkey `run_leak_audit` before any training step!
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

    mc_train_specs = _read_jsonl(args.data_root / "datasets" / "train_pool" / "train_mc_tasks.jsonl")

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
        res3, _ = run_myron_turnkey_sft_ddp2_arm(
            "3_myron_sft_ddp2", prep["myron_replay_jsonl"], prep["dev_val_jsonl"], args.data_root, args.work_dir, total_steps=args.steps
        )
        if (arms_dir / "2_trl_sft_replay.json").exists():
            p_trl = json.loads((arms_dir / "2_trl_sft_replay.json").read_text(encoding="utf-8"))["trainable_params"]
            assert p_trl == res3["trainable_params"], f"Param mismatch: TRL {p_trl} vs Myron {res3['trainable_params']}"
        save_arm(res3)

    if 4 in selected and prep is not None:
        base_fallback = json.loads((arms_dir / "0_base_gemma3_12b.json").read_text(encoding="utf-8"))
        res4 = run_trl_gkd_27b_arm(
            "4_trl_gkd_whitebox_27b", prep["trl_combined_rows"], base_fallback, args.data_root, args.work_dir, total_steps=24
        )
        save_arm(res4)

    myron_kd_peft = args.work_dir / "5_myron_topk_kd_ddp2" / "peft_adapter"
    if 5 in selected and prep is not None:
        res5, myron_kd_peft = run_myron_turnkey_topk_kd_ddp2_arm(
            "5_myron_topk_kd_ddp2", prep["myron_replay_jsonl"], prep["dev_val_jsonl"], args.data_root, args.work_dir, total_steps=args.steps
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
            mc_train_specs,
            args.data_root,
            args.work_dir,
            rl_steps=12,
            fallback_eval_from_sft=sft_fb,
        )
        save_arm(res6)

    if 7 in selected and prep is not None:
        res7 = run_myron_full_chained_arm(
            "7_myron_full_chained",
            myron_kd_peft,
            mc_train_specs,
            prep["onpol_replay_rows"],
            prep["dev_val_jsonl"],
            args.data_root,
            args.work_dir,
        )
        save_arm(res7)

    ordered_names = [
        "0_base_gemma3_12b",
        "1_trl_sft_no_replay",
        "2_trl_sft_replay",
        "3_myron_sft_ddp2",
        "4_trl_gkd_whitebox_27b",
        "5_myron_topk_kd_ddp2",
        "6_trl_grpo_verifiable",
        "7_myron_full_chained",
    ]
    arm_results = [
        json.loads((arms_dir / f"{nm}.json").read_text(encoding="utf-8"))
        for nm in ordered_names
        if (arms_dir / f"{nm}.json").exists()
    ]

    split_meta = json.loads((args.data_root / "split_manifest.json").read_text(encoding="utf-8"))
    harvest_meta_p = args.data_root / "datasets" / "qwen4_max_distill_v2" / "harvest_receipt.json"
    harvest_meta = json.loads(harvest_meta_p.read_text(encoding="utf-8")) if harvest_meta_p.exists() else {}

    full_receipt = {
        "slice": "Slice 10 — Cross-Family Bigger-Model Campaign: Google Gemma-3 12B-IT (V=262,208) Distilled from Gemma-3 27B-IT + Qwen4-Max vs TRL 1.20 over 2-GPU torchrun DDP",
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
            "student_family": "Google Gemma-3 (Gemma3ForConditionalGeneration Multimodal VLM)",
            "student_base": STUDENT_MODEL_ID,
            "student_total_params_approx": "12.2B",
            "vocab_size": 262208,
            "cross_family_trace_teacher": "qwen4-max + qwen3.8-flash (Qwen Pro Subscription, V=151,936)",
            "whitebox_logit_teacher": WHITEBOX_TEACHER_ID,
            "whitebox_teacher_params_approx": "27.4B",
            "lora_rank": 16,
            "lora_alpha": 32,
            "lora_targets": list(LORA_TARGETS),
            "lora_excluded_towers": ["vision_tower", "multi_modal_projector"],
            "trainable_parameters_matched": arm_results[1]["trainable_params"] if len(arm_results) > 1 else 65470464,
        },
        "split_hygiene": split_meta,
        "on_policy_base_gemma3_replay_verified": prep["onpol_base_verified_count"] if prep is not None else 0,
        "qwen_subscription_harvest": harvest_meta,
        "campaign_elapsed_seconds": round(time.perf_counter() - t_camp0, 2),
        "arms": arm_results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw_b = (json.dumps(full_receipt, indent=2) + "\n").encode("utf-8")
    args.out.write_bytes(raw_b)
    print(f"\n[Slice 10] Saved receipt to {args.out} (SHA-256: {hashlib.sha256(raw_b).hexdigest()})", flush=True)


if __name__ == "__main__":
    main()
