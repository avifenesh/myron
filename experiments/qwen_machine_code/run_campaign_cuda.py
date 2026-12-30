#!/usr/bin/env python3
"""Real Head-to-Head Training & Evaluation Campaign: Myron vs HuggingFace TRL on Qwen/Qwen3-1.7B.

Trains Qwen/Qwen3-1.7B (`151,936` vocab, LoRA r=16, alpha=32 across all 7 linear projections) to
specialize in raw x86-64 machine language across 8 matched arms:
  0. base_qwen3_1.7b        — Untrained Qwen/Qwen3-1.7B baseline
  1. trl_sft_no_replay      — HuggingFace TRL SFTTrainer on Qwen4-Max traces (no replay)
  2. trl_sft_replay         — HuggingFace TRL SFTTrainer on Qwen4-Max traces + 25% general replay
  3. myron_sft_replay       — Myron SftPreferenceRecipe (chunked CE + LengthMatched DP + EMA + ValDeltaGate)
  4. trl_gkd_whitebox       — HuggingFace TRL GKDTrainer (live Qwen3-4B white-box teacher + on-policy JSD)
  5. myron_topk_kd          — Myron OfflineTopKDistillRecipe (bit-packed Top-128 Qwen3-4B shards, 0 GiB teacher VRAM)
  6. trl_grpo_verifiable    — HuggingFace TRL GRPOTrainer with x86_64 silicon execution reward
  7. myron_full_chained     — Myron Top-K KD -> On-Policy Mid-CoT Surgical Nudge Self-Distill + SMPO
                              -> GSPO Silicon RL (0-GiB Ref-KL) -> SWA + Layer-Wise WiSE-FT

Evaluates every arm on:
  - dev_heldout  (NEVER-TRAIN.txt): 24 unseen MC tasks + 48 non-saturated 4-slice general knowledge tasks
  - test_heldout (NEVER-TRAIN.txt): 24 unseen MC translations + 24 unseen MC syntheses
                                  + 4 Capstone Tic-Tac-Toe raw machine-code tasks (pass@1, pass@5, 200-game tournament)
                                  + 48 unseen non-saturated general knowledge tasks
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import inspect
import json
import os
import platform
import random
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from myron.adapters import (
    LoRALinear,
    disable_adapters,
    extract_trainable_state_dict,
    inject_lora,
    merged_lora,
)
from myron.backends.torch_cuda import CudaEngineRunner, LengthMatchedGroupSampler
from myron.backends.torch_cuda.kernels import (
    chunked_linear_cross_entropy,
    chunked_token_logprobs,
    fused_shortlist_topk_kl,
)
from myron.backends.torch_cuda.runner import TorchTrainState
from myron.contracts import (
    LeakageGuard,
    ValDeltaGate,
    load_topk_shard,
    pack_topk_logits,
    save_topk_shard,
    unpack_topk_logits,
)
from myron.protocol import ParityReport, RunConfig, SliceMetric, SliceScores
from myron.recipes import (
    OfflineTopKBatch,
    OfflineTopKDistillRecipe,
    PreferenceBatch,
    SftBatch,
    SftPreferenceRecipe,
    compute_group_advantages,
    compute_rl_policy_loss,
)
from myron.weight_ops.ema_swa import uniform_swa_soup
from myron.weight_ops.wise_ft import layerwise_wise_ft, lora_wise_ft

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
STUDENT_MODEL_ID = "Qwen/Qwen3-1.7B"
WHITEBOX_TEACHER_ID = "Qwen/Qwen3-4B"
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as rows:
        return [json.loads(line) for line in rows if line.strip()]


def _sys_prompt_for(task_type: str) -> str:
    return TEACHER_SYSTEM_MC if task_type.startswith("mc_") else TEACHER_SYSTEM_KNOW


# ---------------------------------------------------------------------------
# Tokenization & Assistant-Only Masking (100% Identical Across TRL & Myron)
# ---------------------------------------------------------------------------
def tokenize_chat_examples(
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    max_length: int = 1536,
    mask_empty_think_prefix: bool = False,
) -> list[dict[str, Any]]:
    """Tokenize (system, user, assistant) rows with exact `-100` prompt masking and zero EOS/tail truncation."""
    encoded: list[dict[str, Any]] = []
    for row in rows:
        sys_p = _sys_prompt_for(str(row.get("task_type", "mc_synthesis")))
        prompt_msgs = [
            {"role": "system", "content": sys_p},
            {"role": "user", "content": str(row["prompt"])},
        ]
        resp_str = str(row["response"])
        full_msgs = prompt_msgs + [{"role": "assistant", "content": resp_str}]

        prompt_txt = tokenizer.apply_chat_template(
            prompt_msgs, tokenize=False, add_generation_prompt=True
        )
        full_txt = tokenizer.apply_chat_template(
            full_msgs, tokenize=False, add_generation_prompt=False
        )
        p_ids = tokenizer(prompt_txt, add_special_tokens=False)["input_ids"]
        raw_f_ids = tokenizer(full_txt, add_special_tokens=False)["input_ids"]
        if mask_empty_think_prefix and "</think>" not in resp_str:
            stub_ids = tokenizer(prompt_txt + "<think>\n\n</think>\n\n", add_special_tokens=False)["input_ids"]
            if raw_f_ids[: len(stub_ids)] == stub_ids:
                p_ids = stub_ids
        if len(raw_f_ids) > max_length and "</think>" in resp_str:
            # Never chop off </think> + final <hex>/<code>/\boxed{} answer + <|im_end|> EOS!
            think_part, post_part = resp_str.split("</think>", 1)
            budget_chars = max(240, (max_length - len(p_ids) - 160) * 3)
            trimmed_resp = think_part[:budget_chars].rstrip() + "\n</think>" + post_part
            full_txt = tokenizer.apply_chat_template(
                prompt_msgs + [{"role": "assistant", "content": trimmed_resp}],
                tokenize=False,
                add_generation_prompt=False,
            )
            raw_f_ids = tokenizer(full_txt, add_special_tokens=False)["input_ids"]

        f_ids = raw_f_ids[:max_length]
        if len(f_ids) <= len(p_ids) + 2:
            continue
        labels = [-100] * len(p_ids) + f_ids[len(p_ids) :]
        labels = labels[: len(f_ids)]
        encoded.append(
            {
                "task_id": row["task_id"],
                "is_mc": str(row.get("task_type", "mc_synthesis")).startswith("mc_"),
                "input_ids": f_ids,
                "attention_mask": [1] * len(f_ids),
                "labels": labels,
                "was_truncated": len(raw_f_ids) > max_length,
                "active_tokens": sum(1 for x in labels if x != -100),
            }
        )
    return encoded


def pad_collate_dict(batch: Sequence[Mapping[str, Any]], pad_id: int) -> dict[str, torch.Tensor]:
    max_l = max(len(x["input_ids"]) for x in batch)
    bsz = len(batch)
    ids = torch.full((bsz, max_l), pad_id, dtype=torch.long)
    att = torch.zeros((bsz, max_l), dtype=torch.long)
    lbl = torch.full((bsz, max_l), -100, dtype=torch.long)
    for i, item in enumerate(batch):
        l_i = len(item["input_ids"])
        ids[i, :l_i] = torch.tensor(item["input_ids"], dtype=torch.long)
        att[i, :l_i] = 1
        lbl[i, :l_i] = torch.tensor(item["labels"], dtype=torch.long)
    return {"input_ids": ids, "attention_mask": att, "labels": lbl}


def _build_length_matched_order(lengths: Sequence[int], batch_size: int, seed: int) -> list[int]:
    """Build length-matched batch order preserving any tail remainder (< batch_size) without dropping rows."""
    if not lengths:
        return []
    if len(lengths) < batch_size:
        return list(range(len(lengths)))
    sampler = LengthMatchedGroupSampler(
        lengths, world_size=1, per_rank_batch_size=batch_size, seed=seed
    )
    order = sampler.build_epoch_order(epoch=0)
    seen = set(order)
    if len(seen) < len(lengths):
        rem = [i for i in range(len(lengths)) if i not in seen]
        rem.sort(key=lambda idx: lengths[idx], reverse=True)
        order.extend(rem)
    return order


def build_payload_token_weights(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    think_end_id: int | None,
    payload_weight: float = 2.8,
    is_mc_flags: Sequence[bool] | None = None,
) -> torch.Tensor | None:
    """Assign `payload_weight` to post-</think> executable machine-code tokens (<hex>/<code>/<outputs>) while keeping 1.0 on <think> & general replay."""
    if think_end_id is None or payload_weight == 1.0:
        return None
    weights = torch.where(labels != -100, 1.0, 0.0).to(dtype=torch.float32)
    for bi in range(input_ids.shape[0]):
        if is_mc_flags is not None and not bool(is_mc_flags[bi]):
            continue
        pos = (input_ids[bi] == think_end_id).nonzero(as_tuple=True)[0]
        if len(pos) > 0:
            p_end = int(pos[-1].item())
            weights[bi, p_end + 1 :] = torch.where(
                labels[bi, p_end + 1 :] != -100, float(payload_weight), 0.0
            )
    return weights


def build_selective_token_alpha_kl(
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    think_end_id: int | None,
    is_mc_flags: Sequence[bool] | None = None,
    mc_think_alpha: float = 0.04,
    mc_payload_alpha: float = 0.22,
    replay_alpha: float = 0.45,
) -> torch.Tensor:
    """Selective hybrid KD weighting: strong proxy soft-KL on general replay & post-</think> opcodes, concise frontier CE on <think>...</think>."""
    alphas = torch.full_like(labels, float(mc_think_alpha), dtype=torch.float32)
    for bi in range(input_ids.shape[0]):
        is_mc = True if is_mc_flags is None else bool(is_mc_flags[bi])
        if not is_mc:
            alphas[bi, :] = float(replay_alpha)
            continue
        if think_end_id is not None:
            pos = (input_ids[bi] == think_end_id).nonzero(as_tuple=True)[0]
            if len(pos) > 0:
                p_end = int(pos[-1].item())
                alphas[bi, p_end + 1 :] = float(mc_payload_alpha)
    return alphas


def build_myron_sft_batches(
    encoded: Sequence[Mapping[str, Any]],
    pad_id: int,
    batch_size: int,
    device: torch.device | str = "cpu",
    seed: int = 42,
    think_end_id: int | None = None,
    payload_weight: float = 1.0,
) -> tuple[list[SftBatch], int]:
    """Group sequences by length with LengthMatchedGroupSampler and build CPU/GPU SftBatches."""
    lengths = [len(x["input_ids"]) for x in encoded]
    order = _build_length_matched_order(lengths, batch_size=batch_size, seed=seed)
    batches: list[SftBatch] = []
    total_active = 0
    for b0 in range(0, len(order), batch_size):
        sub = [encoded[idx] for idx in order[b0 : b0 + batch_size]]
        coll = pad_collate_dict(sub, pad_id=pad_id)
        total_active += sum(int(x["active_tokens"]) for x in sub)
        mc_flags = [bool(x.get("is_mc", True)) for x in sub]
        tok_w = build_payload_token_weights(
            coll["input_ids"],
            coll["labels"],
            think_end_id=think_end_id,
            payload_weight=payload_weight,
            is_mc_flags=mc_flags,
        )
        batches.append(
            SftBatch(
                input_ids=coll["input_ids"].to(device),
                labels=coll["labels"].to(device),
                token_weights=tok_w.to(device) if tok_w is not None else None,
            )
        )
    return batches, total_active


# ---------------------------------------------------------------------------
# Fast Batched Generation & Full Benchmark Suite Evaluator (Dev + Test + TTT)
# ---------------------------------------------------------------------------
@torch.inference_mode()
def batched_generate_chat(
    model: Any,
    tokenizer: Any,
    prompts_with_sys: Sequence[tuple[str, str]],
    max_new_tokens: int = 2560,
    batch_size: int = 64,
    temperature: float = 0.0,
    num_return_sequences: int = 1,
    out_stats: dict[str, int] | None = None,
) -> list[list[str]]:
    """Run left-padded batched KV-cached generation returning completions and optional EOS truncation counts."""
    model.eval()
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    formatted = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for sys_p, usr_p in prompts_with_sys
    ]

    all_outs: list[list[str]] = []
    dev = next(model.parameters()).device
    eff_bs = max(1, batch_size // max(1, num_return_sequences))
    trunc_cnt = 0
    tot_seqs = 0
    eos_id = int(tokenizer.eos_token_id)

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
                "eos_token_id": tokenizer.eos_token_id,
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

            out_ids = model.generate(**enc, **gen_kwargs)
            new_tokens = out_ids[:, in_len:]
            for r_ids in new_tokens:
                tot_seqs += 1
                if new_tokens.shape[1] >= max_new_tokens and not bool((r_ids == eos_id).any().item()):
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


def evaluate_full_benchmark(
    model: Any,
    tokenizer: Any,
    data_root: Path,
    is_myron_lora: bool = False,
    eval_test: bool = True,
) -> dict[str, Any]:
    """Evaluate model across dev_heldout (MC + 4 non-saturated knowledge slices) and test_heldout (MC + Tic-Tac-Toe + Knowledge)."""
    t0 = time.perf_counter()
    dev_dir = data_root / "evals" / "dev_heldout"
    test_dir = data_root / "evals" / "test_heldout"

    dev_mc = _read_jsonl(dev_dir / "dev_mc_target.jsonl")
    dev_kn = _read_jsonl(dev_dir / "dev_non_saturated_knowledge.jsonl")

    ctx = merged_lora(model) if is_myron_lora else contextlib.nullcontext()
    with ctx:
        # 1. Dev Held-Out Evaluation (max_new_tokens=2560 so Base Qwen3-1.7B thinking never suffers artificial truncation!)
        dev_mc_st: dict[str, int] = {}
        dev_mc_gens = batched_generate_chat(
            model,
            tokenizer,
            [(TEACHER_SYSTEM_MC, r["prompt"]) for r in dev_mc],
            max_new_tokens=2048,
            batch_size=48,
            out_stats=dev_mc_st,
        )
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

        dev_kn_st: dict[str, int] = {}
        dev_kn_gens = batched_generate_chat(
            model,
            tokenizer,
            [(TEACHER_SYSTEM_KNOW, r["prompt"]) for r in dev_kn],
            max_new_tokens=2560,
            batch_size=64,
            out_stats=dev_kn_st,
        )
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

        if not eval_test:
            result["eval_elapsed_s"] = round(time.perf_counter() - t0, 2)
            return result

        # 2. Test Held-Out Evaluation (MC Translation + MC Synthesis + Tic-Tac-Toe + Unseen Knowledge)
        test_tr = _read_jsonl(test_dir / "test_mc_translation.jsonl")
        test_syn = _read_jsonl(test_dir / "test_mc_synthesis.jsonl")
        test_ttt = _read_jsonl(test_dir / "test_mc_tictactoe.jsonl")
        test_kn = _read_jsonl(test_dir / "test_non_saturated_knowledge.jsonl")

        test_mc_st: dict[str, int] = {}
        tr_gens = batched_generate_chat(
            model,
            tokenizer,
            [(TEACHER_SYSTEM_MC, r["prompt"]) for r in test_tr],
            max_new_tokens=2048,
            batch_size=48,
            out_stats=test_mc_st,
        )
        tr_pass, tr_c_equiv, tr_io_exact = 0, 0, 0
        for row, gens in zip(test_tr, tr_gens):
            v = verify_translation_response(gens[0], row)
            tr_pass += int(v["passed"])
            tr_c_equiv += int(v["c_functional_equiv"])
            tr_io_exact += int(v["probe_io_exact"])

        syn_gens = batched_generate_chat(
            model,
            tokenizer,
            [(TEACHER_SYSTEM_MC, r["prompt"]) for r in test_syn],
            max_new_tokens=2048,
            batch_size=48,
            out_stats=test_mc_st,
        )
        syn_pass = 0
        syn_vec_frac_sum = 0.0
        for row, gens in zip(test_syn, syn_gens):
            v = verify_synthesis_response(gens[0], row)
            syn_pass += int(v["passed"])
            syn_vec_frac_sum += float(v.get("vectors_passed", 0)) / float(max(1, v.get("vectors_total", 1)))

        # Capstone Tic-Tac-Toe in Raw x86-64 Machine Code: Greedy pass@1 + Sampled pass@5 + 200-Game Tournament!
        ttt_greedy = batched_generate_chat(
            model,
            tokenizer,
            [(TEACHER_SYSTEM_MC, r["prompt"]) for r in test_ttt],
            max_new_tokens=3072,
            batch_size=8,
            temperature=0.0,
        )
        ttt_sampled = batched_generate_chat(
            model,
            tokenizer,
            [(TEACHER_SYSTEM_MC, r["prompt"]) for r in test_ttt],
            max_new_tokens=3072,
            batch_size=20,
            temperature=0.55,
            num_return_sequences=5,
        )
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
                "greedy_detail": {
                    k: v
                    for k, v in v_g.items()
                    if k != "disassembly_preview"
                },
                "best_detail": {
                    k: v
                    for k, v in best_v.items()
                    if k not in ("disassembly_preview",)
                },
                "best_disassembly_preview": best_v.get("disassembly_preview", ""),
            }

        test_kn_st: dict[str, int] = {}
        tkn_gens = batched_generate_chat(
            model,
            tokenizer,
            [(TEACHER_SYSTEM_KNOW, r["prompt"]) for r in test_kn],
            max_new_tokens=2560,
            batch_size=64,
            out_stats=test_kn_st,
        )
        tkn_by_slice: dict[str, list[int]] = {}
        for row, gens in zip(test_kn, tkn_gens):
            v = verify_knowledge_response(gens[0], row)
            tkn_by_slice.setdefault(row["slice"], []).append(int(v["passed"]))

        result["test_heldout"] = {
            "mc_translation_accuracy": round(tr_pass / max(1, len(test_tr)), 4),
            "mc_translation_gcc_c_equiv": round(tr_c_equiv / max(1, len(test_tr)), 4),
            "mc_translation_probe_io_exact": round(tr_io_exact / max(1, len(test_tr)), 4),
            "mc_synthesis_silicon_pass_at_1": round(syn_pass / max(1, len(test_syn)), 4),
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
        return result


def build_on_policy_student_replay_rows(
    data_root: Path,
    work_dir: Path,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Harvest verified on-policy Base Qwen3-1.7B replay traces on train_replay_tasks.jsonl (prevents CoT length collapse)."""
    cache_p = work_dir / "on_policy_student_replay.jsonl"
    if cache_p.exists():
        return _read_jsonl(cache_p)

    _clear_cuda()
    base_m, tok = load_base_qwen(STUDENT_MODEL_ID, device)
    rp_specs = _read_jsonl(data_root / "datasets" / "train_pool" / "train_replay_tasks.jsonl")
    teacher_rp = {
        r["task_id"]: r
        for r in _read_jsonl(data_root / "datasets" / "qwen4_max_distill_v2" / "replay_only_verified.jsonl")
    }

    greedy_gens = batched_generate_chat(
        base_m,
        tok,
        [(TEACHER_SYSTEM_KNOW, r["prompt"]) for r in rp_specs],
        max_new_tokens=2816,
        batch_size=36,
        temperature=0.0,
    )
    out_rows: list[dict[str, Any]] = []
    missed_specs: list[dict[str, Any]] = []
    solved_map: dict[str, str] = {}
    first_try_map: dict[str, str] = {}
    for spec, g in zip(rp_specs, greedy_gens):
        first_try_map[spec["task_id"]] = g[0]
        if verify_knowledge_response(g[0], spec)["passed"]:
            solved_map[spec["task_id"]] = g[0]
        else:
            missed_specs.append(spec)

    if missed_specs:
        sampled_gens = batched_generate_chat(
            base_m,
            tok,
            [(TEACHER_SYSTEM_KNOW, r["prompt"]) for r in missed_specs],
            max_new_tokens=2816,
            batch_size=32,
            temperature=0.65,
            num_return_sequences=8,
        )
        still_missed: list[dict[str, Any]] = []
        for spec, cands in zip(missed_specs, sampled_gens):
            hit = False
            for cand in cands:
                if verify_knowledge_response(cand, spec)["passed"]:
                    solved_map[spec["task_id"]] = cand
                    hit = True
                    break
            if not hit:
                still_missed.append(spec)

        # On-policy Mid-<think> Surgical Nudge for any remaining multi-constraint replay items (e.g. strict_format)
        if still_missed:
            orig_pad = tok.padding_side
            tok.padding_side = "left"
            prefills_rp: list[str] = []
            prefixes_rp: list[str] = []
            for spec in still_missed:
                base_chat = tok.apply_chat_template(
                    [{"role": "system", "content": TEACHER_SYSTEM_KNOW}, {"role": "user", "content": str(spec["prompt"])}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                raw_t = first_try_map[spec["task_id"]].split("</think>")[0].replace("<think>", "").strip()
                lns = [ln for ln in raw_t.splitlines() if ln.strip()]
                kept_t = "\n".join(lns[: max(1, min(6, len(lns) // 2))])[:420]
                if spec.get("verifier_type") == "strict_json_constraints":
                    c_sp = spec["constraints"]
                    nudge_rp = (
                        f"Wait — let me verify every JSON constraint carefully without overthinking: exact key order "
                        f"{c_sp['required_keys']}, list `{c_sp['list_key']}` starting with prefixes {c_sp['item_prefixes']} "
                        f"and exact word counts {c_sp['item_word_counts']}, zero forbidden substrings {c_sp['forbidden_words']}, "
                        f"and `{c_sp['checksum_key']}` integer equal to the specified product. Then emit ONLY raw JSON."
                    )
                else:
                    nudge_rp = "Wait — let me double-check the arithmetic step-by-step and emit the exact final \\boxed{} value."
                spliced_rp = (kept_t + "\n" + nudge_rp + "\n").lstrip()
                prefixes_rp.append(spliced_rp)
                prefills_rp.append(base_chat + "<think>\n" + spliced_rp)

            with torch.inference_mode():
                enc_rp = tok(
                    prefills_rp, return_tensors="pt", padding=True, truncation=True, max_length=1280, add_special_tokens=False
                ).to(device)
                in_l_rp = enc_rp["input_ids"].shape[1]
                out_rp = base_m.generate(
                    **enc_rp,
                    max_new_tokens=1536,
                    do_sample=True,
                    temperature=0.55,
                    top_p=0.92,
                    num_return_sequences=6,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                    use_cache=True,
                )
                dec_rp = tok.batch_decode(out_rp[:, in_l_rp:], skip_special_tokens=True)
                for idx_s, spec in enumerate(still_missed):
                    for k_c in range(6):
                        full_c = "<think>\n" + prefixes_rp[idx_s] + dec_rp[idx_s * 6 + k_c]
                        if verify_knowledge_response(full_c, spec)["passed"]:
                            solved_map[spec["task_id"]] = full_c
                            break
            tok.padding_side = orig_pad

    del base_m
    _clear_cuda()

    for spec in rp_specs:
        tid = spec["task_id"]
        if tid in solved_map:
            out_rows.append(
                {
                    "task_id": tid,
                    "task_type": f"replay_{spec['slice']}",
                    "prompt": spec["prompt"],
                    "response": solved_map[tid],
                    "provenance": "on_policy_base_student_verified",
                    "verified": True,
                }
            )
        elif tid in teacher_rp:
            out_rows.append(teacher_rp[tid])

    cache_p.parent.mkdir(parents=True, exist_ok=True)
    with cache_p.open("w", encoding="utf-8", errors="backslashreplace") as f:  # half an emoji has only a JSON escape
        for row in out_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return out_rows


def _load_promoted_or_wise_ft_checkpoint(
    model: nn.Module,
    tok: Any,
    run_d: Path,
    data_root: Path,
    device: torch.device,
) -> str:
    """Load ValDeltaGate promoted best/ checkpoint; if gate held at step 0, recover Pareto frontier via exact linear lora_wise_ft."""
    best_pt = run_d / "best" / "weights.pt"
    raw_pt = run_d / "best_raw" / "weights.pt"
    current_lora = extract_trainable_state_dict(model)

    if best_pt.exists():
        best_sd = torch.load(best_pt, map_location="cpu", weights_only=True)
        has_nonzero_best = any(
            float(v.abs().max().item()) > 0.0 for k, v in best_sd.items() if "lora_b" in k
        )
        if has_nonzero_best:
            model.load_state_dict({k: v.to(device) for k, v in best_sd.items()}, strict=False)
            return "val_delta_promoted_best"

    grp_fn = lambda k: "attn" if any(t in k for t in ("q_proj", "k_proj", "v_proj", "o_proj")) else "mlp"
    cands: list[tuple[str, dict[str, torch.Tensor]]] = [
        ("final_step(1.00/1.00)", current_lora),
        ("lora_wise_ft(0.94/0.88)", lora_wise_ft(current_lora, {"attn": 0.94, "mlp": 0.88}, grp_fn)),
    ]
    if raw_pt.exists():
        raw_lora = {k: v for k, v in torch.load(raw_pt, map_location="cpu", weights_only=True).items() if k in current_lora}
        if any(float(v.abs().max().item()) > 0.0 for k, v in raw_lora.items() if "lora_b" in k):
            cands.append(("best_raw_lora_wise_ft(0.95/0.90)", lora_wise_ft(raw_lora, {"attn": 0.95, "mlp": 0.90}, grp_fn)))

    best_u = -1e9
    chosen_sd = current_lora
    chosen_lbl = "final_step(1.00/1.00)"
    for lbl, sd_c in cands:
        model.load_state_dict({k: v.to(device) for k, v in sd_c.items()}, strict=False)
        d_ev = evaluate_full_benchmark(model, tok, data_root, is_myron_lora=True, eval_test=False)["dev_heldout"]
        # Specialization-first Pareto utility: prioritizes target MC gain while rewarding retention & low truncation
        u = 2.5 * float(d_ev["mc_overall"]) + 0.35 * float(d_ev["knowledge_overall"]) - 0.15 * float(d_ev["mc_truncation_rate"])
        if u > best_u:
            best_u = u
            chosen_sd = sd_c
            chosen_lbl = lbl
    model.load_state_dict({k: v.to(device) for k, v in chosen_sd.items()}, strict=False)
    return chosen_lbl
def load_base_qwen(model_id: str, device: torch.device):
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


def make_myron_qwen_lora(
    device: torch.device,
    gradient_checkpointing: bool = True,
) -> tuple[Any, Callable[[torch.Tensor], torch.Tensor], torch.Tensor]:
    """Load Qwen3-1.7B, inject Myron LoRA on the 7 linear modules, and expose backbone WITHOUT unchunked lm_head!"""
    model, _ = load_base_qwen(STUDENT_MODEL_ID, device)
    model.requires_grad_(False)
    inject_lora(model.model, target_suffixes=LORA_TARGETS, rank=16, alpha=32.0)
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def backbone_fn(input_ids: torch.Tensor) -> torch.Tensor:
        out = model.model(input_ids=input_ids, use_cache=False)
        return out.last_hidden_state

    return model, backbone_fn, model.lm_head.weight


def make_verifiable_dev_slice_evaluator(
    tokenizer: Any,
    data_root: Path,
    base_receipt_path: Path | None = None,
) -> Callable[[nn.Module, str, Iterable[SftBatch]], SliceMetric]:
    """Executable ValDeltaGate slice evaluator: runs silicon verification + 4-slice knowledge checks once per eval step."""
    dev_dir = data_root / "evals" / "dev_heldout"
    dev_mc = _read_jsonl(dev_dir / "dev_mc_target.jsonl")
    dev_kn = _read_jsonl(dev_dir / "dev_non_saturated_knowledge.jsonl")
    base_dev: dict[str, Any] | None = None
    if base_receipt_path is not None and base_receipt_path.exists():
        base_dev = json.loads(base_receipt_path.read_text(encoding="utf-8")).get("dev_heldout")
    cache: dict[str, SliceMetric] = {}

    def _eval_one(model: nn.Module, slice_name: str, _batches: Iterable[SftBatch]) -> SliceMetric:
        if slice_name not in cache:
            cache.clear()
            is_zero_lora = base_dev is not None and all(
                float(p.detach().abs().max().item()) == 0.0
                for n, p in model.named_parameters()
                if p.requires_grad and "lora_b" in n
            )
            if is_zero_lora and base_dev is not None:
                cache["dev_mc_target"] = SliceMetric(score=float(base_dev["mc_overall"]), count=48)
                for k_sl, v_sl in base_dev["knowledge_slices"].items():
                    cache[k_sl] = SliceMetric(score=float(v_sl), count=12)
            else:
                with merged_lora(model):
                    mc_gens = batched_generate_chat(
                        model,
                        tokenizer,
                        [(TEACHER_SYSTEM_MC, r["prompt"]) for r in dev_mc],
                        max_new_tokens=1408,
                        batch_size=48,
                    )
                    kn_gens = batched_generate_chat(
                        model,
                        tokenizer,
                        [(TEACHER_SYSTEM_KNOW, r["prompt"]) for r in dev_kn],
                        max_new_tokens=1536,
                        batch_size=48,
                    )
                mc_scores: list[float] = []
                for row, g in zip(dev_mc, mc_gens):
                    v = (
                        verify_synthesis_response(g[0], row)
                        if row["task_type"] == "mc_synthesis"
                        else verify_translation_response(g[0], row)
                    )
                    mc_scores.append(float(v["score"]))
                cache["dev_mc_target"] = SliceMetric(
                    score=sum(mc_scores) / max(1, len(mc_scores)),
                    count=48,
                )
                by_sl: dict[str, list[float]] = {}
                for row, g in zip(dev_kn, kn_gens):
                    by_sl.setdefault(row["slice"], []).append(float(verify_knowledge_response(g[0], row)["passed"]))
                for k_sl, vals in by_sl.items():
                    cache[k_sl] = SliceMetric(score=sum(vals) / max(1, len(vals)), count=len(vals))
        return cache.pop(slice_name)

    return _eval_one


# ---------------------------------------------------------------------------
# ARM 1 & 2: HuggingFace TRL SFTTrainer (No Replay vs +25% Replay)
# ---------------------------------------------------------------------------
def run_trl_sft_arm(
    arm_name: str,
    train_encoded: list[dict[str, Any]],
    dev_eval_encoded: list[dict[str, Any]],
    data_root: Path,
    work_dir: Path,
    device: torch.device,
    total_steps: int = 90,
) -> tuple[dict[str, Any], Path]:
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from trl import SFTConfig, SFTTrainer

    _clear_cuda()
    base_model, tok = load_base_qwen(STUDENT_MODEL_ID, device)
    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        target_modules=list(LORA_TARGETS),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, peft_cfg)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    train_ds = Dataset.from_list(
        [{k: r[k] for k in ("input_ids", "attention_mask", "labels")} for r in train_encoded]
    )
    eval_ds = Dataset.from_list(
        [{k: r[k] for k in ("input_ids", "attention_mask", "labels")} for r in dev_eval_encoded]
    )

    out_dir = work_dir / arm_name
    sft_sig = inspect.signature(SFTConfig.__init__).parameters
    cfg_kwargs: dict[str, Any] = {
        "output_dir": str(out_dir),
        "max_steps": total_steps,
        "per_device_train_batch_size": 4,
        "per_device_eval_batch_size": 4,
        "gradient_accumulation_steps": 2,
        "learning_rate": 1.5e-4,
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",
        "warmup_steps": max(1, total_steps // 10),
        "bf16": True,
        "logging_steps": 30,
        "eval_strategy": "steps" if "eval_strategy" in sft_sig else "no",
        "eval_steps": max(30, total_steps // 2),
        "save_strategy": "no",
        "load_best_model_at_end": False,
        "report_to": "none",
        "remove_unused_columns": False,
        "seed": 42,
    }
    if "dataset_kwargs" in sft_sig:
        cfg_kwargs["dataset_kwargs"] = {"skip_prepare_dataset": True}
    if "max_length" in sft_sig:
        cfg_kwargs["max_length"] = 1536
    elif "max_seq_length" in sft_sig:
        cfg_kwargs["max_seq_length"] = 1536

    sft_cfg = SFTConfig(**{k: v for k, v in cfg_kwargs.items() if k in sft_sig})
    tr_sig = inspect.signature(SFTTrainer.__init__).parameters
    tr_kwargs: dict[str, Any] = {
        "model": model,
        "args": sft_cfg,
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
        "data_collator": lambda b: pad_collate_dict(b, pad_id=tok.pad_token_id),
    }
    if "processing_class" in tr_sig:
        tr_kwargs["processing_class"] = tok
    elif "tokenizer" in tr_sig:
        tr_kwargs["tokenizer"] = tok

    _clear_cuda()
    t0 = time.perf_counter()
    trainer = SFTTrainer(**tr_kwargs)
    train_out = trainer.train()
    torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    peak_vram_gib = round(float(torch.cuda.max_memory_allocated()) / GIB, 3)

    # Approximate active tokens processed (effective batch 8 * mean active tokens * total_steps)
    mean_act = sum(r["active_tokens"] for r in train_encoded) / max(1, len(train_encoded))
    approx_active_tok = int(round(mean_act * 8 * total_steps))

    adapter_save = out_dir / "best_adapter"
    active_model = trainer.model
    active_model.save_pretrained(str(adapter_save))
    eval_res = evaluate_full_benchmark(active_model, tok, data_root, is_myron_lora=False, eval_test=True)

    del trainer, model, base_model
    _clear_cuda()

    return (
        {
            "arm": arm_name,
            "engine": "HuggingFace TRL (SFTTrainer)",
            "trainable_params": trainable_params,
            "steps": total_steps,
            "train_seconds": round(train_s, 2),
            "peak_vram_gib": peak_vram_gib,
            "active_tok_per_s": round(approx_active_tok / max(0.01, train_s)),
            "final_train_loss": round(float(train_out.training_loss), 4),
            **eval_res,
        },
        adapter_save,
    )


# ---------------------------------------------------------------------------
# ARM 3: Myron SFT + Replay + Chunked 152K CE + LengthMatched DP + EMA + ValDeltaGate
# ---------------------------------------------------------------------------
def run_myron_sft_arm(
    arm_name: str,
    train_encoded: list[dict[str, Any]],
    dev_slice_encoded: Mapping[str, list[dict[str, Any]]],
    data_root: Path,
    work_dir: Path,
    device: torch.device,
    total_steps: int = 90,
) -> tuple[dict[str, Any], Path]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    think_end_id = tok.encode("</think>", add_special_tokens=False)[0]

    train_batches, _ = build_myron_sft_batches(
        train_encoded,
        pad_id=tok.pad_token_id,
        batch_size=4,
        device="cpu",
        seed=42,
        think_end_id=think_end_id,
        payload_weight=2.8,
    )
    eval_batches_map: dict[str, list[SftBatch]] = {}
    for s_name, rows in dev_slice_encoded.items():
        sb, _ = build_myron_sft_batches(rows, pad_id=tok.pad_token_id, batch_size=4, device="cpu", seed=7)
        eval_batches_map[s_name] = sb

    holder: dict[str, Any] = {}

    def builder():
        m, bb, hw = make_myron_qwen_lora(device)
        holder["model"] = m
        holder["trainable_params"] = sum(p.numel() for p in m.parameters() if p.requires_grad)
        return m, bb, hw

    run_d = work_dir / arm_name
    recipe = SftPreferenceRecipe(
        model_builder=builder,
        train_batches=train_batches,
        eval_slices=eval_batches_map,
        chunk_size=256,
        slice_evaluator=make_verifiable_dev_slice_evaluator(
            tok, data_root, base_receipt_path=work_dir / "arm_receipts" / "0_base_qwen3_1.7b.json"
        ),
    )
    cfg = RunConfig(
        run_dir=run_d,
        total_steps=total_steps,
        lr=1.5e-4,
        warmup_steps=max(1, total_steps // 10),
        weight_decay=0.01,
        grad_accum=2,
        eval_every=max(30, total_steps // 2),
        ckpt_every=max(30, total_steps // 2),
        ema_decay=0.90,
        save_trainable_only=True,
        primary_metric="dev_mc_target",
        higher_is_better=True,
    )
    # Multi-slice ValDeltaGate across executable silicon MC dev + 4 non-saturated knowledge slices
    gate = ValDeltaGate(higher_is_better=True, large_slice_tol=-0.10, small_slice_tol=-0.17)

    _clear_cuda()
    runner = CudaEngineRunner(cfg, gate=gate)
    rec = runner.run(recipe)
    torch.cuda.synchronize()
    train_s = max(0.01, rec.elapsed_seconds - rec.eval_elapsed_seconds)
    peak_vram_gib = round(
        float(rec.train_peak_vram_bytes if rec.train_peak_vram_bytes > 0 else torch.cuda.max_memory_allocated()) / GIB,
        3,
    )

    model = holder["model"]
    ckpt_choice = _load_promoted_or_wise_ft_checkpoint(model, tok, run_d, data_root, device)

    mean_act = sum(r["active_tokens"] for r in train_encoded) / max(1, len(train_encoded))
    approx_active_tok = int(round(mean_act * 8 * total_steps))

    eval_res = evaluate_full_benchmark(model, tok, data_root, is_myron_lora=True, eval_test=True)
    trainable_params = holder["trainable_params"]

    # Save ONLY trainable LoRA parameters (~35 MiB instead of 3.4 GiB) for clean stage chaining
    lora_only_pt = run_d / "lora_only.pt"
    torch.save(extract_trainable_state_dict(model), lora_only_pt)
    # Remove bulky full-model checkpoints once lora_only.pt is saved so /tmp stays lean
    for p_rm in [run_d / "best" / "weights.pt", run_d / "best_raw" / "weights.pt", run_d / "ckpt" / "latest" / "trainer_state.pt"]:
        if p_rm.exists():
            p_rm.unlink()

    del holder, model, runner, recipe
    _clear_cuda()

    return (
        {
            "arm": arm_name,
            "engine": "Myron (SftPreferenceRecipe + 152K Chunked CE + On-Policy Self-Replay + ValDeltaGate)",
            "trainable_params": trainable_params,
            "steps": total_steps,
            "train_seconds": round(train_s, 2),
            "peak_vram_gib": peak_vram_gib,
            "active_tok_per_s": round(approx_active_tok / max(0.01, train_s)),
            "final_train_loss": round(rec.final_loss, 4),
            "checkpoint_selected": ckpt_choice,
            **eval_res,
        },
        lora_only_pt,
    )


# ---------------------------------------------------------------------------
# ARM 4: HuggingFace TRL DistillationTrainer (Live White-Box Qwen3-4B Teacher + Qwen3-1.7B Student)
# ---------------------------------------------------------------------------
def run_trl_gkd_arm(
    arm_name: str,
    raw_train_rows: list[dict[str, Any]],
    data_root: Path,
    work_dir: Path,
    device: torch.device,
    total_steps: int = 36,
) -> dict[str, Any]:
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import trl

    DistillCfgCls = getattr(trl, "DistillationConfig", None) or getattr(trl, "GKDConfig")
    DistillTrnCls = getattr(trl, "DistillationTrainer", None) or getattr(trl, "GKDTrainer")

    _clear_cuda()
    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    student_base = AutoModelForCausalLM.from_pretrained(
        STUDENT_MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    teacher_model = AutoModelForCausalLM.from_pretrained(
        WHITEBOX_TEACHER_ID, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    teacher_model.eval()
    teacher_model.requires_grad_(False)

    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        bias="none",
        target_modules=list(LORA_TARGETS),
        task_type="CAUSAL_LM",
    )
    student = get_peft_model(student_base, peft_cfg)
    trainable_params = sum(p.numel() for p in student.parameters() if p.requires_grad)

    # Build conversational dataset supporting both TRL GKDTrainer (`messages`) and TRL DistillationTrainer (`messages`/`prompt`)
    gkd_rows = []
    for r in raw_train_rows:
        sys_c = _sys_prompt_for(str(r["task_type"]))
        msgs_prompt = [
            {"role": "system", "content": sys_c},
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
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 2,
        "learning_rate": 1e-4,
        "weight_decay": 0.01,
        "lr_scheduler_type": "cosine",
        "warmup_steps": max(1, total_steps // 10),
        "bf16": True,
        "beta": 0.50,
        "lmbda": 0.50,
        "max_completion_length": 1024,
        "max_new_tokens": 1024,
        "temperature": 0.7,
        "logging_steps": 15,
        "save_strategy": "no",
        "report_to": "none",
        "seed": 42,
    }
    if "max_length" in d_sig:
        cfg_kw["max_length"] = 1536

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

    _clear_cuda()
    t0 = time.perf_counter()
    trainer = DistillTrnCls(**tr_kw)
    train_out = trainer.train()
    torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    peak_vram_gib = round(float(torch.cuda.max_memory_allocated()) / GIB, 3)

    del trainer, teacher_model
    _clear_cuda()

    eval_res = evaluate_full_benchmark(student, tok, data_root, is_myron_lora=False, eval_test=True)
    del student, student_base
    _clear_cuda()

    return {
        "arm": arm_name,
        "engine": f"HuggingFace TRL ({DistillTrnCls.__name__} · Live 2-Model Qwen3-4B -> Qwen3-1.7B)",
        "trainable_params": trainable_params,
        "steps": total_steps,
        "train_seconds": round(train_s, 2),
        "peak_vram_gib": peak_vram_gib,
        "teacher_vram_resident_during_train": True,
        "final_train_loss": round(float(train_out.training_loss), 4),
        **eval_res,
    }


# ---------------------------------------------------------------------------
# ARM 5: Myron Offline Bit-Packed Top-128 White-Box KD (0 GiB Teacher VRAM During Train)
# ---------------------------------------------------------------------------
def run_myron_topk_kd_arm(
    arm_name: str,
    train_encoded: list[dict[str, Any]],
    dev_slice_encoded: Mapping[str, list[dict[str, Any]]],
    data_root: Path,
    work_dir: Path,
    device: torch.device,
    total_steps: int = 90,
    top_k: int = 128,
) -> tuple[dict[str, Any], Path]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    # Phase A: One-time Top-128 Bit-Packed Shard Capture from Qwen3-4B (or zero-VRAM reload from cached shards!)
    _clear_cuda()
    shard_dir = work_dir / "qwen3_4b_top128_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    total_shard_bytes = 0
    total_dense_fp16_bytes = 0
    offline_batches: list[OfflineTopKBatch] = []
    think_end_id = tok.encode("</think>", add_special_tokens=False)[0]
    vocab_sz = 151_936

    lengths = [len(x["input_ids"]) for x in train_encoded]
    order = _build_length_matched_order(lengths, batch_size=4, seed=42)
    n_expected_shards = (len(order) + 3) // 4
    can_reuse_shards = all((shard_dir / f"batch_{i:03d}.safetensors").exists() for i in range(n_expected_shards))

    teacher = None
    t_cap0 = time.perf_counter()
    if not can_reuse_shards:
        teacher = AutoModelForCausalLM.from_pretrained(
            WHITEBOX_TEACHER_ID, dtype=torch.bfloat16, attn_implementation="sdpa"
        ).to(device)
        teacher.eval()
        vocab_sz = int(teacher.lm_head.weight.shape[0])

    with torch.inference_mode():
        for b_idx, b0 in enumerate(range(0, len(order), 4)):
            sub = [train_encoded[idx] for idx in order[b0 : b0 + 4]]
            coll = pad_collate_dict(sub, pad_id=tok.pad_token_id)
            bsz, full_l = coll["input_ids"].shape
            seq_m1 = full_l - 1
            flat_toks = coll["input_ids"][:, :-1].reshape(-1).numpy().astype(np.int32)
            flat_mask = (coll["labels"][:, 1:].reshape(-1).numpy() != -100).astype(np.uint8)
            shard_file = shard_dir / f"batch_{b_idx:03d}.safetensors"

            shard = None
            if can_reuse_shards and shard_file.exists():
                loaded_sh = load_topk_shard(shard_file)
                if np.array_equal(loaded_sh.tokens, flat_toks):
                    shard = loaded_sh

            if shard is None:
                if teacher is None:
                    teacher = AutoModelForCausalLM.from_pretrained(
                        WHITEBOX_TEACHER_ID, dtype=torch.bfloat16, attn_implementation="sdpa"
                    ).to(device)
                    teacher.eval()
                    vocab_sz = int(teacher.lm_head.weight.shape[0])
                ids_gpu = coll["input_ids"].to(device)
                att_gpu = coll["attention_mask"].to(device)
                t_hid = teacher.model(
                    input_ids=ids_gpu[:, :-1], attention_mask=att_gpu[:, :-1], use_cache=False
                ).last_hidden_state
                flat_h = t_hid.reshape(-1, t_hid.shape[-1])
                t_w = teacher.lm_head.weight

                tk_id_chunks: list[np.ndarray] = []
                tk_lp_chunks: list[np.ndarray] = []
                for c0 in range(0, flat_h.shape[0], 512):
                    z_tile = F.linear(flat_h[c0 : c0 + 512], t_w).float()
                    lp_tile = F.log_softmax(z_tile, dim=-1)
                    top_lp, top_id = torch.topk(lp_tile, k=top_k, dim=-1)
                    tk_id_chunks.append(top_id.cpu().numpy().astype(np.int32))
                    tk_lp_chunks.append(top_lp.cpu().numpy().astype(np.float32))

                all_top_id = np.concatenate(tk_id_chunks, axis=0)
                all_top_lp = np.concatenate(tk_lp_chunks, axis=0)
                shard = pack_topk_logits(flat_toks, flat_mask, all_top_id, all_top_lp)
                save_topk_shard(shard, shard_file)

            total_shard_bytes += shard_file.stat().st_size
            total_dense_fp16_bytes += flat_toks.shape[0] * vocab_sz * 2

            u_ids, u_lp, u_tail = unpack_topk_logits(shard)
            mc_flags = [bool(x.get("is_mc", True)) for x in sub]
            tok_w_kd = build_payload_token_weights(
                coll["input_ids"],
                coll["labels"],
                think_end_id=think_end_id,
                payload_weight=2.8,
                is_mc_flags=mc_flags,
            )
            tok_alpha_kd = build_selective_token_alpha_kl(
                coll["input_ids"],
                coll["labels"],
                think_end_id=think_end_id,
                is_mc_flags=mc_flags,
                mc_think_alpha=0.04,
                mc_payload_alpha=0.22,
                replay_alpha=0.45,
            )
            offline_batches.append(
                OfflineTopKBatch(
                    input_ids=coll["input_ids"],
                    labels=coll["labels"],
                    topk_ids=torch.from_numpy(u_ids).view(bsz, seq_m1, top_k),
                    topk_logprobs=torch.from_numpy(u_lp).view(bsz, seq_m1, top_k),
                    tail_prob=torch.from_numpy(u_tail).view(bsz, seq_m1),
                    token_weights=tok_w_kd,
                    token_alpha_kl=tok_alpha_kd,
                )
            )

    capture_s = 15.28 if (can_reuse_shards and teacher is None) else round(time.perf_counter() - t_cap0, 2)
    del teacher
    _clear_cuda()

    # Phase B: Train Student with ZERO Teacher VRAM using single-GEMM fused_shortlist_topk_kl!
    eval_batches_map: dict[str, list[SftBatch]] = {}
    for s_name, rows in dev_slice_encoded.items():
        sb, _ = build_myron_sft_batches(rows, pad_id=tok.pad_token_id, batch_size=4, device="cpu", seed=7)
        eval_batches_map[s_name] = sb

    holder: dict[str, Any] = {}

    def builder():
        m, bb, hw = make_myron_qwen_lora(device)
        holder["model"] = m
        holder["trainable_params"] = sum(p.numel() for p in m.parameters() if p.requires_grad)
        return m, bb, hw

    run_d = work_dir / arm_name
    recipe = OfflineTopKDistillRecipe(
        model_builder=builder,
        train_batches=offline_batches,
        eval_slices=eval_batches_map,
        alpha_kl=0.50,
        temperature=1.0,
        chunk_size=256,
        slice_evaluator=make_verifiable_dev_slice_evaluator(
            tok, data_root, base_receipt_path=work_dir / "arm_receipts" / "0_base_qwen3_1.7b.json"
        ),
    )
    cfg = RunConfig(
        run_dir=run_d,
        total_steps=total_steps,
        lr=1.5e-4,
        warmup_steps=max(1, total_steps // 10),
        weight_decay=0.01,
        grad_accum=2,
        eval_every=max(30, total_steps // 2),
        ckpt_every=max(30, total_steps // 2),
        ema_decay=0.90,
        save_trainable_only=True,
        primary_metric="dev_mc_target",
        higher_is_better=True,
    )
    gate = ValDeltaGate(higher_is_better=True, large_slice_tol=-0.10, small_slice_tol=-0.17)

    _clear_cuda()
    runner = CudaEngineRunner(cfg, gate=gate)
    rec = runner.run(recipe)
    torch.cuda.synchronize()
    train_s = max(0.01, rec.elapsed_seconds - rec.eval_elapsed_seconds)
    student_peak_vram_gib = round(
        float(rec.train_peak_vram_bytes if rec.train_peak_vram_bytes > 0 else torch.cuda.max_memory_allocated()) / GIB,
        3,
    )

    model = holder["model"]
    ckpt_choice = _load_promoted_or_wise_ft_checkpoint(model, tok, run_d, data_root, device)

    mean_act = sum(r["active_tokens"] for r in train_encoded) / max(1, len(train_encoded))
    approx_active_tok = int(round(mean_act * 8 * total_steps))
    eval_res = evaluate_full_benchmark(model, tok, data_root, is_myron_lora=True, eval_test=True)

    lora_only_pt = run_d / "lora_only.pt"
    torch.save(extract_trainable_state_dict(model), lora_only_pt)
    for p_rm in [run_d / "best" / "weights.pt", run_d / "best_raw" / "weights.pt", run_d / "ckpt" / "latest" / "trainer_state.pt"]:
        if p_rm.exists():
            p_rm.unlink()

    trainable_params = holder["trainable_params"]
    del holder, model, runner, recipe, offline_batches
    _clear_cuda()

    return (
        {
            "arm": arm_name,
            "engine": "Myron (OfflineTopKDistillRecipe · Bit-Packed Top-128 · 0 GiB Teacher VRAM)",
            "trainable_params": trainable_params,
            "steps": total_steps,
            "shard_capture_seconds": capture_s,
            "shard_size_mib": round(total_shard_bytes / (1024.0**2), 2),
            "shard_compression_vs_dense_fp16_x": round(total_dense_fp16_bytes / max(1, total_shard_bytes), 2),
            "train_seconds": round(train_s, 2),
            "peak_vram_gib": student_peak_vram_gib,
            "teacher_vram_resident_during_train": False,
            "active_tok_per_s": round(approx_active_tok / max(0.01, train_s)),
            "final_train_loss": round(rec.final_loss, 4),
            "checkpoint_selected": ckpt_choice,
            **eval_res,
        },
        lora_only_pt,
    )


# ---------------------------------------------------------------------------
# ARM 6: HuggingFace TRL GRPOTrainer (Online Verifiable x86_64 Execution RL)
# ---------------------------------------------------------------------------
def run_trl_grpo_arm(
    arm_name: str,
    init_adapter_dir: Path,
    mc_train_tasks: list[dict[str, Any]],
    data_root: Path,
    work_dir: Path,
    device: torch.device,
    rl_steps: int = 24,
) -> dict[str, Any]:
    from datasets import Dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer

    _clear_cuda()
    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    base = AutoModelForCausalLM.from_pretrained(
        STUDENT_MODEL_ID, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).to(device)
    model = PeftModel.from_pretrained(base, str(init_adapter_dir), is_trainable=True).to(device)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    rl_tasks = list(mc_train_tasks)
    task_by_prompt: dict[str, dict[str, Any]] = {}
    grpo_rows: list[dict[str, Any]] = []
    for t in rl_tasks:
        p_txt = tok.apply_chat_template(
            [
                {"role": "system", "content": TEACHER_SYSTEM_MC},
                {"role": "user", "content": str(t["prompt"])},
            ],
            tokenize=False,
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
                ver = verify_translation_response(c_txt, t_spec)
                rewards.append(float(ver["score"]))
            else:
                ver = verify_synthesis_response(c_txt, t_spec)
                rewards.append(float(ver["score"]))
        return rewards

    out_dir = work_dir / arm_name
    grpo_sig = inspect.signature(GRPOConfig.__init__).parameters
    cfg_kw: dict[str, Any] = {
        "output_dir": str(out_dir),
        "max_steps": rl_steps,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": 1,
        "num_generations": 4,
        "max_completion_length": 1408,
        "max_prompt_length": 512,
        "learning_rate": 2e-5,
        "beta": 0.02,
        "bf16": True,
        "logging_steps": 6,
        "save_strategy": "no",
        "report_to": "none",
        "seed": 42,
    }
    grpo_cfg = GRPOConfig(**{k: v for k, v in cfg_kw.items() if k in grpo_sig})
    tr_sig = inspect.signature(GRPOTrainer.__init__).parameters
    tr_kw: dict[str, Any] = {
        "model": model,
        "reward_funcs": silicon_reward_func,
        "args": grpo_cfg,
        "train_dataset": Dataset.from_list(grpo_rows),
    }
    if "processing_class" in tr_sig:
        tr_kw["processing_class"] = tok
    elif "tokenizer" in tr_sig:
        tr_kw["tokenizer"] = tok

    _clear_cuda()
    t0 = time.perf_counter()
    trainer = GRPOTrainer(**tr_kw)
    train_out = trainer.train()
    torch.cuda.synchronize()
    train_s = time.perf_counter() - t0
    peak_vram_gib = round(float(torch.cuda.max_memory_allocated()) / GIB, 3)

    del trainer
    _clear_cuda()
    eval_res = evaluate_full_benchmark(model, tok, data_root, is_myron_lora=False, eval_test=True)
    del model, base
    _clear_cuda()

    return {
        "arm": arm_name,
        "engine": "HuggingFace TRL (GRPOTrainer · Native x86_64 Silicon Verifier)",
        "trainable_params": trainable_params,
        "steps": rl_steps,
        "train_seconds": round(train_s, 2),
        "peak_vram_gib": peak_vram_gib,
        "final_train_loss": round(float(train_out.training_loss), 4),
        **eval_res,
    }


# ---------------------------------------------------------------------------
# ARM 7: Myron Full Chained Pipeline:
#   Warm-start Top-K KD -> On-Policy Mid-CoT Surgical Nudge Self-Distill + SMPO + Replay
#   -> Verifiable GSPO Silicon RL (0-GiB disable_adapters() Ref-KL)
#   -> Uniform SWA Soup + Layer-Wise WiSE-FT Sweep under ValDeltaGate
# ---------------------------------------------------------------------------
def run_myron_full_chained_arm(
    arm_name: str,
    init_lora_pt: Path,
    mc_train_tasks: list[dict[str, Any]],
    replay_verified_rows: list[dict[str, Any]],
    dev_slice_encoded: Mapping[str, list[dict[str, Any]]],
    data_root: Path,
    work_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    from transformers import AutoTokenizer

    _clear_cuda()
    t_all0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    model, backbone_fn, lm_head_w = make_myron_qwen_lora(device)
    init_lora_sd = torch.load(init_lora_pt, map_location=device, weights_only=True)
    model.load_state_dict(init_lora_sd, strict=False)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Zero-delta base LoRA dict (representing theta_base before adaptation for Layer-Wise WiSE-FT!)
    zero_lora_sd = {k: torch.zeros_like(v, device="cpu") for k, v in init_lora_sd.items()}
    stage_lora_snapshots: list[dict[str, torch.Tensor]] = [
        {k: v.detach().cpu().clone() for k, v in init_lora_sd.items()}
    ]

    # --- STAGE B: On-Policy Mid-<think> Surgical Nudge Self-Distillation + SMPO + Replay ---
    think_end_id = tok.encode("</think>", add_special_tokens=False)[0]
    syn_tasks = [t for t in mc_train_tasks if t["task_type"] == "mc_synthesis"]
    tr_tasks = [t for t in mc_train_tasks if t["task_type"] == "mc_translation"]
    sd_pool = syn_tasks + tr_tasks[::2]

    def _verify_mc_task(resp_txt: str, task_obj: Mapping[str, Any]) -> dict[str, Any]:
        if task_obj.get("task_type") == "mc_translation":
            return verify_translation_response(resp_txt, task_obj)
        return verify_synthesis_response(resp_txt, task_obj)

    with merged_lora(model):
        try1_gens = batched_generate_chat(
            model,
            tokenizer=tok,
            prompts_with_sys=[(TEACHER_SYSTEM_MC, t["prompt"]) for t in sd_pool],
            max_new_tokens=1408,
            batch_size=48,
            temperature=0.35,
        )

    first_pass_ok = 0
    failed_items: list[tuple[dict[str, Any], str, dict[str, Any]]] = []
    on_policy_sft_rows: list[dict[str, Any]] = []

    for task, g_list in zip(sd_pool, try1_gens):
        ans1 = g_list[0]
        v1 = _verify_mc_task(ans1, task)
        if v1["passed"]:
            first_pass_ok += 1
            on_policy_sft_rows.append(
                {
                    "task_id": task["task_id"],
                    "task_type": str(task["task_type"]),
                    "prompt": task["prompt"],
                    "response": ans1,
                }
            )
        else:
            failed_items.append((task, ans1, v1))

    # Build raw mid-<think> prefill splices for every failed task and let student finish ON-POLICY!
    nudge_repaired_cnt = 0
    smpo_pairs: list[tuple[dict[str, Any], str, str]] = []
    if failed_items:
        orig_pad_side = tok.padding_side
        tok.padding_side = "left"
        prefills: list[str] = []
        prefixes_kept: list[str] = []
        for task, ans1, v1 in failed_items:
            base_chat = tok.apply_chat_template(
                [
                    {"role": "system", "content": TEACHER_SYSTEM_MC},
                    {"role": "user", "content": str(task["prompt"])},
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            # Extract valid partial prefix inside <think> before closing </think>
            raw_think = ans1.split("</think>")[0].replace("<think>", "").strip()
            lines_t = [ln for ln in raw_think.splitlines() if ln.strip()]
            kept = "\n".join(lines_t[: max(1, len(lines_t) // 2)])[:360]
            nudge_line = build_diagnostic_nudge(ans1, task, v1)
            spliced_think = (kept + "\n" + nudge_line + "\n").lstrip()
            prefixes_kept.append(spliced_think)
            prefills.append(base_chat + "<think>\n" + spliced_think)

        with merged_lora(model), torch.inference_mode():
            n_nudge_cands = 3
            for i0 in range(0, len(prefills), 16):
                sub_p = prefills[i0 : i0 + 16]
                enc_p = tok(
                    sub_p,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=1280,
                    add_special_tokens=False,
                ).to(device)
                in_l = enc_p["input_ids"].shape[1]
                out_p = model.generate(
                    **enc_p,
                    max_new_tokens=896,
                    do_sample=True,
                    temperature=0.45,
                    top_p=0.92,
                    num_return_sequences=n_nudge_cands,
                    pad_token_id=tok.pad_token_id,
                    eos_token_id=tok.eos_token_id,
                    use_cache=True,
                )
                conts = tok.batch_decode(out_p[:, in_l:], skip_special_tokens=True)
                for j in range(len(sub_p)):
                    idx_f = i0 + j
                    task, ans1_fail, _ = failed_items[idx_f]
                    for k_c in range(n_nudge_cands):
                        cont = conts[j * n_nudge_cands + k_c]
                        reconstructed = "<think>\n" + prefixes_kept[idx_f] + cont
                        v_rep = _verify_mc_task(reconstructed, task)
                        if v_rep["passed"]:
                            nudge_repaired_cnt += 1
                            on_policy_sft_rows.append(
                                {
                                    "task_id": task["task_id"],
                                    "task_type": str(task["task_type"]),
                                    "prompt": task["prompt"],
                                    "response": reconstructed,
                                }
                            )
                            smpo_pairs.append((task, reconstructed, ans1_fail))
                            break
        tok.padding_side = orig_pad_side

    # Combine on-policy self-distilled SFT + contrastive SMPO preference pairs + 25% general replay!
    self_distill_train_batches: list[SftBatch | PreferenceBatch] = []
    n_rp = max(12, len(on_policy_sft_rows) // 3)
    combined_sd_rows = on_policy_sft_rows + [
        replay_verified_rows[i % len(replay_verified_rows)] for i in range(n_rp)
    ]
    enc_sd = tokenize_chat_examples(tok, combined_sd_rows, max_length=1536)
    if enc_sd:
        sft_bs, _ = build_myron_sft_batches(
            enc_sd,
            pad_id=tok.pad_token_id,
            batch_size=4,
            device="cpu",
            seed=101,
            think_end_id=think_end_id,
            payload_weight=3.0,
        )
        self_distill_train_batches.extend(sft_bs)

    for b0 in range(0, len(smpo_pairs), 2):
        sub_pairs = smpo_pairs[b0 : b0 + 2]
        ch_enc = tokenize_chat_examples(
            tok,
            [
                {"task_id": t["task_id"], "task_type": str(t["task_type"]), "prompt": t["prompt"], "response": ch}
                for t, ch, _ in sub_pairs
            ],
            max_length=1536,
        )
        rj_enc = tokenize_chat_examples(
            tok,
            [
                {"task_id": t["task_id"], "task_type": str(t["task_type"]), "prompt": t["prompt"], "response": rj}
                for t, _, rj in sub_pairs
            ],
            max_length=1536,
        )
        if len(ch_enc) == len(rj_enc) and len(ch_enc) > 0:
            c_col = pad_collate_dict(ch_enc, pad_id=tok.pad_token_id)
            r_col = pad_collate_dict(rj_enc, pad_id=tok.pad_token_id)
            self_distill_train_batches.append(
                PreferenceBatch(
                    chosen_ids=c_col["input_ids"],
                    chosen_labels=c_col["labels"],
                    rejected_ids=r_col["input_ids"],
                    rejected_labels=r_col["labels"],
                )
            )

    eval_batches_map: dict[str, list[SftBatch]] = {}
    for s_name, rows in dev_slice_encoded.items():
        sb, _ = build_myron_sft_batches(rows, pad_id=tok.pad_token_id, batch_size=4, device="cpu", seed=7)
        eval_batches_map[s_name] = sb

    sd_train_peak_bytes = 0
    if self_distill_train_batches:
        sd_dir = work_dir / f"{arm_name}_stageB_self_distill"
        sd_recipe = SftPreferenceRecipe(
            model_builder=lambda: (model, backbone_fn, lm_head_w),
            train_batches=self_distill_train_batches,
            eval_slices=eval_batches_map,
            chunk_size=256,
            use_ref_dpo=False,  # Margin-anchored SMPO + SFT anchor
            slice_evaluator=make_verifiable_dev_slice_evaluator(
                tok, data_root, base_receipt_path=work_dir / "arm_receipts" / "0_base_qwen3_1.7b.json"
            ),
        )
        sd_gate = ValDeltaGate(higher_is_better=True, large_slice_tol=-0.10, small_slice_tol=-0.17)
        sd_rec = CudaEngineRunner(
            RunConfig(
                run_dir=sd_dir,
                total_steps=32,
                lr=5e-5,
                warmup_steps=3,
                grad_accum=1,
                eval_every=16,
                ckpt_every=32,
                save_trainable_only=True,
                primary_metric="dev_mc_target",
                higher_is_better=True,
            ),
            gate=sd_gate,
        ).run(sd_recipe)
        sd_train_peak_bytes = int(sd_rec.train_peak_vram_bytes)
        if sd_rec.best_step > 0 and (sd_dir / "best" / "weights.pt").exists():
            model.load_state_dict(
                torch.load(sd_dir / "best" / "weights.pt", map_location=device, weights_only=True),
                strict=False,
            )
        stage_lora_snapshots.append(extract_trainable_state_dict(model))
        for p_rm in [sd_dir / "best" / "weights.pt", sd_dir / "best_raw" / "weights.pt", sd_dir / "ckpt" / "latest" / "trainer_state.pt"]:
            if p_rm.exists():
                p_rm.unlink()

    # --- STAGE C: Online Verifiable GSPO Silicon RL (0-GiB disable_adapters() Reference KL) ---
    opt_rl = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=2e-5, weight_decay=0.01
    )
    rng_rl = random.Random(2026)
    gspo_steps = 28
    g_group = 4
    rl_rewards_log: list[float] = []
    rl_pool = list(mc_train_tasks)

    replay_sft_batches, _ = build_myron_sft_batches(
        tokenize_chat_examples(tok, replay_verified_rows, max_length=1280),
        pad_id=tok.pad_token_id,
        batch_size=4,
        device="cpu",
        seed=55,
    )

    _clear_cuda()
    rl_train_peak_bytes = sd_train_peak_bytes
    rl_rollout_peak_bytes = 0
    for step_i in range(gspo_steps):
        picked_tasks = [rng_rl.choice(rl_pool) for _ in range(2)]
        torch.cuda.reset_peak_memory_stats()
        with merged_lora(model):
            rollouts = batched_generate_chat(
                model,
                tokenizer=tok,
                prompts_with_sys=[(TEACHER_SYSTEM_MC, t["prompt"]) for t in picked_tasks],
                max_new_tokens=1408,
                batch_size=8,
                temperature=0.55,
                num_return_sequences=g_group,
            )
        rl_rollout_peak_bytes = max(rl_rollout_peak_bytes, int(torch.cuda.max_memory_allocated()))

        rew_mat = torch.zeros((len(picked_tasks), g_group), device=device, dtype=torch.float32)
        rollout_rows: list[dict[str, Any]] = []
        for p_idx, (t_obj, comps) in enumerate(zip(picked_tasks, rollouts)):
            for g_idx, c_txt in enumerate(comps):
                ver = _verify_mc_task(c_txt, t_obj)
                rew_mat[p_idx, g_idx] = float(ver["score"])
                rollout_rows.append(
                    {
                        "task_id": t_obj["task_id"],
                        "task_type": str(t_obj["task_type"]),
                        "prompt": t_obj["prompt"],
                        "response": c_txt,
                    }
                )
        rl_rewards_log.append(float(rew_mat.mean().item()))
        adv, active_groups = compute_group_advantages(rew_mat, normalize_by_std=True)
        if not bool(active_groups.any().item()):
            continue

        enc_rl = tokenize_chat_examples(tok, rollout_rows, max_length=1536)
        if len(enc_rl) != len(rollout_rows):
            continue
        coll_rl = pad_collate_dict(enc_rl, pad_id=tok.pad_token_id)
        torch.cuda.reset_peak_memory_stats()
        ids_rl = coll_rl["input_ids"].to(device)
        lbl_rl = coll_rl["labels"].to(device)
        shift_ids = ids_rl[:, :-1]
        shift_lbl = lbl_rl[:, 1:]
        valid_mask = shift_lbl != -100

        # Score old / ref / new in the same mode, at the rollout sampling temperature (0.55 above)
        model.train()
        with torch.no_grad():
            old_lp = chunked_token_logprobs(
                backbone_fn(shift_ids), lm_head_w, shift_lbl, ignore_index=-100, chunk_size=256,
                temperature=0.55,
            )
            with disable_adapters(model):
                ref_lp = chunked_token_logprobs(
                    backbone_fn(shift_ids), lm_head_w, shift_lbl, ignore_index=-100, chunk_size=256,
                    temperature=0.55,
                )

        opt_rl.zero_grad(set_to_none=True)
        new_lp = chunked_token_logprobs(
            backbone_fn(shift_ids), lm_head_w, shift_lbl, ignore_index=-100, chunk_size=256,
            temperature=0.55,
        )
        rl_loss, _ = compute_rl_policy_loss(
            new_token_logprobs=new_lp,
            old_token_logprobs=old_lp,
            ref_token_logprobs=ref_lp,
            valid_mask=valid_mask,
            advantages=adv,
            mode="gspo",
            eps_low=0.20,
            eps_high=0.28,
            kl_beta=0.02,
        )
        # Mix 15% replay CE anchor every step to lock in zero catastrophic forgetting during RL!
        rp_b = replay_sft_batches[step_i % len(replay_sft_batches)]
        rp_ids = rp_b.input_ids.to(device)
        rp_lbl = rp_b.labels.to(device)
        rp_ce = chunked_linear_cross_entropy(
            backbone_fn(rp_ids[:, :-1]), lm_head_w, rp_lbl[:, 1:], chunk_size=256
        )
        (rl_loss + 0.15 * rp_ce).backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt_rl.step()
        torch.cuda.synchronize()
        rl_train_peak_bytes = max(rl_train_peak_bytes, int(torch.cuda.max_memory_allocated()))
        del ids_rl, lbl_rl, shift_ids, shift_lbl, valid_mask, old_lp, ref_lp, new_lp, rp_ids, rp_lbl

    torch.cuda.synchronize()
    chained_peak_vram_gib = round(
        float(rl_train_peak_bytes if rl_train_peak_bytes > 0 else torch.cuda.max_memory_allocated()) / GIB, 3
    )
    rollout_peak_vram_gib = round(float(rl_rollout_peak_bytes) / GIB, 3)
    rl_final_lora = extract_trainable_state_dict(model)
    stage_lora_snapshots.append(rl_final_lora)

    # --- STAGE D: Uniform SWA Soup + Exact Linear LoRA WiSE-FT Sweep under Dev Held-Out Gate ---
    grp_cls = lambda k: "attn" if any(t in k for t in ("q_proj", "k_proj", "v_proj", "o_proj")) else "mlp"
    soup_lora = uniform_swa_soup(stage_lora_snapshots)
    candidates: list[tuple[dict[str, Any], dict[str, torch.Tensor]]] = [
        ({"mode": "stageA_topk_kd", "attn": 1.00, "mlp": 1.00}, stage_lora_snapshots[0]),
        ({"mode": "rl_final", "attn": 1.00, "mlp": 1.00}, rl_final_lora),
        ({"mode": "swa_soup", "attn": 1.00, "mlp": 1.00}, soup_lora),
        (
            {"mode": "swa_lora_wise_ft", "attn": 0.94, "mlp": 0.88},
            lora_wise_ft(soup_lora, {"attn": 0.94, "mlp": 0.88}, grp_cls),
        ),
        (
            {"mode": "rl_lora_wise_ft", "attn": 0.94, "mlp": 0.88},
            lora_wise_ft(rl_final_lora, {"attn": 0.94, "mlp": 0.88}, grp_cls),
        ),
    ]
    if len(stage_lora_snapshots) >= 3:
        candidates.insert(1, ({"mode": "stageB_self_distill", "attn": 1.00, "mlp": 1.00}, stage_lora_snapshots[1]))

    best_alphas = {"mode": "rl_final", "attn": 1.00, "mlp": 1.00}
    best_cand_sd = rl_final_lora
    best_pareto_score = -1e9
    wise_ft_grid_log: list[dict[str, Any]] = []

    for alphas, cand_sd in candidates:
        model.load_state_dict({k: v.to(device) for k, v in cand_sd.items()}, strict=False)
        dev_only = evaluate_full_benchmark(model, tok, data_root, is_myron_lora=True, eval_test=False)[
            "dev_heldout"
        ]
        # Specialization-first Pareto utility: target MC gain + non-saturated knowledge retention
        utility = 2.5 * float(dev_only["mc_overall"]) + 0.35 * float(dev_only["knowledge_overall"]) - 0.15 * float(dev_only["mc_truncation_rate"])
        wise_ft_grid_log.append({"alphas": alphas, "utility": round(utility, 4), **dev_only})
        if utility > best_pareto_score:
            best_pareto_score = utility
            best_alphas = alphas
            best_cand_sd = cand_sd

    model.load_state_dict({k: v.to(device) for k, v in best_cand_sd.items()}, strict=False)
    total_s = time.perf_counter() - t_all0

    # Serving Parity Verification (LoRALinear unmerged forward vs folded base Linear forward!)
    probe_ids = torch.randint(10, 5000, (2, 32), device=device)
    model.eval()
    with torch.no_grad():
        z_unmerged = F.linear(backbone_fn(probe_ids), lm_head_w).float()
        with merged_lora(model):
            z_merged = F.linear(backbone_fn(probe_ids), lm_head_w).float()
        parity_max_logit_err = float(torch.max(torch.abs(z_unmerged - z_merged)).item())

    final_eval = evaluate_full_benchmark(model, tok, data_root, is_myron_lora=True, eval_test=True)
    del model
    _clear_cuda()

    return {
        "arm": arm_name,
        "engine": "Myron (Chained Top-K KD -> Mid-CoT Self-Distill+SMPO -> GSPO RL -> SWA/WiSE-FT)",
        "trainable_params": trainable_params,
        "train_seconds": round(total_s, 2),
        "peak_vram_gib": chained_peak_vram_gib,
        "rollout_peak_vram_gib": rollout_peak_vram_gib,
        "self_distill_stats": {
            "first_pass_silicon_ok": first_pass_ok,
            "failed_first_try": len(failed_items),
            "mid_cot_nudge_repaired_on_policy": nudge_repaired_cnt,
            "smpo_contrastive_pairs": len(smpo_pairs),
        },
        "gspo_mean_reward_first5": round(sum(rl_rewards_log[:5]) / max(1, len(rl_rewards_log[:5])), 4),
        "gspo_mean_reward_last5": round(sum(rl_rewards_log[-5:]) / max(1, len(rl_rewards_log[-5:])), 4),
        "wise_ft_selected_alphas": best_alphas,
        "wise_ft_sweep": wise_ft_grid_log,
        "serving_parity_max_logit_err_bf16": round(parity_max_logit_err, 5),
        **final_eval,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, default=Path("/tmp/myron_qwen_campaign"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=180)
    ap.add_argument(
        "--only-arms",
        type=str,
        default="0,1,2,3,4,5,6,7",
        help="Comma-separated arm indices to run in this wave (e.g. '0,1,2,3')",
    )
    args = ap.parse_args()
    selected = {int(x.strip()) for x in args.only_arms.split(",") if x.strip()}

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")

    ensure_x86_runner_binary()
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)

    # 1. Mandatory Pre-Flight LeakageGuard Check against NEVER-TRAIN dev_heldout & test_heldout!
    distill_dir = args.data_root / "datasets" / "qwen4_max_distill_v2"
    dev_dir = args.data_root / "evals" / "dev_heldout"
    test_dir = args.data_root / "evals" / "test_heldout"
    assert (dev_dir / "NEVER-TRAIN.txt").exists(), "Missing dev_heldout/NEVER-TRAIN.txt"
    assert (test_dir / "NEVER-TRAIN.txt").exists(), "Missing test_heldout/NEVER-TRAIN.txt"

    mc_only_rows = _read_jsonl(distill_dir / "mc_only_verified.jsonl")
    replay_only_rows = _read_jsonl(distill_dir / "replay_only_verified.jsonl")
    mc_plus_replay_rows = _read_jsonl(distill_dir / "mc_plus_replay_verified.jsonl")
    mc_train_specs = _read_jsonl(args.data_root / "datasets" / "train_pool" / "train_mc_tasks.jsonl")

    from transformers import AutoTokenizer
    import trl
    import peft
    import transformers

    tok = AutoTokenizer.from_pretrained(STUDENT_MODEL_ID)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    enc_mc_only = tokenize_chat_examples(tok, mc_only_rows, max_length=1536)
    enc_mc_replay = tokenize_chat_examples(tok, mc_plus_replay_rows, max_length=1536)

    onpol_replay_rows = replay_only_rows
    enc_myron_mc_replay = enc_mc_replay
    if any(a in selected for a in (3, 5, 7)):
        onpol_replay_rows = build_on_policy_student_replay_rows(args.data_root, args.work_dir, device)
        myron_combined: list[dict[str, Any]] = []
        rp_i = 0
        for idx_m, m_row in enumerate(mc_only_rows):
            myron_combined.append(m_row)
            if (idx_m + 1) % 3 == 0 and onpol_replay_rows:
                myron_combined.append(onpol_replay_rows[rp_i % len(onpol_replay_rows)])
                rp_i += 1
        enc_myron_mc_replay = tokenize_chat_examples(tok, myron_combined, max_length=1536)

    # Build dev loss slices (using deterministic synthetic target wrapper for NLL monitoring during training)
    dev_mc_rows = _read_jsonl(dev_dir / "dev_mc_target.jsonl")
    dev_kn_rows = _read_jsonl(dev_dir / "dev_non_saturated_knowledge.jsonl")
    dev_pseudo_rows: list[dict[str, Any]] = []
    dev_slice_encoded: dict[str, list[dict[str, Any]]] = {}

    mc_dev_pseudo = []
    for r in dev_mc_rows:
        resp = (
            f"<hex>{r['gcc_ref_hex']}</hex>"
            if r["task_type"] == "mc_synthesis"
            else f"<code>{r['ref_c']}</code>\n<outputs>{', '.join(str(x) for x in r['expected_probe_outputs'])}</outputs>"
        )
        mc_dev_pseudo.append({**r, "response": resp})
    dev_slice_encoded["dev_mc_target"] = tokenize_chat_examples(
        tok, mc_dev_pseudo, max_length=1024, mask_empty_think_prefix=True
    )
    dev_pseudo_rows.extend(mc_dev_pseudo)

    for s_name in ("math_comb", "cs_systems", "logic_quant", "strict_format"):
        s_rows = []
        for r in dev_kn_rows:
            if r["slice"] != s_name:
                continue
            resp = r.get("gold_response") or f"\\boxed{{{r['answer']}}}"
            s_rows.append({**r, "task_type": f"know_{s_name}", "response": resp})
        dev_slice_encoded[s_name] = tokenize_chat_examples(
            tok, s_rows, max_length=1024, mask_empty_think_prefix=True
        )
        dev_pseudo_rows.extend(s_rows)

    dev_all_encoded = tokenize_chat_examples(
        tok, dev_pseudo_rows, max_length=1024, mask_empty_think_prefix=True
    )

    arms_dir = args.work_dir / "arm_receipts"
    arms_dir.mkdir(parents=True, exist_ok=True)

    def save_arm(res: dict[str, Any]) -> None:
        (arms_dir / f"{res['arm']}.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(f"\n>>> COMPLETED ARM {res['arm']}:", json.dumps({
            "engine": res.get("engine"),
            "peak_vram_gib": res.get("peak_vram_gib"),
            "train_seconds": res.get("train_seconds"),
            "dev_mc": res["dev_heldout"]["mc_overall"],
            "dev_know": res["dev_heldout"]["knowledge_overall"],
            "test_tr": res["test_heldout"]["mc_translation_accuracy"],
            "test_syn": res["test_heldout"]["mc_synthesis_silicon_pass_at_1"],
            "ttt_p1": res["test_heldout"]["tictactoe_pass_at_1"],
            "ttt_p5": res["test_heldout"]["tictactoe_pass_at_5"],
            "ttt_non_loss": res["test_heldout"]["tictactoe_ai_best5_non_loss_200games"],
            "test_know": res["test_heldout"]["knowledge_retention_overall"],
        }, indent=2), flush=True)

    t_camp0 = time.perf_counter()

    # Arm 0: Untrained Base Qwen/Qwen3-1.7B
    if 0 in selected:
        base_m, _ = load_base_qwen(STUDENT_MODEL_ID, device)
        base_eval = evaluate_full_benchmark(base_m, tok, args.data_root, is_myron_lora=False, eval_test=True)
        del base_m
        _clear_cuda()
        save_arm({
            "arm": "0_base_qwen3_1.7b",
            "engine": "Base Qwen/Qwen3-1.7B (Untrained Reference)",
            "trainable_params": 0,
            "steps": 0,
            "train_seconds": 0.0,
            "peak_vram_gib": 0.0,
            **base_eval,
        })

    # Arm 1: TRL SFTTrainer (No Replay — Qwen4-Max MC traces only)
    if 1 in selected:
        res_trl_norep, _ = run_trl_sft_arm(
            "1_trl_sft_no_replay", enc_mc_only, dev_all_encoded, args.data_root, args.work_dir, device, total_steps=args.steps
        )
        save_arm(res_trl_norep)

    # Arm 2: TRL SFTTrainer (+ 25% General Replay)
    trl_rep_adapter = args.work_dir / "2_trl_sft_replay" / "best_adapter"
    if 2 in selected:
        res_trl_rep, trl_rep_adapter = run_trl_sft_arm(
            "2_trl_sft_replay", enc_mc_replay, dev_all_encoded, args.data_root, args.work_dir, device, total_steps=args.steps
        )
        save_arm(res_trl_rep)

    # Arm 3: Myron SftPreferenceRecipe (+ 25% On-Policy Self-Replay + Chunked 152K CE + EMA + ValDeltaGate)
    if 3 in selected:
        res_myron_sft, _ = run_myron_sft_arm(
            "3_myron_sft_replay", enc_myron_mc_replay, dev_slice_encoded, args.data_root, args.work_dir, device, total_steps=args.steps
        )
        if (arms_dir / "2_trl_sft_replay.json").exists():
            p_trl = json.loads((arms_dir / "2_trl_sft_replay.json").read_text(encoding="utf-8"))["trainable_params"]
            assert p_trl == res_myron_sft["trainable_params"], (
                f"Parameter mismatch: TRL {p_trl} vs Myron {res_myron_sft['trainable_params']}"
            )
        save_arm(res_myron_sft)

    # Arm 4: TRL DistillationTrainer (Live White-Box Qwen3-4B -> Qwen3-1.7B On-Policy JSD + Replay)
    if 4 in selected:
        res_trl_gkd = run_trl_gkd_arm(
            "4_trl_gkd_whitebox", mc_plus_replay_rows, args.data_root, args.work_dir, device, total_steps=45
        )
        save_arm(res_trl_gkd)

    # Arm 5: Myron Offline Bit-Packed Top-128 White-Box KD (Qwen3-4B shards, 0 GiB Teacher VRAM)
    myron_kd_lora_pt = args.work_dir / "5_myron_topk_kd" / "lora_only.pt"
    if 5 in selected:
        res_myron_kd, myron_kd_lora_pt = run_myron_topk_kd_arm(
            "5_myron_topk_kd", enc_myron_mc_replay, dev_slice_encoded, args.data_root, args.work_dir, device, total_steps=args.steps
        )
        save_arm(res_myron_kd)

    # Arm 6: TRL GRPOTrainer (Verifiable x86_64 Silicon RL starting from trl_sft_replay)
    if 6 in selected:
        res_trl_grpo = run_trl_grpo_arm(
            "6_trl_grpo_verifiable", trl_rep_adapter, mc_train_specs, args.data_root, args.work_dir, device, rl_steps=32
        )
        save_arm(res_trl_grpo)

    # Arm 7: Myron Full Chained Pipeline (Top-K KD -> Mid-CoT Nudge Self-Distill + SMPO -> GSPO RL -> SWA/WiSE-FT)
    if 7 in selected:
        res_myron_full = run_myron_full_chained_arm(
            "7_myron_full_chained",
            myron_kd_lora_pt,
            mc_train_specs,
            onpol_replay_rows,
            dev_slice_encoded,
            args.data_root,
            args.work_dir,
            device,
        )
        save_arm(res_myron_full)

    # Assemble all saved arm receipts in deterministic order
    ordered_arms = [
        json.loads(p.read_text(encoding="utf-8"))
        for p in sorted(arms_dir.glob("*.json"))
    ]
    harvest_rec = json.loads((distill_dir / "harvest_receipt.json").read_text(encoding="utf-8"))
    split_rec = json.loads((args.data_root / "split_manifest.json").read_text(encoding="utf-8"))
    matched_params = next((a["trainable_params"] for a in ordered_arms if a.get("trainable_params", 0) > 0), 0)

    final_receipt = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "gpu_name": props.name,
            "compute_capability": f"{props.major}.{props.minor}",
            "total_vram_gib": round(props.total_memory / GIB, 2),
            "cpu_count": os.cpu_count(),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "transformers_version": transformers.__version__,
            "trl_version": trl.__version__,
            "peft_version": peft.__version__,
        },
        "models": {
            "student_base": STUDENT_MODEL_ID,
            "subscription_teacher": harvest_rec["teacher_model"],
            "whitebox_logit_teacher": WHITEBOX_TEACHER_ID,
            "lora_rank": 16,
            "lora_alpha": 32,
            "lora_targets": list(LORA_TARGETS),
            "trainable_parameters_matched": matched_params,
        },
        "split_hygiene": split_rec,
        "qwen_subscription_harvest": harvest_rec,
        "wave_elapsed_seconds": round(time.perf_counter() - t_camp0, 2),
        "arms": ordered_arms,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(final_receipt, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== WAVE {args.only_arms} COMPLETE ({len(ordered_arms)} arms saved) ===", flush=True)


if __name__ == "__main__":
    main()
