"""Command-line interface and 1-call turnkey API (`myron` / `torchrun -m myron.cli`)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from myron.contracts.leak_guard import AuditReceipt, LeakageGuard
from myron.contracts.val_delta import ValDeltaGate
from myron.protocol import RunConfig, StageReceipt

_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def _extract_row_prompt(r: Mapping[str, Any]) -> str:
    txt = str(r.get("prompt") or r.get("instruction") or r.get("text") or "")
    if not txt and "messages" in r:
        txt = " ".join(str(m.get("content", "")) for m in r["messages"] if m.get("role") == "user")
    return txt


def run_leak_audit(
    train_paths: Sequence[str | Path],
    eval_paths: Sequence[str | Path],
    *,
    shingle_k: int = 12,
    audit_field: str | None = None,
    hex_shingle_k: int = 24,
    boilerplate_min_eval_df: int = 4,
) -> AuditReceipt:
    """Audit training JSONL files against held-out evaluation JSONL files (`0` shingle/exact/group overlap required).

    - Full rendered prompts are always checked for exact normalized collisions and `group_id` overlap.
    - When rows carry `audit_field` / `audit_text` / `spec_text`, 12-word semantic shingling runs on that clean
      problem specification (avoiding false-positive boundary shingles across shared system/ABI prompt templates),
      and `raw_hex` payloads are audited with `hex_shingle_k` (`24`-byte `.text` blocks).
    - For plain-prompt eval sets (`>= 8` rows), ubiquitous formatting instructions repeated verbatim across
      `>= boilerplate_min_eval_df` distinct eval items are excluded from shingle bans while remaining in exact-match bans.
    """
    from collections import Counter

    from myron.contracts.leak_guard import normalize_text, word_shingles
    from myron.data import load_jsonl_rows

    eval_rows: list[dict[str, Any]] = []
    never_train_in_train = False
    for ep in eval_paths:
        eval_rows.extend(load_jsonl_rows(Path(ep)))

    exact_guard = LeakageGuard(shingle_k=shingle_k)
    sem_shingle_df: Counter[bytes] = Counter()
    eval_sem_texts: list[tuple[str, str | None, bool]] = []
    hex_guard = LeakageGuard(shingle_k=hex_shingle_k)

    for r in eval_rows:
        full_txt = _extract_row_prompt(r)
        grp = str(r.get("group_id") or r.get("task_id") or r.get("id") or "").strip() or None
        if full_txt:
            norm_full = normalize_text(full_txt)
            if norm_full:
                exact_guard._banned_exact.add(norm_full)
        if grp:
            exact_guard._banned_groups.add(grp)

        raw_hex = str(r.get("raw_hex") or r.get("gcc_ref_hex") or "").strip()
        if raw_hex:
            hex_guard.register_held_out_text(raw_hex, group_id=grp)

        explicit_sem = (
            str(r.get(audit_field) or "").strip()
            if audit_field
            else str(r.get("audit_text") or r.get("spec_text") or "").strip()
        )
        if explicit_sem:
            eval_sem_texts.append((explicit_sem, grp, True))
        elif not raw_hex and full_txt:
            eval_sem_texts.append((full_txt, grp, False))
            for g in word_shingles(full_txt, shingle_k):
                sem_shingle_df[g] += 1

    plain_eval_count = sum(1 for _, _, is_exp in eval_sem_texts if not is_exp)
    df_cap = max(boilerplate_min_eval_df, int(0.20 * plain_eval_count)) if plain_eval_count >= 8 else 10**9

    sem_guard = LeakageGuard(shingle_k=shingle_k)
    for sem_txt, grp, is_explicit in eval_sem_texts:
        norm = normalize_text(sem_txt)
        if norm:
            sem_guard._banned_exact.add(norm)
            for g in word_shingles(sem_txt, shingle_k):
                if is_explicit or sem_shingle_df[g] < df_cap:
                    sem_guard._banned_shingles.add(g)
        if grp:
            sem_guard._banned_groups.add(grp)

    total_rows = 0
    group_overlap = 0
    shingle_hits = 0
    exact_hits = 0
    nonspeech_hits = 0

    for tp in train_paths:
        tp_path = Path(tp)
        if (tp_path.parent / "NEVER-TRAIN.txt").exists():
            never_train_in_train = True
        for r in load_jsonl_rows(tp_path):
            total_rows += 1
            if r.get("is_nonspeech", False) and _extract_row_prompt(r).strip():
                nonspeech_hits += 1
                continue
            grp = str(r.get("group_id") or r.get("task_id") or "").strip()
            if grp and grp in exact_guard._banned_groups:
                group_overlap += 1

            full_txt = _extract_row_prompt(r)
            if full_txt and normalize_text(full_txt) in exact_guard._banned_exact:
                exact_hits += 1

            raw_hex = str(r.get("raw_hex") or "").strip()
            hex_sh_hit = False
            if raw_hex:
                ex_h, sh_h = hex_guard.is_text_leaked(raw_hex)
                if ex_h:
                    exact_hits += 1
                if sh_h:
                    hex_sh_hit = True

            explicit_sem = (
                str(r.get(audit_field) or "").strip()
                if audit_field
                else str(r.get("audit_text") or r.get("spec_text") or "").strip()
            )
            sem_sh_hit = False
            if explicit_sem:
                ex_s, sh_s = sem_guard.is_text_leaked(explicit_sem)
                if ex_s:
                    exact_hits += 1
                sem_sh_hit = sh_s
            elif not raw_hex and full_txt:
                _, sem_sh_hit = sem_guard.is_text_leaked(full_txt)

            if sem_sh_hit or hex_sh_hit:
                shingle_hits += 1

    passed = (
        not never_train_in_train
        and group_overlap == 0
        and shingle_hits == 0
        and exact_hits == 0
        and nonspeech_hits == 0
    )
    return AuditReceipt(
        passed=passed,
        total_rows=total_rows,
        train_val_group_overlap=group_overlap,
        shingle_hits=shingle_hits,
        exact_text_hits=exact_hits,
        pcm_md5_hits=0,
        nonspeech_nonempty_hits=nonspeech_hits,
        never_train_marker_found=never_train_in_train,
        disallowed_licenses={},
    )


def train_causal_lm(
    model_or_id: str | Path | torch.nn.Module,
    *,
    out_dir: str | Path,
    mode: str = "sft",
    train_jsonl: str | Path | Sequence[Mapping[str, Any]] | None = None,
    shard_dir: str | Path | None = None,
    eval_jsonl: str | Path | Sequence[Mapping[str, Any]] | None = None,
    tokenizer: Any | None = None,
    lora_r: int = 16,
    lora_alpha: float = 32.0,
    lora_targets: Sequence[str] | str = "all-linear",
    use_rslora: bool = False,
    use_dora: bool = False,
    total_steps: int = 200,
    lr: float = 1.5e-4,
    warmup_steps: int | None = None,
    weight_decay: float = 0.01,
    batch_size: int = 4,
    grad_accum: int = 2,
    max_length: int = 2048,
    chunk_size: int = 512,
    payload_weight: float = 1.0,
    alpha_kl: float = 0.5,
    target_think_alpha: float | None = None,
    target_payload_alpha: float | None = None,
    replay_alpha: float | None = None,
    use_ref_dpo: bool = False,
    ema_decay: float = 0.90,
    eval_every: int | None = None,
    ckpt_every: int | None = None,
    primary_metric: str = "primary",
    large_slice_tol: float = -0.015,
    small_slice_tol: float = -0.025,
    eval_cot_stub: bool = False,
    export_peft_dir: str | Path | None = None,
    wise_ft_attn_alpha: float | None = None,
    wise_ft_mlp_alpha: float | None = None,
    dtype: torch.dtype = torch.bfloat16,
    gradient_checkpointing: bool = True,
    seed: int = 42,
) -> tuple[StageReceipt, Path | None]:
    """One-call turnkey training & distillation pipeline for any HuggingFace CausalLM (1 GPU or `torchrun` multi-GPU)."""
    from myron.backends.torch_cuda.dist import DistContext
    from myron.backends.torch_cuda.runner import CudaEngineRunner
    from myron.data import (
        build_eval_slices,
        build_preference_batches,
        build_sft_batches,
        load_offline_topk_batches,
    )
    from myron.hf import merge_peft_wise_ft, wrap_hf_causal_lm
    from myron.recipes.distill_offline import OfflineTopKDistillRecipe
    from myron.recipes.sft_pref import SftPreferenceRecipe

    run_path = Path(out_dir)
    if eval_jsonl is not None and train_jsonl is not None and isinstance(train_jsonl, (str, Path)) and isinstance(eval_jsonl, (str, Path)):
        audit = run_leak_audit([train_jsonl], [eval_jsonl])
        if not audit.passed:
            raise RuntimeError(
                f"Pre-flight LeakageGuard blocked training: exact_hits={audit.exact_text_hits}, "
                f"shingle_hits={audit.shingle_hits}, group_overlap={audit.train_val_group_overlap}"
            )

    dctx = DistContext.detect_and_init()
    try:
        wrapped = wrap_hf_causal_lm(
            model_or_id,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            lora_targets=lora_targets,
            use_rslora=use_rslora,
            use_dora=use_dora,
            dtype=dtype,
            device=dctx.device,
            gradient_checkpointing=gradient_checkpointing,
            load_tokenizer=(tokenizer is None and isinstance(model_or_id, (str, Path))),
        )
        tok = tokenizer if tokenizer is not None else wrapped.tokenizer
        if tok is None:
            raise ValueError("tokenizer is required when passing an in-memory nn.Module to train_causal_lm")

        eval_slices = (
            build_eval_slices(
                tok,
                eval_jsonl,
                batch_size=batch_size,
                max_length=max_length,
                eval_cot_stub=eval_cot_stub,
            )
            if eval_jsonl is not None
            else {}
        )

        mode_norm = mode.strip().lower()
        if mode_norm == "sft":
            if train_jsonl is None:
                raise ValueError("mode='sft' requires train_jsonl")
            train_batches = build_sft_batches(
                tok,
                train_jsonl,
                batch_size=batch_size,
                max_length=max_length,
                payload_weight=payload_weight,
                world_size=dctx.world_size,
                seed=seed,
            )
            recipe: Any = SftPreferenceRecipe(
                model_builder=wrapped.as_builder(),
                train_batches=train_batches,
                eval_slices=eval_slices,
                chunk_size=chunk_size,
            )
        elif mode_norm in ("smpo", "dpo", "pref"):
            if train_jsonl is None:
                raise ValueError(f"mode='{mode}' requires train_jsonl")
            pref_batches = build_preference_batches(
                tok, train_jsonl, batch_size=max(1, batch_size // 2), max_length=max_length
            )
            recipe = SftPreferenceRecipe(
                model_builder=wrapped.as_builder(),
                train_batches=pref_batches,
                eval_slices=eval_slices,
                chunk_size=chunk_size,
                use_ref_dpo=(mode_norm == "dpo" or use_ref_dpo),
            )
        elif mode_norm in ("topk_kd", "kd", "distill"):
            if shard_dir is None:
                raise ValueError("mode='topk_kd' requires shard_dir (created via capture_topk_shards / `myron capture-topk`)")
            t_th = alpha_kl if target_think_alpha is None else target_think_alpha
            t_pl = alpha_kl if target_payload_alpha is None else target_payload_alpha
            r_al = alpha_kl if replay_alpha is None else replay_alpha
            kd_batches = load_offline_topk_batches(
                shard_dir,
                tokenizer=tok,
                payload_weight=payload_weight,
                target_think_alpha=t_th,
                target_payload_alpha=t_pl,
                replay_alpha=r_al,
            )
            recipe = OfflineTopKDistillRecipe(
                model_builder=wrapped.as_builder(),
                train_batches=kd_batches,
                eval_slices=eval_slices,
                alpha_kl=alpha_kl,
                chunk_size=chunk_size,
            )
        else:
            raise ValueError(f"Unsupported training mode '{mode}'. Choose from: sft, smpo, dpo, topk_kd")

        ev_every = eval_every if eval_every is not None else (max(10, total_steps // 2) if eval_slices else 0)
        ck_every = ckpt_every if ckpt_every is not None else max(10, total_steps // 2)
        cfg = RunConfig(
            run_dir=run_path,
            total_steps=total_steps,
            lr=lr,
            warmup_steps=warmup_steps if warmup_steps is not None else max(1, total_steps // 10),
            weight_decay=weight_decay,
            grad_accum=grad_accum,
            eval_every=ev_every,
            ckpt_every=ck_every,
            ema_decay=ema_decay,
            save_trainable_only=True,
            seed=seed,
            primary_metric=primary_metric,
            higher_is_better=True,
        )
        gate = ValDeltaGate(
            higher_is_better=True,
            large_slice_tol=large_slice_tol,
            small_slice_tol=small_slice_tol,
        )
        runner = CudaEngineRunner(cfg, gate=gate)
        receipt = runner.run(recipe)

        exported_peft: Path | None = None
        peft_dest = Path(export_peft_dir) if export_peft_dir is not None else (run_path / "peft_adapter")
        if dctx.is_main:
            # Load ValDeltaGate promoted `best/weights.pt` if promoted after step 0;
            # if held at step 0, prefer `best_raw/weights.pt` over arbitrary final step and record provenance.
            best_pt = run_path / "best" / "weights.pt"
            raw_pt = run_path / "best_raw" / "weights.pt"
            ckpt_source = "final_step"
            if receipt.best_step > 0 and best_pt.exists():
                best_sd = torch.load(best_pt, map_location=dctx.device, weights_only=True)
                wrapped.model.load_state_dict(best_sd, strict=False)
                ckpt_source = "val_delta_best"
            elif eval_slices and raw_pt.exists():
                raw_sd = torch.load(raw_pt, map_location=dctx.device, weights_only=True)
                wrapped.model.load_state_dict(raw_sd, strict=False)
                ckpt_source = "best_raw_val_delta_held"
            exported_peft = wrapped.save_peft_pretrained(peft_dest)
            if wise_ft_attn_alpha is not None or wise_ft_mlp_alpha is not None:
                a_at = 1.0 if wise_ft_attn_alpha is None else float(wise_ft_attn_alpha)
                a_ml = 1.0 if wise_ft_mlp_alpha is None else float(wise_ft_mlp_alpha)
                raw_peft = run_path / "peft_adapter_raw"
                if raw_peft.exists():
                    import shutil

                    shutil.rmtree(raw_peft)
                exported_peft.rename(raw_peft)
                exported_peft = merge_peft_wise_ft([raw_peft], peft_dest, attn_alpha=a_at, mlp_alpha=a_ml)
            (run_path / "stage_receipt.json").write_text(
                json.dumps(
                    {
                        **dataclasses.asdict(receipt),
                        "mode": mode_norm,
                        "world_size": dctx.world_size,
                        "trainable_params": wrapped.trainable_params,
                        "split_parity_max_err": wrapped.split_parity_max_err,
                        "exported_checkpoint_source": ckpt_source,
                        "peft_adapter_dir": str(exported_peft),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        dctx.barrier()
        return receipt, peft_dest
    finally:
        dctx.cleanup()


def _cmd_audit_leak(args: argparse.Namespace) -> int:
    rec = run_leak_audit(
        args.train_jsonl,
        args.eval_jsonl,
        shingle_k=args.shingle_k,
        audit_field=(args.audit_field or None),
    )
    out = dataclasses.asdict(rec)
    print(json.dumps(out, indent=2))
    return 0 if rec.passed else 2


def _cmd_capture_topk(args: argparse.Namespace) -> int:
    from transformers import AutoTokenizer

    from myron.data import capture_topk_shards

    tok_id = args.tokenizer or args.teacher
    tok = AutoTokenizer.from_pretrained(tok_id)
    if tok.pad_token_id is None and tok.eos_token_id is not None:
        tok.pad_token_id = tok.eos_token_id
    dt = torch.float32 if args.dtype == "fp32" else (torch.float16 if args.dtype == "fp16" else torch.bfloat16)
    rec = capture_topk_shards(
        args.teacher,
        tok,
        args.train_jsonl,
        args.shard_dir,
        top_k=args.top_k,
        batch_size=args.batch_size,
        max_length=args.max_length,
        world_size=args.world_size,
        dtype=dt,
    )
    out = {**dataclasses.asdict(rec), "shard_dir": str(rec.shard_dir)}
    print(json.dumps(out, indent=2))
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    dt = torch.float32 if args.dtype == "fp32" else (torch.float16 if args.dtype == "fp16" else torch.bfloat16)
    targets: Sequence[str] | str = (
        "all-linear"
        if args.lora_targets.strip() == "all-linear"
        else tuple(x.strip() for x in args.lora_targets.split(",") if x.strip())
    )
    rec, peft_dir = train_causal_lm(
        args.model,
        out_dir=args.out_dir,
        mode=args.mode,
        train_jsonl=args.train_jsonl,
        shard_dir=args.shard_dir,
        eval_jsonl=args.eval_jsonl,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_targets=targets,
        use_rslora=args.use_rslora,
        use_dora=args.use_dora,
        total_steps=args.steps,
        lr=args.lr,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        max_length=args.max_length,
        chunk_size=args.chunk_size,
        payload_weight=args.payload_weight,
        alpha_kl=args.alpha_kl,
        target_think_alpha=args.target_think_alpha,
        target_payload_alpha=args.target_payload_alpha,
        replay_alpha=args.replay_alpha,
        ema_decay=args.ema_decay,
        eval_every=args.eval_every,
        ckpt_every=args.ckpt_every,
        primary_metric=args.primary_metric,
        large_slice_tol=args.large_slice_tol,
        small_slice_tol=args.small_slice_tol,
        eval_cot_stub=args.eval_cot_stub,
        export_peft_dir=args.export_peft,
        wise_ft_attn_alpha=args.wise_ft_attn,
        wise_ft_mlp_alpha=args.wise_ft_mlp,
        dtype=dt,
        gradient_checkpointing=not args.no_grad_ckpt,
        seed=args.seed,
    )
    if int(os.environ.get("RANK", "0")) == 0:
        print(
            json.dumps(
                {
                    **dataclasses.asdict(rec),
                    "peft_adapter_dir": str(peft_dir),
                },
                indent=2,
            )
        )
    return 0


def _cmd_wise_ft(args: argparse.Namespace) -> int:
    from myron.hf import merge_peft_wise_ft

    dest = merge_peft_wise_ft(
        args.adapters,
        args.out_dir,
        attn_alpha=args.attn_alpha,
        mlp_alpha=args.mlp_alpha,
    )
    print(json.dumps({"merged_peft_dir": str(dest), "attn_alpha": args.attn_alpha, "mlp_alpha": args.mlp_alpha}, indent=2))
    return 0


def _cmd_harvest(args: argparse.Namespace) -> int:
    from myron.data import load_jsonl_rows
    from myron.harvester import (
        HarvestItemSpec,
        HarvestPolicyConfig,
        OpenAICompatibleHarvestClient,
        QwenSubscriptionTokenProvider,
        TokenBucketGovernor,
        VerifiedDistillHarvester,
    )

    if args.qwen_subscription:
        provider = QwenSubscriptionTokenProvider()
        base_url = args.base_url or "https://api.qwen.ai/compatible-mode/v1"
        api_key: Any = provider.get_token
    else:
        base_url = args.base_url or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
        key_val = os.environ.get(args.api_key_env, "")
        if not key_val:
            raise RuntimeError(f"Environment variable {args.api_key_env} is empty")
        api_key = key_val

    models = [m.strip() for m in args.model.split(",") if m.strip()]
    gov = TokenBucketGovernor(rpm_limit=args.rpm_limit, tpm_limit=args.tpm_limit)
    client = OpenAICompatibleHarvestClient(base_url=base_url, api_key=api_key, model=models, governor=gov)

    rows = load_jsonl_rows(args.input_jsonl)
    specs = [
        HarvestItemSpec(
            task_id=str(r.get("id") or r.get("task_id") or f"item_{i:05d}"),
            task_type=str(r.get("task_type") or "general"),
            system_prompt=str(r.get("system") or args.system_prompt),
            user_prompt=str(r["prompt"]),
            meta=r,
        )
        for i, r in enumerate(rows)
    ]

    def _verifier(spec: HarvestItemSpec, resp: str) -> tuple[bool, Mapping[str, Any]]:
        if not resp.strip():
            return False, {"reason": "empty"}
        if args.boxed_exact and "answer" in spec.meta:
            tail = resp.split("</think>")[-1]
            boxes = _BOXED_RE.findall(tail)
            if not boxes:
                return False, {"reason": "missing_boxed"}
            got = boxes[-1].strip().lower().replace(",", "").replace(" ", "")
            exp = str(spec.meta["answer"]).strip().lower().replace(",", "").replace(" ", "")
            return (got == exp), {"got": got, "expected": exp}
        return True, {"reason": "non_empty"}

    def _diag(spec: HarvestItemSpec, _resp: str, info: Mapping[str, Any]) -> str:
        return f"Verification failed ({info.get('reason', 'mismatch')}). Re-verify step by step and emit the exact required format."

    comp_models = tuple(m.strip() for m in args.compaction_models.split(",") if m.strip())
    policy = HarvestPolicyConfig(
        max_concurrency=args.concurrency,
        max_turns=args.max_turns,
        thinking_budget_tokens=args.thinking_budget,
        compaction_models=comp_models,
        live_status_path=Path(args.status_file) if args.status_file else None,
        control_path=Path(args.control_file) if args.control_file else None,
    )
    harvester = VerifiedDistillHarvester(client=client, verifier_fn=_verifier, diagnostic_fn=_diag, policy=policy)
    out_p = Path(args.output_jsonl)
    traces, rec = harvester.harvest(specs, cache_jsonl=out_p.with_suffix(".cache.jsonl"))
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for tr in traces:
            if tr.verified:
                f.write(
                    json.dumps(
                        {
                            "id": tr.task_id,
                            "task_type": tr.task_type,
                            "prompt": tr.prompt,
                            "response": tr.response,
                            "teacher_model": tr.teacher_model,
                            "provenance": tr.provenance,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    print(json.dumps(dataclasses.asdict(rec), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="myron",
        description="myron: Dual-backend (PyTorch CUDA + Apple MLX) post-training & distillation engine",
    )
    sub = p.add_subparsers(dest="command", required=True)

    # 1. audit-leak
    p_leak = sub.add_parser("audit-leak", help="Run LeakageGuard shingle/exact/group check against held-out evals")
    p_leak.add_argument("--train-jsonl", nargs="+", required=True)
    p_leak.add_argument("--eval-jsonl", nargs="+", required=True)
    p_leak.add_argument("--shingle-k", type=int, default=12)
    p_leak.add_argument("--audit-field", default="", help="Optional semantic content field (e.g. spec_text / audit_text)")
    p_leak.set_defaults(func=_cmd_audit_leak)

    # 2. capture-topk
    p_cap = sub.add_parser("capture-topk", help="Capture bit-packed Top-K white-box teacher shards (~580x-985x compression)")
    p_cap.add_argument("--teacher", required=True, help="HuggingFace teacher model ID or local path")
    p_cap.add_argument("--tokenizer", default="", help="Optional tokenizer ID (defaults to --teacher)")
    p_cap.add_argument("--train-jsonl", required=True, help="Input chat JSONL (`messages` or `prompt`/`response`)")
    p_cap.add_argument("--shard-dir", required=True, help="Output directory for bit-packed safetensors shards")
    p_cap.add_argument("--top-k", type=int, default=128)
    p_cap.add_argument("--batch-size", type=int, default=4)
    p_cap.add_argument("--max-length", type=int, default=2048)
    p_cap.add_argument("--world-size", type=int, default=1, help="Target student GPU world_size for length-matched grouping")
    p_cap.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    p_cap.set_defaults(func=_cmd_capture_topk)

    # 3. train
    p_tr = sub.add_parser("train", help="Train LoRA/RsLoRA/DoRA via SFT, SMPO/DPO, or 0-GiB-teacher Top-K KD (1 GPU or torchrun)")
    p_tr.add_argument("--model", required=True, help="HuggingFace student model ID or local path")
    p_tr.add_argument("--out-dir", required=True, help="Run directory for logs, checkpoints, and exported PEFT adapter")
    p_tr.add_argument("--mode", choices=("sft", "smpo", "dpo", "topk_kd"), default="sft")
    p_tr.add_argument("--train-jsonl", default=None, help="Training JSONL (required for sft/smpo/dpo)")
    p_tr.add_argument("--shard-dir", default=None, help="Bit-packed Top-K shard dir (required for topk_kd)")
    p_tr.add_argument("--eval-jsonl", default=None, help="Optional multi-slice validation JSONL (`slice` field activates ValDeltaGate)")
    p_tr.add_argument("--lora-r", type=int, default=16)
    p_tr.add_argument("--lora-alpha", type=float, default=32.0)
    p_tr.add_argument("--lora-targets", default="all-linear", help="'all-linear' or comma-separated projection suffixes")
    p_tr.add_argument("--use-rslora", action="store_true")
    p_tr.add_argument("--use-dora", action="store_true")
    p_tr.add_argument("--steps", type=int, default=200)
    p_tr.add_argument("--lr", type=float, default=1.5e-4)
    p_tr.add_argument("--batch-size", type=int, default=4)
    p_tr.add_argument("--grad-accum", type=int, default=2)
    p_tr.add_argument("--max-length", type=int, default=2048)
    p_tr.add_argument("--chunk-size", type=int, default=512)
    p_tr.add_argument("--payload-weight", type=float, default=1.0, help="Post-</think> target token weight multiplier")
    p_tr.add_argument("--alpha-kl", type=float, default=0.5, help="Default Top-K KL blend weight in [0, 1]")
    p_tr.add_argument("--target-think-alpha", type=float, default=None, help="Selective KL alpha inside <think>...</think>")
    p_tr.add_argument("--target-payload-alpha", type=float, default=None, help="Selective KL alpha on post-</think> payload")
    p_tr.add_argument("--replay-alpha", type=float, default=None, help="Selective KL alpha on `is_replay` rows")
    p_tr.add_argument("--ema-decay", type=float, default=0.90)
    p_tr.add_argument("--eval-every", type=int, default=None)
    p_tr.add_argument("--ckpt-every", type=int, default=None)
    p_tr.add_argument("--primary-metric", default="primary", help="Target eval slice name to optimize (default: uniform slice mean)")
    p_tr.add_argument("--large-slice-tol", type=float, default=-0.015, help="ValDeltaGate regression tolerance for slices with N>=75")
    p_tr.add_argument("--small-slice-tol", type=float, default=-0.025, help="ValDeltaGate regression tolerance for slices with N<75")
    p_tr.add_argument("--eval-cot-stub", action="store_true", help="Condition answer-only CoT eval rows on masked <think>\\n</think>\\n prefix")
    p_tr.add_argument("--export-peft", default=None, help="Optional output path for HuggingFace PEFT adapter directory")
    p_tr.add_argument("--wise-ft-attn", type=float, default=None, help="Optional post-train exact linear lora_wise_ft attention alpha")
    p_tr.add_argument("--wise-ft-mlp", type=float, default=None, help="Optional post-train exact linear lora_wise_ft MLP alpha")
    p_tr.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    p_tr.add_argument("--no-grad-ckpt", action="store_true")
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.set_defaults(func=_cmd_train)

    # 4. wise-ft
    p_wf = sub.add_parser("wise-ft", help="Merge 1+ PEFT adapters via uniform SWA soup + exact linear decoupled lora_wise_ft")
    p_wf.add_argument("--adapters", nargs="+", required=True, help="One or more PEFT adapter directories")
    p_wf.add_argument("--out-dir", required=True, help="Output PEFT adapter directory")
    p_wf.add_argument("--attn-alpha", type=float, default=0.94)
    p_wf.add_argument("--mlp-alpha", type=float, default=0.88)
    p_wf.set_defaults(func=_cmd_wise_ft)

    # 5. harvest
    p_hv = sub.add_parser("harvest", help="Run verifier-gated teacher harvesting with Roofline pace telemetry & live control.json")
    p_hv.add_argument("--input-jsonl", required=True)
    p_hv.add_argument("--output-jsonl", required=True)
    p_hv.add_argument("--model", default="qwen4-max", help="Comma-separated teacher model cascade")
    p_hv.add_argument("--compaction-models", default="", help="Optional fast non-thinking CoT compaction model(s)")
    p_hv.add_argument("--base-url", default="")
    p_hv.add_argument("--api-key-env", default="OPENAI_API_KEY")
    p_hv.add_argument("--qwen-subscription", action="store_true", help="Authenticate via local Qwen CLI OAuth subscription")
    p_hv.add_argument("--system-prompt", default="Solve accurately step by step.")
    p_hv.add_argument("--concurrency", type=int, default=8)
    p_hv.add_argument("--max-turns", type=int, default=2)
    p_hv.add_argument("--thinking-budget", type=int, default=1200)
    p_hv.add_argument("--rpm-limit", type=int, default=0)
    p_hv.add_argument("--tpm-limit", type=int, default=0)
    p_hv.add_argument("--status-file", default="")
    p_hv.add_argument("--control-file", default="")
    p_hv.add_argument("--boxed-exact", action="store_true", help="Verify \\boxed{answer} against `answer` field")
    p_hv.set_defaults(func=_cmd_harvest)

    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
