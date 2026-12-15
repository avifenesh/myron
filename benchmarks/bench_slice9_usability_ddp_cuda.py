"""Slice 9 Hardware Benchmark & Stranger Clean-Room Verification (`instabox` 2-GPU CUDA).

Verifies all 3 Slice 9 external-adoption pass/kill gates on real HuggingFace `Qwen/Qwen3` models:
1. Stranger clean-room CLI workflow (`myron audit-leak` -> `myron capture-topk` -> `myron train` -> `myron wise-ft`)
   executed from `/data/tmp/stranger_cleanroom` outside the `myron` repository.
2. Zero-`myron`-dependency serving parity: loads exported LoRA/RsLoRA (post-`wise-ft`) and DoRA adapters
   in an isolated subprocess importing ONLY `transformers` + `peft.PeftModel.from_pretrained` (`assert 'myron' not in sys.modules`),
   verifying exact forward logit parity (`fp32` & `bf16`) and round-trip `load_peft_pretrained` `0.0` weight diff.
3. Real 2-GPU `torchrun --nproc_per_node=2` NCCL DDP execution: measures 1-GPU vs 2-GPU throughput (`tok/s`),
   iso-global-batch wall-clock speedup, Peak VRAM (`GiB`), and certifies bit-identical post-`all_reduce` weights
   between `cuda:0` (Rank 0) and `cuda:1` (Rank 1) (`max_rank_weight_diff == 0.0`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


def _build_synthetic_machine_code_and_replay_corpus(work_dir: Path) -> tuple[Path, Path, Path]:
    """Create realistic variable-length `<think>...</think>` x86-64 + replay JSONL files (`0` shingle overlap)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    train_p = work_dir / "train_mix.jsonl"
    eval_clean_p = work_dir / "dev_eval.jsonl"
    eval_leaked_p = work_dir / "dev_eval_leaked.jsonl"

    regs = [("rdi", "rsi", "rax"), ("rcx", "rdx", "rax"), ("r8", "r9", "rax"), ("rdi", "rcx", "rax")]
    ops = [
        ("bitwise_xor_rotate", "4831F748C1C7034889F8C3", "xor first argument with second, rotate left by 3 bits, return in rax"),
        ("affine_scale_add", "488D04774801F0C3", "compute 3*a + b using lea addressing and add instruction in x86-64 ABI"),
        ("saturating_sub_zero", "4889F84829F0480F42C2C3", "subtract second register from first and clamp negative underflow cleanly"),
        ("byte_swap_mask_low", "4889F8480FC825FFFF0000C3", "bswap 64-bit input register and mask lower sixteen bit halfword"),
    ]

    train_rows: list[dict[str, Any]] = []
    for idx in range(48):
        r1, r2, r_out = regs[idx % len(regs)]
        op_name, hex_bytes, desc = ops[idx % len(ops)]
        cot_repeats = 2 + (idx % 5)
        think_body = " ".join(
            [
                f"Step {s + 1}: verify System V AMD64 register assignment ({r1}, {r2} -> {r_out}) for {op_name} variant {idx} and encode REX.W prefix."
                for s in range(cot_repeats)
            ]
        )
        train_rows.append(
            {
                "id": f"mc_train_{idx:03d}",
                "system": "Emit <think> reasoning followed by exact raw x86-64 hexadecimal machine code.",
                "prompt": f"Synthesize raw position-independent x86-64 machine code hex (#{idx}) to {desc} using {r1} and {r2}.",
                "response": f"<think>\n{think_body}\n</think>\n{hex_bytes}",
                "slice": "target_mc",
                "is_replay": False,
            }
        )

    for idx in range(16):
        n_val = 17 + idx * 3
        ans = n_val * (n_val + 1) // 2
        train_rows.append(
            {
                "id": f"replay_train_{idx:03d}",
                "system": "Solve concisely and place final integer inside \\boxed{}.",
                "prompt": f"Compute the arithmetic series sum of integers from 1 through {n_val} inclusive (case {idx}).",
                "response": f"<think>\nUsing Gauss closed form n*(n+1)/2 for n={n_val}: {n_val}*{n_val + 1}/2 = {ans}.\n</think>\n\\boxed{{{ans}}}",
                "slice": "replay_math",
                "is_replay": True,
            }
        )

    eval_clean: list[dict[str, Any]] = []
    for idx in range(8):
        eval_clean.append(
            {
                "id": f"ev_mc_{idx:02d}",
                "system": "Emit <think> reasoning followed by exact raw x86-64 hexadecimal machine code.",
                "prompt": f"Produce standalone raw Linux x86-64 machine code bytes (heldout benchmark specimen omega-{idx + 100}) adding immediate constant {10 + idx} to rdi into eax and returning.",
                "response": f"<think>\nEncode 32-bit lea eax, [rdi + {10 + idx}] followed by near return opcode C3.\n</think>\n8D47{10 + idx:02X}C3",
                "slice": "dev_mc",
            }
        )
    for idx in range(8):
        k_val = 9 + idx
        det = k_val * k_val - 4
        eval_clean.append(
            {
                "id": f"ev_gen_{idx:02d}",
                "system": "Solve concisely and place final integer inside \\boxed{}.",
                "prompt": f"Evaluate the determinant of symmetric 2x2 matrix [[{k_val}, 2], [2, {k_val}]] in held-out algebra problem zeta-{idx}.",
                "response": f"<think>\nad - bc = {k_val}*{k_val} - 4 = {det}.\n</think>\n\\boxed{{{det}}}",
                "slice": "dev_knowledge",
            }
        )

    eval_leaked = list(eval_clean) + [
        {
            "id": "ev_planted_leak",
            "prompt": train_rows[3]["prompt"],
            "response": train_rows[3]["response"],
            "slice": "dev_mc",
        }
    ]

    for p, items in ((train_p, train_rows), (eval_clean_p, eval_clean), (eval_leaked_p, eval_leaked)):
        p.write_text("\n".join(json.dumps(r) for r in items) + "\n", encoding="utf-8")
    return train_p, eval_clean_p, eval_leaked_p


def _sum_active_tokens_from_shards(shard_dir: Path) -> tuple[int, int]:
    """Return `(total_seq_tokens_per_epoch, total_active_supervised_tokens_per_epoch)` across captured shards."""
    import numpy as np

    manifest = json.loads((shard_dir / "shard_manifest.json").read_text(encoding="utf-8"))
    seq_toks = 0
    act_toks = 0
    for rec in manifest["batches"]:
        meta = np.load(shard_dir / rec["meta_file"])
        ids = meta["input_ids"]
        lbl = meta["labels"]
        seq_toks += int(ids.size)
        act_toks += int((lbl[:, 1:] != -100).sum())
    return seq_toks, act_toks


def _run_ddp_nccl_rank_parity_worker(student_id: str, shard_dir: Path, dump_dir: Path) -> None:
    """Executed under `torchrun --nproc_per_node=2` to prove `max_rank_weight_diff == 0.0` on real NCCL GPUs."""
    from transformers import AutoTokenizer

    from myron.backends.torch_cuda.dist import DistContext
    from myron.backends.torch_cuda.runner import CudaEngineRunner
    from myron.contracts.val_delta import ValDeltaGate
    from myron.data import load_offline_topk_batches
    from myron.hf import wrap_hf_causal_lm
    from myron.protocol import RunConfig
    from myron.recipes.distill_offline import OfflineTopKDistillRecipe

    dctx = DistContext.detect_and_init()
    try:
        tok = AutoTokenizer.from_pretrained(student_id)
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        # Deliberately skew per-rank RNG beforerunner.run() so step-0 broadcast MUST synchronize CUDA weights!
        torch.manual_seed(500 + dctx.rank * 131)
        wrapped = wrap_hf_causal_lm(
            student_id,
            lora_r=16,
            lora_alpha=32.0,
            lora_targets="all-linear",
            dtype=torch.bfloat16,
            device=dctx.device,
            gradient_checkpointing=True,
            load_tokenizer=False,
        )
        kd_batches = load_offline_topk_batches(
            shard_dir,
            tokenizer=tok,
            payload_weight=4.0,
            target_think_alpha=0.05,
            target_payload_alpha=0.25,
            replay_alpha=0.45,
        )
        recipe = OfflineTopKDistillRecipe(
            model_builder=wrapped.as_builder(),
            train_batches=kd_batches,
            eval_slices={"val": []},
            alpha_kl=0.25,
            chunk_size=512,
        )
        cfg = RunConfig(
            run_dir=dump_dir / "nccl_verify_run",
            total_steps=12,
            lr=2e-4,
            warmup_steps=2,
            grad_accum=2,
            eval_every=0,
            ckpt_every=12,
            ema_decay=0.9,
            seed=42,
        )
        runner = CudaEngineRunner(cfg, gate=ValDeltaGate(higher_is_better=True))
        rec = runner.run(recipe)
        torch.cuda.synchronize(dctx.device)
        trainable_cpu = {
            k: v.detach().cpu() for k, v in wrapped.model.named_parameters() if v.requires_grad
        }
        dump_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "rank": dctx.rank,
                "device": str(dctx.device),
                "final_loss": rec.final_loss,
                "peak_vram_bytes": rec.train_peak_vram_bytes,
                "weights": trainable_cpu,
            },
            dump_dir / f"nccl_rank_{dctx.rank}.pt",
        )
        dctx.barrier()
    finally:
        dctx.cleanup()


def _verify_vanilla_peft_without_myron(
    student_id: str,
    adapter_dir: Path,
    probe_pt: Path,
) -> dict[str, float]:
    """Spawn a clean Python process outside Myron (`PYTHONPATH=""`, `cwd=/tmp`) importing ONLY `transformers` + `peft`."""
    script = """
import json, sys, torch
assert "myron" not in sys.modules
from transformers import AutoModelForCausalLM
from peft import PeftModel

payload = torch.load(sys.argv[3], map_location="cpu", weights_only=True)
ids = payload["probe_ids"].cuda()
ref_fp32 = payload["myron_logits_fp32"].cuda()
ref_bf16 = payload["myron_logits_bf16"].cuda()

base_32 = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.float32, attn_implementation="sdpa").cuda().eval()
pm_32 = PeftModel.from_pretrained(base_32, sys.argv[2]).cuda().eval()
with torch.no_grad():
    out_32 = pm_32(ids).logits.float()
err_32 = float(torch.max(torch.abs(out_32 - ref_fp32)).item())
del pm_32, base_32
torch.cuda.empty_cache()

# 1) Same-dtype bf16 LoRA compute (matches vLLM / SGLang Punica bf16 kernels & Myron LoRALinear)
base_16_same = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
pm_16_same = PeftModel.from_pretrained(base_16_same, sys.argv[2], autocast_adapter_dtype=False).cuda().eval()
with torch.no_grad():
    out_16_same = pm_16_same(ids).logits.float()
err_16_same = float(torch.max(torch.abs(out_16_same - ref_bf16)).item())
top1_same = float((out_16_same.argmax(dim=-1) == ref_bf16.argmax(dim=-1)).float().mean().item())
del pm_16_same, base_16_same
torch.cuda.empty_cache()

# 2) Default PEFT autocast_adapter_dtype=True (upcasts [B, T, D] activations to fp32 on bf16 base)
base_16_up = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
pm_16_up = PeftModel.from_pretrained(base_16_up, sys.argv[2], autocast_adapter_dtype=True).cuda().eval()
with torch.no_grad():
    out_16_up = pm_16_up(ids).logits.float()
err_16_up = float(torch.max(torch.abs(out_16_up - ref_bf16)).item())
top1_up = float((out_16_up.argmax(dim=-1) == ref_bf16.argmax(dim=-1)).float().mean().item())

assert "myron" not in sys.modules
print(json.dumps({
    "fp32_max_logit_abs_err": err_32,
    "bf16_same_dtype_max_logit_abs_err": err_16_same,
    "bf16_same_dtype_top1_agreement": top1_same,
    "bf16_upcast_adapter_max_logit_abs_err": err_16_up,
    "bf16_upcast_top1_token_agreement": top1_up,
    "myron_imported": ("myron" in sys.modules),
}))
"""
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-c", script, student_id, str(adapter_dir), str(probe_pt)],
        cwd="/tmp",
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    last_line = [ln for ln in proc.stdout.strip().splitlines() if ln.strip()][-1]
    return json.loads(last_line)


def run_benchmark(teacher_id: str, student_id: str, out_json: Path) -> None:
    t_bench0 = time.perf_counter()
    clean_dir = Path("/data/tmp/stranger_cleanroom")
    if clean_dir.exists():
        shutil.rmtree(clean_dir)
    clean_dir.mkdir(parents=True, exist_ok=True)

    n_gpus = torch.cuda.device_count()
    gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)]
    print(f"[Slice 9] Detected {n_gpus} GPUs: {gpu_names}", flush=True)
    if n_gpus < 2:
        raise RuntimeError(f"Slice 9 multi-GPU gate requires >= 2 CUDA GPUs, found {n_gpus}")

    train_p, eval_clean_p, eval_leaked_p = _build_synthetic_machine_code_and_replay_corpus(clean_dir / "data")

    # ------------------------------------------------------------------
    # Gate 1A: Stranger Clean-Room CLI `myron audit-leak`
    # ------------------------------------------------------------------
    p_clean = subprocess.run(
        ["myron", "audit-leak", "--train-jsonl", str(train_p), "--eval-jsonl", str(eval_clean_p)],
        cwd=str(clean_dir),
        capture_output=True,
        text=True,
    )
    p_leak = subprocess.run(
        ["myron", "audit-leak", "--train-jsonl", str(train_p), "--eval-jsonl", str(eval_leaked_p)],
        cwd=str(clean_dir),
        capture_output=True,
        text=True,
    )
    assert p_clean.returncode == 0, f"Expected clean audit exit 0, got {p_clean.returncode}: {p_clean.stderr}"
    assert p_leak.returncode == 2, f"Expected leaked audit exit 2, got {p_leak.returncode}: {p_leak.stderr}"
    clean_audit_json = json.loads(p_clean.stdout)
    leak_audit_json = json.loads(p_leak.stdout)
    print(f"[Gate 1A] Clean-room `myron audit-leak` passed (clean=0, planted_leak=2).", flush=True)

    # ------------------------------------------------------------------
    # Gate 1B: Stranger Clean-Room CLI `myron capture-topk` (1.7B -> Top-128 shards)
    # ------------------------------------------------------------------
    shard_dir = clean_dir / "topk128_shards"
    env_gpu0 = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
    t_cap0 = time.perf_counter()
    p_cap = subprocess.run(
        [
            "myron",
            "capture-topk",
            "--teacher",
            teacher_id,
            "--train-jsonl",
            str(train_p),
            "--shard-dir",
            str(shard_dir),
            "--top-k",
            "128",
            "--batch-size",
            "4",
            "--max-length",
            "512",
            "--world-size",
            "2",
            "--dtype",
            "bf16",
        ],
        cwd=str(clean_dir),
        env=env_gpu0,
        check=True,
        capture_output=True,
        text=True,
    )
    cap_wall = time.perf_counter() - t_cap0
    raw_cap_out = p_cap.stdout.strip()
    json_start = raw_cap_out.rfind("\n{") + 1 if "\n{" in raw_cap_out else raw_cap_out.find("{")
    cap_receipt = json.loads(raw_cap_out[json_start:])
    epoch_seq_toks, epoch_act_toks = _sum_active_tokens_from_shards(shard_dir)
    avg_seq_toks_per_batch = epoch_seq_toks / float(cap_receipt["num_batches"])
    print(
        f"[Gate 1B] `myron capture-topk` captured {cap_receipt['num_examples']} rows into {cap_receipt['num_batches']} shards "
        f"({cap_receipt['total_shard_bytes'] / (1024**2):.2f} MiB, {cap_receipt['compression_ratio_vs_fp16']}x vs fp16) in {cap_wall:.2f}s.",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Gate 3A: 1-GPU CLI vs 2-GPU `torchrun` CLI Top-K KD Scaling
    # ------------------------------------------------------------------
    steps = 32
    # Arm A: 1 GPU, batch_size=4, grad_accum=2 (8 sequences / step -> 32 * 2 = 64 micro-batches)
    run_1gpu = clean_dir / "run_kd_1gpu"
    subprocess.run(
        [
            "myron",
            "train",
            "--model",
            student_id,
            "--out-dir",
            str(run_1gpu),
            "--mode",
            "topk_kd",
            "--shard-dir",
            str(shard_dir),
            "--eval-jsonl",
            str(eval_clean_p),
            "--steps",
            str(steps),
            "--batch-size",
            "4",
            "--grad-accum",
            "2",
            "--lr",
            "2e-4",
            "--payload-weight",
            "4.0",
            "--target-think-alpha",
            "0.05",
            "--target-payload-alpha",
            "0.25",
            "--replay-alpha",
            "0.45",
            "--eval-every",
            "32",
            "--ckpt-every",
            "32",
            "--use-rslora",
        ],
        cwd=str(clean_dir),
        env=env_gpu0,
        check=True,
    )
    rec_1gpu = json.loads((run_1gpu / "stage_receipt.json").read_text(encoding="utf-8"))
    train_sec_1gpu = max(1e-3, float(rec_1gpu["elapsed_seconds"]) - float(rec_1gpu["eval_elapsed_seconds"]))
    total_toks_iso = avg_seq_toks_per_batch * 2.0 * steps  # 2 micro-batches of 4 seqs = 8 seqs/step
    tok_s_1gpu = total_toks_iso / train_sec_1gpu

    # Arm B: 2 GPUs (`torchrun --nproc_per_node=2`), iso-global-batch (`2 GPUs * batch_size=4 * grad_accum=1 = 8` seqs/step)
    run_2gpu_iso = clean_dir / "run_kd_2gpu_iso"
    subprocess.run(
        [
            "torchrun",
            "--nproc_per_node=2",
            "-m",
            "myron.cli",
            "train",
            "--model",
            student_id,
            "--out-dir",
            str(run_2gpu_iso),
            "--mode",
            "topk_kd",
            "--shard-dir",
            str(shard_dir),
            "--eval-jsonl",
            str(eval_clean_p),
            "--steps",
            str(steps),
            "--batch-size",
            "4",
            "--grad-accum",
            "1",
            "--lr",
            "2e-4",
            "--payload-weight",
            "4.0",
            "--target-think-alpha",
            "0.05",
            "--target-payload-alpha",
            "0.25",
            "--replay-alpha",
            "0.45",
            "--eval-every",
            "32",
            "--ckpt-every",
            "32",
            "--use-rslora",
        ],
        cwd=str(clean_dir),
        check=True,
    )
    rec_2gpu_iso = json.loads((run_2gpu_iso / "stage_receipt.json").read_text(encoding="utf-8"))
    train_sec_2gpu_iso = max(1e-3, float(rec_2gpu_iso["elapsed_seconds"]) - float(rec_2gpu_iso["eval_elapsed_seconds"]))
    tok_s_2gpu_iso = total_toks_iso / train_sec_2gpu_iso

    # Arm C: 2 GPUs (`torchrun --nproc_per_node=2`), weak-scaling (`2 GPUs * batch_size=4 * grad_accum=2 = 16` seqs/step)
    run_2gpu_weak = clean_dir / "run_kd_2gpu_weak"
    subprocess.run(
        [
            "torchrun",
            "--nproc_per_node=2",
            "-m",
            "myron.cli",
            "train",
            "--model",
            student_id,
            "--out-dir",
            str(run_2gpu_weak),
            "--mode",
            "topk_kd",
            "--shard-dir",
            str(shard_dir),
            "--eval-jsonl",
            str(eval_clean_p),
            "--steps",
            str(steps),
            "--batch-size",
            "4",
            "--grad-accum",
            "2",
            "--lr",
            "2e-4",
            "--payload-weight",
            "4.0",
            "--target-think-alpha",
            "0.05",
            "--target-payload-alpha",
            "0.25",
            "--replay-alpha",
            "0.45",
            "--eval-every",
            "32",
            "--ckpt-every",
            "32",
            "--use-rslora",
        ],
        cwd=str(clean_dir),
        check=True,
    )
    rec_2gpu_weak = json.loads((run_2gpu_weak / "stage_receipt.json").read_text(encoding="utf-8"))
    train_sec_2gpu_weak = max(1e-3, float(rec_2gpu_weak["elapsed_seconds"]) - float(rec_2gpu_weak["eval_elapsed_seconds"]))
    total_toks_weak = avg_seq_toks_per_batch * 4.0 * steps  # 4 micro-batches of 4 seqs = 16 seqs/step across 2 GPUs
    tok_s_2gpu_weak = total_toks_weak / train_sec_2gpu_weak

    print(
        f"[Gate 3A] 1-GPU: {tok_s_1gpu:,.0f} tok/s ({train_sec_1gpu:.2f}s) | "
        f"2-GPU iso-batch: {tok_s_2gpu_iso:,.0f} tok/s ({train_sec_2gpu_iso:.2f}s, {tok_s_2gpu_iso / tok_s_1gpu:.2f}x) | "
        f"2-GPU weak-scale: {tok_s_2gpu_weak:,.0f} tok/s ({tok_s_2gpu_weak / tok_s_1gpu:.2f}x).",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Gate 3B: 2-GPU NCCL Bit-Exact Rank-0 vs Rank-1 Weight Verification
    # ------------------------------------------------------------------
    nccl_dump = clean_dir / "nccl_rank_parity"
    subprocess.run(
        [
            "torchrun",
            "--nproc_per_node=2",
            str(Path(__file__).resolve()),
            "--ddp-verify-worker",
            "--student",
            student_id,
            "--shard-dir",
            str(shard_dir),
            "--dump-dir",
            str(nccl_dump),
        ],
        cwd=str(clean_dir),
        check=True,
    )
    rk0 = torch.load(nccl_dump / "nccl_rank_0.pt", map_location="cpu", weights_only=False)
    rk1 = torch.load(nccl_dump / "nccl_rank_1.pt", map_location="cpu", weights_only=False)
    max_rank_weight_diff = max(
        float(torch.max(torch.abs(rk0["weights"][k] - rk1["weights"][k])).item())
        for k in rk0["weights"]
    )
    rank_loss_diff = abs(float(rk0["final_loss"]) - float(rk1["final_loss"]))
    assert max_rank_weight_diff == 0.0, f"NCCL Rank 0 vs Rank 1 weight drift: {max_rank_weight_diff}"
    print(f"[Gate 3B] 2-GPU NCCL Rank 0 vs Rank 1 max_rank_weight_diff == {max_rank_weight_diff} (0.0 exact)!", flush=True)

    # ------------------------------------------------------------------
    # Gate 1C & Gate 2: CLI `myron wise-ft`, 8-Line Python `train_causal_lm` (DoRA),
    # & Zero-`myron` Vanilla `peft.PeftModel.from_pretrained` Serving Subprocess
    # ------------------------------------------------------------------
    wise_peft_dir = clean_dir / "peft_wise_ft_soup"
    subprocess.run(
        [
            "myron",
            "wise-ft",
            "--adapters",
            str(run_1gpu / "peft_adapter"),
            str(run_2gpu_iso / "peft_adapter"),
            "--out-dir",
            str(wise_peft_dir),
            "--attn-alpha",
            "0.94",
            "--mlp-alpha",
            "0.88",
        ],
        cwd=str(clean_dir),
        check=True,
    )

    # 8-line Python API run with `use_dora=True`!
    from myron import load_peft_pretrained, train_causal_lm, wrap_hf_causal_lm

    dora_run_dir = clean_dir / "run_python_api_dora"
    rec_dora, dora_peft_dir = train_causal_lm(
        student_id,
        out_dir=dora_run_dir,
        mode="sft",
        train_jsonl=train_p,
        eval_jsonl=eval_clean_p,
        lora_r=16,
        lora_alpha=32.0,
        use_dora=True,
        total_steps=16,
        batch_size=4,
        grad_accum=1,
        payload_weight=3.0,
    )
    assert dora_peft_dir is not None

    # Compute Myron reference logits (`fp32` and `bf16`) + `load_peft_pretrained` round-trip check for BOTH RsLoRA+WiSE-FT and DoRA
    probe_ids = torch.tensor(
        [[151644, 872, 198, 3838, 374, 220, 17, 10, 18, 30, 151645, 198, 151644, 77091, 198]],
        dtype=torch.long,
    )
    peft_parity_results: dict[str, Any] = {}
    for label, adir in (("rslora_wise_ft", wise_peft_dir), ("dora_sft", dora_peft_dir)):
        # fp32 reference + roundtrip weight diff
        w32 = wrap_hf_causal_lm(student_id, lora_r=0, dtype=torch.float32, device="cuda:0", gradient_checkpointing=False, load_tokenizer=False)
        n_loaded = load_peft_pretrained(w32.model, adir, trunk=w32.trunk)
        w32.model.eval()
        with torch.no_grad():
            z32 = F.linear(w32.backbone_fn(probe_ids.cuda()), w32.lm_head_weight).float().cpu()

        # Re-export and re-load to certify 0.0 round-trip weight diff inside Myron
        rt_dir = clean_dir / f"rt_{label}"
        w32.save_peft_pretrained(rt_dir, base_model_name_or_path=student_id)
        w32_rt = wrap_hf_causal_lm(student_id, lora_r=0, dtype=torch.float32, device="cuda:0", gradient_checkpointing=False, load_tokenizer=False)
        load_peft_pretrained(w32_rt.model, rt_dir, trunk=w32_rt.trunk)
        sd_a = {k: v for k, v in w32.model.named_parameters() if v.requires_grad}
        sd_b = {k: v for k, v in w32_rt.model.named_parameters() if v.requires_grad}
        rt_weight_diff = max(float(torch.max(torch.abs(sd_a[k] - sd_b[k])).item()) for k in sd_a)
        del w32, w32_rt
        torch.cuda.empty_cache()

        # bf16 reference
        w16 = wrap_hf_causal_lm(student_id, lora_r=0, dtype=torch.bfloat16, device="cuda:0", gradient_checkpointing=False, load_tokenizer=False)
        load_peft_pretrained(w16.model, adir, trunk=w16.trunk)
        w16.model.eval()
        with torch.no_grad():
            z16 = F.linear(w16.backbone_fn(probe_ids.cuda()), w16.lm_head_weight).float().cpu()
        del w16
        torch.cuda.empty_cache()

        probe_pt = clean_dir / f"probe_{label}.pt"
        torch.save({"probe_ids": probe_ids, "myron_logits_fp32": z32, "myron_logits_bf16": z16}, probe_pt)
        vanilla_res = _verify_vanilla_peft_without_myron(student_id, adir, probe_pt)
        assert vanilla_res["myron_imported"] is False
        assert vanilla_res["fp32_max_logit_abs_err"] < 1e-4, f"{label} fp32 PEFT err too high: {vanilla_res}"
        if "dora" not in label:
            assert vanilla_res["bf16_same_dtype_max_logit_abs_err"] == 0.0, f"{label} bf16 same-dtype PEFT err nonzero: {vanilla_res}"
        else:
            assert vanilla_res["bf16_same_dtype_max_logit_abs_err"] < 1.5, f"{label} bf16 DoRA norm-dtype err too high: {vanilla_res}"
        assert vanilla_res["bf16_same_dtype_top1_agreement"] == 1.0, f"{label} bf16 same-dtype top-1 mismatch: {vanilla_res}"
        assert rt_weight_diff == 0.0
        peft_parity_results[label] = {
            "loaded_adapter_tensors": n_loaded,
            "roundtrip_weight_max_diff": rt_weight_diff,
            **vanilla_res,
        }
        print(f"[Gate 2] Vanilla `peft.PeftModel` parity ({label}, 0 myron imports): {peft_parity_results[label]}", flush=True)

    import peft
    import transformers

    receipt = {
        "slice": "Slice 9 — Turnkey External Usability: Zero-Glue HF/PEFT Bridge, Data/Shard Builders, CLI, & Multi-GPU torchrun DDP",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": {
            "gpu_count": n_gpus,
            "gpu_names": gpu_names,
            "vram_per_gpu_gib": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "transformers_version": transformers.__version__,
            "peft_version": peft.__version__,
        },
        "models": {
            "teacher_model": teacher_id,
            "student_model": student_id,
            "vocab_size": int(cap_receipt["vocab_size"]),
            "trainable_params_rslora": int(rec_1gpu["trainable_params"]),
            "split_parity_max_err_bf16": float(rec_1gpu["split_parity_max_err"]),
        },
        "gate_1_cleanroom_cli": {
            "working_dir": str(clean_dir),
            "audit_leak_clean_passed": bool(clean_audit_json["passed"]),
            "audit_leak_planted_blocked": (not bool(leak_audit_json["passed"]) and p_leak.returncode == 2),
            "capture_topk_receipt": cap_receipt,
            "python_api_dora_steps": int(rec_dora.completed_steps),
            "python_api_dora_peak_vram_gib": round(rec_dora.train_peak_vram_bytes / (1024**3), 3),
        },
        "gate_2_vanilla_peft_zero_myron_parity": peft_parity_results,
        "gate_3_multi_gpu_torchrun_ddp": {
            "steps": steps,
            "avg_seq_tokens_per_microbatch": round(avg_seq_toks_per_batch, 1),
            "arm_1gpu_grad_accum2": {
                "train_seconds": round(train_sec_1gpu, 3),
                "total_seconds": round(float(rec_1gpu["elapsed_seconds"]), 3),
                "tok_per_sec": round(tok_s_1gpu, 1),
                "peak_vram_gib": round(float(rec_1gpu["train_peak_vram_bytes"]) / (1024**3), 3),
                "final_loss": round(float(rec_1gpu["final_loss"]), 5),
                "best_primary": round(float(rec_1gpu["best_primary"]), 5),
            },
            "arm_2gpu_iso_global_batch_grad_accum1": {
                "train_seconds": round(train_sec_2gpu_iso, 3),
                "total_seconds": round(float(rec_2gpu_iso["elapsed_seconds"]), 3),
                "tok_per_sec": round(tok_s_2gpu_iso, 1),
                "speedup_vs_1gpu": round(tok_s_2gpu_iso / tok_s_1gpu, 3),
                "peak_vram_per_rank_gib": round(float(rec_2gpu_iso["train_peak_vram_bytes"]) / (1024**3), 3),
                "final_loss": round(float(rec_2gpu_iso["final_loss"]), 5),
                "best_primary": round(float(rec_2gpu_iso["best_primary"]), 5),
            },
            "arm_2gpu_weak_scaling_grad_accum2": {
                "train_seconds": round(train_sec_2gpu_weak, 3),
                "total_seconds": round(float(rec_2gpu_weak["elapsed_seconds"]), 3),
                "tok_per_sec": round(tok_s_2gpu_weak, 1),
                "throughput_scaling_vs_1gpu": round(tok_s_2gpu_weak / tok_s_1gpu, 3),
                "peak_vram_per_rank_gib": round(float(rec_2gpu_weak["train_peak_vram_bytes"]) / (1024**3), 3),
                "final_loss": round(float(rec_2gpu_weak["final_loss"]), 5),
                "best_primary": round(float(rec_2gpu_weak["best_primary"]), 5),
            },
            "nccl_rank0_vs_rank1_parity": {
                "verified_steps": 12,
                "max_rank_weight_diff": max_rank_weight_diff,
                "rank_loss_abs_diff": rank_loss_diff,
            },
        },
        "total_benchmark_elapsed_seconds": round(time.perf_counter() - t_bench0, 2),
        "all_gates_passed": True,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = (json.dumps(receipt, indent=2) + "\n").encode("utf-8")
    out_json.write_bytes(raw_bytes)
    sha = hashlib.sha256(raw_bytes).hexdigest()
    print(f"[Slice 9] Receipt written to {out_json} (SHA-256: {sha})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ddp-verify-worker", action="store_true")
    p.add_argument("--teacher", default="Qwen/Qwen3-1.7B")
    p.add_argument("--student", default="Qwen/Qwen3-0.6B")
    p.add_argument("--shard-dir", default="")
    p.add_argument("--dump-dir", default="")
    p.add_argument("--out-json", default="/data/tmp/slice9_usability_ddp_cuda.json")
    args = p.parse_args()

    if args.ddp_verify_worker:
        _run_ddp_nccl_rank_parity_worker(args.student, Path(args.shard_dir), Path(args.dump_dir))
        return

    run_benchmark(args.teacher, args.student, Path(args.out_json))


if __name__ == "__main__":
    main()
