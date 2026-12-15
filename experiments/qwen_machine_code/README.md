# `experiments/qwen_machine_code` — Cross-Family `x86-64` Silicon Benchmarks

End-to-end post-training, white-box distillation, on-policy self-distillation, and silicon-verifiable RL evaluation suite comparing **`myron`** head-to-head against **HuggingFace `TRL 1.20.0`** across two distinct model families, tokenizers, and parameter scales:

1. **`Qwen/Qwen3-1.7B`** (`Qwen3ForCausalLM`, `V = 151,936`, `17,432,576` matched `all-linear` LoRA parameters, distilled from white-box `Qwen/Qwen3-4B` + `qwen4-max` traces on `NVIDIA RTX PRO 6000 Blackwell`).
2. **Google `Gemma-3 12B-IT`** (`Gemma3ForConditionalGeneration` multimodal VLM, `12.2B` params, **`V = 262,208`**, `65,470,464` matched text-trunk `all-linear` LoRA parameters with `vision_tower` excluded, distilled from white-box **`Gemma-3 27B-IT`** + cross-family `qwen4-max` traces across `2× NVIDIA A100-SXM4-40GB`).

---

## Why Raw `x86-64` Machine Code + Non-Saturated Knowledge Slices?

Saturated benchmarks (GSM8K, trivial Python snippets) hide both exposure bias and catastrophic forgetting. Here, models must operate without an assembler on raw 64-bit Linux System V AMD64 `.text` hexadecimal machine code (`rdi`, `rsi`, `rdx`, `rcx` → `rax`, clean `c3` return, zero `syscall`/`hlt`/PLT relocations) while preserving four non-saturated general reasoning slices:

- **Native Silicon Verifier ([`x86_verifier.py`](x86_verifier.py)):** Compiles a zero-CUDA C harness (`/tmp/myron_x86_runner`) enforcing `W^X` `mprotect(PROT_READ | PROT_EXEC)`, `180 ms` `ITIMER_REAL` loop timeouts, and `SIGSEGV`/`SIGILL`/`SIGFPE` trap isolation across `20` hidden test vectors per function—plus `gcc -O2` C-equivalence compilation for binary-to-C reverse engineering and a **200-game minimax/tactical Tic-Tac-Toe referee** (`TTT-1..4`, zero Tic-Tac-Toe tasks in train or dev).
- **Strict Split Hygiene ([`build_benchmarks.py`](build_benchmarks.py)):**
  - `datasets/train_pool/`: `108` disjoint `x86-64` synthesis & translation specs + `36` general replay prompts (zero overlap with held-out function families).
  - `evals/dev_heldout/` (`NEVER-TRAIN.txt`): `24` unseen `x86-64` tasks + `48` non-saturated 4-slice items (`math_comb`, `logic_quant`, `cs_systems`, `strict_format`).
  - `evals/test_heldout/` (`NEVER-TRAIN.txt`): `24` unseen translations + `24` unseen raw-hex syntheses + `4` zero-shot Tic-Tac-Toe raw machine-code tasks + `48` unseen 4-slice knowledge items.
  - Certified before step 1 by `myron audit-leak` (`0` full-prompt matches, `0` `group_id` overlaps, `0` 12-word `spec_text` shingles, and `0` 24-byte `raw_hex` opcode shingles).

---

## Eight-Arm Experimental Matrix

Both campaigns run the identical 8-arm design at matched LoRA rank (`r = 16, alpha = 32`), target modules (`q_proj..down_proj`), sequence budget, and optimizer horizon:

| Arm | Framework & Recipe | What It Tests |
| :--- | :--- | :--- |
| **`0_base_*`** | Untrained base checkpoint | Step-0 `<think>` truncation, baseline `x86-64` floor, and 4-slice knowledge anchor. |
| **`1_trl_sft_no_replay`** | `TRL 1.20.0` `SFTTrainer` (no replay) | Standard off-the-shelf target-only LoRA SFT forgetting rate & VRAM/throughput. |
| **`2_trl_sft_replay`** | `TRL 1.20.0` `SFTTrainer` (`+25%` off-policy teacher replay) | Whether naive off-policy frontier-teacher replay prevents reasoning drift across model scales/families. |
| **`3_myron_sft*`** | `myron` `SftPreferenceRecipe` (`Chunked CE` + On-Policy Self-Replay) | Tiled giant-vocab CE throughput, payload token weighting, and native Base-Student CoT preservation. |
| **`4_trl_gkd_whitebox*`** | `TRL 1.20.0` `DistillationTrainer` (co-resident teacher + student) | Co-resident 2-model white-box logit distillation (`4B → 1.7B` @ `152K` vocab; `27B → 12B` @ `262K` vocab). |
| **`5_myron_topk_kd*`** | `myron` `capture-topk` + `OfflineTopKDistillRecipe` (`0 GiB` teacher) | Bit-packed `uint24` Top-128 shards (`583×` / `1,006×` compression) + selective `<think>`/payload/replay `token_alpha_kl`. |
| **`6_trl_grpo_verifiable`** | `TRL 1.20.0` `GRPOTrainer` (silicon execution reward) | Out-of-the-box single-process `PeftModel.generate()` verifiable RL speed & retention. |
| **`7_myron_full_chained`** | `myron` Top-128 KD → Mid-`<think>` Surgical Nudge + `SMPO` → `OnlineGrpoRecipe` `GSPO` → `merge_peft_wise_ft` | Multi-stage on-policy repair, split-GPU live `vLLM` LoRA delta sync + `0-GiB` `disable_adapters()` Ref-KL, and linear `lora_wise_ft` Pareto recovery. |

---

## Headline Cross-Family Findings

1. **Cross-Family Off-Policy Replay Trap (`qwen4-max → Gemma-3 12B`):**
   - Mixing `25%` off-policy `qwen4-max` `<think>...</think>` replay traces into `Gemma-3 12B` (`Arms 2 & 6`) taught `strict_format` (`0% → 66.7–75.0%`) **at the cost of collapsing `Gemma-3`'s native quantitative reasoning** (`logic_quant` `75.0% → 33.3%`, `math_comb` `83.3% → 66.7%`, unseen truncation `0.0% → 18.8%`).
   - `myron`'s hybrid On-Policy Base-Student Self-Replay (`25/35` verified native `Gemma-3 12B` quantitative traces + `10/35` `qwen4-max` format fallback) paired with `Gemma-3 27B` Top-128 selective `token_alpha_kl` (`Arm 5`) and `swa_soup_wise_ft` (`Arm 7`) preserved `logic_quant` (`75.0%`), lifted `math_comb` to `91.7%` and `cs_systems` to `66.7%`, and unlocked `strict_format` (`33.3–41.7%`)—reaching **`66.67%` unseen test retention (`+18.75 pp` above untrained `Gemma-3 12B`)**.
2. **`262,208`-Vocab `27B → 12B` White-Box Distillation Without Co-Resident Teacher OOM:**
   - `TRL DistillationTrainer` (`Arm 4`) exhausted **`74.79 GiB`** and crashed with CUDA OOM at `step 0` across `2× A100-40GB` (`78.98 GiB` total HBM) even at `batch_size = 1`.
   - `myron capture-topk` compressed `Gemma-3 27B-IT`'s `262,208`-vocab logits **`1,006.13×` (`145.30 MiB`) in `115.75 s`**, and 2-GPU `torchrun` `topk_kd` (`Arm 5`) trained `Gemma-3 12B` in **`26.220 GiB`/rank (`+6 MiB` vs hard-label CE, `0 GiB` teacher VRAM) at `1,563 tok/s` (`1.56×` `TRL` SFT)**.
3. **Split-GPU `vLLM` Continuous-Batching Rollout Daemon vs Unmerged `PeftModel.generate()`:**
   - Out-of-the-box `TRL GRPOTrainer` (`Arm 6`) required **`1,897.9 s` (`31.6 min`, `158.2 s/step`)** for 12 silicon RL steps on `Gemma-3 12B` because unmerged `PeftModel.generate()` dispatches `336` Python LoRA hooks on every autoregressive token.
   - `myron`'s split-GPU `GPU-1 vLLM` rollout daemon + per-step PEFT LoRA delta sync + `GPU-0 OnlineGrpoRecipe` (`GSPO` + `262K` `chunked_token_logprobs` + `0-GiB` Ref-KL + post-EOS masking + DAPO overlong shaping) ran Stages B + C combined in **`970.1 s` (`1.96×` faster than `TRL` RL alone)** and certified **`0.0` `bf16` logit error & `0` warnings** in a zero-`myron` `peft.PeftModel` serving check.

---

## Scripts

| Script | Purpose |
| :--- | :--- |
| [`x86_verifier.py`](x86_verifier.py) | `PROT_EXEC` `mmap` C silicon runner, `objdump` disassembler, `gcc` C-equivalence checker, diagnostic mid-CoT nudge builder, and 200-game Tic-Tac-Toe referee. |
| [`build_benchmarks.py`](build_benchmarks.py) | Generates `train_pool`, `dev_heldout` (`NEVER-TRAIN.txt`), and `test_heldout` (`NEVER-TRAIN.txt`) on `x86_64` Linux and verifies 100% of reference binaries on silicon. |
| [`harvest_qwen_sub.py`](harvest_qwen_sub.py) | Harvests silicon-verified `qwen4-max` + `qwen3.8-flash` training & replay traces via `myron.harvester.VerifiedDistillHarvester`. |
| [`bench_harvester_control.py`](bench_harvester_control.py) | Reproduces the uncached 24-item Roofline pace-vs-ceiling & live `control.json` hot-mutation benchmark (`slice8_harvester_control.json`). |
| [`run_campaign_cuda.py`](run_campaign_cuda.py) | Runs the 8-arm `Qwen/Qwen3-1.7B` (`V = 151,936`) vs `TRL 1.20.0` campaign (`slice8_qwen_vs_trl_cuda.json`). |
| [`run_gemma3_12b_campaign_cuda.py`](run_gemma3_12b_campaign_cuda.py) | Runs the 8-arm `Gemma-3 12B-IT` / `27B-IT` (`V = 262,208` VLM, `2× GPU` `torchrun` DDP + `vLLM`) vs `TRL 1.20.0` campaign (`slice10_gemma3_12b_vs_trl_cuda.json`). |
