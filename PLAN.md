# `myron` — Arranged Continuous Delivery Plan

> **Cadence:** Continuous vertical delivery (**deliver and measure** — no `v1/v2/v3` deferrals). Every slice lands with SOTA baseline comparison, deterministic unit tests, real `instabox` GPU measurement receipts in `benchmarks/receipts/`, a `JOURNAL.md` entry, and live visualization updates in `web/`.

---

## Instabox GPU Selection Policy

| Workload Profile | Preferred `instabox --gpu` Tier | Fallback Tier | Why This Tier Fits |
| :--- | :--- | :--- | :--- |
| **24–32 GB VRAM Ceiling & Giant-Vocab Head Memory Proof** | `rtx4090` / `rtx5090` | `a100` / `pro6000` | Proves `248,320`-vocab tiled kernels run in `< 1.5 GiB` head VRAM where unchunked `TRL`/`HF` OOMs (`30+ GiB`). |
| **Blackwell Kernel Throughput, FP8, Drafters & CUDA `rnnt_loss`** | `pro6000` (RTX PRO 6000 Blackwell 96 GB) | `h100` | Native Blackwell SM120 architecture, 96 GB VRAM + 44 vCPUs (saturates CPU PLE & multi-worker tokenization). |
| **Multi-GPU DDP Zero-Straggler & FSDP2 Scaling** | `a100:2` / `pro6000:2` | `h100` | Multi-rank NCCL barrier timing to measure `0 ms` straggler skew on `512..16,384` length-matched batches. |
| **Hopper Reference Throughput & Online RL (`vLLM` + Trainer Split)** | `h100` / `pro6000` | `a100:2` | High HBM bandwidth (`3.35 TB/s` H100 / `1.8 TB/s` PRO 6000) for colocated or split-GPU rollout + delta weight sync. |

---

## Ordered Delivery Slices & Hard Verification Gates

### Slice 1 — Layer 0 Contracts, Leak Guard, `[VAL-DELTA]` Gate & Dual-Backend Runner Core
- **Status:** `measured & shipped` (`benchmarks/receipts/slice1_2_cuda.json`, `10/10` unit tests + Blackwell CUDA verified)
- **Files:**
  - `myron/protocol.py` (`TaskRecipe`, `TrainState`, `StepOutput`, `ParityReport`, `GateDecision`)
  - `myron/contracts/{config.py,manifest.py,leak_guard.py,shard_format.py,val_delta.py,parity.py,library_bridge.py}`
  - `myron/backends/torch_cuda/{dist.py,samplers.py,optim.py,runner.py}`
  - `myron/backends/mlx_metal/runner.py`
  - `tests/test_slice1_contracts_and_runner.py`
- **Hard Pass/Kill Measurement Gate:**
  1. **Bit-exact mid-run kill/resume parity:** Checkpoint at step $k$, reload weights + optimizer + RNG state, continue to step $2k$ $\rightarrow$ loss difference $< 10^{-7}$ vs uninterrupted run.
  2. **Zero-straggler DP grouping:** On heavily skewed sequence lengths (`512..16,384`), `LengthMatchedGroupSampler` reduces within-group max-min token padding waste by $> 10\times$ vs random batching.
  3. **Leak & regression traps:** `LeakageGuard` catches 100% of planted 12-gram text shingles, PCM MD5 collisions, and `group_id` split leaks; `ValDeltaGate` blocks `best/` promotion (diverting to `best_raw/`) on a planted `-0.025` single-slice breach even when primary score improves.
  4. **Bit-packed Top-$K$ shard round-trip:** `ShardFormat` `uint24` token ID + `int8` error-diffused logprob + `fp16` tail-mass compression achieves $> 450\times$ size reduction vs dense `fp16` `248,320`-vocab logits with $< 0.015$ nat reconstruction MAE.

---

### Slice 1 follow-up — verify held-out payloads and trace split collisions
- **Status** `measured & shipped` in the local branch. See `benchmarks/receipts/layby_contracts.json`.
- **Files** `myron/contracts/{library_bridge,leak_guard,jsonl_audit}.py`, `myron/cli.py`, `tests/test_library_contracts.py`, `tests/test_layby_audit.py`, `benchmarks/bench_library_contracts.py`, `benchmarks/receipts/layby_contracts.json`, `JOURNAL.md`, `web/`.
- **Hardware** CPU-only file and text checks on Linux and macOS. No CUDA work or Instabox rental for these contracts.
- **Pass criteria** Read both the library's nested manifest and Myron's flat format. Verify the entire payload, file sizes, SHA-256 digests, counts, digest of the embedded manifest and held-out markers. Accept the intact reference. Reject missing data, changes of equal length, extra and repeated paths, inconsistent flags and incomplete manifests. Check the marker from inside the data directory in the API and CLI. Reproduce historical user or turn overlap with positive controls and measure identity, exact and partial text collisions separately on the replacement split. Retain aggregate evidence only. Reject empty input files and sealed stubs. Probe short Unicode text, individual turns and shared templates. Verify matching on both the CLI and API, including counts for a single row with multiple matching fields. Any unexplained conflict blocks a clean split claim.

---

### Slice 1 follow-up — preserve restrictions on measurement receipts
- **Status** `measured & shipped` in the local branch. See `benchmarks/receipts/receipt_markers.json`.
- **Files** `myron/contracts/library_bridge.py`, `tests/test_library_contracts.py`, `benchmarks/bench_receipt_markers.py`, `benchmarks/receipts/receipt_markers.json`, `myron/README.md`, `JOURNAL.md`, `web/index.html`.
- **Hardware** CPU only. No CUDA calls or Instabox rental.
- **Pass criteria** Seal a real receipt with a training restriction while leaving its held-out field false. Verify an intact receipt and an unmarked control. Reject contradictory flags on native and library packages, missing or malformed markers, and attempts to seal a restricted child as trainable. Recheck the earlier 26 cases and the restored library copy against the same bytes.

---

### Slice 2 — Giant-Vocab Fused Kernels, LoRA/DoRA/Sidecar SFT & Preference (`DPO`/`SMPO`) + Weight Ops
- **Status:** `measured & shipped` (`benchmarks/receipts/slice1_2_cuda.json`, `248,320`-vocab Blackwell roofline + `DoRA`/`DeltaSidecar`/`SMPO`/`WiSE-FT` verified)
- **Files:**
  - `myron/backends/torch_cuda/kernels/{chunked_head.py,shortlist_kl.py}`
  - `myron/adapters/{lora.py,sidecars.py}`
  - `myron/weight_ops/{ema_swa.py,wise_ft.py}`
  - `myron/recipes/sft_pref.py`
  - `benchmarks/bench_slice1_2_cuda.py`
- **Hard Pass/Kill Measurement Gate:**
  1. **248,320-Vocab Head Memory & Gradient Parity (`instabox` CUDA):** `chunked_head_ce` and `fused_shortlist_kl` match full-precision fp32 reference loss & `grad_h` (`max_abs_err < 1e-5`, cosine similarity `> 0.999999`) while cutting peak vocab-head VRAM by $> 15\times$ at `N = 8,192..16,384` tokens vs unchunked PyTorch CE/KL.
  2. **Sidecar zero-init identity:** `DeltaSidecar` initializes to exact zero residual (`L_inf == 0.0` at step 0) and trains cleanly alongside frozen base layers.
  3. **Weight-space pipeline:** Async `CpuEmaTracker` + `swa_soup` + `sweep_layerwise_wise_ft` produces verified interpolated checkpoints passing `ValDeltaGate`.

---

### Slice 2 follow-up — Qwen text classification on a frozen drinkme backbone

- **Status:** `measured & shipped` for local encoding on one `a100` (40 GB). Both models passed 512, 1,024 and 2,048 tokens at rank 16. Stored W8 layers matched every A100 fingerprint and beat the lower-memory layouts on KL and top-k. On a [physical L4](benchmarks/receipts/qwen_style/q38-l4-layout-l4.jsonl), Qwen3.8 with the `l4` layout trained at 512, 1,024 and 2,048 tokens with 0.5 GiB to spare at the longest. [Qwen4 on one L4](benchmarks/receipts/qwen_style/q4-l4-layout-l4.jsonl) trained at 512 and 1,024 tokens and ran out of memory at 2,048; it needs about 51 GiB of host memory for the n-gram table. On the real 18-writer data ([scores only](benchmarks/receipts/qwen_style/ntl-18writer-wrx/run.json), run by the NTL session on an RTX PRO 6000), Qwen3.8 with 3,600 training rows and one epoch reached 31.8% accuracy and macro-F1 0.262 on 648 validation rows. A character TF-IDF baseline on the same rows reached 28.4% and 0.266. Models trained on the 641k-row external corpus reached about 58.8%. The recipe works end to end on that data but is not competitive at this data size. Opt-in `--warmup`/`--min-lr-ratio` and `--pool-layers` raised a [Gutenberg dev panel](benchmarks/receipts/qwen_style/dev-panel-schedule-readout/run.json) from 62.3% to 67.7% accuracy over four epochs (TF-IDF: 55.8%); the next gate is the same settings on the 18-writer data.
- **Files:** `myron/recipes/qwen_style/`, `myron/cli.py`, `experiments/qwen_style/`, `benchmarks/bench_qwen_style.py`, `tests/test_qwen_style*.py`, `benchmarks/receipts/qwen_style/`, `JOURNAL.md`, `web/`.
- **Baseline:** the original BF16 text backbone and the same-rank PEFT implementation. Compare frozen representation geometry and top-k on distinct works. For the product and input gradients compare the packed kernel with independent BF16 reconstruction, including empty experts and routing-score gradients.
- **Gate:** reject restricted or overlapping inputs, verify the source and packed layer digests, check two gradient steps across all adapted layers and the 18-class head, and reload identical logits. Report peak memory and actual optimizer-step throughput per length; a frozen-feature proxy is not a trained validation score. Stop a profile on nonfinite gradients or weight mismatch.
- **A100 memory gate:** FLA 0.6.1 exhausted device memory while autotuning the Qwen4 WY backward kernel. Use FLA's config cache to limit that kernel to a small supported tile. Compare gradients to the ordinary implementation and repeat the full-depth rank-16 run.
- **Published-pack check:** `measured & shipped`. `myron train-style --verify-updates` and a fresh-process `myron.recipes.qwen_style.verify` replay passed from both pinned public W8 packs: nine optimizer steps on 72 excerpts of 512 tokens at rank 16, then 36 validation rows. [Qwen3.8 on one A100 40 GB](benchmarks/receipts/qwen_style/q38-a100-public/run.json): 162/162 gradients on step two, frozen weights unchanged, identical validation logits, 34.31 GiB peak. [Qwen4 on a GB10](benchmarks/receipts/qwen_style/q4-gb10-public/run.json): 102/102 gradients, frozen weights and the 41.98 GB host table unchanged, identical logits, 36.28 GiB peak. [Qwen4 on one A100 40 GB](benchmarks/receipts/qwen_style/q4-a100-public/run.json) passed the same check with the same frozen and host-table hashes as the GB10 run, 36.24 GiB peak. The whole A100 check took 22 min 30 s with the layers on network storage; most of it is reading and hashing frozen weights, and 174 s is optimizer steps. Per-tensor frozen digests now run on up to 8 threads (`MYRON_HASH_WORKERS`) with an unchanged identity, and the table digest runs beside them: [frozen digests 121.9 → 19.9 s, whole check 22.5 → 16.1 min](benchmarks/receipts/qwen_style/q4-a100-parallel-hash/run.json) on the same A100 and pack. The host table now uses a versioned chunked digest (`host_and_buffers_sha256_v2`, 125.3 → 15.5 s); [the whole check took 14.8 min](benchmarks/receipts/qwen_style/q4-a100-host-digest-v2/run.json). After nine steps the head accounts for almost all of the probe-loss drop (LoRA disabled: 1.492 against 1.467, and 1.843 against 1.810), and 36 validation rows cannot rank the two models.

### Slice 2 follow-up — Single-GPU L4 (`22.04 GiB`) & A100 (`40 GB`) Hub NF4 / 3D-MoE QLoRA, Checkpointed `packed_varlen` & 18-Way Stylistic Head
- **Status:** `measured & shipped` on physical `NVIDIA L4` (`22.036 GiB`, `benchmarks/receipts/single_gpu_moe_qlora_l4.json`, `SHA-256: 0cf65c943a64186ba102e54420e9786da2c2b443823e6ca3aa6c3c144df7026f`) and `NVIDIA A100-SXM4-40GB` (`39.494 GiB`, `benchmarks/receipts/single_gpu_moe_qlora_a100.json`, `SHA-256: 34b7fe53df71322fcc0b9302323d0696ccc50fa4273cb44d8b22aa30a3b0fd41`); `myron-l4-1216` torn down to `$0/hr`.
- **Files:** `myron/adapters/{moe_qlora.py,lora.py,__init__.py}`, `myron/recipes/{signature_varlen.py,signature_batching.py,orthogonal_signature.py}`, `myron/backends/torch_cuda/partial_resume.py`, `myron/__init__.py`, `tests/test_moe_qlora_signature.py`, `benchmarks/single_gpu_moe_qlora_check.py`, `benchmarks/receipts/single_gpu_moe_qlora_{l4,a100}.json`.
- **Baseline & Measured Gates (`torch 2.15.0+cu132`, `transformers 5.27.1`, `peft 0.22.0`, `bitsandbytes 0.51.0`, synthetic tokens only):**
  1. **Dense `Qwen/Qwen3-Embedding-4B` (`B = 8`, rank `16`, `512 / 1,024 / 2,048` tokens):** Checkpointed causal `packed_varlen` + `selective_hidden_states` + `MultiDepthSpanReadout` + `OrthogonalSignatureHead` ran **`2.83× / 2.80× / 3.05×` faster on L4** (`1.37× / 2.34× / 2.76×` on A100, and `3.10×` / `2.80×` in native `BF16` LoRA-16) than `Transformers + BitsAndBytes + PEFT QLoRA-16` while cutting `2,048`-token peak VRAM **`15.03 → 6.78 GiB`**.
  2. **3D Sparse MoE `allenai/OLMoE-1B-7B-0125` (`6.9B`, `64` experts top-`8`, `B = 8`) & `Qwen/Qwen3-30B-A3B-Base` (`30.5B`, `128` experts top-`8`, `B = 4`):** `Transformers 5.27.1` leaves 3D `mlp.experts.{gate_up_proj,down_proj}` unquantized and `prepare_model_for_kbit_training` upcasts them to `24.54 GiB` FP32 on `OLMoE-1B-7B` (crashing L4 at model load) and leaves `54.0 GiB` BF16 on `Qwen3-30B-A3B` (exceeding both L4 and A100). `MoeExpertsLoRA` packs 3D experts in 4-bit NF4 (`3.94 GiB` static on `OLMoE-1B-7B`, training all `64` experts + attention = `138.0M` FP32-master params in `8.01 GiB` peak at `2,048` on L4, or `17.29 GiB` in BF16 LoRA-16; and `17.43 GiB` static / `26.10 GiB` `2,048`-token peak on A100 for `Qwen3-30B-A3B`). *Limits:* on A100 where `32.77 GiB` fits, per-expert Python-loop `bitsandbytes` NF4 dequantization (`8.10 s/step` vs `5.79 s/step` unquantized FP32 `_grouped_mm` attention-only; `6.02 s/step` in BF16) is slower than fused grouped GEMMs, and on `22.04 GiB` L4 `Qwen3-30B-A3B` all-expert `658.9M`-param LoRA + AdamW exceeds VRAM at `B = 4` by `16–20 MiB`.
  3. **Prompt-Confound Stylistic Gate & CUDA QLoRA Strict Partial Resume (`OLMoE-1B-7B`, `24` steps):** Reached `100.0%` (A100, vs `98.61%` HF PEFT last-token head) and `99.31%` (L4, where HF PEFT OOMed) prompt-swapped balanced accuracy on synthetic motifs, with `0.0` parameter drift across deterministic `2 + 2`-step `torch_strict_partial_resume=True` CUDA QLoRA restarts (`quant_state` sidecar digests verified).

### Slice 3 — Complete 4-Regime White-Box Distillation Suite
- **Status:** `measured & shipped` (`benchmarks/receipts/slice3_cuda.json`, `2.44 GiB` 16K-token `248K`-vocab ceiling under hard `24 GiB` cap + `152K -> 128K` Hybrid ULD @ `35.9k tok/s` + `14/14` tests)
- **Files:**
  - `myron/backends/torch_cuda/kernels/uld_loss.py`
  - `myron/recipes/{distill_offline.py,distill_online.py,distill_nudge.py}`
- **Hard Pass/Kill Measurement Gate:**
  1. End-to-end offline bit-packed Top-128 KD run on `instabox` GPU (`0 GiB` teacher VRAM during student training) beating hard-label SFT on held-out KL/perplexity at matched step budget.
  2. Cross-tokenizer `ULD` span-aligned loss verified across two distinct tokenizers (e.g., Qwen $\leftrightarrow$ Llama/Nemotron vocabularies) with monotonic student convergence.
  3. Mid-CoT surgical `/v1/completions` nudge repair loop verified against deterministic math/code verifiers, emitting valid paired SFT + `SMPO` shards.

---

### Slice 4 — Online RL (`GRPO` / `DAPO` / `Dr.GRPO` / `GSPO`) with Live `vLLM` / `SGLang` Delta Weight Sync
- **Status:** `measured & shipped` (`benchmarks/receipts/slice4_cuda.json`, `SHA-256: 78f15fe9...`, measured on `2× NVIDIA A100-SXM4-40GB`, `2.37 GiB` 16K-token `248K`-vocab RL logprobs @ `40.0k tok/s` vs TRL OOM + `19.7 ms` GPU delta sync + `84.7×` RLVR reward climb)
- **Files:**
  - `myron/backends/torch_cuda/kernels/chunked_head.py` (`chunked_token_logprobs`)
  - `myron/backends/torch_cuda/rollout_sync.py`
  - `myron/recipes/rl_grpo.py`
  - `tests/test_slice4_rl_grpo.py`
  - `benchmarks/bench_slice4_cuda.py`
- **Hard Pass/Kill Measurement Gate:**
  1. Sub-second LoRA/sidecar delta weight broadcast to live rollout engine (`19.67 ms` in-memory / `38.40 ms` PEFT `.safetensors` disk-staged) + `ParityGate` logprob agreement (`0.0` nats error).
  2. Active-token loss normalization + `disable_adapters()` zero-extra-VRAM reference KL verified on verifiable reward benchmark (`0.0059 -> 0.5000` in 30 steps across `DAPO` and `GSPO` at `0.136 GiB` training VRAM delta).

---

### Slice 5 — Zero-KV Speculative Drafters (`Tether` & `DFlash2`, Live + Cached-Shard, CUDA + MLX)
- **Status:** `measured & shipped` (`benchmarks/receipts/slice5_cuda.json`, `SHA-256: c544c181...`, measured on `24 GB NVIDIA GeForce RTX 4090`, `2.98 GiB` @ `5,873 anchors/s` / `29,367 slot tok/s` for `10,240` `248K`-vocab draft tokens where unchunked EAGLE/MTP OOMs `>23.6 GiB`, `0.00 B` draft KV, `0.0` PyTorch-vs-oMLX `τ` diff)
- **Files:**
  - `myron/recipes/drafter_tether.py`
  - `myron/backends/mlx_metal/omlx_bridge.py`
  - `tests/test_slice5_6_7.py`
  - `benchmarks/bench_slice5_6_7_cuda.py`
- **Hard Pass/Kill Measurement Gate:**
  1. Pre-step-1 `ParityGate` + `guard_float_activation_dtype` blocking packed `uint32`/`int8` feature casts + `0.0` PyTorch vs NumPy `omlx_bridge` unassisted `τ` discrepancy.
  2. `248,320`-vocab Zero-KV block-parallel drafter throughput (`~5,880 anchors/s`, `~29.4k draft slot tok/s` in `< 3.0 GiB` on 24 GB RTX 4090) + unassisted `expected_tokens_per_cycle` (`τ`) climb passing multi-slice `ValDeltaGate` + `model.safetensors` bundle export (`draft_kv_cache_bytes: 0`).

---

### Slice 6 — Streaming Audio Transducers (`FastConformer-RNNT`) & Verifiable Dual-Script ASR
- **Status:** `measured & shipped` (`benchmarks/receipts/slice6_cuda.json`, `SHA-256: c2d03fb5...`, measured on `24 GB NVIDIA GeForce RTX 4090`, `0.0` loss diff & `2.47e-6` grad err between CUDA `torchaudio.functional.rnnt_loss` and vectorized anti-diagonal $O(T+U)$ DP, `57.6×` VRAM cut & `58.6×` speedup on silence clips, `2.21B`-element `>INT32_MAX` lattice proof, `648.8k mel frames/s`, `100% -> 0.0%` silence hallucination suppression)
- **Files:**
  - `myron/backends/torch_cuda/kernels/rnnt_loss.py`
  - `myron/recipes/audio_mm.py`
  - `tests/test_slice5_6_7.py`
  - `benchmarks/bench_slice5_6_7_cuda.py`
- **Hard Pass/Kill Measurement Gate:**
  1. `INT32`-safe CUDA `rnnt_loss` verified on `2,214,592,512` elements (`> 2^31 - 1`) across streaming lookahead chunks `{0, 3, 6, 13}` (`637k–649k mel frames/s` in `0.68 GiB`) + closed-form empty-target `<blank>` loss yielding `0.0%` non-speech hallucination.
  2. Verifiable dual-script ASR reward (`1 - WER` + Hebrish code-switch preservation bonus - script-bleed/loop/silence-hallucination penalties) verified end-to-end.

---

### Slice 7 — Autonomous Fleet Stage-Chainer, Layer-Wise WiSE-FT Sweeper & `ml-library` Sealer
- **Status:** `measured & shipped` (`benchmarks/receipts/slice7_cuda.json`, `SHA-256: 49189132...`, measured on `24 GB NVIDIA GeForce RTX 4090`, `0.069 ms` pre-flight `LeakageGuard` abort + unattended 3-stage `LoRA SFT -> Offline Top-64 KD -> Online GSPO RL -> SWA + WiSE-FT -> ParityGate -> verified SHA-256 MANIFEST.json` in `1.554s` + `$0/hr` auto-teardown)
- **Files:**
  - `myron/fleet/chainer.py`
  - `myron/contracts/library_bridge.py` (`build_sha256_manifest`, `verify_sha256_manifest`)
  - `tests/test_slice5_6_7.py`
  - `benchmarks/bench_slice5_6_7_cuda.py`
- **Hard Pass/Kill Measurement Gate:**
  1. Unattended multi-stage execution (`LeakageGuard audit -> SFT -> Top-K KD -> GSPO RL -> SWA/WiSE-FT -> ParityGate -> verified SHA-256 MANIFEST.json`) with clean `instabox` auto-teardown (`0` active sandboxes, `$0/hr` post-run spend).

---

### Slice 8 — Real `Qwen/Qwen3-1.7B` x86-64 Machine-Code Specialization: `myron` vs HuggingFace `TRL` Head-to-Head Campaign & Harvester Control Plane
- **Status:** `measured & shipped` (`benchmarks/receipts/slice8_qwen_vs_trl_cuda.json` `SHA-256: 23bf3426...`, `slice8_harvester_control.json` `SHA-256: 3745fc3a...`, `slice8_harvest_full144.json` `SHA-256: 8c529757...`; `34` unit tests passing)
- **Workload & Models:**
  - **Student Base:** Real `Qwen/Qwen3-1.7B` (`Qwen3ForCausalLM`, `151,936` vocabulary, matched LoRA `r=16, alpha=32` across all 7 attention + MLP projections = `17,432,576` trainable parameters).
  - **Subscription Teacher Distillation & Live Control Plane (`myron/harvester.py`):** `qwen4-max` + `qwen3.8-flash` CoT compaction via Qwen Pro OAuth subscription (`api.qwen.ai/compatible-mode/v1`), `249 / 252` (`98.81%`, `94.05%` Turn-1) machine-code traces silicon-verified on native `x86_64` execution (`PROT_EXEC` `mmap` + `gcc` C-equivalence), `4.41×` faster pace (`62.44%` of 3-constraint Roofline ceiling vs `3.7%` uncontrolled) and `3.53×` lower token waste with `< 0.5 s` live `control.json` hot-mutation.
  - **White-Box Logit Teacher:** `Qwen/Qwen3-4B` (`TRL DistillationTrainer` live 2-model on-policy JSD @ `13.28 GiB`, `1,292.7 s` vs `myron` `ShardFormat` bit-packed Top-128 offline shards `162.86 MiB = 583.14×` compression + selective per-token `token_alpha_kl` `fused_shortlist_topk_kl` @ **`4.745 GiB`**, `99.1 s`, `0 GiB` teacher VRAM).
  - **Self-Distillation & RLVR:** `myron` on-policy mid-`<think>` surgical nudge self-distillation + contrastive `SMPO` (`dev_mc_target` `6.81% → 12.93%` in 16 steps, `100%` win rate) + `GSPO` (`0 GiB` `disable_adapters()` Ref-KL) + `uniform_swa_soup` + exact linear `lora_wise_ft` (`12.50%` dev MC, unlocking `8.33%` raw-hex synthesis `pass@1` on `dev_heldout`) vs `TRL GRPOTrainer` (`5.46 GiB`, `849.3 s`).
  - **Anti-Forgetting & Replay:** `25%` off-policy teacher replay in `TRL` (`31.25%` unseen knowledge retention vs `14.58%` no-replay, Base `66.67%`) vs On-Policy Base-Student Self-Replay + Selective `token_alpha_kl` + `ValDeltaGate` + `lora_wise_ft` in `myron` (`50.00%–56.25%` unseen test knowledge, `68.75%` dev knowledge in `5_myron_topk_kd`).
- **Strict Split Isolation (`NEVER-TRAIN.txt` + `LeakageGuard` Pre-Flight):**
  - **`evals/dev_heldout/` (`NEVER-TRAIN.txt`):** `24` unseen machine-code translation & synthesis tasks + **4 non-saturated general knowledge slices** (`48` items across `math_comb`, `cs_systems`, `logic_quant`, `strict_format`, `62.50%` Base `Qwen3-1.7B` accuracy).
  - **`evals/test_heldout/` (`NEVER-TRAIN.txt`):** `24` unseen raw `x86-64` hex translations (`gcc` + 20 hidden test vectors), `24` unseen raw `x86-64` hex syntheses (`PROT_EXEC` silicon execution), **`4` Capstone Tic-Tac-Toe in Raw x86-64 Machine Code tasks** (`TTT-1..4`, zero Tic-Tac-Toe in train/dev), and `48` unseen non-saturated general knowledge items (`66.67%` Base `Qwen3-1.7B` accuracy).
- **Files:**
  - `myron/harvester.py`
  - `myron/adapters/lora.py`, `myron/backends/torch_cuda/kernels/{chunked_head.py,shortlist_kl.py}`, `myron/recipes/{sft_pref.py,distill_offline.py,rl_grpo.py}`, `myron/weight_ops/wise_ft.py`, `myron/contracts/val_delta.py`
  - `experiments/qwen_machine_code/{x86_verifier.py,build_benchmarks.py,harvest_qwen_sub.py,run_campaign_cuda.py}`
  - `tests/test_slice8_harvester.py`
  - `benchmarks/receipts/{slice8_harvester_control.json,slice8_harvest_full144.json,slice8_qwen_vs_trl_cuda.json}`
- **Hard Pass/Kill Measurement Gate:**
  1. `LeakageGuard` certified `0` 12-word text shingle & `0` 24-byte `.text` binary overlap between `train_pool` (`332` rows) and both `dev_heldout` & `test_heldout` (`NEVER-TRAIN.txt` enforced).
  2. Verified 8-arm matched-parameter (`17,432,576`) head-to-head campaign on `NVIDIA RTX PRO 6000 Blackwell` (`CUDA 13.2`, `torch 2.15.0+cu132`, `trl 1.20.0`), pulling all JSON receipts and tearing down compute to `$0/hr` (`0` active `myron` sandboxes).

---

### Slice 9 — Turnkey External Usability: `myron.hf` PEFT Bridge, `myron.data` Builders, Multi-GPU `torchrun` DDP, CLI & Clean-Room Verification
- **Status:** `measured & shipped`
- **Measured `instabox --gpu` Hardware:** `2× NVIDIA A100-SXM4-40GB` (`39.49 GiB × 2`, `CUDA 13.2`, `torch 2.15.0+cu132`, `transformers 5.27.1`, `peft 0.22.0`) — receipt `benchmarks/receipts/slice9_usability_ddp_cuda.json` (`SHA-256: f02cfe392cb1b1aa1a2f8fc0355ea08102cb3907a78cf8f8e27f001489c7b15e`), torn down to `$0/hr`.
- **Files:**
  - `myron/hf.py` (`WrappedCausalLM`, `discover_hf_trunk_and_head`, `wrap_hf_causal_lm`, `save_peft_pretrained`, `load_peft_pretrained`, `merge_and_save_pretrained`, `merge_peft_wise_ft`)
  - `myron/data.py` (`load_jsonl_rows`, `normalize_chat_messages`, `tokenize_chat_dataset`, `build_sft_batches`, `build_eval_slices`, `build_preference_batches`, `capture_topk_shards`, `load_offline_topk_batches`, `harvest_on_policy_replay`)
  - `myron/backends/torch_cuda/dist.py` (`DistContext`: `torchrun` NCCL/Gloo init, coalesced fp32 trainable-gradient `all_reduce`, rank-sharded streams, rank-0 `ValDeltaGate` broadcast)
  - `myron/backends/torch_cuda/runner.py`, `myron/backends/torch_cuda/rollout_sync.py`, & `myron/adapters/lora.py` (detached-norm DoRA `2.033 GiB` VRAM optimization)
  - `myron/cli.py` (`myron audit-leak`, `myron harvest`, `myron capture-topk`, `myron train`, `myron wise-ft`, `train_causal_lm`, `run_leak_audit`)
  - `pyproject.toml`, `myron/__init__.py`, & `README.md`
  - `tests/test_slice9_usability_hf_cli.py` & `benchmarks/bench_slice9_usability_ddp_cuda.py`
  - `benchmarks/receipts/slice9_usability_ddp_cuda.json`
- **Hard Pass/Kill Measurement Gate (ALL PASSED):**
  1. **Zero-glue `<10`-line Python & 1-command CLI training:** Clean-room `/data/tmp/stranger_cleanroom` (`uv pip install "/data/tmp/myron[hf,dev]"`) certified `myron audit-leak` (`exit 0` clean / `exit 2` planted leak), `myron capture-topk` (`Qwen/Qwen3-1.7B` $\rightarrow$ `16` Top-128 shards, `6.71 MiB = 582.74×` compression in `6.145 s`), `wrap_hf_causal_lm` pre-step-1 split self-check (`split_parity_max_err_bf16 = 0.0` on `Qwen/Qwen3-0.6B`, `10,092,544` `all-linear` params), and 8-line Python `train_causal_lm(..., use_dora=True)` in **`2.033 GiB` Peak VRAM**.
  2. **Bit-exact vanilla HuggingFace `PEFT` round-trip (`0` `myron` imports at serve time):** Isolated `/tmp` subprocess (`assert "myron" not in sys.modules`) loaded trained `rslora_wise_ft` (`392` tensors) and `dora_sft` (`588` tensors) into `AutoModelForCausalLM` + `peft.PeftModel.from_pretrained()`: certified **`0.0` `fp32` and `0.0` `bf16` same-dtype max logit error (`100.0%` top-1 token agreement)** on RsLoRA+WiSE-FT, **`3.77e-5` `fp32` max logit error & `100.0%` `bf16` top-1 agreement** on DoRA, and **`0.0` round-trip `load_peft_pretrained` weight diff**.
  3. **Real Multi-GPU `torchrun --nproc_per_node=2` DDP Parity & Scaling (`2× A100-SXM4-40GB`):** Certified **`max_rank_weight_diff == 0.0` and `rank_loss_abs_diff == 0.0`** across `cuda:0` and `cuda:1` after 12 NCCL `all_reduce` steps, **`1.68×` strong-scaling wall-clock speedup** at iso-global-batch (`32.84 s -> 19.56 s`, `1,650 -> 2,770 tok/s`, `2.031 GiB`/rank), and **`1.94×` weak-scaling throughput (`3,193.5 tok/s`, `96.8%` parallel efficiency)**, with receipt pulled and `myron-ddp2` deleted immediately to `$0/hr`.


---

### Slice 10 — Bigger Cross-Family Campaign: Google `Gemma-3 12B-IT` (`V = 262,208`, Multimodal VLM) Distilled from `Gemma-3 27B-IT` + `qwen4-max` vs HuggingFace `TRL 1.20` over Multi-GPU `torchrun` DDP
- **Status:** `measured & shipped` (`benchmarks/receipts/slice10_gemma3_12b_vs_trl_cuda.json`, `SHA-256: f96d1a8f5e422f602610bb88f8d4177b7a88cccc2c63acd5249307c7dbcdfff1`; `42 passed, 1 skipped` in `pytest`; `$0/hr` auto-teardown verified)
- **Measured `instabox --gpu` Hardware:** `2× NVIDIA A100-SXM4-40GB` (`39.49 GiB × 2`, Compute Capability `8.0`, `CUDA 13.2`, `torch 2.15.0+cu132`, `transformers 5.27.1`, `trl 1.20.0`, `peft 0.22.0`, `vLLM 0.35.0`).
- **Models & Cross-Family Architecture:**
  - **Student Base:** `unsloth/gemma-3-12b-it` (`Gemma3ForConditionalGeneration`, `12.2B` params = `7.2×` `Qwen3-1.7B`, `48` hybrid sliding/global layers, `H = 3,840`, **`V = 262,208`** SentencePiece vocab, `all-linear` text-trunk LoRA `r=16, alpha=32` = `65,470,464` matched trainable params; `vision_tower` & `multi_modal_projector` excluded via `exclude_modules`).
  - **White-Box Top-128 Logit Teacher:** `unsloth/gemma-3-27b-it` (`27.4B` params, `62` layers, `H = 5,376`, `V = 262,208`; measured **`145.30 MiB = 1,006.13×` Top-128 shard compression** in `115.75 s`, `0 GiB` teacher VRAM during student training).
  - **Cross-Family Frontier Trace Teacher:** `qwen4-max` + `qwen3.8-flash` (`api.qwen.ai` via Qwen Pro subscription + `myron.harvester.VerifiedDistillHarvester`, `250/252 = 99.21%` silicon-verified `x86-64` traces + `35/36` replay traces).
- **Files:**
  - `myron/hf.py`, `myron/data.py`, `myron/cli.py`, `myron/recipes/rl_grpo.py`, `myron/harvester.py` (VLM `.language_model` scoping + `exclude_modules`, hot-reload `scaling` sync, multi-token `</think>` boundary matching, `eval_cot_stub`, template-safe `run_leak_audit` `--audit-field`, post-EOS RL masking & DAPO overlong shaping)
  - `experiments/qwen_machine_code/run_gemma3_12b_campaign_cuda.py` & `experiments/qwen_machine_code/README.md`
  - `docs/assets/{myron-header.svg,myron-architecture.svg,myron-benchmarks.svg}` & `{README.md,myron/README.md,benchmarks/README.md,web/README.md}`
  - `benchmarks/receipts/slice10_gemma3_12b_vs_trl_cuda.json`
- **Hard Pass/Kill Measurement Gate (ALL PASSED):**
  1. **Pre-Flight `LeakageGuard` & Step-0 Base `Gemma-3 12B-IT` Calibration:** Certified `0` exact-text, `0` `group_id`, `0` 12-word `spec_text` shingle, and `0` 24-byte `raw_hex` `.text` collisions across `916` train rows vs `NEVER-TRAIN.txt` `dev_heldout` and `test_heldout`; measured Base `Gemma-3 12B-IT` (`0.0%` dev MC, `4.17%` test translation, `50.00%` dev / `47.92%` test 4-slice knowledge with `0.0%` `strict_format`).
  2. **8-Arm Matched-Parameter (`65,470,464`) Head-to-Head (`myron` 2-GPU `torchrun` DDP vs `TRL 1.20.0`):**
     - `4_trl_gkd_whitebox_27b` (`TRL DistillationTrainer`, co-resident `27B -> 12B`) crashed at `step 0` with **`74.791 GiB` CUDA OOM** across `2× A100-40GB`, whereas `5_myron_topk_kd_ddp2` compressed `Gemma-3 27B` logits **`1,006.13×` (`145.30 MiB`)** and trained in **`26.220 GiB`/rank (`0 GiB` teacher VRAM) at `1,563 tok/s` (`1.56×` `TRL` SFT)**, reaching **`68.75%` dev / `62.50%` test retention (`+14.58 pp` vs Base)**.
     - Caught cross-family off-policy replay collapse in `2_trl_sft_replay` & `6_trl_grpo_verifiable` (`qwen4-max` CoTs collapsed unseen `logic_quant` `75.0% -> 33.3%` and `math_comb` `83.3% -> 66.7%`); solved in `myron` (`Arms 3, 5, 7`) via hybrid On-Policy Base-Student Self-Replay (`25/35` verified native `Gemma-3 12B` traces) + selective `token_alpha_kl` + `swa_soup_wise_ft(0.94, 0.88)`, reaching **`12.50%` dev MC (`25.0%` dev translation) in `swa_soup_wise_ft`** and **`66.67%` unseen test knowledge retention (`+18.75 pp` vs Base, `91.7%` `math_comb`, `75.0%` `logic_quant`, `66.7%` `cs_systems`)** while running Stages B+C in **`970.09 s` (`1.96×` faster than `TRL GRPOTrainer`'s `1,897.87 s`)**.
  3. **Zero-`myron` `peft.PeftModel` Serving Verification & `$0/hr` Teardown:** Certified **`bf16_same_dtype_max_logit_err == 0.0`**, **`100.0%` top-1 token agreement**, **`0` missing-key warnings**, and **`myron_imported == False`** on `Gemma3ForConditionalGeneration`, pulled `slice10_gemma3_12b_vs_trl_cuda.json`, and deleted `myron-gemma3-w2` immediately (`0` active `myron` sandboxes).


---

### Slice 11 — Third Architecture Family (`Inkling-2` Looped Sparse MoE, `V = 200,058 / 201,024`, `softcap = 30.0`): `Inkling-2-Mini` (`26.4B`, `48` Effective Loop Visits) Distilled from `drinkme`-Quantized `Inkling-2-Small` (`594B`) on `3,933` Real `gcc`/`objdump` `x86-64` Functions + Hebrew Retention vs `TRL 1.20`
- **Status:** `measured & shipped` (`benchmarks/receipts/slice11_inkling2_mini_vs_trl_cuda.json`, `SHA-256: bab03ab76383531f0e4fd7d3895af63c6b527db4fadeaffd20c36e8d5eb7c0cf`; `benchmarks/receipts/slice11_drinkme_inkling2_small_teacher.json`, `SHA-256: 5fa47fbdf9cc5d342ae0f6aec3bdcb7849c7aa09aa08fbb2c146f0b4822e5b0e`; `1,570+ passed` in `pytest`; `$0/hr` auto-teardown verified)
- **Measured `instabox --gpu` Hardware:**
  - **Teacher Quantization & Top-128 Shard Extraction (`drinkme`):** `4× NVIDIA RTX PRO 6000 Blackwell` (`SM120`, `CUDA 13.2`, `torch 2.15.0+cu132`) streaming `18,432` routed softcapped-SwiGLU experts of `thinkingmachines/Inkling-2-Small` (`594B`) at **`4.1448 bpw` EXL3** (`4.0104 bpw` routed, `kl_nats = 0.011292`, `96.62%` top-1 agreement, `91.85%` top-128 overlap vs natural reference on `84` held-out dev items) and exporting `313` bit-packed Top-128 `200,058`-vocab shards (`559.91 MiB = 767.82×` compression across `1,252` rows / `1,126,644` positions / `678,302` assistant targets).
  - **8-Arm Student Campaign (`myron` vs `TRL 1.20.0`):** `1× NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GiB`, `SM120`, `CUDA 13.2`, `torch 2.15.0+cu132`, `transformers 5.27.1`, `trl 1.20.0`, `peft 0.22.0`), torn down immediately upon receipt verification (`0` active `myron` sandboxes, `$0/hr`).
- **Models & Third-Family Architecture:**
  - **Student Base:** `thinkingmachines/Inkling-2-Mini` (`Inkling2LoopForConditionalGeneration`, `26.4B` total / `3.4B–5.4B` active, `24` physical layers with core layers `6–17` looped `3×` = `48` effective layer visits, `128` routed softcapped-SwiGLU experts top-`8`, `sconv_kernel_size = 4`, `attn_res`, `unpadded_vocab_size = 200,058` / `201,024`, **`final_logit_softcapping = 30.0`**, structured `<|content_thinking|>` / `<|content_text|>` chat template, `9,781,248` matched language-trunk LoRA params across `q/k/v/o_proj.linear`, `gate_proj`, and `relative_position_bias.linear` with `vision_tower`, `mtp`, and `router` excluded).
  - **Same-Family White-Box Teacher (Dogfooding `drinkme`):** `thinkingmachines/Inkling-2-Small` (`Inkling2ForConditionalGeneration`, `594B` total / `17B` active, `48` layers, `384` routed softcapped-SwiGLU experts top-`8`, `H = 4,608`, `I = 2,304`, identical `200,058` tokenizer & `final_logit_softcapping = 30.0`).
- **Files:**
  - `myron/backends/torch_cuda/kernels/{chunked_head.py,shortlist_kl.py,uld_loss.py,selected_logprobs.py}` (`logit_softcap` analytical forward + backward without `[N, V]` autograd tape, plus opt-in Triton max-subtracted `selected_logprobs` + first-index `argmax` inference reduction with small-tile `F.log_softmax` fallback)
  - `myron/hf.py`, `myron/adapters/lora.py`, `myron/cli.py` (Thin-QR SVD rank-`r` weight-space `merge_peft_wise_ft` + `anchor_dir`, nested `.linear` wrapper LoRA discovery/PEFT export, auto `final_logit_softcapping`, `experts_implementation="auto"` `grouped_mm` fast path, `--audit-shingle-k` / `--audit-field`)
  - `myron/contracts/{data_governance.py,secret_scan.py,library_bridge.py,jsonl_audit.py,leak_guard.py,pcm_overlap.py}` (strict thinking/ephemeral-distill marking, `NEVER-TRAIN.txt` inheritance, format-aware [`scrump`](https://github.com/avifenesh/scrump) secret scanning with zero-dependency Python fallback, explicit-file JSONL guard, strict integer `pcm16_md5` + reversible `1/32768`-grid `pcm16_from_normalized`, opt-in mono `16 kHz` `pcm16_landmarks` / `pcm16_overlap_offsets` byte-verified crop/join span detection, bidirectional `rclone` Drive sealing + sibling-staged restore, disk-ceiling cleanup)
  - `myron/backends/torch_cuda/{runner.py,master_weights.py,optimizer_identity.py,partial_resume.py,module_modes.py,finite_update.py,rank_rng.py,recovery_audit.py,backward_probe.py}` & `myron/weight_ops/ema_swa.py` (atomic `fsync` + `os.replace` checkpoints, `resume_identity()`, per-slice `{score, count, aux}` `log.jsonl` telemetry & protected core step fields preserving colliding recipe keys under `recipe_metrics`, multi-rank one-shot/empty stream exhaustion guard, opt-in `torch_strict_optimizer_resume`, `torch_strict_partial_resume` with per-device disjoint byte-span support for flattened cuDNN `nn.LSTM` storage, `torch_preserve_module_modes`, finite-update & per-rank-RNG guards, 1-indexed cosine + device/host FP32 EMA with `ema_start_step`, zero-optimizer `probe_backward`)
  - `myron/recipes/{sft_pref.py,distill_offline.py,rl_grpo.py,orthogonal_signature.py,signature_batching.py,signature_varlen.py,routed_likelihood.py,routed_mtp.py,asr_nbest.py,asr_opportunity.py,asr_token_evidence.py,asr_beam_trace.py,asr_pair_bounds.py,asr_distill.py,asr_sequence.py,asr_transducer.py,asr_transducer_triton.py,asr_transducer_batches.py}` & `myron/{asr_transducer_scores.py,asr_transducer_search.py,asr_transducer_state.py,asr_transducer_joint.py,asr_word_alternatives.py}` (`logit_softcap` auto-threading, hybrid-cache `make_hf_kv_rollout_generator`, DAPO dynamic resampling, `OrthogonalSignatureRecipe` with opt-in `SignatureBatching` DP length chunking & isolated `Qwen3` `varlen_attn`, `RoutedLikelihoodRecipe` & `RoutedMTPRecipe` with FP32 master routed-LoRA mixed-precision guards, synthetic-verified speech/transducer training, multi-mask `summarize_opportunities` repair/risk group-support audit, tiled tie-aware `asr_token_evidence` best/worst rank & gap scoring, post-decoding `asr_beam_trace.trace_reference` beam-attrition audit, partial-reference `asr_pair_bounds.paired_error_bounds` triangle-inequality paired edit/mismatch intervals, position-scoped `WordReference` network + `exact_alternatives` & NumPy beam/logprob/state-cache/scalar-joint primitives)
  - `experiments/qwen_machine_code/{build_real_x86_corpus.py,build_inkling2_mc_dataset.py,run_inkling2_mini_campaign_cuda.py}`
  - `benchmarks/receipts/{slice11_drinkme_inkling2_small_teacher.json,slice11_inkling2_mini_vs_trl_cuda.json,signature_batching_wrx.json,routed_likelihood_wrx.json,mtp_chunked_wrx.json,selected_logprobs_wrx.json}`
- **Hard Pass/Kill Measurement Gate (ALL MEASURED & RECORDED WITH LIMITS):**
  1. **Local Unit, Governance, Restart & Gradient-Parity Suite (`pytest tests/`):** `1,570+ passed` covering `< 2e-5` `fp32` autograd parity on `30.0`-softcapped `chunked_linear_cross_entropy`, `chunked_token_logprobs`, `fused_shortlist_topk_kl`, bounded frozen-head `RoutedAuthorCausalLM`, and max-subtracted `selected_logprobs`; `< 1e-5` Thin-QR SVD weight-space anchored LoRA merge error; `84/84` + `12/12` + `63/63` + `36/36` data-governance / seal-restore / filename / unified role-split & streamed-marker checks + format-aware [`scrump`](https://github.com/avifenesh/scrump) archive/record secret checks (with SHA-256 preimage-witness checksum verification) + exact `655,360`-sample `pcm16_md5` / `pcm16_from_normalized` boundary recovery + `76/76` `pcm_overlap` joined/cropped fragment checks; atomic `trainer_state.pt` / strict optimizer / strict partial frozen-base & disjoint packed-LSTM byte-span / module-mode / finite-update / per-rank RNG / `ema_start_step` / 4-rank Gloo stream-exhaustion & reserved-metric checks; `SignatureBatching` + `Qwen3` `varlen_attn` zero-cross-row isolation checks; and synthetic speech/transducer receipts (`asr_*` including opt-in `early_stop=True` prefix-disjoint intra-frame beam pruning, bounded `TransducerStateScorer` prefix-state caching, `TransducerJoint` byte-exact scalar-vs-batched joint verification, `WordReference` network + opt-in `exact_alternatives=True` whole-phrase supervision, `summarize_nbest_supervision`, `summarize_opportunities`, tiled tie-aware `asr_token_evidence` rank bounds, `38,280`-case exhaustive `asr_beam_trace` reference-attrition tracking, and `6,750`-completion `asr_pair_bounds` partial-reference paired intervals, `NVIDIA GB10` + `Apple M-series`).
  2. **Large Real `x86-64` Compiler Dataset (`3,933` Real `gcc`/`objdump` Functions) + Hebrew Retention Check:** `3,933` silicon-verified `gcc` (`-O1/-O2/-Os`) + `objdump -d -M intel` `x86-64` rows (`2,125` translations, `1,358` syntheses, `450` `rel8` branch drills; `311` near-eval candidates dropped) + `49/52` verified on-policy base `Inkling-2-Mini` English+Hebrew replay traces + held-out `hebrew_reasoning` (`12` dev + `12` test under `NEVER-TRAIN.txt`), certified `0` leaks (`0` exact, `0` group, `0` spec/hex shingle).
  3. **`drinkme` `Inkling-2-Small` (`594B`) Distillation & 8-Arm `Inkling-2-Mini` (`26.4B`) vs `TRL 1.20.0` Head-to-Head (`1× RTX PRO 6000 Blackwell`):**
     - `4_trl_gkd_whitebox_small` (`TRL 1.20.0` `DistillationTrainer`, live `594B -> 26.4B`) hit **`87.24 GiB` CUDA OOM** (`1,143.6 GiB` BF16 co-resident weights required), whereas `5_myron_topk_kd` consumed `drinkme`'s `559.91 MiB` (`767.82×`) Top-128 shards in **`61.356 GiB` (`+744 KiB` teacher VRAM over student-only SFT, `1,069.6 s`)**, lifting `logic_quant` `66.67% -> 91.67%` (`+25.00 pp`) and `cs_systems` `75.00% -> 83.33%` (`+8.33 pp`).
     - `3_myron_sft` (`200K` `30.0`-softcapped Chunked CE + On-Policy Self-Replay + `WiSE-FT 0.98/0.95`) trained **`1.18×` faster (`1,021.3 s`, `844 tok/s` vs `718–729 tok/s`)** and reached **`88.33%` 5-slice unseen test retention (`+1.66 pp` vs Base, `+13.33 pp` vs `1_trl_sft_no_replay`, `+26.66 pp` vs `2_trl_sft_replay`)** with **`37.50%` unseen binary-to-C translation (`+8.33 pp` / `+12.50 pp` C-equiv over matched-replay `2_trl_sft_replay`)**.
     - `7_myron_full_chained` (`Top-128 KD -> Mid-CoT Nudge + SMPO -> OnlineGrpoRecipe DAPO -> dev selection`) reached **`85.00%` 5-slice retention (`+20.00 pp` over `6_trl_grpo_verifiable`'s `65.00%`)**, **`100.0%` held-out `hebrew_reasoning` (`+8.33 pp` above Base, `+50.00 pp` above `TRL GRPO`)**, and **`0.0` `bf16` same-dtype logit error (`100.0%` top-1, `0` warnings, `myron_imported == False`)** in zero-`myron` `peft.PeftModel`.
     - **Explicit Measured Limit:** Unregularized target-only `1_trl_sft_no_replay` achieved higher unseen translation (`45.83%` vs `37.50%` in `3_myron_sft` and `29.17%` in replay/KD/RL arms) at the cost of `-11.67 pp` knowledge forgetting (`strict_format` `100% -> 75%`), and across all `200`-step rank-`16` attention/gate-only LoRA arms (`9.78M / 26.4B = 0.037%`, zero routed-expert adapters) on `Inkling-2-Mini`'s `3×`-looped core, unseen raw-hex `x86-64` synthesis `pass@1` (`0.0%`, up to `6.47%–8.99%` partial vectors) and zero-shot binary Tic-Tac-Toe (`0.0%` `pass@5`) remained at `0.0%`.

### Slice 11 follow-up — Opt-in signature terms and a quantized healed drafter recipe
- **Status:** `measured & shipped`. Code and synthetic CPU tests are on main (`b278019`); the hardware receipt is [`benchmarks/receipts/ntl_signature_and_healed_drafter_blackwell.json`](benchmarks/receipts/ntl_signature_and_healed_drafter_blackwell.json), measured by the NTL authorship session on an RTX 5090 Laptop, a GB10 and 4× RTX PRO 6000 Blackwell.
- **Files:** `myron/recipes/orthogonal_signature.py`, `myron/recipes/healed_drafter.py`, `myron/recipes/__init__.py`, `tests/test_orthogonal_signature.py`, `tests/test_healed_drafter.py`.
- **Compatibility gate (passed):** every new loss term and head layer is off by default. A default head has the same state_dict keys as `8b865ce`, and over five seeds the default loss and every gradient equal the `8b865ce` code exactly.
- **Hardware gate (measured):** report the signature terms against the default loss on the same data and seeds, and the healed drafter's acceptance and memory against an unquantized drafter, before any claim about speed or accuracy.
  - Signature terms, 3 seeds on 36k StyleDistance passages: with every opt-in term on, balanced accuracy trailed the default (matched_dev with the cavity readout 32.46% vs 37.09% at 600 steps, 40.64% vs 42.64% at 1,800). They stay off by default. The cavity readout alone lifted the default's matched_dev on 6 of 6 seed runs but lowered route_dev (48 items). The 641k DeBERTa comparison is confounded by step count and sequence length.
  - Healed drafter, 3 seeds on GLM-5.3-Flash-DFlash2 with a Qwen3-4B-Base trunk: the 4-bit drafter matched the BF16 drafter after healing (4-horizon top-1 12.62% vs 12.52%, τ 1.150 vs 1.151) with 1.88× lower inference peak memory, and cost 591 MiB more training memory without checkpointing. Absolute acceptance is low with this mismatched trunk (τ ≈ 1.15).
- **Triton vocabulary head (measured & shipped, `f09c4d5`):** `chunked_token_logprobs`, `chunked_linear_cross_entropy` and `chunked_frozen_head_logprobs` gain fused Triton post-GEMM kernels, used by default (`backend="auto"`) on SM80+ CUDA for every caller, and `RoutedAuthorMTP` gains an opt-in precompute head. Gate: log-prob error ≤ 1e-6 against the old kernel on an RTX 5090 and an A100, and Myron's full suite on CUDA on the A100 (1,953 passed, 0 failed).


### Slice 12 — One package: drinkme's quantization moves into Myron
- **Status:** `measured & shipped`. Avi decided on 2026-12-17 to merge drinkme into Myron so training and quantization live in one package. drinkme `main` was frozen at `c15f883` and imported with its 88 commits; every moved file kept its bytes. The merged tree passes 1,903 tests (38 skipped). **Hardware gate passed** on one A100 ([`benchmarks/receipts/quant/merge-gate-a100`](benchmarks/receipts/quant/merge-gate-a100/run.json)): both packs load from the merged tree, and Qwen3.8 and Qwen4 match the earlier A100 receipts on frozen identity, host digest, peak memory and validation. The `c15f883` reader held a tmpfs-staged n-gram table twice and hung a 70 GiB box; the merged dual reader maps files on tmpfs or ramfs and reads everything else into one buffer, and on an A100 it loaded Qwen4 in 134.5 s with the table in tmpfs and no second copy. With Avi's OK, `avifenesh/drinkme` is archived read-only (its README points here) and both Hugging Face cards have new revisions that install from Myron; the pinned pack revisions and manifests are unchanged.
- **Why:** Myron's `qwen_style` recipe and two benchmarks import `drinkme.affine`, and drinkme's Inkling-2 receipt code imports `myron.contracts` and `myron.data`. The two packages already depend on each other.
- **Files (reserved):** `myron/quant/` (drinkme's `src/drinkme/` moved whole, every module byte for byte), `drinkme/` (an import alias: `drinkme.X` is the same module object as `myron.quant.X`), `tests/quant/`, `docs/quant/`, `experiments/quant/`, `tools/quant/`, `benchmarks/receipts/quant/`; a `myron quant` CLI subcommand, and a `[quant]` extra with version ranges plus a constraints file with the exact versions the receipts used.
- **Why the modules keep their bytes:** drinkme's receipt checkers hash its modules and scripts and compare them with the receipts. Splitting the package and rewriting imports would make every existing receipt fail its own check. A rehearsal on drinkme `f7cde7c` with this layout gave 296 passed and 8 skipped in `tests/quant` (the same as drinkme alone) and 1,607 passed in Myron's suite.
- **Order:** drinkme fixes its serial non-layer hash in `checkpoint.load` and freezes its main. Its history is imported under `myron/quant` with every commit kept. The history merge only moves files; the next commit adds the alias, the path edits in the tests and verifiers, the CLI and the extra, and switches Myron's own imports to `myron.quant`. Lint fixes come after.
- **Compatibility gate:** the public W8 packs' on-disk contract stays as it is: `drinkme.json`, its format string, field names, and the Hugging Face repo names and revision pins. Both test suites pass on the merged tree.
- **Hardware gate (passed):** on one A100, both packs load from the merged tree with the same `drinkme.json` SHA-256, `device_weight_bytes` and frozen identity as the existing receipts.
- **Done with Avi's OK:** `avifenesh/drinkme` archived; model cards updated in new revisions (Qwen4 `777f794`, Qwen3.8 `d94e6e4`).

### Slice 13 — Universal `myron quant`: any Hugging Face model to the formats serving engines load
- **Status:** `measured & shipped` for the first cut (2026-12-18): Qwen3-8B and Granite-3.3-8B-Instruct in all ten formats ([receipts](benchmarks/receipts/quant/export/run.json)). Each export now gets a noise floor, tail statistics, a PASS/WARN/FAIL verdict and a BF16 repair ladder for failing GGUFs. Open: INT8 W8A8 is not served by vLLM 0.35 on SM100/SM120 (gated on SM89 instead); Granite Q8_0 keeps a flash-attention tail (max 7 nats) even with the repair; head-to-head against AutoRound, GPTQModel and Unsloth GGUFs is next.
- **Why:** `myron.quant` writes only its own formats (`drinkme-affine`, EXL3, MLX affine), so nothing outside Myron can load its output. Users pick a quantizer by "my model in, a file my engine loads out", and by whether the result is still good.
- **Scope, first cut:** `myron quant export MODEL --format F --out DIR` for any Hugging Face causal LM (hub id or local directory, pinned revision recorded):
  - compressed-tensors for vLLM and SGLang through llm-compressor `oneshot`: `w4a16-gptq`, `w4a16-awq`, `fp8` (FP8_DYNAMIC, no calibration), `nvfp4`, `mxfp4`, `w8a8-int8`;
  - GGUF for llama.cpp and Ollama through `convert_hf_to_gguf.py` and `llama-quantize` (`q8_0`, `q6_k`, `q5_k_m`, `q4_k_m`, with an importance matrix below 6 bits);
  - calibration from a JSONL or text file checked by LeakageGuard against an optional held-out set, or a pinned public default;
  - a quality gate on every export: full-vocabulary KL(BF16‖quantized) and top-1 agreement on held-out text (llama.cpp's `--kl-divergence` for GGUF; Myron's own for compressed-tensors), optional lm-eval-harness tasks;
  - a receipt per export: source id and revision, format, versions, wall time, peak memory, output sizes and SHA-256, gate metrics.
- **Files:** `myron/quant/export/` (`formats.py`, `calib.py`, `compressed.py`, `gguf.py`, `gate.py`, `receipt.py`, `cli.py`), `myron/quant/cli.py` (`export` subcommand), `tests/quant/test_export_*.py`, `benchmarks/receipts/quant/export/`.
- **Gate:** on one GPU, Qwen3-8B and one non-Qwen 8B model in every format: the export loads in its target engine (vLLM for compressed-tensors, llama.cpp for GGUF), generates text, and the gate reports KL and top-1 against BF16 on the same held-out text. Compare against the published figures for the same schemes where they exist. Kill a format whose KL is worse than the engine's own reference quantization of the same type.
- **Next:** Myron's fitted-grid W8 and trellis encoders writing into these formats, and head-to-head receipts against AutoRound, GPTQModel and Unsloth's GGUFs.


### Slice 14 — Co-serve: one GPU serves a quantized model and trains QLoRA on the same base
- **Status:** `measured` for the first cut (2026-12-18, one RTX 5090, Qwen3-8B W4A16 GPTQ, vLLM 0.35; [receipts](benchmarks/receipts/coserve/rtx5090-qwen3-8b-w4a16/out/coserve/run.json)). The import is bit-exact on all 252 matrices. Trainer and server differ by 0.024 mean |Δ log-prob|, against the adapter's own 0.45. Eight gated hot swaps under load were all accepted at ~30 ms each (held-out loss 1.536 → 1.304). Training alone runs at 2,957 tok/s. An `idle` governor keeps per-session decode unchanged at 4 sessions (165 tok/s) and at 8K prompts (120 tok/s) while training at 733–802 tok/s; at one session it costs 20% (176 → 140). `greedy` halves serving. `polite` never paused under closed-loop load, so it equals `greedy`. LoRA itself costs vLLM 21% (224 → 176 tok/s per session).
- **Why:** decode is memory-bound, so a serving GPU leaves most of its compute idle. QLoRA freezes the quantized base, so training can share the weights the server already holds and add only an adapter and its optimizer state. Prior art exists (FlexLLM co-serves inference and LoRA fine-tuning with token-level fusion; QeRL trains LoRA on NVFP4 rollouts), but no measurement on one consumer GPU with the trainer on the exact served 4-bit base.
- **Scope, first cut:** `myron coserve`:
  - `verify`: import a compressed-tensors W4A16/W8A16 checkpoint (symmetric integer groups, the file vLLM serves) into Myron's group-affine codes. The map is exact (code = q + 2^(b-1), step = scale, bias = -2^(b-1)·scale, all exact in FP16); the importer refuses any tensor where it is not, and checks its unpacker against compressed-tensors'.
  - `train`: QLoRA (Myron's LoRALinear on the packed base) as a separate process beside `vllm serve`, with a governor reading the server's `/metrics`: `greedy` (always), `polite` (not while requests wait for prefill), `idle` (only when nothing runs). Every N steps a held-out loss gate decides whether the adapter is pushed into the server with `load_lora_adapter` (`load_inplace`).
  - `parity`: per-token log-probs, trainer vs server, adapter on and off, against the adapter's own effect.
  - `bench`: one run per card. `vllm bench serve` closed-loop load (1K/256 at 1 and 4 sessions, 8K/256 at 2) with the trainer off, greedy, polite and idle; a train-only phase; a swap phase with gated pushes under load; a server without LoRA for LoRA's own overhead.
- **Files:** `myron/coserve/` (`layout.py`, `base.py`, `train.py`, `parity.py`, `bench.py`, `cli.py`), `tests/coserve/`, `benchmarks/receipts/coserve/`.
- **Gate:** on one RTX 5090 with Qwen3-8B W4A16 (Myron's own GPTQ export): the import is bit-exact; trainer-vs-server parity is far below the adapter's effect; report serving p50/p95 TTFT and TPOT and per-session tok/s for each trainer mode, and training tokens/s under load as a share of train-only. Worth keeping if a governor mode holds per-session decode within 10% of serve-only and still trains at a useful rate.
- **Next:** a governor that reads request phase (not queue length) so one-session load stops losing 20%; NVFP4 serving (needs an FP4 decode path in the trainer); one process with token-level fusion instead of two processes time-slicing the GPU; MPS SM caps.

### Slice 15 — `myron tether`: the production Qwen4 Tether trainer in Myron
- **Status:** `in_progress` (2026-12-18). Code moved in and a retrain is running on 2× A100 40 GB through `myron tether train`; no receipt yet.
- **Why:** the Tether v4 drafter that serves Qwen4-35B-A3B (published as `Qwen4-35B-A3B-Tether-v4`) was trained by a script in the separate `tether-qwen4` repo. Slice 5's `drafter_tether.py` is a small generic block drafter (2 layers, d=512, cached teacher top-K) that cannot reproduce it: no live teacher, no reads of the target's GDN state and attention pages, no DAgger rollouts. Myron is the default trainer, so the real one lives here.
- **Scope, first cut:**
  - `myron/tether/model.py`: Tether v1–v4 (v4: 393M dense trunk, rank-256 trilinear selector codebooks, zero draft KV, reads 5 QSA KV caches and 5 GDN states of the target, PLE 3-gram lookup).
  - `myron/tether/train.py`: online trainer with an in-process vLLM FP8 teacher; DPACE survival-weighted top-16 shortlist loss, top-128 soft KL, hidden L1 to the teacher's pre-head state, DAgger on-policy rollouts, per-domain non-regression guard on `best/`. New for 40 GB cards: `--cpu-offload-gb` (teacher weights in host RAM) and `TETHER_TOK_WORKERS` (caps tokenizer processes on small-RAM hosts).
  - `myron/tether/vllm_patch.py`: patches vLLM's `qwen4_moe` to expose the hyper-connection state.
  - `myron tether {train,patch-vllm}`.
- **Files:** `myron/tether/`, `myron/cli.py`, `tests/tether/`.
- **Gate:** the retrain (warm start from v4 mega-final, 184,927 conversations incl. 10,222 new multilingual + prose) must beat the published v4 on the per-domain validation (expected tokens per cycle) with no domain regressing, and on memra's 24-prompt Qwen4 4090 benchmark (Tether at depth 5 cutoff 0.3, 268.7 tok/s at 2.49 tokens per round) raise tokens per round.
- **Next:** fold Slice 5's generic recipe onto this model or retire it; a GPU test that runs one training step on a tiny config; receipts into `benchmarks/receipts/tether/`.


### Slice 16 — Muse Glimmer 1.5 on Apple Silicon: Meta's trained INT4 grid as MLX affine weights, gated against BF16
- **Status:** `in_progress` (2026-12-19). The import, its gate and the first oMLX speed runs are measured ([receipts](benchmarks/receipts/quant/glimmer15/run.json)). The 48 GB build is measured and published. Open: speed at full context (the int8 attention kernel in oMLX, the prefix cache at 250K tokens and more), three full-context sessions at once, a quality gate for quantized KV at long context, video input.
- **Why:** Meta ships Glimmer 1.5 with quantization-aware-trained INT4 weights: groups of 256 with one FP16 scale and one fractional zero point. No MLX engine loads them, and Meta measures +3.1% to +3.7% perplexity for re-rounding them on another grid. MLX affine kernels read groups of 32, 64 or 128.
- **Scope, first cut:**
  - `myron quant import-glimmer SRC OUT [--group 64|128] [--dtype bf16|fp16|fp32]`: copies every code byte, repeats each trained scale and bias over the finer groups, and picks the stored scale and bias pair closest to the trained BF16 weights. Works for the model (language tower, PTQ vision encoder) and for the DFlash-2 assistant. A second pass re-reads both checkpoints and refuses any changed code or copied tensor.
  - `tools/quant/glimmer_gate.py`: scores checkpoints against the BF16 release with one layer in memory at a time, so the 59.6 GB reference runs on a 64 GB Mac. Kinds: `bf16`, `trained` (the INT4 release decoded to its trained BF16 weights), `mlx` (an import), `rtn4|5|6|8` (BF16 rounded on the fly, the floor for a build of our own).
  - `tools/quant/bench_chat.py`: cold prefill and sampled decode against a local server, sized prompts or a task file.
- **Files:** `myron/quant/glimmer.py`, `myron/quant/cli.py` (`import-glimmer`), `tests/quant/test_glimmer_import.py`, `tools/quant/glimmer_gate.py`, `tools/quant/glimmer_panel.py`, `tools/quant/bench_chat.py`, `benchmarks/receipts/quant/glimmer15/`.
- **Gate:** every code byte equals the release; KL(trained‖import) sits at the noise floor of the BF16 model scored twice with different batching; report KL(BF16‖build), top-1 agreement and perplexity on held-out text, and decode speed in the serving engine with the model card's sampling settings.
- **Measured (Mac mini M5 Pro 64 GB, oMLX 0.8.7, MLX 0.32.5, 32,704 held-out positions):**
  - Import: 718 modules, all codes identical, 132 s. Trained against import: KL 0.00043 with BF16 scales, 0.00017 with FP16 scales; the noise floor is 0.00029. Same speed for both scale types.
  - Against BF16: Meta INT4 KL 0.060, top-1 91.4%, perplexity 4.441 (BF16 4.272). BF16 rounded with no calibration at group 64: 4-bit 0.055 / 92.1% / 4.443, 5-bit 0.015 / 95.9% / 4.333, 6-bit 0.0043 / 97.7% / 4.287, 8-bit 0.0008 / 99.0% / 4.271.
  - Decode over eight mixed tasks (9,216 sampled tokens each): group 128 plain 17.6 tok/s, group 64 plain 16.4. With the DFlash-2 assistant: 34.5 tok/s at group 64 against 22.6 at group 128. Greedy text with a drafter equals greedy text without one.
  - Drafter precision on a group-128 target: BF16 assistant quantized to 4 bits by oMLX 29.7 tok/s, left in BF16 26.9, with equal acceptance (80%).
  - 116K-token prompt, group 64, plain decode: BF16 KV 13.2 tok/s and 1.44 GB of KV; 8-bit KV 14.9 tok/s and 0.74 GB; 4-bit KV 15.1 tok/s and 0.38 GB. Prefill 331 to 339 tok/s.
- **Next:** fit a build to a memory budget and a session count (the planner needs a Glimmer model spec and the measured 13.3 KB of BF16 KV per token); a calibrated 5- or 6-bit build from BF16 and a 3-bit-class build; score quantized KV at long context; in oMLX: the 1.5 image position order and video, group-128 verify kernels, the trained block of 16, pre-quantized drafts left as shipped.
- **Measured, second round (2026-12-19, calibration-clean panel):** oMLX's calibration text overlapped the first panel (52 exact texts, 106 shared 12-word runs; every tool-call row and 35 prose rows). `glimmer_panel.py --exclude` now drops such rows and the audit passes with zero hits. On the clean panel: Meta INT4 KL 0.056 / top-1 92.3% / perplexity 4.137 (BF16 3.999); BF16 rounded at 4, 5, 6, 8 bits 0.053 / 0.0148 / 0.0042 / 0.0008; **oQ5e built from BF16 (20 minutes, 22 GB with the BF16 vision encoder) 0.0082 / 97.0% / 4.015**. oQ5e decodes at 13.4 tok/s plain and 31.7 to 32.1 with a drafter, against 16.4 and 34.5 for the INT4 import at group 64.
- **Where a verify cycle goes:** MLX 0.32.5 quantized matmul takes the same time for 1 and for 16 rows, at group 64 and 128 and at 4 to 8 bits (`tools/quant/qmm_rows_bench.py`). The model's own forward with 9 query rows costs 1.12 (group 64) to 1.22 (group 128) times one row, about 70 ms (`tools/quant/verify_rows_profile.py`). The server's cycle costs 88 ms at group 64 and 150 ms at group 128. The gap is in the speculative path, not in the kernels. Open.
- **Fit targets:** KV stays at 8 bits (6.4 KB per token over the 13 global layers). One session on a 24 GB Mac and three on a 48 GB Mac at full context; the 5-bit build is the 48 GB candidate.
- **Measured, third round (2026-12-19):** review fixes landed (verify bounds the error and decodes the written bytes; the import writes to a temporary directory and only keeps verified output). The gate now rounds from float32: rounded rows 0.0527 / 0.0146 / 0.0039 / 0.0005 at 4, 5, 6, 8 bits. Long windows (4096 tokens, 65,520 positions, BF16 perplexity 3.029): Meta INT4 import 0.072 / 92.7% / 3.184, oQ5e 0.0116 / 97.3% / 3.050. Image input passes on both builds; video is unchecked.
- **Verify cycle, closed:** the overhead was oMLX routing verify rows to its own kernels where MLX 0.32.5's tensor-unit qmm is faster (9 rows: 160 ms armed against 69 ms stock at group 128; 94 against 71 at group 64; `tools/quant/verify_route_profile.py`). With each routed shape timed once against stock: **45.1 tok/s on the group 128 import (22.6 before), 41.2 on group 64 (34.5 before)**. Upstream change prepared.
- **Fit target, revised:** one target only, three full-context sessions on a 48 GB Mac with 8-bit KV. Measured: the 5-bit build with the drafter loads at 26 GB and three sessions of 55K to 78K tokens peak at 31 GB; three 1M-token sessions need 18.6 GiB of KV, so the build for this target must be about 17 GiB of weights. `pending`: a fitted build of our own at that size, batched speculation (decode fell to 7.4 to 7.9 tok/s with two sessions), the trained draft block of 16 (16 rows cost 71 ms against 69 for 9), long-context verify with 8-bit KV (139 to 159 ms per cycle at 55K to 78K tokens).
- **Measured, fourth round (2026-12-19, the 48 GB build):** language weights from BF16 with oMLX's oQ4e at 4 bits and group 128 (98 modules at 5 bits, 5 at 6), joined with Meta's quantized vision tower by `myron quant graft-glimmer-vision`. 16.55 GiB. Clean panel: **KL 0.0343 / top-1 94.1% / perplexity 4.082** (Meta INT4 0.056 / 92.3% / 4.137); the gate ran before the vision swap, which copies the language tensors byte for byte. 40.5 tok/s with the drafter and the routing fix, 20 GB loaded, image input passes. One session of 988,218 prompt tokens with 8-bit KV: 6.4 GB of KV, 29 GB peak, cold prefill 131 tok/s (2 h 05 min), decode 9.9 tok/s.
- **Where full context goes (`tools/quant/context_depth_profile.py`, caches fabricated at depth, within 3.5% of the real run):** at 1M tokens a 2,048-token prefill chunk takes 25.8 s, about 21.9 s of it global attention (instrumented pass) at 10.2 to 10.7e12 multiply-accumulates per second, close to what this GPU does with exact attention. Decode: a one-row step 96 ms, a 9-row verify 319 ms, about 239 ms of it (instrumented pass) oMLX's int8 attention on the 13 global layers (18.3 ms per layer for 9 rows; MLX's fused attention on BF16 takes 6.1 ms for 6 rows). A plain step is 10.4 tok/s, so the drafter buys nothing at this depth today.
- **Prefix cache (`tools/quant/cache_probe.py`):** with oMLX's paged SSD cache on and 8-bit KV, a 91,345-token prompt costs 262 s cold, then 2.35 s for the next turn, 4.6 s for another task on the same document and 1.7 s after a server restart (server times; the client waits about 3.5 s more on the first request after a start). On disk it takes 47 KB per token, 40 KB of it the BF16 state of the 39 sliding layers saved at every 2,048-token block.
- **Next:** in oMLX: multi-row int8 attention for verify at depth, the last layer's unread attention output in 8-bit prefill, the size and restore time of the cache at 250K tokens and more, batched speculation, the trained draft block of 16. Measure: three full-context sessions at once with the cache on, the stock GPU memory limit of a 48 GB Mac, quantized KV against BF16 KV on output quality, video input, greedy identity with the drafter on the 48 GB build.
- **Published:** `Avifenesh/Muse-Glimmer-1.5-30B-INT4-MLX` and `Avifenesh/Muse-Glimmer-1.5-30B-INT4-assistant-MLX`, `Avifenesh/Muse-Glimmer-1.5-30B-oQ4e-MLX` (the 48 GB build) and `Avifenesh/Muse-Glimmer-1.5-30B-INT4-assistant-MLX-g128` on Hugging Face.
