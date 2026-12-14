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
