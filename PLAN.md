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

### Slice 4 — Online RL (`GRPO` / `GSPO`) with Live `vLLM` / `SGLang` Delta Weight Sync
- **Status:** `next_up`
- **Files:**
  - `myron/backends/torch_cuda/rollout_sync.py`
  - `myron/recipes/rl_grpo.py`
- **Hard Pass/Kill Measurement Gate:**
  1. Sub-second LoRA/sidecar delta weight broadcast to live rollout engine + `ParityGate` logprob agreement (`< 0.02` nats).
  2. Active-token loss normalization + `disable_adapter()` zero-extra-VRAM reference KL verified on verifiable reward benchmark with zero non-target slice regression.

---

### Slice 5 — Zero-KV Speculative Drafters (`Tether` & `DFlash2`, Live + Cached-Shard, CUDA + MLX)
- **Status:** `pending`
- **Files:**
  - `myron/recipes/drafter_tether.py`
  - `myron/backends/mlx_metal/{omlx_bridge.py,serve_ab.py,kernels/}`
- **Hard Pass/Kill Measurement Gate:**
  1. Pre-step-1 `ParityGate` pass (`< 1e-5`) against `vLLM`, `SGLang`, and `oMLX`.
  2. Multi-GPU anchors/sec throughput saturation + unassisted `expected_tokens_per_cycle` (`τ`) climb passing all 6 `[VAL-DELTA]` domain slices.

---

### Slice 6 — Streaming Audio Transducers (`FastConformer-RNNT`) & Multimodal Audio-LM/VLM
- **Status:** `pending`
- **Files:**
  - `myron/backends/torch_cuda/kernels/rnnt_loss.py`
  - `myron/recipes/audio_mm.py`
- **Hard Pass/Kill Measurement Gate:**
  1. `INT32`-safe CUDA `rnnt_loss` across streaming lookahead chunks `{0, 3, 6, 13}` + closed-form empty-target `<blank>` loss yielding `0.0%` non-speech hallucination.
  2. Multi-stage `SFT -> Verifiable ASR GSPO -> (α_tower, α_lm) WiSE-FT` pareto selection verified with zero GPU audio-loader starvation.

---

### Slice 7 — Autonomous Fleet Stage-Chainer, Live Server A/B Certifier & `ml-library` Sealer
- **Status:** `pending`
- **Files:**
  - `myron/fleet/chainer.py`
- **Hard Pass/Kill Measurement Gate:**
  1. Unattended multi-stage execution (`audit -> train -> WiSE-FT -> serve A/B -> SHA-256 MANIFEST.json`) with clean `instabox` auto-teardown (`$0/hr` post-run spend).
