# `myron` — Engineering Working Journal

Chronological lab notebook tracking SOTA research, architectural decisions, hardware benchmarks, failure modes, and verified receipts. Every entry corresponds to reproducible code and measured outputs in `benchmarks/receipts/`.

---

## 2026-12-14 · Entry 001 — Clean-Sheet Genesis & SOTA Audit for Giant-Vocab Post-Training

### 1. Problem Statement: Why Existing Trainers Repeatedly Forced Custom Scripts
Audited five custom post-training codebases built over the last two months (`tether-qwen4`, `halo-nemotron` cached DDP drafter, `halo-private` `DeltaSidecar` / `Delta-Mamba-2`, `halo-hq/self_distill`, `mini-train` MLX `DFlash2`, and the dual-track Hebrew STT `Qwen3-ASR` + `Nemotron-3.5-RNNT` pipeline) against current open-source engines (`Axolotl`, `LLaMA-Factory`, `Unsloth`, `TRL`, `ms-swift`, `verl`, `DistillKit`, `EasyDistill`).

**Root structural defect across off-the-shelf frameworks:**
- Every major trainer couples its outer distributed loop (DDP/FSDP2, gradient accumulation, checkpointing, LR scheduling, eval callbacks) to an `AutoModelForCausalLM(input_ids)` assumption and promotes `best` checkpoints via a scalar `eval_loss` or mean reward.
- Whenever a workload consumes **page-cached hidden-state superbatch shards** (120B drafters), **non-causal anchored blocks** (`[token[a], MASK × (B-1)]`), **borrowed serving-quantized heads + CPU 3-gram PLE tables**, or **multi-lookahead streaming audio frames**, the inheritance hierarchy breaks and forces a standalone training loop.

**Architectural decision:**
- Build `myron` as a clean-sheet standalone engine around a 5-hook `TaskRecipe` composition seam (`build_state`, `build_data`, `parity_gate`, `forward_and_loss`, `evaluate_slice`) backed by pure-Python **Layer 0 Contracts** (`LeakageGuard`, `ShardFormat`, `ParityGate`, `ValDeltaGate`, `LibraryBridge`) and two native execution backends (`backends/torch_cuda` and `backends/mlx_metal`).

### 2. SOTA Research — Giant-Vocab (`V = 248,320`) Loss & Distillation Kernels
Reviewed current 2025–2026 large-vocabulary head optimizations:
1. **Apple Cut Cross-Entropy (CCE, Wijmans et al.)** and **LinkedIn Liger-Kernel (`LigerFusedLinearCrossEntropyLoss`)**:
   - Tile hidden states `[N, D]` in chunks so full `[N, V]` logits never hit global HBM, dropping classifier-head peak VRAM from `18–28 GiB` down to `< 1 GiB` on `248K–262K` vocabularies.
   - **Limitation:** Hard-label CE only (`1` gold index per token). Cannot supervise sparse Top-$K$ teacher distributions, compute residual tail-mass KL, or extract Top-16 speculative candidate shortlists + D-PACE survival weights in the same projection.
2. **Liger `LigerFusedLinearJSD` & `TRL GKDTrainer`**:
   - Compute chunked dual projections (`student_h @ W_s^T` and `teacher_h @ W_t^T`) online in fp32.
   - **Limitations:** Requires holding **both** teacher and student live in VRAM (impossible on 1–2 GPUs when distilling 100B+ teachers), runs **two** full-vocab forward projections per chunk, and suffers bf16 subnormal underflow on `248K` tails unless carefully stabilized in fp32 log-space.
3. **Arcee `DistillKit` Offline Logit Compression**:
   - Solves the `~497 GB / 1M tokens` raw fp16 logit storage explosion via quantized Top-$K$ offline caches, but relies on HF `Trainer` CausalLM plumbing without fused shortlist/D-PACE or analytical single-GEMM `grad_h`.

**`myron` Kernel Design (Slice 1 + Slice 2 Target to Measure on `instabox`):**
- **`ShardFormat` Offline Top-$K$ Bit-Packing:** Stores `uint24` vocab IDs (3 bytes, supporting `V` up to `16.7M`) + `int8` error-diffused quantized logprob deltas relative to `top1` + `fp16` `(top1_logp, tail_logmass)`. For `K = 128` at `V = 248,320`: `128 × 4 + 4 = 516 bytes/token` (`0.504 KB/tok` vs `496.64 KB/tok` dense fp16 = **`985.4×` compression**).
- **`FusedChunkedCE` & `FusedShortlistTopKKL` (`torch.autograd.Function`):**
  - Projects `[chunk, D] @ W^T` once (`chunk = 2,048`), upcasts the tile to fp32 only inside the `2,048 × V` scratch window (`~1.90 GiB` peak vs `30.31 GiB` unchunked 2-model KL at `N = 8,192`), computes exact online `logsumexp`, blends hard CE + sparse Top-$K$ Forward/Reverse KL with exact residual tail-mass conservation (zero subnormal NaNs), optionally extracts Top-16 candidates + D-PACE survival weights, writes analytical `dL/dz` in-place, and computes `grad_h = dL/dz @ W` (+ optional `grad_W = dL/dz^T @ h` when `lm_head` is unfrozen) with **zero PyTorch autograd graph over `[N, V]`**.

### 3. Next Action (Slice 1 & Slice 2 Delivery + Measurement)
- Implement Slice 1 (`contracts/`, `protocol.py`, `torch_cuda` & `mlx_metal` runners, `LengthMatchedGroupSampler`) and Slice 2 core (`chunked_head.py`, `shortlist_kl.py`, `lora.py`, `sidecars.py`, `ema_swa.py`, `wise_ft.py`, `sft_pref.py`).
- Provision an `instabox` GPU (`--meta project=myron`), run the full test & CUDA benchmark suite (`V = 248,320`, `N ∈ {2048, 4096, 8192, 16384}`), pull `benchmarks/receipts/slice1_2_cuda.json`, delete the sandbox immediately, and publish the empirical measurements into `JOURNAL.md`, `PLAN.md`, and `web/`.

---

## 2026-12-14 · Entry 002 — Slices 1 & 2 Measured on `instabox` RTX PRO 6000 Blackwell (`CUDA 13.2`)

### 1. Pre-GPU Bugs Caught by Local Deterministic Tests (`tests/test_slice1_2.py`)
Before provisioning cloud GPU compute, two subtle correctness traps surfaced in local CPU tests (`0.78s`):
1. **`torch.is_grad_enabled()` inside `torch.autograd.Function.forward`:** PyTorch forces `is_grad_enabled() == False` inside custom `Function.forward`. Checking `is_grad_enabled()` skipped analytical `grad_h` accumulation during training. Switched both `chunked_head.py` and `shortlist_kl.py` to inspect `ctx.needs_input_grad`, which properly suppresses `grad_h` under `with torch.no_grad():` while computing single-pass analytical gradients during training.
2. **Preempted slot LR schedule drift (`stop_at_step` vs `total_steps`):** Stopping a run early by setting `total_steps = 4` instead of `8` shortened the cosine decay denominator and produced a `3.53e-4` loss drift upon resume. Added `RunConfig.stop_at_step` so time-boxed or step-boxed preemption preserves the full planned cosine horizon; kill-and-resume loss drift dropped to **`0.0`**.

### 2. Hardware Environment & Sandbox Lifecycle
- **Sandbox:** `kiln-bench-s12` (`instabox create --gpu pro6000 --meta project=myron --delete-after 1h`)
- **Hardware:** `1× NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GiB` VRAM, Compute Capability `12.0`, 44 vCPUs, 144 GiB RAM)
- **Software:** `torch 2.15.0+cu132`, `CUDA 13.2`, `triton 3.9.0`, Python `3.12.15`
- **Receipt:** `benchmarks/receipts/slice1_2_cuda.json` (`SHA-256: b6e2036a9e6cc4aa6234b79a5cf350ab724199333857b4ec94754c3dcf8c00fa`)
- **Hygiene:** Receipt pulled and `kiln-bench-s12` deleted immediately (`0` active `myron` sandboxes, `$0/hr` idle spend).

### 3. Empirical Measurements (`V = 248,320`, `D = 2,048`, `K = 128`, `chunk_size = 2,048`)

| Active Tokens `N` | Unchunked CE (`GiB` / `tok/s`) | Unchunked 2-Model KL (`GiB` / `tok/s`) | `myron` Chunked CE (`GiB` / `tok/s`) | `myron` 1-GEMM Shortlist+Top128-KL (`GiB` / `tok/s`) | KL VRAM Reduction & Speedup |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`2,048`** | `7.58 GiB` · `76,690` | `13.26 GiB` · `32,690` | `3.80 GiB` · `65,664` | `3.80 GiB` · `41,104` | **`3.49×` lower VRAM · `1.26×` faster** |
| **`4,096`** | `15.16 GiB` · `71,990` | `26.52 GiB` · `31,824` | `5.70 GiB` · `66,468` | `6.65 GiB` · `41,153` | **`3.99×` lower VRAM · `1.29×` faster** |
| **`8,192`** | `30.31 GiB` · `76,563` | `53.05 GiB` · `32,890` | `5.71 GiB` · `66,881` | `6.67 GiB` · `41,638` | **`7.95×` lower VRAM · `1.27×` faster** |
| **`16,384`** | `60.63 GiB` · `76,158` | **`OOM (> 94.97 GiB)`** | **`5.75 GiB`** · `67,248` | **`6.70 GiB`** · **`41,827`** | **Eliminates 95 GiB OOM (`>15×` lower)** |

**Additional Verified Gate Metrics on Blackwell CUDA:**
- **`248,320`-Vocab FP32 Analytical Gradient Parity:** `loss_abs_err = 0.0`, `grad_max_abs_err = 3.42e-10`, `cosine_similarity = 1.000000`.
- **4-Rank Skewed-Length (`512..16,384`) Straggler Bubble (`2,048` seqs, `bs=4/rank`):** Naive random batching wasted **`66.93%`** of step capacity in NCCL straggler/padding bubbles; `LengthMatchedGroupSampler` reduced bubble waste to **`2.52%` (`26.61×` reduction)**.
- **Bit-Packed Top-128 Teacher Shard (`V = 248,320`):** **`516.0 B/tok`** vs `496,640 B/tok` dense fp16 = **`962.48×` compression** (`MAE = 0.02348` nats).
- **CUDA Mid-Run Kill/Resume (`DoRA` + `DeltaSidecar` + `CpuEmaTracker`):** Step-10 uninterrupted loss `8.37617445` vs step-5 killed-and-resumed loss `8.37617445` (**`abs_diff = 0.0` bit-exact**).

### 4. Engineering Follow-Up Note (Python Loop Tensor Lifetime)
Peak head delta stabilized at a flat `5.75 GiB` (`chunked_ce`) and `6.70 GiB` (`fused_shortlist_kl`) independent of `N` from `4K` to `16K`, ~3× the raw `1.90 GiB` `[2048, 248320]` fp32 tile because Python keeps the previous loop iteration's `z` / `grad_z` / `gz_cast` references alive until reassigned in the next iteration. Reusing a preallocated `[chunk_size, V]` scratch buffer (or explicitly freeing temporaries at the end of each tile iteration) in Slice 3 will drop the flat ceiling below `~2.8 GiB` for 16–24 GB consumer GPUs (`rtx4090`).

---

## 2026-12-14 · Entry 003 — Slice 3 Measured: Preallocated `2.44 GiB` 248K-Vocab Tiles & 4-Regime Distillation (`ULD` Subset-Mass Fix)

### 1. Mathematical Bug Caught in Literature-Style Cross-Tokenizer Hybrid ULD
While unit-testing `hybrid_cross_tokenizer_uld_loss` (`myron/backends/torch_cuda/kernels/uld_loss.py`) across mismatched vocabularies (`V_teacher = 180`, `V_student = 120`, 40 shared surface pieces), naive partial-support KL $\sum_{k \in M} p_k (\log p_k - \log q_{\pi(k)})$ drove `matched_kl_loss` to `0.0` while *increasing* the Optimal-Transport sorted-$L_1$ error (`0.648 → 1.015`).

**Root cause (Subset Mass Collapse):**
- Gibbs' inequality ($\operatorname{KL}(P \| Q) \ge 0$) only holds over a full probability simplex summing to `1.0`. Over a proper matched subset $M$ with teacher mass $m_T = \sum_{k \in M} p_k < 1$, the student can push its matched subset mass $m_S = \sum_{k \in M} q_{\pi(k)} \to 1.0 > m_T$, making $p_k(\log p_k - \log q_{\pi(k)})$ negative and starving all unmatched subwords.
- **Fix:** Added exact unmatched-complement mass conservation $(1 - m_T)\log\frac{1 - m_T}{1 - m_S}$ so $(p_{k \in M}, 1 - m_T) \| (q_{\pi(k) \in M}, 1 - m_S)$ forms a proper 2-partition simplex divergence. Both `matched_kl_loss` and `ot_l1_loss` then decreased monotonically together (`14/14` tests passing in `0.84s`).

### 2. Hardware Environment & Sandbox Lifecycle
- **GPU Cascade:** Checked `rtx4090` (`no_capacity`) $\rightarrow$ `rtx5090` (`1 queued`) $\rightarrow$ provisioned `myron-bench-s3` on `pro6000` (`NVIDIA RTX PRO 6000 Blackwell`, `94.97 GiB`, `CUDA 13.2`, `torch 2.15.0+cu132`) in 6s, and enforced a hard `24.0 GiB` per-process allocator cap (`torch.cuda.set_per_process_memory_fraction`) to certify 24 GB consumer-GPU viability alongside apples-to-apples Blackwell timings.
- **Receipt:** `benchmarks/receipts/slice3_cuda.json` (`SHA-256: d9427cf015ea641a7a666ad851474a49c5e1e8899dfc77fdaa83d6d5f0b26e8a`).
- **Hygiene:** Receipt pulled and `myron-bench-s3` deleted immediately (`$0/hr` idle spend).

### 3. Empirical Results (`V = 248,320`, `N = 16,384` Active Tokens, `D = 2,048`)

| Kernel Configuration (`N = 16,384`, `V = 248,320`) | Peak Head VRAM Delta | Median Step Time | Throughput (`tok/s`) | Hard `24.0 GiB` Cap |
| :--- | :--- | :--- | :--- | :--- |
| **Unchunked 2-Model KL** *(Slice 2 baseline)* | **`OOM (> 94.97 GiB)`** | — | — | Fails (`>95 GiB`) |
| **`myron` Slice 2 Dynamic-Alloc `shortlist_kl` (`C=2048`)** | `6.70 GiB` | `391.71 ms` | `41,827` | Passes |
| **`myron` Slice 3 Preallocated `shortlist_kl` (`C=2048`)** | **`4.81 GiB` (`-28.3%`)** | **`331.11 ms`** | **`49,483` (`+18.3%`)** | **Passes** |
| **`myron` Slice 3 Preallocated `shortlist_kl` (`C=1024`)** | **`2.44 GiB` (`2.75×` lower)** | **`348.86 ms`** | **`46,964` (`+12.3%`)** | **Passes (`2.44 GiB`)** |
| **`myron` Slice 3 Preallocated `chunked_ce` (`C=1024`)** | **`2.43 GiB` (`24.9×` vs unchunked CE)** | `265.06 ms` | `61,812` | **Passes (`2.43 GiB`)** |

**Cross-Tokenizer Hybrid ULD & Mid-CoT Surgical Nudge Measurements:**
- **`151,936` (Qwen) $\rightarrow$ `128,256` (Llama/Nemotron) Hybrid ULD (`D = 2,048`, `3,073` synchronized byte spans over `3,510` tokens):** **`3.47 GiB`** peak VRAM delta, **`97.89 ms` (`35,858 tok/s`)**, compatible with offline bit-packed Top-128 shards (`0 GiB` teacher VRAM).
- **Mid-CoT Surgical Nudge Harvester (`distill_nudge.py`):** `20/20` (`100%`) deterministic verifier repairs completed via raw `/v1/completions` prefill splicing and encoded into paired assistant-masked `SftBatch` + `SMPO` `PreferenceBatch` tensors.
- **Diagnostic Breakdown Note (Synthetic Un-Pretrained Teacher Entropy):** In `bench_offline_topk_kd_vs_sft`, an un-pretrained randomly initialized 3-layer `4,096`-vocab Transformer teacher outputs near-uniform white-noise distributions (`KL = 0.2521` nats from initialization), leaving negligible dark-knowledge structure above sampling noise (`0.2530` KD vs `0.2533` SFT in 80 steps), whereas peaked teachers (`scale >= 2.5` in `test_offline_topk_kd_beats_hard_sft_on_teacher_kl`) show clear KL separation. Real pretrained teacher-student pairs (`Qwen3` / `Nemotron`) should be used whenever benchmarking downstream quality deltas rather than random-weight teacher networks.
