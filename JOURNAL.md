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

---

## 2026-12-14 · Entry 004 — Slice 4 Measured on `instabox` `2× A100-SXM4-40GB`: 248K-Vocab RL Logprobs, `19.7 ms` Delta Sync & `DAPO`/`GSPO`

### 1. SOTA Synthesis & Pre-GPU Causal-Context Catch
Implemented all four 2025–2026 RLVR modes in `myron/recipes/rl_grpo.py` (`grpo`, `dapo` asymmetric Clip-Higher `[0.80, 1.28]` + global active-token normalization + dynamic zero-std group filtering, `dr_grpo` unbiased constant-length denominator, and Qwen3 `gspo` sequence-likelihood geometric ratio) backed by `chunked_token_logprobs` and `AdapterDeltaSyncManager` (`InProcess`, `vLLM load_inplace=True`, `SGLang /update_weights_from_disk`).
- **Pre-GPU test catch:** An initial token-local test stub without causal prefix pooling jumped `7.2×` on prompt 0 (`44.8%`) while sharing continuation logits with prompt 1 (`8.3%`); adding causal prefix conditioning gave clean multi-prompt conditional separation (`17/17` local tests passing in `0.93s`).

### 2. Hardware Environment & Multi-Tier Cascade
- **Cascade:** `h100` reported `kernel_unavailable` on `gpu@2026-12-10` and `--fail-fast` immediately provisioned `myron-bench-s4` on **`a100:2` (`2× NVIDIA A100-SXM4-40GB`, `39.49 GiB`/GPU, Compute Capability `8.0`, `CUDA 13.2`, `torch 2.15.0+cu132`)**.
- **Receipt:** `benchmarks/receipts/slice4_cuda.json` (`SHA-256: 78f15fe9d30a6d32a72aab1001b577557cca1bc204dab58908f147618216cddd`), sandbox deleted immediately (`$0/hr` idle).

### 3. Empirical Results on 40 GB A100 (`V = 248,320`, `D = 2,048`)
- **`248,320`-Vocab Per-Token RL Logprobs (`TRL`-style unchunked `F.log_softmax` vs `myron chunked_token_logprobs`):**
  - `N = 4,096`: `15.16 GiB` (unchunked) vs **`2.37 GiB` (`6.40×` lower VRAM)** @ `40,000 tok/s`.
  - `N = 8,192`: `30.31 GiB` (unchunked) vs **`2.37 GiB` (`12.80×` lower VRAM)** @ `39,647 tok/s`.
  - `N = 16,384`: Unchunked `TRL`-style **CRASHED WITH CUDA OOM (`> 39.49 GiB`)** on A100-40GB; `myron chunked_token_logprobs` ran in a flat **`2.37 GiB`** @ **`40,010 tok/s`**.
- **Live Adapter Delta Broadcast (`LoRA + DeltaSidecar`):**
  - Payload shrunk **`8.62×`** (`5.25 MiB` delta vs `45.25 MiB` compact trunk; `>1,000×` on 30B+ trunks).
  - In-memory GPU delta sync median: **`19.67 ms`**; atomic PEFT `.safetensors` disk stage + sync (`vLLM`/`SGLang` hot-reload path): **`38.40 ms`**; post-sync logprob parity error: **`0.0` nats**.
- **30-Step CUDA RLVR Policy Climb (`0 GiB` `disable_adapters()` Reference KL):** Both `DAPO` and `GSPO` climbed **`84.7×` (`0.0059 → 0.5000`)** in 30 steps at **`0.1358 GiB`** total training peak VRAM delta.


---

## 2026-12-14 · Entry 005 — Slice 5 Measured on Bare-Metal `24 GB RTX 4090`: Zero-KV Tether Drafters at `V = 248,320` & `oMLX` Exporter

### 1. SOTA Synthesis (`Tether` / `DFlash` vs `EAGLE-3` & `Medusa`)
- **KV-Bearing Drafter Bottleneck:** Autoregressive feature drafters (`EAGLE-2/3`, `HASS`) maintain their own draft KV cache alongside the target model and perform sequential per-slot head projections, while `Medusa`-style independent heads lack intra-block token coordination across slots `2..B-1`.
- **`myron` Zero-KV Block-Parallel Design (`drafter_tether.py` + `omlx_bridge.py`):**
  - Consumes `[token[a], MASK × (B-1)]` blocks conditioned on target context features (`0.00 B` external draft KV cache at both train and serve time) using depthwise in-block conv + bidirectional self-attention.
  - Supervises all `N_anchors × (B-1)` slots in **one** tiled `248,320`-vocab `fused_shortlist_topk_kl` GEMM, weights downstream slots by **D-PACE cumulative survival** $\prod_{m < j} \max(\text{overlap}_m, \mathbb{I}[\text{gt}_m \in S_m]\cdot \tau_{\text{floor}})^\gamma$, and trains a rank-128 `TrilinearCandidateSelector` strictly on inference-matched shortlist candidates (`inject_missing_gt_in_selector=False` during unassisted `τ` evaluation).
  - `omlx_bridge.py` blocks accidental floating-point casts to packed `uint32`/`int8` quantized MLX dtypes (`guard_float_activation_dtype`) and exports `model.safetensors` + `config.json` (`draft_kv_cache_bytes: 0`).

### 2. Empirical Results on 24 GB `NVIDIA GeForce RTX 4090` (`23.57 GiB`, `CUDA 13.2`)
- **Receipt:** `benchmarks/receipts/slice5_cuda.json` (`SHA-256: c544c1811063b7668868ff8b7ce7dbc5026eb360f87e1aa69fe92227b2a4ce0c`).

| Anchors / Step (`block_size = 6`) | Draft Slot Tokens (`V = 248,320`) | Unchunked EAGLE/MTP Soft-KL Head | `myron` Zero-KV Shortlist + D-PACE | `myron` Throughput |
| :--- | :--- | :--- | :--- | :--- |
| `512` anchors | `2,560` slot tokens | `14.35 GiB` (`99.62 ms`, `5,139 anc/s`) | **`2.51 GiB` (`5.71×` lower VRAM)** | **`5,862 anc/s` (`29,309 slot tok/s`)** |
| `1,024` anchors | `5,120` slot tokens | **`OOM (> 23.57 GiB)`** | **`2.69 GiB`** | **`5,892 anc/s` (`29,460 slot tok/s`)** |
| `2,048` anchors | `10,240` slot tokens | **`OOM (> 23.57 GiB)`** | **`2.98 GiB`** | **`5,873 anc/s` (`29,367 slot tok/s`)** |

- **Convergence & `oMLX` Serving Parity:** Multi-domain (`code`, `math`, `chat`) D-PACE training achieved `100.0%` shortlist `recall@16` on `code`, lifted unassisted `expected_tokens_per_cycle` (`1.0000 → 1.1667` in 45 steps; `≥ 3.5+` on single-domain blocks in `test_slice5_zero_kv_drafter_dpace_tau_climb`), matched NumPy `compute_unassisted_block_acceptance_numpy` with **`0.000000` discrepancy**, and exported a `5.395 MiB` `oMLX` bundle (`draft_kv_cache_bytes: 0`).

---

## 2026-12-14 · Entry 006 — Slice 6 Measured on `24 GB RTX 4090`: `>2^31` INT32-Safe RNN-T, `58.6×` Silence Blank Speedup & `0.0%` Hallucination

### 1. Pre-GPU Mathematical Catch & Vectorized Anti-Diagonal $O(T+U)$ DP
- **Silence Sequence-NLL Scaling Catch:** Before running GPU tests, inspecting `closed_form_nonspeech_blank_loss` vs Graves (2012) / `torchaudio.functional.rnnt_loss` revealed that standard RNN-T returns sequence-summed negative log-likelihood $-\log P(y \mid x_{0:T-1})$ ($O(T+U)$ scale), whereas dividing empty-target clips by $T$ (`per_frame=True`) would down-weight silence gradients by $1/T$ ($100\times$ weaker on 8s clips!) in mixed batches. Defaulting `closed_form_nonspeech_blank_loss` to exact sequence NLL $-\sum_{t=0}^{T-1} \log P(\text{blank} \mid x_t, u=0)$ gave bit-exact equivalence to empty-target RNN-T DP while preserving full anti-hallucination gradient authority.
- **Vectorized Anti-Diagonal Batched Fallback (`_pure_torch_rnnt_loss_batch`):** Added an $O(T+U)$ anti-diagonal vectorized PyTorch solver (`d = t + u`) so `int32_safe_rnnt_loss` runs fast on any PyTorch/CUDA build even when `torchaudio` C++ bindings lag behind new CUDA toolkits.

### 2. Empirical Results on 24 GB `NVIDIA GeForce RTX 4090` (`torchaudio 2.11.1+cu132`)
- **Receipt:** `benchmarks/receipts/slice6_cuda.json` (`SHA-256: c2d03fb5082d315eb420cf6485e1ac66a40c1b5e415113535ae0370aea328416`).
- **CUDA `torchaudio.functional.rnnt_loss` vs `myron` Vectorized Anti-Diagonal DP Parity:**
  - `loss_abs_err = 0.0` (`0.0000000`)
  - `grad_max_abs_err = 2.47e-6`, `grad_cosine_similarity = 0.99999994`
- **Closed-Form `3D u=0` Non-Speech `<blank>` Loss vs Naive `4D [32, 200, 96, 2048]` Lattice:**
  - **`57.59×` lower VRAM** (`0.2442 GiB` vs `14.0625 GiB`) and **`58.61×` faster** (`0.877 ms` vs `51.397 ms`).
- **`> 2^31`-Element (`2,214,592,512 > INT32_MAX`) Overflow Guard Proof:**
  - Executed `int32_safe_rnnt_loss` on a `[66, 128, 64, 4096]` joint tensor (`2.21B` elements, exceeding 32-bit signed `2,147,483,647`); automatic microbatch splitting completed cleanly in **`466.8 ms`** (`loss = 1491.3427`) on the 24 GB card with zero overflow or OOM.
- **Multi-Lookahead Streaming Throughput & Silence Hallucination Gate:**
  - Across lookahead chunks `{0, 3, 6, 13}` (`80 / 320 / 560 / 1120 ms` latency tiers), `StreamingFastConformerRNNT` sustained **`637.4k – 648.8k mel frames/s`** (`~9.9 ms` / step in **`0.68 GiB`** VRAM) and drove greedy-decoded non-speech hallucination rate from **`100.0%` at step 0 $\rightarrow$ `0.0%`**.

---

## 2026-12-14 · Entry 007 — Slice 7 Measured on `24 GB RTX 4090`: Autonomous 3-Stage Chainer, Live `ValDeltaGate` Hold + `WiSE-FT` Recovery & `ml-library` Seal

### 1. End-to-End Unattended Pipeline Verification (`slice7_cuda.json`)
- **Receipt:** `benchmarks/receipts/slice7_cuda.json` (`SHA-256: 491891322fbab5901dc82d8c14f4574b32438159b0fcc92cdb1f3134a8d1b56b`).
- **Pre-Flight `LeakageGuard` Abort:** Detected a planted 8-word held-out evaluation shingle in **`0.069 ms`**, aborting before Stage 1 allocated a single GPU tensor.
- **Unattended 3-Stage CUDA Execution (`1.554s` end-to-end on `RTX 4090`):**
  1. `stage1_lora_sft` (20 steps) $\rightarrow$ `stage2_offline_top64_kd` (20 steps, warm-started from Stage 1 `best/`) $\rightarrow$ `stage3_online_gspo_rl` (15 steps, warm-started from Stage 2 `best/`, `GSPO` + `0 GiB` `disable_adapters()` Ref-KL).
  2. **Real-Time `ValDeltaGate` Protection + `WiSE-FT` Pareto Recovery:** During Stages 1–2, raw primary score jumped (`-8.44 → -6.12`), but `ValDeltaGate` caught `general_guard` drift beyond `-0.012` nats—diverting unconstrained weights to `best_raw/` while holding `best/`. Post-stage `uniform_swa_soup` + `sweep_layerwise_wise_ft` selected `{"attn": 0.4, "mlp": 0.4}`, passed `ParityGate`, and sealed `sealed_checkpoint/v1/{README.md, MANIFEST.json, data/weights.pt}` (`22.30 MB`, `verify_sha256_manifest = True`, `0` errors).
- **Operational Note (`instabox exec` timeout):** Discovered `instabox exec` defaults to `--timeout 60` seconds (which killed a fresh wheel download at 60s; our `EXIT` trap immediately deleted the sandbox so `$0` was leaked). Passing `--timeout 600 --stream` completed wheel provisioning, `21` pytest tests, all 3 CUDA benchmarks, receipt extraction, and `instabox rm --yes` teardown in `1m47s` (`0` active `myron` sandboxes).

### 2. Complete Cross-Architecture Hardware Receipt Ledger (Slices 1–7)

| Receipt File | GPU Architecture & SKU | VRAM | Key Certified Empirical Result | SHA-256 Prefix |
| :--- | :--- | :--- | :--- | :--- |
| `slice1_2_cuda.json` | `NVIDIA RTX PRO 6000 Blackwell` (`sm_120`) | `94.97 GiB` | `0.00000000` kill/resume diff · `962.5×` Top-128 shard · `3.42e-10` grad parity · `16K` KL in `6.70 GiB` vs `>95 GiB` OOM | `b6e2036a9e6cc4aa` |
| `slice3_cuda.json` | `NVIDIA RTX PRO 6000 Blackwell` (`sm_120`) | `94.97 GiB` (`24 GiB` cap) | Preallocated `248K` tiles: **`2.44 GiB` @ `47.0k tok/s`** (`C=1024`) / `49.5k tok/s` (`C=2048`) · `152K→128K` ULD @ `35.9k tok/s` | `d9427cf015ea641a` |
| `slice4_cuda.json` | `2× NVIDIA A100-SXM4-40GB` (`sm_80`) | `39.49 GiB` × 2 | `248K` RL logprobs in **`2.37 GiB` @ `40.0k tok/s`** (TRL OOMs at `16K`) · **`19.7 ms`** GPU delta sync · `84.7×` `DAPO`/`GSPO` climb | `78f15fe9d30a6d32` |
| `slice5_cuda.json` | `NVIDIA GeForce RTX 4090` (`sm_89`) | `23.57 GiB` | `248K` Zero-KV Drafter: **`2.98 GiB` @ `5,873 anc/s` (`29.4k slot tok/s`)** on 24 GB card (EAGLE/MTP OOMs at `1,024` anc) · `0.0` `oMLX` `τ` diff | `c544c1811063b766` |
| `slice6_cuda.json` | `NVIDIA GeForce RTX 4090` (`sm_89`) | `23.57 GiB` | `0.0` `torchaudio` vs anti-diag DP loss diff · **`57.6×` VRAM / `58.6×` speed** silence blank loss · `2.21B` `>INT32_MAX` lattice · **`0.0%`** silence hallucination | `c2d03fb5082d315e` |
| `slice7_cuda.json` | `NVIDIA GeForce RTX 4090` (`sm_89`) | `23.57 GiB` | `0.069 ms` `LeakageGuard` abort · unattended `SFT → Top-64 KD → GSPO RL → SWA/WiSE-FT → ParityGate → SHA-256 MANIFEST.json` in `1.55s` | `491891322fbab590` |
| `slice8_harvester_control.json` | `x86_64` Linux Control Plane (`api.qwen.ai`) | `$0/hr` CPU | `24/24` (`100%`) Turn-1 `qwen4-max` silicon passes in **`38.36 s` (`4.41×` faster, `62.4%` of ceiling, `3.53×` less token waste)** + live `control.json` hot-mutation | `3745fc3a784119ba` |
| `slice8_qwen_vs_trl_cuda.json` | `NVIDIA RTX PRO 6000 Blackwell` (`sm_120`) | `94.97 GiB` | 8-arm `Qwen3-1.7B` vs `TRL 1.20.0`: **`4.745 GiB` (`2.80×` < TRL KD) · `13.04×` faster KD · `68.75%` dev / `56.25%` test retention · `12.50%` dev MC (`8.33%` raw-hex synthesis)** | `23bf3426530ec992` |

---

## 2026-12-15 · Entry 008 — Slice 8 Measured: Real `Qwen/Qwen3-1.7B` x86-64 Machine-Code Dogfood Campaign (`myron` vs HuggingFace `TRL 1.20.0`) & Harvester Control Plane

### 1. Dogfood Mandate & Workload Physics
Tested `myron` end-to-end against HuggingFace `TRL 1.20.0` (`SFTTrainer`, `DistillationTrainer`, `GRPOTrainer`) on real `Qwen/Qwen3-1.7B` (`151,936` vocab, matched `r = 16, alpha = 32` LoRA across all 7 linear projections = `17,432,576` trainable parameters) specializing in **raw 64-bit `x86-64` Linux System V ABI hexadecimal `.text` machine code** — verified directly on native `x86_64` silicon via `PROT_EXEC` `mmap` execution, `GNU objdump` disassembly, and `gcc` C-translation equivalence across 20 hidden test vectors (`0` assembler mnemonics), alongside 4 non-saturated general-knowledge retention slices (`math_comb`, `cs_systems`, `logic_quant`, `strict_format`; Base `Qwen3-1.7B` `62.50%` dev / `66.67%` test).

At every pipeline boundary, execution paused under the `AGENTS.md` stop-and-perfect gate to inspect raw failures, truncation rates, VRAM, and throughput, promoting six engine-level upgrades directly into `myron/` with deterministic unit tests (`34` passing):

1. **Qwen Pro Subscription Harvester & Live Control Plane (`myron/harvester.py`, `slice8_harvester_control.json`, `slice8_harvest_full144.json`):**
   - **Caught & Fixed:** `api.qwen.ai/compatible-mode/v1` budgets `max_tokens` across `reasoning_content + content` combined (unlike DashScope), truncating `qwen4-max` right after `</think>` (`13%` Turn-1 pass rate — caught live via `live_status.json` and halted in `< 0.5 s` via `control.json` `{"action": "stop"}`), while `HTTP 429` rate-limit messages containing `"quota"` prematurely triggered permanent tier exhaustion. Coupled `http_max_tokens = max_tokens + thinking_budget_tokens`, separated `HTTP 429` `Retry-After` backoff from `HTTP 401` OAuth session refresh (`chunk-MVDL2G4R.js` `QwenSubscriptionSession`), added mtime guards against stale `stop`/`drain` files, and upgraded `live_status.json` to a **3-constraint Roofline ceiling estimator** (`stream_concurrency` vs sliding-window `rpm_governor` vs `tpm_governor`).
   - **Measured Pace vs Ceiling (`24` uncached MC items, `slice8_harvester_control.json`):** **`24 / 24` (`100.0%`) Turn-1 silicon passes on `qwen4-max`** (`0` retries, `0` fallbacks) in **`38.36 s` (`0.626` traces/s = `62.44%` of physical ceiling, peaking at `72.65%`, vs `3.7%` / `0.142` traces/s uncontrolled = `4.41×` faster)** with **`3.53×` lower token waste** (`141.8` mean CoT words after `qwen3.8-flash` compaction) and live mid-run `control.json` mutation applied at `t = 13.1 s`.
   - **Expanded `288`-Item (`252` MC + `36` Replay) Harvest (`slice8_harvest_full144.json`):** **`249 / 252` (`98.81%`, `94.05%` Turn-1)** silicon-verified MC traces (`248` `qwen4-max`, `1` `qwen3.8-max`, `0` synthetic fallbacks) + **`36 / 36` (`100%`)** general replay traces, passing `LeakageGuard` with **`0` 12-word text shingle & `0` 24-byte `.text` binary collisions** against `NEVER-TRAIN.txt` `dev_heldout` and `test_heldout`.
2. **`LoRALinear.forward` `fp32` Activation-Tape Blowup Fixed (`myron/adapters/lora.py`):**
   - **Caught & Fixed:** Casting `[B, T, D_in]` `bf16` input activations up to `self.lora_a.dtype` (`fp32`) across 196 LoRA modules materialized `~14 GiB` of `fp32` autograd tape (`27.046 GiB` Peak VRAM). Keeping `lora_a` / `lora_b` as `fp32` master parameters while casting only the tiny `[16, D_in]` adapter matrices to `x.dtype` inside `forward` (+ non-reentrant activation checkpointing and CPU$\rightarrow$GPU per-step batch streaming) cut training Peak VRAM **`5.70×` (`27.046 GiB → 4.745 GiB`)**, beating `TRL + PEFT` (`5.062 GiB`) at **`2.04×` higher throughput (`10,975` vs `5,389 active_tok/s`)**.
3. **Executable Payload `token_weights` & On-Policy Base-Student Self-Replay (`chunked_head.py`, `shortlist_kl.py`, `sft_pref.py`):**
   - **Caught & Fixed:** In `<think> + <hex>` sequences, ~94% of assistant tokens are English `<think>` prose while 1 wrong hex byte triggers `SIGSEGV`, and `TRL`'s 25% off-policy `qwen4-max` replay (`57`-word CoTs) collapsed `Qwen3-1.7B`'s native `<think>` horizon (`31.25%` unseen knowledge retention vs `66.67%` Base). Added zero-allocation `token_weights` (`< 1e-5` gradient parity) scoped strictly to `mc_*` post-`</think>` payloads alongside verified **On-Policy Base-Student Self-Replay**, lifting unseen SFT knowledge retention to **`50.00%–56.25%`** (`+18.75 to +25.00 pp` over `TRL + Replay`, hitting `100.0%` on unseen `math_comb`).
4. **Exact Linear `lora_wise_ft` & Isolated Validation Accounting (`wise_ft.py`, `val_delta.py`, `runner.py`):**
   - **Caught & Fixed:** Interpolating both `lora_a` and `lora_b` toward zero scales $\Delta W = B A$ quadratically ($\alpha^2 B A$) and collapses `lora_a`'s Kaiming basis. Added `lora_wise_ft` (scaling only `lora_b` for exact linear $(1-\alpha)W_0 + \alpha W_{\text{ft}}$), `RunConfig.primary_metric`, `StageReceipt.best_step`, and isolated `train_peak_vram_bytes` / `eval_elapsed_seconds`.
5. **Selective Per-Token `token_alpha_kl` for Hybrid Frontier-Trace + Proxy-Logit Distillation (`shortlist_kl.py`, `distill_offline.py`):**
   - **Caught & Fixed:** Unpacking the 83 `Qwen3-4B` Top-128 shards (`162.86 MiB`, `583.14×` compression) revealed that while `Qwen3-4B` agrees `96.5%` with `qwen4-max` on post-`</think>` `<hex>` tokens, it assigns `P(</think>) < 0.05` on `21.6%` of `qwen4-max`'s compacted `157`-word `<think>` traces. Uniform `alpha_kl = 0.50` pulled student `<think>` termination back to uncompacted `Qwen3-4B`'s `2,000+`-token length (`100.0%` MC truncation, matching `TRL DistillationTrainer`'s `100.0%` truncation / `0.0%` MC). Added zero-extra-allocation per-token `token_alpha_kl` (`< 1e-5` gradient parity across `T = 1.0` and `T = 1.4`), routing `0.45` soft-KL to general replay, `0.04` to MC `<think>...</think>`, and `0.22` to post-`</think>` `<hex>/<code>` opcodes. Truncation dropped **`100.0% → 14.58%`**, held-out translation climbed **`0.0% → 8.33%`** (`13.38%` Tic-Tac-Toe check score), and dev knowledge hit **`68.75%` (`+6.25 pp` above Base `Qwen3-1.7B`, preserving `66.67%` dev / `41.67%` test `strict_format` where hard-CE SFT dropped to `0.0%`)** in **`4.745 GiB` VRAM** and **`99.10 s` (`13.04×` faster than `TRL DistillationTrainer`'s `1,292.68 s` / `13.282 GiB`)**.

### 2. Matched 8-Arm Head-to-Head Results (`NVIDIA RTX PRO 6000 Blackwell`, `CUDA 13.2`, `17,432,576` Trainable Params)

| Arm (`Qwen/Qwen3-1.7B`, `r=16, α=32`) | Engine & Regime | Train Peak VRAM | Train Time (`tok/s`) | Dev MC (`Syn` / `Trans`) | Dev Know (`4`-Slice) | Test Trans (`24` unseen) | Test Syn Vec% (`TTT` Score) | Test Know (`48` unseen) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`0_base_qwen3_1.7b`** | Untrained Base Reference | `—` | `—` | `0.00%` (`0.0` / `0.0%`) | `62.50%` | `0.00%` | `0.00%` (`0.00%`) | **`66.67%`** |
| **`1_trl_sft_no_replay`** | `TRL 1.20 SFTTrainer` (200 steps, no replay) | `5.062 GiB` | `156.33 s` (`6,029`) | `4.17%` (`0.0` / `8.3%`) | `18.75%` | `8.33%` | `0.89%` (`5.00%`) | `14.58%` (`-52.1 pp`) |
| **`2_trl_sft_replay`** | `TRL 1.20 SFTTrainer` (+25% teacher replay) | `5.062 GiB` | `145.17 s` (`5,389`) | `8.33%` (`0.0` / `16.7%`) | `27.08%` | **`12.50%`** | `0.30%` (`0.00%`) | `31.25%` (`-35.4 pp`) |
| **`3_myron_sft_replay`** *(2.8× MC / 3.0× WiSE-FT)* | `myron SftPreferenceRecipe` (`152K` Chunked CE + On-Policy Self-Replay) | **`4.745 GiB`** | **`108.55 s` (`9,493`)** *(93.6s / `10,975`)* | `8.33%` (`0.0` / `16.7%`) | **`54.17%`** | `8.33%` *(`12.50%`)* | `0.00%` *(`4.17%`)* (`0.88%`) | **`50.00%`** *(`56.25%`)* |
| **`4_trl_gkd_whitebox`** | `TRL 1.20 DistillationTrainer` (Live `Qwen3-4B → 1.7B`, 45 steps) | `13.282 GiB` | `1,292.68 s` (`0.035 it/s`) | `0.00%` (`0.0` / `0.0%`) | `50.00%` | `0.00%` | `0.00%` (`0.00%`) | `50.00%` |
| **`5_myron_topk_kd`** | `myron OfflineTopKDistillRecipe` (`583×` Top-128 Shards + `token_alpha_kl`, `0 GiB` Teacher) | **`4.745 GiB` (`2.80×` < TRL)** | **`99.10 s` (`10,399`, `13.0×` faster)** | `4.17%` (`0.0` / `8.3%`) | **`68.75%` (`+6.3 pp` > Base)** | `8.33%` | `0.00%` (`13.38%`) | **`52.08%`** (`41.7%` `strict_fmt`) |
| **`6_trl_grpo_verifiable`** | `TRL 1.20 GRPOTrainer` (32 Silicon RL steps from Arm 2) | `5.456 GiB` | `849.32 s` (`0.038 it/s`) | `8.33%` (`0.0` / `16.7%`) | `31.25%` | `4.17%` | `0.46%` (**`31.00%`**) | `33.33%` |
| **`7_myron_full_chained`** | `myron` Top-128 KD $\rightarrow$ Mid-CoT Nudge+`SMPO` $\rightarrow$ `GSPO` (`0 GiB` Ref-KL) $\rightarrow$ `lora_wise_ft` | **`6.130 GiB`** *(`8.06 GiB` rollout)* | `1,531.20 s` (4 stages + 6-pt sweep) | **`12.50%` (`8.3%` / `16.7%`)** | **`52.08%`** | `8.33%` (`2×` TRL RL) | **`1.56%` (`3.4×` TRL RL)** (`0.83%`) | **`43.75%`** (`+10.4 pp` > TRL RL) |

### 3. Stage-by-Stage Chained Trajectory & `1.7B` Raw-Hex Capacity Diagnosis
- **Live Chained Pareto Recovery Inside `7_myron_full_chained`:**
  - `Stage A` (`5_myron_topk_kd`): `dev_mc = 4.17%`, `dev_know = 68.75%`.
  - `Stage B` (On-Policy Mid-`<think>` Surgical Nudge Self-Distill + `SMPO` + Replay, `14` first-pass silicon passes + `1` surgical repair, `100%` `SMPO` win rate): doubled `dev_mc` to `8.33%` (`12.93%` shaped silicon score at `ValDeltaGate` `best_step = 16`).
  - `Stage C → D` (`28` `GSPO` steps $\rightarrow$ `lora_wise_ft`): un-interpolated step-28 RL (`1.00/1.00`) over-stepped (`dev_mc = 0.00%`, `dev_know = 43.75%`), whereas exact linear decoupled **`rl_lora_wise_ft(attn=0.94, mlp=0.88)`** restored `dev_know` to **`52.08%`** and jumped `dev_mc` to **`12.50%`**, unlocking the **only exact 20-vector raw `x86-64` hex synthesis `pass@1` (`8.33%`) on `dev_heldout`** across the entire 8-arm campaign (`4.18×` Pareto utility recovery; `serving_parity_max_logit_err_bf16 = 1.1875` across 28 transformer layers in `bf16`).
- **Disassembly Diagnosis of `1.7B` Raw-Hex Synthesis & Capstone Tic-Tac-Toe Limits:**
  - Without an assembler, generating raw hex bytes that pass all 20 unseen test vectors (`test_syn pass@1 = 0.0%` across all `1.7B` arms) or play a 200-game Tic-Tac-Toe AI tournament (`0.0%` non-loss across all `1.7B` arms) hits single-bit ModR/M and signed `rel8` branch-offset precision limits at `1.7B` scale: `objdump` inspection confirms trained `1.7B` adapters emit valid, non-crashing `x86-64` instruction streams (`31 c0` `xor eax,eax`, `48 85 ff` `test rdi,rdi`, `40 0f b6 c7` `movzx eax,dil`, `80 3c 04 00`, `c3` `ret`) that execute cleanly in `PROT_EXEC` memory and pass up to `423 / 600` (`70.5%`) `ttt_1_check_winner` boards and `107 / 200` (`53.5%`) `ttt_2_legal_apply` transitions without `SIGSEGV`, while off-by-one ModR/M register bits (`c6` vs `ce`) or `rel8` jump displacements prevent multi-loop 3×3 minimax/tactical completion at `1.7B` scale.


---

## 2026-12-15 · Entry 009 — Slice 9 Shipped on `2× NVIDIA A100-SXM4-40GB`: Turnkey HF/`PEFT` Interop, Data/Shard Builders, CLI & Multi-GPU `torchrun` DDP

### 1. Motivation & Four External-Adoption Gaps Closed
In Slice 8 (`experiments/qwen_machine_code/run_campaign_cuda.py`), `myron`'s kernels and recipes beat `TRL 1.20.0` by `2.04×–13.04×` in speed and `2.80×` in VRAM, yet adopting `myron` from outside the repo still required ~350 lines of bespoke model-splitting, tokenization/masking, shard-capture glue, and single-rank orchestration. Slice 9 closes all four usability gaps inside `myron/` itself:
1. **Zero-Glue HuggingFace CausalLM Splitter & Bidirectional `PEFT` Bridge (`myron/hf.py`):**
   - `discover_hf_trunk_and_head` & `wrap_hf_causal_lm` auto-split `(trunk, lm_head)` across Qwen, Llama, Gemma, Mistral, GPT-2, Pythia, Phi, and VLM text trunks, exclude MoE `.gate` routers from `"all-linear"` LoRA injection, and run a pre-step-1 `[1, 4]` forward split parity check (`0.0` max error in `bf16` on `Qwen3-0.6B`).
   - `save_peft_pretrained`, `load_peft_pretrained`, `merge_and_save_pretrained`, and `merge_peft_wise_ft` emit pure `peft.LoraConfig`-valid `adapter_config.json` (moving Myron provenance to `myron_meta.json`) and canonical `base_model.model.<path>.lora_{A,B}.weight` + `.lora_magnitude_vector` keys. Also routed `rollout_sync.export_peft_staging_dir` through `save_peft_pretrained`.
2. **Turnkey Chat Tokenization, `ValDelta` Slice Grouping & Offline Top-$K$ Shard Builders (`myron/data.py`):**
   - Normalizes OpenAI `messages`, `(prompt, response)`, and Alpaca `(instruction, input, output)` rows, applies exact multi-turn assistant-only `-100` masking, binary-searches exact token-budget `<think>` trimming so `</think>` + final payloads survive truncation across any tokenizer, scopes `payload_weight` strictly to non-replay target payloads, and provides 1-call `capture_topk_shards` $\rightarrow$ `load_offline_topk_batches` with selective `token_alpha_kl`.
3. **Zero-Wrapper Multi-GPU `torchrun` Data-Parallel Execution (`myron/backends/torch_cuda/dist.py` & `runner.py`):**
   - Wrapping `state.model` in PyTorch `DistributedDataParallel` injects `.module.` key prefixes and breaks multi-forward `TaskRecipe` steps (`SMPO`/`DPO` chosen+rejected, `GSPO`+replay) under non-reentrant activation checkpointing. `DistContext` instead broadcasts Rank-0 trainable weights at step 0, shards length-matched `LengthMatchedGroupSampler` super-groups via `itertools.islice(global_iter, rank, None, world_size)`, coalesces trainable gradients into a single contiguous `fp32` buffer for one `dist.all_reduce(SUM) / world_size` after `grad_accum`, and broadcasts Rank-0 `ValDeltaGate` decisions across ranks.
4. **CLI (`myron` / `torchrun -m myron.cli`) & Documentation (`myron/cli.py`, `README.md`):**
   - Shipped `myron audit-leak`, `myron capture-topk`, `myron train` (`sft`, `smpo`, `dpo`, `topk_kd`), `myron wise-ft`, `myron harvest`, and 1-call Python `train_causal_lm` / `run_leak_audit`.

### 2. Stop-and-Perfect Dogfood Catches Fixed Inside `myron/`
1. **Detached-Norm DoRA VRAM Fix (`myron/adapters/lora.py`):** Materializing `w_eff = base.weight.float() + delta_weight()` inside autograd retained `[D_out, D_in]` `fp32` tensors per linear layer (~18 GiB overhead on 7B+ trunks). Adopting Liu et al. (ICML 2024, Sec. 4.2) & `PEFT DoraLinearLayer` detached `||W_0 + s B A||_2` kept `[D_out, D_in]` off the autograd tape, running 28-layer `Qwen3-0.6B` `all-linear` DoRA in **`2.033 GiB` Peak VRAM** (matching standard LoRA's `2.071 GiB`).
2. **Exact Token-Budget `</think>` Truncation & `Path` Subscript Guard (`myron/data.py`):** Local unit tests (`tests/test_slice9_usability_hf_cli.py`) caught `PosixPath[0]` `TypeError` in `build_sft_batches` and character-heuristic overflow (`avail_toks * 3`) on byte-dense text; replaced with exact token-count binary search over `think_part[:mid]`.
3. **Zero `runpy` Warning under `torchrun -m myron.cli` & Checkpoint Provenance (`myron/__init__.py`, `myron/cli.py`):** Caught `<frozen runpy>:128: RuntimeWarning: 'myron.cli' found in sys.modules` on multi-rank `torchrun -m myron.cli` due to eager `myron/__init__.py` import; switched `train_causal_lm` and `run_leak_audit` to PEP 562 lazy `__getattr__` (`python3 -W error::RuntimeWarning -m myron.cli --help` verified clean) and added `exported_checkpoint_source` (`val_delta_best` vs `best_raw_val_delta_held`) to `stage_receipt.json`.

### 3. Hardware Measurements on `2× NVIDIA A100-SXM4-40GB` (`benchmarks/receipts/slice9_usability_ddp_cuda.json`)
- **Environment:** `instabox` `myron-ddp2` (`2× NVIDIA A100-SXM4-40GB`, `39.49 GiB × 2`, `CUDA 13.2`, `torch 2.15.0+cu132`, `transformers 5.27.1`, `peft 0.22.0`), executed from stranger clean-room `/data/tmp/stranger_cleanroom` after `uv pip install "/data/tmp/myron[hf,dev]"` (`40 passed, 1 skipped` in `pytest`). Receipt `SHA-256: f02cfe392cb1b1aa1a2f8fc0355ea08102cb3907a78cf8f8e27f001489c7b15e`; sandbox deleted immediately (`$0/hr`).
- **Clean-Room CLI & Top-128 Shard Capture (`Qwen/Qwen3-1.7B -> Qwen/Qwen3-0.6B`, `V = 151,936`):**
  - `myron audit-leak`: clean split `exit 0`, planted 12-gram leak `exit 2`.
  - `myron capture-topk`: `64` variable-length `<think>...</think>` x86-64 + replay rows $\rightarrow$ `16` bit-packed shards (`7,031,228 B = 6.71 MiB`, **`582.74×` compression** vs `fp16` logits) in **`6.145 s`**.
- **Zero-`myron` Vanilla `peft.PeftModel.from_pretrained()` Serving Parity (`cwd=/tmp`, `assert "myron" not in sys.modules`):**
  - **`rslora_wise_ft` (`392` tensors, `10,092,544` params):** `roundtrip_weight_max_diff = 0.0`, **`fp32_max_logit_abs_err = 0.0`**, **`bf16_same_dtype_max_logit_abs_err = 0.0`** (`autocast_adapter_dtype=False`, matching `vLLM`/`SGLang` `bf16` Punica kernels, **`100.0%` top-1 token agreement**), and `100.0%` top-1 agreement under `peft`'s default `fp32`-upcast mode (`0.566` max logit diff = ~2 bf16 ULPs across 196 projections).
  - **`dora_sft` (`588` tensors including `lora_magnitude_vector`, `2.033 GiB` train VRAM):** `roundtrip_weight_max_diff = 0.0`, **`fp32_max_logit_abs_err = 3.77e-5`**, and **`100.0%` `bf16` top-1 token agreement**.
- **1-GPU vs 2-GPU `torchrun --nproc_per_node=2` Top-128 KD Scaling & NCCL Rank Identity (`32` steps, selective `token_alpha_kl = 0.05 / 0.25 / 0.45`):**
  - **1-GPU (`grad_accum=2`, 8 seqs/step):** `1,650.0 tok/s` (`32.844 s` train loop, `2.071 GiB` Peak VRAM).
  - **2-GPU Iso-Global-Batch (`grad_accum=1`, 8 seqs/step):** **`2,769.9 tok/s` (`19.564 s` train loop = `1.68×` strong-scaling wall-clock speedup**, `2.031 GiB`/rank).
  - **2-GPU Weak Scaling (`grad_accum=2`, 16 seqs/step):** **`3,193.5 tok/s` (`1.94×` throughput scaling = `96.8%` parallel efficiency**, `2.068 GiB`/rank).
  - **2-GPU NCCL Rank-0 vs Rank-1 Weight Identity (`12` steps, skewed initial RNG):** **`max_rank_weight_diff == 0.0` and `rank_loss_abs_diff == 0.0`**.


---

## 2026-12-15 · Entry 010 — Slice 10 Shipped on `2× NVIDIA A100-SXM4-40GB`: Cross-Family Google `Gemma-3 12B-IT` / `27B-IT` (`V = 262,208` VLM) vs `TRL 1.20.0` & Multi-Package Documentation Suite

### 1. Cross-Family Architecture Expansion (`7.2×` Parameter Scale, Multimodal VLM Trunk, `262,208` SentencePiece Vocab)
To prove `myron`'s turnkey CLI, `myron.hf` PEFT bridge, `myron.data` shard builders, `DistContext` 2-GPU `torchrun` DDP, and `OnlineGrpoRecipe` generalize cleanly outside the Qwen family, we ran an 8-arm matched-parameter (`65,470,464` trainable `all-linear` text-trunk LoRA params, `r=16, alpha=32`) campaign on **Google `Gemma-3 12B-IT`** (`unsloth/gemma-3-12b-it`, `Gemma3ForConditionalGeneration` multimodal VLM, `12.2B` params, `48` hybrid sliding-window/global attention layers, `H = 3,840`, **`V = 262,208`**) distilled from white-box **Google `Gemma-3 27B-IT`** (`27.4B` params, `V = 262,208`) and cross-family **`qwen4-max` + `qwen3.8-flash`** silicon-verified `x86-64` traces (`250/252 = 99.21%` verified).

### 2. Six Cross-Family Stop-and-Perfect Catches Promoted into `myron/` (`42 passed, 1 skipped` in `pytest`)
1. **Multimodal VLM `.language_model` Scoping & `exclude_modules` (`myron/hf.py`):**
   - On `Gemma3ForConditionalGeneration`, `discover_hf_trunk_and_head` retains outer `model.model` (`Gemma3Model`) so hybrid sliding/global causal masks match `model(ids).logits` (`split_parity_max_err = 0.0`), while `_resolve_lora_text_root` scopes `all-linear` LoRA strictly to `.language_model` (`65,470,464` params, matching `TRL`) and `save_peft_pretrained` populates `"exclude_modules"` for un-adapted `vision_tower` and `multi_modal_projector` projections. Also updated `load_peft_pretrained` to synchronize `alpha`, `use_rslora`, and `scaling` on hot adapter swaps.
   - Certified **`bf16_same_dtype_max_logit_err == 0.0`**, **`100.0%` top-1 agreement**, **`0` missing-key warnings**, and **`myron_imported == False`** in an isolated `/tmp` `peft.PeftModel` + `vLLM 0.35.0` `LoRARequest` check.
2. **Multi-Token `</think>` Subword Matching, System Folding & `eval_cot_stub` (`myron/data.py`, `myron/cli.py`):**
   - Unlike Qwen3 (`1` special token for `</think>`), Gemma-3's `262,208` SentencePiece tokenizer splits `</think>` into `3` tokens (`[954, 36345, 236813]`). Replaced single-token boundary lookup with general contiguous subsequence matching + character-prefix fallback, added silent `system`-role folding for templates rejecting `system`, added `device_map="auto"` multi-GPU teacher pipelining in `capture_topk_shards`, and shipped **`eval_cot_stub=True` (`--eval-cot-stub`)** so answer-only validation slices score $P(\text{answer} \mid \text{prompt}, \text{<think>\n</think>\n})$ instead of penalizing CoT-trained models at token 0.
3. **Boilerplate-Safe `run_leak_audit` (`myron/cli.py`):**
   - Full-prompt 12-word sliding windows straddled the shared 30-word System V ABI wrapper into the first word of disjoint specs (`shingle_hits = 750` despite `exact_text_hits = 0, group_overlap = 0`). Upgraded `run_leak_audit` (`--audit-field`) to combine full-prompt exact-match & `group_id` checks with `spec_text` 12-gram shingling, `raw_hex` 24-byte `.text` opcode shingling, and eval document-frequency boilerplate filtering (`boilerplate_min_eval_df=4`), certifying `0` leaks across `916` train rows while blocking 100% of single-item leaks.
4. **Post-EOS RL Token Masking, DAPO Overlong Shaping & Split-GPU `vLLM` Rollout Sync (`myron/recipes/rl_grpo.py`):**
   - Added `mask_post_eos_labels` (handling multi-EOS `[1, 106]` `<eos>` / `<end_of_turn>`), `apply_dapo_overlong_penalty`, and `make_hf_kv_rollout_generator`, paired in Stage C with a persistent `GPU-1 vLLM 0.35.0` rollout daemon receiving per-step `PEFT` LoRA deltas (`12` syncs, `573.4 ms` mean disk stage+load on `65.5M`-param VLM adapters) while `GPU-0` ran `OnlineGrpoRecipe` (`GSPO` + `262K` `chunked_token_logprobs` + `0-GiB` `disable_adapters()` Ref-KL).

### 3. Eight-Arm Hardware Measurements on `2× NVIDIA A100-SXM4-40GB` (`benchmarks/receipts/slice10_gemma3_12b_vs_trl_cuda.json`)
- **Environment:** `2× NVIDIA A100-SXM4-40GB` (`39.49 GiB × 2`, `SM80`, `CUDA 13.2`, `torch 2.15.0+cu132`, `transformers 5.27.1`, `trl 1.20.0`, `peft 0.22.0`, `vLLM 0.35.0`). Receipt `SHA-256: f96d1a8f5e422f602610bb88f8d4177b7a88cccc2c63acd5249307c7dbcdfff1`; `myron-gemma3-w2` deleted immediately upon pull (`0` active `myron` sandboxes, `$0/hr` idle).

| Arm (`65,470,464` Matched LoRA Params) | Peak VRAM | Train Time (`tok/s`) | Dev MC | Dev Know | Test Trans | Test Know (`cs` / `logic` / `math` / `fmt`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0_base_gemma3_12b`** | `0.0 GiB` | `0.0 s` | `0.00%` | `50.00%` | `4.17%` | `47.92%` (`33.3 / 75.0 / 83.3 / 0.0%`, `0.0%` trunc) |
| **`1_trl_sft_no_replay`** (`torchrun` 2-GPU) | `26.326 GiB` | `402.24 s` (`1,172/s`) | `8.33%` (`8.3%` syn) | `54.17%` | `4.17%` (`70.5%` `ttt_1`) | `50.00%` (`50.0 / 66.7 / 83.3 / 0.0%`, `14.6%` trunc) |
| **`2_trl_sft_replay`** (`+25%` Qwen replay) | `26.326 GiB` | `382.19 s` (`1,003/s`) | `12.50%` (`8.3%` syn) | `64.58%` | `8.33%` | `50.00%` (`33.3 / 33.3 / 66.7 / 66.7%`, `18.8%` trunc) |
| **`3_myron_sft_ddp2`** (`262K` Chunked CE + Self-Replay) | **`26.214 GiB`** | **`275.44 s` (`1,486/s`, `1.48×`)** | `4.17%` | **`66.67%`** | `4.17%` | **`58.33%`** (`66.7 / 66.7 / 83.3 / 16.7%`, `8.3%` trunc) |
| **`4_trl_gkd_whitebox_27b`** (live `27B → 12B`) | **`74.791 GiB` (OOM)** | `348.37 s` (`step 0` OOM) | `0.00%` (OOM) | `50.00%` (OOM) | `4.17%` (OOM) | `47.92%` (CUDA OOM crash across `2× A100`) |
| **`5_myron_topk_kd_ddp2`** (`1,006.1×` 27B shards, `0G` teacher) | **`26.220 GiB`** | **`261.83 s` (`1,563/s`, `+115.8s` cap)** | `8.33%` (`16.7%` tr) | **`68.75%`** | `8.33%` | **`62.50%`** (`58.3 / 66.7 / 83.3 / 41.7%`, **`+14.6 pp`**) |
| **`6_trl_grpo_verifiable`** (`12` silicon RL steps) | `27.899 GiB` | `1,897.87 s` (`31.6 m`) | `12.50%` (`8.3%` syn) | `68.75%` | **`16.67%`** (`2.43%` vec) | `52.08%` (`33.3 / 33.3 / 66.7 / 75.0%`, `16.7%` trunc) |
| **`7_myron_full_chained`** (KD → Nudge+SMPO → vLLM+GSPO → SWA WiSE-FT) | **`27.554 GiB`** | **`970.09 s` B+C (`1,483.3s` total)** | **`8.33%` (`12.5%` sweep)** | `60.42%` | `4.17%` (`20%` `ttt_4`) | **`66.67%` (`66.7 / 75.0 / 91.7 / 33.3%`, `+18.8 pp` vs Base)** |

- **Key Finding — Cross-Family Off-Policy Replay Collapse vs Hybrid On-Policy Self-Replay:** Feeding off-policy `qwen4-max` `<think>...</think>` replay traces into `Gemma-3 12B` (`Arms 2 & 6`) unlocked `strict_format` (`0% → 66.7–75.0%`) **at the cost of collapsing unseen `logic_quant` `75.0% → 33.3%` (`-41.7 pp`) and `math_comb` `83.3% → 66.7%` while inflating truncation `0% → 18.8%`**. `myron`'s hybrid On-Policy Base-Student Self-Replay (`25/35` verified native `Gemma-3 12B` traces + `10/35` format fallback) + `Gemma-3 27B` Top-128 selective `token_alpha_kl` (`Arm 5`) + `swa_soup_wise_ft(0.94, 0.88)` (`Arm 7`) preserved `logic_quant` (`75.0%`), lifted `math_comb` (`83.3% → 91.7%`) and `cs_systems` (`33.3% → 66.7%`), and unlocked `strict_format` (`33.3–41.7%`), reaching **`66.67%` unseen test retention (`+18.75 pp` above untrained `Gemma-3 12B`)**.

### 4. Repository Documentation & Vector Plate Suite
Authored precision dark-slate SVG plates (`docs/assets/{myron-header.svg,myron-architecture.svg,myron-benchmarks.svg}`) and a cohesive five-README documentation suite (`README.md`, `myron/README.md`, `benchmarks/README.md`, `experiments/qwen_machine_code/README.md`, `web/README.md`), plus interactive cross-family `Gemma-3 12B` / `Qwen3-1.7B` visualization toggles and 10-slice verification gates in `web/`.

## 2026-12-15 20:54 UTC · Slice 1 follow-up · Layby input audit

**Finding.** The library publishes its inventory under `manifest.files`. Myron read only top-level `files` and treated a missing list as an empty success. The staging folder passed with all nine data files absent. A marker above `data/` also failed to block a nested training shard. This was a defect in the local verifier. The published copy passed its own transfer checks. All fault injection used disposable copies.

**Evidence and design.** The reference implementation is the training library's `tools/library.py` at `e26f271`. Following the inventory principle in [RFC 8493 §2.1.3](https://www.rfc-editor.org/rfc/rfc8493#section-2.1.3), compare actual files with the entire declared payload. For the nested export, recompute the inner JSON digest with the publisher's serialization, check counts, then verify size and SHA-256 under `data/`. A native seal inventories the root. Reject contradictory protection flags, links, duplicates, extra files and incomplete copies. The caller must supply trusted metadata. An embedded digest cannot authenticate the author.

[ConTAM](https://arxiv.org/abs/2411.03923) motivates separating exact and partial overlap. [DataTrove](https://github.com/huggingface/datatrove/blob/main/src/datatrove/pipeline/decont/n_grams.py) and the [LM evaluation harness](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/decontamination.md) use related n-gram methods. Here each body is checked with the existing 12-word rule and no frequency filter. The new attribution API returns matching keys for local joins. The JSONL CLI checks user turns separately, catches task text copied into answers and keeps the existing document-frequency filter on unstructured partial matches. [Unicode normalization](https://www.unicode.org/reports/tr15/) handles canonical equivalents. Hebrew vowel and cantillation mark removal is an additional choice. Audio and license checks require the Python guard.

**Measurements.** Linux Intel Core Ultra 9 275HX, Python 3.12.13, PyTorch 2.14.0+cpu, PyArrow 25.0.1. This check uses no GPU or CUDA. Against `3376873`, correct outcomes rose from 7 to 26 on 26 targeted cases. The revised verifier accepted the 8,029,168-byte export and its restored copy. It rejected all six damaged library copies, including a one-bit mutation. Both ancestor-marker checks passed. The CLI passed all 14 synthetic cases. These are regression tests, with no estimate of general error rates. The original verifier skipped the file reads, so its timing is invalid as a performance baseline.

The real audit recovered 287 and 359 matching turn references from two withdrawn GLM schedules. It found all 825 eligible turns after reassignment to training. No replacement user, session or turn ID matched any of 3,653,558 rows in seven fit and development files. Header-free text still matched in 56 of 1,069 serving turns across 13 of 78 sessions, and in 29,202 of 36,920 chronological decisions across 582 of 595 sessions. Excluding whole matching sessions left 894 serving turns and 40 chronological decisions. The latter gave too few returns to update the calibrator. Body matches can reflect shared commands. A zero identity count alone cannot certify distinct text. The two guard implementations agreed on these counts. The final scan took 495 seconds on a shared CPU.

On Apple M5 Pro, Python 3.12.16 and PyTorch 2.15.0, 87 tests passed and the MLX smoke test was skipped. It passed separately with MLX 0.32.5 on CPU. No model download or new training run was required. [Receipt](benchmarks/receipts/layby_contracts.json) and [reproduction harness](benchmarks/bench_library_contracts.py). The split audit used private traces and exports counts only.

The web receipt table links to the corresponding journal entry. A wide table pushed the journal past the mobile viewport. The grid now lets that column shrink. Keyboard navigation and the audit entry were checked at widths of 390, 1440, 2560 and 5120 pixels.

## 2026-12-15 21:02 UTC · Slice 1 follow-up · Restrictions on measurement receipts

**Finding.** A receipt exported from the library had a training restriction and no held-out examples. After I laid out a local copy in Myron's flat format, the old builder wrote `TRAINABLE` despite the marker. The verifier accepted that contradiction. The separate training guard did block the file. The original library export remained intact.

**Design.** The library records two independent flags. A regular root marker sets `never_train` even when `held_out` remains false. A protected child must retain its own marker for export. The verifier rejects conflicting metadata, following the invalid-on-conflict option in [W3C ODRL §2.10](https://www.w3.org/TR/odrl-model/#conflict). A marker alone cannot count as a payload. A pointer to remote data cannot replace a restored copy. The guard recognizes older tag spellings, while verification requires the canonical spelling.

**Measurement.** On Linux with a Core Ultra 9 275HX, Python 3.12.13 and PyTorch 2.14.0+cpu, the baseline at `602fd6f` passed 6 of 12 targeted checks on the downloaded receipt and disposable copies. The revised builder and verifier passed all 12. The prior 26 cases produced identical outcomes on the same files. These are CPU checks with no GPU or CUDA calls. On the Apple M5 Pro with Python 3.12.16 and PyTorch 2.15.0, 99 tests passed and one MLX check was skipped. [Measurement receipt](benchmarks/receipts/receipt_markers.json) and [benchmark](benchmarks/bench_receipt_markers.py).


---

## 2026-12-16 · Entry 011 — Slice 11 Shipped on `NVIDIA RTX PRO 6000 Blackwell`: Third Architecture Family (`Inkling-2-Mini` `26.4B` Looped MoE / `drinkme` `594B` `Inkling-2-Small`), Strict Data Governance, and Runner/Speech Hardening

### 1. Third Model Family (`Inkling-2` Looped Sparse MoE, `V = 200,058`, `softcap = 30.0`) & `drinkme` `594B` Teacher Dogfooding
Slices 8 and 10 tested dense (`Qwen3-1.7B`, `V = 151,936`) and multimodal VLM (`Gemma-3 12B-IT`, `V = 262,208`) transformers. Slice 11 exercises a third architecture class: **ThinkingMachines `Inkling-2-Mini`** (`thinkingmachines/Inkling-2-Mini`, `Inkling2LoopForConditionalGeneration`, `26.4B` total / `3.4B–5.4B` active parameters, `24` physical blocks where core blocks `6–17` execute `3×` in weight-shared recurrence for `48` effective layer visits, `128` routed softcapped-SwiGLU experts top-`8`, `sconv_kernel_size = 4` short causal depthwise convolutions, block attention residuals, `unpadded_vocab_size = 200,058` / `201,024`, **`final_logit_softcapping = 30.0`**, and `<|content_thinking|>` / `<|content_text|>` control framing).
- **Teacher (`thinkingmachines/Inkling-2-Small`, `594B` total / `17B` active, `48` layers, `384` routed experts):** Quantized end-to-end with `drinkme` (`activation="inkling2"` softcapped-SwiGLU Jacobian over `18,432` experts, `4.1448 bpw` overall / `4.0104 bpw` routed EXL3; [`slice11_drinkme_inkling2_small_teacher.json`](benchmarks/receipts/slice11_drinkme_inkling2_small_teacher.json), `SHA-256: 5fa47fbdf9cc5d342ae0f6aec3bdcb7849c7aa09aa08fbb2c146f0b4822e5b0e`). On `84` held-out dev references (`18,379` tokens / `3,417` assistant tokens), the `4.14 bpw` EXL3 teacher achieved **`kl_nats = 0.011292`**, **`96.62%` top-1 agreement**, **`91.85%` top-128 overlap**, and **`+0.01025` nats** assistant NLL delta against the unquantized reference, then exported **`313` bit-packed Top-128 shards (`559.91 MiB` vs `429.9 GiB` `fp16` logits = `767.82×` compression)** across `1,252` training rows (`1,126,644` positions, `678,302` assistant targets).
- **Corpus & Bilingual Retention (`3,933` Real `gcc`/`objdump` Functions + Held-Out Hebrew):** Compiled `3,933` real `gcc` (`-O1/-O2/-Os`) + `objdump -d -M intel` `x86-64` tasks (`2,125` binary-to-C translations, `1,358` raw-hex syntheses, `450` `rel8` branch drills; `311` near-eval candidates dropped by pre-screen), harvested `49/52` verified on-policy base `Inkling-2-Mini` English + Hebrew replay traces, and added a fifth held-out retention slice (`hebrew_reasoning`, `12` dev + `12` test under `NEVER-TRAIN.txt`, `60` dev / `60` test total knowledge items). Certified `0` exact, `0` `group_id`, and `0` spec/hex shingle collisions via `myron audit-leak --audit-shingle-k 24`.

### 2. Execution & Kernel Catches Promoted into `myron/`
1. **Analytical `logit_softcap` Giant-Vocab Kernels & Thin-QR SVD Anchored `WiSE-FT` (`myron/backends/torch_cuda/kernels/{chunked_head.py,shortlist_kl.py,uld_loss.py}`, `myron/hf.py`):**
   - Added exact $z = c \tanh((h W^\top)/c)$ forward and $\operatorname{sech}^2 = 1 - (z/c)^2$ backward scaling inside the reusable `[C, V]` tile buffer (`< 2e-5` `fp32` gradient parity, zero `[N, V]` autograd allocation), automatic `final_logit_softcapping` detection, nested `.linear` wrapper LoRA injection (`q/k/v/o_proj.linear`, `gate_proj`, `relative_position_bias.linear` = `9,781,248` matched parameters), and Thin-QR SVD rank-`r` weight-space `merge_peft_wise_ft(..., anchor_dir=...)` (`< 1e-5` reconstruction error).
2. **`Inkling-2` MoE `grouped_mm`, 1-Kernel Triton `sconv`, and Hybrid-Cache RL Rollouts (`myron/hf.py`, `myron/recipes/rl_grpo.py`, `run_inkling2_mini_campaign_cuda.py`):**
   - HuggingFace's default Python expert loop ran `128` sequential expert launches × `48` loop visits (`6,144` Python loops/step). Setting `experts_implementation="auto"` activated PyTorch cuBLAS `grouped_mm` (**`44.2×` faster decode, `33.8×` faster train step**), and replacing the 4-tap Python `sconv` loop with a single Triton depthwise kernel cut rollout generation another **`2.7×`**.
   - Fixed `make_hf_kv_rollout_generator` (`myron/recipes/rl_grpo.py`) to enter `model.eval()` inside `try ... finally` and omit `cache_implementation="dynamic"`, allowing hybrid conv + KV caches (`Inkling-2`, `Gemma-3`, `Jamba`) to allocate their native stateful cache during online RL rollouts instead of falling back to quadratic cacheless recomputation.

### 3. Eight-Arm Hardware Measurements on `1× NVIDIA RTX PRO 6000 Blackwell` (`benchmarks/receipts/slice11_inkling2_mini_vs_trl_cuda.json`)
- **Environment:** `1× NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GiB`, `SM120`, `CUDA 13.2`, `torch 2.15.0+cu132`, `transformers 5.27.1`, `trl 1.20.0`, `peft 0.22.0`). Receipt `SHA-256: bab03ab76383531f0e4fd7d3895af63c6b527db4fadeaffd20c36e8d5eb7c0cf`; all `myron` GPU sandboxes deleted upon verification (`0` active sandboxes, `$0/hr`).

| Arm (`9,781,248` Matched LoRA Params) | Peak VRAM | Train Time (`tok/s`) | Dev MC | Dev 5-Slice (`He`) | Test Trans (`C-eq`) | Test 5-Slice (`cs` / `he` / `logic` / `math` / `fmt`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0_base_inkling2_mini`** | `0.0 GiB` | `0.0 s` | `0.00%` (`100%` trunc) | `88.33%` (`91.7%`) | `0.00%` | `86.67%` (`75.0 / 91.7 / 66.7 / 100 / 100%`) |
| **`1_trl_sft_no_replay`** (`200` steps) | `60.421 GiB` | `1,214.05 s` (`729/s`) | `12.50%` (`25.0%` tr) | `81.67%` (`83.3%`) | **`45.83%`** (`45.8%`) | `75.00%` (`58.3 / 83.3 / 66.7 / 91.7 / 75.0%`, `-11.7 pp`) |
| **`2_trl_sft_replay`** (unweighted replay) | `60.422 GiB` | `1,200.77 s` (`718/s`) | `16.67%` (`33.3%` tr) | `66.67%` (`50.0%`) | `29.17%` (`25.0%`) | `61.67%` (`41.7 / 58.3 / 33.3 / 83.3 / 91.7%`, `-25.0 pp`) |
| **`3_myron_sft`** (`200K` softcap CE + `WiSE-FT`) | `61.355 GiB` | **`1,021.34 s` (`844/s`, `1.18×`)** | `12.50%` (`25.0%` tr) | **`86.67%`** (`83.3%`) | `37.50%` (`37.5%`) | **`88.33%`** (`66.7 / 91.7 / 83.3 / 100 / 100%`, **`+1.7 pp`**) |
| **`4_trl_gkd_whitebox_small`** (`594B → 26.4B`) | **`87.240 GiB` (OOM)** | **CUDA OOM (`1,143.6G` req)** | `0.00%` (OOM) | `0.00%` (OOM) | `0.00%` (OOM) | `0.00%` (Co-resident `594B` BF16 teacher OOM) |
| **`5_myron_topk_kd`** (`767.8×` `drinkme` shards) | **`61.356 GiB` (`+744 KiB`)** | **`1,069.57 s`** (`0G` teacher) | `16.67%` (`33.3%` tr) | `71.67%` (`91.7%`) | `29.17%` (`29.2%`) | `73.33%` (`83.3 / 91.7 / 91.7 / 100 / 0.0%`) |
| **`6_trl_grpo_verifiable`** (`16` silicon steps) | `61.425 GiB` | `1,228.68 s` | `16.67%` (`33.3%` tr) | `65.00%` (`58.3%`) | `29.17%` (`25.0%`) | `65.00%` (`50.0 / 50.0 / 66.7 / 83.3 / 75.0%`, `-21.7 pp`) |
| **`7_myron_full_chained`** (`KD → Nudge+SMPO → DAPO`) | `77.285 GiB` | `5,344.74 s` (Stages B+C+D) | `16.67%` (`33.3%` tr) | **`86.67%` (`100%` He)** | `29.17%` (`29.2%`) | **`85.00%` (`66.7 / 100 / 75.0 / 100 / 83.3%`, `+20.0 pp` vs TRL RL)** |

- **Where `myron` Won & Zero-Dependency `PEFT` Fidelity:**
  - `5_myron_topk_kd` distilled a **`594B` teacher into a `26.4B` student on a single `95 GiB` GPU** with **`+744 KiB` (`0.001 GiB`) extra VRAM** over student-only SFT (where `TRL DistillationTrainer` OOMed at `87.24 GiB`), lifting `Inkling-2-Mini`'s `logic_quant` `66.67% → 91.67%` (`+25.00 pp`) and `cs_systems` `75.00% → 83.33%` (`+8.33 pp`), while `strict_format` dropped to `0.0%` because `teacher_kd_train.jsonl` contained zero JSON-schema replay rows.
  - `3_myron_sft` ran **`1.18×` faster** than `TRL SFTTrainer` (`844` vs `718–729 tok/s`), beat matched-replay `2_trl_sft_replay` by **`+8.33 pp` unseen translation (`+12.50 pp` `gcc -O2` C-equivalence)** and **`+26.66 pp` 5-slice retention (`88.33%` vs `61.67%`)**, and exceeded Base `Inkling-2-Mini` retention (`88.33%` vs `86.67%`).
  - `7_myron_full_chained` recovered `strict_format` (`0.0% → 83.33%`), reached **`100.0%` held-out Hebrew reasoning on both dev and test (`+50.00 pp` over `6_trl_grpo_verifiable`)**, beat `6_trl_grpo_verifiable` by **`+20.00 pp` overall test retention (`85.00%` vs `65.00%`)**, and passed isolated `/tmp` zero-`myron` `peft.PeftModel` verification with **`bf16_same_dtype_max_logit_err = 0.0`, `100.0%` top-1 agreement, and `0` missing-key warnings**.
- **Where the 200-Step Rank-16 Looped-MoE Budget Broke Down:**
  - Unregularized target-only `1_trl_sft_no_replay` reached higher unseen binary-to-C translation (`45.83%` vs `37.50%` in `3_myron_sft` and `29.17%` in replay/KD/RL arms) at the cost of `-11.67 pp` 5-slice forgetting (`strict_format` `100% → 75%`, `cs_systems` `75% → 58.3%`).
  - Unlike dense `Qwen3-1.7B` (`8.33%` dev raw-hex synthesis `pass@1`), **all** `200`-step rank-`16` (`9.78M / 26.4B = 0.037%`) language-attention/gate LoRA arms on `Inkling-2-Mini` scored **`0.0%` unseen 20-vector raw-hex synthesis `pass@1`** (reaching `6.47%–8.99%` partial vector pass rates) and **`0.0%` zero-shot binary Tic-Tac-Toe `pass@5`**. Adapting only shared attention/gate projections without routed-expert LoRA across `3×`-looped core blocks (`6–17`) is sufficient to teach `objdump` disassembly-to-C reverse engineering (`29.2%–45.8%`) while preserving bilingual reasoning (`85.0%–88.3%`), but lacks the byte-table capacity to emit exact `rel8` displacements and ModR/M encodings without an assembler in `200` steps.

### 4. Strict Data Governance (`myron data`) & Multi-Session Runner / Speech Hardening
Alongside Slice 11, sibling dogfood audits exercised `myron`'s contracts, CUDA runner, and non-CausalLM speech & authorship recipes end-to-end (`1,265+` deterministic CPU tests passing, plus isolated Apple MLX and `NVIDIA GB10` / `4× RTX PRO 6000 Blackwell` CUDA checks):
1. **Data Governance, Sealed Drive Lifecycle & Explicit File Guards (`myron/contracts/data_governance.py`, `myron/cli.py`, `myron/data.py`):**
   - Shipped `myron data inspect|mark|verify|seal|restore|clean`: thinking-format detection (`<|content_thinking|>`, `<think>`, `reasoning_content`), `EPHEMERAL-DISTILL.txt` lineage on temporary Top-$K$ shards, strict `NEVER-TRAIN.txt` & `held_out` inheritance (rejecting `EPHEMERAL-DISTILL` + `NEVER-TRAIN` conflicts), explicit regular-file JSONL row scanning across `.jsonl`/`.ndjson`/`.rows`/`.json`/`.txt`/suffixless inputs (`role` and `split` evaluation aliases blocked even under conflicting train tags), bidirectional + one-way `rclone check` before local purge to `SEALED_ON_DRIVE.txt` + `METADATA.tar.zst`, sibling-staged restore verifying pinned `MANIFEST.json` SHA-256 (`84/84` disposable export/rclone/collision checks + `12/12` + `63/63` filename-form checks), and disk-ceiling cleanup that never deletes `NEVER-TRAIN` assets.
2. **CUDA Runner Restart & Numerical Reliability Guards (`myron/backends/torch_cuda/`):**
   - Atomic per-file `fsync` + `os.replace` checkpoint publication and optional `recipe.resume_identity()` cursor fingerprinting ([`asr_restart_cuda.json`](benchmarks/receipts/asr_restart_cuda.json): `57 µs` per 4-batch stream on `GB10`, bitwise `19 → 64` replay, shuffled stream rejected before restore); per-slice `{score, count, aux}` `log.jsonl` validation telemetry; opt-in `Fp32Master` dense `bf16` master-weight wrapper ([`master_weights_cuda.json`](benchmarks/receipts/master_weights_cuda.json)); opt-in `1`-indexed cosine LR + `0.356 ms` on-device FP32 `lerp_` EMA (`"linear"` / `"uniform"` warmup) and opt-in `RunConfig.ema_start_step` delaying host/device EMA accumulation until post-warmup steps ([`update_policy_cuda.json`](benchmarks/receipts/update_policy_cuda.json), [`ema_warmup_cuda.json`](benchmarks/receipts/ema_warmup_cuda.json)); opt-in `torch_strict_optimizer_resume` binding ordered parameter names/shapes/dtypes and group options ([`optimizer_identity_cuda.json`](benchmarks/receipts/optimizer_identity_cuda.json): `0.854 ms` for `655` tensors); opt-in `torch_strict_partial_resume` binding tensor roles, tied aliases, persistent buffers, and frozen base parameter bytes before any `save_trainable_only` restore ([`partial_resume_cpu.json`](benchmarks/receipts/partial_resume_cpu.json): 1-thread FP32 synthetic `32 MiB` frozen + `131,072` trainable capture `15.510 ms`, strict export `15.702 ms` vs ordinary partial export `0.052 ms`, payload check `0.101 ms`—explicit host scan cost on unsharded trusted checkpoints, no GPU claim); multi-rank distributed stream-exhaustion coordination failing all ranks before gradient `all_reduce` on empty or exhausted one-shot iterators; opt-in `torch_preserve_module_modes` keeping frozen sub-blocks in `.eval()` ([`module_mode_cuda.json`](benchmarks/receipts/module_mode_cuda.json)); opt-in post-reduction finite loss/grad-norm guard ([`finite_update_cuda.json`](benchmarks/receipts/finite_update_cuda.json): `+0.008 ms` clipped); opt-in per-rank RNG state recovery under uneven sequence shapes ([`rank_rng_cuda.json`](benchmarks/receipts/rank_rng_cuda.json)); standalone `ENOSPC` checkpoint/log skew `recovery_audit` ([`recovery_audit_cpu.json`](benchmarks/receipts/recovery_audit_cpu.json)); and optimizer-free `probe_backward` ([`backward_probe_cuda.json`](benchmarks/receipts/backward_probe_cuda.json): `+512 B` over direct eager backward).
3. **Synthetic-Verified Speech & Bounded RNN-T Primitives (`myron/recipes/asr_*.py`, `myron/asr_transducer_*.py`):**
   - **Disentangled Signature, Routed Multi-Author Likelihood & Sequential MTP Verifier Recipes (`myron/recipes/{orthogonal_signature.py,routed_likelihood.py,routed_mtp.py}`):** Added `OrthogonalSignatureRecipe` (`MultiDepthSpanReadout` FP32 multi-depth + positional-thirds + learned-attention pooling with `OrthogonalSignatureHead`: orthogonal `u_sig ⊥ u_prompt` subspace projection, Gram/cross-covariance + GRL invariance, Sub-Center ArcFace, sibling-boosted SupCon, damped Sinkhorn, and prompt-similarity repulsion), `RoutedLikelihoodRecipe` (`RoutedAuthorCausalLM` wrapping any CausalLM trunk with $K$ virtual author prefixes, shared-$A$ / $K$-routed-$B$ `bmm` LoRA, activation-checkpointing route preservation, tiled per-token log-probabilities, and length-normalized sibling contrastive LLR margin), and `RoutedMTPRecipe` (5-hook `TaskRecipe` over a frozen `bf16`/`fp16` multi-depth CausalLM trunk + FP32-master $K$-author sequential Multi-Token Prediction speculative verifier across horizons $t+1\dots t+4$ with prompt-cluster demeaned confidence fusion and `chunked_token_logprobs` biasless recomputation; [`mtp_chunked_wrx.json`](benchmarks/receipts/mtp_chunked_wrx.json) on synthetic `RTX PRO 6000 Blackwell Max-Q`, `BF16`, `H = 2,560`, `V = 151,936`, `16,384` tokens, `tile = 512`: cuts forward+backward peak allocation **`6.59×` from `11.102 → 1.684 GiB`** with **`0.0` `logp` and `dh` max abs error**, trading `18%` fully dense throughput (`58.4k` vs `71.3k tok/s`) for backward tile recomputation while running **`1.30×` faster (`58.7k` vs `45.1k` valid `tok/s` in `1.655 GiB`)** at `62.5%` valid tokens via padding skip, and running `B = 16, T = 512, K = 4, M = 4` synthetic 3-step AdamW in `38.08 GiB`; complements Apple Cut Cross-Entropy, arXiv:2411.09009, and Liger).
   - Added differentiable listwise N-best expected-word-edit risk with opt-in position-scoped reference word-network DP and opt-in `exact_alternatives=True` whole-phrase-only jumps (`WordReference` / `WordAlternatives`, [`asr_nbest_cuda.json`](benchmarks/receipts/asr_nbest_cuda.json): `9.51e-9` loss / `1.79e-9` grad gap; [`asr_word_alternatives_cpu.json`](benchmarks/receipts/asr_word_alternatives_cpu.json): `10` hypotheses × `9` binary spans reuse `0.72 ms` vs pre-expanded Python `164.4 ms`, `48` binary spans `16.03 ms` without enumeration, matching `1,728` exhaustive `RapidFuzz` checks while compiled `RapidFuzz` beats pure-Python network DP on small enumerations; [`asr_exact_alternatives_cpu.json`](benchmarks/receipts/asr_exact_alternatives_cpu.json): `10` hypotheses literal / exact / network `0.126 / 0.203 / 0.232 ms` at `9` binary spans and `2.707 / 4.314 / 5.045 ms` at `48` spans, charging `2` edits instead of `1` on silence or unrelated 1-word hypotheses against a 2-word→1-word compound alternative; and read-only `summarize_nbest_supervision` in [`asr_nbest_supervision_cpu.json`](benchmarks/receipts/asr_nbest_supervision_cpu.json): `4,096 × 5` single `1.346 ms` / paired `3.067 ms` vs checked scalar `6.110 ms` on 1 CPU thread across `2,916` generated lists, auditing eligible choices, active cost spread, oracle headroom, and changes modulo per-row additive constants as an integer feasibility preflight without gradient promises or conventional WER changes), sparse top-$K$ + reference ASR decoder distillation ([`asr_distill_cuda.json`](benchmarks/receipts/asr_distill_cuda.json): `961.6 MB → 78.2 MB` student incremental VRAM, `42.0 → 68.9 ms` memory-for-time tradeoff), grouped speech sequence preference scoring ([`asr_sequence_cuda.json`](benchmarks/receipts/asr_sequence_cuda.json): `835.8 MB → 70.2 MB`, `43.2 → 69.5 ms`), bounded intra-utterance RNN-T loss with optional `accumulate_feature_grads_fp32=True`, fused Triton edge normalization, exact FP64 Triton wavefront alignment, pooled microbatch/rank `asr_transducer_accumulation_scales`, and `plan_asr_transducer_batches` ([`asr_transducer_cuda.json`](benchmarks/receipts/asr_transducer_cuda.json), [`asr_transducer_batches_cuda.json`](benchmarks/receipts/asr_transducer_batches_cuda.json)), plus `torch`-free NumPy `asr_transducer_logprob`, batched time-synchronous `asr_transducer_beam_search` with explicit `omitted_logprob` accounting and opt-in `early_stop=True` intra-frame depth pruning, and per-utterance bounded `TransducerStateScorer` prefix-state caching with optional `batch_step` and `fingerprint` scalar-parity verification ([`asr_transducer_scores_cpu.json`](benchmarks/receipts/asr_transducer_scores_cpu.json), [`asr_transducer_search_cpu.json`](benchmarks/receipts/asr_transducer_search_cpu.json): `1.78e-15` max error across `269` exhaustive candidates; [`asr_transducer_stop_cpu.json`](benchmarks/receipts/asr_transducer_stop_cpu.json): `20 × 13,088` `B=4, K=10` cut callback calls `200 → 36`, joint rows `797 → 141`, and search time `107.27 → 17.24 ms` on Apple CPU / `114.42 → 18.59 ms` on `GB10` CPU with exact survivor bits and `1.60e-16` max omitted-log gap, while tiny masked ties `0.0306 → 0.0323 ms` and `forced_only` `0.704 → 0.718 ms` add minor check overhead; [`asr_transducer_state_cpu.json`](benchmarks/receipts/asr_transducer_state_cpu.json): `20 × 13,088` `B=4, K=10` cut 64-lane integer predictor transitions `6,933 → 721` full / `1,419 → 169` stopped with `43` / `38` peak retained states, `92.76` & `26.82 ms` vs `91.98` & `26.75 ms` direct hand cache on Apple CPU and `106.62` & `30.64 ms` vs `105.73` & `30.39 ms` on `GB10` CPU; and `TransducerJoint` in [`asr_transducer_joint_cpu.json`](benchmarks/receipts/asr_transducer_joint_cpu.json): `13,088` labels, short `129`-row path manual / scalar / byte-checked `10.67 / 10.75 / 11.27 ms` and full `637`-row path `52.54 / 54.12 / 55.78 ms`—an opt-in correctness verification cost running both scalar and batched evaluations on observed requests; neural forward costs excluded). All committed speech receipts use synthetic tensors only; numerical parity holds at fixed projection tile width (different BF16 projection tilings can shift zero-moment AdamW step directions despite matching first-order gradients within `bf16` tolerance).
