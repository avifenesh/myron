# `myron` — Core Package Reference

This package implements the three-strata post-training engine: **Layer 0** pure-Python and `safetensors` contracts, **Layer 1** native hardware runners (`torch_cuda` and `mlx_metal`) with tiled giant-vocabulary kernels, and **Layer 2** composable algorithms plugged into a five-hook `TaskRecipe` protocol.

Nothing in `myron` requires a workload to subclass `transformers.PreTrainedModel` or emit `[B, T, V]` float32 logits.

---

## Package Topology

| Module | Stratum | Responsibility |
| :--- | :--- | :--- |
| [`protocol.py`](protocol.py) | Seam | Typed 5-hook `TaskRecipe` (`build_state`, `build_data`, `parity_gate`, `forward_and_loss`, `evaluate_slice`), `RunConfig`, `SliceMetric`, `StageReceipt`. |
| [`contracts/leak_guard.py`](contracts/leak_guard.py) | Layer 0 | Pre-flight 12-word semantic shingling, 24-byte `.text` opcode-block shingling, lossless integer `pcm16_md5` + exact `1/32768`-grid `pcm16_from_normalized` audio hashing, `group_id` split checks, and `NEVER-TRAIN.txt` enforcement. |
| [`contracts/pcm_overlap.py`](contracts/pcm_overlap.py) | Layer 0 | Opt-in mono `16 kHz` PCM16 winnowed landmarks (`pcm16_landmarks`) and byte-verified signed overlap offsets (`pcm16_overlap_offsets`) across cropped, padded, or joined audio with explicit `UnsupportedPCMOverlap` bounds. |
| [`contracts/jsonl_audit.py`](contracts/jsonl_audit.py) | Layer 0 | Streams training rows against held-out turns and specifications. Rejects empty files and rows whose question it cannot read, and reports each matching row once per criterion. |
| [`contracts/library_bridge.py`](contracts/library_bridge.py) | Layer 0 | Checks native seals and the library's nested, data-relative SHA-256 manifests. Reads protection flags and markers above shards. |
| [`contracts/secret_scan.py`](contracts/secret_scan.py) | Layer 0 | Reads every file of an asset for tokens and private keys: text, archives, SQLite, Parquet and captures. The built-in patterns always run, [`scrump`](https://github.com/avifenesh/scrump) adds its rules when installed (with SHA-256 file preimage-witness filtering), matched values are never printed, and a file that cannot be read is a finding. |
| [`contracts/data_governance.py`](contracts/data_governance.py) | Layer 0 | Thinking-trace & temporary-distillation (`EPHEMERAL-DISTILL.txt`) marking, `NEVER-TRAIN.txt` inheritance, [`scrump`](https://github.com/avifenesh/scrump)-backed secret scanning, `rclone` Drive sealing (`SEALED_ON_DRIVE.txt` + `METADATA.tar.zst`), sibling-staged restore, and disk-ceiling cleanup. |
| [`contracts/shard_format.py`](contracts/shard_format.py) | Layer 0 | Zero-copy `safetensors` layout for bit-packed `uint24` Top-$K$ teacher distributions (`~583×–1,006×` smaller than `fp16` logits) and multi-layer hidden/GDN states. |
| [`contracts/val_delta.py`](contracts/val_delta.py) | Layer 0 | Sample-size-scaled multi-slice Pareto promotion gate separating regression-free `best/` weights from unconstrained `best_raw/`. |
| [`contracts/parity.py`](contracts/parity.py) | Layer 0 | Pre-step-1 forward numerical verification between training graphs and quantized/compiled serving runtimes (`vLLM`, `SGLang`, `oMLX`). |
| [`backends/torch_cuda/`](backends/torch_cuda/) | Layer 1A | `CudaEngineRunner` (atomic `fsync` + `os.replace` checkpoints, `resume_identity()`, per-slice `log.jsonl` `{score, count, aux}` telemetry & protected core step fields, `ema_start_step`, multi-rank stream-exhaustion guard, opt-in `Fp32Master`, `torch_strict_optimizer_resume`, `torch_strict_partial_resume` with disjoint packed-storage byte-span & 4-bit `quant_state` sidecar verification, `torch_preserve_module_modes`, finite-update & per-rank RNG guards, `recovery_audit`, `probe_backward`), `DistContext` (zero-wrapper `torchrun` NCCL/Gloo DDP), `LengthMatchedGroupSampler`, `AdapterDeltaSyncManager`, and fused softcapped vocabulary/transducer kernels. |
| [`backends/mlx_metal/`](backends/mlx_metal/) | Layer 1B | `MlxEngineRunner` (`fp32` master parameters over borrowed quantized `oMLX` targets with `lockf` GPU mutex) and `omlx_bridge.py` (`uint32` packed-weight cast guard + Zero-KV bundle export). |
| [`adapters/`](adapters/) | Layer 1 | `LoRALinear` (`fp32` master LoRA, RsLoRA, detached-norm DoRA & QDoRA without `[B, T, D_out]` base weight cast copies), `moe_qlora.py` (`QuantizedLinear4bit` NF4 double-quant, `MoeExpertsLoRA` 3D sparse-MoE 4-bit/BF16 expert banks with coalesced `argsort`/`bincount` routing + FP32-master per-expert LoRA, streaming meta-skeleton `load_hf_signature_classifier`), and zero-initialized residual `DeltaSidecar`. |
| [`weight_ops/`](weight_ops/) | Layer 1 | Zero-VRAM host-RAM `CpuEmaTracker`, on-device FP32 `lerp_` EMA (`linear` & `uniform` warmup), `uniform_swa_soup`, `sweep_layerwise_wise_ft` (LoRA factors are merged as the update they stand for), and exact linear `lora_wise_ft` (`B_scaled = alpha_g * B`). |
| [`recipes/`](recipes/) | Layer 2 | `SftPreferenceRecipe` (`SFT`/`SMPO`/`0-GiB DPO`), `OfflineTopKDistillRecipe`, `OnlineOnPolicyDistillRecipe`, `SurgicalMidCotNudgeHarvester`, `OnlineGrpoRecipe` (`GRPO`/`DAPO`/`Dr.GRPO`/`GSPO`), `ZeroKvTetherDrafterRecipe`, `OrthogonalSignatureRecipe` (+ `SignatureBatching`, checkpointed multi-backbone `packed_varlen` & `selective_hidden_states`), `qwen_style` (`drinkme` W8/W4 rank-16 classifiers), `RoutedLikelihoodRecipe` (+ bounded `precompute`/`recompute` head), `RoutedMTPRecipe` (+ `chunked_token_logprobs` & `selected_logprobs`), `StreamingRnntRecipe`, `AsrNBestRecipe` (+ `summarize_nbest_supervision`, `asr_opportunity` & `asr_pair_bounds`), `AsrDistillRecipe`, `AsrSequencePreferenceRecipe` (+ `asr_token_evidence` & `asr_beam_trace`), and bounded `asr_transducer` (+ Triton edge/wavefront & `asr_transducer_batches`). |
| [`tether/`](tether/) | Layer 2 | Qwen4 Tether v1–v4 zero-KV drafter (`model.py`), online trainer with an in-process vLLM FP8 teacher (`train.py`, `myron tether train`), vLLM `qwen4_moe` state patch (`vllm_patch.py`). |
| [`asr_transducer_scores.py`](asr_transducer_scores.py), [`asr_transducer_search.py`](asr_transducer_search.py), [`asr_transducer_state.py`](asr_transducer_state.py), [`asr_transducer_joint.py`](asr_transducer_joint.py) & [`asr_word_alternatives.py`](asr_word_alternatives.py) | Interop | `torch`-free NumPy RNN-T path scorer (`asr_transducer_logprob`), batched time-synchronous candidate beam search (`asr_transducer_beam_search`) with `max_symbols_per_frame`, `early_stop`, and `omitted_logprob`, bounded `TransducerStateScorer` predictor cache, `TransducerJoint` scalar-vs-batched byte check, and `WordReference` position-scoped reference word-network + opt-in `exact_alternatives` whole-phrase edit DP. |
| [`hf.py`](hf.py) | Interop | Automatic `(trunk, lm_head)` discovery across CausalLM, VLM, and Looped MoE (`experts_implementation="auto"`, `logit_softcap`), Thin-QR SVD stage-anchored `merge_peft_wise_ft`, and canonical `PEFT` export/import. |
| [`data.py`](data.py) | Interop | Multi-schema chat tokenization (`<|content_thinking|>`, `<think>`, `reasoning_content`), binary-searched CoT truncation, `eval_cot_stub` masking, and SHA-256-stamped `capture_topk_shards`. |
| [`harvester.py`](harvester.py) | Fleet | Verifier-gated asynchronous teacher harvester with 3-constraint Roofline pace telemetry, unified `thinking + answer` budgets, CoT compaction, and live `control.json` hot-mutation. |
| [`fleet/chainer.py`](fleet/chainer.py) | Fleet | Unattended multi-stage runner chaining `LeakageGuard -> SFT -> Top-K KD -> GSPO RL -> SWA/WiSE-FT -> ParityGate -> MANIFEST.json`. |
| [`cli.py`](cli.py) | Entry | `myron` CLI (`audit-leak`, `capture-topk`, `train`, `wise-ft`, `harvest`, `data inspect|mark|verify|seal|restore|clean`) and 1-call `train_causal_lm` Python API. |

---

## Key Kernel & Numerical Invariants

### 1. Preallocated-Tile Giant-Vocabulary Heads (`V = 128,256 .. 262,208`)
Materializing float32 logits and gradients of shape `[N, V]` at `N = 16,384, V = 262,208` consumes `> 51 GiB` for dual-distribution KL alone.
- [`chunked_head.py`](backends/torch_cuda/kernels/chunked_head.py) and [`shortlist_kl.py`](backends/torch_cuda/kernels/shortlist_kl.py) preallocate a single reusable `[C, V]` (`C = 512..2,048`) tile buffer, compute exact online log-sum-exp, per-token `token_weights`, selective per-region `token_alpha_kl` Top-$K$ + residual tail-mass KL, speculative Top-16 shortlists, and analytical `grad_h` in one pass with **zero `[N, V]` autograd tape**.
- Certified gradient parity against dense `fp32` autograd: `max_abs_err = 3.42e-10`, cosine similarity `1.000000`.

### 2. Multimodal VLM & Zero-Dependency `PEFT` Fidelity
- On multimodal checkpoints (`Gemma3ForConditionalGeneration`, etc.), [`hf.py`](hf.py) preserves the outer mask/RoPE trunk for forward parity (`split_parity_max_err = 0.0`), scopes `all-linear` LoRA injection strictly to `.language_model` (excluding MoE `.gate` routers and sibling `vision_tower` / `multi_modal_projector` modules), and writes regex `exclude_modules` into `adapter_config.json`.
- Exported adapters load into vanilla `peft.PeftModel.from_pretrained()` and `vLLM` `LoRARequest` with **`0` `myron` imports, `0` missing-key warnings, and `0.0` same-dtype logit error**.

### 3. Zero-Wrapper `torchrun` Distributed Data Parallelism
- Standard `DistributedDataParallel` wraps models in `.module.` (mutating `state_dict` keys) and breaks when a single step runs multiple uneven forward passes (`SMPO` chosen/rejected, `OnlineGrpoRecipe` reference pass via `disable_adapters()`).
- [`DistContext`](backends/torch_cuda/dist.py) leaves the model unwrapped, broadcasts Rank-0 weights at step 0, shards length-matched batch super-groups across ranks, coalesces trainable gradients into a single `fp32` buffer for `dist.all_reduce(AVG)`, and broadcasts Rank-0 `ValDeltaGate` decisions (`0.0` Rank-0 vs Rank-1 parameter drift).

### Auditing a library export

Run `verify_sha256_manifest(version_dir)` on a complete local copy. It returns a boolean and a list of errors. Supply the version directory containing the trusted `MANIFEST.json` and its `data/` child. A staging directory with only metadata, a pointer to remote storage or a partial copy cannot validate the payload. Verifying consistency with a manifest assumes the manifest itself comes from a trusted source.

A measurement receipt can prohibit training without containing evaluation examples. Place a regular `NEVER-TRAIN.txt` at the root before calling `build_sha256_manifest(..., kind="receipt")`. Myron sets `never_train` to true and leaves `held_out` false. An evaluation still requires `held_out=True`. For a protected subtree, copy the marker to the new root before sealing. The verifier rejects a marker paired with trainable metadata and requires the canonical `NEVER-TRAIN` tag. The training guard also recognizes older spellings. Restore a complete asset before sealing it.

To repeat the [receipt checks](../benchmarks/receipts/receipt_markers.json), run `python -m benchmarks.bench_receipt_markers VERSION_DIR` on the restored Layby receipt. Mutations run in a temporary directory.

Run `myron audit-leak --train-jsonl train.jsonl --eval-jsonl eval.jsonl` on uncompressed JSONL. The command exits 0 on success and 2 on a failed check or an unreadable input. Each file needs at least one auditable row. A row whose question the audit cannot read fails it, and the output names the columns. Use `--audit-field` to name the column that holds the question. An instruction that more than half of the eval questions share is no leak. When a set has several instructions, or asks a few questions about many documents or pictures, name the column that differs: `--audit-field input`, `context` or `image`. The guard follows only ancestors of a training shard and its resolved path. Evaluation directories beside a training directory can safely carry their own markers.

The comparison uses NFC, case folding, optional Hebrew vowel and cantillation mark removal and word boundaries. It checks each user turn, looks for held-out tasks in system prompts, tool turns and model responses, and checks long copied passages in answers. A wrapper of up to 48 words that many eval rows share is allowed and counted in `boilerplate_only_rows`. A shared short answer label alone does not imply a shared question. For templates, supply `audit_text` or `spec_text` to focus partial comparisons on the problem. By default, shingling uses 12 words. Six to eleven words produce one key for the entire text. Shorter questions still participate in exact comparisons. Use stable group IDs, as the fallback fields are `task_id` and `id`.

To attribute text matches to evaluation sessions, build a local reverse index with `word_shingles` and join its keys against `LeakageGuard.match_text(text).shared`. Check normalized equality separately for short messages. Keep matching keys and text private. Report overlaps in user, session and record IDs separately from text matches. Shared commands and repeated templates warrant inspection.

The CLI checks text, identifiers and training protection. To check PCM or license allowlists, call `LeakageGuard.audit_rows` with the audio lookup or the configured licenses. File access guards apply where a path is available. Materializing rows in memory loses their directory provenance.
