<p align="center">
  <img src="docs/assets/myron-header.svg" alt="myron — Standalone dual-runtime post-training and distillation engine for PyTorch CUDA and Apple MLX Metal" width="100%">
</p>

**myron** is a standalone post-training, white-box distillation, and verifiable reinforcement learning engine with native execution backends for **PyTorch CUDA** (Blackwell, Hopper, Ampere, Ada) and **Apple MLX Metal** (M-series).

Off-the-shelf post-training frameworks couple their distributed outer loop, checkpointing, and promotion logic to `AutoModelForCausalLM(input_ids)` and dense `[B, T, V]` float32 logits. That coupling breaks on giant `152K–262K` vocabularies, co-resident `27B+` white-box teachers, non-causal speculative drafters, and streaming audio transducers. `myron` separates the execution engine from model inheritance through a five-hook `TaskRecipe` protocol and exports standard HuggingFace `PEFT` bundles that load directly into `peft.PeftModel`, `transformers`, `vLLM`, `SGLang`, and `oMLX` with zero `myron` dependency at serve time.

---

## Train an 18-way Qwen classifier

[Open the A100 notebook](https://colab.research.google.com/github/avifenesh/myron/blob/main/experiments/qwen_style/colab.ipynb) or [run `myron train-style`](experiments/qwen_style/README.md). Myron trains rank-16 PEFT adapters and a classification head on Qwen3.8-27B or Qwen4-35B-A3B. The frozen base is a W8 pack built and loaded by `myron.quant`. Your JSONL needs raw `text` and an integer `label`.

## Train a Glimmer DFlash2 assistant

[`myron dflash2 glimmer`](docs/glimmer-dflash2.md) checks the Q24 token archive, compares the PyTorch forward pass with an MLX capture, and fine-tunes the proposal model against a frozen target. It exports an MLX assistant and compares accepted prefixes at the same draft widths on held-out conversations. The [Q24 pilot](docs/glimmer-dflash2.md#q24-pilot) kept the original assistant.

## Train a model that names the author

`myron author-writer` trains LoRA on a causal LM to write as each of its authors, then scores an answer under every candidate. On Qwen3-14B-Base and one 300 W RTX PRO 6000 it trains at up to 4,935 tok/s, against 2,398 for the same packs without fused layers. That speed needs `--fp8-backward`, the default without a contrast. Every run first compares its gradient and its scores with fp32 on 32 random rows (`--gradient-rows`) and stops if an error is too large. If that happens, use `--no-fp8-backward`. In 200 updates from two starts, FP8 changed the loss no more than another random start did. On four cards it trains at up to 19,075 tok/s.

With `--beta` the loss also compares candidate authors. Add `--share-prefix --fp32-sums` there: one copy of the prefix for all candidates, and sums in fp32. With six candidates, one card then trains up to 2.48 rows/s, against 1.10 with copied prefixes, and four cards up to 10.87. Start from an adapter that was trained without `--beta`: on real rows the gate refused a contrast from a fresh one. Loss curves against copied prefixes are still open.

Always search for the learning rate, and choose it with rows held back from training (`--held`). Start at 1.5e-4 for a fresh adapter and ten times lower for one that is already trained (`--init-adapter`). These values come from one search of 200 updates on Qwen3-14B-Base, where 5e-5 was too low for a fresh adapter of rank 16 and rank 64 at 1.5e-4 did best. That is an observation without a receipt.

The [journal entry](JOURNAL.md) has the quality gate and what is still open.

## Train small models to tell two authors apart

`myron pair-specialist` learns from pairs of texts, one by each author on the same question, and scores single texts. It trains three arms on the same folds: one model per author, preference training that goes on from those two, and a classifier. `run` works on one card, `grid` runs blocks of models, arms and shares of the data on every free card, and `score` reads new texts. The search for the learning rate stays inside the training folds.

On 308 pairs of public text, Qwen3-0.6B-Base with LoRA of rank 64 trains the classifier at up to 73,917 tok/s on one 300 W RTX PRO 6000, and the classifier on Qwen3-4B-Base at up to 13,768. [Receipt](benchmarks/receipts/pair_specialist_pro6000.json). Full fine-tuning (`--train full`) has not run on a card with fp32 weights yet.

## Quantize

For Mistral 5 Flash on two DGX Sparks, see the [Myron MXFP4 pack](https://huggingface.co/Avifenesh/NemoChonk-Flash-422B-A24B-Preview-Myron-MXFP4), [optional Tether heads](https://huggingface.co/Avifenesh/NemoChonk-Flash-422B-A24B-Preview-Tether) and [conversion instructions](docs/quant/flash.md#download-the-tested-weights). This format requires Myron and a compatible Flare recipe. On [12 cold requests with 8,192 input tokens each](docs/quant/flash.md#cold-8k-results-on-two-dgx-sparks), native MTP delivered 20.83 decode tokens/s with BF16 projections. MXFP8 GDP weights with BF16 inputs and banded expert launches delivered [26.88 decode and 17.05 end-to-end tokens/s](docs/quant/flash.md#group-expert-rows-into-bands). The [precision comparison](docs/quant/flash.md#choosing-the-projection-precision) uses unbanded MXFP8 exports; neither met the original replay threshold.

The quantization code that was drinkme now lives in [`myron/quant`](myron/quant), with its history. `myron quant --help` lists the planner commands, and `myron.quant.affine` exports, fetches and loads the W8 packs. Code and commands that import `drinkme` still work: `drinkme.X` is the same module as `myron.quant.X`, so existing receipts keep matching their source files. The two published packs keep their names and their `drinkme.json` manifests. Install with `pip install -e ".[quant]"`; [`docs/quant/constraints.txt`](docs/quant/constraints.txt) has the exact versions behind the receipts.

`myron quant export` takes any Hugging Face causal LM and writes the formats serving engines load: compressed-tensors for vLLM and SGLang (`w4a16-gptq`, `w4a16-awq`, `w8a8-int8`, `fp8`, `nvfp4`, `mxfp4`, through llm-compressor) and GGUF for llama.cpp and Ollama (`gguf-q8_0`, `gguf-q6_k`, `gguf-q5_k_m`, `gguf-q4_k_m`, through llama.cpp at a pinned tag). Every export is checked against the BF16 model in the engine that will serve it, on held-out text that LeakageGuard keeps apart from the calibration text, and gets a receipt (`myron-export.json`) with the source revision, versions, sizes, file hashes and the gate's numbers.

```bash
pip install -e ".[quant,export]"          # Python 3.11+
uv venv vllm-env && uv pip install --python vllm-env/bin/python vllm   # the gate's vLLM, kept separate
myron quant export Qwen/Qwen3-8B --format w4a16-gptq,fp8,gguf-q4_k_m --out exports \
  --vllm-python vllm-env/bin/python
```

On Qwen3-8B (one RTX PRO 6000), FP8 kept 95.2% top-1 agreement with BF16 in vLLM at perplexity 13.85 against 13.71, W4A16 GPTQ 89.2% at 14.27, and GGUF Q8_0 and Q4_K_M reached mean KL 0.0015 and 0.029 in llama.cpp. Granite-3.3-8B-Instruct was harder: its GGUF Q8_0 had a KL tail up to 11 nats, which came from llama.cpp's int8 activation path meeting Granite's embedding and logit multipliers. Keeping the embedding and `attn_output` in BF16 brought mean KL from 0.060 to 0.0047 for 9% more size. Every export gets a verdict against a measured noise floor, and a failing GGUF is retried with those tensors in BF16. [Receipts](benchmarks/receipts/quant/export/run.json).

For standard HuggingFace Hub checkpoints (`Qwen/Qwen3-Embedding-4B`, `allenai/OLMoE-1B-7B-0125`, `Qwen/Qwen3-30B-A3B-Base`, `Mixtral`, `Llama`, `Mistral`) on a single **`NVIDIA L4` (`22.04 GiB`)** or **`A100 40 GB`**, [`load_hf_signature_classifier`](myron/adapters/moe_qlora.py) pairs checkpointed zero-pad `packed_varlen` attention + `MultiDepthSpanReadout` + `OrthogonalSignatureHead` with 4-bit NF4 quantization of both 2-D projections and fused 3-D sparse-MoE expert banks (`Transformers 5.27.1 + PEFT 0.22.0` leaves 3-D MoE experts unquantized and upcasts them to `24.54 GiB` FP32 on `OLMoE-1B-7B`, crashing L4 at load). On `Qwen3-Embedding-4B` (`B = 8`, `512–2,048` tokens, `torch 2.15.0+cu132`), Myron ran **`2.80×–3.05×` faster on L4** and **`1.37×–2.76×` faster on A100** (`3.10×` / `2.80×` in `11.83 GiB` BF16 LoRA-16) while cutting `2,048`-token peak VRAM from `15.03 → 6.78 GiB`; on `OLMoE-1B-7B`, it trained all `64` experts (`138.0M` FP32-master params) in **`8.01 GiB` peak VRAM on L4** (and `30.5B` `Qwen3-30B-A3B` in `26.10 GiB` on A100, though per-expert Python NF4 dequantization is `0.715×` slower per step than unquantized FP32 `_grouped_mm` on A100 when `32.8 GiB` fits, and `Qwen3-30B-A3B` all-expert rank-16 LoRA exceeds L4 at `B = 4`; see [`single_gpu_moe_qlora_l4.json`](benchmarks/receipts/single_gpu_moe_qlora_l4.json) and [`single_gpu_moe_qlora_a100.json`](benchmarks/receipts/single_gpu_moe_qlora_a100.json)).

## Architecture

<p align="center">
  <img src="docs/assets/myron-architecture.svg" alt="myron three-strata architecture" width="100%">
</p>

Four design choices distinguish `myron` from monolithic CausalLM wrappers:

1. **Tiled & softcapped giant-vocabulary heads (`128K–262K` tokens):** [`myron/hf.py`](myron/hf.py) splits `(backbone_fn, lm_head_weight)` automatically across CausalLM, multimodal VLM, and looped sparse MoE checkpoints (`experts_implementation="auto"`, `final_logit_softcapping`, verifying `0.0` split forward error before step 1) and streams CE, Top-$K$ tail-mass KL, Hybrid ULD, SMPO/DPO, and RL logprobs through a reusable `[C, V]` tile buffer with zero `[N, V]` autograd graph.
2. **Decoupled `0 GiB`-teacher white-box distillation:** [`ShardFormat`](myron/contracts/shard_format.py) bit-packs `uint24` token IDs, error-diffused `int8` logprobs, and exact `fp16` residual tail mass (`583×–1,006×` smaller than `fp16` logits)—enabling single-GPU `594B → 26.4B` white-box distillation (`+744 KiB` teacher VRAM) where co-resident two-model distillation OOMs. The teacher is unloaded before student training begins, while selective per-token `token_alpha_kl` supervises `<think>` / `<|content_thinking|>`, post-CoT answers, and replay slices at independent KL strengths.
3. **Strict data governance, held-out defense & linear adapter geometry:** Pre-flight [`LeakageGuard`](myron/contracts/leak_guard.py) and [`data_governance`](myron/contracts/data_governance.py) block `12`-gram text, `24`-byte binary, PCM16 audio, and `NEVER-TRAIN.txt` / `SEALED_ON_DRIVE.txt` leaks; stamp SHA-256 `MANIFEST.json` + `shard_manifest.json` lineage (`thinking` traces, `EPHEMERAL-DISTILL.txt` teacher shards, secret scans); verify `rclone check --one-way` + bidirectional parity before purging local payloads to compressed `METADATA.tar.zst` stubs; and combine On-Policy Base-Student Self-Replay, [`ValDeltaGate`](myron/contracts/val_delta.py), and Thin-QR SVD stage-anchored [`merge_peft_wise_ft`](myron/hf.py).
4. **Zero-wrapper `torchrun` DDP & zero-dependency serving:** [`DistContext`](myron/backends/torch_cuda/dist.py) synchronizes unwrapped models via a single coalesced `fp32` `all_reduce` per step (`0.0` rank drift, full multi-forward `SMPO`/`GSPO` compatibility). Exported `PEFT` directories include automatic VLM `exclude_modules` (`vision_tower`, `multi_modal_projector`) and achieve `0.0` same-dtype `bf16` and `fp32` logit error in vanilla `peft.PeftModel`.

---

## Empirical Measurements

<p align="center">
  <img src="docs/assets/myron-benchmarks.svg" alt="myron empirical benchmarks across Qwen3-1.7B and Gemma-3 12B/27B vs HuggingFace TRL 1.20.0" width="100%">
</p>

Every number below is backed by a committed JSON hardware receipt in [`benchmarks/receipts/`](benchmarks/README.md) across **Blackwell SM120** (`RTX PRO 6000 96 GB`), **Ampere SM80** (`2× A100-SXM4-40GB`), **Ada SM89** (`RTX 4090 24 GB`), and **Blackwell GB10**.

### 1. Cross-Family Campaign A — `Inkling-2-Mini` `26.4B` Looped MoE (`V = 200,058`, `softcap = 30.0`, `RTX PRO 6000 Blackwell`)

Matched `9,781,248` language-trunk LoRA parameters (`r = 16, alpha = 32`, `vision_tower` / `mtp` / `router` excluded, `24` physical blocks with core layers `6–17` looped `3×` = `48` visits), distilling **`594B` `Inkling-2-Small`** quantized via `drinkme` (`4.14 bpw` EXL3, `0.0113` KL nats, `96.62%` top-1 agreement; [`slice11_drinkme_inkling2_small_teacher.json`](benchmarks/receipts/slice11_drinkme_inkling2_small_teacher.json)) on `3,933` `gcc`/`objdump` `x86-64` tasks + 5-slice English & Hebrew retention ([`slice11_inkling2_mini_vs_trl_cuda.json`](benchmarks/receipts/slice11_inkling2_mini_vs_trl_cuda.json)):

| Arm (`1× RTX PRO 6000 Blackwell 95 GiB`) | Peak VRAM | Train Time (`tok/s`) | Test Trans (`C-eq`) | Test 5-Slice Retention (`cs` / `he` / `logic` / `math` / `fmt`) |
| :--- | :---: | :---: | :---: | :---: |
| `0 · Untrained Inkling-2-Mini (26.4B)` | — | — | `0.0%` (`100%` trunc) | `86.7%` (`75.0 / 91.7 / 66.7 / 100 / 100%`) |
| `1 · TRL 1.20 SFTTrainer (no replay, 200 steps)` | `60.42 GiB` | `1,214.1 s` (`729/s`) | **`45.8%`** (`45.8%`) | `75.0%` (`58.3 / 83.3 / 66.7 / 91.7 / 75.0%` · `-11.7 pp`) |
| `2 · TRL 1.20 SFTTrainer (+unweighted replay)` | `60.42 GiB` | `1,200.8 s` (`718/s`) | `29.2%` (`25.0%`) | `61.7%` (`41.7 / 58.3 / 33.3 / 83.3 / 91.7%` · `-25.0 pp`) |
| **`3 · myron SFT (200K softcap CE + Self-Replay + WiSE-FT)`** | `61.36 GiB` | **`1,021.3 s` (`844/s`, `1.18×`)** | `37.5%` (`37.5%`) | **`88.3%` (`66.7 / 91.7 / 83.3 / 100 / 100%` · `+1.7 pp`)** |
| `4 · TRL 1.20 DistillationTrainer (live 594B → 26.4B)` | `87.24 GiB` | **CUDA OOM (`1,144 GiB` req)** | OOM | OOM (`594B` BF16 teacher exceeds `95 GiB` GPU) |
| **`5 · myron Top-128 KD (768× drinkme 594B shards, 0G teacher)`** | **`61.36 GiB` (`+744 KiB`)** | **`1,069.6 s`** | `29.2%` (`29.2%`) | `73.3%` (`83.3 / 91.7 / 91.7 / 100 / 0.0%` · `logic +25 pp`) |
| `6 · TRL 1.20 GRPOTrainer (16 silicon RL steps)` | `61.43 GiB` | `1,228.7 s` | `29.2%` (`25.0%`) | `65.0%` (`50.0 / 50.0 / 66.7 / 83.3 / 75.0%` · `-21.7 pp`) |
| **`7 · myron Chained (KD → Nudge+SMPO → DAPO + 0G Ref-KL)`** | `77.29 GiB` | `5,344.7 s` (B+C+D) | `29.2%` (`29.2%`) | **`85.0%` (`66.7 / 100 / 75.0 / 100 / 83.3%` · `+20.0 pp` vs TRL RL)** |

**Measured limit on looped sparse MoE:** Target-only `TRL SFTTrainer` (`Arm 1`) reached higher unseen binary-to-C translation (`45.8%` vs `37.5%` in `Arm 3` and `29.2%` in replay/KD/RL arms) at the cost of `-11.7 pp` forgetting, and across all `200`-step rank-`16` attention/gate-only LoRA arms (`9.78M / 26.4B = 0.037%`, no routed-expert LoRA) on `Inkling-2-Mini`'s `3×`-looped core, unseen 20-vector raw-hex `x86-64` synthesis `pass@1` (`0.0%`, up to `6.5%–9.0%` partial vectors) and binary Tic-Tac-Toe (`0.0%` `pass@5`) remained at `0.0%`.

### 2. Cross-Family Campaign B — Google `Gemma-3 12B-IT` VLM (`V = 262,208`, `2× A100-40GB`)

Matched `65,470,464` language-trunk `all-linear` LoRA parameters (`r = 16, alpha = 32`, `vision_tower` excluded), distilling `Gemma-3 27B-IT` (`27.4B`, `V = 262,208`) + silicon-verified `qwen4-max` `x86-64` traces ([`slice10_gemma3_12b_vs_trl_cuda.json`](benchmarks/receipts/slice10_gemma3_12b_vs_trl_cuda.json)):

| Arm (`2× A100-SXM4-40GB`) | Peak VRAM | Train Time (`tok/s`) | Dev MC | Dev Retention | Test Retention (`cs` / `logic` / `math` / `fmt`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `0 · Untrained Gemma-3 12B-IT` | — | — | `0.0%` | `50.0%` | `47.9%` (`33.3 / 75.0 / 83.3 / 0.0%`) |
| `2 · TRL 1.20 SFTTrainer (+25% Qwen replay, 2×DDP)` | `26.33 GiB` | `382.2 s` (`1,003/s`) | `12.5%` | `64.6%` | `50.0%` (`33.3 / 33.3 / 66.7 / 66.7%`) |
| **`3 · myron SFT (2×DDP, 262K Chunked CE + Self-Replay)`** | **`26.21 GiB`** | **`275.4 s` (`1,486/s`, `1.48×`)** | `4.2%` | **`66.7%`** | **`58.3%`** (`66.7 / 66.7 / 83.3 / 16.7%`) |
| `4 · TRL 1.20 DistillationTrainer (live 27B → 12B)` | `74.79 GiB` | **CUDA OOM (`step 0`)** | OOM | OOM | OOM (`>78.98 GiB` across `2× A100`) |
| **`5 · myron Top-128 KD (1,006× 27B shards, 0 GiB teacher)`** | **`26.22 GiB`** | **`261.8 s` (`1,563/s`, `+115.8s` cap)** | `8.3%` | **`68.8%`** | **`62.5%`** (`58.3 / 66.7 / 83.3 / 41.7%`) |
| `6 · TRL 1.20 GRPOTrainer (12 silicon RL steps)` | `27.90 GiB` | `1,897.9 s` (`31.6 m`) | `12.5%` | `68.8%` | `52.1%` (`33.3 / 33.3 / 66.7 / 75.0%`) |
| **`7 · myron Chained (KD → Nudge+SMPO → Split-GPU vLLM+GSPO → SWA WiSE-FT)`** | **`27.55 GiB`** | **`970.1 s` train (`1,483s` w/ sweep)** | **`8.3%` (`12.5%` soup)** | `60.4%` | **`66.7%` (`66.7 / 75.0 / 91.7 / 33.3%` · `+18.8 pp`)** |

### 3. Cross-Family Campaign C — `Qwen/Qwen3-1.7B` (`V = 151,936`, `RTX PRO 6000 Blackwell`)

Matched `17,432,576` `all-linear` LoRA parameters (`r = 16, alpha = 32`), distilling `Qwen/Qwen3-4B` + `qwen4-max` `x86-64` traces ([`slice8_qwen_vs_trl_cuda.json`](benchmarks/receipts/slice8_qwen_vs_trl_cuda.json)):

| Workload | `TRL 1.20.0` | `myron` | Measured Delta |
| :--- | :---: | :---: | :--- |
| **LoRA SFT + Replay (`200` steps)** | `5.062 GiB` · `5,389 tok/s` · `31.3%` test retention | **`4.745 GiB` · `10,975 tok/s` · `50.0–56.3%` retention** | **`2.04×` faster · `+18.8 to +25.0 pp` retention** |
| **White-Box KD (`Qwen3-4B → 1.7B`)** | `13.282 GiB` · `1,292.7 s` · `0.0%` MC (`100%` trunc) | **`4.745 GiB` · `99.1 s` (`583×` shards) · `68.8%` dev know** | **`13.0×` faster · `2.80×` lower VRAM (`0 GiB` teacher)** |
| **Chained Self-Distill + Silicon RL** | `5.456 GiB` · `849.3 s` · `0.0%` raw-hex synthesis | **`6.130 GiB` · `12.5%` dev MC · `8.3%` raw-hex `pass@1`** | **Unlocks 20-vector `PROT_EXEC` synthesis · `3.4×` test vec** |
| **Teacher Harvesting (`24` x86-64 tasks)** | `169.1 s` · `3.7%` Roofline · `3.67×` token waste | **`38.4 s` · `62.4%` Roofline · `1.04×` token waste** | **`4.41×` faster · `<0.5s` live `control.json` steering** |

### 4. Non-CausalLM & Kernel Roofline Proofs

| Workload & Hardware | Baseline Failure Mode | `myron` Measured Result | Receipt |
| :--- | :--- | :--- | :--- |
| **`248,320`-Vocab Shortlist + Top-128 KL (`16,384` tok, Blackwell)** | Unchunked dual-logit KL OOMs (`>94.97 GiB`) | **`2.44 GiB` @ `46,964 tok/s`** (`3.4e-10` fp32 grad err) | [`slice3_cuda.json`](benchmarks/receipts/slice3_cuda.json) |
| **`248,320`-Vocab RL Per-Token Logprobs (`16,384` tok, A100-40GB)** | Unchunked `log_softmax` OOMs (`>39.49 GiB`) | **`2.37 GiB` @ `40,010 tok/s` · `19.7 ms` GPU delta sync** | [`slice4_cuda.json`](benchmarks/receipts/slice4_cuda.json) |
| **Zero-KV Block Drafter (`2,048` anchors = `10,240` `248K` slot tok, RTX 4090)** | EAGLE/MTP full-vocab KL OOMs at `1,024` anchors | **`2.98 GiB` @ `5,873 anc/s` · `0.00 B` KV · `0.0` oMLX `τ` diff** | [`slice5_cuda.json`](benchmarks/receipts/slice5_cuda.json) |
| **Streaming `FastConformer-RNNT` (`2.21B`-elem lattice + silence, RTX 4090)** | `>2^31` `INT32` index overflow & `14.1 GiB` 4D silence lattice | **`0.24 GiB` (`57.6×` cut / `58.6×` faster) · `0.0%` hallucination** | [`slice6_cuda.json`](benchmarks/receipts/slice6_cuda.json) |

### Scope: When to Choose `myron` vs `TRL` / `Axolotl`

- Choose **`TRL` / `Axolotl`** when you need DeepSpeed ZeRO-3 full-parameter `70B+` YAML training pipelines or multi-critic reward-model PPO out of the box.
- Choose **`myron`** when you want single- or multi-GPU `LoRA`/`RsLoRA`/`DoRA`/`DeltaSidecar` post-training on `128K–262K` vocabularies, `0 GiB`-teacher white-box Top-$K$ or cross-tokenizer ULD distillation, multi-slice `ValDeltaGate` + linear `lora_wise_ft` anti-forgetting protection, Roofline-governed teacher harvesting, Apple Silicon `MLX` parity with `oMLX`, or non-CausalLM `TaskRecipe` workloads (speculative drafters, streaming RNN-T speech, multimodal sidecars).

---

## Installation

```bash
# PyTorch CUDA + HuggingFace Transformers / PEFT interoperability
pip install -e ".[hf]"

# Apple Silicon (M-series Metal / MLX backend)
pip install -e ".[mlx]"

# Quantization: W8 export, fetch and load (Python 3.11+); add -c docs/quant/constraints.txt to match the receipts
pip install -e ".[quant]"

# Deterministic unit, contract, and analytical gradient-parity suite
pytest tests/ -q
```

---

## Quickstarts

### 1. Eight-Line Python API + Zero-Dependency `PEFT` & `vLLM` Serving

```python
from myron import train_causal_lm

receipt, peft_dir = train_causal_lm(
    "unsloth/gemma-3-12b-it",        # works on CausalLMs (Qwen3, Llama) & VLMs (Gemma-3)
    out_dir="runs/gemma3_sft",
    mode="sft",                      # "sft" | "smpo" | "dpo" | "topk_kd"
    train_jsonl="data/train.jsonl",  # accepts `messages`, `prompt`/`response`, or `instruction`/`output`
    eval_jsonl="data/val.jsonl",     # `slice` column activates multi-slice ValDeltaGate
    eval_cot_stub=True,              # masks `<think>\n</think>\n` prefix on answer-only eval slices
    lora_r=16,
    lora_alpha=32.0,
    total_steps=120,
    payload_weight=3.0,              # upweight post-</think> answer tokens on target rows
    wise_ft_attn_alpha=0.98,
    wise_ft_mlp_alpha=0.95,
)
```

On CUDA, Myron first tries the widest micro-batch and turns activation checkpointing off for every layer whose activations fit in free memory. On a DGX Spark it leaves a fifth of the shared memory to the host. Pass `gradient_checkpointing=True` (`--grad-ckpt-fraction 1`) for the lowest memory use.

Load the exported `peft_dir` directly in `transformers` / `peft` or `vLLM` **without importing `myron`**:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("unsloth/gemma-3-12b-it", dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, "runs/gemma3_sft/peft_adapter")
```

```bash
vllm serve unsloth/gemma-3-12b-it --enable-lora --lora-modules specialist=runs/gemma3_sft/peft_adapter
```

### 2. Decoupled `27B → 12B` Top-128 White-Box Distillation (`0 GiB` Teacher VRAM + `torchrun` DDP)

```bash
# 1. Certify zero 12-gram semantic, 24-byte hex, or group_id overlap against held-out evals
myron audit-leak --train-jsonl data/train.jsonl --eval-jsonl evals/dev.jsonl evals/test.jsonl

# 2. Capture bit-packed Top-128 teacher shards once (1,006× smaller than fp16 262K logits), then unload teacher
myron capture-topk \
  --teacher unsloth/gemma-3-27b-it \
  --train-jsonl data/train.jsonl \
  --shard-dir runs/gemma3_27b_topk128 \
  --top-k 128 \
  --batch-size 2

# 3. Distill across 2 GPUs with length-matched rank sharding & selective per-region KL weights
torchrun --nproc_per_node=2 -m myron.cli train \
  --model unsloth/gemma-3-12b-it \
  --mode topk_kd \
  --shard-dir runs/gemma3_27b_topk128 \
  --eval-jsonl evals/dev.jsonl \
  --eval-cot-stub \
  --primary-metric dev_target \
  --out-dir runs/gemma3_12b_kd \
  --steps 96 \
  --batch-size 2 \
  --grad-accum 2 \
  --payload-weight 3.5 \
  --target-think-alpha 0.05 \
  --target-payload-alpha 0.25 \
  --replay-alpha 0.45

# 4. Uniform SWA soup + exact linear decoupled LoRA WiSE-FT
myron wise-ft \
  --adapters runs/gemma3_12b_kd/peft_adapter runs/gemma3_12b_rl/peft_adapter \
  --out-dir runs/gemma3_12b_wise_ft \
  --attn-alpha 0.94 \
  --mlp-alpha 0.88
```

### 3. Roofline-Governed Teacher Harvesting with Live `control.json`

```bash
myron harvest \
  --input-jsonl data/prompts.jsonl \
  --output-jsonl data/verified_traces.jsonl \
  --qwen-subscription \
  --model qwen4-max \
  --compaction-models qwen3.8-flash \
  --cot-max-words 200 \
  --thinking-budget 1100 \
  --concurrency 12 \
  --boxed-exact \
  --status-file runs/harvest_status.json \
  --control-file runs/harvest_control.json
```

`runs/harvest_control.json` steers the run. It is read again whenever it changes, so write the new version beside it and rename it into place. Every key is optional, and a setting stays in force until the file changes it:

```json
{
  "action": "run",
  "max_concurrency": 16,
  "thinking_budget_tokens": 2000,
  "hedge_after_s": 45,
  "max_stream_seconds": 600,
  "disabled_models": [],
  "rpm_limit": 120,
  "tpm_limit": 400000,
  "straggler_cutoff_s": 90
}
```

- `run` starts new items. A file without an action means `run`, so it ends a pause.
- `pause` starts no new item until the next `run`, and `drain` ends the harvest. Both let the items in flight finish.
- `stop` cuts the calls in flight and ends the harvest. A `stop` or `drain` left over from an earlier run is ignored.
- `cancel_stragglers` cuts, once, the items that have been in flight for longer than `straggler_cutoff_s`. Their calls are paid for, and the next run asks again. That includes an answer that does not come as a stream, which `stop` waits for.

With several teachers in `--model`, the ones in `disabled_models` get no new question. A compaction model goes on compacting. `max_concurrency` can rise to twice `--concurrency`. 0 switches off `thinking_budget_tokens`, `hedge_after_s`, `max_stream_seconds`, `rpm_limit` or `tpm_limit`. `control_events_applied` in the status file and the receipt lists what was applied, and every key, action or value that was ignored because the harvester does not know it.

Ctrl-C cuts the calls in flight too, and writes no output file. Every finished trace is in `data/verified_traces.cache.jsonl`, and the same command goes on from there.

### 4. Strict Data Governance, Thinking & Ephemeral Distillation Marking, and Google Drive Sealing

```bash
# 1. Inspect thinking formats (<|content_thinking|>, <think>, reasoning_content) & mark assets
myron data mark data/train_pool --id x86_train_pool --kind datasets --thinking-policy required --languages en,he
myron data mark evals/test_heldout --id x86_test_heldout --kind evals --held-out --languages en,he
myron data mark runs/topk128_shards --id teacher_topk128 --kind datasets --ephemeral-distill \
  --teacher-model thinkingmachines/Inkling-2-Small --source-dataset data/train_pool/train.jsonl

# 2. Verify SHA-256 MANIFEST.json / shard_manifest.json integrity, markers, and zero secrets
myron data verify data/train_pool
myron data verify runs/topk128_shards

# 3. Seal verified reusable dataset/eval to Google Drive (<remote>/<kind>/<id>/<version>/),
#    require one-way + bidirectional rclone verification, and leave a compressed local stub
myron data seal data/train_pool --remote drive:ml-library --purge-local --low-priority
myron data restore data/train_pool   # stages in sibling dir & verifies pinned MANIFEST SHA-256

# 4. Enforce local disk ceilings & purge consumed EPHEMERAL-DISTILL shards (protects NEVER-TRAIN)
myron data clean runs/ --ceiling-gib 120 --include-intermediate-ckpts --apply
```

`myron capture-topk` marks its shards as temporary. `myron data mark DIR --id ID --kind datasets` without `--ephemeral-distill` makes them permanent. `clean` and `train --clean-used-shards` act only on temporary assets and delete the files their manifest lists. With `--max-age-hours`, `clean` also deletes the `batch_NNNN` files of a capture that was cut short. Shards that were used before 30 December 2026 need that option.

Secret checks in `myron data mark|verify|seal` read every file of an asset, `.env` files, logs, scripts, archives, SQLite and Parquet included. A file that cannot be read fails the check and is reported as not scanned. Parquet needs `pyarrow` 26.0.1 or newer, which needs Python 3.11, and zstd files need the `zstd` command. When you have checked a file yourself, `myron data mark --accept-findings GLOB` records what the scan reports in it instead of stopping. `verify` and `seal` then accept those bytes. The built-in token and key patterns always run, and [`scrump`](https://github.com/avifenesh/scrump) checks the unpacked text as well when it is installed.

---

## Repository Guide

| Directory / Document | Contents |
| :--- | :--- |
| [`myron/`](myron/README.md) | Core engine package: `protocol.py` (`TaskRecipe`), Layer 0 `contracts/` (`leak_guard`, `pcm_overlap`, `secret_scan`, `data_governance`, `library_bridge`), `backends/torch_cuda/` & `backends/mlx_metal/`, `adapters/`, `weight_ops/`, `recipes/`, `hf.py`, `data.py`, `harvester.py`, `fleet/`, and `cli.py`. |
| [`benchmarks/`](benchmarks/README.md) | Multi-architecture CUDA benchmark scripts (`Blackwell SM120`, `Ampere SM80`, `Ada SM89`, `GB10`) and SHA-256-verified JSON hardware receipts. |
| [`experiments/qwen_machine_code/`](experiments/qwen_machine_code/README.md) | Cross-family raw `x86-64` System V machine-code specialization benchmark, `PROT_EXEC` `mmap` silicon harness, 200-game Tic-Tac-Toe referee, and 8-arm cross-family campaigns (`Qwen3-1.7B`, `Gemma-3 12B`, `Inkling-2-Mini`) against `TRL 1.20.0`. |
| [`web/`](web/README.md) | Self-contained interactive architecture and empirical data-visualization monograph (`python3 -m http.server 8765 -d web`). |
| [`tests/`](tests/) | Deterministic CPU/GPU unit, contract, data-governance, [`scrump`](https://github.com/avifenesh/scrump) secret-scan (+ SHA-256 preimage-witness controls), shingling & exact PCM16 audio integrity/overlap, VLM/MoE `PEFT` interop, 4-bit NF4 & 3D sparse-MoE QLoRA + checkpointed `packed_varlen`, atomic & strict-partial/packed-storage/`quant_state` restart, orthogonal-signature (+ DP batching & `varlen_attn`) & routed-likelihood/MTP/selected-logprob attribution, ASR distillation/transducer/beam-search/word-lattice/opportunity/token-evidence/beam-trace/pair-bounds, harvester control, and analytical gradient-parity test suite (`1,585+ passed`). |
| [`PLAN.md`](PLAN.md) | Ordered 11-slice continuous delivery plan and hard pass/kill verification gates. |
| [`JOURNAL.md`](JOURNAL.md) | Chronological engineering lab notebook documenting SOTA baselines, mathematical & kernel catches, and hardware receipts. |
