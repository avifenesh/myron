# myron

**myron** is a standalone dual-backend (`PyTorch CUDA` + `Apple MLX`) post-training and distillation engine for language, multimodal, speech, and speculative-drafting models.

It eliminates the four systemic failure modes of monolithic `AutoModelForCausalLM` trainer loops:
1. **Giant-vocabulary logit OOMs (`152K–256K` tokens):** Separates `(backbone_fn, lm_head_weight)` automatically on any HuggingFace CausalLM and streams cross-entropy, Top-$K$ tail-mass KL distillation, SMPO/DPO, and GSPO/RL through `chunk_size`-tiled vocabulary kernels without materializing `[B, T, V]` logits.
2. **Co-resident white-box teacher VRAM tax:** Captures bit-packed `uint32` Top-$K$ teacher shards once (`~580×–985×` smaller than `fp16` logits), unloads the teacher completely (`0 GiB` teacher VRAM during student training), and supports region-selective `token_alpha_kl` across `<think>`, answer payload, and replay slices.
3. **Catastrophic forgetting & checkpoint promotion regressions:** Enforces pre-flight 12-gram shingle/exact/group `LeakageGuard` checks, multi-slice `ValDeltaGate` promotion with CPU EMA shadow evaluation, Base-Student On-Policy Replay, and exact linear decoupled `lora_wise_ft` (`B_scaled = alpha_g * B`).
4. **Trainer lock-in at serve time:** Exports and imports canonical HuggingFace `PEFT` directories (`adapter_config.json` + `adapter_model.safetensors`) loadable directly by `peft.PeftModel.from_pretrained()`, `transformers`, `vLLM`, and `SGLang` with zero `myron` runtime dependency.

---

## Measured Benchmarks (`Qwen/Qwen3-1.7B` vs HuggingFace `TRL 1.20.0`)

Measured on `NVIDIA RTX PRO 6000 Blackwell` (`94.97 GiB`, `CUDA 13.2`, `PyTorch 2.15.0+cu132`, identical `17,432,576` trainable `all-linear` LoRA `r=16, alpha=32` parameters, `V = 151,936`, `seq_len = 2,048`):

| Workload | `TRL 1.20.0` | `myron` | Delta |
| :--- | :---: | :---: | :---: |
| **LoRA SFT (`120` steps)** | `5.062 GiB` · `5,375 tok/s` · `66.8 s` | **`4.745 GiB` · `10,975 tok/s` · `32.7 s`** | **`2.04×` faster, `-317 MiB` VRAM** |
| **White-Box KD (`Qwen3-4B -> 1.7B`, `120` steps)** | `13.282 GiB` · `278 tok/s` · `1,292.7 s` (`GKD`/`DistillationTrainer`) | **`4.745 GiB` · `3,626 tok/s` · `99.1 s` train (`+6.7 s` shard capture)** | **`12.2×` end-to-end faster, `2.80×` lower VRAM** |
| **`V = 248,320` Shortlist Top-128 + Tail-KL (`[2, 2048]`)** | `16.297 GiB` (dense `[B, T, V]` CE+KL) | **`0.556 GiB` (`shortlist_topk_kl_ce`)** | **`96.59%` (`29.3×`) VRAM reduction** |
| **Frontier Teacher Harvesting (`24` x86-64 tasks, silicon-verified)** | `169.08 s` · `8.52 items/min` · `3.67×` token waste | **`38.36 s` · `37.54 items/min` · `1.04×` waste (`62.4%` Roofline)** | **`4.41×` faster, live `control.json` steering** |

### When to use `myron` vs `TRL` / `Unsloth`
- Use **`TRL` / `Unsloth`** if you need legacy DeepSpeed ZeRO-3 full-parameter 70B YAML recipes or built-in reward-model PPO trainers out of the box.
- Use **`myron`** when you want **fast 1-GPU or multi-GPU LoRA/RsLoRA/DoRA post-training**, **`0 GiB`-teacher white-box Top-$K$ distillation** on `128K–256K`-vocab models, **anti-forgetting multi-slice `ValDeltaGate` + `lora_wise_ft`**, **verifier-gated teacher harvesting**, **Apple Silicon `MLX` local execution**, or **non-CausalLM `TaskRecipe` training** (CTC/RNNT speech, multimodal sidecars, EAGLE drafters).

---

## Installation

```bash
# Linux / CUDA + HuggingFace Transformers & PEFT interoperability
pip install -e ".[hf]"

# Apple Silicon (M-series Metal / MLX backend)
pip install -e ".[mlx]"

# Run deterministic unit & gradient-parity test suite
pytest tests/ -q
```

---

## Quickstart 1: 8-Line Python Training + Zero-Dependency `PEFT` Serving

```python
from myron import train_causal_lm

receipt, peft_dir = train_causal_lm(
    "Qwen/Qwen3-1.7B",
    out_dir="runs/qwen3_sft",
    mode="sft",                      # "sft" | "smpo" | "dpo" | "topk_kd"
    train_jsonl="data/train.jsonl",  # accepts `messages`, `prompt`/`response`, or `instruction`/`output`
    eval_jsonl="data/val.jsonl",     # optional `slice` field activates multi-slice ValDeltaGate
    lora_r=16,
    lora_alpha=32.0,
    total_steps=120,
    payload_weight=3.0,              # upweight post-</think> answer tokens on non-replay rows
    wise_ft_attn_alpha=0.94,         # optional decoupled linear LoRA WiSE-FT
    wise_ft_mlp_alpha=0.88,
)
```

Load the exported `peft_dir` anywhere **without importing `myron`**:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B", torch_dtype="auto", device_map="auto")
model = PeftModel.from_pretrained(base, "runs/qwen3_sft/peft_adapter")
```

Or serve directly in `vLLM` / `SGLang`:

```bash
vllm serve Qwen/Qwen3-1.7B --enable-lora --lora-modules my-adapter=runs/qwen3_sft/peft_adapter
```

---

## Quickstart 2: Offline Top-128 White-Box Distillation CLI (`0 GiB` Teacher VRAM)

```bash
# 1. Certify zero 12-gram shingle, exact-text, or group overlap against held-out evals
myron audit-leak --train-jsonl data/train.jsonl --eval-jsonl data/dev_eval.jsonl data/test_eval.jsonl

# 2. Capture bit-packed Top-128 teacher shards once (~580x-985x smaller than fp16 logits), then unload teacher
myron capture-topk \
  --teacher Qwen/Qwen3-4B \
  --train-jsonl data/train.jsonl \
  --shard-dir runs/topk128_shards \
  --top-k 128 \
  --batch-size 4

# 3. Distill into student with selective KL weights across <think>, post-</think> payload, and replay rows
myron train \
  --model Qwen/Qwen3-1.7B \
  --mode topk_kd \
  --shard-dir runs/topk128_shards \
  --eval-jsonl data/dev_eval.jsonl \
  --out-dir runs/qwen3_kd \
  --steps 120 \
  --payload-weight 4.5 \
  --target-think-alpha 0.05 \
  --target-payload-alpha 0.25 \
  --replay-alpha 0.45

# 4. Optional SWA checkpoint soup + exact linear decoupled LoRA WiSE-FT
myron wise-ft \
  --adapters runs/qwen3_kd/peft_adapter \
  --out-dir runs/qwen3_kd/peft_wise_ft \
  --attn-alpha 0.94 \
  --mlp-alpha 0.88
```

---

## Quickstart 3: Multi-GPU Zero-Straggler DDP (`torchrun`)

`CudaEngineRunner` auto-detects `torchrun` (`WORLD_SIZE`, `RANK`, `LOCAL_RANK`), shards length-matched batch super-groups across ranks (`LengthMatchedGroupSampler`), and synchronizes trainable LoRA/DoRA/Sidecar gradients via a single coalesced `fp32` `all_reduce` per optimizer step — with zero `.module.` key drift and full support for multi-forward recipes (`SMPO`/`DPO`/`GSPO`):

```bash
torchrun --nproc_per_node=2 -m myron.cli train \
  --model Qwen/Qwen3-1.7B \
  --mode topk_kd \
  --shard-dir runs/topk128_shards \
  --eval-jsonl data/dev_eval.jsonl \
  --out-dir runs/qwen3_kd_ddp2 \
  --steps 120 \
  --batch-size 2 \
  --grad-accum 1
```

---

## Quickstart 4: Verifier-Gated Teacher Harvesting with Live `control.json`

```bash
myron harvest \
  --input-jsonl data/prompts.jsonl \
  --output-jsonl data/verified_traces.jsonl \
  --qwen-subscription \
  --model qwen4-max \
  --compaction-models qwen3.5-flash,qwen3.5-plus \
  --thinking-budget 900 \
  --concurrency 8 \
  --boxed-exact \
  --status-file runs/harvest_status.json \
  --control-file runs/harvest_control.json
```

Mutate `runs/harvest_control.json` atomically while the harvest is running (`max_concurrency`, `thinking_budget_tokens`, `pause`, `skip_task_ids`, `abort`) without restarting or losing cached completions.

---

## Quickstart 5: Custom Non-CausalLM `TaskRecipe` (5-Hook Protocol)

Every workload implements `myron.protocol.TaskRecipe` (`build_state`, `parity_gate`, `build_data`, `forward_and_loss`, `evaluate_slice`) without inheriting from HuggingFace `PreTrainedModel`:
- `myron.recipes.sft_pref.SftPreferenceRecipe` — chunked CausalLM SFT + reference-free SMPO / `disable_adapters()` zero-VRAM DPO
- `myron.recipes.distill_offline.OfflineTopKDistillRecipe` — bit-packed Top-$K$ + tail-mass KL distillation
- `myron.recipes.distill_onpolicy.OnPolicySelfDistillRecipe` — GKD + Context-to-Weights OPSDC + privilege-annealed teacher hints
- `myron.recipes.rl_online.OnlineGrpoRecipe` — token/sequence GSPO + OPD dense token hints + replay anchor
- `myron.recipes.speech_seq.SpeechSeqRecipe` — `fp32` CTC + `INT32`-safe tiled CUDA RNN-Transducer (`rnnt_loss`)
- `myron.recipes.drafter_eagle.EagleDrafterRecipe` — frozen-trunk EAGLE-3 hidden-feature regression + shortlist Top-$K$ KL

---

## Repository Layout

```text
myron/
  protocol.py                 # 5-hook TaskRecipe, EngineRunner, RunConfig, StageReceipt
  hf.py                       # Zero-glue HF CausalLM trunk/head splitter + bidirectional PEFT & WiSE-FT I/O
  data.py                     # Chat JSONL tokenization, ValDelta slice builders, Top-K shard capture, replay
  cli.py                      # `myron` CLI & 1-call `train_causal_lm` / `run_leak_audit`
  harvester/                  # Roofline token-bucket governor, Qwen OAuth provider, live control.json harvester
  contracts/                  # LeakageGuard (12-gram), ParityGate, ValDeltaGate, bit-packed safetensors shards
  adapters/                   # fp32-master LoRA / RsLoRA / DoRA, DeltaSidecar, lora_wise_ft, checkpoint soup
  recipes/                    # SFT/SMPO/DPO, Offline Top-K KD, On-Policy GKD/OPSDC, GSPO/OPD, CTC/RNNT, EAGLE-3
  backends/
    torch_cuda/               # CudaEngineRunner, DistContext (torchrun DDP), Cut-CE & Top-K KL kernels, samplers
    mlx_metal/                # MlxEngineRunner, Metal chunked-CE & shortlist Top-K KL, oMLX hot-swap sync
```
