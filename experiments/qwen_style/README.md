# Train an 18-way text classifier with Myron

[Open in Colab](https://colab.research.google.com/github/avifenesh/myron/blob/main/experiments/qwen_style/colab.ipynb) and select an A100 GPU. Start with **Qwen3.8-27B** (`q38`) at 512 tokens. Choose `q4` for **Qwen4-35B-A3B**. Myron trains rank-16 PEFT adapters and a new FP32 classification head. It reads raw text, keeps case and punctuation, and averages the final nonpadding hidden states. No chat template or next-token loss is involved. The notebook [ran end to end on an A100](../../benchmarks/receipts/qwen_style/colab-notebook-a100/run.json) from a Myron-only install, with Colab's upload and download widgets stubbed.

[`myron.quant`](../../docs/quant/qwen-affine.md), formerly drinkme, quantizes the frozen backbone. Its `drinkme-affine-text-v1` packs use safetensors. The `a100` profile uses **8-bit codes where quantized and BF16 compute**. The `l4` profile uses 4-bit and 8-bit codes where needed. Both use ordinary PEFT LoRA on BF16 projections. EXL3, bitsandbytes NF4 and Unsloth loaders are not interchangeable with this format.

## What fits one A100 40 GB?

For throughput, start with Qwen3.8. These are **training tokens/s and peak PyTorch allocation in GiB** at microbatch 1, rank 16, with an 18-class head. Each cell is a median after two warmups. I ran the two models separately on the same A100-SXM4, quantizing from the original weights on that GPU.

| Model | 512 tokens | 1,024 tokens | 2,048 tokens | Timed steps per length |
| --- | ---: | ---: | ---: | ---: |
| [Qwen3.8-27B](../../benchmarks/receipts/qwen_style/q38-a100-local-encode.jsonl) | 422 / 34.55 | 810 / 35.04 | 919 / 36.03 | 5 |
| [Qwen4-35B-A3B](../../benchmarks/receipts/qwen_style/q4-a100-local-encode.jsonl) | 73 / 36.22 | 97 / 36.94 | 172 / 38.58 | 3 |

Qwen3.8 also reached 953 tokens/s at 4 × 512 (36.03 GiB). Both models had finite, nonzero gradients in every adapter and head tensor on step two. After saving, zeroing and reloading them, the logits matched exactly at 512 tokens. Qwen4 has very little headroom at 2,048. Its host table makes throughput sensitive to disk and page caching.

The full-model runs used PyTorch 2.15.0, CUDA 13.2 and Triton 3.9.0. The notebook uses PyTorch 2.14.1, CUDA 12.6 and Triton 3.8.0 for driver compatibility. On the physical A100 I checked its affine kernels, data handling and [gated DeltaNet backward](../../benchmarks/receipts/qwen_style/a100-gated-delta.json) against a recurrent FP32 reference. The notebook itself was not timed on Colab.

**L4 fallback:** use the original BF16 download with `--profile l4`, not a W8 pack. Start with Qwen3.8, one 512-token example and accumulation. On an [RTX 5090 Laptop](../../benchmarks/receipts/qwen_style/q38-l4-layout-rtx5090.jsonl) this layout peaked at 19.28, 19.77 and 20.76 GiB at the three lengths. [Qwen4 W4 on GB10](../../benchmarks/receipts/qwen_style/q4-l4-layout-gb10.jsonl) reached 20.35, 21.06 and 22.71 GiB. That last allocation alone exceeds 22.5 GiB. On a [physical L4](../../benchmarks/receipts/qwen_style/q38-l4-layout-l4.jsonl) (22.04 GiB, PyTorch 2.14.1+cu126), Qwen3.8 trained at all three lengths with the same peaks within 0.01 GiB, all 162 gradients finite and nonzero, and an exact adapter reload at 512. nvidia-smi peaked at 22,062 of 22,565 MiB, so about 0.5 GiB was left at 2,048 tokens. It ran 187, 205 and 223 training tokens/s, about 0.54× the RTX 5090 Laptop. Qwen4 trained on [one L4](../../benchmarks/receipts/qwen_style/q4-l4-layout-l4.jsonl) at 512 and 1,024 tokens, peaking at 20.31 and 21.02 GiB with 71 and 85 training tokens/s, and [ran out of memory at 2,048](../../benchmarks/receipts/qwen_style/q4-l4-layout-l4-2048.jsonl). It also needs about 51 GiB of host memory for the n-gram table, so a standard 36 GiB L4 machine is too small.

## Quick start

On a fresh Linux NVIDIA machine, start with one GPU, microbatch 1 and 512 tokens. Use PyTorch 2.15 with a compatible driver, or the CUDA 12.6 build of PyTorch 2.14.1 on older Colab images. Run the commands in the repository root.

```bash
git clone --depth 1 https://github.com/avifenesh/myron.git
cd myron
python -m pip install -e '.[quant]' 'peft==0.22.0'   # add -c docs/quant/constraints.txt for the receipt versions
export USE_HUB_KERNELS=NO
export PYTORCH_ALLOC_CONF=expandable_segments:True
```

Use one JSON object per line in `train.jsonl` and `valid.jsonl`. Label IDs start at zero. Give each class a fixed ID across both files. For a style task, put all extracts of a given document on one side of the split. The loader rejects identical tokenized prefixes across splits.

```json
{"text":"I meant to send the note yesterday. Then it rained.","label":0}
{"text":"Please confirm receipt by close of business.","label":17}
```

For the [Qwen3.8 W8 pack](https://huggingface.co/Avifenesh/Qwen3.8-27B-drinkme-W8-QLoRA), allow 35.79 GiB for the files. The [Qwen4 W8 pack](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-drinkme-W8-QLoRA) takes 74.35 GiB. The download command checks the pinned manifest and the loader checks the files before use.

```bash
python -m myron.quant.affine.fetch q38 ./q38-w8
myron train-style --model q38 --profile a100 --source ./q38-w8 \
  --train train.jsonl --validation valid.jsonl \
  --length 512 --micro 1 --accumulate 8 --out style-run
```

Choose `q4` and `./q4-w8` in both commands for the MoE. Without `--source`, training downloads the original pinned shards and quantizes one matrix at a time. Allow about 55 GiB of free disk for Qwen3.8 or 110 GiB for Qwen4, plus the Python environment and training data. With `--source /path/to/model` it reads either those original files or a prepared W8 pack. Keep the Qwen4 files on local SSD: each batch gathers rows from the original 38.15 GiB BF16 n-gram table. Only the rows used move to CUDA. The notebook's `auto` mode selects a complete public W8 pack when the manifest matches and otherwise uses the pinned original.

For runs longer than one epoch, add a warmup and cosine decay and pool several depths: `--epochs 4 --warmup <10% of steps> --min-lr-ratio 0.1 --pool-layers 16,32,48,64` (Qwen3.8 has 64 blocks; for Qwen4's 40 use, for example, `10,20,30,40`). On a [540/260-window Gutenberg dev panel](../../benchmarks/receipts/qwen_style/dev-panel-schedule-readout/run.json) this reached 67.7% accuracy and macro-F1 0.626, against 62.3% and 0.563 for four epochs at a constant learning rate and 55.8% and 0.499 for a character TF-IDF baseline. That was one seed on public text, about 3 points of standard error. The defaults stay as they were, so earlier receipts reproduce.

`--length` truncates on the right. Use the same value for prediction. Try 1,024 before 2,048. `--accumulate 8` combines eight microbatches per optimizer step; the final short step is weighted by its actual example count. `--last-layers 8` limits adapter placement and backpropagation to the top eight blocks. It changes the experiment. Compare validation macro-F1 before adopting it.

`style-run/adapter/` contains the final PEFT weights and config, `classifier.safetensors` and `style.json` (label order, model and hashes). `style-run/history.json` records final validation metrics and a confusion matrix. `log.jsonl` records step zero, updates and validation. The final export and `best/` can correspond to different epochs. The head starts randomly initialized. Keep it with the adapter and restore with the same base: Myron rejects a different pack digest, model or profile. For an original-shard run, reuse the same encoder, device class and software versions.

```bash
python -m myron.recipes.qwen_style.predict --source /path/to/model \
  --adapter style-run/adapter --text "The letter never arrived."
```

## Verify an actual fine-tune

For a small check, add `--verify-updates` to `train-style` with a packed source, a validation split and at least two optimizer steps. It reads the entire frozen model twice more, so leave it off for routine runs. To reproduce the 18-author check, first create `books/` with the script below, then run:

```bash
myron train-style --model q38 --profile a100 --source ./q38-w8 \
  --train books/train.jsonl --validation books/test.jsonl --length 512 \
  --micro 1 --accumulate 8 --rank 16 --epochs 1 --seed 42 \
  --lr 0.0001 --head-lr 0.0005 --verify-updates --out audit-q38
python -m myron.recipes.qwen_style.verify --source ./q38-w8 \
  --run audit-q38 --validation books/test.jsonl
```

The first command checks the learning rates, both LoRA factors and the head, and compares frozen weight hashes before and after training. It checks gradients on step two because PEFT initializes the B factor to zero. `probe_ce_before` and `probe_ce_after` measure loss on the first training example of each class. `probe_ce_adapter_off` keeps the trained head and disables LoRA on those same examples. Use the separate validation metrics to judge generalization.

The second command starts fresh, restores the saved adapter and head, and checks the label order, validation file, confusion matrix and SHA-256 of every validation logit. Use the same hardware, software and batch shape for this exact comparison. Replace `q38` with `q4` throughout to check the other model. Both checks passed from the public packs: [Qwen3.8 on an A100](../../benchmarks/receipts/qwen_style/q38-a100-public/run.json), and Qwen4 on [an A100](../../benchmarks/receipts/qwen_style/q4-a100-public/run.json) and [a GB10](../../benchmarks/receipts/qwen_style/q4-gb10-public/run.json). With `--verify-updates`, allow about 20 minutes for Qwen4 on an A100 when the pack sits on network storage. The [last run](../../benchmarks/receipts/qwen_style/q4-a100-host-digest-v2/run.json) took 15 minutes, mostly loading the pack and compiling kernels. `MYRON_HASH_WORKERS` sets the hashing threads (default: up to 8). `MYRON_HOST_DIGEST=v1` records the host table with the digest used before 17 December 2026.

## What is trainable?

PEFT targets `self_attn.q_proj`, `self_attn.v_proj` and `linear_attn.out_proj` in the selected layers. That covers the attention and gated DeltaNet blocks. The experts, router, embedding tables and all original weights stay frozen. The 18-way linear head is separate from PEFT; its file is essential. The loader omits the generative vocabulary projection, vision tower and multi-token predictor.

| Profile | Qwen3.8-27B | Qwen4-35B-A3B |
| --- | --- | --- |
| `a100` | W8 groups of 16 in dense MLPs; attention and DeltaNet BF16 | W8 groups of 64 in all 10,240 routed experts; other projections BF16 |
| `l4` | W4 groups of 64 in MLPs, W8 groups of 64 in selected attention and DeltaNet projections | W4 groups of 128 in the routed experts; other projections BF16 |

Each group has an FP16 scale and offset. The encoder tests min/max and two fitted grids after storage rounding. W8 means eight code bits per weight, plus the group coefficients. In Qwen4 both expert banks are 3-D parameters, so a linear-only replacement would leave 60 GiB of BF16 expert weights. The grouped Triton kernels unpack tiles for the forward product and the transposed input gradient. The routing scores participate in autograd. Qwen3.8 decodes one matrix for each dense product, then discards it. The model uses Transformers 5.27.1, PEFT 0.22.0, FLA, SDPA and non-reentrant activation checkpointing. Use the provided training loop; moving the entire model with `.to()` or enabling an inference device map is unnecessary.

## Reproduce the checks

```bash
python -m pip install pytest pyarrow
python -m pytest -q tests/test_qwen_style_data.py tests/quant/test_affine_cuda.py
python -m pytest -qs tests/test_qwen_style_sm80.py
python experiments/qwen_style/books.py books
python benchmarks/bench_qwen_style.py q38 a100 /path/to/q38 books/train.jsonl timing
python benchmarks/bench_qwen_fidelity.py q38 /path/to/q38-bf16 books fidelity \
  --pack /path/to/q38-packed --micro 6 --profiles a100 l4 a100-minmax
```

The benchmark does real optimizer steps and checks nonzero finite gradients on the second step, including both low-rank factors. It resets the trainable parameters and checks the restored head and adapter reproduce the original logits exactly. Timing includes the forward pass, loss, backward, clipping and AdamW update, excluding tokenization, input transfer, loading, compilation warmups and save/reload.

The fidelity check needs the **original** BF16 files. It streams a single decoder block at a time and uses independent live routing for each precision. The [fixed Gutenberg panel](books.py) uses two works per author, 72 training windows and 36 test windows. A nearest-centroid check fits one centroid per author to frozen features from the first work and predicts labels on the second. Vocabulary metrics reattach the original output projection only for evaluation: top-1 agreement, top-k intersection divided by k and full-vocabulary KL(BF16‖packed) in nats. They measure agreement before fine-tuning. Neither this small panel nor its author labels establish accuracy on another style task. Some works differ in topic, genre or translation.

At 18,432 held-out positions on an RTX 5090 Laptop, [Qwen3.8 W8](../../benchmarks/receipts/qwen_style/q38-a100.json) scored 99.18% top-1 agreement, 98.98% top-5 overlap, 99.08% top-128 overlap and 0.00024133 KL. Mean-pooled feature cosine was 0.999992. The [L4 layout](../../benchmarks/receipts/qwen_style/q38-l4.json) scored 92.98% top-1 and 0.015672 KL. W8 had lower KL on all 36 windows. BF16 and both quantizations made the same 36 mean-centroid predictions, 20 correct. A [min/max-only W8 control](../../benchmarks/receipts/qwen_style/q38-a100-minmax.json) had slightly lower KL and higher top-5 overlap but lower top-1; neither W8 method won across all metrics.

On the same excerpts, [Qwen4 W8](../../benchmarks/receipts/qwen_style/q4-a100.json) scored 92.12% top-1 agreement, 91.54% top-5 overlap, 91.77% top-128 overlap and 0.02566 KL. Mean-pooled cosine was 0.999704. Its mean-centroid predictions matched BF16 on all 36 windows, 21 correct. The [W4 layout](../../benchmarks/receipts/qwen_style/q4-l4.json) scored 86.21% top-1 and 0.08291 KL. The [min/max W8 control](../../benchmarks/receipts/qwen_style/q4-a100-minmax.json) had higher top-1 agreement (92.40%) but slightly worse KL and top-k overlap. The main W8 advantage here is over W4.

To persist a quantization from original files, run `python -m myron.quant.affine.checkpoint q38 a100 /path/to/q38-bf16 /path/to/new-pack`. This writes a second copy of the retained tensors and checks every decoder layer after loading it back. Use that exact pack for later runs. The same source packed independently on different GPU generations produced different bytes.
