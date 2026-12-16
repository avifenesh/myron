# Train an 18-way text classifier on one GPU

Use this recipe for **Qwen3.8-27B** or **Qwen4-35B-A3B**. It trains a rank-16 PEFT adapter and a new FP32 classification head. Only the adapter and head change. It reads raw text, keeps case and punctuation, and averages the final nonpadding hidden states. No chat template or next-token loss is involved.

The training format is `drinkme-affine-text-v1` in safetensors. The `a100` profile uses **8-bit weights where quantized and BF16 compute**. The `l4` profile uses 4-bit and 8-bit weights where needed. Both use ordinary PEFT LoRA on BF16 projections. These are different from the [EXL3 inference checkpoints](../../README.md#download-a-checkpoint). Loading an EXL3 file or passing a bitsandbytes configuration to `AutoModel` does not enable this training path.

## Quick start

On a fresh Linux NVIDIA machine, start with one GPU, microbatch 1 and 512 tokens. Use PyTorch 2.15 with a compatible driver, or the CUDA 12.6 build of PyTorch 2.14.1 on older Colab images. Run the commands in the repository root.

```bash
git clone --depth 1 https://github.com/avifenesh/drinkme.git
cd drinkme
python -m pip install -e '.[training]'
export USE_HUB_KERNELS=NO
```

Use one JSON object per line in `train.jsonl` and `valid.jsonl`. Label IDs start at zero. Give each class a fixed ID across both files. For a style task, put all extracts of a given document on one side of the split. The loader rejects identical tokenized prefixes across splits.

```json
{"text":"I meant to send the note yesterday. Then it rained.","label":0}
{"text":"Please confirm receipt by close of business.","label":17}
```

```bash
python recipes/qwen-style/train.py --model q38 --profile a100 \
  --train train.jsonl --validation valid.jsonl \
  --length 512 --micro 1 --accumulate 8 --out style-run
```

Choose `--model q4` for the MoE. Without `--source`, training downloads the original pinned shards and quantizes one matrix at a time. Allow about 55 GiB of free disk for Qwen3.8 or 110 GiB for Qwen4, plus the Python environment and training data. With `--source /path/to/model` it reads either those original files or a prepared drinkme pack. Keep the Qwen4 files on local SSD: each batch gathers rows from the original 38.15 GiB BF16 n-gram table. Only the rows used move to CUDA.

`--length` truncates on the right. Use the same value for prediction. Try 1,024 before 2,048. `--accumulate 8` combines eight microbatches per optimizer step; the final short step is weighted by its actual example count. `--last-layers 8` limits adapter placement and backpropagation to the top eight blocks. It changes the experiment. Compare validation macro-F1 before adopting it.

`style-run/` contains the PEFT weights and config, `classifier.safetensors`, `style.json` (label order, model and hashes) and `history.json` (loss-independent validation measures and confusion matrices). Keep them together. The head starts randomly initialized. A trained adapter from a different quantization profile is rejected.

```bash
python recipes/qwen-style/predict.py --source /path/to/model \
  --adapter style-run --text "The letter never arrived."
```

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
python -m pytest -q tests/test_training_cuda.py
python recipes/qwen-style/books.py books
python recipes/qwen-style/bench.py q38 a100 /path/to/q38 books/train.jsonl timing
python recipes/qwen-style/fidelity.py q38 /path/to/q38-bf16 books fidelity --micro 6
```

The benchmark does real optimizer steps and checks nonzero finite gradients on the second step, including both low-rank factors. It resets the trainable parameters and checks the restored head and adapter reproduce the original logits exactly. Timing includes the forward pass, loss, backward, clipping and AdamW update, excluding tokenization, input transfer, loading, compilation warmups and save/reload.

The fidelity check needs the **original** BF16 files. It streams a single decoder block at a time and uses independent live routing for each precision. The [fixed Gutenberg panel](books.py) uses two works per author, 72 training windows and 36 test windows. A nearest-centroid check fits one centroid per author to frozen features from the first work and predicts labels on the second. Vocabulary metrics reattach the original output projection only for evaluation: top-1 agreement, top-k intersection divided by k and full-vocabulary KL(BF16‖packed) in nats. They measure agreement before fine-tuning. Neither this small panel nor its author labels establish accuracy on another style task. Some works differ in topic, genre or translation.

To persist a quantization from original files, run `python -m drinkme.training.checkpoint q38 a100 /path/to/q38-bf16 /path/to/new-pack`. This writes a second copy of the retained tensors and checks every decoder layer after loading it back.
