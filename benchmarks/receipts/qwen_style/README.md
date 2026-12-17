# Qwen classifier measurements

[Open in Colab](https://colab.research.google.com/github/avifenesh/myron/blob/main/experiments/qwen_style/colab.ipynb) · [Run the training recipe](../../../experiments/qwen_style/README.md) · [How drinkme stores the weights](https://github.com/avifenesh/drinkme/blob/main/docs/qwen-affine.md)

For one A100 40 GB, start with **Qwen3.8-27B**, 512 tokens, microbatch 1 and rank 16. I trained an 18-class head and LoRA adapters on both models. At 1,024 tokens Qwen3.8 processed 810 training tokens/s and Qwen4 processed 97. Qwen4 also needs 74.35 GiB of local storage, including the 38.15 GiB n-gram table.

| Download the frozen backbone | A100 training log | Peak GiB at 512 / 1,024 / 2,048 | Gradients on step two | Adapter + head reload at 512 |
| --- | --- | ---: | ---: | --- |
| [Qwen3.8-27B W8](https://huggingface.co/Avifenesh/Qwen3.8-27B-drinkme-W8-QLoRA/tree/8f85c81a6b95ae6b51a0ebd925200047b3506e0a) | [28 steps](q38-a100-local-encode.jsonl) | 34.55 / 35.04 / 36.03 | 162/162 | Identical logits |
| [Qwen4-35B-A3B W8](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-drinkme-W8-QLoRA/tree/b418ccb8526aa3d6c6f03d39b5c1555c110275ea) | [15 steps](q4-a100-local-encode.jsonl) | 36.22 / 36.94 / 38.58 | 102/102 | Identical logits |

The training logs cover local encoding, BF16 compute and FP32 adapters. Rates are medians of five timed steps for Qwen3.8 and three for Qwen4, after two warmups per shape. Peak memory is PyTorch allocation. The gradient counts include both LoRA factors and the head, with every gradient finite and nonzero.

## Do the public downloads train?

I ran the same 18-author check from each published pack: 72 training excerpts of 512 tokens, microbatch 1, accumulation 8, rank 16 and nine optimizer steps. A second process then restored the adapter and head and recomputed every validation logit.

| Pack | Hardware | Gradients on step two | Frozen weights after training | Probe CE before → after | Fresh-process replay | Peak GiB |
| --- | --- | ---: | --- | ---: | --- | ---: |
| [Qwen3.8 W8](q38-a100-public/run.json) | A100 40 GB | 162/162 | Unchanged | 3.051 → 1.467 | Identical logits | 34.31 |
| [Qwen4 W8](q4-gb10-public/run.json) | GB10 (DGX Spark) | 102/102 | Unchanged | 3.021 → 1.810 | Identical logits | 36.28 |
| [Qwen4 W8](q4-a100-public/run.json) | A100 40 GB | 102/102 | Unchanged | 3.027 → 1.814 | Identical logits | 36.24 |

Qwen4 passed on both machines, and both runs left the same frozen bytes: `frozen_identity` and the 41.98 GB host-table hash match exactly. On the GB10, with the layers on local NVMe, the whole check took 6 min 42 s. On the A100 it took 22 min 30 s, because the layers sat on the box's network filesystem and every frozen byte is hashed before and after training. The training process spent about 5 min reading 80 GB, about 6 min hashing before the first step and about 4 min hashing and exporting after it. The nine optimizer steps took 174 s. An earlier A100 job from the same pack had 19 min 52 s left and stopped before it wrote a result. The [A100 timeline](q4-a100-public/sampler.log) has 10 s samples of memory, GPU use and bytes read.

Those 6 minutes before the first step were three serial passes of about 2 minutes each: the 18-example probe compiled its Triton kernels cold, then the frozen weights and the host table were each hashed on one thread. Each frozen tensor has its own digest, so Myron now hashes them on 8 threads and gets the same identity. The table stays one SHA-256 stream, so its value doesn't change, but it now runs beside the probe and the frozen digests. On the same A100 and pack, [the frozen digests took 19.9 s instead of 121.9 s](q4-a100-parallel-hash/hash_bench.json), and the [whole check took 16 min 5 s instead of 22 min 30 s](q4-a100-parallel-hash/run.json). Both runs recorded the same frozen and table hashes and 15/36 validation. Their per-step losses differ in the third decimal, probably because cold Triton autotuning picked different kernels. The replay inside each run was exact. A second change replaced the table digest with a [v2 digest](q4-a100-host-digest-v2/host_digest_bench.json): SHA-256 over 64 MiB chunks in parallel, then over the chunk digests. It took 15.5 s instead of 125.3 s, and its value is recorded as `host_and_buffers_sha256_v2` so it is never compared with the old field by mistake. `MYRON_HOST_DIGEST=v1` reproduces the old value. With both changes the [whole check took 14 min 49 s](q4-a100-host-digest-v2/run.json). About 2 of those minutes are the probe pass compiling Triton kernels before the first step.

Probe CE uses 18 training examples, one per class. It shows that the optimizer moved the adapters and the head. It does not show that the classifier generalizes. After one epoch, validation accuracy was 11/36 for Qwen3.8 and 15/36 for Qwen4 on both machines. The panel is too small to rank the two models.

## How closely did each download match BF16?

I compared the stored layers with each original model on 36 held-out Gutenberg excerpts, 512 tokens each. Top-1 measures agreement on the next token. Top-k measures the fraction of shared tokens in the two sets. Lower KL is better. These numbers measure quantization error before fine-tuning, not 18-class accuracy.

| Stored weights | Top-1 | Top-5 | Top-10 | Top-128 | KL (nats) | Mean-pooled cosine |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Qwen3.8](q38-a100.json) | 99.18% | 98.98% | 98.97% | 99.08% | 0.00024133 | 0.999992 |
| [Qwen4](q4-a100.json) | 92.12% | 91.54% | 91.63% | 91.77% | 0.02566050 | 0.999704 |

Both W8 packs reduced KL on all 36 excerpts versus their lower-memory controls. The fitted W8 grid did not beat min/max W8 on every metric. The comparison ran on an RTX 5090 Laptop. Neither fallback profile has been tested on a physical L4.

## Reading the raw files

The two `*-a100-local-encode.jsonl` logs record real rank-16 training steps, including the two warmups at each shape. They used original shards on the same 40 GB A100. Qwen3.8 ran before the trainer moved into Myron. Qwen4 ran through the Myron benchmark with a BF16 expert input cast and an explicit FLA backward tile. The model weights stay frozen. `exact_reload` refers to resetting and reloading the adapter and head at the first shape.

The Qwen3.8 log includes all 64 layer digests. `q4-a100-fingerprint.jsonl` comes from an earlier load of the same pinned source and encoder, before the Qwen4 forward fix. That attempt stopped on a dtype mismatch. The next backward attempt failed during FLA autotuning. The successful Qwen4 run has its own log. `a100-postsplit-replay.json` checks that the final split reproduces the first layer of each model. `a100-gated-delta.json` checks the Qwen4 tile against FP32 recurrence on two PyTorch versions.

`q38-a100.json` scores the stored A100 layer files. `q38-l4.json` and `q38-a100-minmax.json` score locally encoded controls on identical input IDs. These comparisons use an RTX 5090 Laptop. They do not time an L4. `q38-pack-cpu.json` checks frozen checkpoint loading and trainable-only state size. `q38-l4-cli-*` uses three training and two validation examples to check engineering behavior, including a short accumulation group and a fresh process. Its scores are not accuracy estimates.

`q4-a100.json`, `q4-l4.json` and `q4-a100-minmax.json` use the same protocol and RTX 5090 Laptop with the Qwen4 tokenizer. The W8 manifest binds all 40 stored layers to the A100 fingerprints. `q4-pack-cpu.json` checks layer hashes, host table gathers and adapter restore. Myron's internal partial checkpoint includes 280 bytes of persistent n-gram metadata, not the table. `q4-l4-layout-gb10.jsonl` is a separate W4 training run on a GB10. Its 2,048-token peak exceeds 22.5 GiB. `q38-l4-layout-l4.jsonl` repeats the RTX 5090 Laptop layout run on a physical L4: peaks of 19.28, 19.77 and 20.75 GiB at 512, 1,024 and 2,048 tokens, 187, 205 and 223 training tokens/s, and 22,062 of 22,565 MiB in use at the highest point of `q38-l4-layout-l4-sampler.log`. `q4-l4-layout-l4.jsonl` and `q4-l4-layout-l4-2048.jsonl` do the same for Qwen4 on one GPU of a two-L4 machine, which has the host memory for the 41.98 GB table: 20.31 and 21.02 GiB at 512 and 1,024 tokens, then out of memory at 2,048 with 21.75 GiB allocated.

`q38-a100-public/`, `q4-a100-public/`, `q4-a100-parallel-hash/`, `q4-a100-host-digest-v2/` and `q4-gb10-public/` hold the checks above. `run.json` records the pack revision, GPU, driver, CUDA, PyTorch and package versions, the workload and wall time. `history.json` has the validation metrics, the confusion matrix and the update audit. `log.jsonl` lists every step, `replay.json` is the fresh-process result and `style.json` carries the adapter hashes. `q4-a100-public/`, `q4-a100-parallel-hash/` and `q4-a100-host-digest-v2/` also have `phases.txt` and `sampler.log` for the timing breakdown, and `q4-a100-parallel-hash/hash_bench.json` times each digest on one loaded model. `SHA256SUMS` covers the other files in each directory.

`panel-audit.json` links the original timing panel to the [reproduction script](../../../experiments/qwen_style/books.py). A passage repeated across two Russell volumes beyond token 2,048 in one training excerpt. I trimmed that unused suffix. All 108 inputs match at every measured length for both tokenizers, and the revised raw files pass the 12-word overlap audit. The second works are for evaluation only.
