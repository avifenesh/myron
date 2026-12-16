# drinkme

`drinkme` plans how to quantize a mixture-of-experts model for a fixed memory budget. Give it a model and a hardware profile. It estimates what fits after reserving space for the cache, then picks a precision for each expert or layer.

## Train a Qwen text classifier

For [Qwen3.8-27B or Qwen4-35B-A3B classification](recipes/qwen-style/README.md), use the training recipe. It keeps the quantized base frozen and backpropagates through it to rank-16 PEFT adapters and an 18-class head. The training packs use group-affine safetensors. The EXL3 downloads below are for inference.

## Run DeepSeek V4.1 Flash 1214 on two DGX Sparks

For [the 2.8 bpw checkpoint](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw), use the [two-Spark launcher](recipes/deepseek-1214-spark/README.md#quick-start). It installs the rank-block loader in a pinned vLLM container on each Spark. You can skip the planner.

Run this once from a machine with Git, Python 3.10+, `rsync` and SSH access to both 128 GB Sparks. Replace `spark-a` and `spark-b` with your SSH names. Both Sparks need NVIDIA Docker, `rsync` and a working RoCE link.

```bash
git clone --depth 1 https://github.com/avifenesh/drinkme.git drinkme-1214
cd drinkme-1214/recipes/deepseek-1214-spark
python3 pair.py launch --head spark-a --worker spark-b
```

`launch` looks for the weights in `~/models/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw` or `~/models/deepseek-1214-exl3` on each Spark. Add `--model /absolute/path/on/both/sparks` for another directory. Add `--download` to fetch missing files with `hf` on both Sparks (407 GB each from scratch).

After `Ready`, ask a question from the same terminal:

```bash
python3 pair.py ask --head spark-a --prompt "Why is the sky blue? Answer in one sentence."
```

Stop both ranks with `python3 pair.py down --head spark-a --worker spark-b`. The [full recipe](recipes/deepseek-1214-spark/README.md#choose-text-or-vision) covers vision, the OpenAI-compatible API and troubleshooting.

## Try the planner

I built the planner because two checkpoints can use the same amount of memory and give different answers. Moving bits between layers in my 24 GB Qwen4 build cut mean KL divergence from 0.03864 to 0.03504. Both versions allocated 19.35 GiB with a 16K cache.

Python 3.10 or newer is enough. This example runs on CPU without downloading weights.

```bash
git clone https://github.com/avifenesh/drinkme.git
cd drinkme
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
drinkme doors
drinkme solve --model qwen4-35b-a3b --door rtx5090-32g -o plan.json
```

A **door** is a [hardware profile](src/drinkme/doors.py). The example budgets 28 GiB for the model and cache on a 32 GB card. To compare it with a single DGX Spark, change `--door` to `1x-spark-128g`.

Open `plan.json` and look at `ledger` for the memory breakdown and `layers` for the allocation. The planner uses estimates and synthetic routing statistics by default. It writes a plan, not model weights. The released checkpoints below used additional calibration and testing.

To spend at most 20 GiB per rank and choose the lowest estimated distortion that fits, add `--max-resident-gib 20 --objective quality`. Use `--objective speed` to favor estimated decode throughput. The default is `balanced`. You can also [limit host memory, stored bits and decode traffic](docs/execution.md#set-your-own-limits). `ledger.budget_remaining_gib_per_rank` shows how much you can still spend after reservations.

To keep every routed gate and up matrix at K3.5 or higher, add `--min-gate-up-k 3.5`. Set down separately with `--min-down-k 4`. Together those [minimums require at least 3⅔ code bpw](docs/layer-frontier.md#matrix-minimums-and-layer-averages). A limit on average bits alone can still leave individual matrices at K3.

The EXL3 search covers rates through K8. The fastest estimated plan can use fewer bits than the largest one that fits. `effective_routed_bpw` includes the sign planes; the compact plan reports code bits alone. The CLI exits with status 1 if no plan fits and 2 for invalid inputs. It replaces the output file only after a successful solve.

For Qwen4, [plan a Memra request](docs/execution.md) with a specific cache capacity and sequence count, or inspect an existing MLX checkpoint on Apple Silicon. For eight-bit MLX weights, [compare the encoders](docs/w8.md) before choosing one. The result changes with the model, precision and execution phase.

In the [W8 follow-up](docs/w8-refit.md), I traced almost all of a Qwen3 prefill improvement to the first prediction in each window. On 2,393 chat questions, every change in the chosen letter involved a tie. The [replay](docs/w8-refit.md#replay-the-results) needs only Python and NumPy.

For a known Qwen4 continuation, [score 64 tokens with cached decode arithmetic](docs/mlx-decode.md#packed-checkpoint). Ordinary batching changed 52 of 1,024 top predictions. For longer prefixes, use [`DecodeScorer(model, sparse=True)`](docs/mlx-decode.md#sparse-attention-and-kernel-boundaries). On the M5 Pro the packed scorer matched serial logits and cache state through 8,254 keys.

## Download a checkpoint

| Model | When to use it | Memory I measured |
| --- | --- | --- |
| [Qwen4 · 24 GB](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-EXL3-24GB) | Smallest Qwen4 build | 19.35 GiB at 16K |
| [Qwen4 · 32 GB](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-EXL3-32GB) | Save 2 GiB over the 6-bit build | 26.01 GiB at 64K |
| [Qwen4 · 6.0 bpw](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-EXL3-6.0bpw) | Closest to BF16 on my Qwen4 panel | 28.01 GiB at 64K |
| [DeepSeek V4.1 Flash 1214 · 2.8 bpw](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) | [Run on two DGX Sparks](#run-deepseek-v41-flash-1214-on-two-dgx-sparks) | 189.67 GiB of core weights, plus Engram on disk |

I measured the Qwen4 figures on an RTX PRO 6000 Blackwell with the model and cache loaded. I used allocator limits for the 24 GB and 32 GB targets. I also [ran the 24 GB build on an RTX 4090](docs/results.md#rtx-4090-fit-check) with a 16K cache. The 32 GB build still needs a physical 5090 test.

All three Qwen4 builds use a **20.8 GB embedding table**. On a discrete GPU you can keep it in host RAM or map the file from disk. On Spark, resident pages share memory with the GPU.

[Compare the checkpoints](docs/results.md) for peak memory, public baselines, per-domain results and the tests I ran on Spark.

## How it chooses where to spend a bit

Each SwiGLU expert has three matrices. Adding one bit to the down projection costs a third of a bit per weight across the expert. Adding one bit to both gate and up costs twice as much. I measure the error for each pair of settings, then use layer sensitivity to decide where that extra precision helps most.

The runtime limits the choices. Qwen4 uses one pair per layer so ExLlamaV3 can run the experts together. The DeepSeek loader accepts a different pair for each expert. For that path, the solver [checks each expert's minimum rate](docs/execution.md#per-expert-floors) before pruning the grid.

For whole layers, `drinkme` searches [discrete rate pairs](docs/layer-frontier.md) under storage and decode budgets. A fractional mixture can look cheaper on paper even when the runtime cannot use it. The solver reproduced all 40 pairs in the published Qwen4 24 GB plan.

For an existing model, pass measured distortion with `--eps2d-json`, layer sensitivity with `--alpha-json`, and routing statistics with `--stats-dir`. To add a model, start with the [model and hardware contracts](src/drinkme/contracts.py), [memory accounting](src/drinkme/ledger.py) and [allocator](src/drinkme/allocator.py). Encoding requires CUDA, ExLlamaV3 and model-specific code.

### Planning a parallel drafter

```bash
drinkme solve --model qwen4-35b-a3b --door rtx4090-24g \
  --dflash2 q4 --verify-tokens 4 -o plan.json
```

Four verification rows mean one known token and three proposals. This estimates Memra’s BF16 trunk with F32 host embeddings and the RadixArk DFlash2 sidecar in place of MTP. The plan counts both host codebooks, the draft KV cache for each sequence and one shared-head read per proposal block. On unified memory the codebooks and lookup table count against the same pool as the model.

`--dflash2` accepts `q4`, `q8`, `mixed` or `bf16`. These settings change draft storage. Measure acceptance and peak memory on the target device before choosing a plan.

Replace `--dflash2 q4` with `--tether` to plan for [Tether v4](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-Tether). Memra reads the target’s recurrent state, last residual and up to 1,024 Q8 cache rows per tap. The plan counts those reads as traffic and allocates no separate draft KV. The BF16 drafter requires about 751 MiB on device and 243 MiB of host codebooks.

Both block drafters need target rollback storage. Each extra verification row adds about 61 MiB per live sequence for recurrent snapshots and convolution inputs. `rollback_bytes` includes the history and residual ring for a 128-token prefill chunk. It is part of runtime scratch, separate from KV.

Use `--prefix-rollback` for Memra builds that keep the final recurrent state live and save only shorter prefixes. This [saves 60 MiB per sequence](docs/results.md#tether-memory-check) at every supported speculative width. The default budgets all snapshots for older verifiers.

By default the planner assumes half the proposals are accepted. With eight proposals that predicts 5 tokens per round. On an [RTX 4090 with Tether](docs/tether-4090.json), Memra accepted 1,798 proposals in 1,252 rounds, or **2.44 tokens per round** including the known token. Seven proposals already gave 2.42. To plan from measured counts:

```bash
drinkme solve --model qwen4-35b-a3b --door rtx4090-24g \
  --tether --prefix-rollback --verify-tokens 9 --acceptance-json docs/tether-4090.json -o tether.json
drinkme solve --model qwen4-35b-a3b --door rtx4090-24g \
  --dflash2 q4 --verify-tokens 4 --acceptance-json docs/dflash2-acceptance.json -o dflash2.json
```

The RTX 4090 profiles cover verification widths 3, 4, 5, 6, 8 and 9 for Tether and 3–5 for [DFlash2 Q4](docs/dflash2-acceptance.json). Both use the published 24 GB checkpoint. The [experimental target](docs/tether-4090-candidate.json) and [RTX PRO 6000 run](docs/tether-acceptance.json) have separate profiles. Both 4090 Tether sweeps recorded an unset TF32 override and exactly 787,128,960 additional live device bytes at load. The importer checks this difference against the drafter ledger at every depth. These bytes exclude request state and allocator reserves.

A profile supplies only the yield estimate; timing is still modeled. The planner checks the model, drafter revision, precision and width. Check the recorded target manifest, workload and receipt hashes before applying a profile to a different run.

To rebuild either profile, run `python scripts/memra_acceptance.py SWEEP SPEED_JSONL --tether` (or `--dflash2 q4`). `SWEEP` is the `speed/` directory linked in the profile, with `program.sha256` in its parent. Use the [same input IDs](https://github.com/avifenesh/memra/blob/873e144fc2b434a87288fd5a76092c457caf83e8/research/modelplan-onboarding-qwen4-exl3-20261215/tether/speed.jsonl) for both. The importer checks every continuation against plain decoding and reconstructs proposal counts from round boundaries. It excludes warmups, first tokens and plain tail steps.

## Streaming teacher export

To benchmark expert encoding without a checkpoint, [compare the optional SM120 K4 search with ExLlamaV3](docs/trellis-k4.md). The benchmark checks packed projections, scales and circular decoding.

For parallel encoding, [partition whole batches](docs/expert-shards.md). Changing the number of experts in a batch changed all 12 packed projections in a synthetic four-expert test, even with fixed seeds. You can change the worker count on restart while keeping the batches fixed.

The [layer-at-a-time exporter](src/drinkme/inkling2_quant.py) keeps packed experts in durable storage and replay states on the working disk. Each retired layer enters a [bounded verification queue](docs/streaming-integrity.md). Publication still requires an ordered hash manifest and successful readback through Myron.

## Development

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
```

[Apache 2.0](LICENSE). Each checkpoint lists its own license and upstream weights.
