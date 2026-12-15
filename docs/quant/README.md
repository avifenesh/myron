# drinkme

`drinkme` plans how to quantize a mixture-of-experts model for a fixed memory budget. Give it a model and a hardware profile. It estimates what fits after reserving space for the cache, then picks a precision for each expert or layer.

I built it because two checkpoints can use the same amount of memory and give different answers. Moving bits between layers in my 24 GB Qwen4 build cut mean KL divergence from 0.03864 to 0.03504. Both versions allocated 19.35 GiB with a 16K cache.

## Try the planner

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

## Download a checkpoint

| Model | When to use it | Memory I measured |
| --- | --- | --- |
| [Qwen4 · 24 GB](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-EXL3-24GB) | Smallest Qwen4 build | 19.35 GiB at 16K |
| [Qwen4 · 32 GB](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-EXL3-32GB) | Save 2 GiB over the 6-bit build | 26.01 GiB at 64K |
| [Qwen4 · 6.0 bpw](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-EXL3-6.0bpw) | Closest to BF16 on my Qwen4 panel | 28.01 GiB at 64K |
| [DeepSeek V4.1 Flash 1214 · 2.8 bpw](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) | Two DGX Sparks with a custom vLLM loader | 189.67 GiB of core weights, plus Engram on disk |

I measured the Qwen4 figures on an RTX PRO 6000 Blackwell with the model and cache loaded. I used allocator limits for the 24 GB and 32 GB targets. I also [ran the 24 GB build on an RTX 4090](docs/results.md#rtx-4090-fit-check) with a 16K cache. The 32 GB build still needs a physical 5090 test.

All three Qwen4 builds use a **20.8 GB embedding table**. On a discrete GPU you can keep it in host RAM or map the file from disk. On Spark, resident pages share memory with the GPU.

[Compare the checkpoints](docs/results.md) for peak memory, public baselines, per-domain results and the tests I ran on Spark.

## How it chooses where to spend a bit

Each SwiGLU expert has three matrices. Adding one bit to the down projection costs a third of a bit per weight across the expert. Adding one bit to both gate and up costs twice as much. I measure the error for each pair of settings, then use layer sensitivity to decide where that extra precision helps most.

The runtime limits the choices. Qwen4 uses one pair per layer so ExLlamaV3 can run the experts together. The DeepSeek loader accepts a different pair for each expert.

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

By default the planner assumes half the proposals are accepted. With seven proposals that predicts 4.5 tokens per round. On the [Tether workload](docs/tether-acceptance.json), Memra accepted 1,818 proposals in 1,232 rounds, or **2.48 tokens per round** including the known token. To use those counts:

```bash
drinkme solve --model qwen4-35b-a3b --door rtx4090-24g \
  --tether --verify-tokens 8 --acceptance-json docs/tether-acceptance.json -o plan.json
```

The profile must match the model, drafter revision, precision and verification width. It supplies the yield estimate only. The example uses a workstation run of the published 24 GB checkpoint; a different target, workload or arithmetic can change acceptance. The plan records the target manifest, workload and receipt hashes so you can check which measurements you used. Timing remains an estimate.

## Development

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
```

[Apache 2.0](LICENSE). Each checkpoint lists its own license and upstream weights.
