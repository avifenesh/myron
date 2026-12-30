# Restartable EXL3 encoding across workers

Keep the number of experts per encoder call fixed. I split four synthetic experts into two pairs, keeping the same weights, calibration rows and random seeds. **All 12 packed projections changed.** When I split the work between workers at whole-batch boundaries, the files and the outputs I got from reloading them matched across one, two and four logical workers on one RTX 5090 Laptop GPU.

## Try a restart

Use [the SM120 setup](trellis-k4.md#reproduce-the-comparison) through the `nvcc` command and install `safetensors==0.8.0`. Run these from the repo root. The small example needs no model files. Each command starts a new process. The archived geometry and stage profiles used the [previous K4 kernel](https://github.com/avifenesh/drinkme/blob/4e9f6e42ca801a69eff882ce5431d258a2aa733e/src/drinkme/trellis_k4.cu). For that exact profile, compile that source instead. Changing the shared library requires a fresh output directory.

```bash
run=$(mktemp -d)
python tools/quant/bench_expert_shards.py ./trellis-k4.so "$run" --part 1/2
python tools/quant/bench_expert_shards.py ./trellis-k4.so "$run" --part 0/1
python tools/quant/bench_expert_shards.py ./trellis-k4.so "$run" --verify
```

The [first process](../../benchmarks/receipts/quant/expert-shards/part/raw.jsonl) writes three batches. The [second](../../benchmarks/receipts/quant/expert-shards/retry/raw.jsonl) covers the whole layer, encoding two missing batches and checking the other three. The [last process](../../benchmarks/receipts/quant/expert-shards/reload/raw.jsonl) verifies the ordered files, reloads each projection with ExLlamaV3 and evaluates all 13 experts. I ran these three commands separately and got exactly the same files and expert outputs as the single-process control.

To split instead of retrying, give each worker a different zero-based `--part P/N` and the same output directory. Use one visible GPU per process and identical hardware, software and input fingerprints. Run `--verify` after all workers finish.

The [worker API](../../myron/quant/expert_shards.py) accepts one layer at a time. It supports a single gate/up rate and a single down rate within a layer. The caller supplies a batch loader and the SHA-256 identities of the source, quantization plan, calibration, quantized prefix and encoder. Bind these to the actual inputs, including activation, damping, sampling and software versions. The synthetic example [computes them from the fixture](../../tools/quant/bench_expert_shards.py). Every process constructs the whole synthetic input for this test. A checkpoint loader can stream just the requested ranges.

```python
from myron.quant.expert_shards import ExpertLayer, LayerStore, encode_part

plan = ExpertLayer(layer=layer_index, experts=384, batch_size=32,
                   hidden=4608, intermediate=2304, k_gu=4, k_down=4,
                   seed=123, **fingerprints)
store = LayerStore(layer_directory, plan)
events = encode_part(store, "0/4", load_inputs, k4_search=search)
```

`load_inputs(batch)` returns [encoder arguments](../../myron/quant/sauce_encoder.py) for `[batch.first, batch.end)`, excluding `k_gu`, `k_d`, `seed` and `k4_search`. Keep all experts in order, even those without routed rows. The last batch can be short. For a model with a constant expert count, projection seeds start at `seed + 3 * (layer * experts + batch.first)`. Omit the optional search workspace to use upstream search. Choose a batch size that fits before starting the layer.

Workers take a nonblocking per-batch `flock`. The store needs a POSIX filesystem with coherent locks, hard links, atomic directory rename and `fsync`. A temporary directory is private until the packed file and its receipt are durable. A retry verifies every committed file it encounters, including offsets, scale finiteness, MUL1 markers, expert IDs, payload size and SHA-256. A conflicting plan, damaged file or duplicate live writer stops the worker. A killed process can leave a hidden temporary directory; it never counts as a commit.

On the coordinator, call `store.reload(load_batch)` with a callback taking `(batch, path)`. It checks every file before the first callback, visits them in global expert order and checks for changes through the last callback. Use the returned manifest only after successful reload. `sealed.json` covers **file integrity**. The caller must finish model-specific replay and validation before publishing a checkpoint or advancing calibration to the next layer.

## What changed with batch size

I used [ExLlamaV3 1.7.4 and the opt-in K4 kernel](trellis-k4.md), PyTorch 2.11.0+cu128 and Triton 3.6.0. The full-size fixture had H=4,608, I=2,304 and 0, 39, 243 and 891 routed examples. All experts shared 2,048 prior rows.

| [Numerical batch](../../benchmarks/receipts/quant/expert-shards/geometry/raw.jsonl) | Changed projections | Changed 16-bit trellis words out of 31,850,496 |
|---|---:|---:|
| Four experts together | 0/12 | 0 |
| Two pairs | 12/12 | 29,547,627 |
| One at a time | 12/12 | 30,524,993 |
| Four together again | 0/12 | 0 |

I [traced the gate and up projections](../../benchmarks/receipts/quant/expert-shards/trace/raw.jsonl) of experts 0 and 3 up to the first two-sided search. The input moments, source weights and random signs matched. For pairs, the first observed difference was the column mean of squared weights, at most `5.82e-11`. For single experts the output moments also differed, by up to `2.94e-6`. The scale search inputs and both factors then differed. The repeated batch of four matched at all 36 checkpoints per expert. These are differences in stored bytes, not measurements of model quality.

## Keeping the batches fixed

I scheduled whole batches in reverse worker order and retried the completed half with a different worker count. The retry issued **zero K4 calls**. Each run compared the ordered manifest, all projection signatures and the FP32 output hashes for 17 synthetic input rows per expert. The first full batch matched the [independent upstream control](../../benchmarks/receipts/quant/trellis-k4/baseline/raw.jsonl).

| Fixture | Batches | Projections | Tensor bytes | Bytes including headers | Reused on retry |
|---|---|---:|---:|---:|---:|
| [13 experts, 256 × 128, gate/up 3.5, down 4](../../benchmarks/receipts/quant/expert-shards/small/raw.jsonl) | 3+3+3+3+1 | 39 | 615,836 | 627,900 | 3 |
| [16 experts, 4,608 × 2,304, all 4](../../benchmarks/receipts/quant/expert-shards/full/raw.jsonl) | 4+4+4+4 | 48 | 255,467,712 | 255,483,368 | 2 |

The full run sampled [49.50–87.44 °C](../../benchmarks/receipts/quant/expert-shards/full/gpu.csv). It ran the partitions sequentially on one device. Multi-GPU scaling and [end-to-end teacher delivery](https://github.com/avifenesh/drinkme/issues/1) remain unmeasured here.

I repeated the 16-expert check with the [grouped K4 kernel](trellis-k4.md#sharing-predecessor-reads) and the worker code in the same installed wheel. All 12 safetensors files across the three partitions matched the previous run, as did the projection and decoded output hashes. The [ordered manifests](../../benchmarks/receipts/quant/expert-shards/grouped/raw.jsonl) changed because they include the encoder identity. The [temperature samples](../../benchmarks/receipts/quant/expert-shards/grouped/gpu.csv) ranged from 48.19 to 86.78 °C. I used this run for parity only.

In three [separate CUDA profiles](../../benchmarks/receipts/quant/expert-shards/profile/raw.jsonl) of a resident four-expert batch, the original K4 searches took 80.40–80.54% of elapsed device time, including scale selection. The two refits together took 11.99–12.08% and the three factor builds 1.45–1.46%. Packing took under 0.58 ms. Nested solves are included in their parent stages. All three profiles and the intervening uninstrumented controls reproduced the original packed digest. In a [later profile with direct initialization](trellis-k4.md#where-the-encoder-spends-time), search accounted for 74.81–75.03% and refits for 15.27–15.48%.

## Paired steps through reload

I ran the [paired-step K4 wheel](trellis-k4.md#two-steps-per-loop) on the same four batches of four synthetic experts. With one, two and four logical workers, all **12 packed files** matched both earlier kernels byte for byte. ExLlamaV3 reloaded all 48 projections in order and reproduced all 16 FP32 expert output hashes in each partition. Retrying the completed half of the four-worker job reused both files with zero search calls. The encoder fingerprint changed, so each run used a new store.

The [whole check](../../benchmarks/receipts/quant/expert-shards/paired/raw.jsonl) took 74.778 seconds on one RTX 5090 Laptop, including all three partitions, retries, reloads and file checks. [Temperature samples](../../benchmarks/receipts/quant/expert-shards/paired/gpu.csv) ranged from 47.56 to 86.09 °C. This verifies integration on a single GPU. For speed comparisons use the interleaved encoder measurements above.

I repeated the same check for the [transposed-cost kernel](trellis-k4.md#transposed-costs). The [12 files and reloaded outputs](../../benchmarks/receipts/quant/expert-shards/transpose/raw.jsonl) matched all three earlier kernels. The complete check took 71.728 seconds with [713 temperature samples](../../benchmarks/receipts/quant/expert-shards/transpose/gpu.csv) at 54.12–88.78 °C. Run `python tools/quant/report_expert_shards.py --transpose` to include this comparison in the replay.

## Direct initialization through reload

The [direct-start kernel](trellis-k4.md#three-steps-with-no-choice) reproduced all 12 packed files from the four earlier builds. The [ordered reload](../../benchmarks/receipts/quant/expert-shards/anchor/raw.jsonl) matched all 48 projection signatures and all 16 FP32 expert outputs under each partition. Retrying two completed batches made zero search calls. The whole check took 72.424 seconds, with [720 temperature samples](../../benchmarks/receipts/quant/expert-shards/anchor/gpu.csv) at 56.34–89.09 °C. Use `python tools/quant/report_expert_shards.py --anchor` to replay all five builds.

## Reproduce the checks

For the recorded runs, `python tools/quant/report_expert_shards.py --paired` checks the [archive hashes](../../benchmarks/receipts/quant/expert-shards/files.sha256), source files, independent B4 control, batch coverage, retries, ordered seals, reconstruction signatures, stage counts and telemetry using only the Python standard library. Omit `--paired` for the original report. The archive contains receipts and digests. To regenerate the packed tensors and perform the actual reload, run on the GPU:

```bash
out=$(mktemp -d)
python tools/quant/probe_expert_geometry.py ./trellis-k4.so --full --pinned > "$out/geometry.jsonl"
python tools/quant/trace_expert_geometry.py ./trellis-k4.so > "$out/trace.jsonl"
python tools/quant/bench_expert_shards.py ./trellis-k4.so "$out/small" --compare > "$out/small.jsonl"
python tools/quant/bench_expert_shards.py ./trellis-k4.so "$out/full" --compare --full --pinned > "$out/full.jsonl"
python tools/quant/profile_expert_k4.py ./trellis-k4.so --pinned > "$out/profile.jsonl"
```

`--pinned` additionally requires the stored reference hash from this hardware and software combination. On another SM120 system, omit it and check the local upstream comparison first.
