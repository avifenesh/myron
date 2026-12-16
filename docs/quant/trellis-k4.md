# Faster four-bit EXL3 expert encoding on SM120

On an RTX 5090 Laptop GPU, I encoded four synthetic SwiGLU experts in **5.87 seconds** with the optional K4 search, down from **11.33 seconds** with ExLlamaV3 1.7.4. That is 1.93× the throughput across five paired runs at 80.84–89.53 °C. The stored weights and scales matched on all 12 projections. This measures the encoder on resident inputs. The [30-minute target](https://github.com/avifenesh/drinkme/issues/1) also includes calibration, I/O, replay, export and verification.

## Reproduce the comparison

I used Linux x86-64, Python 3.13, the CUDA 12.8 toolkit, GCC 13, PyTorch 2.11.0+cu128, Triton 3.6.0 and driver 620.73.04. From the repo root, on an idle SM120 GPU:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install . 'https://github.com/turboderp-org/exllamav3/releases/download/v1.7.4/exllamav3-1.7.4%2Bcu128.torch2.11.0-cp313-cp313-linux_x86_64.whl#sha256=2c28646ed98003ff45591cb2abd1c61ff17989dafd4e6eecd791d0c4fe896db4'
nvcc -O3 -std=c++17 -ccbin g++-13 -arch=sm_120 -Xcompiler=-fPIC \
  --shared --cudart shared src/drinkme/trellis_k4.cu -o trellis-k4.so
OMP_NUM_THREADS=4 python scripts/compare_trellis_k4.py ./trellis-k4.so --batch > paired.jsonl
python scripts/report_trellis_k4.py paired.jsonl
```

No checkpoint is required. Add `--check-baseline` to require my exact batch digests as well as your local control. The fixture depends on CUDA random draws and matrix arithmetic, so use that extra check with the same software and hardware. Omit `--batch` for the tile comparison and small mixed-rate checks. The [standalone profile](../scripts/bench_exl3_encoder.py) runs the original encoder with separate timing and instrumentation passes.

To check the recorded runs on CPU with only Python 3.10+:

```bash
python scripts/report_k4_search.py --paired
python scripts/report_k4_search.py --trace
python scripts/report_k4_search.py
```

The reports check [paired steps](#two-steps-per-loop), [shared traceback](#moving-traceback-into-shared-memory) and [grouped search](#sharing-predecessor-reads), respectively. To isolate the latest change, build the [previous kernel](https://github.com/avifenesh/drinkme/blob/44548819442d14cb816ceef9a07df1f61a6f077f/src/drinkme/trellis_k4.cu) from a Git checkout containing that commit. Use it as the first library and the current build above as the second.

```bash
git show 44548819442d14cb816ceef9a07df1f61a6f077f:src/drinkme/trellis_k4.cu > previous.cu
nvcc -O3 -std=c++17 -ccbin g++-13 -arch=sm_120 -Xcompiler=-fPIC \
  --shared --cudart shared previous.cu -o previous.so
OMP_NUM_THREADS=4 python scripts/compare_k4_search.py ./previous.so ./trellis-k4.so --batch > steps.jsonl
```

## Use the encoder

Pass the workspace to the [batched encoder](../src/drinkme/sauce_encoder.py) with your existing input tensors and calibration parameters:

```python
from drinkme.sauce_encoder import encode_swiglu_expert_batch_sauce
from drinkme.trellis_k4 import K4Search

search = K4Search("./trellis-k4.so")
packed = encode_swiglu_expert_batch_sauce(**inputs, k4_search=search)
```

Reuse `search` on the same device and stream. Only four-bit MUL1 projections use it. Other rates use ExLlamaV3, as does the whole batch when you omit `k4_search`. The [CUDA kernel](../src/drinkme/trellis_k4.cu) keeps all 4,096 states, rounds costs in half precision and prefers the lowest predecessor on a tie. It skips decisions for the half-pass that never enters traceback. Each persistent block packs two four-bit decisions per byte and reuses its scratch across tiles. The [wrapper](../src/drinkme/trellis_k4.py) checks for nonfinite costs and broken rings before returning a projection.

### Two steps per loop

The encoder alternates between two buffers of state costs. Processing an even position and then an odd one lets each step use a fixed address and lets both share one input load. The second step still waits for the first. This keeps the same half-precision cost updates, tie order and traceback.

| Control | Work | Control median | Paired steps median | Ratio | Five paired ratios, min–max | Sampled °C |
|---|---|---:|---:|---:|---:|---:|
| [Async traceback](../results/trellis-k4/paired/batch/raw.jsonl) | Search and packing, 41,472 tiles | 261.47 ms | 251.45 ms | 1.040× | 1.033–1.044× | 60.91–71.88 |
| Async traceback | Four experts | 5.647 s | 5.498 s | 1.027× | 1.023–1.032× | 72.53–87.28 |
| [ExLlamaV3 1.7.4](../results/trellis-k4/paired/wheel/raw.jsonl) | Search and packing, 41,472 tiles | 594.88 ms | 261.66 ms | 2.273× | 2.206–2.399× | 68.34–77.97 |
| ExLlamaV3 1.7.4 | Four experts | 11.333 s | 5.872 s | 1.930× | 1.930–1.991× | 80.84–89.53 |

The direct comparison won all five batch pairs. The [installed wheel comparison](../results/trellis-k4/paired/wheel/gpu.csv) ran separately. The batch spreads were 8.73% for ExLlamaV3 and 6.83% for paired steps, so use the [same-run control](../results/trellis-k4/paired/batch/gpu.csv) to estimate the incremental gain. The [compiler](../results/trellis-k4/paired/nvcc.log) reported 64 registers, 33,928 shared bytes and four spill bytes in each direction.

I also tested a [different layout for the state costs](../results/trellis-k4/paired/layout/trellis_k4.cu). Pairing two predecessor reads required scattering the updated states across four stores. It [lost all five search pairs](../results/trellis-k4/paired/layout/raw.jsonl), 261.37 vs 259.04 ms at 58.09–69.97 °C. I kept the original layout. The [paired-step screen](../results/trellis-k4/paired/search/raw.jsonl) took 250.86 vs 259.08 ms over five pairs at 58.03–69.00 °C. All four runs matched the same 60,116 upstream tiles across 13 test cases. The two full-batch tests also matched the independent projection hashes. Each run sampled temperature every 100 ms.

### Moving traceback into shared memory

Each chosen predecessor determines the address of the next decision. The grouped kernel followed 128 links to find the starting state, then 256 links to reconstruct the ring. It fetched a single byte from global memory for each link. The new kernel fetches four complete rows of decisions at once. While one thread follows those links in shared memory, the block fetches the next four rows into a second buffer. Finally, 256 threads write the codes and decoded values in parallel. This trades more bytes read for fewer dependent global loads.

| Control | Work | Control median | Async traceback median | Ratio | Five paired ratios, min–max | Sampled °C |
|---|---|---:|---:|---:|---:|---:|
| [Grouped K4](../results/trellis-k4/trace/batch/raw.jsonl) | Search and packing, 41,472 tiles | 270.2 ms | 260.8 ms | 1.036× | 1.033–1.048× | 59.19–70.75 |
| Grouped K4 | Four experts | 5.835 s | 5.721 s | 1.020× | 1.002–1.043× | 72.84–87.31 |
| [ExLlamaV3 1.7.4](../results/trellis-k4/trace/wheel/raw.jsonl) | Search and packing, 41,472 tiles | 594.5 ms | 269.8 ms | 2.204× | 2.150–2.301× | 67.09–77.53 |
| ExLlamaV3 1.7.4 | Four experts | 11.226 s | 5.958 s | 1.884× | 1.884–1.922× | 80.75–89.12 |

I used the same inputs and timing rule [described below](#what-i-measured), with 100 ms temperature samples. Async traceback won all five full-batch pairs against grouped K4. The smallest gain was 0.16%, and the candidate's range was 6.01% of its median. Use the [paired measurements](../results/trellis-k4/trace/batch/gpu.csv) for the incremental change. The [ExLlama comparison](../results/trellis-k4/trace/wheel/gpu.csv) ran separately with the new encoder installed from a wheel.

I also tried [staging eight rows synchronously](../results/trellis-k4/trace/staged/trellis_k4.cu). In three search pairs it took [262.0 vs 268.1 ms](../results/trellis-k4/trace/staged/raw.jsonl) at 56.34–68.44 °C. The [compiler](../results/trellis-k4/trace/staged/nvcc.log) reported 72 bytes each of spill loads and stores. In a separate three-pair screen, the double buffer took [258.5 vs 268.1 ms](../results/trellis-k4/trace/search/raw.jsonl) at 56.94–68.56 °C. It used [64 registers, 33,928 bytes of shared memory and no spills](../results/trellis-k4/trace/nvcc.log). I took only the double buffer to the full batch comparison.

### Sharing predecessor reads

Each thread used to update two pairs of states 2,048 positions apart. I moved the two pairs next to each other. Four adjacent states share the same 16 predecessors, so one load now supplies both `half2` comparisons. Each thread writes its four decisions as a single 16-bit word. The order of candidates, half-precision arithmetic, circular traceback and output layout stay the same. The [compiler log](../results/trellis-k4/grouped/nvcc.log) shows 64 registers per thread, 17,028 bytes of shared memory and no spills.

In a [separate profile of the previous kernel](https://github.com/avifenesh/drinkme/blob/4e9f6e42ca801a69eff882ce5431d258a2aa733e/docs/expert-shards.md#keeping-the-batches-fixed), tile search accounted for about 80% of GPU time. Keep the numerical batch fixed when splitting work: changing it can change the matrix reductions **before** search.

## What I measured

December 16, 2026. One GPU, 82 SMs. After one warmup per arm, I alternated the order of the two paths for three pairs, extending to five when the range divided by the median exceeded 0.5% or the gap was within twice the sum of the spreads. Each full batch comparison triggered the spread rule. Timings include synchronization and packing. Fixture construction and the independent byte checks run outside the timers.

| Control | Work | Control median | Grouped K4 median | Ratio | Five paired ratios, min–max | Sampled °C |
|---|---|---:|---:|---:|---:|---:|
| [ExLlamaV3](../results/trellis-k4/grouped/wheel/raw.jsonl) | Search, reconstruction and packing, 41,472 tiles | 588.4 ms | 279.8 ms | 2.10× | 2.09–2.23× | 60.41–72.97 |
| ExLlamaV3 | Four experts, including feedback and refits | 11.19 s | 6.07 s | 1.84× | 1.83–1.88× | 77.19–88.66 |
| [Previous K4](../results/trellis-k4/grouped/batch/raw.jsonl) | Same 41,472 tiles | 314.4 ms | 269.3 ms | 1.17× | 1.16–1.17× | 58.53–69.94 |
| Previous K4 | Same four experts | 6.56 s | 5.92 s | 1.11× | 1.09–1.13× | 72.41–87.34 |

These are two independent interleaved comparisons. The [installed wheel vs upstream](../results/trellis-k4/grouped/wheel/gpu.csv) had 7.9% batch spread on both arms. The [direct comparison with previous K4](../results/trellis-k4/grouped/batch/gpu.csv) had 2.8% and 4.6% spread, respectively. The earlier [three-pair tile screen](../results/trellis-k4/grouped/search/raw.jsonl) measured 313.2 vs 268.3 ms at 55.91–65.19 °C. The [original run](../results/trellis-k4/wheel/raw.jsonl) measured 11.42 vs 7.13 s over five pairs at 78.56–90.25 °C. For the incremental gain, use the two arms from the same run. Both upstream and grouped workspaces were live in the wheel test, with 5,507,671,552 peak PyTorch tensor bytes. K4 history alone took 42,991,616 bytes per stream, half of the reference history for the same 82 blocks.

The fixture used `H=4608`, `I=2304`, 2,048 shared prior rows and 0, 39, 243 and 891 routed rows. Each batch made 579 search calls covering **594,864 tiles**. In three [separate reference profiles](../results/trellis-k4/baseline/raw.jsonl), search took 88.53–88.70% of CUDA time: 97,200 tiles for global scale selection, 331,776 for the two-sided gate/up wavefront and 165,888 for the down projection. Packing alone took about 1 ms per batch. The earlier profile ran at much lower clocks, so I used only its stage fractions and byte signatures in this comparison.

The [checker](../scripts/compare_trellis_k4.py) compared 60,116 K4 tiles across 13 cases, including ties, the edges of a block wave and another stream. It reconstructed every 16-bit circular window from the packed words and checked the decoded floats. It also matched the reference on smaller batches at `(gate/up, down)` rates `(3.5, 4)`, `(4, 3.5)` and `(3.5, 3.5)`. The fractional search itself still runs upstream. These checks cover the listed fixtures, not arbitrary checkpoints or other GPU architectures.

Reference: [ExLlamaV3 1.7.4](https://github.com/turboderp-org/exllamav3/tree/813d9d3f13379770e260b9178a465fcb75ddf6fc), [MIT license](../src/drinkme/EXLLAMAV3-LICENSE.txt).
