# Faster four-bit EXL3 expert encoding on SM120

On an RTX 5090 Laptop GPU, I encoded four synthetic SwiGLU experts in **5.43 seconds** with the optional K4 search, down from **11.17 seconds** with ExLlamaV3 1.7.4. That is 2.06× the throughput across five paired runs at 78.84–89.28 °C. The stored weights and scales matched on all 12 projections. This measures the encoder on resident inputs. The [30-minute target](https://github.com/avifenesh/drinkme/issues/1) also includes calibration, I/O, replay, export and verification.

## Reproduce the comparison

I used Linux x86-64, Python 3.13, the CUDA 12.8 toolkit, GCC 13, PyTorch 2.11.0+cu128, Triton 3.6.0 and driver 620.73.04. From the repo root, on an idle SM120 GPU:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install . 'https://github.com/turboderp-org/exllamav3/releases/download/v1.7.4/exllamav3-1.7.4%2Bcu128.torch2.11.0-cp313-cp313-linux_x86_64.whl#sha256=2c28646ed98003ff45591cb2abd1c61ff17989dafd4e6eecd791d0c4fe896db4'
nvcc -O3 -std=c++17 -ccbin g++-13 -arch=sm_120 -Xcompiler=-fPIC \
  --shared --cudart shared myron/quant/trellis_k4.cu -o trellis-k4.so
OMP_NUM_THREADS=4 python tools/quant/compare_trellis_k4.py ./trellis-k4.so --batch > paired.jsonl
python tools/quant/report_trellis_k4.py paired.jsonl
```

No checkpoint is required. Add `--check-baseline` to require my exact batch digests as well as your local control. The fixture depends on CUDA random draws and matrix arithmetic, so use that extra check with the same software and hardware. Omit `--batch` for the tile comparison and small mixed-rate checks. The [standalone profile](../../tools/quant/bench_exl3_encoder.py) runs the original encoder with separate timing and instrumentation passes.

To check the recorded runs on CPU with only Python 3.10+:

```bash
python tools/quant/report_k4_search.py --anchor
python tools/quant/report_k4_stages.py
python tools/quant/report_k4_search.py --transpose
python tools/quant/report_k4_search.py --paired
python tools/quant/report_k4_search.py --trace
python tools/quant/report_k4_search.py
```

The reports check [direct initialization](#three-steps-with-no-choice), [stage costs](#where-the-encoder-spends-time), [transposed costs](#transposed-costs), [paired steps](#two-steps-per-loop), [shared traceback](#moving-traceback-into-shared-memory) and [grouped search](#sharing-predecessor-reads), respectively. To isolate the latest change, build the [previous kernel](https://github.com/avifenesh/drinkme/blob/bc8af6238e08adf93f580a23fdf94681348e61e0/src/drinkme/trellis_k4.cu) from this repository's history. Use it as the first library and the current build above as the second.

```bash
git show 428f05891c5e36165bb11c5fc4bbd986b9b17025:myron/quant/trellis_k4.cu > previous.cu
nvcc -O3 -std=c++17 -ccbin g++-13 -arch=sm_120 -Xcompiler=-fPIC \
  --shared --cudart shared previous.cu -o previous.so
OMP_NUM_THREADS=4 python tools/quant/compare_k4_search.py ./previous.so ./trellis-k4.so --batch > steps.jsonl
```

## Use the encoder

Pass the workspace to the [batched encoder](../../myron/quant/sauce_encoder.py) with your existing input tensors and calibration parameters:

```python
from myron.quant.sauce_encoder import encode_swiglu_expert_batch_sauce
from myron.quant.trellis_k4 import K4Search

search = K4Search("./trellis-k4.so")
packed = encode_swiglu_expert_batch_sauce(**inputs, k4_search=search)
```

Reuse `search` on the same device and stream. Only four-bit MUL1 projections use it. Other rates use ExLlamaV3, as does the whole batch when you omit `k4_search`. The [CUDA kernel](../../myron/quant/trellis_k4.cu) keeps all 4,096 states, rounds costs in half precision and prefers the lowest predecessor on a tie. It skips decisions for the half-pass that never enters traceback. Each persistent block packs two four-bit decisions per byte and reuses its scratch across tiles. The [wrapper](../../myron/quant/trellis_k4.py) checks for nonfinite costs and broken rings before returning a projection.

### Three steps with no choice

The second pass starts at one known 12-bit state. Each step shifts in four new bits. After three steps every state is reachable by exactly one path. For an anchor `abc` and a destination `def` in hexadecimal, the first three codebook entries are `abcd`, `bcde` and `cdef`. Their predecessor decisions are `a`, `b` and `c`. I compute these costs directly with the same half-precision multiply and two fused multiply-adds, then start the 16-way search at the fourth step. The first pass has no fixed anchor and still searches normally.

| Control | Work | Control median | Direct start | Ratio | Five paired ratios, min–max | Sampled °C |
|---|---|---:|---:|---:|---:|---:|
| [Transposed costs](../../benchmarks/receipts/quant/trellis-k4/anchor/batch/raw.jsonl) | Search and packing, 41,472 tiles | 235.25 ms | 232.62 ms | 1.011× | 1.008–1.013× | 58.00–70.75 |
| Transposed costs | Four experts | 5.234 s | 5.171 s | 1.012× | 1.011–1.019× | 69.16–86.91 |
| [ExLlamaV3 1.7.4](../../benchmarks/receipts/quant/trellis-k4/anchor/wheel/raw.jsonl) | Search and packing, 41,472 tiles | 598.79 ms | 235.22 ms | 2.546× | 2.376–2.703× | 64.66–76.69 |
| ExLlamaV3 1.7.4 | Four experts | 11.174 s | 5.430 s | 2.058× | 2.058–2.093× | 78.84–89.28 |

The [same-run comparison](../../benchmarks/receipts/quant/trellis-k4/anchor/batch/gpu.csv) measures the incremental gain. The [installed wheel](../../benchmarks/receipts/quant/trellis-k4/anchor/wheel/gpu.csv) includes every earlier improvement and had 7.56% upstream and 6.13% candidate batch spread. The [compiler](../../benchmarks/receipts/quant/trellis-k4/anchor/nvcc.log) reported 64 registers, 33,928 shared bytes and no spills. All 60,116 test tiles matched upstream, including the circular decode check. Both full runs matched all 12 stored projections. I also [checked the packed files after reload](expert-shards.md#direct-initialization-through-reload).

Before the full comparison, [direct initialization](../../benchmarks/receipts/quant/trellis-k4/anchor/search/raw.jsonl) won five search pairs, 230.99 vs 234.29 ms. I rejected two alternatives that changed only how traceback reads its decisions. [Reordering groups during the copy](../../benchmarks/receipts/quant/trellis-k4/anchor/plain/trellis_k4.cu) shortened the final traceback loop from 84 to 63 instructions but [lost all five pairs](../../benchmarks/receipts/quant/trellis-k4/anchor/plain/raw.jsonl), 249.67 vs 247.06 ms. [Spreading the writes across shared-memory banks](../../benchmarks/receipts/quant/trellis-k4/anchor/swizzle/trellis_k4.cu) gave [mixed results](../../benchmarks/receipts/quant/trellis-k4/anchor/swizzle/raw.jsonl), 233.55 vs 233.66 ms. Both passed the same tile gates.

### Where the encoder spends time

After direct initialization, the 579 tile searches still took **74.81–75.03%** of CUDA time on the synthetic four-expert batch. Refitting scales took another **15.27–15.48%**. Packing took less than 0.60 ms for the entire batch. I would work on the search and the refits before changing the file format.

| Stage | Median CUDA ms, three profiles | Share of each profile |
|---|---:|---:|
| Tile search, 594,864 tiles | 3,806.49 | 74.81–75.03% |
| Gate/up and down scale refits, including their solves | 779.47 | 15.27–15.48% |
| Feedback loops outside tile search | 229.67 | 4.521–4.523% |
| Three factor builds, including their solves | 92.19 | 1.82–1.83% |
| Packing | 0.59 | .012% |
| Remaining work | 170.36 | 3.33–3.36% |

The search splits into 97,200 scale-selection tiles, 331,776 gate/up tiles and 165,888 down tiles. In the middle profile they took 588, 2,143 and 1,075 ms. Holding all other work fixed, halving search time would speed up this batch by about 1.60×. Even a zero-cost search would leave roughly 1.27 seconds. These calculations apply to the resident batch only.

I ran [one instrumented process](../../benchmarks/receipts/quant/trellis-k4/stages/raw.jsonl) with the same installed K4 library and fixture as the [paired comparison](#three-steps-with-no-choice). On the RTX 5090 Laptop, [340 device samples](../../benchmarks/receipts/quant/trellis-k4/stages/gpu.csv) ranged from 49.28 to 79.34 °C, including startup. I alternated three instrumented batches with two uninstrumented controls (5.041 and 5.094 s) after one warmup. All six matched the aggregate digest of the [12 upstream projections](../../benchmarks/receipts/quant/trellis-k4/baseline/raw.jsonl). I use this run for attribution, not a speed comparison between builds.

The [CPU replay](../../tools/quant/report_k4_stages.py) checks both reference runs, work counts, source files, the timing tree and telemetry. To collect your own profile after [building the library](#reproduce-the-comparison), run `OMP_NUM_THREADS=4 python tools/quant/profile_expert_k4.py ./trellis-k4.so > profile.jsonl`. Add `--pinned` to require the original byte digest on matched hardware and software.

### Transposed costs

Each group of four states reads 16 predecessor costs. Pairing those reads [lost time before](#two-steps-per-loop) because it scattered the writes. I changed the thread order so a warp can write two transposed 8 × 8 matrices with `stmatrix`. Each thread then reads all 16 predecessors with two aligned 128-bit loads. Traceback translates the physical decision index back to the original ring order. The tie rule still uses the logical state number.

| Control | Work | Control median | Transpose median | Ratio | Paired range | Sampled °C |
|---|---|---:|---:|---:|---:|---:|
| [Paired steps](../../benchmarks/receipts/quant/trellis-k4/transpose/batch/raw.jsonl) | Search and packing, 41,472 tiles | 249.25 ms | 234.18 ms | 1.064× | 1.062–1.065× | 58.50–68.75 |
| Paired steps | Four experts | 5.472 s | 5.229 s | 1.046× | 1.046–1.052× | 70.25–86.28 |
| [ExLlamaV3 1.7.4](../../benchmarks/receipts/quant/trellis-k4/transpose/wheel/raw.jsonl) | Search and packing, 41,472 tiles | 597.61 ms | 239.99 ms | 2.490× | 2.422–2.528× | 64.84–75.53 |
| ExLlamaV3 1.7.4 | Four experts | 10.976 s | 5.441 s | 2.017× | 2.017–2.126× | 77.62–88.91 |

The direct comparison stopped at three pairs for search and extended to five for the full batch. Both wheel comparisons ran five pairs. All timed pairs favored the transpose. The [wheel run](../../benchmarks/receipts/quant/trellis-k4/transpose/wheel/gpu.csv) had 9.20% upstream and 8.93% candidate batch spread. Use the [direct comparison](../../benchmarks/receipts/quant/trellis-k4/transpose/batch/gpu.csv) to estimate the incremental gain. Each comparison passed the 60,116-tile equality checks and the full batches matched the independent 12-projection control. The [worker test](expert-shards.md#paired-steps-through-reload) also matched every file and reloaded expert output.

The [compiler](../../benchmarks/receipts/quant/trellis-k4/transpose/nvcc.log) used 64 registers and 33,928 shared bytes. The two-step loop that saves final decisions went from 366 instructions to 345, including four 128-bit shared loads in place of 32 half loads. The compiler also reported 120 bytes of spill stores and 192 bytes of spill loads. In the CUDA 12.8 disassembly the local-memory instructions fell outside the three repeated transition loops.

In a separate [screen](../../benchmarks/receipts/quant/trellis-k4/transpose/search/raw.jsonl), the transpose won five search pairs, 233.74 vs 250.35 ms. I also tried [unsigned comparisons](../../benchmarks/receipts/quant/trellis-k4/transpose/unsigned/trellis_k4.cu) on the nonnegative prefix costs. The instruction count stayed at 235 per two steps there. The [five-pair result](../../benchmarks/receipts/quant/trellis-k4/transpose/unsigned/raw.jsonl) was mixed, 250.13 vs 249.63 ms. I kept the half-precision comparisons.

### Two steps per loop

The encoder alternates between two buffers of state costs. Processing an even position and then an odd one lets each step use a fixed address and lets both share one input load. The second step still waits for the first. This keeps the same half-precision cost updates, tie order and traceback.

| Control | Work | Control median | Paired steps median | Ratio | Five paired ratios, min–max | Sampled °C |
|---|---|---:|---:|---:|---:|---:|
| [Async traceback](../../benchmarks/receipts/quant/trellis-k4/paired/batch/raw.jsonl) | Search and packing, 41,472 tiles | 261.47 ms | 251.45 ms | 1.040× | 1.033–1.044× | 60.91–71.88 |
| Async traceback | Four experts | 5.647 s | 5.498 s | 1.027× | 1.023–1.032× | 72.53–87.28 |
| [ExLlamaV3 1.7.4](../../benchmarks/receipts/quant/trellis-k4/paired/wheel/raw.jsonl) | Search and packing, 41,472 tiles | 594.88 ms | 261.66 ms | 2.273× | 2.206–2.399× | 68.34–77.97 |
| ExLlamaV3 1.7.4 | Four experts | 11.333 s | 5.872 s | 1.930× | 1.930–1.991× | 80.84–89.53 |

The direct comparison won all five batch pairs. The [installed wheel comparison](../../benchmarks/receipts/quant/trellis-k4/paired/wheel/gpu.csv) ran separately. The batch spreads were 8.73% for ExLlamaV3 and 6.83% for paired steps, so use the [same-run control](../../benchmarks/receipts/quant/trellis-k4/paired/batch/gpu.csv) to estimate the incremental gain. The [compiler](../../benchmarks/receipts/quant/trellis-k4/paired/nvcc.log) reported 64 registers, 33,928 shared bytes and four spill bytes in each direction.

I also tested a [different layout for the state costs](../../benchmarks/receipts/quant/trellis-k4/paired/layout/trellis_k4.cu). Pairing two predecessor reads required scattering the updated states across four stores. It [lost all five search pairs](../../benchmarks/receipts/quant/trellis-k4/paired/layout/raw.jsonl), 261.37 vs 259.04 ms at 58.09–69.97 °C. I kept the original layout. The [paired-step screen](../../benchmarks/receipts/quant/trellis-k4/paired/search/raw.jsonl) took 250.86 vs 259.08 ms over five pairs at 58.03–69.00 °C. All four runs matched the same 60,116 upstream tiles across 13 test cases. The two full-batch tests also matched the independent projection hashes. Each run sampled temperature every 100 ms.

### Moving traceback into shared memory

Each chosen predecessor determines the address of the next decision. The grouped kernel followed 128 links to find the starting state, then 256 links to reconstruct the ring. It fetched a single byte from global memory for each link. The new kernel fetches four complete rows of decisions at once. While one thread follows those links in shared memory, the block fetches the next four rows into a second buffer. Finally, 256 threads write the codes and decoded values in parallel. This trades more bytes read for fewer dependent global loads.

| Control | Work | Control median | Async traceback median | Ratio | Five paired ratios, min–max | Sampled °C |
|---|---|---:|---:|---:|---:|---:|
| [Grouped K4](../../benchmarks/receipts/quant/trellis-k4/trace/batch/raw.jsonl) | Search and packing, 41,472 tiles | 270.2 ms | 260.8 ms | 1.036× | 1.033–1.048× | 59.19–70.75 |
| Grouped K4 | Four experts | 5.835 s | 5.721 s | 1.020× | 1.002–1.043× | 72.84–87.31 |
| [ExLlamaV3 1.7.4](../../benchmarks/receipts/quant/trellis-k4/trace/wheel/raw.jsonl) | Search and packing, 41,472 tiles | 594.5 ms | 269.8 ms | 2.204× | 2.150–2.301× | 67.09–77.53 |
| ExLlamaV3 1.7.4 | Four experts | 11.226 s | 5.958 s | 1.884× | 1.884–1.922× | 80.75–89.12 |

I used the same inputs and timing rule [described below](#what-i-measured), with 100 ms temperature samples. Async traceback won all five full-batch pairs against grouped K4. The smallest gain was 0.16%, and the candidate's range was 6.01% of its median. Use the [paired measurements](../../benchmarks/receipts/quant/trellis-k4/trace/batch/gpu.csv) for the incremental change. The [ExLlama comparison](../../benchmarks/receipts/quant/trellis-k4/trace/wheel/gpu.csv) ran separately with the new encoder installed from a wheel.

I also tried [staging eight rows synchronously](../../benchmarks/receipts/quant/trellis-k4/trace/staged/trellis_k4.cu). In three search pairs it took [262.0 vs 268.1 ms](../../benchmarks/receipts/quant/trellis-k4/trace/staged/raw.jsonl) at 56.34–68.44 °C. The [compiler](../../benchmarks/receipts/quant/trellis-k4/trace/staged/nvcc.log) reported 72 bytes each of spill loads and stores. In a separate three-pair screen, the double buffer took [258.5 vs 268.1 ms](../../benchmarks/receipts/quant/trellis-k4/trace/search/raw.jsonl) at 56.94–68.56 °C. It used [64 registers, 33,928 bytes of shared memory and no spills](../../benchmarks/receipts/quant/trellis-k4/trace/nvcc.log). I took only the double buffer to the full batch comparison.

### Sharing predecessor reads

Each thread used to update two pairs of states 2,048 positions apart. I moved the two pairs next to each other. Four adjacent states share the same 16 predecessors, so one load now supplies both `half2` comparisons. Each thread writes its four decisions as a single 16-bit word. The order of candidates, half-precision arithmetic, circular traceback and output layout stay the same. The [compiler log](../../benchmarks/receipts/quant/trellis-k4/grouped/nvcc.log) shows 64 registers per thread, 17,028 bytes of shared memory and no spills.

In a [separate profile of the previous kernel](https://github.com/avifenesh/drinkme/blob/4e9f6e42ca801a69eff882ce5431d258a2aa733e/docs/expert-shards.md#keeping-the-batches-fixed), tile search accounted for about 80% of GPU time. Keep the numerical batch fixed when splitting work: changing it can change the matrix reductions **before** search.

## What I measured

December 16, 2026. One GPU, 82 SMs. After one warmup per arm, I alternated the order of the two paths for three pairs, extending to five when the range divided by the median exceeded 0.5% or the gap was within twice the sum of the spreads. Each full batch comparison triggered the spread rule. Timings include synchronization and packing. Fixture construction and the independent byte checks run outside the timers.

| Control | Work | Control median | Grouped K4 median | Ratio | Five paired ratios, min–max | Sampled °C |
|---|---|---:|---:|---:|---:|---:|
| [ExLlamaV3](../../benchmarks/receipts/quant/trellis-k4/grouped/wheel/raw.jsonl) | Search, reconstruction and packing, 41,472 tiles | 588.4 ms | 279.8 ms | 2.10× | 2.09–2.23× | 60.41–72.97 |
| ExLlamaV3 | Four experts, including feedback and refits | 11.19 s | 6.07 s | 1.84× | 1.83–1.88× | 77.19–88.66 |
| [Previous K4](../../benchmarks/receipts/quant/trellis-k4/grouped/batch/raw.jsonl) | Same 41,472 tiles | 314.4 ms | 269.3 ms | 1.17× | 1.16–1.17× | 58.53–69.94 |
| Previous K4 | Same four experts | 6.56 s | 5.92 s | 1.11× | 1.09–1.13× | 72.41–87.34 |

These are two independent interleaved comparisons. The [installed wheel vs upstream](../../benchmarks/receipts/quant/trellis-k4/grouped/wheel/gpu.csv) had 7.9% batch spread on both arms. The [direct comparison with previous K4](../../benchmarks/receipts/quant/trellis-k4/grouped/batch/gpu.csv) had 2.8% and 4.6% spread, respectively. The earlier [three-pair tile screen](../../benchmarks/receipts/quant/trellis-k4/grouped/search/raw.jsonl) measured 313.2 vs 268.3 ms at 55.91–65.19 °C. The [original run](../../benchmarks/receipts/quant/trellis-k4/wheel/raw.jsonl) measured 11.42 vs 7.13 s over five pairs at 78.56–90.25 °C. For the incremental gain, use the two arms from the same run. Both upstream and grouped workspaces were live in the wheel test, with 5,507,671,552 peak PyTorch tensor bytes. K4 history alone took 42,991,616 bytes per stream, half of the reference history for the same 82 blocks.

The fixture used `H=4608`, `I=2304`, 2,048 shared prior rows and 0, 39, 243 and 891 routed rows. Each batch made 579 search calls covering **594,864 tiles**. In three [separate reference profiles](../../benchmarks/receipts/quant/trellis-k4/baseline/raw.jsonl), search took 88.53–88.70% of CUDA time: 97,200 tiles for global scale selection, 331,776 for the two-sided gate/up wavefront and 165,888 for the down projection. Packing alone took about 1 ms per batch. The earlier profile ran at much lower clocks, so I used only its stage fractions and byte signatures in this comparison.

The [checker](../../tools/quant/compare_trellis_k4.py) compared 60,116 K4 tiles across 13 cases, including ties, the edges of a block wave and another stream. It reconstructed every 16-bit circular window from the packed words and checked the decoded floats. It also matched the reference on smaller batches at `(gate/up, down)` rates `(3.5, 4)`, `(4, 3.5)` and `(3.5, 3.5)`. The fractional search itself still runs upstream. These checks cover the listed fixtures, not arbitrary checkpoints or other GPU architectures.

Reference: [ExLlamaV3 1.7.4](https://github.com/turboderp-org/exllamav3/tree/813d9d3f13379770e260b9178a465fcb75ddf6fc), [MIT license](../../myron/quant/EXLLAMAV3-LICENSE.txt).
