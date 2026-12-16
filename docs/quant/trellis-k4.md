# Faster four-bit EXL3 expert encoding on SM120

On an RTX 5090 Laptop GPU, I encoded four synthetic SwiGLU experts in **6.07 seconds** with the optional K4 search, down from **11.19 seconds** with ExLlamaV3 1.7.4. That is 1.84× the throughput across five paired runs at 77.19–88.66 °C. The stored weights and scales matched on all 12 projections. This measures the encoder on resident inputs. The [30-minute target](https://github.com/avifenesh/drinkme/issues/1) also includes calibration, I/O, replay, export and verification.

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
python scripts/report_k4_search.py
```

To isolate the latest change, build the [previous K4 source](https://github.com/avifenesh/drinkme/blob/87731e9098412263181f3d2a443946b59ace2bb0/src/drinkme/trellis_k4.cu) from a Git checkout containing that commit. The first library is the control. The second is the current build from above.

```bash
git show 87731e9098412263181f3d2a443946b59ace2bb0:src/drinkme/trellis_k4.cu > previous.cu
nvcc -O3 -std=c++17 -ccbin g++-13 -arch=sm_120 -Xcompiler=-fPIC \
  --shared --cudart shared previous.cu -o previous.so
OMP_NUM_THREADS=4 python scripts/compare_k4_search.py ./previous.so ./trellis-k4.so --batch > grouped.jsonl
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

### Sharing predecessor reads

Each thread used to update two pairs of states 2,048 positions apart. I moved the two pairs next to each other. Four adjacent states share the same 16 predecessors, so one load now supplies both `half2` comparisons. Each thread writes its four decisions as a single 16-bit word. The order of candidates, half-precision arithmetic, circular traceback and output layout stay the same. The [compiler log](../results/trellis-k4/grouped/nvcc.log) shows 64 registers per thread, 17,028 bytes of shared memory and no spills.

In a [separate profile of the previous kernel](https://github.com/avifenesh/drinkme/blob/4e9f6e42ca801a69eff882ce5431d258a2aa733e/docs/expert-shards.md#keeping-the-batches-fixed), tile search accounted for about 80% of GPU time. Keep the numerical batch fixed when splitting work: changing it can change the matrix reductions **before** search.

## What I measured

December 16, 2026. One GPU, 82 SMs. After one warmup per arm, I alternated the order of the two paths for three pairs, extending to five when the range divided by the median exceeded 0.5% or the gap was within twice the sum of the spreads. Each comparison triggered the spread rule. Timings include synchronization and packing. Fixture construction and the independent byte checks run outside the timers.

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
