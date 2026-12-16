# Faster four-bit EXL3 expert encoding on SM120

On an RTX 5090 Laptop GPU, I encoded four synthetic SwiGLU experts in **7.13 seconds** with the optional K4 search, down from **11.42 seconds** with ExLlamaV3 1.7.4. The stored weights and scales matched on all 12 projections. This measures the encoder on resident inputs. The [30-minute target](https://github.com/avifenesh/drinkme/issues/1) also includes calibration, I/O, replay, export and verification.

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

To check the recorded run on CPU with only Python 3.10+:

```bash
r=results/trellis-k4
python scripts/report_trellis_k4.py "$r/wheel/raw.jsonl" \
  --baseline "$r/baseline/raw.jsonl" --telemetry "$r/wheel/gpu.csv"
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

## What I measured

December 16, 2026. One GPU, 82 SMs. After one warmup per arm, I alternated the order of the two paths for three pairs, extending to five when the range divided by the median exceeded 0.5% or the gap was within twice the sum of the spreads. Each comparison triggered the spread rule. Timings include synchronization and packing. Fixture construction and the independent byte checks run outside the timers.

| Work | ExLlamaV3 median | K4 median | Ratio of medians | Range across five paired ratios |
|---|---:|---:|---:|---:|
| Search, reconstruction and packing, 41,472 tiles | 591.6 ms | 324.0 ms | 1.83× | 1.80–1.90× |
| Four experts, including feedback and refits | 11.42 s | 7.13 s | 1.60× | 1.60–1.66× |

Both batch times rose during the run. The [250 ms samples](../results/trellis-k4/wheel/gpu.csv) ranged from 78.56 to 90.25 °C during timed batches. The range divided by the median was 10.4% for each arm. Both workspaces were live during the comparison, with 5,507,671,552 peak PyTorch tensor bytes. K4 history alone took 42,991,616 bytes per stream, half of the reference history for the same 82 blocks.

The [paired run](../results/trellis-k4/wheel/raw.jsonl) used `H=4608`, `I=2304`, 2,048 shared prior rows and 0, 39, 243 and 891 routed rows. Each batch made 579 search calls covering **594,864 tiles**. In three [separate reference profiles](../results/trellis-k4/baseline/raw.jsonl), search took 88.53–88.70% of CUDA time: 97,200 tiles for global scale selection, 331,776 for the two-sided gate/up wavefront and 165,888 for the down projection. Packing alone took about 1 ms per batch. The earlier profile ran at much lower clocks, so I used only its stage fractions and byte signatures in this comparison.

The [checker](../scripts/compare_trellis_k4.py) compared 60,116 K4 tiles across 13 cases, including ties, the edges of a block wave and another stream. It reconstructed every 16-bit circular window from the packed words and checked the decoded floats. It also matched the reference on smaller batches at `(gate/up, down)` rates `(3.5, 4)`, `(4, 3.5)` and `(3.5, 3.5)`. The fractional search itself still runs upstream. These checks cover the listed fixtures, not arbitrary checkpoints or other GPU architectures.

Reference: [ExLlamaV3 1.7.4](https://github.com/turboderp-org/exllamav3/tree/813d9d3f13379770e260b9178a465fcb75ddf6fc), [MIT license](../src/drinkme/EXLLAMAV3-LICENSE.txt).
