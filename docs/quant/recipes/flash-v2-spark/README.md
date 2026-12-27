# Mistral 5 Flash v2 on Two NVIDIA DGX Sparks (GB10 SM121)

Complete reproducible stack for quantizing, exporting, and serving `mistralai/NemoChonk-Flash-422B-A24B-Preview` (`revision 5941d164b2d55751022d52304750b9878eafac29`) on two NVIDIA DGX Sparks linked by dual-rail 200GbE RoCE.

## Base Upstream Revisions

- `NVIDIA/hyperflare-inference`: `4264e26`
- `local-inference-lab/hyperflare-recipes`: `47494bda` (apply `patches/0001..0015*.patch` cleanly with `git am`)
- `local-inference-lab/flashinfer` (`b12x`): `94cd1e3c7` (apply `b12x-patches/`)
- Checkpoint: [`Avifenesh/NemoChonk-Flash-422B-A24B-Preview-Myron-v2-Spark-TP2`](https://huggingface.co/Avifenesh/NemoChonk-Flash-422B-A24B-Preview-Myron-v2-Spark-TP2) (`190.64 GiB`, format `myron.flash.mxfp4.2`)

## What the Rebased Patch Series Contains

### `hyperflare-recipes` (`patches/0001..0015*.patch`)

1. `0001`–`0002`: Dec 23 GB10 Spark optimizations (`01-balanced50` + `02-spark`: 8 `assets/gb10*.cu` kernels, `compact.py`, `compact_matrix.py`, `exact_mx.py`, `gb10.py`, `gdp_projection.py`, `gdp_window.py`, `index_score.py`, `packed_head.py`, `paged_prefill.py`, `row_prefill.py`, `split_draft.py`, `bf16_proposal.py`).
2. `0003`: Myron v2 (`myron.flash.mxfp4.2`) loader: zero-fallback E8M0 scale decoding (`overflow_rows`/`overflow_high`) and per-module OCP MXFP8 dense tensors.
3. `0004`: Upstream PR #743 — ABI-15 RoCE fused mHC norm and scoped `ScratchArena`.
4. `0005`: Upstream PR #755 — `--dual-nvfp4-decode` (FP4 decode projections alongside BF16 prefill) and `--lm-head-quantization mxfp8|nvfp4`.
5. `0006`–`0011`: GB10 compatibility fixes: `close()` attribute guards, `row_prefill` packed-prefill guard, Myron v2 overflow scale VRAM accounting, `mtp_prefill_cap` alignment with `absorb_capacities`, `GDPWindow` `short.config.block_c` argument, and shared BF16 GDP scratch allocation under `--dual-nvfp4-decode`.
6. `0012`: Extend `--dual-nvfp4-decode` with NVFP4 MTP dense projections and bit-exact lossless BF12+CSR (`BF12CSRProjection`) on all 12 Sparse MQA `qkv_proj`/`wo` projections.
7. `0013`–`0015`: Core 4 (`nsys`-guided) — enable `ordered_up`/`sparse_ordered` (`gb10_order.cu` + `compact.py`) at `M=24, 36, 48`, pair `--screened-bf16-proposals` (`PackedReadout`/`SplitProposal`) as `draft_head` with MXFP8 target `lm_head`, gate NVFP4 MTP dense conversion on `--draft-head-quantization nvfp4` (so Core 2, Core 3, and Core 4 are all reproducible from the same patch stack), and size `vocabulary_runtime` gather capacity for full speculative rows.

### `flashinfer/experimental/b12x` (`b12x-patches/`)

1. Copy `_gb10_lt.py` to `b12x/gemm/bf16_gemv/_gb10_lt.py` and wire `select(query, resolved, _torch_projection)` in `b12x/gemm/bf16_gemv/_preparation.py` (`materialize()` when `backend == "torch"`).
2. In `b12x/attention/varlen/api.py`: accept `torch.SymInt` plan handles and `max_seqlen_q`/`max_seqlen_k` during AOT fake tracing (fixes Pixtral Vision AOT export).
3. In `b12x/gemm/bf12_csr_gemv/_weight.py`: allow TP2-padded `csr_col_val` (`nnz <= cap_nnz`, slicing `csr_col_val[:nnz]`).

## GB10 Unified-Memory Safety Settings

On GB10 unified memory (`121 GiB` usable per Spark), set in `config.toml` and environment before export or serving:

```toml
[memory]
reserve = "4G" # 6G for BF12 Core 1; 4G for Dual-NVFP4 Core 2
```

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.5
# Run workers under systemd-run --user --scope -p MemoryHigh=110G -p MemoryMax=115G -p MemorySwapMax=0
```

## Export Commands

### Core 1 (Lossless BF12 `lm_head`, MTP `k=3`)

```bash
flare export --checkpoint /path/to/checkpoint-v2-tp2 \
  --recipe mistral5 --max-concurrency 8 --image-concurrency 2 \
  --packed-prefill --mixed-prefill --mtp-draft-tokens 3 \
  --prefill-chunk-size 4096 --autotune-effort off --no-compile
```

### Core 2 (Hardware-Ceiling: Dual-NVFP4 Decode + MXFP8 `lm_head` + MTP `k=5` + 427 Autotuned GB10 Kernels)

```bash
flare export --checkpoint /path/to/checkpoint-v2-tp2 \
  --recipe mistral5 --max-concurrency 8 --image-concurrency 2 \
  --packed-prefill --mixed-prefill --mtp-draft-tokens 5 \
  --dual-nvfp4-decode --lm-head-quantization mxfp8 \
  --prefill-chunk-size 4096 --autotune-effort default --no-compile
```

### Core 4 (Super-Ceiling: Dual-NVFP4 Decode + MXFP8 Target `lm_head` + Screened Exact-BF16 MTP Draft Head + `ordered_up` `M=24,36,48`, serve with `--memory-limit=-2G` for full 1M KV)

```bash
flare export --checkpoint /path/to/checkpoint-v2-tp2 \
  --recipe mistral5 --max-concurrency 8 --image-concurrency 2 \
  --packed-prefill --mixed-prefill --mtp-draft-tokens 5 \
  --dual-nvfp4-decode --lm-head-quantization mxfp8 --screened-bf16-proposals \
  --prefill-chunk-size 4096 --autotune-effort default --no-compile
```

## Measured 2-Spark Results (3-Trial Medians, Vision + c=8 + 1M DCP=2 Enabled)

| Workload | Core 1 (BF12, k=3) | Core 2 Adaptive / Fixed (k=5) | Core 3 Adaptive / Fixed (k=5) | **Core 4 Adaptive / Fixed (k=5, Screened BF16 MTP + `ordered_up`)** |
| --- | ---: | ---: | ---: | ---: |
| Short reasoning (`<=192` tok) | `40.33` (best `41.41`) | `50.22` (`50.29`) / `42.49` | `47.74` / `44.89` | **`52.20` (best `53.84`)** / `48.79` (`52.23`) |
| 10K context (`10,362` tok) | `43.65` (`4.58s` TTFT) | `52.68` (`54.36`) / `52.76` | `51.81` / `50.12` | **`53.07` (best `57.03`)** / **`53.82`** (`4.48s` TTFT) |
| `c=1` per-user | `40.62` | `52.14` / `52.77` | `51.32` / `55.61` | **`63.45` (`60.27` med / `60.32` best agg)** / `58.43` |
| `c=2` per-user / agg | `36.16` / `69.20` | `47.32` / `66.68` | `39.65` / `62.57` | **`47.08` / `85.73` (best `86.15`)** / `63.34` |
| `c=4` per-user / agg | `31.15` / `97.68` | `32.95` / `99.74` (`110.99` fix) | `32.08` / `90.24` (`98.12` fix) | `30.34` / `94.16` (`106.52` fix) |
| `c=8` per-user / agg | `23.83` / `123.05` | `27.46` / `149.87` (**`166.22`**, best **`171.18`** fix) | `26.24` / `163.40` (`170.40`) | `23.10` / `144.36` (`165.48`, best `167.30` fix) |
| **1M context needle** | PASS `30.78 tok/s` (`562.3s`) | **PASS `47.19 tok/s`** (`483.5s`) | **PASS `45.59 tok/s`** (**`455.02s`**) | **PASS `29.58 tok/s`** (`455.21s` TTFT, `1,008,059` tok) |
| Warmed GPU step (`roofline-gb10.json`) | `b1_w1` `49.36 ms`, `b1_w4` `68.07 ms` | `b1_w4` `55.96 ms`, `b1_w6` `68.47 ms` | **`b1_w1` `35.58 ms` (`92.1%` read / `94.8%` memcpy)**, `b8_w6` **`200.51` GPU tok/s** | **`b1_w4` `53.34 ms` (`1,190` rnds)**, **`b1_w6` `63.87 ms` (`1,425` rnds)**, **`b2_w4` `64.90 ms` (`91.72` GPU tok/s)**, `b8_w6` `199.85` GPU tok/s |
