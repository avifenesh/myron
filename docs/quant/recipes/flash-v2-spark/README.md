# Mistral 5 Flash v2 on Two NVIDIA DGX Sparks (GB10 SM121)

Complete reproducible stack for quantizing, exporting, and serving `mistralai/NemoChonk-Flash-422B-A24B-Preview` (`revision 5941d164b2d55751022d52304750b9878eafac29`) on two NVIDIA DGX Sparks linked by dual-rail 200GbE RoCE.

## Base Upstream Revisions

- `NVIDIA/hyperflare-inference`: `4264e26`
- `local-inference-lab/hyperflare-recipes`: `47494bda` (apply `patches/0001..0011*.patch` cleanly with `git am`)
- `local-inference-lab/flashinfer` (`b12x`): `94cd1e3c7` (apply `b12x-patches/`)
- Checkpoint: [`Avifenesh/NemoChonk-Flash-422B-A24B-Preview-Myron-v2-Spark-TP2`](https://huggingface.co/Avifenesh/NemoChonk-Flash-422B-A24B-Preview-Myron-v2-Spark-TP2) (`190.64 GiB`, format `myron.flash.mxfp4.2`)

## What the Rebased Patch Series Contains

### `hyperflare-recipes` (`patches/0001..0011*.patch`)

1. `0001`–`0002`: Dec 23 GB10 Spark optimizations (`01-balanced50` + `02-spark`: 8 `assets/gb10*.cu` kernels, `compact.py`, `compact_matrix.py`, `exact_mx.py`, `gb10.py`, `gdp_projection.py`, `gdp_window.py`, `index_score.py`, `packed_head.py`, `paged_prefill.py`, `row_prefill.py`, `split_draft.py`, `bf16_proposal.py`).
2. `0003`: Myron v2 (`myron.flash.mxfp4.2`) loader: zero-fallback E8M0 scale decoding (`overflow_rows`/`overflow_high`) and per-module OCP MXFP8 dense tensors.
3. `0004`: Upstream PR #743 — ABI-15 RoCE fused mHC norm and scoped `ScratchArena`.
4. `0005`: Upstream PR #755 — `--dual-nvfp4-decode` (FP4 decode projections alongside BF16 prefill) and `--lm-head-quantization mxfp8|nvfp4`.
5. `0006`–`0011`: GB10 compatibility fixes: `close()` attribute guards, `row_prefill` packed-prefill guard, Myron v2 overflow scale VRAM accounting, `mtp_prefill_cap` alignment with `absorb_capacities`, `GDPWindow` `short.config.block_c` argument, and shared BF16 GDP scratch allocation under `--dual-nvfp4-decode`.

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

## Measured 2-Spark Results (3-Trial Medians, Vision + c=8 + 1M DCP=2 Enabled)

| Workload | Core 1 (BF12, k=3) | Core 2 Adaptive (k=5) | Core 2 Fixed (k=5, throughput) |
| --- | ---: | ---: | ---: |
| Short reasoning (`<=192` tok) | `40.33` (best `41.41`) | **`50.22`** (best **`50.29`**) | `42.49` |
| 10K context (`10,362` tok) | `43.65` (`4.58s` TTFT) | **`52.68`** (best **`54.36`**, `4.46s` TTFT) | — |
| `c=1` per-user | `40.62` | `52.14` | **`52.77`** |
| `c=2` per-user | `36.16` | **`47.32`** | — |
| `c=4` per-user / agg | `31.15` / `97.68` | `32.95` / `99.74` (best `114.66`) | **`33.94`** / **`110.99`** |
| `c=8` per-user / agg | `23.83` / `123.05` | **`27.46`** / `149.87` | `26.80` / **`166.22`** (best **`171.18`**, GPU **`207.3`**) |
| **1M context (`1,005,302` tok) needle** | PASS `30.78 tok/s` (`562.3s`) | **PASS `47.19 tok/s` (`483.5s`)** | — |
| Plain `width=1` step | `49.92 ms` | **`35.32 ms`** (`95.3%` of `236.7 GB/s` GB10 read ceiling) | `35.32 ms` |
