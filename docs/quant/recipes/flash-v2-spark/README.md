# Mistral 5 Flash v2 on Two NVIDIA GB10 Systems (DGX Spark & Lenovo PGX, SM121)

Complete reproducible stack for quantizing, exporting, and serving `mistralai/NemoChonk-Flash-422B-A24B-Preview` (`revision 5941d164b2d55751022d52304750b9878eafac29`) across two 128 GB NVIDIA GB10 Grace Blackwell (`SM121`) systems linked by 200GbE RoCE. The same build runs on NVIDIA DGX Spark and OEM GB10 workstations with ConnectX-7 200GbE QSFP ports, including Lenovo ThinkStation PGX.

## Base Upstream Revisions

- `NVIDIA/hyperflare-inference`: `4264e26` (`4264e26a59b5caa3ae2aa060593dd0df33880ec1`)
- `local-inference-lab/hyperflare-blackwell-recipes`: `47494bda` (`47494bda96d2388df0e2592bbbdd2e01553aed95`, apply `patches/0001..0015*.patch`)
- `local-inference-lab/flashinfer` (`b12x`): `94cd1e3c7` (`94cd1e3c7668ce6a44485860697865ec861efbd6`, apply `b12x-patches/0001..0003*.patch`)
- Checkpoint: [`Avifenesh/NemoChonk-Flash-422B-A24B-Preview-Myron-v2-Spark-TP2`](https://huggingface.co/Avifenesh/NemoChonk-Flash-422B-A24B-Preview-Myron-v2-Spark-TP2) (`190.64 GiB`, format `myron.flash.mxfp4.2`)

## Apply Patches on Both Ranks

Run the same patch steps on both GB10 hosts so both ranks share identical Python and kernel sources.

### 1. `local-inference-lab/flashinfer` (`b12x-patches/0001..0003*.patch`)

```bash
git checkout 94cd1e3c7668ce6a44485860697865ec861efbd6
for p in /path/to/myron/docs/quant/recipes/flash-v2-spark/b12x-patches/00*.patch; do
  git apply --check "$p"
  git apply "$p"
done
```

What the three `b12x` patches add:

1. `0001`: Installs `_gb10_lt.py` at `flashinfer/experimental/b12x/gemm/bf16_gemv/_gb10_lt.py` and wires `select(query, resolved, _torch_projection)` into `materialize()` when `backend == "torch"` for workspace-free GB10 `cuBLASLt` BF16 projections.
2. `0002`: Allows symbolic `torch.SymInt` plan handles and sequence bounds in `b12x/attention/varlen` fake tracing so Pixtral Vision AOT export succeeds (`local-inference-lab/flashinfer#794`).
3. `0003`: Accepts zero-padded trailing `csr_col_val` capacity (`0 <= csr_row_ptr[-1] <= csr_col_val.numel()`) in `b12x/gemm/bf12_csr_gemv/_weight.py` for TP2 cross-rank shape parity (merged upstream after `94cd1e3c7` in [`local-inference-lab/flashinfer#805`](https://github.com/local-inference-lab/flashinfer/pull/805)).

### 2. `local-inference-lab/hyperflare-blackwell-recipes` (`patches/0001..0015*.patch`)

```bash
git checkout 47494bda96d2388df0e2592bbbdd2e01553aed95
git am /path/to/myron/docs/quant/recipes/flash-v2-spark/patches/00*.patch
```

What the 15-patch series contains:

1. `0001` to `0002`: GB10 Spark kernels and modules (`8` `assets/gb10*.cu` kernels, `compact.py`, `compact_matrix.py`, `exact_mx.py`, `gb10.py`, `gdp_projection.py`, `gdp_window.py`, `index_score.py`, `packed_head.py`, `paged_prefill.py`, `row_prefill.py`, `split_draft.py`, `bf16_proposal.py`).
2. `0003`: Myron v2 (`myron.flash.mxfp4.2`) checkpoint loader with zero-fallback E8M0 scale decoding (`overflow_rows`/`overflow_high`) and per-module OCP MXFP8 dense tensors.
3. `0004`: Upstream PR #743 restoring ABI-15 RoCE fused mHC norm and scoped `ScratchArena`.
4. `0005`: Upstream PR #755 adding `--dual-nvfp4-decode` (FP4 decode projections alongside BF16 prefill) and `--lm-head-quantization mxfp8|nvfp4`.
5. `0006` to `0011`: GB10 compatibility fixes: `close()` attribute guards, `row_prefill` packed-prefill guard, Myron v2 overflow scale VRAM accounting, `mtp_prefill_cap` alignment with `absorb_capacities`, `GDPWindow` `short.config.block_c` argument, and shared BF16 GDP scratch allocation under `--dual-nvfp4-decode`.
6. `0012`: Extends `--dual-nvfp4-decode` with NVFP4 MTP dense projections and bit-exact lossless BF12+CSR (`BF12CSRProjection`) on all 12 Sparse MQA `qkv_proj`/`wo` projections.
7. `0013` to `0015`: Core 4 optimizations enabling `ordered_up`/`sparse_ordered` (`gb10_order.cu` + `compact.py`) at `M=24, 36, 48`, pairing `--screened-bf16-proposals` (`PackedReadout`/`SplitProposal`) as `draft_head` with MXFP8 target `lm_head`, sizing `vocabulary_runtime` gather capacity for full speculative rows, and gating NVFP4 MTP dense conversion on `--draft-head-quantization nvfp4 and not screened_bf16_proposals` so Core 1, Core 2, Core 3, and Core 4 all build from one tree.

## RoCE Interconnect, Unified Memory, and Common GB10 Pitfalls

### Why a 2x GB10 pair drops to ~25 tok/s when misconfigured

Single-stream `width=1` decode without MTP speculation reads ~`7.97 GB` per rank against GB10's `234.27 GB/s` sustained LPDDR5X read ceiling (`35.32 to 35.58 ms/step` = `28.1 to 28.3 GPU tok/s`, or ~`25 to 27 tok/s` end-to-end on Dual-NVFP4, and `49.36 ms/step` = `20.26 GPU tok/s` on BF12 Core 1). Reaching `52 to 63.45 tok/s` single-stream requires all three items below:

1. **Bind TP2 traffic to the 200GbE QSFP RoCE ports (`MTU 9000`), never the 10GbE RJ-45 NIC.** DGX Spark and Lenovo ThinkStation PGX ship with both onboard 10GbE RJ-45 Ethernet and two 200GbE ConnectX-7 QSFP ports. Each decode step runs 104 cross-node all-reduces. If `--rendezvous`, `GLOO_SOCKET_IFNAME`, or `NCCL_SOCKET_IFNAME` resolves over the 10GbE management port or falls back to TCP sockets without RoCE, all-reduce latency limits decode to the mid-20s tok/s. Verify `MTU 9000` (`ip -br link`) and active RoCE HCAs (`ibdev2netdev`), pass rank 0's 200GbE QSFP IP to `--rendezvous`, and pin the 200GbE interface names explicitly (`export GLOO_SOCKET_IFNAME=<qsfp_if0> NCCL_SOCKET_IFNAME=<qsfp_if0>`).
2. **Export and serve with 5-token MTP speculation (`--mtp-draft-tokens 5`) and `--dual-nvfp4-decode --lm-head-quantization mxfp8`.** Add `--screened-bf16-proposals` (Core 4) for peak `c=1..2` speed, and keep `--autotune-effort default` so all 427 GB10 kernel shapes tune during export.
3. **Reserve unified memory and block swap.** On GB10 unified memory (`121 GiB` usable per host), set in Hyperflare's `config.toml` and your shell before export or serving:

```toml
[memory]
reserve = "4G" # 6G for BF12 Core 1; 4G for Dual-NVFP4 Core 2/3/4
```

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.5
# Launch export and serve workers inside a swap-disabled cgroup scope:
# systemd-run --user --scope -p MemoryHigh=110G -p MemoryMax=115G -p MemorySwapMax=0 -- <cmd>
```

### Driver `595.112.07` 44-bit Portable-VA Check During Export (`hyperflare-inference#1556`)

On Linux GB10 hosts running driver `595.112.07` (`CUDA 13.2`), CUPTI or `cuBLASLt` can place a scratch allocation near `0xf7fdeec00000` (`~248 TiB`), causing `flare export` to fail at `Scan and copy reachable storage` with:

```text
RuntimeError: retained device allocation "external-0" ... exceeds the 44-bit virtual address limit (ends at 0x100000000000)
```

Workaround (reported in [`avifenesh/myron#19`](https://github.com/avifenesh/myron/issues/19), upstream [`NVIDIA/hyperflare-inference#1556`](https://github.com/NVIDIA/hyperflare-inference/issues/1556)): set `CoreStorage.DEVICE_BASE = 0xF0000000000` (`15 TiB`) in `ignition/preparation/core_storage.py` on both hosts before exporting so `15 TiB + 2 * 1 TiB > 16 TiB` skips the Windows WDDM 44-bit portable-VA cap on Linux, and delete any leftover `.flare-export-*` staging directory from the aborted attempt before retrying.

## Two-Rank TP2 Export Commands

Start the rank-1 worker first on host 1, then run `flare export` on host 0 using host 0's 200GbE QSFP address (`RANK0_ROCE_IP`).

### Rank 1 Participant (Host 1, Same for All Cores)

```bash
flare join "${RANK0_ROCE_IP}:29630" \
  --ranks 2 --rank 1 --gpu 0
```

### Rank 0 Export (Host 0)

#### Core 1 (Lossless BF12 `lm_head`, MTP `k=3`)

```bash
flare export /path/to/checkpoint-v2-tp2 \
  --recipe mistral5 --ranks 2 --rendezvous "${RANK0_ROCE_IP}:29630" --gpus 0 \
  --max-concurrency 8 --image-concurrency 2 \
  --packed-prefill --mixed-prefill --mtp-draft-tokens 3 \
  --prefill-chunk-size 4096 --autotune-effort off --no-compile
```

#### Core 2 (Dual-NVFP4 Decode + MXFP8 `lm_head` + MXFP8 MTP `k=5` + 427 Autotuned GB10 Kernels)

```bash
flare export /path/to/checkpoint-v2-tp2 \
  --recipe mistral5 --ranks 2 --rendezvous "${RANK0_ROCE_IP}:29630" --gpus 0 \
  --max-concurrency 8 --image-concurrency 2 \
  --packed-prefill --mixed-prefill --mtp-draft-tokens 5 \
  --dual-nvfp4-decode --lm-head-quantization mxfp8 \
  --prefill-chunk-size 4096 --autotune-effort default --no-compile
```

#### Core 3 (Core 2 + NVFP4 MTP Dense Projections & Draft Head)

```bash
flare export /path/to/checkpoint-v2-tp2 \
  --recipe mistral5 --ranks 2 --rendezvous "${RANK0_ROCE_IP}:29630" --gpus 0 \
  --max-concurrency 8 --image-concurrency 2 \
  --packed-prefill --mixed-prefill --mtp-draft-tokens 5 \
  --dual-nvfp4-decode --lm-head-quantization mxfp8 --draft-head-quantization nvfp4 \
  --prefill-chunk-size 4096 --autotune-effort default --no-compile
```

#### Core 4 (Recommended for `c=1..2`: Core 2 + Screened Exact-BF16 MTP Draft Head + `ordered_up` `M=24,36,48`)

```bash
flare export /path/to/checkpoint-v2-tp2 \
  --recipe mistral5 --ranks 2 --rendezvous "${RANK0_ROCE_IP}:29630" --gpus 0 \
  --max-concurrency 8 --image-concurrency 2 \
  --packed-prefill --mixed-prefill --mtp-draft-tokens 5 \
  --dual-nvfp4-decode --lm-head-quantization mxfp8 --screened-bf16-proposals \
  --prefill-chunk-size 4096 --autotune-effort default --no-compile
```

## Two-Rank TP2 Serve Commands

Stage or sync the exported core directory (`EXPORTED_CORE`) onto local NVMe on both hosts, then launch `flare run` on rank 0 (`--rank 0`) and rank 1 (`--rank 1`) with your cluster rendezvous/trust flags (`--rendezvous "${RANK0_ROCE_IP}:29631"`). Passing `--memory-limit=-2G` allocates the full `1,048,576`-token KV cache (`4.7 GiB` per rank with `DCP=2`).

### Interactive / Low-Concurrency Serving (`c=1..2`, Adaptive MTP, `63.45 tok/s` on Core 4)

```bash
# Run on rank 0 (--rank 0 --port 8000) and rank 1 (--rank 1):
flare run "$EXPORTED_CORE" \
  --rank "$RANK" --rendezvous "${RANK0_ROCE_IP}:29631" \
  --verify-weights --tensor-parallel 2 --max-concurrency 8 \
  --mtp-draft-tokens 5 --scheduler-policy balanced \
  --kv-cache-limit 1048576 --kv-cache-extend off --memory-limit=-2G \
  --no-scheduler-cost-cache
```

### Batch / High-Concurrency Serving (`c=4..8`, Fixed `k=5` MTP, up to `171.18 tok/s` on Core 2)

```bash
# Run on rank 0 (--rank 0 --port 8000) and rank 1 (--rank 1):
flare run "$EXPORTED_CORE" \
  --rank "$RANK" --rendezvous "${RANK0_ROCE_IP}:29631" \
  --verify-weights --tensor-parallel 2 --max-concurrency 8 \
  --mtp-draft-tokens 5 --scheduler-policy throughput --no-mtp-adaptive-verification \
  --kv-cache-limit 1048576 --kv-cache-extend off --memory-limit=-2G \
  --no-scheduler-cost-cache
```

*(For Core 1, change `--mtp-draft-tokens 5` to `--mtp-draft-tokens 3`.)*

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

### Measurement Notes (Cold Prefill vs. Warm Prefix Cache)

- In the December 27 `bench-core{1..4}*.json` concurrency receipts (`1,103`-token prompts), trials 2 and 3 resent trial 1's prompts (`TTFT` `0.07 to 0.15 s` vs `0.87 to 1.59 s` on trial 1). The `c=1..8` 3-trial medians above therefore measure warm prefix-cached throughput; trial 1 uncached `c=8` E2E aggregate on Core 2 Fixed-5 was `80.34 tok/s` (and fresh uncached `8`-stream waves measure `~62 to 69 tok/s` E2E because `8 x 1,103` cold prompt tokens take `~3.6 to 4.3 s` TTFT). Short single-stream, `10K` (`4.46 to 4.58 s` TTFT across all three trials), and `1M` needle runs were uncached on every trial.
- To benchmark your own 2x GB10 setup with unique per-request nonces, `cache_salt`, and post-first-delivery decode timing (`delivery_decode_tps`):

```bash
pip install -e ".[flash-bench]"
python -m myron.quant.flash_bench_v2 \
  --base-url http://127.0.0.1:8000/v1 \
  --trials 3 \
  --out bench-gb10-cold.json
# Add --repeat-prefixes to measure warm prefix-cached replay for comparison.
```
