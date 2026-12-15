# drinkme

I built `drinkme` to solve a recurring inference problem: fitting a model and its long-context KV cache through a fixed hardware memory door without giving away accuracy on reasoning, code, or tool calls. Given `(DoorSpec, ModelSpec, Constraints)`, `drinkme` prunes infeasible layouts with a full-checkpoint byte and speculative-verify bandwidth ledger, centers candidates analytically around the target GPU's resident-VRAM cliff, solves a convex Lagrangian bit allocation over the empirically probed 2D SwiGLU `(K_gu, K_down)` hull, and encodes SwiGLU layers with a batched two-sided Schur-Kronecker EXL3 trellis pass (`ldlq_2hess_pair`) plus quantized-intermediate `SwiGLU-GPTAQ` and cross-Hessian scale refitting. Limits: the encoder targets EXL3 (`exllamav3 >= 1.7.4`) on CUDA GPUs (`SM89` Ada through `SM120`/`SM121` Blackwell) and follows the target runtime's group-layout rules—per-expert `(K_gu, K_down)` for `vllm_exl3_moe` (`exl3_smoe`) and per-layer `(K_gu(l), K_down(l))` for stock `ExLlamaV3` (`MultiLinear`).

## Four Zero-Inference-Overhead EXL3 Algorithmic Levers

Most MoE quantizers assign a single bitrate $K$ to all three matrices of a SwiGLU expert (`w1`, `w3`, `w2`), optimize `(w1, w3)` with one-sided input Hessians, and calibrate `w2` on unquantized intermediate activations. `drinkme` moves the rate-distortion frontier without changing the stored EXL3 tensor format (`{trellis, suh, svh, mul1}`):

1. **The Universal `2–8` Bit 2D SwiGLU `+1` Staircase Convex-Hull Law (`K_down in {K_gu, K_gu + 1}`):** `gate_proj` and `up_proj` together have twice the parameter count of `down_proj`, so adding `+1` bit to `down_proj` costs `+0.333 bpw` across the expert (`+0.667 bpw` on `gate+up`). Across `DeepSeek-V4.1-Flash-1214` (`2–5` bits) and `Qwen4-35B-A3B` Layer 12 (`3–8` bits), raising `down_proj` by `+1` bit cuts held-out SwiGLU MSE by **`41.6%–62%`** across every octave (`2/2->2/3`, `3/3->3/4`, `4/4->4/5: -41.6%`, `5/5->5/6: -42.8%`, `6/6->6/7: -41.8%`, `7/7->7/8: -41.9%`), while every `+2` step (`2/4`, `4/6`, `5/7`, `6/8`) falls strictly above the lower convex hull and `(3.5, 5.0)` beats `(4.0, 4.0)` by `-6.17%` at identical `4.000 bpw`.
2. **Schur-Kronecker Two-Sided `ldlq_2hess` + Two-Sided Scale Refit (`w1, w3`):** For $y = (\text{silu}(x W_1^\top) \odot (x W_3^\top)) W_2^\top$, the Gauss-Newton output Hessian with respect to `w1` or `w3` is the positive-semidefinite Schur product $H_{\text{out}}^{(1,3)} = (W_2^\top W_2) \odot \Sigma_{d^{(1,3)}}$. Driving anti-diagonal two-sided EXL3 trellis feedback (`tr(E^T H_in E H_out)`) with $H_{\text{out}}^{(1,3)}$ and refitting `(suh, svh)` under `(H_in, H_out)` steers `(w1, w3)` error into low-singular-value directions of `W2` (`2.19 s` per `[5120, 2304]` expert with zero-sync anti-diagonal batching).
3. **Quantized-Intermediate `H_qq` + Damped `SwiGLU-GPTAQ` + Cross-Hessian `w2` Scale Refit:** After `(Q1, Q3)` are fixed, `drinkme` recomputes SwiGLU activations $A_q$ through `(Q1, Q3)` on `[X_fit; X_prior]`, applies a `0.5x`-damped ridge target correction to `W2`, quantizes `w2` under $H_{qq} = A_q^\top A_q$, and refits `w2`'s `suh`/`svh` scales against $H_{q,\text{nat}} = A_q^\top A_{\text{nat}}$.
4. **Measured Layer Sensitivity $\alpha_l$ + Cliff Protection + Discrete vs UMA `PLE` Accounting + `RTAQ` Weighting:** `drinkme` measures empirical output-KL sensitivity per layer, guards high-bitrate recurrent/hybrid models from crossing the `5.2x` `K_gu = 3.0` SwiGLU cliff, models CPU-resident `PLE` tables accurately across discrete PCIe (`0` GPU VRAM) vs Unified Memory (`DGX Spark` / `Apple Silicon`), weights decision-boundary tokens (`</think>`, parallel tool calls, `EOS`) `2x` in the Hessians, and aligns `lm_head` sequentially to the final post-mixer hidden states.

## Verified Results Across Four Hardware Doors

### 1. `DeepSeek-V4.1-Flash-1214` (`552B` MoE + `203 GB` Engram) -> `2× NVIDIA DGX Spark` (`256 GB` UMA, `TP=2`, `1M` Context)

Checkpoint: [`Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw`](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) (`254,846` unseen assistant positions across 199 disjoint conversations):

| Build | Routed Avg `bpw` | Core Weights Size | Mean Forward KLD ↓ | `p99` KLD ↓ | Top-1 Agreement ↑ | Code KLD (`165K` pos) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **`drinkme` 2D-Staircase + 2Hess-GPTAQ** | **`2.794 bpw`** | **`189.67 GiB`** | **`0.01462`** | **`0.2002`** | **`96.43%`** | **`0.00887`** (`97.05%`) |
| `Mia-AiLab` EXL3 v3 (`2.9 bpw`) | `2.920 bpw` | `199.00 GiB` | `0.02145` | `0.2788` | `95.53%` | `0.01488` (`96.14%`) |

- **`-31.82%` lower overall KLD** (`-40.41%` on `code`, winning `8/8` domains) while **`9.33 GiB` smaller**. Live on `2× DGX Spark` (`TP=2`, `1M` context, `DSpark k=5`): `230 s` cold boot, **`94.9 / 51.5 / 135.7 tok/s`** single-stream (`code` / `prose` / `structured`), **`133.5 tok/s`** across 8 concurrent streams.

### 2. `Qwen4-35B-A3B` Across `1× RTX 4090 (24 GB)`, `1× RTX 5090 (32 GB)`, and `1× DGX Spark (128 GB UMA @ 1M Context)`

Scored in unmodified stock `ExLlamaV3` (`support_fused = True` across all 40 layers) on **`49,749` zero-leakage assistant positions** (`120` unseen conversations, `24` per domain, `BF16 PPL = 1.2763`, zero overlap with `ExLlamaV3`'s bundled `standard_cal_data` or `drinkme`'s calibration set):

| Hardware Tier & Checkpoint | GPU VRAM (+64K KV)* | Mean KLD ↓ | Top-1 ↑ | Asst PPL ↓ | `software` KLD | `agentic` KLD | `prose` KLD |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`1× DGX Spark (128 GB)` — [`Avifenesh/Qwen4-35B-A3B-EXL3-6.0bpw`](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-EXL3-6.0bpw)** (`5.97 bpw` `d8h8`) | **`28.013 GiB`** | **`0.01668`** | **`96.87%`** | **`1.2763`** | **`0.00871`** | **`0.01434`** | **`0.01983`** |
| Competitor: `turboderp/Qwen4-35B-A3B-exl3` (`6.08bpw_h6_ng8`) | `28.019 GiB` | `0.01730` | `96.85%` | `1.2757` | `0.00888` | `0.01552` | `0.02048` |
| **`1× RTX 5090 (32 GB)` — [`Avifenesh/Qwen4-35B-A3B-EXL3-32GB`](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-EXL3-32GB)** (`5.45 bpw` `d8h8`) | **`26.013 GiB`** | **`0.01835`** | **`96.81%`** | **`1.2775`** | `0.01034` | **`0.01481`** | `0.02236` |
| Competitor: `turboderp/Qwen4-35B-A3B-exl3` (`5.13bpw_h6_ng8`) | `24.269 GiB` | `0.02193` | `96.41%` | `1.2798` | `0.01199` | `0.01855` | `0.02734` |
| **`1× RTX 4090 (24 GB)` — [`Avifenesh/Qwen4-35B-A3B-EXL3-24GB`](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-EXL3-24GB)** (`3.98 bpw` `d8h6`) | **`19.345 GiB`** *(16K)* | **`0.03504`** | **`95.54%`** | `1.2905` | **`0.01774`** | **`0.02727`** | **`0.04640`** |
| Competitor: `turboderp/Qwen4-35B-A3B-exl3` (`4.17bpw_h5_ng8`) | `19.411 GiB` *(16K)* | `0.03573` | `95.30%` | `1.2900` | `0.01923` | `0.03076` | `0.05067` |
| Competitor: `Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-24GB` (`4.00 bpw`) | `18.970 GiB` *(16K)* | `0.04041` | `95.14%` | `1.2934` | `0.02156` | `0.03270` | `0.05159` |

- **Live on `1× NVIDIA DGX Spark` (`GB10`, `128 GB` UMA):** [`Qwen4-35B-A3B-EXL3-6.0bpw`](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-EXL3-6.0bpw) loads with a **`1,048,576`-token (`1M`) KV cache + `20.8 GB` `PLE` in `5.81 s`** (`49.56 GiB` CUDA allocation, **`63.89 GiB` `MemAvailable` free**), running at **`45.8–52.9 tok/s` plain** and **`57.4–66.8 tok/s` with `MTP-6` speculative decoding** (`51%–95%` faster than `vLLM FP8` on the same `GB10`).

## Quick Start

```bash
pip install -e ".[dev]"
pytest -q

# List built-in hardware doors and model specs
drinkme doors

# Probe empirical 2D SwiGLU (K_gu, K_down) convex hull on an ExLlamaV3 MoE layer
drinkme probe-2d /path/to/bf16-model --layer 12 -o eps2d_layer12.json

# Solve plans across hardware targets
drinkme solve --door 2x-spark-1m   --model dsv41-flash-1214 -o plan_dsv41_spark1m.json
drinkme solve --door rtx4090-24g   --model qwen4-35b-a3b    -o plan_qwen4_4090.json
drinkme solve --door rtx5090-32g   --model qwen4-35b-a3b    -o plan_qwen4_5090.json
drinkme solve --door 1x-spark-128g --model qwen4-35b-a3b    -o plan_qwen4_spark.json
```

## License

Apache-2.0 ([LICENSE](LICENSE)).
