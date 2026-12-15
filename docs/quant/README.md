# drinkme

I built `drinkme` to solve a recurring inference problem: fitting a model and its long-context KV cache through a fixed hardware memory door without giving away accuracy on reasoning, code, or tool calls. Given `(DoorSpec, ModelSpec, Constraints)`, `drinkme` prunes infeasible layouts with a full-checkpoint byte and speculative-verify bandwidth ledger, centers candidates analytically around the target GPU's resident-VRAM cliff, solves a convex Lagrangian bit allocation over the empirically probed 2D SwiGLU `(K_gu, K_down)` hull, and encodes SwiGLU layers with a batched two-sided Schur-Kronecker EXL3 trellis pass (`ldlq_2hess_pair`) plus quantized-intermediate `SwiGLU-GPTAQ` and cross-Hessian scale refitting. Limits: the encoder targets EXL3 (`exllamav3 >= 1.7.4`) on CUDA GPUs (`SM89` Ada through `SM120`/`SM121` Blackwell) and follows the target runtime's group-layout rules—per-expert `(K_gu, K_down)` for `vllm_exl3_moe` (`exl3_smoe`) and per-layer `(K_gu(l), K_down(l))` for stock `ExLlamaV3` (`MultiLinear`).

## Four Zero-Inference-Overhead EXL3 Algorithmic Levers

Most MoE quantizers assign a single bitrate $K$ to all three matrices of a SwiGLU expert (`w1`, `w3`, `w2`), optimize `(w1, w3)` with one-sided input Hessians, and calibrate `w2` on unquantized intermediate activations. `drinkme` moves the rate-distortion frontier without changing the stored EXL3 tensor format (`{trellis, suh, svh, mul1}`):

1. **The 2D SwiGLU `+1` Staircase Convex-Hull Law (`K_down >= K_gu`):** `gate_proj` and `up_proj` together have twice the parameter count of `down_proj`, so adding `+1` bit to `down_proj` costs `+0.333 bpw` across the expert (`+0.667 bpw` on `gate+up`). Meanwhile, `silu(gate)` attenuates negative-half `(w1, w3)` noise while `silu(gate) * up` feeds unattenuated product kurtosis straight into `w2` and the residual stream. Across shallow (`L1`), mid (`L18`), and deep (`L38`) layers of `DeepSeek-V4.1-Flash-1214` (`89,886` held-out tokens), the strict integer lower convex hull is `{(2,2), (2,3), (3,3), (3,4), (4,4), (4,5), (5,5)}` (reverse asymmetry `3/2` and `4/3` was `2.3x–3.7x` worse at equal bytes). On `Qwen4-35B-A3B` Layer 12 (`mul1` half-rates allowed), `(3.5, 5.0)` (`0.007395` relative MSE) strictly beats uniform `(4.0, 4.0)` (`0.007881`) by **`-6.17%` at identical `4.000 bpw`**.
2. **Schur-Kronecker Two-Sided `ldlq_2hess` + Two-Sided Scale Refit (`w1, w3`):** For $y = (\text{silu}(x W_1^\top) \odot (x W_3^\top)) W_2^\top$, the Gauss-Newton output Hessian with respect to `w1` or `w3` is the positive-semidefinite Schur product $H_{\text{out}}^{(1,3)} = (W_2^\top W_2) \odot \Sigma_{d^{(1,3)}}$. Driving anti-diagonal two-sided EXL3 trellis feedback (`tr(E^T H_in E H_out)`) with $H_{\text{out}}^{(1,3)}$ and refitting `(suh, svh)` under `(H_in, H_out)` steers `(w1, w3)` error into low-singular-value directions of `W2`. Replacing `.max().item()` device-to-host syncs inside the anti-diagonal loop with closed-form host bounds and batching `(w1, w3)` together (`ldlq_2hess_pair_nosync`) cut single-GPU encode time on `SM120` from `3.69 s` to `2.19 s` per `[5120, 2304]` expert.
3. **Quantized-Intermediate `H_qq` + Damped `SwiGLU-GPTAQ` + Cross-Hessian `w2` Scale Refit:** After `(Q1, Q3)` are fixed, `drinkme` recomputes SwiGLU activations $A_q$ through `(Q1, Q3)` on `[X_fit; X_prior]`, applies a `0.5x`-damped ridge target correction to `W2` ($\lambda = 0.25\,\overline{\text{diag}(H_{qq})}$), quantizes `w2` under $H_{qq} = A_q^\top A_q$, and refits `w2`'s `suh`/`svh` scales against $H_{q,\text{nat}} = A_q^\top A_{\text{nat}}$.
4. **Measured Layer Output-KL Sensitivity $\alpha_l$ + Cliff Protection + `RTAQ` Decision-Token Weighting:** `drinkme` measures empirical output-KL sensitivity per layer, guards high-bitrate (`>= 3.55 bpw`) recurrent/hybrid models from crossing the `5.2x` `K_gu = 3.0` SwiGLU cliff (`max_layer_bpw_drop = 0.50`, $\tilde{\alpha}_l = \alpha_l^{0.22}$), separates CPU-resident lookup tables (`PLE` / `Engram`) from GPU VRAM, weights decision-boundary tokens (`</think>`, parallel tool calls, `EOS`) `2x` in the Hessians, and aligns `lm_head` sequentially to the final quantized hidden states.

On the 3-depth (`L1 + L18 + L38`) `DeepSeek-V4.1-Flash-1214` sealed holdout (`89,886` test tokens, 4,000-resample paired bootstrap), the encoder cut energy-weighted SwiGLU MSE at `2/3` (`2.333 bpw`) by **`-18.24%`** (`95% CI [-24.20%, -8.67%]`) and decision-token MSE by **`-33.24%`** at zero extra bits.

## Empirical Proofs Across Two Frontier MoEs & Hardware Targets

### 1. `DeepSeek-V4.1-Flash-1214` (`552B` MoE + `203 GB` Engram) -> `2× NVIDIA DGX Spark` (`256 GB` UMA, `TP=2`, `1M` Context)

Checkpoint: [`Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw`](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw). Scored on `254,846` assistant positions across 199 disjoint conversations against native `1214` (`@ 8108c1f477ea07125394e8be834696f6f9b13cfe`):

| Build | Routed Avg `bpw` | Core Weights Size | Mean Forward KLD ↓ | `p99` KLD ↓ | Top-1 Agreement ↑ | Code KLD (`165K` pos) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| **`drinkme` 2D-Staircase + 2Hess-GPTAQ** | **`2.794 bpw`** | **`189.67 GiB`** | **`0.01462`** | **`0.2002`** | **`96.43%`** | **`0.00887`** (`97.05%`) |
| `Mia-AiLab` EXL3 v3 (`2.9 bpw`) | `2.920 bpw` | `199.00 GiB` | `0.02145` | `0.2788` | `95.53%` | `0.01488` (`96.14%`) |

- **`-31.82%` lower overall KLD** (`-40.41%` on `code`, `-32.82%` on `agentic`, winning `8/8` domains) while **`9.33 GiB` smaller**.
- **Measured live on `2× NVIDIA DGX Spark` (`TP=2`, `max_model_len = 1,048,576`, `DSpark k=5`):** `230 s` cold boot (`5–6 GiB` `MemAvailable` free, `0` swap), **`94.9 tok/s` code / `51.5 tok/s` prose / `135.7 tok/s` structured** single-stream greedy decode (`kit_bench.py` set B), **`133.5 tok/s`** aggregate across 8 concurrent streams, and exact `50K`-token cold needle retrieval + 3-way parallel `DSML` tool calls.

### 2. `Qwen4-35B-A3B` (`256`-Expert Hybrid `GDN`/`QSA` MoE + `PLE`) -> `1× NVIDIA RTX 4090` (`24 GB` Ada `SM89`)

Checkpoint: [`Avifenesh/Qwen4-35B-A3B-EXL3-24GB`](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-EXL3-24GB). Scored in unmodified stock `ExLlamaV3` under a hard `24.0 GB` CUDA memory cap (`support_fused = True` across all 40 layers) on `49,749` zero-leakage assistant positions across 120 unseen conversations (`24` per domain, `BF16 PPL = 1.2763`, zero overlap with `ExLlamaV3`'s bundled `standard_cal_data` or `drinkme`'s calibration set):

| Checkpoint | GPU VRAM (+16K KV) | Mean KLD ↓ | Top-1 ↑ | `software` KLD / Top-1 | `agentic` KLD / Top-1 | `prose` KLD / Top-1 |
|---|---:|---:|---:|---:|---:|---:|
| **`drinkme` v3 (`3.98 bpw` 2D-Staircase, `d8h6`, cliff-guarded)** | **`19.345 GiB`** | **`0.03504`** | **`95.54%`** | **`0.01774` / `96.82%`** | **`0.02727` / `96.06%`** | **`0.04640` / `93.82%`** |
| `turboderp/Qwen4-35B-A3B-exl3` (`4.17bpw_h5_ng8`) | `19.411 GiB` | `0.03573` | `95.30%` | `0.01923` / `96.45%` | `0.03076` / `95.83%` | `0.05067` / `93.61%` |
| `Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-24GB` (`4.00 bpw`) | `18.970 GiB` | `0.04041` | `95.14%` | `0.02156` / `96.44%` | `0.03270` / `95.64%` | `0.05159` / `93.34%` |
| `turboderp/Qwen4-35B-A3B-exl3` (`3.65bpw_h5_ng8`) | `17.281 GiB` | `0.04933` | `94.45%` | `0.02624` / `95.76%` | `0.04109` / `94.79%` | `0.06960` / `92.84%` |
| *Ablation: `drinkme` v2 (`3.97 bpw`, unguarded `K_gu=3.0` tail)* | `19.345 GiB` | `0.03864` | `95.28%` | `0.02021` / `96.62%` | `0.03015` / `95.86%` | `0.05041` / `93.73%` |
| *Ablation: `drinkme` v1 (`3.92 bpw`, `d5` base, pre-stream-fix)* | `18.595 GiB` | `0.05378` | `94.33%` | `0.02898` / `96.08%` | `0.04840` / `94.59%` | `0.06971` / `92.14%` |

## Quick Start

```bash
pip install -e ".[dev]"
pytest -q

# List built-in hardware doors and model specs
drinkme doors

# Probe empirical 2D SwiGLU (K_gu, K_down) convex hull on an ExLlamaV3 MoE layer
drinkme probe-2d /path/to/bf16-model --layer 12 -o eps2d_layer12.json

# Solve a per-expert 2D-Staircase EXL3 plan for 2x DGX Spark (1M context)
drinkme solve --door 2x-spark-1m --model dsv41-flash-1214 -o plan_dsv41_1214_spark1m.json

# Solve a MultiLinear-fused per-layer 2D-Staircase EXL3 plan for 1x RTX 4090 (24 GB)
drinkme solve --door rtx4090-24g --model qwen4-35b-a3b --eps2d-json eps2d_layer12.json -o plan_qwen4_4090.json
```

## License

Apache-2.0 ([LICENSE](LICENSE)).
