# `myron/web` — Interactive Architecture & Empirical Data-Visualization Monograph

Self-contained static technical monograph explaining the `myron` architecture and visualizing every hardware measurement receipt from `benchmarks/receipts/`. Built with semantic HTML, custom CSS, vanilla JavaScript, and precision vector SVG charts—no bundler, Node runtime, or external CDN calls.

---

## Local Preview

```bash
python3 -m http.server 8765 --bind 127.0.0.1 -d web
# Open http://127.0.0.1:8765/
```

Every interactive control synchronizes its selection to the URL query string (`?recipe=rl&tokens=16384&dfmodel=gemma3_12b&dfview=pareto_test&slice=10`) so any view can be bookmarked or shared directly, and every figure includes a one-click standalone **Export SVG** button.

---

## Interactive Plates

| Plate | Element ID | Grounded Data Source |
| :--- | :--- | :--- |
| **3-Strata System Topology & `TaskRecipe` Bus** | `#arch-svg` | Traces active contracts, kernels, parity gates, and promotion rules across all 6 training regimes. |
| **Giant-Vocab Head Memory & Throughput (`V = 248,320`)** | `#vocab-svg` | Measured `RTX PRO 6000 Blackwell` (`slice1_2_cuda.json`, `slice3_cuda.json`) vs analytical tile scratch floor across `2K..16K` active tokens. |
| **`[VAL-DELTA]` Per-Slice Non-Regression Gate** | `#valdelta-svg` | Compares clean Pareto promotion against high-LR localized slice overfit (`HOLD -> best_raw/`) and post-SWA + `WiSE-FT` recovery. |
| **Decoupled Layer-Wise `WiSE-FT` Frontier** | `#wiseft-svg` | Two-parameter `(alpha_tower, alpha_lm)` explorer contrasting decoupled interpolation against the uniform `alpha` diagonal. |
| **4-Regime White-Box & On-Policy Distillation** | `#distill-svg` | Bit-packed Top-$K$ (`583×–1,006×`), Online `GKD`/`0-GiB OPD`, Cross-Tokenizer Hybrid `ULD`, and Verifier Mid-CoT Surgical Nudge. |
| **Multi-GPU DDP Rank Timeline & Saturation** | `#saturation-svg` | `LengthMatchedGroupSampler` (`26.61×` straggler bubble reduction) + `2× A100` `96.8%` weak-scaling efficiency (`slice9_usability_ddp_cuda.json`). |
| **Cross-Family 8-Arm Head-to-Head vs `TRL 1.20.0`** | `#dogfood-svg` | Interactive toggle between **`Qwen3-1.7B` (`152K` vocab, Blackwell)** and **`Gemma-3 12B-IT` (`262K` vocab VLM, `2× A100` DDP)** across Dev Pareto, Test Pareto, and VRAM/Speed (`slice8_qwen_vs_trl_cuda.json`, `slice10_gemma3_12b_vs_trl_cuda.json`). |
| **Roofline Harvester Pace & Hot `control.json`** | `#harvester-svg` | Uncached `qwen4-max` + `qwen3.8-flash` flight-recorder trajectory (`62.4%` ceiling, `4.41×` speedup, `3.53×` lower token waste, `slice8_harvester_control.json`). |
| **Glimmer 1.5 Builds Against BF16, Decode Speed & Verify Cycle** | `#glimmer-quality-svg`, `#glimmer-speed-svg` | Clean-panel KL and top-1 agreement per build, the 48 GB build included, decode speed with and without the drafter and the routing fix, and matmul time by row count next to the verify forward on stock and routed kernels (`quant/glimmer15/run.json`, `quant/glimmer15/gate-v2/`, `quant/glimmer15/speed/`, `quant/glimmer15/fit48/`). |
| **Glimmer 1.5 at Full Context & the Prefix Cache** | `#glimmer-depth-svg`, `#glimmer-cache-svg` | Prefill chunk time and decode forward time by cache depth up to 1M tokens, split into global attention and the rest, and time to first token with the prefix cache cold, on the next turn, on a sibling task and after a restart, with its disk cost (`quant/glimmer15/depth/profile-affine8.json`, `quant/glimmer15/cache/`). |
| **Codebase Blueprint & Continuous Delivery Gates** | `#repo-tree`, `#slices-svg` | Interactive module interface inspector and 16-slice verification gate explorer. |

---

## Files

- [`index.html`](index.html) — Semantic document structure, structural framework comparison matrix, hardware receipt ledger, and lab journal entries.
- [`styles.css`](styles.css) — Editorial palette, self-hosted `Fraunces` / `Public Sans` / `JetBrains Mono` typography (`assets/fonts/`), tabular numeral discipline, and responsive breakpoints (`390px` mobile through `5120px` ultrawide).
- [`app.js`](app.js) — Deterministic SVG chart renderers, URL-backed state synchronization, keyboard-accessible interactive nodes, and standalone SVG serializer.
