# Why Qwen4's BF16 reference changed between prefill and decode

I ran the same BF16 weights on the same token prefixes and got **45 different next-token predictions out of 1,024**. Tiny changes in the first layer's projections changed which experts ran. Once each path carried its own state forward, the top-eight sets differed at **8,483 of 40,960** token-layer pairs. Giving cached execution the prefill expert IDs cut the KL gap by **95.84%**. Giving prefill the cached IDs cut the reverse gap by **95.09%**.

This is a control for [the W8 comparison](w8-refit.md#the-dense-reference-moved-too). I used no quantized weights here. The percentages measure how closely two executions agree, not how well either predicts the text. For evaluation, match the dense reference to the candidate's execution shape and let both choose their own experts.

## What changed when the routes were fixed

On an Apple M5 Pro with MLX 0.32.5, I streamed the 40 text layers of [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8) through 16 disjoint WikiText-2 test windows. Each had 256 input tokens and the following label. **Wide** ran all 256 rows at once. **Cached** ran 192 rows, then 64 single tokens with a fresh cache per layer and window. I scored those same final 64 positions over all 248,320 tokens with a single-row mixer and head throughout.

For the two interventions I supplied the other path's **ordered IDs** at every layer. Each recipient recomputed its own logits, softmax on those IDs, expert outputs, recurrent state, KV and residuals. Replaying each path's own IDs matched its original outputs on all 16 wide windows and the first cached window at every layer. The interventions require the other trajectory and are diagnostic only.

| Reference → execution | Mean forward KL, nats | Different argmaxes | KL reduction from supplying IDs, 95% interval |
|---|---:|---:|---:|
| Wide → cached | .019949 | 45 | |
| Wide → cached with wide IDs | .000831 | 7 | 95.84% [92.72, 97.55] |
| Cached → wide | .016435 | 45 | |
| Cached → wide with cached IDs | .000807 | 18 | 95.09% [92.84, 96.68] |

Both reductions held in **16/16 windows**. Leaving out any single window gave 93.95–96.09% forward and 93.88–95.40% reverse. At the largest dense shift (window 7, position 237, zero-based), forward KL fell from 3.826602 to .006239 with wide IDs. At [the earlier W8 outlier](w8-refit.md#one-prediction-dominated-the-cached-gap) it fell from .493161 to .009187. Both examples were selected after observing the earlier study. They remain in the primary result.

The cached minus wide next-token NLL was +.012379 nats [−.006076, .036181]. The interval includes zero. I used 20,000 paired bootstrap draws of whole windows, seed 314159, with ratios of sums for KL reductions. These descriptive intervals cover variation across windows without a multiple-comparison correction.

## How changes propagated

I [split each layer at the first residual addition](../../tools/quant/ablate_qwen4_phase.py). The first half includes its input mixer, the PLE lookup and convolution where present, then Gated DeltaNet (GDN) or full attention (QSA) and the first residual update. The second includes its own mixer, router, routed and shared experts and the second update. Each hybrid carries its own state. Here all IDs are live.

| Part switched from wide to cached | First layer with different top-eight sets | Different sets / 40,960 | KL from wide | Different argmaxes / 1,024 |
|---|---:|---:|---:|---:|
| Both halves | 0 | 8,483 | .019949 | 45 |
| First half only | 0 | 8,713 | .018147 | 48 |
| Second half only | 1 | 8,466 | .018741 | 42 |
| First half of 30 GDN layers only | 0 | 8,553 | .018572 | 41 |
| First half of 10 QSA layers only | 3 | 7,830 | .018060 | 46 |

Either half could produce nearly the full divergence. None of the four hybrid KL reductions against the all-cached path excluded zero. Adding separate deltas would overstate the effect. The QSA indexer budget was 2,048 tokens; at 256 tokens its [sparse selection never activates](https://github.com/avifenesh/mlx-lm/blob/88df6e796caeaf59eb98af3f4564c8b119fac177/mlx_lm/models/qwen4_exp.py#L197-L199).

I also reset the input to each half to its exact wide value at each layer. With the **same input to the second half**, only **2 of 40,960** expert sets changed, one each at layers 5 and 13. Yet 22,078 of its output rows differed in at least one BF16 bit. With matched first-half inputs, 27,819 of 30,720 GDN rows and all 10,240 QSA rows differed after the first residual update. The first 192 rows matched bit-for-bit in every local and propagated comparison. These are counts of changed rows, not estimates of error magnitude.

## The first four route changes

A [separate layer-zero trace](../../tools/quant/trace_qwen4_first.py) changed one operation at a time while keeping the others wide. It reproduced the ordered route hashes and residual bytes of all four first/second-half combinations. The first four changed sets each replaced one expert. The gaps between the eighth and ninth wide logits ranged from .000136 to .001569.

| First-half operation run in chunks | Changed residual rows / 1,024 | Changed BF16 values | Changed expert sets with wide router |
|---|---:|---:|---:|
| Input mixer | 207 | 19,296 | 0 |
| QKV, Z, A and B projections | 705 | 23,739 | 1 |
| Convolution, SiLU and Q/K normalization | 0 | 0 | 0 |
| Recurrent scan | 0 | 0 | 0 |
| Gated normalization | 0 | 0 | 0 |
| Output projection | 246 | 275 | 2 |
| All together | 800 | 39,707 | 4 |

The mixer's own output first differed at 25 values across 12 rows. With identical inputs, splitting just the scan preserved all its outputs and all 8,388,608 final FP32 state elements across the 16 windows. Splitting just the convolution also preserved its final history. The scan did carry differences forward when given different projections. These checks concern layer zero only.

With a fixed wide first half, switching just the routed expert dispatch changed 990 rows before combination and 390 after the second residual update. The [MLX SwitchGLU](https://github.com/avifenesh/mlx-lm/blob/88df6e796caeaf59eb98af3f4564c8b119fac177/mlx_lm/models/switch_layers.py#L198-L220) sorts at 64 IDs. One token supplies eight. Forcing sorted dispatch, including the matching gather and inverse permutation, on single rows restored every bit of the wide routed output. Disabling sorting on the wide call yielded the same tail **counts** as ordinary single-row dispatch. The [Metal backend](https://github.com/ml-explore/mlx/blob/cfc675e9e59cb6ee29a647cf8fe87ef844eff879/mlx/backend/metal/matmul.cpp#L2978-L2993) selects different matrix operations for sorted and unsorted IDs. Other projections still changed when switched separately.

## A faster reference with live routing

I changed how MLX batches projections, dispatches experts and groups causal queries. With the same known suffix, [the batched evaluator](mlx-decode.md) reproduced the serial layer states, ordered IDs and full vocabulary. It needs no external route trace.

## Replay on CPU

From the repository or unpacked source distribution, use Python 3.10+ with NumPy:

```bash
python tools/quant/report_qwen4_phase.py benchmarks/receipts/quant > phase-report.json
```

The [report](../../tools/quant/report_qwen4_phase.py) checks the [eight trajectories](../../benchmarks/receipts/quant/qwen4-bf16-phase.json), [first-layer trace](../../benchmarks/receipts/quant/qwen4-bf16-first.json) and two prior receipts, including both parent route fingerprints at all 40 layers, final residual hashes and all 2,048 directed control scores. The receipt stores per-window observations, hashes and per-token metrics. The optional `--state-dir` rehashes the eight final tensors and their history from a local run.

To repeat on the original configuration, use the [pinned BF16, tokenizer and WikiText setup](w8.md#reproduce-the-analysis) and MLX 0.32.5. Set `MLX_LM` to the pinned checkout. The full experiment checks all 33 shards; the first-layer trace needs just shards 11, 12, 31, 32 and 33 plus the original manifest, index and config.

```bash
export PYTHONPATH="$PWD:$MLX_LM"
R=$(mktemp -d)
python tools/quant/ablate_qwen4_phase.py "$Q4" "$TOK" "$DATA" benchmarks/receipts/quant "$R/phase"
python tools/quant/trace_qwen4_first.py "$Q4" "$TOK" "$DATA" benchmarks/receipts/quant "$R/first.json"
python tools/quant/report_qwen4_phase.py benchmarks/receipts/quant --state-dir "$R/phase"
cmp benchmarks/receipts/quant/qwen4-bf16-first.json "$R/first.json"
```

After interruption, add `--resume` to the first command with the same output directory. The checks intentionally bind the archived experiment to its device, data, program and reference results. A different implementation needs its own paired controls.
