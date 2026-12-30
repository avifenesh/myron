# Why the first prediction changed the W8 ranking

I changed one of Qwen3-0.6B's 84 MLP projections and cut FP16 prefill KL by **34.31%** on 32 held-out WikiText-2 windows. The pack stayed at 633,364,480 bytes. **99.74% of the reduction came from the first prediction in each window.** On the other 255 positions the interval included zero. A model that starts a chat with a fixed template sees a different first token.

I measured forward KL in nats per token over the full vocabulary, from dense to quantized, on an Apple M5 Pro with MLX 0.32.5. I used a separate dense reference for each precision. Lower KL means closer to that reference. The next-token negative log likelihood (NLL) on the actual text can move the other way.

## The same positions in two kernel shapes

I started with the [weighted grid search](w8.md#use-the-encoder), using eight training windows of 256 tokens for input second moments. **Refit** alternates code assignment and least-squares scale and bias fitting three times. Reversing the grid rounds the opposite intercept. I also test neighboring representable scales and biases in the last round. I keep the incumbent unless the stored, decoded grid strictly reduces weighted squared error. **oMLX** refers to its [weighted affine primitive](https://github.com/jundot/omlx/blob/98986e52315c4ee41af201ed466fd0c9fcd90e23/omlx/oq.py), using the same moments, without a further Hessian pass.

I saved and reloaded all packs. Each Qwen3 arm scored the same 32 test windows of 257 tokens. Prefill scores all 256 predictions. Tail scores the last 64 of those. Cached scores the same 64 labels, one token at a time after a 192-token prefill. The [earlier comparison](w8.md#compare-against-the-dense-model) used eight windows for cached decode. The four common controls reproduced the earlier weight hashes and all overlapping scores.

| Qwen3 test KL | MLX stock | Weighted grid | oMLX | Refit |
|---|---:|---:|---:|---:|
| [BF16](../../benchmarks/receipts/quant/qwen3-w8-bf16-refit.json) prefill | .005110 | .002237 | .002395 | .002220 |
| BF16 tail | .003186 | .001832 | .001894 | .001712 |
| BF16 cached | .003091 | .001883 | .001899 | .001726 |
| [FP16](../../benchmarks/receipts/quant/qwen3-w8-fp16-refit.json) prefill | .001713 | .001141 | .000779 | .000916 |
| FP16 tail | .001058 | .000549 | .000525 | .000491 |
| FP16 cached | .001060 | .000552 | .000532 | .000497 |

Against oMLX, BF16 refit reduced KL by 7.30% [4.45, 10.19] in prefill and 9.10% [4.74, 13.33] cached. Against the weighted grid, the BF16 prefill reduction was inconclusive: .77% [−1.90, 3.34]. FP16 refit **lost** to oMLX by 17.58% [12.68, 21.98] in prefill. Its cached reduction of 6.71% [−.47, 13.33] was inconclusive.

Of 9,312,256 groups, refit improved 3,713,653 in BF16 and 8,649,641 in FP16 versus the weighted grid. No worse group or changed tie survived reload. In one run, packing took 18.21/19.32 seconds for BF16/FP16 refit, 7.35/7.32 for the grid and 3.66/3.64 for oMLX. These are encoding times, excluding calibration and serialization.

## One prediction reversed the result

At the [first position](../../benchmarks/receipts/quant/qwen3-w8-fp16-positions.json), FP16 refit lost to oMLX in all 32 test windows: .093258 vs .047748 KL. It won on the remaining 255 positions in 26 windows, reducing their mean by 6.88% [1.64, 12.05]. Swapping only the MLPs moved first-position KL to .048768 for refit with oMLX MLPs, and .093743 in reverse. Swapping attention or the tied embedding and head barely moved it.

I used [64 separate starts from the training split](../../benchmarks/receipts/quant/qwen3-w8-fp16-starts.json) to locate the projection. These offsets were disjoint from calibration. They contained 60 distinct input token IDs. I replaced each gate, up or down projection individually, once with dense and once with the oMLX version. Both sweeps picked layer 27's `up_proj` (zero-based). Replacing it with dense cut KL from .095071 to .011313. The next best dense replacement reached .093918. Replacing it with oMLX cut KL to .050408. Each winning swap helped on all 64 starts.

## What the gate changed

In an ordinary diagonal fit, each row of the up projection gets the same importance vector. But SwiGLU multiplies each up output by a different gate. For output `j` and input `i` I used

```text
importance[j, i] = sum over tokens t of SiLU(gate[t, j])² × input[t, i]²
```

This holds the dense gate fixed and ignores correlations between inputs and the following down projection. In the eight training windows, output 2211 had the largest first-position squared error. Input axis 1 held 9.25% of ordinary energy but **99.96%** of the gate-conditioned energy for that output. Its first-position input averaged 514.5. The dense weight was −.00022984; ordinary refit decoded it as +.00170898, and the conditioned fit as −.00024414.

For a standard SiLU-gated matrix, pass the same dense input rows to both projections. `gate` below is the **pre-activation** gate output.

```python
import mlx.core as mx
from myron.quant.mlx_affine import quantize_affine8
from myron.quant.mlx_swiglu import refine_up8

# x: [tokens, input], gate: [tokens, output], w_up: [output, input]
h = mx.square(x.astype(mx.float32)).mean(axis=0)
base = quantize_affine8(w_up, 64, search=True, refit=True, importance=h)
q, scale, bias = refine_up8(w_up, base, x, gate, group_size=64, anchor=False)
```

The [encoder](../../myron/quant/mlx_swiglu.py) computes the calibration matrix with a CPU FP32 matmul. A small independent check caught reduced-precision rounding on the Metal matmul path. The matrix needs four bytes per weight while fitting. An inactive row keeps its original bits. `anchor=True` additionally tries grids passing close to the most sensitive weight of each group. For routed experts, use the expert's actual rows and keep its original pack if none were observed.

## Fresh Qwen3 validation

I froze the layer and all variants before reading 32 windows from the separate validation split. **Conditional** uses the formula above. **Anchored** also tries the extra grids. **20 rows** keeps the anchored changes only where one input accounted for at least 99% of an output's conditioned energy. All variants use the same affine kernels, eight bits per weight plus two 16-bit parameters per 64 weights.

| [FP16 validation KL](../../benchmarks/receipts/quant/qwen3-w8-fp16-swiglu.json) | oMLX | Refit | Conditional | Anchored | 20 rows |
|---|---:|---:|---:|---:|---:|
| Prefill | .000789 | .000868 | .000570 | .000571 | .000571 |
| First | .042321 | .086299 | .010267 | .010259 | .010305 |
| Remaining 255 | .000627 | .000533 | .000532 | .000533 | .000533 |
| Tail | .000557 | .000498 | .000494 | .000496 | .000498 |
| Cached | .000554 | .000502 | .000499 | .000500 | .000503 |

Against ordinary refit, conditional reduced prefill KL by 34.31% [31.29, 37.34], first-position KL by 88.10% [87.72, 88.39], and remaining KL by .14% [−.16, .46]. First-position top-1 agreement was 22/32 vs 12/32 for both controls. Conditional improved 32,104 groups under the new objective. Restricting the anchored result to 20 rows improved only 279 groups and recovered nearly the same prefill KL.

Against oMLX, conditional reduced prefill KL by 27.76% [15.89, 39.88] and cached KL by 9.81% [.62, 17.05]. Its cached advantage over ordinary refit was only .56% [−.18, 1.47]. **oMLX had lower prefill NLL** by .002206 nats [.000842, .003606]. A closer teacher match did not guarantee better text likelihood.

## Transfer to other models

I applied the same rule to **every** up projection on two other models, with no layer selection. The primary comparison was the change from ordinary refit to conditional on full validation prefill. Each row covers 32 windows from the same raw corpus, using that model's tokenizer, with all packs reloaded and a fresh dense reference for each precision. Both precisions of a model used identical input IDs.

| Validation prefill | Stock KL | oMLX KL | Refit KL | Conditional KL | Reduction vs refit, paired 95% interval |
|---|---:|---:|---:|---:|---:|
| [SmolLM2-360M, BF16](../../benchmarks/receipts/quant/smol-w8-bf16-transfer.json) | .006973 | .002189 | .001858 | .001768 | 4.81% [1.35, 8.00] |
| [SmolLM2-360M, FP16](../../benchmarks/receipts/quant/smol-w8-fp16-transfer.json) | .002477 | .000328 | .000331 | .000306 | 7.59% [6.20, 8.98] |
| [Qwen2.5-0.5B, BF16](../../benchmarks/receipts/quant/qwen2-w8-bf16-transfer.json) | .003213 | .001851 | .001550 | .001520 | 1.95% [−.41, 4.37] |
| [Qwen2.5-0.5B, FP16](../../benchmarks/receipts/quant/qwen2-w8-fp16-transfer.json) | .001264 | .000526 | .000340 | .000339 | .13% [−.89, 1.13] |

On SmolLM2, the first prediction accounted for 84% of the BF16 and 95% of the FP16 reduction. Both cached intervals included zero. On Qwen2.5 the extra fit had no clear prefill advantage, even though the FP16 conditional pack improved 603,224 calibration groups. The 99% cutoff selected five rows across 32 SmolLM2 layers and seven across 24 Qwen2.5 layers. It was not a universal substitute for the full fit. SmolLM2 used 384,493,440 tensor bytes per quantized arm and Qwen2.5 used 524,976,896.

## Does it change a chat answer?

I took the frozen Qwen3 FP16 weights to all 1,172 ARC-Challenge test questions and 1,221 CommonsenseQA validation questions. I used the native chat template with thinking disabled, no examples, and one unpadded prompt at a time. The primary score selects the highest next-token logit among the supplied letters, breaking ties in source order. The full-vocabulary score requires the first token itself to be the correct letter. No answer generation or explanation is scored.

| Qwen3 FP16 | [ARC](../../benchmarks/receipts/quant/qwen3-w8-fp16-arc.json) correct | ARC unrestricted | ARC KL | [CommonsenseQA](../../benchmarks/receipts/quant/qwen3-w8-fp16-commonsense.json) correct | Unrestricted | KL |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 599 | 437 | 0 | 562 | 561 | 0 |
| Stock | 592 | 387 | .021597 | 557 | 555 | .007634 |
| oMLX | 595 | 381 | .024629 | 559 | 556 | .008716 |
| Refit | 593 | 435 | .002572 | 567 | 566 | .002022 |
| Conditional | 594 | 436 | .002489 | 568 | 567 | .001989 |

Conditional changed three letter choices versus refit. **Every change was an exact tie in the conditional logits.** After excluding questions tied in either arm, the two packs picked identical letters on 1,170 ARC and 1,219 CommonsenseQA questions. Each split had one win and zero losses including ties (exact two-sided McNemar p = 1). The remaining changed answer was wrong in both arms.

At the answer position the conditional fit lowered full-vocabulary KL by 3.21% on ARC and 1.66% on CommonsenseQA. Paired NLL of the correct letter fell by .005055 and .002745 nats, respectively. The large difference between unrestricted and forced scores on ARC is one reason to report both. These are two fixed, zero-shot protocols; they give no evidence of a general accuracy gain from conditioning the gate.

## Qwen4 with live expert routing

**I would keep the simpler grid for Qwen4 prefill.** I tested ordinary stored-grid refit on the [full 40-layer text stack](../../benchmarks/receipts/quant/qwen4-w8-refit.json). Only the routed experts changed. Each arm selected its own top eight experts and maintained independent recurrent and attention state. The dense BF16 calibration saw 8,836 of the 10,240 layer/expert pairs. I used the [same 16-row prior](../../tools/quant/bench_qwen4_experts.py) for all moment-weighted fits. This experiment did not apply the Qwen3 gate intervention.

All five G64 packs used 34,225,520,640 tensor bytes for the routed banks, vs 64,424,509,440 in BF16. All 160 earlier packed control hashes matched, as did the calibration, prefill routes, [final prefill residuals](../../benchmarks/receipts/quant/qwen4-w8-refit-states.json) and overlapping scores. The new comparison extends cached decode from eight to all 16 windows. Tail and cached now score the same 1,024 predictions across those windows, each against the corresponding dense execution.

| G64 encoder | Prefill KL | Tail KL | Cached KL | Cached top-1 agreement | Top-8 sets changed, prefill / cached | Encoding seconds |
|---|---:|---:|---:|---:|---:|---:|
| Stock | .028008 | .023446 | .021044 | 93.55% | 27.11% / 25.54% | 2.8 |
| Grid | .025273 | .023355 | .020811 | 93.85% | 26.18% / 24.49% | 354.2 |
| Weighted grid | .026640 | .022856 | .020496 | 92.58% | 26.26% / 24.28% | 377.4 |
| oMLX | .027653 | .023444 | .019380 | 93.26% | 26.48% / 24.93% | 220.2 |
| Refit | .026899 | .024222 | .024786 | 92.68% | 26.30% / 24.44% | 1,024.6 |

The route columns count layer/position pairs where at least one selected ID differed from BF16. Encoding times sum one run over 40 layers, excluding calibration, writes, reload and evaluation. Refit cost 2.89× as much as the unweighted grid. Prefill KL was 6.43% higher [.11, 13.30], with refit winning four windows. Against oMLX, the 2.73% reduction [−6.06, 10.45] was inconclusive.

Cached KL was 27.89% higher for refit than oMLX [−9.14, 74.66]. The interval includes zero. The second window alone contributed 86.94% of the summed difference (.116519 vs .041330). On the second eight windows refit averaged .015423 vs .016129 for oMLX. These are post hoc diagnostics. I kept all windows in the comparison.

### One prediction dominated the cached gap

To isolate the final readout, I [reloaded the four-stream residuals](../../tools/quant/inspect_w8_readout.py) from layer 40, then ran the BF16 mixer and vocabulary head two ways: all 256 rows together or the last 64 one at a time. Each cell uses the same readout shape for the dense reference and the quantized model. I scored the same 64 labels in each window. Both original cells reproduced every window mean exactly.

| [Saved state](../../benchmarks/receipts/quant/qwen4-w8-readout.json) | Readout | Refit KL | oMLX KL | Refit KL at the largest cached gap | oMLX KL there |
|---|---|---:|---:|---:|---:|
| Prefill | Wide | .0242221 | .0234437 | 1.408722 | .875190 |
| Prefill | Single row | .0242235 | .0234436 | 1.408722 | .875190 |
| Cached | Wide | .0247856 | .0193802 | 5.103323 | .458980 |
| Cached | Single row | .0247855 | .0193803 | 5.103323 | .458980 |

One of 1,024 predictions accounted for **83.91% of the net cached KL gap** to oMLX. It followed input position 216 in the window starting at token 19,795, both zero-based. At that position the cached gap was 4.644343 nats under either readout. With prefill residuals it fell to .533531 under either readout. The difference was already present at the input to the final mixer. This test cannot identify which earlier layer, route or cache operation caused it. I selected the position after seeing the results, so its size is diagnostic, not an estimate of future error.

### The dense reference moved too

With the same BF16 weights, the two execution paths disagreed on **45 of 1,024** next-token argmaxes. I [used the single-row mixer and head throughout](../../tools/quant/cross_w8_reference.py). Forward KL from the dense prefill distribution to the dense cached distribution averaged .019949 nats [.011345, .033818]. This compares two executions on identical tokens. It measures how far the reference itself can move.

I [crossed the two dense references with both sets of quantized residuals](../../benchmarks/receipts/quant/qwen4-w8-reference.json). Each entry below is KL to refit minus KL to oMLX, in nats. Positive means oMLX was closer to the named reference. All 12 same-phase comparisons reproduced the prior per-token scores exactly.

| Reference | Candidate states | Mean gap across 1,024 predictions | Gap at position 216 in window two |
|---|---|---:|---:|
| Prefill | Prefill | .000780 | .533531 |
| Prefill | Cached | .003715 | 4.056499 |
| Cached | Prefill | .003218 | 1.542617 |
| Cached | Cached | .005405 | 4.644343 |

At that position the gap grew by 4.110812 nats. Changing the candidate states first accounted for 3.522968 nats and changing them last accounted for 3.101726. Averaging the two orders splits the change into **3.312347 from the candidate states and .798465 from the reference**. The split shares the interaction equally. It describes this comparison, without attributing the error to a specific kernel.

That same position supplied 86.79% of the net *change* in the gap. Across all windows the change was .004625 [−.003550, .015326]. Averaging the two orders gave .002561 [−.003676, .010372] for the candidate states and .002064 [−.001433, .006018] for the reference. None of those intervals rules out zero. At the selected position both cached packs disagreed with the dense argmax and refit lost 5.226421 nats of label likelihood relative to oMLX. Across all 1,024 cached predictions the refit minus oMLX NLL difference was −.003578 [−.025008, .016550].

I followed both paths through [all 40 BF16 layers](qwen4-phase.md). With identical inputs to each expert block, two top-eight sets changed. When each path propagated its own residuals, 8,483 changed. Both counts cover the same 40,960 token-layer pairs.

## Replay the results

From the repository root or an unpacked source distribution, use Python 3.10+ and NumPy. The [report](../../tools/quant/report_w8_refit.py) checks the [input hashes](../../benchmarks/receipts/quant/w8-refit-manifest.json), calibration and evaluation splits, frozen model identities, reload records and overlapping controls. It computes the paired differences from the per-window and per-question records. It does not require a GPU or download weights.

```bash
python tools/quant/report_w8_refit.py benchmarks/receipts/quant --transfer --choices --qwen4 --readout \
  --manifest benchmarks/receipts/quant/w8-refit-manifest.json > refit-report.json
python tools/quant/report_w8_refit.py benchmarks/receipts/quant --transfer --choices --reference \
  --manifest benchmarks/receipts/quant/w8-reference-manifest.json > reference-report.json
```

I used 20,000 paired bootstrap draws with seed 314159. I sampled whole windows or questions, then computed the ratio of summed KL values or the mean paired difference. The 95% intervals describe variation across these inputs. They exclude training variation and have no multiple-comparison correction. The choice tests use the exact binomial distribution on discordant pairs.

### Repeat the measurements

Use the [pinned Qwen3, WikiText, MLX, mlx-lm and oMLX setup](w8.md#reproduce-the-analysis), plus Jinja2 for the chat template. Set `DATA` to the data directory, `MLX_LM` and `OMLX` to the two source checkouts. Put the model files for [SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/tree/f8027fd0eaeea54caa13c31d31b9fdc459c38b49) and [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987) under `$DATA/smol` and `$DATA/qwen2`. Save the [ARC-Challenge test](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge) and [CommonsenseQA validation](https://huggingface.co/datasets/tau/commonsense_qa/tree/94630fe30dad47192a8546eb75f094926d47e155/data) parquet files as `$DATA/arc.parquet` and `$DATA/commonsense.parquet`. The [prompt builder](../../tools/quant/w8_choice_data.py) checks their hashes, question order, token boundaries and answer keys.

```bash
export PYTHONPATH="$PWD:$MLX_LM:$OMLX"
R=$(mktemp -d)
cp benchmarks/receipts/quant/qwen3-w8-{bf16,fp16}{,-ablation}.json "$R/"
F="$R/qwen3-w8-fp16"
python tools/quant/bench_w8_refit.py "$DATA" "$R/qwen3-w8-bf16-refit.json"
python tools/quant/bench_w8_refit.py "$DATA" "$F-refit.json" --fp16
python tools/quant/inspect_w8_positions.py "$DATA" "$F-refit.json" "$F-positions.json"
python tools/quant/inspect_w8_starts.py "$DATA" "$F-refit.json" "$F-starts.json"
python tools/quant/bench_w8_swiglu.py "$DATA" "$F-refit.json" "$F-starts.json" "$F-swiglu.json"
for model in smol qwen2; do
  python tools/quant/bench_w8_transfer.py "$DATA" "$model" "$DATA/$model" "$R/$model-w8-bf16-transfer.json"
  python tools/quant/bench_w8_transfer.py "$DATA" "$model" "$DATA/$model" "$R/$model-w8-fp16-transfer.json" --fp16
done
for split in arc commonsense; do
  python tools/quant/bench_w8_choices.py "$DATA" "$R" "$DATA" "$F-$split.json" "$split"
done
python tools/quant/report_w8_refit.py "$R" --transfer --choices
```

For Qwen4, set `Q4` and `TOK` as in [the original experiment](w8.md#reproduce-the-analysis). The 33 BF16 source shards total 113,646,722,552 bytes. The script streams one layer at a time, saves and reloads each temporary bank, and commits residuals after every layer. To resume an interrupted run, keep the same output directory and arguments and add `--resume` to the stream command.

```bash
python tools/quant/bench_qwen4_stream.py "$Q4" "$TOK" "$DATA" "$R/stack" \
  --cached 16 --windows 16 --arms bf16 stock64 grid64 moment64 oqfit64 refit64
cp benchmarks/receipts/quant/qwen4-w8-{stream,states}.json "$R/"
cp "$R/stack/results.json" "$R/qwen4-w8-refit.json"
PYTHONPATH=tools/quant python - "$R" <<'PY'
import json, sys
from pathlib import Path
from check_w8_states import inspect
r = Path(sys.argv[1])
audit = inspect(r / "qwen4-w8-refit.json", r / "stack")
(r / "qwen4-w8-refit-states.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")
PY
python tools/quant/inspect_w8_readout.py "$Q4" "$TOK" "$DATA" "$R/stack" \
  "$R/qwen4-w8-refit.json" "$R/qwen4-w8-readout.json"
python tools/quant/cross_w8_reference.py "$Q4" "$TOK" "$DATA" "$R/stack" "$R" \
  "$R/qwen4-w8-reference.json"
python tools/quant/report_w8_refit.py "$R" --transfer --choices --reference
```

Use Bash for the file lists. The report deliberately checks fresh measurements against the archived controls on the original hardware and software. Elapsed times affect file hashes, so use `--manifest` only for the archived run. For another device, compare against a new matched dense run and record any differences in the controls.
