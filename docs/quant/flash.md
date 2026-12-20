# Mistral 5 Flash: preserving the native MXFP4 grid

I want the highest fidelity I can get under a 195 GiB text-weight budget across two 128 GB Sparks. The source is [Mistral's Flash preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/tree/5941d164b2d55751022d52304750b9878eafac29). I use the original 512 experts in each of 36 layers. The only approximation in the stored weights is removing intermediate channels. The format needs Myron’s reader. A stock vLLM or llama.cpp loader cannot read it.

## Evidence behind the choice, 20 December 2026

* [Mistral’s reference](https://github.com/mistral/Mistral5-NemoChonk-Preview/tree/16916ca8d880553d3fa46e40715654c1b6d2f2c3/vllm/models/mistral/mistral_large5/nvidia) uses two projections, a 1,536-channel latent space and a tanh clamp before squared ReLU. The routed branch reads the residual before the mixer. I left the SwiGLU encoder alone.
* [TTGAI](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300) found that many early input rows have very small norms. For isotropic inputs without saturation, a squared-ReLU channel's expected squared contribution scales with `||w1_row||⁴ × ||w2_col||²`. This supplies a ranking without a corpus. A single width per layer makes serving simpler, but the fraction of low-energy channels varies between experts. I compared widths at the same aggregate storage limit in the [pilot](../../benchmarks/receipts/quant/flash/pilot.json). The sample uses synthetic inputs and one expert per sampled layer.
* [GEMQ](https://proceedings.mlr.press/v306/deng26t.html) allocates a global precision budget. [NatScale](https://arxiv.org/abs/2610.20353) shows the importance of sensitivity contrast, and [What to Measure When Allocating Precision](https://arxiv.org/abs/2612.20436) separates fixed-route distortion from route changes. Myron minimizes the worst discarded energy fraction, with no dependence on sample routing frequency. That protects seldom-selected experts from an undersampled calibration set. It cannot capture channel correlations or the actual distribution of routed inputs. The replay recomputes routes independently and reports next-token KL.
* [Mia’s EXL3 build](https://huggingface.co/Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-EXL3-3.0bpw) reports 0.00274 mean KL on its own assistant positions at 155 GiB for text. [Magnitude](https://huggingface.co/magnitudedev/NemoChonk-Flash-422B-A24B-Preview-GGUF) and [ds4](https://github.com/antirez/ds4/blob/main/docs/MISTRAL5.md) give other compact baselines. Comparing systems requires the same positions, reference, precision and tokenizer. None of their scores are Myron measurements.

## Download the tested weights

The [MXFP4 checkpoint](https://huggingface.co/Avifenesh/NemoChonk-Flash-422B-A24B-Preview-Myron-MXFP4/tree/2de9704f6d66491ec06ce11361c729661f55cfb1) includes the original MTP layer. The [Tether repository](https://huggingface.co/Avifenesh/NemoChonk-Flash-422B-A24B-Preview-Tether/tree/c08644ff2b7db3b622b6bd21017814e5d6ebfc30) contains two optional draft heads for this specific pack. Both releases include Mistral's license. Neither includes a signed Flare core.

```bash
hf download Avifenesh/NemoChonk-Flash-422B-A24B-Preview-Myron-MXFP4 \
  --revision 2de9704f6d66491ec06ce11361c729661f55cfb1 --local-dir "$PACK"
hf download Avifenesh/NemoChonk-Flash-422B-A24B-Preview-Tether \
  --revision c08644ff2b7db3b622b6bd21017814e5d6ebfc30 --local-dir "$HEADS"
```

Skip the second download for native MTP. Set the directory variables before running these commands. Allow about 650 GiB of free storage for the packed checkpoint and conversion to one resident layout. Preparing a signed core requires additional storage. Use a CUDA PyTorch environment with `numpy`, `safetensors` and `tiktoken`.

## Convert and check

If you already have a Myron pack, start at [Memory at inference](#memory-at-inference). The measured pack has manifest SHA-256 `455d4400be33980e75c04abed48ad69b9fb21a11a4837c1df6689f5468e178fd`. Its 191.71 GiB text payload excludes separate MTP and vision files. The full download is about 200 GiB.

Use a CUDA PyTorch environment with `numpy`, `safetensors` and `tiktoken`. Keep the source and output in separate directories. The source alone occupies about 241 GiB. Allow room for the packed shards, cached profiles, optional MTP and vision, and one temporary shard.

```bash
hf download mistralai/NemoChonk-Flash-422B-A24B-Preview \
  --revision 5941d164b2d55751022d52304750b9878eafac29 --local-dir "$SOURCE"
myron quant flash --source "$SOURCE" --out "$PACK" --text-gib 195
python -m myron.quant.flash_eval "$SOURCE" "$PACK" "$RUN/eval.json"
```

The converter checks all source hashes. Each layer has a rate curve in `curves/` and a committed shard with a JSON digest. Restart with the same command. A changed plan or a bad digest stops the run. `frontier.json` gives the minimum bytes at several discarded energy limits. I reject a budget that requires more than 1e-8 relative energy loss for any expert. Each pair of retained matrices must decode exactly, and a 64-row synthetic two-way split must stay below 0.002 relative L2 error. `myron-flash.json` appears only after readback. The MTP and vision shards remain independently loadable.

The replay uses five short, fixed passages and the native Tekken vocabulary. With at most 2,048 causal keys the sparse selector keeps all keys. The two arms use BF16 KV, the same PyTorch recurrence and separate routing decisions. Each passage must have native mean negative log likelihood below 8 nats and paired mean KL below 0.005. This is a smoke test. It does not establish parity with Mistral's production kernels, accuracy on long documents or task performance.

## Memory at inference

`read_dense` restores BF16 sign, mantissa and exponent, including outlier exponents. `read_expert` restores packed E2M1 weights, E8M0 scales and the optional source group map. On a two-way split the two ranks both need the original down scale table for a narrowed expert. The allocation includes those duplicate tables. The reference reader expands scale deltas and BF16 exponents on use. A serving engine that expands them permanently must budget those extra bytes, plus scratch, KV and any optional drafter. The packed byte count alone cannot establish a serving fit.

Flare's intermediate layout expands the text weights to 204.08 GiB. After scale packing and zero-column removal, the [balanced layout](../../benchmarks/receipts/quant/flash/balanced-export.json) uses 194.89 GiB and the [55/45 layout](../../benchmarks/receipts/quant/flash/resident-inventory.json) uses 194.95 GiB across two ranks before replication, graphs, KV and draft weights. The percentage applies to routed channels assigned to rank zero. Use 50 for the measured native MTP deployment:

```bash
python -m myron.quant.flash_flare "$PACK" "$BASE"
python -m myron.quant.flash_resident "$PACK" "$BASE" "$RESIDENT" --percent 50
```

For the measured Tether deployment, use `--percent 55` in the second command instead, then attach the downloaded head:

```bash
python -m myron.quant.flash_flare "$RESIDENT" "$TETHER" --from-flare --draft "$HEADS/focused"
```

Use `$HEADS/distilled` for the probability-distilled variant. On [48 cold prompts](../../benchmarks/receipts/quant/flash/native-balanced.json), balanced native MTP delivered 21.06 tokens/s at fixed depth three and 21.05 with adaptive verification. Balanced plain decode reached 12.23. All MTP samples reached 64 tokens while reasoning. Fixed three finished six separate tasks correctly in 27.87 seconds. The balanced target matched 142 of 144 teacher choices, one fewer than the 55/45 layout.

Use separate output directories on the same filesystem. The resident layout shares the baseline dense weights, MTP, vision and tokenizer by hard link. Complete all links before opening either checkpoint in Ignition. The checkpoint reader checks file identity, including changes to link counts.

I removed another 2,312,448 channels by checking each down-projection column for all-zero magnitudes, including negative zero. The split rounds to 128 channels. Each up-projection row uses 24 bytes of exponent deltas and one base byte. For the down projection, each group of 128 exponents uses 64 bytes of deltas and one base byte. The kernel reads four adjacent rows together, so each packed byte pairs rows 64 apart. When any delta exceeds 15, Myron keeps the original bytes for that layer, rank and projection. Nine of 72 down-projection banks needed this fallback. Keeping the same codes and scales preserves individual weights. The BF16 outputs can still change with the summation order.

## Cold 8K results on two DGX Sparks

On [12 matched LongBench requests](../../benchmarks/receipts/quant/flash/native-longbench-8k.json), both experimental configurations decoded faster than the BF16 reference on every request. The reference keeps the GDP projections and vocabulary head at BF16. All three configurations use the same MXFP4 routed experts. The two MXFP8 exports share all 106 weight files.

| GDP inputs and weights | Decode tok/s | End-to-end tok/s | Median first token | Median first visible text | Generated tokens | Natural stops |
|---|---:|---:|---:|---:|---:|---:|
| BF16 reference | 20.83 | 14.49 | 15.78 s | 33.42 s | 9,041 | 11/12 |
| Automatic inputs, MXFP8 weights | 25.22 | 17.68 | 15.09 s | 26.21 s | 10,710 | 11/12 |
| BF16 inputs, MXFP8 weights | 25.32 | 16.42 | 17.41 s | 29.86 s | 9,810 | 10/12 |

| Configuration | MultiFieldQA-en F1 | 2WikiMultihopQA F1 | GovReport ROUGE-L | Total request time |
|---|---:|---:|---:|---:|
| BF16 reference | 25.47 | 58.33 | 34.88 | 624.06 s |
| Automatic inputs, MXFP8 weights | 21.28 | 58.33 | 34.23 | 605.74 s |
| BF16 inputs, MXFP8 weights | 26.47 | 48.81 | 33.46 | 597.45 s |

The fastest decode rate and the shortest wait for the first visible answer came from different configurations. The MXFP8 run with BF16 inputs finished only two requests sooner than automatic inputs. It generated 900 fewer tokens overall. Its decode rate was 0.36% higher, with a paired 95% interval of −1.03% to +1.95% from 10,000 resamples within tasks. The interval measures sensitivity to the chosen prompts. Each configuration ran once.

Every request produced visible content. The 2,048-token cap cut off four GovReport responses across the three runs. They remain in the scores. On 2Wiki, one longer answer with the same overlapping reference word accounts for the entire 9.52-point F1 drop. With four examples per task, phrasing and response length can strongly affect the results. Keep BF16 as the reference for accuracy comparisons.

## Reproduce the 8K LongBench subset

This test uses four MultiFieldQA-en items, four 2WikiMultihopQA items and four GovReport items from [LongBench](https://github.com/THUDM/LongBench/tree/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench). The [selection](../../benchmarks/flash-longbench-8k.json) fixes IDs, character cuts, rendered-text hashes and token hashes. It contains no source documents or answers. Each input originally occupied 8,224–8,516 tokens. I removed a middle span of context, keeping the questions and both ends of each document. The server must report the exact 8,192 expected tokens, including chat framing. Cropping can remove relevant evidence, and the sample is too small for a leaderboard comparison.

The measured runs used two DGX Sparks, two RoCE links, an even split of the routed channels and the same native [Flare reader](https://github.com/NVIDIA/hyperflare-inference/commit/2b017b6ab705fb9efd0db31024afdda85f77294e). Preparing the checkpoint also requires the variable-width Flash recipe. In addition to your local TP2 and signing options, use these export flags:

```text
--language-model-only --max-concurrency 1 --prefill-chunk-size 256
--compile-workers 1 --autotune-effort off --no-compile
--mtp-draft-tokens 3 --include-no-mtp
```

For the BF16 reference, leave both the GDP projections and the vocabulary head at checkpoint precision. The experimental exports add `--draft-head-quantization mxfp8` and either `--gdp-quantization mxfp8` or `--gdp-quantization mxfp8-a16`. The latter keeps BF16 inputs at all GDP capacities. Both keep the target vocabulary head in BF16. The reference used an earlier export with a different vocabulary sampling path, so the comparison with BF16 measures the combined changes.

Start an isolated native Flash server with `--max-concurrency 1 --mtp-draft-tokens 3 --no-mtp-adaptive-verification --kv-cache-limit 65536 --kv-cache-extend off`. Each request needs room for 10,240 tokens. The test uses [Mistral's recommended sampling](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview/blob/5941d164b2d55751022d52304750b9878eafac29/README.md): temperature 1, top-p 1 and min-p 0.005. It requests high reasoning effort, seeds 7810–7821 and normal stopping with a 2,048-token output cap. Each request uses its own cache namespace. Run the client on the server host and point `KEY_FILE` to the local API key file.

```bash
hf download THUDM/LongBench data.zip --repo-type dataset \
  --revision 5e628be450b7e67fb7ae6e201bd6d8f7056f7672 --local-dir "$EVAL"
curl -fsSL https://raw.githubusercontent.com/THUDM/LongBench/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench/config/dataset2prompt.json \
  -o "$EVAL/prompts.json"
uv run --no-project --with rouge==1.0.1 python -m myron.quant.flash_longbench \
  "$EVAL/data.zip" "$EVAL/prompts.json" benchmarks/flash-longbench-8k.json \
  "$RUN/longbench-8k.jsonl" --key-file "$KEY_FILE" --port 19876 --depth 3
```

Run from the repository root with `EVAL`, `RUN` and `KEY_FILE` set. The output path must be unused. Keep the source archive and references held out of training. The client sends only the task text and generation settings to the model. It scores the visible response with English QA token F1 or ROUGE-L F1 and retains capped responses in the totals.

Decode speed divides the sum of generated tokens after each first token by the sum of first-to-last token delivery times. End-to-end speed divides all generated tokens by the sum of request-to-stream-end times. Both include reasoning. Time to first token includes prompt processing and request overhead. Server startup and offline scoring are excluded.

To test four proposals, export a core with `--mtp-draft-tokens 4`, serve it at fixed depth four, and pass `--depth 4` to the client. Use a separate output file. The client checks that all speculative rounds ran with batch one and the requested verification width. It reconciles the number of proposals offered and accepted at each position with the aggregate graph counters. A fourth proposal can help only when the first three are accepted. Compare delivered tokens per round with time per round on the same inputs. A round can end at EOS or at the output cap, so use the streamed token counts for throughput.

## Train and verify Tether

`DATA` points to the registered `nemotron-tether-30b-replay` archive's `domains.jsonl.gz` beside `pilot.jsonl.gz` and `turns.jsonl.gz`. Myron uses the latter two to reconstruct prior held-out prompt hashes. Keep the run private: `features.safetensors` contains replay token IDs, embeddings and hidden states. Inspect each receipt before starting the next process.

```bash
python -m myron.tether.flash_train harvest --pack "$PACK" --data "$DATA" --run "$RUN/tether"
python -m myron.tether.flash_train train --run "$RUN/tether"
python -m myron.tether.flash_train verify --run "$RUN/tether"
python -m myron.quant.flash_flare "$RESIDENT" "$TETHER" --from-flare --draft "$RUN/tether"
```

I used 416 conversations for training, 48 for selecting an epoch and 48 for verification. On [independent replay](../../benchmarks/receipts/quant/flash/verify.json), the first proposed token matched the teacher's mode at 46.85% of 12,502 positions. The pending token and matching prefix averaged 1.774 tokens against 1.041 for the frequency control. A later draft position counts only if the earlier tokens matched the teacher and the replay. Native sampling can accept or reject a different prefix. Compare delivered tokens per second in the exported core before choosing a draft depth.

## Match the sampling distribution

With sampling, the probability of accepting a draft token is the sum of `min(p, q)` over token IDs, where `p` is the target distribution and `q` is the proposal distribution. The [Speculators loss guide](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/loss_functions) describes this overlap. [Window total variation](https://arxiv.org/abs/2609.24150) and [SpecOPD](https://arxiv.org/abs/2611.02846) account for the fact that verification stops at the first rejection.

Myron reuses saved target readouts and the output head. Each stage runs in a separate process. Check the target digest, exact teacher modes and retained probability before continuing. The `complete` step reprojects every position that filled all 128 candidate slots and saves its exact probabilities for the draft vocabulary. The denominator includes every target token that survived min-p filtering. Keep both probability archives private.

```bash
python -m myron.tether.flash_distill project --base "$RUN/tether" --pack "$PACK" --out "$RUN/overlap"
python -m myron.tether.flash_distill complete --base "$RUN/tether" --pack "$PACK" --out "$RUN/overlap"
python -m myron.tether.flash_distill train --base "$RUN/tether" --out "$RUN/overlap"
python -m myron.tether.flash_distill verify --base "$RUN/tether" --out "$RUN/overlap"
```

For each slot, `prefix_mass` adds its overlap weighted by the probability of accepting the *recorded* tokens at every earlier slot. That probability is the product of `min(p[y], q[y])` for the observed IDs `y`. The score starts at one for the pending token. It gives no later credit to other possible continuations because replay has no target distributions for them. Training uses soft cross-entropy and this overlap term. Epoch selection uses BF16 weights, the 64-token proposal limit, token-ID tie ordering and min-p 0.005. An improved replay score still needs an independent native measurement.

## Fit the first proposal and compare complete answers

I used the development split to choose a head temperature, then trained for 12 more epochs with extra weight on the first proposal. The saved BF16 head includes the selected temperature. Use an empty directory for the continuation.

```bash
python -m myron.tether.flash_distill calibrate --base "$RUN/tether" --out "$RUN/overlap"
python -m myron.tether.flash_distill train --base "$RUN/tether" --single-from "$RUN/overlap" --epochs 12 --out "$RUN/focused"
python -m myron.tether.flash_distill verify --base "$RUN/tether" --single-from "$RUN/overlap" --epochs 12 --out "$RUN/focused"
python -m myron.quant.flash_flare "$RESIDENT" "$FOCUSED" --from-flare --draft "$RUN/focused"
```

The native measurements used a modified Flare engine and a modified Flash recipe based on [the Flash preview change](https://github.com/local-inference-lab/hyperflare-recipes/pull/532). That change closed without merging. Stock Flare cannot read these variable-width checkpoints. The [export inventory](../../benchmarks/receipts/quant/flash/native-export.json) gives the source bases, graph capacities and memory limits. The tests used text only, two GB10s with two RoCE links, one active request, 256-token prefill chunks and 65,536 allocated KV tokens.

With `--mtp-draft-tokens 1 --no-mtp-adaptive-verification`, the focused head reached 14.06 generated tokens/s on [48 cold prompts](../../benchmarks/receipts/quant/flash/native-cohort.json), versus 12.15 for plain decode. Each 64-token speculative sample ended inside reasoning. [Fixed three and adaptive verification](../../benchmarks/receipts/quant/flash/native-depths.json) reached 12.42 and 13.79. On [six tasks with natural stopping](../../benchmarks/receipts/quant/flash/native-answers.json), all three tested methods returned the correct JSON. Total time was 56.32 seconds plain, 47.44 with the focused head and 47.20 with the probability-distilled head. Output lengths varied. [Prefill boundaries](../../benchmarks/receipts/quant/flash/native-prefix.json) can change the most likely token for the same history.

## Group expert rows into bands

Verification runs the routed expert projections for four rows: the pending token and three proposals. Each row selects ten experts, and nearby tokens often share some of them. In banded launches, every route covers 16 output tiles before moving to the next band of tiles. A shared expert's weights can therefore still be in L2 when another row reads them. Each program keeps its arithmetic and reduction order, so the outputs are bit-identical. The recipe applies banding only to four or five rows on banks that average at least 3,200 channels per expert, because narrower banks were slower. On synthetic routes, banding sped up layer 86 by 2.15% with distinct experts and 22.85% when five of ten were shared. Five layers on both ranks matched the original kernels bit for bit, including both scratch buffers. The recipe suites passed 165 CPU tests with 103 skipped and 57 GPU tests with 3 skipped.

On the [matched 8K comparison](../../benchmarks/receipts/quant/flash/native-expert-bands.json) the banded core shares all 106 weight files with the MXFP8 automatic control. Decode reached 26.65 generated tokens/s against 25.22, a ratio of 1.057 with a paired 95% interval of 1.049 to 1.066. GPU time per round fell from 107.47 to 101.84 ms; all 12 requests had faster rounds. Both runs delivered about 2.71 tokens per round after the first token. The task scores come from four sampled responses per task at temperature 1.

Banding also helped the other precision settings. With MXFP8 weights and BF16 GDP inputs, [decode reached 26.88 tokens/s](../../benchmarks/receipts/quant/flash/native-a16-bands.json) against 25.32 for the same weights without banding: a ratio of 1.062 (paired 95% interval 1.044 to 1.081). GPU time per round fell from 107.01 to 102.22 ms, end-to-end delivery rose from 16.42 to 17.05 tokens/s, and total request time fell from 597.5 to 575.0 seconds. With the BF16 target and an MXFP8 draft head, [decode reached 22.83 tokens/s](../../benchmarks/receipts/quant/flash/native-bf16-bands.json) against 20.83 for the BF16 export, at 118.57 against 130.38 ms per round. That comparison also changes the draft head and vocabulary sampling path, and three GovReport answers reached the 2,048-token cap, one before any visible text.

## Choosing the projection precision

The [plain-decode comparison](../../benchmarks/receipts/quant/flash/native-precision-matched.json) uses the same reader binary for the three exports below. The BF16 export includes banding and the MXFP8 exports do not. Their recipe source identities differ.

| Plain decode, same engine | Teacher top-1 | NLL change vs BF16 | Cold replay | Short answers |
|---|---:|---:|---:|---:|
| BF16 target | 142/144 | — | 90/92 | 4/4 |
| MXFP8 weights, BF16 GDP inputs | 143/144 | −0.0066 (−0.047 to +0.030) | 91/92 | 4/4 |
| MXFP8 weights, automatic inputs | 143/144 | −0.00001 (−0.030 to +0.028) | 88/92 | 4/4 |

Unbanded MXFP8 weights with BF16 GDP inputs meet all four thresholds relative to the BF16 export in the table. Against the original BF16 export, the same candidate misses two thresholds: mean NLL rises by 0.00086 and cold replay matches 91 of the required 92 choices. Replay drift also occurs with a BF16 target; the comparison does not isolate its cause.

Running [both readers on the original signed BF16 core](../../benchmarks/receipts/quant/flash/native-reader-control.json) gave 92/92 cold replay matches on each. All 144 teacher observations were identical (142/144 top-1; mean NLL 2.50448), and all four short answers matched in text. Six of the 12 non-warmup sampled streams differed between readers. Replay checks compare each run to its own cold replay; they do not require identical generated sequences across launches. With one launch per reader, changing the reader alone did not reproduce the replay failures seen on other cores.

The [plain-decode checks on the exact banded cores](../../benchmarks/receipts/quant/flash/native-bound-quality.json) give the following results. The 256-token core produced the same 144 likelihood observations as its unbanded counterpart. It is the fastest measured core for decode, but it misses the original quality gate. The 1,024-token core misses both gates.

| Banded core | 8K decode tokens/s | Teacher top-1 | Mean NLL change vs original BF16 | Cold replay | Short answers |
|---|---:|---:|---:|---:|---:|
| 256-token chunks, tuning off | 26.88 | 143/144 | +0.00086 | 91/92 | 4/4 |
| 1,024-token chunks, tuning enabled | 26.82 | 142/144 | +0.00777 | 89/92 | 4/4 |

The promotion gate uses the observed mean NLL, with no increase allowed. Both paired 95% intervals include zero. The teacher and replay checks use short prompts; they do not measure quality across an 8K prefill boundary.

### Prefill chunk size at 8K

On the [same 12 requests with autotuning enabled](../../benchmarks/receipts/quant/flash/native-prefill-chunk.json), increasing prefill chunks from 256 to 1,024 tokens reduced median time to first token from 17.46 to 12.58 seconds. Decode was essentially unchanged: 26.75 versus 26.82 tokens/s (paired 95% ratio 0.985–1.020). End-to-end delivery rose from 16.78 to 18.42 tokens/s, but median time to first visible text rose from 28.39 to 32.18 seconds among responses with visible text (11/12 and 12/12). Output lengths differ: 9,441 versus 9,896 tokens, including reasoning.

MultiFieldQA F1 fell from 37.68 to 23.51, 2Wiki F1 fell from 58.33 to 47.92, and GovReport ROUGE-L rose from 26.75 to 35.22. Each task has four examples and each core was launched once. The first-token timing establishes a prefill benefit on this workload; the task scores do not establish quality equivalence.

## A fourth proposal does not pay

On the **unbanded** automatic MXFP8 core, four MTP proposals accepted the fourth token on 829 of 3,350 offers (24.7%), against 37.4% at the third. Delivered tokens per round after the first token rose from 2.71 to 2.91. The wider verification cost more per round than the extra acceptances returned: [the matched 8K comparison](../../benchmarks/receipts/quant/flash/native-width5-8k.json) measured 23.84 generated tokens/s against 25.22 for three proposals, a ratio of 0.945 with a paired 95% interval of 0.918 to 0.983. Only 5 of 12 requests decoded faster. The depth-four client differs from the depth-three client only in proposal count and the hash-pinned public counter checks; both build the identical frozen requests, and the receipt discloses both client hashes. No depth-four banded run is reported.
