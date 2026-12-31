# Fine-tune the Glimmer Q24 proposal model

Glimmer reads the whole masked block when it drafts. Running 16 rows and keeping the first 8 can change even the first prediction. Myron runs both widths separately and reuses one teacher prefill. It keeps the target frozen.

This path takes a group-64 affine MLX export of Muse Glimmer 1.5 30B and the group-128 affine export of [Meta's INT4 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant). The target and drafter share the token table and output weights. Only the target normalizes the input embedding and applies its output multiplier and soft cap. The draft reads the residual after target layers 1, 13, 25, 37 and 49. Its 1,024-row serving window includes the anchor. The target still reads the full history.

## Check the archive and forward pass

Use Python 3.12 and install the `glimmer` extra. Point `ROWS` at the Parquet rows only. Audit before allocating an accelerator.

```sh
uv sync --extra glimmer
uv run myron dflash2 glimmer audit --data "$ROWS" --holdout 16 --seed 42
```

Each row must carry the original `prompt_ids` and `response_ids`, lengths and SHA-256 digests over little-endian int32 IDs. The reader checks the Q24 source, group size, sampling settings, finish reason and split markers. See [the reader](../myron/dflash2/glimmer/data.py) for the schema. Keep replay supplements separate. One ineligible row rejects the shard. Repeated pairs count once. Conversations sharing a prompt stay together even when their IDs differ.

The input archive contains sampled histories at temperature 1, top-p 0.95 and top-k 64. Myron recomputes the hidden states and target scores at the sampled positions. The archive alone cannot recover a greedy continuation after its first disagreement.

Run this once in the serving environment with MLX, mlx-vlm and oMLX. Use the original model directories. The capture includes synthetic activations and selected head rows, so keep it with the model.

The tree capture needs an oMLX build with `grow_tree(..., ranked=True)`. The measured runtime uses base `8cf635def` with the ranked tree patch. The SHA-256 of `omlx/speculative/dflash/selection.py` is `f10e6776737b47c77636d2aa9a1bf2539af78f24ceb002f08fa44065892c2c49`. On another build omit `--omlx-vocabulary` for a standalone MLX check. That check covers neither oMLX ties nor sibling ordering.

```sh
python tools/dflash2/glimmer_oracle.py --target "$Q24" --init "$DRAFT" \
    --omlx-vocabulary --out reference.safetensors
```

Check the assistant on CPU first. Check the full teacher on the training device before a pilot. The frozen weights expand to BF16 once. Allow room for both models, the cache, optimizer, temporary activations and the export reload. The CUDA target for this comparison is one 96 GB PRO 6000.

```sh
uv run myron dflash2 glimmer parity --init "$DRAFT" \
    --oracle reference.safetensors --device cpu
uv run myron dflash2 glimmer parity --init "$DRAFT" --target "$Q24" \
    --oracle reference.safetensors --device cuda
```

Parity reports cosine similarity and relative L2 error at each stage. A changed discrete choice exits nonzero. The selector-only check feeds MLX hidden states, unary scores and predecessors. The next check recomputes hidden states and scores on those same 16 candidates. With a target, Myron compares layer outputs, final states, top tokens, embeddings and selected output rows. It also searches the full output head and reports ordered candidates, membership, choices on fixed predecessors, and tree agreement. `same_input_match` isolates the selector, tree and ranking on the original MLX inputs. `discrete_match` includes recomputation. Confirm live branch allocation separately in the server.

## Compare adaptations

| Mode | Parameters on the 5-layer G128 assistant | What can move |
|---|---:|---|
| `projection` | 1,703,936 | The selector's hidden projection |
| `selector` | 105,152,512 | The projection and both token codebooks |
| `joint` | 216,255,744 | The selector, dynamic convolution kernels and projections, and normalization weights |

The first two modes can reorder a shortlist. Only joint training can change which tokens enter it. All three keep packed matrices and their scale and bias tensors byte-identical. No extra projection runs at inference.

This example exercises the full path. Pick the update budget, learning rate and number of held-out groups for the experiment. Keep the same rows, seed, anchors and widths across competing recipes.

```sh
uv run myron dflash2 glimmer train \
    --target "$Q24" --init "$DRAFT" --vocabulary reference.safetensors \
    --data "$ROWS" --holdout 16 --diverse --seed 42 --out "$OUT" \
    --mode projection --also selector joint --policy greedy --path tree \
    --loss ce --greedy-holdout 32 \
    --lr 1e-5 --steps 8 --batch-rows 2 --save-every 4
```

Each mode starts from the same assistant and writes its own subdirectory. With a single mode, files go directly in the output directory. `--reuse-gib` reserves a budget in host memory for frozen teacher features. `--diverse` favors coverage across domains, context lengths and turn numbers when choosing whole held-out groups.

For a sampled comparison use `--policy sampled --path chain --loss tv` and omit `--greedy-holdout`. Pass `--loss ce` with the same policy for the control. The projection chunk limits logits in memory. The prefill chunk bounds each forward pass. Neither shortens a prompt.

* In greedy mode the next target argmax supplies the label. The first rejection contributes to training. Later positions have zero weight. Scoring also stops when the archived token diverges from the target. The fresh greedy check replaces only the held-out replies and scores their actual generated IDs. `fixed_replay_agrees` measures how often a batched teacher projection recovers those IDs.
* The tree path expands up to three children per parent under a fixed verification budget. It uses only proposed predecessors. A live scheduler may trim that tree. The chain path follows a single choice.
* In sampled mode the oMLX target counts full-vocabulary probability mass toward 0.95 before renormalizing the surviving top 64. The vLLM archive provides histories. A different sampler or numerical path can change the distribution at those histories. TV maximizes overlap with the proposal nucleus. Given the recorded target token, the estimated probability of reaching the next position is the smaller of one and its proposal-to-target probability ratio. A recorded token with zero target support ends the measured path.
* Joint training adds full-vocabulary cross-entropy to move missing candidates. The target always scores every output row. The optional oMLX vocabulary plan restricts only the proposal set based on recent reply IDs. A live predraft may lag this history by one cycle.

Myron sums losses and detached reach weights across all widths and sequences before normalizing the gradients. It clips once across all trainable parameters. Each step uses the configured constant learning rate. The final partial batch counts. A checkpoint keeps FP32 masters, AdamW state, the step, data and model fingerprints, the split and the baseline. Resume with `--resume "$OUT/step-00000004.pt"`, a fresh output directory and the desired total step count.

Greedy validation uses the target's EOS IDs from the language config, the enclosing model config and `generation_config.json`. The checkpoint records that set. A pilot checkpoint that predates this field can resume only when the original policy chose the same stops and the held-out IDs still match. Keep the exact same starting weights.

The vocabulary mask must admit at least 16 tokens for every anchor. Myron checks this on the CPU before it runs the teacher. In standalone MLX parity mode a permuted top 16 counts as the same set. The ordered oMLX check also requires the exact order.

## Read the result

`train.jsonl` records every update. `metrics.json` compares the original to the reloaded BF16 export in `assistant/`. Check `export_changes` for updates lost to rounding. Slot statistics separate availability, top-16 membership, top-three rank, first choice and reachable prefixes. `replay_prefix` counts accepted proposals on the connected path, excluding the target's bonus token. For sampled histories it is a replay estimate. For greedy checks on sampled inputs it is censored at history divergence. Resample the paired rows by their conversation group to keep follow-ups together.

`paired_summary` reports per-width deltas for all rows, short prompts, prompts from 32,768 tokens and their follow-ups. Each 95% interval uses 10,000 resamples of whole conversation groups. A stratum with just one group gets no interval. Survival at positions 2 through 5 includes every anchor. Fixed ranks count only positions with labels. If the same holdout selects a candidate, use these intervals descriptively and confirm it on fresh sessions.

Ship only after live comparisons to the untouched assistant with the same target, prompts, sampling, cache state, and verification policy. Compare first-event latency, decode speed and full wall time on short and long follow-ups. A better replay score alone cannot establish an end-to-end win.

Compare the completed runs without loading either model.

```sh
uv run myron dflash2 glimmer compare --primary 8 --data "$ROWS" \
    "$OUT/projection" "$OUT/selector" "$OUT/joint" > comparison.json
```

Myron checks the run contracts, training cursors, held-out groups, original predictions and per-slot counts. It recomputes intervals from paired observations. It favors improvements at all tested widths, then the largest gain at the primary width. The chosen export is a candidate for a serving test even if no arm improves on stock.

With `--data`, Myron checks the archive digest and reconstructs the shuffled input order for the measured segment. It compares the row, sequence token and anchor counts at each update. It reports the prompt and reply counts separately. The order digest hashes the concatenated input and reply digests in that order. The [M6 receipt](../benchmarks/receipts/glimmer_dflash2_q24_m6.json) includes the replay for each arm under `cuda_training.<arm>.archive`. Each contains 867,029 prompt and 343,676 reply tokens. Omit `--data` to compare the logs without reopening the archive.

Keep `train.jsonl` beside `metrics.json`. The trainer records the SHA-256 of its log in the final metrics. Comparison checks it before it attributes the counts to an arm. The first pilot used a separate `SHA256SUMS` manifest. Keep the original manifest with both files if the metrics lack the digest.

Each arm's `training` section counts anchors once across widths and reports the valid, reached and accepted positions separately at each width. Myron checks the sum of reached positions against every update's loss denominator. Greedy training includes the first rejected position. Sampled training weights positions by the probability of reaching them. After a restart, these counters cover only the new segment. The top-level step, row and token counts still include earlier segments.

For greedy runs, `first_misses` assigns one reason to the first rejected position in each observed prefix. The draft vocabulary can filter out the token. An eligible token can miss the unary top 16. The selector can rank it below the first three children in a tree or below first place in a chain. A remaining tree candidate can lose the last verification slot to a different branch. A history that ends before rejection contributes no failure.

## Check the exported assistant in oMLX

Run one greedy session per launch. Alternate the launch order. Keep the model, verifier, sampling settings, warmup and cache policy fixed. Check server logs for fallbacks, unexpected reclaims and a disabled draft before comparing the turns. Keep the original logs private.

```sh
uv run myron dflash2 glimmer serving --turns 3 \
    --pair stock-a/turns.jsonl candidate-a/turns.jsonl \
    --pair stock-b/turns.jsonl candidate-b/turns.jsonl \
    --pair stock-c/turns.jsonl candidate-c/turns.jsonl
```

Use one JSON object per measured turn, in order. Exclude the warmup.

| Fields | Meaning |
|---|---|
| `turn`, `finish`, `pressure` | One-based turn number, `"stop"`, zero pressure events |
| `input_sha`, `request_sha`, `output_sha` | Lowercase SHA-256 digests of history, full request, and full reply including reasoning. Use the same serialization on both sides. |
| `prompt_tokens`, `restore` | Prompt length and number of tokens restored from the prefix cache |
| `decoded`, `cycles`, `log_tokens` | Client completion count minus one, MTP cycle count, and server count including the first token and stop token |
| `first`, `decode`, `wall` | Seconds to the first nonempty text or reasoning event, seconds from there to stream close, and the sum |

Each invocation covers repeats of one conversation. Myron checks that requests, replies, token counts and restored prefixes match across launches. It refuses repeated timing records. Verify the model and runtime separately. The turn files cannot attest to which weights the server loaded.

Decode speed divides total timed tokens by total decode time. Follow-up speed excludes turn one. For each pair, Myron prices the change in cycle count at the stock cost per cycle. The remaining decode difference and the change in wait time explain the rest of the wall time. A negative time difference favors the candidate. The `wall_delta_s` section reports both the difference between the two launch medians and the median of the paired changes. They can disagree. Repeats of the same prompt measure timing variation only.

## Q24 pilot

I ran three adaptations on one RTX PRO 6000 and kept the original assistant as the control. Each arm saw the same 256 rows over 128 updates, with 1,210,705 sequence positions and 343,676 reply positions. I drew up to 32 anchors per reply. For this run use the command above with `--seed 20261230 --steps 128 --anchors 32 --greedy-holdout 64 --save-every 64 --reuse-gib 80` in place of the example values. The later arms reused frozen features. Their elapsed times exclude the first pass through the teacher.

Each arm drew 8,173 training anchors. In the joint run, 29,509 positions at width 8 and 40,471 at width 16 contributed to the objective. The two widths score some of the same tokens. These 69,980 positions include selector misses outside the top 16. Only the unary loss can train those misses directly.

I scored 1,691 anchors from 53 held-out turns in 16 conversation groups. Thirty prompts had at least 32,768 tokens. The longest had 118,170. Two greedy continuations stopped within 64 tokens and 51 reached the observation boundary. The table counts consecutive verified proposals per anchor. The held-out turns also selected the export for the Mac check.

| Assistant | Width 8 | Width 16 |
|---|---:|---:|
| Stock | 3.6180 | 5.1975 |
| Projection | 3.6144 | 5.1869 |
| Selector | 3.6162 | 5.1886 |
| Joint | 3.6233 | 5.1975 |

At width 8, the joint change was +0.0053 proposals with a paired 95% interval from -0.0281 to +0.0417. At width 16 it was zero. The fraction of width-8 prefixes surviving positions 2 through 5 averaged 53.95% before and 54.08% after. Of 840 first misses at those positions on stock, 12 came from the vocabulary filter, 200 from the unary head, 200 from ranking and 428 from the tree budget. The trained model reduced ranking misses to 190 but left 441 top-three candidates outside the tree. Changing the allocation also displaces other branches.

The [CUDA receipt](../benchmarks/receipts/glimmer_dflash2_q24_cuda.json) records a strict parity failure. On one 62-token MLX capture the teacher agreed on all eight checked argmax tokens. With identical inputs, the selector and ordered tree matched at all 22 proposal positions. Recomputing the full draft in BF16 changed two token choices and the order of some siblings. The connected paths still matched. The parity command retains its nonzero exit on this case. I treat replay as a diagnostic and check the export separately on the Mac.

The first CUDA restart changed 29,114 exported BF16 values across 19 tensors. Deterministic kernels and the cuBLAS workspace setting made the two-step restart check byte-identical. The reloaded scores also matched.

The objective draws on [block diffusion](https://arxiv.org/abs/2602.06036), [position-aware supervision](https://arxiv.org/abs/2605.18810), [overlap-based acceptance](https://arxiv.org/abs/2610.28355) and [TV fine-tuning](https://arxiv.org/abs/2611.00588). The replay weights here condition on the recorded token and use a separate stopping rule for greedy histories.

## Serving result on the 24 GiB M6

I kept the stock assistant. The [live results](../benchmarks/receipts/glimmer_dflash2_q24_m6.json) compare the joint export with stock on the same virtual Mac. Q24 verified every proposal. I used one client, temperature zero, low reasoning effort, affine8 KV and a 1,024-row draft window. The oMLX build includes ordered verification and a tree budget based on the cost of a second eight-row tile. Both assistants used that same build.

Each row reports medians of three fresh launches per assistant. I varied which assistant ran first. Each launch started with an empty cache and an unrelated warmup. The three requests in each conversation used fixed histories and ran to a natural stop. All 36 turn pairs matched in prompt, answer including reasoning, token counts and prefix reuse. Decode excludes the first token and wait in each turn. Wall time includes all three waits.

| Session | Stock tok/s | Joint tok/s | Cycles, stock → joint | Wall seconds, stock → joint |
|---|---:|---:|---:|---:|
| Short Python | 33.71 | 33.47 | 832 → 839 | 182.3 → 183.6 |
| Short prose | 17.82 | 17.86 | 1,488 → 1,486 | 257.7 → 256.8 |
| 33K Python | 29.81 | 30.08 | 791 → 782 | 592.9 → 591.8 |
| 33K prose | 15.83 | 15.90 | 1,527 → 1,515 | 694.0 → 694.3 |

Joint won 8 of 12 paired decode timings and 6 of 12 wall timings. On 33K Python it saved nine cycles each time. The median wall time fell by 1.10 seconds. On 33K prose it saved 12 cycles. Subtracting the unrounded wall medians gives +0.24 seconds. Taking the median of the three paired differences gives -0.96 seconds. Neither supports a consistent saving on prose.

I then used each actual answer and its reasoning in the next turn. All 12 turn pairs matched in this separate pass, which shares the four initial prompts with the fixed test. The 33K Python result changed from 30.43 to 30.38 tok/s and 33K prose from 15.93 to 16.06. Long prose gained decode speed in both tests. Its rolling test also finished 3.9 seconds sooner, while the fixed test took slightly longer.

Separate traces measure the fraction of ranked cycles retaining proposals through positions 2, 3, 4 and 5. The mean of those four fractions on 33K follow-ups rose from 42.91% to 43.67% on Python and from 18.47% to 18.98% on prose. On short Python it fell from 45.73% to 45.50%. Those traces are excluded from timing.
