# Glimmer 1.5, three concurrent requests on the M5 Pro

I used the [public Mac recipe](https://github.com/avifenesh/glimmer15-mac-recipe), a 64 GB M5 Pro, macOS 27.2 and MLX 0.32.5. The oQ4e target and INT4 assistant use groups of 128. At load time oMLX quantizes the assistant's 11 remaining linear layers to 4 bits in groups of 64. The 13 global layers use affine8 KV. The other 39 layers keep a dense sliding window.

## Installed engine 4: longer responses

The installed engine is [oMLX `glimmer15-recipe-4`](https://github.com/avifenesh/omlx/tree/glimmer15-recipe-4) at `f6dc5aa9`. It includes both the decode changes and the selective SSD prefetch and packed join changes. The earlier decode-only experiment used `4ff42dd0` and read all snapshots.

I ran the [released wheels](https://github.com/avifenesh/omlx/releases/tag/glimmer15-recipe-4) on the same cached 988K document, this time allowing 512 generated tokens per request. I ran three rounds with one request, followed by three rounds with three requests. The three-request test reused the loaded model. I repeated the sequence on a fresh process with `dflash_block_size=2` and `dflash_verify_mode="dflash"`, which verifies the anchor and one proposal each cycle.

| Mode | Sessions | Median decode tok/s each | Median first token, s | Median wall tok/s total | Peak so far |
|---|---:|---:|---:|---:|---:|
| [Adaptive](installed-988k.json) | 1 | 14.44 | 1.67 | 13.52 | 28 GB |
| Adaptive | 3 | 8.00 | 13.75 | 19.00 | 45 GB |
| [Fixed](fixed-988k.json) | 1 | 14.67 | 1.63 | 13.69 | 28 GB |
| Fixed | 3 | 7.75 | 14.20 | 19.15 | 45 GB |

All 24 responses reached the cap during reasoning. The three-session median wall times differed by less than a second: 80.86 s adaptive, 80.19 s fixed. That is smaller than the variation across rounds. I kept the adaptive default. Do not compare these rates directly with the 256-token test: the longer generations spread admission and calibration across more tokens.

## Engine 3 versus implicit masks and shorter draft blocks

I compared `glimmer15-recipe-3` (`c5c70c0d`) with [the two decode changes](https://github.com/avifenesh/omlx/compare/c5c70c0d...4ff42dd0). The first column in each pair is the installed wheel. The second uses the source checkout on the same installation. The changes keep causal masks inside packed attention and fit the anchors and proposals of a three-request batch into 15 matrix rows.

| Three concurrent requests | Responses per build | Decode tok/s each, before | After | Wall tok/s total, before | After |
|---|---:|---:|---:|---:|---:|
| Short | 12 | 24.93 | 26.75 | 61.53 | 63.16 |
| 64K cached | 12 | 15.59 | 16.76 | 41.8 | 44.9 |
| 988K cached | 9 | 5.12 | 6.45 | 9.5 | 11.3 |

At 988K the median round took 80.98 s before and 67.95 s after. Median server time to first token barely moved: 27.49 s and 27.26 s. The model was still reasoning at the 256-token limit on all 18 long responses. The baseline process peaked at 45 GB. I edited the running benchmark script, which interrupted peak collection after the last candidate round. That entry is null. All HTTP results were written and verified before the error. The server shut down cleanly. See `decode-comparison.json`.

## Adding selective SSD reads and packed views

I repeated the same three cached rounds with [both cache changes](https://github.com/avifenesh/omlx/compare/4ff42dd0...f6dc5aa9) on top of the decode changes. The server read 6.40 GiB per prefetch. Median cache reconstruction fell from 4.79 s to 1.02 s. Replacing the intermediate single-row copy helped in the isolated join test below, but this comparison cannot separate its effect from that of prefetch.

| Three sessions at 988K | Engine 3 | Decode changes | Decode and cache changes |
|---|---:|---:|---:|
| Median first token, server seconds | 27.49 | 27.26 | 13.37 |
| Median decode tok/s per session | 5.12 | 6.45 | 6.27 |
| Median wall seconds for 768 tokens | 80.98 | 67.95 | 57.65 |
| Peak process footprint reported by macOS | 45 GB | missing | 45 GB |

See `cache-comparison.json` for the three additional rounds. Each answer again reached the token cap while reasoning.

## What limits decode

I measured an operating limit for the current weights, exact attention and DFlash assistant. The projection and KV reads approach the Mac's measured read rate. That does not establish an absolute token limit: a better assistant can accept more tokens per read, and the cost of admitting and removing requests is separate.

I replayed [all 417 quantized target projections](projections.json) with synthetic BF16 inputs, retaining the outputs until the pass finished. I checked that their codes, scales and biases add up to the same 15,135,877,120 bytes as the checkpoint. Each shape alternated nine timed passes per route after three warm-ups. The largest per-layer relative L2 difference was 0.000104. This is a microbenchmark; it omits dependencies between projections, activations, norms and attention.

| Batch × positions | Stock MLX, ms | Verify routing, ms | Effective GB/s with verify routing |
|---|---:|---:|---:|
| 1 × 1 | 54.98 | 54.35 | 278.51 |
| 3 × 2 | 56.30 | 58.72 | 257.79 |
| 3 × 5 | 64.19 | 66.45 | 227.78 |
| 3 × 6 | 83.89 | 82.44 | 183.60 |
| 3 × 9 | 88.01 | 87.84 | 172.31 |

Stock MLX won several isolated shapes. On the server I also tested leaving target verification to MLX for 6 to 16 total positions, with drafting unchanged (`stock_` in `batch3` and `million5`). Across five rounds of three short responses of 384 tokens, mean wall throughput was 69.00 tok/s on the recipe and 69.29 on the alternative. At 988K with one verified proposal the [median stable three-request cycle](million5-stable.json) took 183.02 ms on the recipe and 185.15 ms on the alternative. I pooled 295 and 307 intervals respectively where the requested and actual depths both equaled one. I kept the current routing.

I synchronized after the target, sampling and draft operations in [a separate run](stage-medians.json). At 988K the most common verify used the anchor and one proposal per session. Over 128 cycles, the median was 189.33 ms: 167.59 ms on the target, 19.59 ms drafting, 0.64 ms sampling. A second proposal brought the cycle to 240.11 ms. On short prompts the most common verify was five positions per session. Its median was 106.28 ms: 83.22 ms target, 20.06 ms draft, 0.73 ms sampling. Medians of components need not sum to the median total.

The measured cycle excludes request admission and time between calls. One 3.34 s cycle includes the first request leaving. I retained it in the trace and in the median. Memory release still waits 50 ms after each large replaced bank synchronizes. I kept the precaution for [oMLX #435](https://github.com/jundot/omlx/issues/435).

One read of the stored projection weights and three independent global KV banks at 988,211 tokens is 35.49 GB. At the best synthetic read median of 279.72 GB/s, that would take 126.86 ms. The measured target forward took 167.59 ms, equivalent to 211.74 GB/s under this accounting. It includes attention math, sliding windows, activations and dispatch. This estimate assumes the full output head and one read of every packed bank. It is not a hardware counter.

For an independent check, the short target forward with two positions per request took 74.20 ms. The isolated two-position attention over three 987,136-token rows took 6.62 ms per global layer. Adding 13 such calls gives 160.25 ms, within 7.34 ms of the measured long target forward. That comparison already counts the short attention once. It checks the scale of the costs. The fastest complete long cycle at this width took 176.42 ms, against the 189.33 ms median. I would not extrapolate either duration to a different assistant or prompt.

I repeated the 1 GiB read test later and saw 260.19 GB/s. At that rate the same single pass takes 136.38 ms. For a single session the target-only step at 988K took 89.03 ms against a one-read estimate of 78.36 to 84.24 ms. The short step took 64.50 ms against 54.12 to 58.19 ms. The profiler restores each sliding window and resets the write cursors between measurements. The old version let the short prefix grow between samples.

Those target-only times are from `wheel3-profile.json`. Its old split breakdown subtracted medians across different samples. Use [the paired rerun](profile-paired.json) for the breakdown: it subtracts components within each timed call and records the layout separately at every depth. I measured 87.91 ms at 988K and 69.08 ms at 512 tokens on that rerun. I added a real 2,048-token prefill to check the packed dtype and shape alongside the fabricated cases.

## Reproduce the server comparison

Install the recipe and start `./serve.sh` in its directory. The examples below run from the Myron checkout. All three requests use temperature 1, top-p 0.95, top-k 64 and high reasoning effort. The short test replaces the session ID on every request and discards one warm-up round.

```sh
cat > tasks.jsonl <<'EOF'
{"name":"python","prompt":"Implement an LRU cache class in Python with O(1) get and put, with type hints, then write three unit tests for it."}
{"name":"essay","prompt":"Write a 400-word essay on why the Roman Republic collapsed."}
{"name":"sql","prompt":"Given tables orders(id, customer_id, total, created_at) and customers(id, name, country), write a SQL query for the top 5 customers by revenue in each country for 2025, then explain how it works."}
EOF
python3 tools/quant/conc_bench.py 8017 glimmer15 tasks.jsonl --names python,essay,sql \
    --rounds 4 --max-tokens 256 --out short.json
```

For the cached test, supply a local UTF-8 file as `prose.txt`. I used the prose portion of a held-out panel. The script repeats and trims the text to four characters per unit of `--size`. Your tokenizer count and acceptance rate will depend on the text. Check `prompt_tokens` and `cached_tokens` in each result. A long prompt can take hours to read from scratch. Populate the cache with one session first, then prime each question before timing the three together.

```sh
for sessions in 1 3; do
    python3 tools/quant/conc_depth.py 8017 glimmer15 prose.txt --plain --size 70000 \
        --session recipe-64k --sessions "$sessions" --rounds 1 --max-tokens 64 --out "prime-$sessions.json"
done
python3 tools/quant/conc_depth.py 8017 glimmer15 prose.txt --plain --size 70000 \
    --session recipe-64k --sessions 3 --rounds 4 --max-tokens 256 --out middle.json
```

For the larger test I used `--size 1100000 --session big-1100000 --rounds 3` and a 70 GiB SSD budget. I retained the original prompt date on that server so it could reuse the existing 483-block prefix. On a new installation, keep the default empty date across all runs. Restart the server between builds and use the same cache. The cached tests count the first timed round, including compilation.

Add `--recall --max-tokens 832 --rounds 1` to ask three questions about the identifier on the first line. The test requires a normal stop and an exact answer in the requested format. [All six requests](recall.json) passed on `f6dc5aa9`, three at 64,288 tokens and three at 988,216. This checks one item at the beginning of the document. It tells you little about the quality of a summary or recall from the middle.

Each server rate is the median of individual requests' `generation_tokens_per_second`. For wall throughput, divide the sum of completion tokens by elapsed time from submission through the last response and take the median over rounds. A capped sample may consist entirely of reasoning. These timings do not score the quality of the answers. `glimmer_cycles.py SERVER_LOG --out cycles.json` counts emitted tokens separately from the nominal accepted drafts plus one per verification cycle. The server log includes warm-up requests.

## Memory budget

I counted 17,768,810,496 bytes of target tensors including vision and 1,790,335,488 bytes in the draft checkpoint. The 11 BF16 projections converted at load contain `(10 × 1,664 + 256) × 6,656` elements. Allowing 4 bits per code and 4 bytes of scale and bias per 64 codes gives about 1.52 GiB for the loaded assistant.

At 988,215 tokens each global layer stores two heads of keys and values, each with 128 one-byte codes and one four-byte scale. That is `988215 × 13 × 2 × 2 × 132` bytes per session. The sliding windows add `39 × 2048 × 2 × 2 × 128 × 2` bytes each. With the full model resident, that adds up to **24.46 GiB for one session** and **37.25 GiB for three** before temporary buffers, allocator slack, the drafter's context and the operating system. I did not run a 24 GB or 48 GB Mac.

## Isolated measurements

I used upstream `ac72c2f8` as the baseline for each of the following changes. The files prefixed `stock` or suffixed `-stock` are from that checkout. The scheduler there differs from the recipe, which waits after synchronizing each large replaced bank.

| Measurement | Main | Change |
|---|---:|---:|
| [SSD prefetch](https://github.com/avifenesh/omlx/tree/perf/rotating-ssd-prefetch) on 483 blocks, process reads | 43.12 GiB | 6.40 GiB |
| Same pass, median elapsed time, three runs | 1.688 s | 0.272 s |
| [Second row joins](https://github.com/avifenesh/omlx/tree/perf/packed-single-merge), one packed global layer | 26.18 ms | 14.15 ms |
| Third row joins, same layer | 26.24 ms | 20.02 ms |
| [Mask and global attention](https://github.com/avifenesh/omlx/tree/perf/glimmer-implicit-mask), 987,136 tokens, two queries | 12.02 ms | 12.71 ms |
| Same, three queries | 17.78 ms | 16.19 ms |
| Same, nine queries | 55.20 ms | 45.91 ms |

The read test used a 988,236-token chain. I ran main first, reversed the order for the second pair and ran main first for the third. The first main pass took 4.77 s. The passes share the OS page cache. Each earlier block contains 39 rotating snapshots that the last block supersedes. All global tensors and the final block still get read.

For joins, each number is the median of seven runs after two warm-ups, with 988,209, 988,215 and 988,211 tokens. On the recipe, the second join changed from 241.96 to 152.77 ms per layer and the third from 227.68 to 235.62 ms. These times include allocator and safety waits. They varied widely. The upstream timing gain does not predict the same gain for an entire request.

All eight mask cases had the same output digest on main and the mask branch. With main's chunked attention the implicit mask lost time for two queries at 987K and for two to five queries at 64K. The recipe also has the rows kernel from [#6651](https://github.com/jundot/omlx/pull/6651). I checked nine launch widths there. At 987K and two queries the default of 320 SIMD groups took 6.48 ms, fastest in the sweep. Changing partition boundaries also changed rounding. `partitions.json` pairs median milliseconds with the maximum absolute difference divided by the largest absolute reference value.

I also timed the assistant alone. On upstream main a nine-position block took 26.13 ms for three requests. [The tile change](https://github.com/avifenesh/omlx/tree/perf/glimmer-tile) took 26.99 ms for five positions, so I saw no isolated win on main. In the recipe, which also includes the projection routing from [#6641](https://github.com/jundot/omlx/pull/6641), the same width change went from 31.43 to 22.08 ms. The full server also spends less time in target verification. I used synthetic captured states, the real quantized assistant, 140,994 selected head rows, six warm-ups and 15 measured calls per shape. Active MLX memory rose by 17,774,443,520 bytes after loading the target and 19,403,863,552 bytes in total with the assistant.

Use the recipe's Python interpreter for these commands. To compare source checkouts set `PYTHONPATH` to each oMLX tree with its native kernels built. Run each command alone on the GPU.

```sh
P="$HOME/glimmer15/venv/bin/python"
T="$HOME/glimmer15/models/glimmer15"
D="$HOME/glimmer15/drafter"
"$P" tools/quant/glimmer_bandwidth.py "$T" "$D" --out bandwidth.json
"$P" tools/quant/glimmer_projections.py "$T" --out projections.json
"$P" tools/quant/context_depth_profile.py "$T" --format affine8 --depths 0,2048,64000,988000 --real-depths 2048 \
    --chunk 256 --rows 2,3,4,5,6,8,9,12,16 --runs 2 --step-runs 8 --final-layer --out profile.json
"$P" tools/quant/affine_batch_mask.py --out masks.json
"$P" tools/quant/affine_batch_mask.py --model-mask --out model-mask.json
"$P" tools/quant/affine_batch_mask.py --partitions --out partitions.json
"$P" tools/quant/glimmer_draft_cost.py "$T" "$D" --out draft.json
"$P" tools/quant/glimmer_join.py --out join.json
"$P" tools/quant/glimmer_prefetch.py "$HOME/glimmer15/cache" --out prefetch.json
```

`glimmer_bandwidth.py` reads 1 GiB in five launch configurations and checks the reduction. Dividing the projection weights by the fastest median gives a single-pass estimate. A real forward also includes computation, cache reads, temporary buffers and scheduling. `context_depth_profile.py` uses a real 512-token prefix for the short case. The two longer cases use synthetic packed global KV and populated sliding windows. The component breakdown forces extra synchronization, so its sum can exceed the normal forward time.

`affine_batch_mask.py` checks packed attention on three rows with different padding and committed ends. The default run excludes mask creation. `--model-mask` includes the Glimmer mask dispatch and one global attention operation with synthetic data. The assistant probe uses real weights and synthetic hidden states; `--automatic` measures the default draft width. `glimmer_join.py` verifies all codes, scales and padding after each synthetic join. `glimmer_prefetch.py` reads the longest complete chain in an idle cache and measures process reads, which can include pages already in RAM.

For a breakdown of real batched decode, replace the `omlx` executable in the launch command with `"$P" tools/quant/glimmer_stage_profile.py stages.jsonl` and keep `serve` and the remaining arguments. Use one workload per log and run `python3 tools/quant/glimmer_cycles.py stages.jsonl --stages --out medians.json`. Extra GPU barriers separate target, sampling and drafting. The remainder includes scheduler work inside the cycle, rollback and any synchronization. Compare these figures only within an instrumented run.

## Exploratory runs

`batch1` and `million1` use the third engine. `million2` tests the implicit mask against it. `batch2` and `million3` use the implicit mask throughout. Each file covers one instrumented server process. `base` is adaptive verification, `dN` requests N proposals after the first cycle, `bN` sets the draft block width including the anchor, `wide` uses the trained width, `mask` keeps the mask implicit and `g128` tries another projection kernel. `aN` stops when the mean cumulative draft probability falls below N percent. `ax` estimates the threshold from measured cycle times. These are experiments, not installer settings.

The three-row intervals count one plus the mean accepted proposals per row, divided by the measured cycle time. This nominal rate excludes restores, joins, ordinary decoding and any tail after a request leaves. Only the HTTP measurements cover the entire round.

`million4` uses `f6dc5aa9` with the same document and one verified proposal. I ran draft blocks of five, two and three positions, then the adaptive default, then the reverse order (`r`). The first five-position run includes compilation. On the return pass the three fixed widths reached 8.45, 8.38 and 8.46 nominal tok/s per session during shared intervals. Shrinking the block below five did little. The adaptive run reached 7.50. Fixed depth one still has an advantage on this document, but it sacrifices the extra accepted positions that pay off on short inputs. I kept the adaptive default.
