# Measurements on two 128 GB DGX Sparks

I used the [1214 2.8 bpw weights](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw/tree/a3b1cfea181a49f459b0a7874b98cb1a94837472) with TP2, disk-backed Engram and confidence-based DSpark up to five drafts. The [launch recipe](README.md) includes the settings and model checks. All requests here used temperature 0 with thinking off, except the tokenization fixtures that explicitly request thinking.

## Current text profile

I ran `pair.py launch` without `--tune` on December 16. With the weights and compiled extensions already on both hosts, the server [answered its first question](measurements/lean/launch.log) 219.6 seconds after startup began. vLLM reported **96.64 GiB loaded per rank** on the [head](measurements/lean/startup-0.log) and [worker](measurements/lean/startup-1.log), 1,114,407 shared KV tokens and a 1,048,576-token limit per request, including chat framing and output.

### First launch from a public clone

I repeated the quick start from a [fresh public checkout](https://github.com/avifenesh/drinkme/tree/fbfd7b2b338be86c9fb97f03683eeaf2ae819681/recipes/deepseek-1214-spark) with the default paths and empty verification and compilation caches. The image and weights were already on each Spark. I supplied the two SSH names and a shutdown deadline. The launcher detected both RoCE ports, hashed 112 files per node and ran the loader, chat and GPU checks. [Extension build times](measurements/lean/clean/launch.log) summed to 295.1 and 294.2 seconds on the two nodes, in parallel. The 305.8 seconds from starting vLLM to the first correct answer **exclude** file verification and compilation.

The [head](measurements/lean/clean/startup-0.log) and [worker](measurements/lean/clean/startup-1.log) used the same RDMA device and memory settings. I ran the `ask` example, verified [all seven tokenization fixtures and arithmetic](measurements/lean/clean/smoke.jsonl), then ran `down` and confirmed that both containers had stopped.

### Cold input with a warmed server

I used a new synthetic journal and a new cache salt for each test. The API reported zero cached prompt tokens for both. Each answer matched the hidden code exactly. The follow-up asked for 256 tokens of counting and returned 1 through 128. The last column is the counting rate, not the rate of the seven-token retrieval answer.

| Input tokens | Cold TTFT | Reused tokens | Follow-up TTFT | Counting decode |
|---|---:|---:|---:|---:|
| [65,536](measurements/lean/65536.jsonl) | 29.27 s | 65,536 | 0.53 s | 124.45 tok/s |
| [1,048,064](measurements/lean/1048064.jsonl) | 525.44 s | 1,048,064 | 2.71 s | 134.78 tok/s |

The longer prompt hid the code after 18,870 of 58,221 records. The follow-up finished at 1,048,348 total tokens, 228 below the per-request limit. Linux `MemAvailable` reached a minimum of [3.61 GiB on the head](measurements/lean/memory-0.csv) and [4.76 GiB on the worker](measurements/lean/memory-1.csv), sampled every 500 ms. This is one retrieval at each length on an otherwise idle pair. It doesn't establish long-running stability or accuracy across arbitrary million-token tasks.

To run the same test on the head with a new code:

```bash
python3 ~/.cache/drinkme-1214/recipe/probe.py long --length 1048064 --followup
```

The text profile now processes up to 3,072 prompt tokens per chunk. The prompt kernel reuses a gate buffer for its down projection, allocates FP32 partials only on fallback and gives each CUDA stream its own dense workspace. The [startup check](check_scratch.py) compared reused and separate outputs bit for bit on both ranks, including the 1,024/1,025-row transition. It measured 240 MiB less scratch for the test allocation. This check isolates buffer reuse; changing the chunk size can still change floating-point results.

### Short prompts on this profile

I used set B, one warmed stream and a 384-token cap. All three prompts triggered the five-run rule below. Each [response hash](measurements/lean/decode.json) matched the corresponding short-prompt run on the earlier recipe. I kept the slower fourth code and essay runs in the ranges. These were separate boots, not a controlled speed comparison.

| Prompt | Input | Output | Median TTFT | Median decode | Range, tok/s |
|---|---:|---:|---:|---:|---:|
| Python LRU cache | 43 | 384 | 156 ms | 93.81 tok/s | 81.25–94.51 |
| Printing press essay | 23 | 376 | 126 ms | 53.01 tok/s | 50.81–53.30 |
| Counting, one number per line | 23 | 384 | 128 ms | 135.04 tok/s | 134.49–135.67 |

[Tokenizer and arithmetic](measurements/lean/smoke.jsonl), [two-turn tool use](measurements/lean/tools.jsonl) and [text-only image rejection](measurements/lean/text-only.jsonl) also passed.

After the long request finished, I ran the [set A concurrency test](measurements/lean/concurrent.jsonl). Each group started its streams together. I reversed the order of the three group sizes on alternating repetitions. All 70 responses reached 256 tokens. These are short requests, not concurrent million-token requests.

| Streams | Median aggregate over five groups, tok/s | Range, tok/s | Median individual TTFT | Median individual decode |
|---|---:|---:|---:|---:|
| 2 | 74.90 | 65.96–75.22 | 307 ms | 44.81 tok/s |
| 4 | 103.16 | 102.28–107.90 | 440 ms | 35.70 tok/s |
| 8 | 138.93 | 134.07–140.62 | 772 ms | 25.65 tok/s |

## Earlier public recipe and policy comparison

I started both ranks from [the public recipe at `6016159`](https://github.com/avifenesh/drinkme/tree/601615986894241571c91af17d335f2e9bac7901/recipes/deepseek-1214-spark) on December 16. I used the text profile, a 1,048,576-token limit and `--tune` to record DSpark decisions. **The short prompts below used only 23 or 43 input tokens.** I warmed each prompt with 32 output tokens, then ran it three times. I extended to five when the range exceeded 0.5% of the median. [Request timings and response hashes](measurements/policy/decode.json).

| Set B prompt | Input | Output | Repeats | Median TTFT | Median decode | Range, tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Python LRU cache | 43 | 384 | 5 | 156 ms | 94.11 tok/s | 92.35–94.53 |
| Printing press essay | 23 | 376 | 3 | 128 ms | 53.27 tok/s | 53.19–53.42 |
| Counting, one number per line | 23 | 384 | 5 | 131 ms | 134.80 tok/s | 134.56–135.39 |

I also ran [five groups at each concurrency](measurements/policy/concurrent.jsonl), alternating ascending and descending order. All 70 streams reached 256 output tokens with no cached prompt tokens. Aggregate throughput includes prefill and runs from the first request to the last response. The other columns pool individual streams.

| Simultaneous set A requests | Median aggregate, tok/s | Range, tok/s | Median stream TTFT | Median stream decode |
|---|---:|---:|---:|---:|
| 2 | 69.36 | 67.49–75.72 | 297 ms | 45.01 tok/s |
| 4 | 102.42 | 100.25–108.66 | 516 ms | 34.75 tok/s |
| 8 | 136.85 | 132.33–138.19 | 817 ms | 24.68 tok/s |

### Why the default draft policy stayed

I screened fixed depths 0–5 with three 192-token runs per prompt. The essay peaked at two drafts; code and counting peaked at five. Depth zero still runs the drafter. I then compared three cost tables based on measured round times with the installed confidence policy. In five alternating repetitions at a 384-token cap, the geometric mean of the three prompt medians was **87.58 tok/s with the original table and 87.53 with the best challenger**. I kept the original. [All 120 timed requests](measurements/policy/policies.json) include the output hashes and round counts.

Repeated responses matched within each prompt in the short table and the cost-table comparison. In the fixed-depth screen one essay changed at output token 92. A separate [111-token diagnostic](measurements/policy/prose.json) found tied top log probabilities for “mechanical” and “modified” there, and for “was” and “stands” at token 18. I saw both openings even with temperature zero. Don't rely on byte-identical prose across calls.

## Original short-prompt run

I used local overlays on the pinned image for the original run. [Full client results](measurements/original/decode_set_b.json) from December 15, 2026: one stream, three warmed repetitions per prompt, 384 output tokens maximum. All three texts matched within each prompt. Decode excludes time to first token (TTFT) and uses `(completion tokens − 1) / (last content chunk time − first content chunk time)`.

| Set B prompt | Input | Output | Median TTFT | Median decode | Range, tok/s |
|---|---:|---:|---:|---:|---:|
| Python LRU cache | 43 | 384 | 150 ms | 94.86 tok/s | 94.85–94.90 |
| Printing press essay | 23 | 376 | 140 ms | 51.53 tok/s | 45.89–53.49 |
| Counting, one number per line | 23 | 384 | 146 ms | 135.67 tok/s | 135.10–135.90 |

Counting is particularly easy to predict. The essay varied the most. The [original multi-stream client](measurements/original/concurrent_2_4_8.json) recorded 133.46 and 126.92 tok/s **aggregate** across eight streams, including prefill, 256 tokens per stream. That file does not record which prompt set was used.

To reproduce the workloads, run this on the head while the server is idle. The client runs the listed streams in order; I reversed the order on alternate repetitions for the table above.

```bash
curl -fsSL https://raw.githubusercontent.com/bertholomus/TensorFold/fe6f9f7b373db76422ddfa121577238474c0a1b7/tools/dsv41/kit_bench.py -o kit_bench.py
echo '83a4fbeb987032f906cf00d3f6c9dd2fad47dd675e75dd498c4c4188d63a6c0d  kit_bench.py' | sha256sum -c -
python3 kit_bench.py --base http://127.0.0.1:8000 --model dsv41 decode --set b --tokens 384 --reps 3
python3 kit_bench.py --base http://127.0.0.1:8000 --model dsv41 concurrent --set a --streams 2,4,8 --tokens 256 --reps 5
```

## Cold retrieval and cached follow-up

The following measurements used the earlier 4,608-token chunks. See [current text profile](#current-text-profile) for the 3,072-token runs.

On December 16 I started from the pinned public image and empty extension caches. I loaded 96.73 GiB per rank in the text profile. vLLM reported 1,065,762 shared KV tokens, a per-request ceiling of 1,048,576 and a maximum concurrency of 1.02× at that length. I enabled `--tune` for policy telemetry with the original cost table.

Each row is **one** new synthetic journal with a random code in the middle half, a unique cache salt, zero cached input tokens and an exact answer. I then kept the conversation and requested 256 tokens of counting. The final column measures that follow-up only. The seven-token code arrives in bursts; its raw streaming rate is too short to interpret.

| Input tokens | Cold TTFT | Reused tokens | Follow-up TTFT | Counting decode |
|---|---:|---:|---:|---:|
| [8,192](measurements/text/8192.jsonl) | 8.54 s | 8,192 | 0.91 s | 118.15 tok/s |
| [65,536](measurements/text/65536.jsonl) | 50.61 s | 65,536 | 0.53 s | 126.41 tok/s |
| [262,144](measurements/text/262144.jsonl) | 118.79 s | 262,144 | 0.93 s | 124.99 tok/s |
| [1,000,000](measurements/text/1000000.jsonl) | 606.41 s | 999,936 | 2.76 s | 131.58 tok/s |

The cold timings include tokenization, remaining first-use compilation and prefill. They show that a single long request fits, not that every question at that depth is answered correctly. The million-token run left as little as 1.76 GiB and 3.22 GiB available on the two hosts, sampled every 500 ms. About 74 minutes after the last request, the idle head fell below the 1.5 GiB guard and stopped. I added a peer heartbeat so that losing one node also shuts down the other.

```bash
python3 ~/.cache/drinkme-1214/recipe/probe.py long --length 1000000 --followup
```

## Chat and images

I ran `launch --profile vision` with the current prompt kernels. The [head](measurements/lean/vision/startup-0.log) and [worker](measurements/lean/vision/startup-1.log) each loaded 97.03 GiB. The server reported 238,480 shared KV tokens and a 131,072-token limit per request. The target sees images; the DSpark draft model sees only text.

The [vision smoke test](measurements/lean/vision/smoke.jsonl) matched all seven reference token sequences through `/tokenize` and answered the arithmetic request correctly. The [two-turn tool test](measurements/lean/vision/tools.jsonl) returned the requested JSON arguments and then the correct shelf number with literal control strings in the tool result.

The same question produced the right color and shape on all [four 640×640 PNGs](measurements/lean/vision/vision.jsonl). A [130,336-token request](measurements/lean/vision/vision-long.jsonl) placed a picture first and a random code after 2,510 of 7,221 records. With zero cached input tokens it returned the exact code, color and shape in 77.80 seconds to first token. Available memory reached [5.92 GiB on the head](measurements/lean/vision/memory-0.csv) and [7.30 GiB on the worker](measurements/lean/vision/memory-1.csv).

The earlier recipe also passed [text tokenization](measurements/text/smoke.jsonl), [text-only image rejection](measurements/text/text-only.jsonl), [vision tokenization](measurements/vision/smoke.jsonl), [tools](measurements/vision/tools.jsonl) and [four images](measurements/vision/vision.jsonl). Its [130,336-token test](measurements/vision/vision-long.jsonl) took 53.54 seconds to first token. These were single requests with different journals on separate boots. They check basic image handling, not comparative speed, OCR or general visual reasoning.
