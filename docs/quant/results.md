# Checkpoint comparisons

I measured how closely each checkpoint follows the original model's next-token probabilities. **Lower KL divergence is better.** Top-1 agreement counts how often the two models pick the same next token. Neither metric tells you whether the answer is correct.

I used the reference model's 128 most likely tokens and grouped the remaining probability into one bucket. The tables report mean forward KL in nats per scored token. Compare rows within a model, since the two models use different evaluation sets.

## Qwen4-35B-A3B

I scored 49,749 assistant positions from 120 conversations, 24 per domain. I excluded exact first-user-message matches from chat calibration. I also used these scores to revise the allocation, so this is a development comparison.

I loaded each checkpoint in ExLlamaV3 on an RTX PRO 6000 Blackwell. **Loaded** includes the cache. **Peak** is the highest PyTorch allocation during scoring. Both figures exclude the 20.8 GB CPU embedding table and the optional speculative model. The cache column gives reserved capacity. The scoring sequences were at most 2,048 tokens.

| Build | Cache | Loaded (GiB) | Peak (GiB) | Mean KL | Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Mia v2 24 GB](https://huggingface.co/Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-24GB) | 16K | 18.970 | 20.541 | 0.040412 | 95.14% |
| [turboderp 4.17](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3/tree/4.17bpw_h5_ng8) | 16K | 19.411 | 20.982 | 0.035726 | 95.30% |
| drinkme 24 GB | 16K | 19.345 | 20.916 | 0.035037 | 95.54% |
| drinkme 24 GB | 64K | 20.394 | 21.965 | 0.035037 | 95.54% |
| [turboderp 5.13](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3/tree/5.13bpw_h6_ng8) | 64K | 24.269 | 25.840 | 0.021933 | 96.41% |
| drinkme 32 GB | 64K | 26.013 | 27.584 | 0.018351 | 96.81% |
| [turboderp 6.08](https://huggingface.co/turboderp/Qwen4-35B-A3B-exl3/tree/6.08bpw_h6_ng8) | 64K | 28.019 | 29.590 | 0.017301 | 96.85% |
| drinkme 6.0 bpw | 64K | 28.013 | 29.584 | 0.016675 | 96.87% |

### Where the ranking changes

On multilingual text, turboderp 4.17 had lower KL than my 24 GB build. At 64K, my 32 GB build used 2 GiB less than my 6.0 bpw build, with the largest KL difference on multilingual text.

| Mean KL | Software | Agentic | Prose | Structured | Multilingual |
| --- | ---: | ---: | ---: | ---: | ---: |
| turboderp 4.17 | 0.01923 | 0.03076 | 0.05067 | 0.03053 | 0.05512 |
| drinkme 24 GB | 0.01774 | 0.02727 | 0.04640 | 0.03057 | 0.06296 |
| turboderp 5.13 | 0.01199 | 0.01855 | 0.02734 | 0.01912 | 0.03792 |
| drinkme 32 GB | 0.01034 | 0.01481 | 0.02236 | 0.01674 | 0.03221 |
| turboderp 6.08 | 0.00888 | 0.01552 | 0.02048 | 0.01720 | 0.02894 |
| drinkme 6.0 bpw | 0.00871 | 0.01434 | 0.01983 | 0.01629 | 0.02867 |

### What changed between builds

My first 24 GB attempt measured 0.05378 mean KL. The next build improved to 0.03864 but still assigned 3 bits to gate and up in some late layers. I redistributed bits so the lowest gate/up rate was 3.5. KL fell to 0.03504 at the same measured allocation. Several layers changed together, so this comparison cannot isolate the effect of the minimum. Use [`--min-gate-up-k 3.5`](layer-frontier.md#matrix-minimums-and-layer-averages) to enforce that condition in a new plan.

### RTX 4090 fit check

I ran the [24 GB checkpoint](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-EXL3-24GB/tree/0f66aed15f29b6cba390ec5a219482f2245baba8) on an RTX 4090 in ExLlamaV3 1.7.4. I reserved a 16,384-token, 16-bit cache for one sequence and mapped the embedding table from disk. The highest device memory reading from `nvidia-smi` was 19,739 MiB with the base model and 20,137 MiB with the two-token draft enabled. I sampled every 250 ms, so a shorter peak could fall between readings.

Both runs completed 16 uncached generations of 192 tokens. The prompts were 41–70 tokens long. This checks that the model loads and generates with that cache reservation. The 64K measurements above still come from the workstation.

### Tether memory check

I measured the CUDA pool on an RTX 5090 Laptop GPU with the 24 GB checkpoint in Memra. Loading [Tether v4](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-Tether/tree/c394ae253056d411d9d504c40720f21747ad2074) added 787,128,960 live bytes. The separate host codebooks are outside the CUDA pool.

With capacity fixed at 1,100 tokens and a 256-row residual ring, I measured the [extra storage for rolling back rejected tokens](tether-pool.json). At two verification rows it was 139,493,384 bytes. At nine it was 587,005,988 bytes. The planner matched every width in between. One row holds the known next token, so nine rows test eight proposals. These figures isolate rollback storage, not peak generation memory.

With [prefix-only snapshots](tether-prefix-pool.json) on an RTX PRO 6000 Blackwell Max-Q workstation, the same allocation fell to 76,578,824 bytes at width two and 524,091,428 at width nine. The final recurrent state is already live. Skipping its duplicate saves 62,914,560 bytes per sequence across 30 recurrent layers. I checked all eight widths and both scan implementations. `--prefix-rollback` applies this layout to Tether and DFlash2, which share Memra’s verifier.

### DGX Spark fit check

On one 128 GB DGX Spark, I loaded the 6.0 bpw build with a 1,048,576-token cache and generated short replies. CUDA allocated 49.56 GiB and Linux reported 63.89 GiB available. I haven't tested a million-token prompt.

## DeepSeek-V4.1-Flash-1214

I compared both quantizations with the native 1214 model on 254,846 positions from 199 conversations. Code accounts for 165,450 positions, so I also report the average with equal weight for each of the eight domains.

| Build | Core weights | Mean KL | Equal-domain KL | Top-1 |
| --- | ---: | ---: | ---: | ---: |
| [Mia v3 2.9 bpw](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) | 199.00 GiB | 0.02145 | 0.03201 | 95.53% |
| [drinkme 2.8 bpw](https://huggingface.co/Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw) | 189.67 GiB | 0.01462 | 0.02460 | 96.43% |

Core weight sizes exclude the two upstream Engram files. On two 128 GB Sparks I retrieved an exact code from 1,048,064 uncached input tokens. That single request took 525.4 seconds to the first token. The follow-up reused the entire prefix and started in 2.71 seconds. See the [launch recipe](https://github.com/avifenesh/drinkme/tree/serve/deepseek-1214-spark/recipes/deepseek-1214-spark#quick-start) and [per-request results](https://github.com/avifenesh/drinkme/blob/serve/deepseek-1214-spark/recipes/deepseek-1214-spark/RESULTS.md#current-text-profile) for the workload and memory limits.
