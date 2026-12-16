# Scoring known Qwen4 tokens with serial decode arithmetic

I scored 64 known tokens at a time after a 192-token prefill. On the **BF16 Qwen4-35B-A3B** text model, the result matched serial decoding bit-for-bit on **254,279,680 logits**. The 40 layer timings summed to **341 ms vs 2,569 ms** on the first window, a 7.53× ratio of medians. This speeds up teacher-forced evaluation. It requires the suffix tokens in advance.

Ordinary wide prefill [changed 45 of 1,024 argmaxes](qwen4-phase.md) on the same tokens. For comparing quantizers I want a fast dense reference that follows the path a cached request actually took. The [new evaluator](../src/drinkme/mlx_decode.py) uses live routing. It reads neither saved expert IDs nor future labels.

## What matched

On an Apple M5 Pro with MLX 0.32.5, I compared 16 disjoint WikiText-2 windows to [the archived serial run](../results/qwen4-bf16-phase.json). The [measurement](../scripts/check_qwen4_decode.py) streamed the same 33 source shards and checked all 1,102 text tensors. It required:

* The exact BF16 four-stream residuals and ordered top-eight expert IDs across all 16 windows after every layer. The selected sets for the final 64 rows also matched the prior fingerprints.
* The exact 248,320 BF16 logits at each of 1,024 positions, checked against a separate one-row mixer and head on those matched residuals. All label likelihoods matched the original serial run, with mean NLL 2.401517 nats.
* On the timed window, equality of the suffix residuals, ordered IDs and 102 terminal cache arrays spread across 40 layers, including each GDN state, convolution history, PLE history, attention KV and index cache. The [synthetic checks](../tests/test_mlx_decode.py) also change future values and continue one token after two unequal chunks.

## Timing the suffix

I primed a fresh cache before each arm and kept the layer resident. After one warmup per arm I ran five alternating pairs per layer, reversing the starting arm on odd layers. The serial arm used 64 calls to the normal decoder layer, evaluating each result immediately. The batched arm used one call and evaluated the full suffix. Both returned the residuals, IDs and cache. Hashing, prefill, loading, the final head and scoring were outside the timed region.

| Work on window zero | Serial | Batched | Ratio | Range across five pairs |
|---|---:|---:|---:|---:|
| All 40 layers | 2,569.11 ms | 341.05 ms | 7.53× | 7.50–7.55× |
| 30 GDN layers | 1,971.28 ms | 258.61 ms | 7.62× | 7.58–7.65× |
| 10 full-attention layers | 596.53 ms | 82.30 ms | 7.25× | 7.15–7.27× |

I summed layer durations at each repetition index and took the median of the five sums. The batched arm won 200 of 200 individual layer pairs. These are [component times](../results/qwen4-bf16-decode.json) on one input, including Python calls and synchronization. They do not measure an end-to-end serving request. The PLE layer uses the pinned study's on-demand lookup of selected rows.

## How it works

* **Projections.** MLX can [fold contiguous rows into a single matrix multiply](https://github.com/ml-explore/mlx/blob/cfc675e9e59cb6ee29a647cf8fe87ef844eff879/mlx/backend/metal/matmul.cpp#L1606-L1616). Four padding elements between adjacent inputs let the batch retain a `1 × K` matrix per row while sharing one view of the weights. No padding enters the dot product.
* **Routed experts.** The evaluator gathers in the router's own order. It avoids the [sort at 64 IDs](https://github.com/avifenesh/mlx-lm/blob/88df6e796caeaf59eb98af3f4564c8b119fac177/mlx_lm/models/switch_layers.py#L198-L220) that takes a different matrix path. A single step uses eight IDs.
* **Attention.** Four queries at a time with eight query heads per KV head keep the product at 32. Each group sees its own KV prefix with a causal mask aligned to the end. This [avoids the split path](https://github.com/ml-explore/mlx/blob/cfc675e9e59cb6ee29a647cf8fe87ef844eff879/mlx/backend/metal/scaled_dot_product_attention.cpp#L43-L63). The index cache advances normally. The view rejects a sequence that would need sparse selection beyond the 2,048-token budget.
* **GDN.** The original convolution and recurrent scan take all 64 projected rows together. With matched inputs they preserved serial state. No speculative acceptance or rewind is involved.

## Use and replay

Use a loaded evaluation-mode Qwen4 text layer with a fresh, unpadded cache primed on its prefix. `hidden` contains the known suffix's inputs to this layer, including all four residual streams. `ids` contains the same suffix token IDs. The call advances this layer's cache. The returned IDs are observations, not inputs to the next layer.

```python
from drinkme.mlx_decode import DecodeLayer, decode_head

view = DecodeLayer(layer)
hidden, expert_ids = view(hidden, ids, cache)
# After all layers:
logits = decode_head(model.model.hyper_connection_mixer, model.lm_head, hidden)
```

The view is opt-in. I checked one unpadded sequence, ordinary KV caches, FP32 GDN state and the pinned software, device and window lengths. For other configurations, compare against their own serial arithmetic before using these primitives to score quality.

From the repo root or unpacked source distribution, replay the [receipts](../scripts/report_qwen4_decode.py) with Python 3.10+ and no GPU:

```bash
python scripts/report_qwen4_decode.py results
```

To repeat on the original device, use the [pinned BF16 checkpoint, tokenizer, MLX, mlx-lm and WikiText setup](w8.md#reproduce-the-analysis). Use a new output directory. Add `--resume` to the measurement command to continue from a committed layer after interruption.

```bash
export PYTHONPATH="$PWD/src:$MLX_LM"
R=$(mktemp -d)
python scripts/check_qwen4_decode.py "$Q4" "$TOK" "$DATA" results "$R/bf16"
python scripts/report_qwen4_decode.py results --run "$R/bf16"
```

`--run` also checks the local state file, tensor geometry, progress journal and the recorded history. Fresh timings change the history hash.
