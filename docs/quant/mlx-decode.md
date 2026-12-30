# Scoring known Qwen4 tokens with serial decode arithmetic

I scored 64 known tokens at a time after a 192-token prefill. On the **BF16 Qwen4-35B-A3B** text model, the result matched serial decoding bit-for-bit on **254,279,680 logits**. The 40 layer timings summed to **341 ms vs 2,569 ms** on the first window, a 7.53× ratio of medians. This speeds up teacher-forced evaluation. It requires the suffix tokens in advance.

Ordinary wide prefill [changed 45 of 1,024 argmaxes](qwen4-phase.md) on the same tokens. For comparing quantizers I want a fast dense reference that follows the path a cached request actually took. The [new evaluator](../../myron/quant/mlx_decode.py) uses live routing. It reads neither saved expert IDs nor future labels.

## Packed checkpoint

On [Qwen4-35B-A3B-oQ4e-mtp](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/1818a053e7a73515b84be7661dd628c4db7e375f) I measured the complete text forward pass, including token lookup and the six-bit vocabulary head. The scorer took **422.50 ms** versus **1,377.94 ms** for 64 serial calls. Ordinary batching was faster at **114.53 ms**, but changed 52 of 1,024 top predictions across the panel and 91 of 102 cache arrays in each window.

For a loaded evaluation-mode model and an unpadded `mx.int32` array `tokens` of shape `[1, 257]`:

```python
import mlx.core as mx
from myron.quant.mlx_decode import DecodeScorer

score = DecodeScorer(model)
cache = model.make_cache()
mx.eval(model.model(tokens[:, :192], cache=cache))
logits = score(tokens[:, 192:256], cache)  # [1, 64, 248320]
labels = tokens[:, 193:257]
mx.eval(logits)
```

The first row predicts token 193 (zero-based). To predict the first token after the prefix, use the last prefill logit instead. The scorer advances each layer's cache in place. Start with a fresh cache for each comparison and build a new scorer after replacing weights. This path is for teacher forcing, where the input tokens are known in advance.

### What a mean can hide

All three runs used the same [seven shards](../../benchmarks/receipts/quant/qwen4-oq4e-source.json), the same ordinary 192-token prefix and independent routing. The [text-only loader](../../tools/quant/capture_qwen4_mlx.py) checked the PLE multiplier was exactly one and excluded vision and MTP. The model used 33,811,775,840 parameter bytes, including W4/G64 routed experts, W4/G32 n-grams, W8/G64 mixers and attention, W8/G128 shared projections and the W6/G64 head. For an affine projection the scorer gives MLX `[rows, 1, K]` inputs and a singleton batch axis on each packed tensor. This keeps one-row dot products without expanding the weight matrix.

| 64 known tokens after prefill | Median, window 0 | Top predictions matching serial oQ4e | KL from serial BF16 | Matches to BF16 |
|---|---:|---:|---:|---:|
| Original model, one call per token | 1,377.94 ms | 1,024 / 1,024 | .069735 | 911 / 1,024 |
| `DecodeScorer`, one call | 422.50 ms | 1,024 / 1,024 | .069735 | 911 / 1,024 |
| Original model, one wide call | 114.53 ms | 972 / 1,024 | .069599 | 909 / 1,024 |

The matched call reproduced the serial hashes for **254,279,680 BF16 logits**, all **1,632 cache arrays** and the full vocabulary after feeding token 256 through the ordinary model. That last call grows the cache. The ordinary wide call differed on the follow-up in all 16 windows.

The two original execution shapes looked close against dense: ordinary minus serial KL was −.000136, with a paired 95% interval of [−.004100, .003121]. Direct KL from packed serial to ordinary was .014094 [.010563, .018329]. Packed serial label NLL was 2.375425, versus 2.401517 for BF16. These are 16 disjoint WikiText-2 windows with 20,000 paired window resamples (seed 314159). A small change in average KL does not imply the same token decisions or cache. This comparison changes execution shape within one packed model; it does not rank quantizers.

The [measurement](../../tools/quant/check_packed_suffix.py) warmed each arm once, then alternated forward and reverse order across five triples on window zero. The ratio of medians was **3.26×** (3.25–3.33× across pairs). The timer included synchronization, assembling serial outputs and evaluating the final cache. Loading, prefill, hashing, the extra step and scoring were outside it. The [recorded results](../../benchmarks/receipts/quant/qwen4-oq4e-decode.json) cover MLX 0.32.5 on an M5 Pro. Both the work and the timing boundaries differ from the streamed BF16 study below.

### Sparse attention and kernel boundaries

I found a case where a correct causal mask still gave different answers. With 8,190 tokens in the cache, grouping four queries changed **all 64** subsequent logit rows and four top predictions on the packed model. The first query sees 8,191 keys. MLX chose a reduction for 8,194 keys because that was the length of the entire group.

On the M5 Pro, MLX 0.32.5 [switches to two passes at 1,024 keys](https://github.com/ml-explore/mlx/blob/cfc675e9e59cb6ee29a647cf8fe87ef844eff879/mlx/backend/metal/scaled_dot_product_attention.cpp#L1927-L1939). With Qwen4's eight query heads per KV head, the [partial softmax count](https://github.com/ml-explore/mlx/blob/cfc675e9e59cb6ee29a647cf8fe87ef844eff879/mlx/backend/metal/scaled_dot_product_attention.cpp#L833-L875) goes from 64 to 128 at 1,025 keys and to 256 at 8,193. I split query groups before the reduction changes. Beyond the 2,048-token budget I use the model's own indexer to select up to 512 complete four-token blocks plus each query's partial block.

Use `DecodeScorer(model, sparse=True)` or `DecodeLayer(layer, sparse=True)` to opt in. The default rejects a suffix that exceeds the indexer's budget. For example, with 8,255 input tokens:

```python
score = DecodeScorer(model, sparse=True)
cache = model.make_cache()
prefix = 8190
for start in range(0, prefix, 512):
    mx.eval(model.model(tokens[:, start:min(start + 512, prefix)], cache=cache))
logits = score(tokens[:, prefix:prefix + 64], cache)
mx.eval(logits)
```

I used eight disjoint WikiText-2 windows. Each comparison started with independent copies of the same prefill cache. The [fixed-width control](../../tools/quant/check_sparse_suffix.py) changes only the grouping rule. Every arm computed its own routes and masks. Here are the differences from 64 serial calls:

| Prefix lengths | Fixed groups: changed logit rows | Fixed groups: changed top predictions | Split groups: changed logit rows |
|---|---:|---:|---:|
| 1,001 and 1,019 | 44 + 60 | 1 + 2 | 0 |
| 2,017 and 2,047 | 0 + 0 | 0 + 0 | 0 |
| 4,089 and 4,096 | 0 + 0 | 0 + 0 | 0 |
| 8,163 and 8,190 | 36 + 64 | 1 + 4 | 0 |

Fixed groups changed 1,256 of 20,480 expert sets. In each of the four affected windows, 80 of 102 cache arrays differed and an extra ordinary call on the same token returned different logits. The first attention layer selected the same keys in every arm. At both 8K prefixes the other nine attention layers diverged in their selections.

With split groups, [all 127,139,840 logits](../../benchmarks/receipts/quant/qwen4-oq4e-sparse.json), 20,480 ordered expert selections, 5,120 mask rows, 816 cache arrays and 1,986,560 follow-up logits matched serial execution bit-for-bit. On the 8,163-token prefix, scoring 64 known inputs including the head took **452.16 ms vs 1,574.56 ms**, or **3.48×** (3.29–3.52× across five alternating pairs after warmup). The timer excludes prefill, cache copying, instrumentation and hashing. This is one timed window on one device. It measures teacher forcing, not generation.

The [measured revision](https://github.com/avifenesh/drinkme/blob/c6a5b5d3e6b094144057a72d9d82ae7086565e7b/src/drinkme/mlx_decode.py) used 256-dimensional heads. In separate [synthetic checks](../../tests/quant/test_mlx_decode.py), groups of one, two or four heads per KV head could change the reduction with query count alone. MLX also has a [single-query kernel](https://github.com/ml-explore/mlx/blob/cfc675e9e59cb6ee29a647cf8fe87ef844eff879/mlx/backend/metal/scaled_dot_product_attention.cpp#L815-L824) for some unmasked 64- and 128-dimensional heads at 8K. The helper uses single queries for those cases.

## What matched

On an Apple M5 Pro with MLX 0.32.5, I compared 16 disjoint WikiText-2 windows to [the archived serial run](../../benchmarks/receipts/quant/qwen4-bf16-phase.json). The [measurement](../../tools/quant/check_qwen4_decode.py) streamed the same 33 source shards and checked all 1,102 text tensors. It required:

* The exact BF16 four-stream residuals and ordered top-eight expert IDs across all 16 windows after every layer. The selected sets for the final 64 rows also matched the prior fingerprints.
* The exact 248,320 BF16 logits at each of 1,024 positions, checked against a separate one-row mixer and head on those matched residuals. All label likelihoods matched the original serial run, with mean NLL 2.401517 nats.
* On the timed window, equality of the suffix residuals, ordered IDs and 102 terminal cache arrays spread across 40 layers, including each GDN state, convolution history, PLE history, attention KV and index cache. The [synthetic checks](../../tests/quant/test_mlx_decode.py) also change future values and continue one token after two unequal chunks.

## Timing the suffix

I primed a fresh cache before each arm and kept the layer resident. After one warmup per arm I ran five alternating pairs per layer, reversing the starting arm on odd layers. The serial arm used 64 calls to the normal decoder layer, evaluating each result immediately. The batched arm used one call and evaluated the full suffix. Both returned the residuals, IDs and cache. Hashing, prefill, loading, the final head and scoring were outside the timed region.

| Work on window zero | Serial | Batched | Ratio | Range across five pairs |
|---|---:|---:|---:|---:|
| All 40 layers | 2,569.11 ms | 341.05 ms | 7.53× | 7.50–7.55× |
| 30 GDN layers | 1,971.28 ms | 258.61 ms | 7.62× | 7.58–7.65× |
| 10 full-attention layers | 596.53 ms | 82.30 ms | 7.25× | 7.15–7.27× |

I summed layer durations at each repetition index and took the median of the five sums. The batched arm won 200 of 200 individual layer pairs. These are [component times](../../benchmarks/receipts/quant/qwen4-bf16-decode.json) on one input, including Python calls and synchronization. They do not measure an end-to-end serving request. The PLE layer uses the pinned study's on-demand lookup of selected rows.

## How it works

* **Projections.** MLX can [fold contiguous rows into a single matrix multiply](https://github.com/ml-explore/mlx/blob/cfc675e9e59cb6ee29a647cf8fe87ef844eff879/mlx/backend/metal/matmul.cpp#L1606-L1616). Four padding elements between adjacent inputs let the batch retain a `1 × K` matrix per row while sharing one view of the weights. No padding enters the dot product.
* **Routed experts.** The evaluator gathers in the router's own order. It avoids the [sort at 64 IDs](https://github.com/avifenesh/mlx-lm/blob/88df6e796caeaf59eb98af3f4564c8b119fac177/mlx_lm/models/switch_layers.py#L198-L220) that takes a different matrix path. A single step uses eight IDs.
* **Attention.** At most four queries with eight query heads per KV head keep the product at or below 32. Each group sees its own KV prefix with a causal mask aligned to the end. This [avoids the split path](https://github.com/ml-explore/mlx/blob/cfc675e9e59cb6ee29a647cf8fe87ef844eff879/mlx/backend/metal/scaled_dot_product_attention.cpp#L43-L63). The index cache advances even for short prefixes.
* **GDN.** The original convolution and recurrent scan take all 64 projected rows together. With matched inputs they preserved serial state. No speculative acceptance or rewind is involved.

## Use and replay

Use a loaded evaluation-mode Qwen4 text layer with a fresh, unpadded cache primed on its prefix. `hidden` contains the known suffix's inputs to this layer, including all four residual streams. `ids` contains the same suffix token IDs. The call advances this layer's cache. The returned IDs are observations, not inputs to the next layer.

```python
from myron.quant.mlx_decode import DecodeLayer, decode_head

view = DecodeLayer(layer)
hidden, expert_ids = view(hidden, ids, cache)
# After all layers:
logits = decode_head(model.model.hyper_connection_mixer, model.lm_head, hidden)
```

The view is opt-in. I checked one unpadded sequence, ordinary KV caches, FP32 GDN state and the pinned software, device and window lengths. For other configurations, compare against their own serial arithmetic before using these primitives to score quality.

From the repo root or unpacked source distribution, replay the [receipts](../../tools/quant/report_qwen4_decode.py) with Python 3.10+ and no GPU:

```bash
python tools/quant/report_qwen4_decode.py benchmarks/receipts/quant
python tools/quant/report_packed_suffix.py benchmarks/receipts/quant  # requires NumPy
python tools/quant/report_sparse_suffix.py benchmarks/receipts/quant
```

To repeat on the original device, use the [pinned BF16 checkpoint, tokenizer, MLX, mlx-lm and WikiText setup](w8.md#reproduce-the-analysis). Use a new output directory. Add `--resume` to the measurement command to continue from a committed layer after interruption.

```bash
export PYTHONPATH="$PWD:$MLX_LM"
R=$(mktemp -d)
python tools/quant/check_qwen4_decode.py "$Q4" "$TOK" "$DATA" benchmarks/receipts/quant "$R/bf16"
python tools/quant/report_qwen4_decode.py benchmarks/receipts/quant --run "$R/bf16"
python tools/quant/check_packed_suffix.py "$PREFIX" "$Q4" "$TOK" "$DATA" benchmarks/receipts/quant "$R/bf16" "$R/packed"
python tools/quant/report_packed_suffix.py benchmarks/receipts/quant --run "$R/packed"
```

`$PREFIX` is the directory containing the pinned oQ4e shards, config and index. The [packed report](../../tools/quant/report_packed_suffix.py) checks the timing and progress journals with `--run`. The BF16 report also checks the local state file, tensor geometry and history. Fresh timings change the history hash. The packed check accepts a new BF16 run only when the layer, cache, logit and label controls match the archive.

The sparse comparison needs only the packed weights, tokenizer, test data and archived receipts. Run it independently of the two short studies:

```bash
export PYTHONPATH="$PWD:$MLX_LM"
R=$(mktemp -d)
python tools/quant/check_sparse_suffix.py "$PREFIX" "$TOK" "$DATA" benchmarks/receipts/quant "$R/sparse"
python tools/quant/report_sparse_suffix.py benchmarks/receipts/quant --run "$R/sparse"
```

The [sparse replay](../../tools/quant/report_sparse_suffix.py) checks each window journal and the alternating timing order. It accepts new timings and peak allocation only when the numerical results, including the fixed-width control, reproduce the archive.
