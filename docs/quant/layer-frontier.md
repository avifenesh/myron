# When a fractional bit allocation cannot run

I found a case where `drinkme` discarded the best EXL3 layer it could actually run. With one layer and a **3.5 bpw** limit, the old search picked `(3, 4)`. The `(3.5, 3.5)` pair fits and has **7.85% lower relative MSE** in the [Qwen4 layer-12 measurements](../../myron/quant/allocator.py). Across a full model the difference was much smaller. The new search reproduced all 40 rate pairs in the published 24 GB build.

## Why the middle point matters

Gate and up share a rate `g`. Down has rate `d`. Together they cost `(2g + d) / 3` code bits per weight. The three projections have the same number of weights.

| Gate/up | Down | Code bpw | Relative MSE |
|---:|---:|---:|---:|
| 3 | 4 | 3⅓ | .016786 |
| 3.5 | 3.5 | 3½ | .015469 |
| 3.5 | 4 | 3⅔ | .010887 |

The average of the first and last errors is .0138365. That line passes below the middle point, so the lower convex hull removes it. But a runtime with one pair per layer cannot split the layer in half. Only the first two rows fit, and the second has lower error. This example spends more bits than the first row, within the same limit.

## What changed

The [whole-layer allocator](../../myron/quant/allocator.py) first applies the drafter tap floor and any lower rate guard. Among pairs with identical cost it keeps the lowest error. It discards a more expensive choice only when a cheaper legal one does at least as well. Dynamic programming then searches assignments in integer sixths of a bit (`4g + 2d`).

* `routed_target_bpw` limits mean stored code bits. `decode_bpw_cap` limits the mean across observed expert selections. Zero disables the second limit. Both use the unrounded rates. Metadata is accounted for separately in the [ledger](../../myron/quant/ledger.py).
* With equal numbers of routed slots per layer, the tighter limit suffices. For unequal counts, the solver first checks the storage optimum. If it exceeds the traffic limit, a second search tracks both costs. A priced lower bound on the remaining layers prunes paths that cannot beat a feasible solution. All path sums use exact integer representations of the computed floating-point losses. The two-budget search can still grow expensive for irregular counts.
* Both selection and scoring weight each layer's distortion by `alpha^gamma × sum(tshare)/tokens × (1 + 0.15 × min(decision_ratio, 3))`. The ratio is summed decision share divided by summed share. The old allocator omitted mass per token and the ledger omitted the decision adjustment. The ledger also multiplies routed loss by ⅛ and adds the dense and head terms.
* From 3.55 bpw, the automatic lower bound on each layer's **average** is the target minus .50 bpw. From 4.50 bpw the allowance is .68. If no legal pair lies between that automatic bound and the target, the search drops the automatic bound. Explicit `max_layer_bpw_drop`, matrix minimums and enabled drafter tap floors are mandatory.

The optimum is for a fixed grid, floors, budgets and additive proxy. The outer search still samples hardware configurations. The separate per-expert solver still uses a relaxation. Neither predicts the actual logits of a new checkpoint.

## Matrix minimums and layer averages

At a 3.55 bpw target, the automatic layer guard allows `(3, 4)`: its average of 3⅓ clears the 3.05 minimum. To rule out K3 gate and up matrices, set `--min-gate-up-k 3.5`. I ran this comparison using [measured sensitivities](../../benchmarks/receipts/quant/qwen4-layer-alpha.json), [layer-12 relative MSE](../../benchmarks/receipts/quant/qwen4-layer12-eps.json), synthetic routing (seed 42) and the Memra profile for two 65,536-row sequences:

```bash
drinkme solve --model qwen4-35b-a3b --door rtx4090-24g --memra --rounds 1 \
  --alpha-json benchmarks/receipts/quant/qwen4-layer-alpha.json --eps2d-json benchmarks/receipts/quant/qwen4-layer12-eps.json \
  --max-routed-bpw 3.55 --min-gate-up-k 3.5 -o protected.json
```

| Minimums | Balanced plan, layers × (gate/up, down) | Estimated resident | KL proxy |
|---|---|---:|---:|
| Omit `--min-gate-up-k` | 14 × (3, 4), 26 × (3.5, 4) | 20.246 GiB | .001325 |
| Gate/up ≥ 3.5 | 28 × (3.5, 3.5), 12 × (3.5, 4) | 20.246 GiB | .001454 |
| Also add `--min-down-k 4` | Infeasible: minimum 3⅔ bpw | — | — |

Both feasible plans used 3.55 code bpw and a K6 head. Protecting gate and up cost precision on down and raised the estimated distortion. I haven't scored these two allocations as checkpoints. The [earlier development comparison](results.md#what-changed-between-builds) used different allocations.

The allocator filters each projection before comparing equal-cost pairs or pruning choices. A floor between supported rates rounds up to the next legal choice. The generated grid includes the cheapest legal endpoint, even for `(4, 3)`, `(3.5, 3)` or `(3, 5)`. A caller-supplied grid stays fixed. Pass the same `stats`, `alpha_per_layer` and `door` to `export_exl3_moe_plan` to recheck the bank against the execution layout and protections.

## One price for the same allocation

I fixed all 40 layers at `(3.5, 3.5)` with a K6 head, then changed the target by one floating-point step. The [previous allocator](https://github.com/avifenesh/drinkme/blob/a8a14f5a1332b202e1f4bc3982dea4076772d3fa/src/drinkme/allocator.py#L884-L894) changed `gamma` from 1 to .22 at 3.55 bpw. That moved the KL proxy from .00116847 to .00162667. The identical bank passed a .0014 limit on one side and failed on the other.

The Qwen4 whole-layer preset now uses .22 on both sides, giving .00162667 twice. Other model presets and the per-expert search default to 1. Use `--alpha-gamma` between 0 and 1 to choose a fixed exponent. Zero gives every layer the same sensitivity factor. Keep the exponent fixed when comparing plans.

I repeated the first search round with one 16K sequence on the 4090 profile, using default calibration and no explicit floors. Here are the balanced choices. I rescored the old choices at .22 without reallocating the banks. The current choices all spend more routed bits, and two also change the head.

| Memra layout | Stored bpw, previous → current | Head | KL proxy at .22 |
|---|---:|---:|---:|
| Plain | 3.4875 → 3.7250 | K6 → K6 | .002561 → .001368 |
| MTP, three proposals | 3.4875 → 3.5000 | K6 → K5 | .002561 → .002377 |
| Tether, four proposals | 3.4625 → 3.4750 | K6 → K5 | .002631 → .002477 |
| DFlash2 Q4, three proposals | 3.5417 → 3.6083 | K6 → K6 | .002304 → .001718 |

MTP and Tether used prefix-only rollback. The [CPU replay](../../tools/quant/check_projection_floors.py) prints the [full allocations](../../benchmarks/receipts/quant/qwen4-projection-floors.json), checks the fixed-bank estimate independently, and tests both budgets at and one floating-point step below each asymmetric endpoint.

## Two checks at the same cost

For this earlier study I compared the [greedy allocator](https://github.com/avifenesh/drinkme/blob/ef445a6efc7dc6f9cc220d18c33f8840c2c18c29/src/drinkme/allocator.py) and the discrete solver under the same objective **within each pair**. The replay explicitly keeps the historical target-dependent exponent for this study. Each panel used 180 asymmetric round-zero candidates: generic and Memra layouts on the 24 GB RTX 4090, 32 GB RTX 5090 and 128 GB Spark profiles. Both used synthetic routing, seed 42, and the same Qwen4 layer-12 distortion estimates. Only the sensitivity vector changed.

| Sensitivity | Better at the old byte count | Largest reduction in routed proxy | Better using 16 MiB of spare budget |
|---|---:|---:|---:|
| Default decaying prior | 0 / 180 | 0% | 14 / 180 |
| [Measured Qwen4](../../benchmarks/receipts/quant/qwen4-layer-alpha.json) | 15 / 180 | .05312% | 14 / 180 |

The measured vector comes from a [BF16 perturbation probe](../../myron/quant/qwen4_4090_proof.py) on 6,144 calibration tokens, with noise scaled to 10% of each token's MLP output RMS. Layer 39 was 7.78 times as sensitive as layer 37. The default curve misses that rebound. The 15 equal-byte gains came from the 5090 and Spark profiles. The 14 cases spending another unit were all 4090 plans. One unit across this 40-layer model is 1/240 bpw, or 16 MiB. These counts are candidate comparisons, not independent trials or measured model-quality gains.

For the [published 24 GB configuration](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-EXL3-24GB/blob/0f66aed15f29b6cba390ec5a219482f2245baba8/quantization_config.json), I replayed the original grid and 3.9834 target with the measured vector and synthetic routing seed 4090. It chose 16 layers at `(4, 5)`, six at `(3.5, 5)` and 18 at `(3.5, 4)`, matching the stored order and 956/240 code bpw. This checks the allocation only.

## Reproduce on CPU

From the source tree or unpacked source distribution, using Python 3.10+:

```bash
python -m pip install -e '.[dev]'
python -m pytest -q tests/quant/test_layer_frontier.py tests/quant/test_constraints.py
python tools/quant/check_projection_floors.py > replay.json
diff -u benchmarks/receipts/quant/qwen4-projection-floors.json replay.json
python tools/quant/check_layer_frontier.py
```

The [tests](../../tests/quant/test_layer_frontier.py) enumerate small legal grids, including unequal counts, exact cap boundaries and impossible floors. They also compare 1,600 generated budget problems against exhaustive search. The [replay](../../tools/quant/check_layer_frontier.py) uses [recorded greedy choices](../../benchmarks/receipts/quant/qwen4-layer-frontier.json), recomputes both new allocations and prices, and exports every plan on the resulting frontiers. Each character pair encodes gate/up then down; `c` means 3.5. `units` and `loss` are in greedy, discrete, matched order. The matched run limits the new solver to the greedy payload without changing the sensitivity exponent or rate floor.

To recompute the old choices and check the actual checkpoint metadata, use a Git checkout containing the original revision:

```bash
git show b664e37f7baa100b8a06456eac39c45c8ebb5551:myron/quant/allocator.py > greedy.py
curl -fL https://huggingface.co/Avifenesh/Qwen4-35B-A3B-EXL3-24GB/resolve/0f66aed15f29b6cba390ec5a219482f2245baba8/quantization_config.json -o quantization_config.json
python tools/quant/check_layer_frontier.py --baseline greedy.py --config quantization_config.json
```

The replay verifies both file hashes before using them. It does not need the model weights.
