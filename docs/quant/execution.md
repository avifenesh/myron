# How much of the card is left for requests?

I use `--memra` when I want a Qwen4 EXL3 plan for a particular cache layout. The generic planner can give a different answer because Memra reconstructs the dense projections in BF16, keeps the routed experts and output head packed, and reads the n-gram table through a file mapping.

```bash
drinkme solve --model qwen4-35b-a3b --door rtx4090-24g \
  --memra --verify-tokens 1 --sequences 1 --context-tokens 16384 -o plain.json
drinkme solve --model qwen4-35b-a3b --door rtx4090-24g \
  --memra --verify-tokens 4 --prefix-rollback \
  --sequences 1 --context-tokens 16384 -o mtp.json
```

The first command budgets plain decoding. The second budgets MTP with up to three proposals. `--tether` and `--dflash2` select the Memra layout automatically and replace MTP. Both use the target's packed vocabulary head. A verification width includes the known token. Tether accepts widths 2 through 9, DFlash2 accepts 2 through 8.

## Set your own limits

I found an accounting problem when planning a Tether run. The 4090 profile starts with 22.10 GiB of usable memory and reserves 1.70 GiB. A 20.373 GiB plan left 1.727 GiB of physical headroom, but only **0.027 GiB below the planning ceiling**. The CLI used to label the larger number “free.” It now shows the smaller one.

You can tighten the preset for one request. These examples run on CPU from the repository root. The first asks for the lowest KL proxy among the candidates that meet all six limits:

```bash
drinkme solve --model qwen4-35b-a3b --door rtx4090-24g \
  --tether --prefix-rollback --verify-tokens 5 \
  --acceptance-json docs/quant/tether-4090.json --alpha-json benchmarks/receipts/quant/qwen4-layer-alpha.json \
  --max-resident-gib 20 --max-host-gib 3 --max-routed-bpw 3.2 --max-decode-bpw 3.12 \
  --max-kl-proxy .005 --min-est-tok-s 185 --objective quality -o tether.json
```

I get these **model estimates** for two 65,536-row sequences when I change only `--objective`. The [Tether profile](tether-4090.json) supplies yield from 1,318 rounds on a different, published allocation. The [layer sensitivities](../../benchmarks/receipts/quant/qwen4-layer-alpha.json) are measured. Routing is synthetic. The estimates do not establish that any of these proposed checkpoints meet a measured speed or quality target.

| Objective | Head | Routed code bpw | Resident GiB | GiB below 20 | KL proxy | Estimated tok/s |
|---|---:|---:|---:|---:|---:|---:|
| `quality` | K8 | 3.1167 | 19.972 | .028 | .004382 | 185.43 |
| `balanced` | K7 | 3.1167 | 19.913 | .087 | .004398 | 188.02 |
| `speed` | K5 | 3.0875 | 19.686 | .314 | .004983 | 193.77 |

These three choices come from an 11-point frontier. Whole-layer Qwen4 plans now use [one sensitivity exponent](layer-frontier.md#one-price-for-the-same-allocation), .22, at all budgets. To reproduce the earlier 23-point frontier and K8/K6/K4 choices for this example, add `--alpha-gamma 1`. The two exponents give different meanings to the same KL proxy limit.

The second example allows more traffic than storage. A frequently chosen expert can use more bits than a rarely chosen one.

```bash
drinkme solve --model dsv41-flash-1214 --door 2x-spark-1m --rounds 1 \
  --max-routed-bpw 2.79 --max-decode-bpw 2.86 --objective quality -o spark.json
```

Here I get 2.789952 stored and 2.859717 usage-weighted code bits per weight. The same rates with sign metadata are 2.806966 and 2.876731. These are synthetic planning inputs. To serve the existing 2.8 bpw release, use the [launcher](recipes/deepseek-1214-spark/README.md#quick-start) directly.

### Reading the constraints

* `constraints` records the request. `budget` shows the effective ceilings. The stricter of your limit and the preset wins. The resident ceiling includes weights, cache and scratch on **each** rank. The host limit is shared and excludes memory-mapped files. On unified memory there is no second host pool.
* `ledger.headroom_gib_per_rank` is usable memory minus estimated residency. `ledger.budget_remaining_gib_per_rank` subtracts residency from the effective ceiling. The latter already accounts for the safety reserve.
* `ledger.routed_code_bpw` averages over all stored experts. `ledger.decode_code_bpw` weights them by selection count. The solver applies the limits before rounding and before adding metadata. The [allocator, ledger and exporter](../../tests/quant/test_constraints.py) reject a bank that exceeds its stored target even if it fits in memory.
* `--min-gate-up-k` and `--min-down-k` set [individual matrix minimums](layer-frontier.md#matrix-minimums-and-layer-averages) for every routed expert in the target. The output `recipe` records both minimums, the candidate grid and the sensitivity exponent. The separate drafter has its own precision settings.
* `quality` minimizes the KL proxy. `speed` maximizes the modeled token rate. `balanced` weights normalized log distortion by .78 and normalized speed loss by .22. A speed objective or throughput floor adds cheaper candidates away from the memory ceiling. Search covers a sampled set of recipes, so a failure means the solver found no feasible candidate in that set.
* `--max-kl-proxy` and `--min-est-tok-s` gate **estimates**. Confirm them with held-out logits and measured execution on the target hardware. `--mlx-checkpoint` accepts the resident cap for capacity inspection only.

The same limits work in Python:

```python
from myron.quant.contracts import Constraints
from myron.quant.doors import DOORS, MODELS
from myron.quant.solver import RecursiveQuantSolver

limits = Constraints(max_resident_gib=20, max_decode_bpw=3.5, objective="quality")
solver = RecursiveQuantSolver(DOORS["rtx4090-24g"], MODELS["qwen4-35b-a3b"], constraints=limits)
result = solver.solve()
if result.recommended:
    recipe, ledger = result.recommended
    print(recipe.name, ledger.budget_remaining_gib_per_rank)
```

## Read `ledger.execution_layout`

* `target_load_bytes` counts live device allocations before requests, including the cuBLASLt workspace. `total_load_bytes` adds one drafter. The [allocation tests](../../tests/quant/test_memra.py) reproduce 20,291,052,168 target bytes for the published 24 GB allocation on Ada. MTP adds 723,920,896 bytes, Tether adds 787,128,960 and DFlash2 Q4 adds 151,131,136. The solver can choose a different allocation.
* `state_per_sequence.capacity` counts allocated rows. The ID probe reserves the prompt, output budget, draft depth and four extra rows. `max_prompt_plus_output` subtracts that margin. The projection includes Q8 KV, recurrent state and index buffers grown to that capacity. The buffers grow in steps. Two 65,536-row sequences need 1.774 GiB of target state even though this profile's configured KV floor is 1.25 GiB.
* `rollback_bytes` covers convolution inputs, the residual ring and recurrent snapshots per sequence. `--prefix-rollback` saves 62,914,560 bytes per sequence when the verifier retains the final state. DFlash2 also needs `block_kv_bytes` and `tap_bytes`. Tether reads the target's state directly.
* `ledger.kv_gib_per_rank` and `ledger.runtime_scratch_gib_per_rank` already include their request components. Use `ledger.total_resident_gib_per_rank` to compare with the hardware ceiling. Adding the component fields again would double-count them. Scratch is an estimate. CUDA pool reserves, driver memory and file page residency can change actual peaks.

On discrete cards, the K6 input embedding expands into host F32 and the mapped K8 table can fault from disk. On unified memory, resident lookup bytes share the device budget. The 4090 profile assumes 48 GiB available for host offload. Adjust `DoorSpec` in Python to match the deployment. Capacity for multiple states does not qualify concurrent serving.

## Precision and calibration

The compact EXL3 plan encodes integer rates K1 through K8 and half steps K1.5, K2.5 and K3.5. Memra's single-rank Qwen4 layout narrows the routed choices to K3, K3.5 and K4 through K8. Every expert in a layer must use the same gate/up rate and the same down rate. The two rates can differ. The head takes integer K3 through K8.

The grouped expert path accepts up to eight different rate pairs per layer. The specialized kernel needs aligned integer K2 through K6 projections. Other pairs use grouped launches. Channel tensor parallelism replicates hidden-axis signs and needs a local intermediate width divisible by 128. For DeepSeek V4.1 Flash 1214, two ranks pass this check; four would leave 576 channels per rank.

Before allocation, a memory estimate cannot establish feasibility. After allocation, `decode_bpw_cap` limits the average code bits per weight across actual expert selections. Zero disables the cap. The ledger adds metadata to `usage_weighted_bpw` after that check. Use the same routing statistics when scoring and exporting a plan. A layer with `N` tokens and top-eight routing must have exactly `8 × N` assignments, with at most `N` for any expert. Synthetic counts follow the same rule.

Use `--eps2d-json` for measured gate/up and down distortion, `--alpha-json` for sensitivity by layer and `--stats-dir` for pass-0 expert measurements. For example, `{"eps_2d":{"4/4":0.007881,"3.5/5":0.007395}}` compares two equal-cost allocations. The planner rescales relative MSE at a pair that the table shares with the defaults, a diagonal one when there is one, and refuses a table that shares none. `--eps 4:0.00055` overrides the K4 diagonal in proxy units after that step. Allocation and scoring use the same table. Supply all layer indices for sensitivity and one `layer_XX.json` per layer for routing. The estimates extrapolate missing measurements. Verify a proposed plan with the target encoder and engine before relying on its quality or timing.

## Per-expert floors

On a synthetic DeepSeek two-Spark plan, the old allocator gave **167 of 307** decision-sensitive experts 3.0 bpw despite a 3.33 bpw minimum. It accepted a cheaper rate if the estimated error looked low enough. It also pruned rate pairs before checking the minimum. That could remove the only legal option, as in the [measured Qwen4 grid](layer-frontier.md#why-the-middle-point-matters) with both a floor and a ceiling of 3.5.

The [allocator](../../myron/quant/allocator.py) now takes the largest applicable minimum for each expert: the drafter's input layers, a high share of output energy, or the top fraction by decision-token share. The minimum applies to `(2 × gate_up + down) / 3`, so `(3, 4)` qualifies at 3.33. Each group gets its own convex hull **after** filtering. If no pair qualifies or the cheapest choices exceed either budget, the solver records an infeasible candidate. Combining small groups and reducing hot traffic must respect the same floors.

The per-expert search is a relaxation. It prices upgrades using `alpha^gamma × tshare / tokens`, with `gamma` defaulting to 1. The ledger uses the same weights. Decision share controls the floor; the old extra 1.35 multiplier during selection is gone. To audit a plan in Python, pass `solver.stats`, `solver.alpha` and `door=solver.door` to `export_exl3_moe_plan`. Without routing statistics, energy and decision protections cannot be checked and traffic uses uniform counts.

| DeepSeek, 2.801 stored / 2.981 decode limits | Violations before → after | Experts reassigned | Stored bpw | Decode bpw |
|---|---:|---:|---:|---:|
| Asymmetric, no decision floor | 0 → 0 | 0 | 2.800977 | 2.912160 |
| Asymmetric, top 2% protected | 167 → 0 | 278 | 2.800825 | 2.911266 |
| Integer, top 2% protected | 0 → 0 | 24 | 2.800911 | 2.905770 |
| Half steps, top 2% protected | 0 → 0 | 68 | 2.800911 | 2.907671 |

On this [15,360-expert fixture](../../benchmarks/receipts/quant/deepseek-expert-floors.json), enforcing the asymmetric floor raised the estimated KL proxy from .003411 to .003433. The default round-zero choice and the constrained two-Spark example above retained their original allocations. These are planner comparisons using synthetic routing, seed 42. They do not measure the published checkpoint.

Run the [CPU replay](../../tools/quant/check_expert_floors.py) after installing the package. It recomputes the current banks and checks the recorded comparison. To regenerate the old side, pass `--baseline old.py` after obtaining the pinned file with `git show 078fded35a379d2680813b05efa34528da1bdaf3:myron/quant/allocator.py > old.py`.

```bash
python tools/quant/check_expert_floors.py
python -m pytest -q tests/quant/test_expert_floors.py
```

The [tests](../../tests/quant/test_expert_floors.py) compare feasibility with enumeration on 360 small grids, including uneven traffic, zero mass, overlapping floors and dominated choices. They also check limits one floating-point step from an exact rate.

## Whole-layer allocation

For a runtime that requires a single rate pair per layer, `drinkme` now keeps the best **executable** assignments at each budget. A fractional mixture of two rates might have lower error on paper, yet neither rate can replace the best whole layer. The [worked example and CPU replay](layer-frontier.md) use the measured Qwen4 sensitivity and the exact allocation from the 24 GB checkpoint.

```bash
drinkme solve --model qwen4-35b-a3b --door rtx4090-24g --memra \
  --alpha-json benchmarks/receipts/quant/qwen4-layer-alpha.json --rounds 1 -o measured.json
```

This example supplies measured sensitivity only. It uses synthetic routing and the default distortion table. Add `--eps2d-json benchmarks/receipts/quant/qwen4-layer12-eps.json` to use the measured layer-12 distortion points.

For a single 16K sequence with explicit gate/up and down minimums, I used:

```bash
drinkme solve --model qwen4-35b-a3b --door rtx4090-24g --memra \
  --verify-tokens 1 --sequences 1 --context-tokens 16384 --rounds 1 \
  --min-gate-up-k 3.5 --min-down-k 4 -o protected.json
```

With the default sensitivity and distortion tables, the planner picked a K6 head, 33 layers at `(3.5, 4)` and seven at `(3.5, 5)`. That works out to 3.725 code bpw and an estimated 20.379 GiB resident, just .021 GiB below the planning ceiling. The [physical 4090 test](results.md#rtx-4090-fit-check) used the published allocation and a different runtime.

## Inspect an existing MLX checkpoint

```bash
drinkme solve --model qwen4-35b-a3b --door m5pro-64g-256k \
  --mlx-checkpoint "$CHECKPOINT" --context-tokens 262144 --sequences 3 \
  --verify-tokens 8 -o capacity.json
```

This command reads the index, config, tensor headers and 282 bytes of n-gram constants. It works without MLX. It checks the stored layouts and sizes; use the [source hashes](../../benchmarks/receipts/quant/qwen4-oq4e-source.json) to verify the payload separately.

For the [pinned oQ4e checkpoint](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/1818a053e7a73515b84be7661dd628c4db7e375f), the [estimate](../../benchmarks/receipts/quant/qwen4-oq4e-capacity.json) is 54.802 GiB of 56 GiB. That includes all stored tensors, 20.805 GiB of cache and 1.2 GiB of scratch. Width 1 removes the reserve for the additional MTP attention cache. I checked [actual text cache allocations](../../benchmarks/receipts/quant/qwen4-oq4e-cache.json) at 256, 257, 512 and 513 tokens on an M5 Pro. Three simultaneous 256K requests and MTP remain projections.
