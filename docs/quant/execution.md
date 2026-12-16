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

## Read `ledger.execution_layout`

* `target_load_bytes` counts live device allocations before requests, including the cuBLASLt workspace. `total_load_bytes` adds one drafter. The [allocation tests](../tests/test_memra.py) reproduce 20,291,052,168 target bytes for the published 24 GB allocation on Ada. MTP adds 723,920,896 bytes, Tether adds 787,128,960 and DFlash2 Q4 adds 151,131,136. The solver can choose a different allocation.
* `state_per_sequence.capacity` counts allocated rows. The ID probe reserves the prompt, output budget, draft depth and four extra rows. `max_prompt_plus_output` subtracts that margin. The projection includes Q8 KV, recurrent state and index buffers grown to that capacity. The buffers grow in steps. Two 65,536-row sequences need 1.774 GiB of target state even though this profile's configured KV floor is 1.25 GiB.
* `rollback_bytes` covers convolution inputs, the residual ring and recurrent snapshots per sequence. `--prefix-rollback` saves 62,914,560 bytes per sequence when the verifier retains the final state. DFlash2 also needs `block_kv_bytes` and `tap_bytes`. Tether reads the target's state directly.
* `ledger.kv_gib_per_rank` and `ledger.runtime_scratch_gib_per_rank` already include their request components. Use `ledger.total_resident_gib_per_rank` to compare with the hardware ceiling. Adding the component fields again would double-count them. Scratch is an estimate. CUDA pool reserves, driver memory and file page residency can change actual peaks.

On discrete cards, the K6 input embedding expands into host F32 and the mapped K8 table can fault from disk. On unified memory, resident lookup bytes share the device budget. The 4090 profile assumes 48 GiB available for host offload. Adjust `DoorSpec` in Python to match the deployment. Capacity for multiple states does not qualify concurrent serving.

## Precision and calibration

The compact EXL3 plan encodes integer rates K1 through K8 and half steps K1.5, K2.5 and K3.5. Memra's single-rank Qwen4 layout narrows the routed choices to K3, K3.5 and K4 through K8. Every expert in a layer must use the same gate/up rate and the same down rate. The two rates can differ. The head takes integer K3 through K8.

The grouped expert path accepts up to eight different rate pairs per layer. The specialized kernel needs aligned integer K2 through K6 projections. Other pairs use grouped launches. Channel tensor parallelism replicates hidden-axis signs and needs a local intermediate width divisible by 128. For DeepSeek V4.1 Flash 1214, two ranks pass this check; four would leave 576 channels per rank.

Before allocation, a memory estimate cannot establish feasibility. After allocation, `decode_bpw_cap` limits the average code bits per weight across actual expert selections. Zero disables the cap. The ledger adds metadata to `usage_weighted_bpw` after that check. Use the same routing statistics when scoring and exporting a plan. A layer with `N` tokens and top-eight routing must have exactly `8 × N` assignments, with at most `N` for any expert. Synthetic counts follow the same rule.

Use `--eps2d-json` for measured gate/up and down distortion, `--alpha-json` for sensitivity by layer and `--stats-dir` for pass-0 expert measurements. For example, `{"eps_2d":{"4/4":0.007881,"3.5/5":0.007395}}` compares two equal-cost allocations. The planner rescales relative MSE at a measured diagonal anchor when needed. `--eps 4:0.00055` overrides the K4 diagonal in proxy units after that step. Allocation and scoring use the same table. Supply all layer indices for sensitivity and one `layer_XX.json` per layer for routing. The estimates extrapolate missing measurements. Verify a proposed plan with the target encoder and engine before relying on its quality or timing.

## Whole-layer allocation

For a runtime that requires a single rate pair per layer, `drinkme` now keeps the best **executable** assignments at each budget. A fractional mixture of two rates might have lower error on paper, yet neither rate can replace the best whole layer. The [worked example and CPU replay](layer-frontier.md) use the measured Qwen4 sensitivity and the exact allocation from the 24 GB checkpoint.

```bash
drinkme solve --model qwen4-35b-a3b --door rtx4090-24g --memra \
  --alpha-json results/qwen4-layer-alpha.json --rounds 1 -o measured.json
```

This example supplies measured sensitivity only. It uses synthetic routing and the default distortion table. `scripts/check_layer_frontier.py` also supplies the measured layer-12 distortion table for the comparison.

## Inspect an existing MLX checkpoint

```bash
drinkme solve --model qwen4-35b-a3b --door m5pro-64g-256k \
  --mlx-checkpoint "$CHECKPOINT" --context-tokens 262144 --sequences 3 \
  --verify-tokens 8 -o capacity.json
```

This command reads the index, config, tensor headers and 282 bytes of n-gram constants. It works without MLX. It checks the stored layouts and sizes; use the [source hashes](../results/qwen4-oq4e-source.json) to verify the payload separately.

For the [pinned oQ4e checkpoint](https://huggingface.co/mlx-community/Qwen4-35B-A3B-oQ4e-mtp/tree/1818a053e7a73515b84be7661dd628c4db7e375f), the [estimate](../results/qwen4-oq4e-capacity.json) is 54.802 GiB of 56 GiB. That includes all stored tensors, 20.805 GiB of cache and 1.2 GiB of scratch. Width 1 removes the reserve for the additional MTP attention cache. I checked [actual text cache allocations](../results/qwen4-oq4e-cache.json) at 256, 257, 512 and 513 tokens on an M5 Pro. Three simultaneous 256K requests and MTP remain projections.
