# `myron` — Engineering Working Journal

Chronological lab notebook tracking SOTA research, architectural decisions, hardware benchmarks, failure modes, and verified receipts. Every entry corresponds to reproducible code and measured outputs in `benchmarks/receipts/`.

---

## 2027-01-02 13:15 Jerusalem · Slice 22 · General model onboarding across quant, training, and drafters

Onboarding a new model family in Myron previously hit five hardcoded seams: `MODELS` in `myron/quant/doors.py` (with MoE-only division by `single_expert_params` in `ledger.py`), per-family streaming evaluators (`flash_eval_large.py`, `inkling2_stream.py`), static `PACKED_VARLEN_TRUNKS` and `FUSED_LAYERS` class-name sets in training, and Qwen4-pinned tap layers plus `vocab_size == 248320` draft-head slicing in Tether and DFlash2. I replaced each seam with structural discovery and empirical pre-commit gates, while keeping the existing 50-trunk and 4-layer fast paths and Qwen4 checkpoint layouts intact.

1. **Header-only `ModelTopology`, role policies, and dense/MoE solver (`myron/quant/topology.py`, `ledger.py`, `allocator.py`, `solver.py`, `cli.py`).** `inspect_model_topology` reads the 8-byte length prefix and JSON header of `.safetensors` shards (zero tensor payload reads, no `torch` import required for disk paths), `*.safetensors.index.json`, nested VLM `text_config` / `llm_config` / `thinker_config`, or live `nn.Module` trees. It classifies tensors into 16 canonical roles (`embedding`, `engram_or_ple`, `lm_head`, `full_attn`, `sliding_attn`, `mla_or_dsa_attn`, `linear_recurrent`, `moe_router`, `moe_latent`, `routed_expert`, `shared_expert`, `dense_ffn`, `vision_tower`, `audio_tower`, `mtp`, `control_or_norm`), detects `split_2d` vs `fused_3d` expert banks and exact MLA / GQA KV plus recurrent state bytes, evaluates five `RoleQuantPolicy` presets across all hardware doors (`myron quant inspect`), and solves both dense and Sparse-MoE EXL3 plans (`myron quant solve --ckpt`).
2. **Generic single-device layer-streaming KL evaluator (`myron/quant/stream_eval.py`, `myron quant eval-kl`).** `evaluate_streaming_kl` streams checkpoints on `meta` one decoder layer at a time (`O(1 layer)` resident weights) or runs layer-by-layer over live trunks, scoring one or more `RoleQuantPolicy` arms (`mxfp8`, `fp8`, `w8`, `mxfp4`, `nvfp4`, `int4_g64`, `int4_g128`, `oq6e`, `exl3_4bpw`, `bf12`, `bf16`) against the unquantized teacher in a single pass via chunked full-vocabulary log-softmax. `extract_special_token_map` discovers EOS, BOS, PAD, `<think>`, `</think>`, and tool-call token IDs from tokenizer metadata without hardcoded constants.
3. **Empirical packed-varlen leak gate and sub-block attention fusion (`myron/recipes/signature_varlen.py`, `myron/adapters/moe_qlora.py`, `myron/backends/torch_cuda/kernels/fused_decoder.py`).** Added a non-CUDA reference SDPA path in `_kernel` and `probe_packed_varlen`, which tests 3 packed rows `[4, 2, 5]` for unpacked single-row parity, cross-row perturbation isolation, and causal suffix isolation before admitting non-allowlisted trunks (while still rejecting all four `UNPACKED_TRUNKS`: `hy_v4`, `glm_moe_dsa`, `falcon_h1`, `zaya`). Extended `FusedLayer` with `mode="attention"` so Sparse-MoE (`Qwen3MoeDecoderLayer`, `MixtralDecoderLayer`) and non-SiLU layers fuse `input_layernorm` + `q/k/v` + `q_norm`/`k_norm` + RoPE + `o_proj` while delegating `post_attention_layernorm` + MoE/FFN, gated by a 3-token forward and backward adapter-gradient parity check before committing `_myron_fused` (leaving post-norm OLMo-2 and non-standard residual layers unfused).
4. **Model-agnostic drafter taps and compact draft vocabulary (`myron/drafter_targets.py`, `myron/tether/model.py`, `myron/dflash2/model.py`).** `TargetTapAdapter` selects strided KV-bearing attention layers while skipping `linear_recurrent` blocks; `CompactDraftVocab` builds arbitrary-vocabulary shortlist mappings from frequency counts or prefix ranks unioned with all tokenizer special IDs; `TetherConfig.from_target_topology` (`hc_count=1` default) and `D2Config.from_target_topology` configure both drafters directly from any target topology.
5. **Turnkey preflight CLI and synthetic multi-architecture verification (`myron/onboard.py`, `myron onboard`, `benchmarks/receipts/general_model_onboarding.json`).** Verified on deterministic CPU synthetic models (`elapsed_seconds: 1.043`, receipt SHA-256 `76eddf57fa6b544012e52b70281b3d8495c1af4d77eb1955e07481f182938e90`):

| Fixture | Inspection | Expert layout | Drafter KV taps | Fused layers | Packed varlen | Lossless stream KL | Policy stream KL |
|---|---|---|---|---:|---|---:|---:|
| `qwen3_dense_gqa` | `safetensors_headers` | `none` | `[0, 1, 2, 3]` | `4/4` (`full`) | `PASS` (`0.0` leak) | `0.0` | `3.73e-6` (`balanced-mxfp8`) |
| `llama_dense` | `safetensors_headers` | `none` | `[0, 1, 2, 3]` | `4/4` (`full`) | `PASS` (`0.0` leak) | `0.0` | `1.52e-3` (`mlx-q4`) |
| `qwen3_moe_3d` | `safetensors_headers` | `split_2d` | `[0, 1, 2, 3]` | `4/4` (`attention`) | `PASS` (`0.0` leak) | `0.0` | `7.95e-5` (`nvfp4-blackwell`) |
| `mixtral_moe_split` | `safetensors_headers` | `split_2d` | `[0, 1, 2, 3]` | `4/4` (`attention`) | `PASS` (`0.0` leak) | `0.0` | `1.99e-5` (`balanced-mxfp8`) |
| `custom_standalone_causal_lm` | `live_module` | `none` | `[0, 1, 2]` | `3/3` (`full`) | `PASS` (`0.0` leak) | `0.0` | `3.78e-5` (`w8-lossless-head`) |
| `hybrid_vlm_recurrent_mla_moe` | `safetensors_headers` | `fused_3d` | `[1, 3, 5]` | header-only | header-only | header-only | header-only |

- **Negative controls.** A planted causal `Conv1d` before attention failed `probe_packed_varlen` (`unpacked_max_err = 0.909`, `leak_across = 0.458`, `passed = False`). A planted `0.5x` residual scale on a structurally valid pre-norm layer failed `_verify_fused_layer_parity` (`0/3` layers fused).
- **Scope boundary.** These receipts verify structural classification, solver feasibility, zero-leak gating, gradient parity, and layer-streaming mechanics on small CPU fixtures. Real model quality (full-checkpoint KL) and CUDA/MLX throughput still require running `myron onboard` and `myron quant eval-kl` on the target weights and hardware.

## 2027-01-02 10:40 Jerusalem · Flash benchmark client fixes and self-contained 2x GB10 recipe

Closed the remaining five Group B defects (seven audit findings: `Q6-1`, `L1-3`, `L6-1`, `Q6-3`, `Q6-4`, `Q6-8`, `L1-9`) in `myron/quant/flash_bench_v2.py` and `pyproject.toml`, bringing the repository audit to 188 of 197 confirmed findings fixed (the remaining 9 are historical notes on published figures left unchanged). Every new regression test in `tests/audit_1229/test_flash_bench_regression.py` failed on `60ba7c4` before the fix and passed afterward.

1. **Cold nonces, `cache_salt`, and reused-token accounting (`Q6-1`, `L1-3`, `L6-1`).** `run_concurrency_bench` now prepends a unique per-request hex nonce and sends a matching `cache_salt` in `extra_body`, recording `reused_prompt_tokens` from stream events or usage details (`45/45` distinct keys across `c=1,2,4,8` x 3 trials). Added `--trials` and `run_concurrency_trials` plus opt-in `--repeat-prefixes` (`repeat_prefixes=True`) for callers measuring warm prefix-cached replay.
2. **Post-first-delivery decode timing (`Q6-3`).** `_stream_one` requests `return_token_ids` and `return_token_timestamps`, opens the delivery window at the first token-bearing chunk, omits that opening chunk's tokens, and reports `delivery_decode_tps` alongside legacy `decode_tps`. Replies arriving in fewer than two deliveries report `delivery_decode_tps: null` and increment `single_delivery_replies` instead of dividing by trailing usage-chunk latency. On a virtual clock with 1 control token at prefill followed by 4-token bursts every `0.063874 s`, `delivery_decode_tps` matches `4 / T` to `1e-9` relative precision.
3. **Exact 1M needle sizing and incremental receipts (`Q6-4`).** Replaced `int(target_tokens / 19)` (`1,052,661` tokens at `1,000,000`, exceeding the `1,048,576`-token KV allocation) with exact Tekken v15 line accounting `(target_tokens - 41) // 20` (`999,981` prompt tokens + `128` completion budget). `run_suite` now writes atomic receipt updates after vision, tool calling, each concurrency level, and each long-context needle so partial runs survive an abort.
4. **Side-bound whole-word vision grading (`Q6-8`) and optional imports (`L1-9`).** Removed `"colored"` from the vision prompt and bound whole color words to explicit `left` and `right` clauses in `_check_side_colors`, rejecting swapped sides, negations, and echoed prompt substrings while passing all 16 committed replies across the eight Flash v2 receipts. Deferred `AsyncOpenAI` import to `run_suite` and added the `flash-bench` optional dependency group (`openai>=2.54.0`, `pillow>=12.3.0`).

Completed `docs/quant/recipes/flash-v2-spark/` for both NVIDIA DGX Spark and OEM GB10 workstations (including Lenovo ThinkStation PGX):

- Added all three numbered `b12x` patches (`0001..0003`) under `docs/quant/recipes/flash-v2-spark/b12x-patches/` and verified clean `git apply` against `local-inference-lab/flashinfer@94cd1e3c7668ce6a44485860697865ec861efbd6`, alongside clean `git apply` verification of all 15 `patches/0001..0015*.patch` against `local-inference-lab/hyperflare-blackwell-recipes@47494bda96d2388df0e2592bbbdd2e01553aed95`.
- Documented two-rank `flare join` + `flare export` commands across Core 1 through Core 4, two-rank `flare run` serving flags (adaptive `balanced` for `c=1..2` and fixed `k=5` `throughput` for `c=4..8`), 200GbE QSFP RoCE `MTU 9000` interface binding (preventing fallback to onboard 10GbE RJ-45 or `width=1` ~`25 tok/s` decode), cold vs warm prefix-cached concurrency interpretation, and the `CoreStorage.DEVICE_BASE = 0xF0000000000` (`15 TiB`) export workaround for driver `595.112.07` (`myron#19`, `NVIDIA/hyperflare-inference#1556`).

## 2027-01-01 01:30 Jerusalem · Slice 21 · A broken pass could hide in the rows left out

An independent review of the branch found that the gate of the last entry can pass a packed pass that is wrong. The gate dropped the rows that rounding turns from every comparison, their scores included. My planted errors were in all rows at once, so that test could not see it. On the tiny model of the tests I put an error into one left-out row at a time, four rows and two errors. The old gate passed all eight.

| One left-out row has | Token error alone finds | Gradient of its likelihood finds |
|---|---:|---:|
| corrupted token ids | 2 of 4 | 4 of 4, error 1.37 to 1.76 |
| positions moved by 40 | 0 of 4 | 4 of 4, error .16 to .43 |
| nothing wrong | passes | passes, error at most .008 |

- **Contrast.** The scores of all 32 rows now count, whether a row is in the gradient or not. A left-out row must also have the right gradient of its likelihood. The candidates' gradients do not cancel there, so rounding does not turn it. The limits are the same. At most a quarter of the rows can be out, before it was half. The three draws below had 6, 8 and 2 of 32.
- **On a real model.** Ten rows of public text, Qwen3-0.6B in bf16 on a CPU, shared prefix and fp32 sums. That gradient was off by .018 to .041 when the row was right, and by .183 to .253 with its positions moved by 40. The limit is .15. [Receipt](benchmarks/receipts/author_writer_pro6000.json).
- **What can still pass.** A small shift in a left-out row. One position gave .048 to .079 there, three gave .106 to .134.
- **Pair specialists.** Scores count on all units, and at most a quarter can be out of the gradient. There is no second gradient there, so an error that only such a unit's gradient shows can pass. The grid's summary lists every gate that left units out.
- **On a card, without a contrast: passes.** Six fresh adapters and a trained one, real rows that are not public, Qwen3-14B. Token errors of at most .0080 nats on 32 rows, gradient error at most .068 with FP8 and .034 in bf16. About 35 s for the references and 5 s for the gate.
- **On a card, with a contrast from a trained adapter: passes.** With fp32 sums the start of a real run passes on all rows, at .093 with a shared prefix and .106 with copied ones. In plain bf16 it needs the second look, leaves out one row and passes at .141. That look took 18 minutes. The end of that run passes on all rows at .126. Wrong token ids in one row are refused, whether that row is left out or judged. Positions moved by 40 in one row pass in both places, at .140 in the left-out row, so the finding on the small model does not carry over.
- **Open: a contrast from a fresh adapter is refused.** One seed, all three settings. Token errors are at most .0088, but the gradient of all rows is off by .36 to .52. Four of 32 rows are left out, and the worst of them has a likelihood gradient that is off by .37 to .57, over the limit of .15. The row gradients are not near zero: their norms run from 2.7 to 27, where the candidates' shares add up to 12 times as much at the median and cancel. The four rows hold 90% of the squared noise. I do not know yet whether the limit or the measurement is wrong. Plain unpacked bf16 on the same rows decides that, and the card was gone before it ran, as it was for a second seed. The limits stay.

**Batches hardly changed between epochs and seeds.** The lengths alone decided which texts share a pack, and the seed only ordered the packs. On 600 lognormal lengths 43% of the pairs in a pack stayed together from one seed to the next, on 300 pairs 74%, where chance gives 3%. Epoch 1 of seed 0 was also epoch 0 of seed 1. Lengths within a factor of e now trade places, and the plan comes from a hash of seed and epoch. The share is now 2.5% and 2.3%. Over 432 synthetic sets this took 0.45% more packs, at most 1.4% on average for one kind of set. A pass can have a pack more than the next, so a run now counts the steps of every pass. A spread over seeds that was measured before this is too small.

**Also fixed.** Every arm is scored in the mode its own gate took, and the kept weights say which. Finished cells of a grid count only for the same start tokens and the same bytes of model weights. A learning rate that diverges loses only itself. A cell that cannot be combined no longer stops the others. A search whose first part covers all its steps no longer fails. `--save` on a finished run says that there are no weights. Columns of two blocks that differ only in their arms have names of their own.

## 2027-01-01 00:30 Jerusalem · Slice 21 · One row held the error, and position 0 is a bad place to predict from

**Why the gate refused the contrast.** With candidates in the loss, the 32-row gate refused every start of one trained adapter: a gradient error of .476 with one shared prefix and fp32 sums, .192 with copied prefixes in bf16. Neither the packing nor the positions were wrong. One row of 32 held 94% of the squared error with the shared prefix, and without it the same pass had .099. The gradients of its six candidates largely cancel, so what is left is a small difference of large ones. Noise of bf16 size in the plain fp32 pass, unpacked, already moves that row's gradient by 46 to 139%.

So such a row says nothing about the packed pass. When the gate fails on all rows, it now measures every row's sensitivity on the fp32 reference alone and judges the others. The limits did not move, the error of all rows stays on record, and it refuses when more than half of the rows are out. I fixed the rule before I ran it:

| Adapter, rows | Left out | Shared prefix, fp32 sums | All rows | With planted wrong positions |
|---|---:|---:|---:|---:|
| step 50, first 32 | 6 | .111 | .475 | .350, refused |
| step 50, other 32 | 8 | .066 | .081 | .171, refused |
| step 60, first 32 | 2 | .091 | .102 | .190, refused |

Two of these three draws pass with all rows as well. The runs above tested every row before they judged, which took 20 minutes with six candidates. The final gate tests rows only after a refusal. That order has run on a CPU only.

**This corrects the entry of 21:10.** It says to try `--fp32-sums` when a start is refused. Without a contrast that helped. With one it can make the gate's figure worse, as the .476 shows.

**Four cards.** Up to 19,075 tok/s without a contrast and up to 10.87 rows/s with six candidates, on public text. The all-reduce takes about 17 ms of a step. I had left open why four cards end 15% of the distance moved away from one card. The same command twice on one card ends 21% apart with a contrast and 18% without. Four cards end 20% and 14% apart. So that distance is rounding, and not the all-reduce.

**One card with a contrast.** Best of three, six candidates, packs of 8,192 tokens:

| Prefix | Sums | Rows/s | Peak GiB | Gate on four rows |
|---|---|---:|---:|---|
| shared | bf16 | 2.90 | 72.2 | passes, .115 to .125 |
| shared | fp32 | 2.48 | 78.5 | passes, .067 |
| copied | bf16 | 1.29 | 68.1 | refused, one token error of .040 nats |
| copied | fp32 | 1.10 | 74.4 | passes, .083 |

**What lost.** Packs of 16,384 tokens are slower in all three cases tried. `torch.compile` on the unfused layers gives 2,439 tok/s, and a later token reaches an earlier state, so the gate refuses it.

**`myron pair-specialist`.** Small models on matched pairs of texts by two authors: one model per author, preference training that goes on from those two with their own scores as the reference, and a classifier. The reference is read once and kept, so there is no second model on the card. The preference loss agrees with the formula that TRL uses, and its packed gradient with autograd in fp32. On 308 pairs of public text the classifier trains at up to 73,917 tok/s at 0.6B and 13,768 at 4B, and preference training at up to 55,600 at 0.6B. [Receipt](benchmarks/receipts/pair_specialist_pro6000.json).

The gate refused the per-author models at 1.7B and 4B, and at 0.6B it asked for fp32 sums. The error sat on the first token of short texts. It was predicted from position 0, whose state is huge, and bf16 rounds what comes from there by 1.1 nats (root mean square, 0.6B). A text now starts with the end-of-text token and a line break. On 48 texts in plain bf16 on a CPU, 5 were over the limit before and none after, and the worst error fell from .158 nats to .022. The speeds above are from before that change. On pairs that are not public, both arms then passed with FP8 at 0.6B, 1.7B and 4B, with a gradient error of .115 or less and no row left out.

## 2027-01-01 00:03 Jerusalem · Flash pack identity, long GDP rows and tool calls

I reproduced a wrong key read in the last row of an eight-row batch on an NVIDIA RTX PRO 6000 Blackwell Server Edition. At 19,973 tokens, the row starts at element `7 × 19,973 × 40 × 3 × 128 = 2,147,496,960`. The stride fits in a signed 32-bit integer. The product overflows. I put zeroes before the key tensor so the old kernel could read the wrong location safely. At 20,000 tokens it read the zeroes.

I cast the batch and time indices to 64 bits before multiplying, following [Triton's type rules](https://triton-lang.org/main/python-api/triton-semantics.html). All eight rows matched separate runs bit for bit at 3,072, 19,972, 19,973 and 20,000 tokens. Peak allocation at 20,000 was 32,132,726,784 bytes. Driver 595.112.07, PyTorch 2.15.0+cu132, CUDA 13.2, Triton 3.9.0 and Python 3.12.15.

### What a repeat conversion verifies

Both converters keep the first manifest when the shards and conversion settings match. A repeat can finish writing missing metadata and checksums. A changed plan fails before touching the saved widths. The new converter hashes require a fresh output directory for a new conversion from an older version. The reader checks are unchanged. The codec in `flash.py` is byte-identical to `c1eace8`.

I checked 32 Gaussian inputs per expert on six synthetic eight-expert layers. Each started at width 7,168 with 1,536 latent channels. I used full, narrowed and mixed widths at 50% and 56% splits. The largest relative L2 error between the two ranks summed and the retained expert was below 1.32 × 10⁻⁷. The retained-weight limit is 0.002. For an expert that actually drops energy I also check its output against the original expert, with a limit of 0.002 plus the square root of the energy cap. The proxy alone cannot guarantee that error.

The ledger counts one group byte per channel, two sets of offsets, padded down scales and sparse high rows. I check the actual bytes against both the upper bound and the user's budget. In these six layouts the upper bound exceeded the payload by less than 2.24%. The layer price can go up when an expert gets narrower. Moving the split can force one rank to pad a larger scale table for every expert. With an explicit budget, I walk the energy cutoffs in order, keep the cheapest layout seen per layer and check whether a wider expert can reduce the total. I spend spare tiles on the largest remaining tails. This search can miss combinations of width changes. The packer checks the resulting byte count before it writes a layer and checks it again on resume.

I compared the predicted bytes with the actual partitions for 168 more synthetic layouts across all seven supported rank splits. Every count matched.

I rebuilt both partitions in memory on the original 422B source at a 50% split and an energy cap of 1e-5. The width plan, both rank widths and both payloads matched the published pack in all 36 layers. Across 18,432 experts, the largest relative L2 error was 5.47e-07 against the retained weights and 0.004044 against the original. I wrote no new checkpoint.

The conservative estimate was 163.10 GiB. The actual routed payload was 161.46 GiB. I used that exact byte count as the budget. The planner widened 35 experts across 14 layers, yet the partitions took 185,088 fewer bytes. The weights, channel maps and up scales grew by 11,396,352 bytes. The down scales shrank by 11,581,440 bytes because the two ranks needed less padding. The limit applies to both ranks together. Rank 0 shrank by 392,192 bytes and rank 1 grew by 207,104. The same plan fit one byte below the published payload. At 162 GiB it changed 1,543 experts in 22 layers.

| At the same energy cap | Planned channels | After trimming | Payload in bytes |
| --- | ---: | ---: | ---: |
| Published widths | 108,880,896 | 108,817,792 | 173,367,301,216 |
| Budget of 173,367,301,216 bytes | 108,889,856 | 108,825,088 | 173,367,116,128 |
| Budget of 162 GiB | 109,275,904 | 109,194,496 | 173,946,128,224 |

I rebuilt each changed layer and reused results only for identical width plans. All three prices matched the partition bytes exactly. The largest relative L2 errors against the source for the two new plans were 0.003719 and 0.001487. I also imported the 36 saved profiles on macOS without the source weights and got the same widths, prices and maximum energy losses. A separate calculation matched each rank in every layer. The allocator refused a budget of 166,812,062,207 bytes. The active 4-bit weights alone need at least 166,812,062,208 bytes. [Per-layer results and budgets](benchmarks/receipts/quant/flash-v2/pack-source-check.json).

Each imported profile must match the revision, source, codec and file digest. Without a driver version file I try `nvidia-smi` and record a missing value if that also fails.

### What the evaluation measured

The 12 rows labeled `tool_calling_json` on December 27 encoded marker text as ordinary tokens. The reported 0.0157 and 0.0214 nats came from `eps1e5_balanced_mxfp8` and `eps0_full_trunk_mxfp8` on those JSON and instruction prompts. Those arms also had different energy caps. I cannot attribute the gap to a single projection change.

I checked the [Mistral v15 call format](https://github.com/mistralai/mistral-common/blob/main/src/mistral_common/tokens/tokenizers/instruct.py) against the pinned tokenizer. All 12 rebuilt rows include the tool definition, model settings, instruction, call name, arguments and EOS. They take 121 to 174 tokens each. My first version used the right call tokens and missed the model settings and an empty description in each tool definition. I then compared all 12 complete sequences with `mistral-common` 1.13.1 on the pinned v15 file. With `reasoning_effort=low`, every token matched. The default prompt also matched explicit high effort. I included two controls without a settings block.

I ran all seven variants against the 422B source. The 60 rows cover the original 12 JSON prompts and four formats for the same 12 calls. The low-effort sequences have 1,711 next-token predictions. I scored the 364 call tokens separately, starting at `[TOOL_CALLS]` in each row and including EOS. Each prediction uses the supplied prior tokens. I did not generate or execute calls.

At the same zero energy cap, balanced MXFP8 and full trunk MXFP8 differ in the attention and MoE latent projections. Here is the mean KL in nats per token.

| Input | Balanced, whole row | Full trunk, whole row | Balanced, call | Full trunk, call |
| --- | ---: | ---: | ---: | ---: |
| Original JSON text | 0.015946 | 0.022813 | n/a | n/a |
| Low effort | 0.160166 | 0.186125 | 0.007479 | 0.020676 |
| High effort | 0.153227 | 0.194742 | 0.018038 | 0.037232 |
| Omit settings | 0.170029 | 0.198653 | 0.037485 | 0.035409 |
| Omit settings and description | 0.185140 | 0.211894 | 0.015060 | 0.023195 |

The 949 tool definition tokens accounted for 94.0% of the whole sequence KL for balanced and 92.5% for full trunk. Within the calls, 25 function name tokens accounted for 77.6% and 89.1% of the KL. The 303 argument tokens averaged 0.002009 and 0.002697 nats.

The two builds each agreed with the reference model's top prediction on 362 of 364 call tokens. A single position contributed 49.9% of the call KL for balanced and 84.5% for full trunk. The median per call was 0.002623 and 0.002913 nats per token. Omitting only the settings reversed the order of the means.

The reference model assigned the opening tool marker a mean negative log likelihood of 11.03 nats at low effort. This test measures how closely two builds follow the reference when I supply the preceding tokens. It does not tell me whether the model would initiate the call or use the right arguments on its own.

The selected balanced build at 1e-5 measured 0.174010 over the whole low-effort sequence and 0.016753 on the call. The 116-row result still describes the original corpus. I kept the same build. [All seven variants](benchmarks/receipts/quant/flash-v2/ablation-v2-tool-rows.json).

The evaluator now applies the embedding policy to the rows it reads and records the source check, corpus digest, width digest, retained width, curve digests and cap. On a one-layer synthetic checkpoint, changing only the embedding policy from lossless to MXFP8 moved mean KL from 0 to 0.005067. All seven published arms used lossless embeddings.

These ten fixes cover 11 of the 18 outstanding Flash findings. Seven findings remain in the serving benchmark. The audit now has 181 fixes across 197 confirmed findings. The nine findings about published figures remain on record.

All 38 new tests failed on `c1eace8` and passed with the fixes. I also restored 18 errors one at a time. Each failed the intended check. The final Flash suite passed all 95 tests on the GPU. [GPU and tokenizer receipt](benchmarks/receipts/quant/flash-v2/pack-eval-checks.json).

## 2026-12-31 22:20 Jerusalem · Slice 21 · Splitting packs never worked

Three runs on four cards stopped in the pack planner. Several cards need a multiple of their number in packs. The planner first spreads the rows evenly, and when that does not fit it splits the packs with the most rows. The split wrote `big[1::2] = []`, which Python refuses for every pack of two rows or more. So this path had never run, and no test had reached it. It is `del big[1::2]` now. A test plans rows with 0 to 9 large units for 1, 2 and 4 cards. It checks that every row comes once, that no pack is empty or too long, and that every card gets as many packs as the others. Plans that worked before are the same as before.

## 2026-12-31 21:10 Jerusalem · Slice 21 · FP8 learns like bf16, and the gate takes 32 rows

I trained the case that the four-row gate refused, with FP8 backward and with bf16, both fused. Rank 16, a learning rate of 1.5e-4, 200 updates of four packs, two random starts of the adapter, no contrast. The rows are real and not public, so the [receipt](benchmarks/receipts/author_writer_pro6000.json) has differences only.

| Start | Backward | Gradient error, 32 rows | Gradient error, four rows |
|---|---|---:|---:|
| first | bf16 | .025 | .141 |
| first | FP8 | .063 | .151, refused |
| second | bf16 | .034 | .121 |
| second | FP8 | .067 | .134 |

| Compared | Step loss, mean difference | Step loss, mean size of the difference | Held-out loss |
|---|---:|---:|---:|
| FP8 minus bf16, first start | -.00005 | .00047 | +.0013 |
| FP8 minus bf16, second start | -.00024 | .00045 | -.0005 |
| Second start minus first, bf16 | +.00004 | .00055 | +.0020 |
| Second start minus first, FP8 | -.00015 | .00064 | +.0001 |

FP8 moves the loss no more than another random start does, and the held-out loss goes once up and once down. So the four-row gradient refused a run that learns like bf16.

**The gate now takes the gradient of 32 rows by default.** The limits are the same. The four rows still judge the token errors and the leaks, and their gradient error stays on record. `--gradient-rows 0` gives the old gate.

**32 rows can still refuse a start.** On public text of six synthetic authors, one random set of 24 rows failed at rank 16 and at rank 64, with FP8 (.180 and .163) and with bf16 alone (.164, and a cosine of .989). Another set of 24 passed, and 96 rows passed everywhere, at .088 or less. If a start without a contrast is refused, try `--fp32-sums`: with bf16 it brought the failing set to .098 and .075. With a contrast it can do the opposite: see the entry of 1 January.

The curves cover rank 16 without a contrast. With a contrast FP8 stays off, because it failed on 24 rows too.

**The training log is on disk after every step.** It was buffered before, and three healthy runs looked hung for 10 to 14 minutes. A killed run now leaves step records past its last checkpoint. The run that resumes there takes them out and logs those steps again.

## 2026-12-31 20:00 Jerusalem · Slice 21 · A review finds eight holes around the training loop

An independent review read the author writer. It found no error in the gradients, the loss or the hand-written backward. It did find eight holes around them. Each fix has a test that fails without it, on the CPU. None of it has run on a GPU yet.

- **A broken adapter read as perfect.** NaN scores became 0, which beats every log-probability, and ties went to slot 0. The encoder always puts the true author there. Now `read`, `--eval` and the watched rows stop when a score is not finite. A tie between n candidates counts as 1/n.
- **Resume took a foreign checkpoint.** It accepted another LoRA alpha, another base model or another start adapter of the same shape. The checkpoint is now bound to the base model's id, every adapter's rank and scaling, and a digest of the start values. Checkpoints written before today do not resume with this version.
- **The gate on resume measured the wrong adapter.** It took the start adapter. Now it takes the one from the checkpoint.
- **The gate never called the loss that trains.** A loss seven times too large passed. The gate now compares the recipe's weighted loss on one pack with the same sum from the fp32 reference scores, worked out from the definition.
- **Plans with empty packs.** Nine full rows in groups of eight gave seven empty packs, and one rank would crash alone. Such a plan is now refused with a message.
- **`--eval` scored only the start.** Without `--eval-every` it now scores the start and the end.
- **Smaller ones.** FP8 is no longer reported when no layer is fused. A helper without a caller is gone, and so is a copy of all adapters that only served their names.

**A gradient check on more rows.** `--gradient-rows 32` lets the gate compare the gradient on 32 rows drawn at random, the same in every run. The four rows still judge the scores and the leaks, and their gradient error stays on record. It is off by default until loss curves show that a run it lets through learns like bf16.

## 2026-12-31 19:10 Jerusalem · Slice 21 · FP8 fails a gate at rank 16, and the shortest row explains why

On a second set of real rows, FP8 backward failed the gate from a fresh adapter at rank 16. No contrast, four rows: the shortest, the longest, and the first with and without a prefix. One start each on an RTX PRO 6000 Max-Q.

| Rank | Backward | gradient cosine | gradient error | |
| --- | --- | --- | --- | --- |
| 16 | bf16 | .9901 | .1408 | pass, barely |
| 16 | FP8 | .9887 | .1508 | fail |
| 64 | bf16 | .9994 | .0333 | pass |
| 64 | FP8 | .9968 | .0811 | pass |

My sets of up to 96 rows in the entry below did not show it. So there is no general answer for FP8 from a fresh adapter. The gate at the start of each run decides, and `--no-fp8-backward` is the way out.

**It is mostly bf16.** Errors that do not depend on each other add in squares. By that rule FP8 adds .054 at rank 16 to an error that was already .141. I then compared bf16 with fp32 on a CPU, row by row and without FP8:

- **One row decides.** The gradient of a row grows as its answer gets shorter. The shortest row has 35 tokens and gives 73% of the mean of the four.
- **That row is a lottery.** With 24 random starts of A, its error runs from .031 to .295 at rank 16 and from .030 to .390 at rank 64. The medians are .054 and .069. It is above .15 in 3 and 5 of the 24. So I put the pass at rank 64 down to the draw and not to the rank.
- **The error sits on single tokens.** This is an observation without a receipt. The states are off by about 1% or less at almost every token, as bf16 should be. But in the row I looked at most closely, one token with 0.2% of the gradient carried 42% of its error at layer 5. Between about layers 7 and 20, the gradient at such a token reacts strongly to tiny changes.
- **Length is not the cause.** A row of 422 tokens had an error of .57 in one draw and .13 in the next. Short rows only weigh more.

The CPU did not repeat the failure itself. With the failed run's own A, the four rows gave .058 there. The CPU rounds differently, so this shows how often a bad draw comes, not that one.

**Are the four rows a fair choice?** For the token errors and the leaks, yes: they cover the extremes. For the gradient, no. A pack holds dozens of rows, and there the bad draw of one row counts for little. On 32 rows spread over all lengths the error was .097 and .044 in two draws. Random picks of 24 of them never passed .15 in 4,000 tries per draw. Picks of 16 did in 28% of the tries in one draw, and picks of 4 in 12%.

So I propose to keep the four rows for tokens and leaks, and to compare the gradient on 32 rows from a fixed seed, with the same limits. I have not changed the gate. A looser check right after a failure needs a loss curve first.

**Learning rate.** An observation without a receipt. In a search of 200 updates from the base model on the same rows, 5e-5 was too low at rank 16, 1.5e-4 and 4.5e-4 were far better, and rank 64 at 1.5e-4 was best. The help now says to start at 1.5e-4 for a fresh adapter and ten times lower for a trained one, and to choose with rows held back from training.

Receipt: `benchmarks/receipts/author_writer_pro6000.json`, under `gate_at_the_start_of_a_run` and `why_the_gate_moves`.

## 2026-12-31 17:30 Jerusalem · Slice 21 · Three runs per figure, and long packs lose

Four RTX PRO 6000 Max-Q cards, one process per card, Qwen3-14B-Base, PyTorch 2.15.0+cu132, CUDA 13.2. The session ended early, so half of the list is still open.

**Speed, three runs each.** Rank 16, packs of 8,192 tokens of public text, no contrast. The power limits moved between 274 and 294 W, and all cards were busy. The table has the best run of each. The spread within a variant is at most 1.3%.

| Layers | tok/s | | mJ per token | peak GiB | gradient error |
| --- | --- | --- | --- | --- | --- |
| unfused, the baseline | 2,315 | | 126.2 | 83.1 | .034 |
| unfused, Myron's LoRA and head kernels | 2,446 | 1.06x | 112.1 | 82.9 | .033 |
| fused | 3,956 | 1.71x | 74.2 | 68.2 | .033 |
| fused, FP8 backward | 4,813 | 2.08x | 61.0 | 80.5 | .087 |

The rates are 1 to 4% below the single runs of 14:30, which had the machine to themselves. The ratios hold.

**Rank 64 costs little.** On one card at 284 W: 3,886 tok/s and 70.9 GiB fused, 4,676 tok/s and 83.2 GiB with FP8 backward. One run each.

**FP8 backward passed from fresh adapters on one corpus, and failed on the next.** The failing case is in the entry above. These are real rows without a contrast, in sets of 4, 24, 24 and 96. At rank 16 the gradient error is .060 to .075, at rank 64 .061 to .081. The limit is .15. Fused bf16 has .021 to .030. `--fp32-sums` lowers the mean loss error by 29 to 65% but does not help the FP8 gradient, so the error there most likely comes from FP8 itself. I have not run this gate from a trained adapter.

**Dropped: longer packs.** They no longer fit without checkpointing, and that costs more than the packing saves. One run each.

| Pack | fused | fused, FP8 backward | layers checkpointed |
| --- | --- | --- | --- |
| 8,192 | 3,956 | 4,813 | 0 and 0 |
| 16,384 | 3,294 | 3,655 | 13 and 20 |
| 32,768 | not run | 3,161 | 33 |

**Kept: the last layer for scored positions only.** Computing it for every token gives 4,682 and 4,725 tok/s, against 4,793 and 4,813 on the same two cards. That is 2% for the same gradient error.

**The contrast, third set of rows.** From the trained adapter, gradient error on the two sets of 24 rows:

| | copied prefix | shared prefix | |
| --- | --- | --- | --- |
| fused bf16 | .127, .083 | .124, .081 | pass |
| fused bf16, fp32 sums | .080, .050 | .079, .049 | pass |
| FP8 backward | .243, .197 | .242, .173 | fail |
| FP8 backward, fp32 sums | .223, .161 | .214, .157 | fail |

The shared prefix now passes on all three sets, and it is as exact as six copies. FP8 backward stays off with a contrast.

**Four cards against one.** Five updates on four cards, and five on one card that accumulates the same packs. Without a contrast and with FP8 backward, the losses agree within .0007. With a contrast the first loss agrees within 1e-8 and the later ones differ by up to .024. The adapters end 15% of the distance moved apart. I think that is rounding: the bf16 copy of the adapters turns small differences in the reduced gradient into other scores. One card that takes the same packs in another order would show it. That control has not run, so with a contrast this stays open.

**Open.** That control. Throughput on four cards and the cost of the all-reduce. `torch.compile`. Three runs for the contrast speeds. Fresh adapters with a shared prefix and `--fp32-sums`. 200-step loss curves: unfused against FP8 backward, and shared against copied prefixes. Stop and resume on a GPU with a contrast. The likelihood gate with FP8 backward from a trained adapter.

Receipt: `benchmarks/receipts/author_writer_pro6000.json`.

## 2026-12-31 16:16 Jerusalem · The 62 smaller findings of the audit

The audit entry of 30 December, 08:45, left 62 confirmed findings open, besides 18 in the Flash v2 files and 9 about published figures. All 62 are fixed, and so are defects of the same kind that turned up on the way. Fifteen fresh reviews in eight rounds ran the branch beside 34df2b2 and found defects in the first versions of these fixes. Those are fixed as well, apart from the limits named below. The tests are in `tests/audit_1229/` and `tests/test_dflash2_model.py`. Of 851 new cases, 690 fail on the code of `main` at b678864. 148 pass there, because they hold what has to stay as it was, and 13 did not run. Five scripts in `experiments/qwen_machine_code` read and write JSONL in another way now and have no test.

| Area | Main defects on 34df2b2 |
| --- | --- |
| Harvest | a verified answer was lost when its compaction failed or the run was stopped; calls that lost a hedge were missing from the cost and from the token limit; the yield governor cut the thinking budget by itself; a U+2028 inside a string cut a JSONL row in two |
| Tether and DFlash2 | rows were held out by their place in the corpus, so a run that continued a checkpoint on a larger corpus validated on rows the checkpoint had been trained on; ranks waited forever for a rank 0 that was gone; some interrupted runs could not be resumed; `patch-vllm` stopped halfway in vLLM 0.36.0 |
| Signature recipe | the sub-centre balance term averaged over all classes and could not see one that had collapsed; `route_ids` counted some pairs twice at the default settings; a model that gives NaN scored like a guess |
| Streaming speech | the look-ahead grew with every encoder layer; the encoder heard the padding of the batch; a batch whose longest clip is silent stopped the loss; the ASR reward punished a correct transcript of repeated words |
| 4090 proof | an interrupted assembly lost all encoded shards or sealed a file that was cut short; the BF16 reference was kept in FP16; two jobs with different `TMPDIR` values got the same GPU |
| DeepSeek 1214 | a rerun kept layers from another calibration or other settings without a word; a part waited forever for one that had died |
| Importers | a download that was cut short was imported, and its own verify passed; no student could train on the teacher shards of a finished export; the sources of a layer were deleted before their copy was on disk |
| Commands and docs | `python -m drinkme.X` did not start, two published W8 fetch commands among them; the `drinkme` planner needed torch; 173 links in `docs/quant` led nowhere; eight code samples on the web page showed calls that fail or functions that do not exist |
| Bench and gate tools | one failed request lost every timing before it; the Glimmer gate read the first few of eight languages only; the W8 choice check compared the dense model with itself |

What changes for a user:

- **Streaming encoder.** Older checkpoints load, but they were trained with the old mask and give other outputs now. A chunk is 40, 160, 280 or 560 ms at a 10 ms hop for a look-ahead of 0, 3, 6 or 13 frames, at any depth. Entry 006 calls the same four 80, 320, 560 and 1120 ms.
- **ASR scores.** A correct transcript of repeated words keeps its full reward. A slice without a non-speech clip has no `nonspeech_hallucination_rate`. It was 0.0 before.
- **Signature recipe.** The default loss is bit-identical for rows without padding or padded on the right, and older heads load. With `route_ids` in the batch, `route_pos_boost=2.0` gives the earlier contrastive loss. The balance term looks at every class on its own, so its values do not compare with older logs. A term whose part is missing from the head, an unknown `primary_eval_mode`, and `cavity` without `cavity_alpha` are refused before the first step. `ortho_proj_weight` is new and off.
- **Signature depths.** With `selective_hidden_states=True`, the default of `load_hf_signature_classifier`, a depth is read where its layer receives it. That is another tensor at depth 1 of a DeBERTa-v2 with a convolution, and at depth 0 of an ELECTRA with projected embeddings or of a trunk that scales or normalizes its embeddings in a step of its own, such as Granite and NanoChat. A head that was trained that way on one of these has to be trained again.
- **Signature heads and left padding.** In a row that is padded on the left, the readout leaves out the first token of the text. Before, it left out column 0, which is padding there. The state of a head says which rule it was trained with, so an older run or export keeps the older one. That is one entry more in the state, so with `torch_strict_partial_resume` an older run cannot be resumed, and an older version refuses the new state in a strict load. A new export also names its `subcenter_temp`, and a classifier that is built without one takes it from there.
- **Eval slices.** A slice with nothing to score stops a run at step 0, in every recipe. The speech and drafter recipes gave it a score of 0.0 before, and the others went on without ever writing `best/`. Routed likelihood, routed MTP and the healed drafter leave out rows with nothing to score. When a score is NaN at an evaluation, a warning names the slice that holds the checkpoint back.
- **Validation rows of Tether and DFlash2.** Every domain gives its share, and all rows of a conversation are on one side. New validation numbers do not compare with older ones. Each checkpoint gets a `row_split.npz` with digests of its conversations. A run that starts from it keeps its validation rows and holds out nothing it was trained on. An older version of the trainer does not know the file and leaves it as it is, so delete it when such a version has trained in the same directory. Whoever has that file can test whether a given conversation was in the training set. It also has the last two names in the path of the start checkpoint, or one if that is right in the home directory.
- **Checkpoints without that file.** The published Tether checkpoints have none, and a run from one says so. Tether then holds rows out by position, as before, so the validation rows stay the same on the same corpus. Other answers to their prompts are left out of the training rows now. `--record-split ROWS` writes the file, or completes that of a run whose start had none then, and trains nothing. In a chain of runs the oldest one comes first. It takes the command of the run and the number of training rows in its log, which is 7640 in "Tokenized valid=8000 (train=7640" and 1840 in "[d2] rows 1840 held 160". Both trainers refuse when the data gives another number, and Tether also when the training state or the scores of the run name other rows. Three kinds of run cannot be recorded: a DFlash2 run of 30 or 31 December, because that code drew the rows in another way, one that left neither `train.jsonl` nor `receipt.json`, and a Tether run from before 26 December whose rows the tokenizer code of today keeps or drops differently. A Tether run that was started again from its own `best/` replaced that checkpoint, so its record keeps a gap. When a directory has checkpoints of two runs, the command records those of its run and names the ones it leaves out, or it asks to move one away. It cannot always tell them apart when the scores are equal, when a copy changed the file times, or when the later run had the same rows and options and another start. It leaves out copies with a name of their own as well. It also works after the start checkpoint was deleted or replaced, and the record says then that rows can be missing.
- **DFlash2 from the published drafter.** `myron dflash2 train` starts from `RadixArk/Qwen4-35B-A3B-Dflash2` again. Since 79ce874 of today it stopped with a `TypeError`, because that config has `"num_target_layers": null`.
- **Tether v4 continuation of 19 December.** With the old split, about nine in ten of its validation rows had been training rows of v4. So v4 was scored on rows it knew, and that run does not show whether more data helps. v4 was trained by the script in `tether-qwen4`, which tokenized its rows in the older way, so its `row_split.npz` has to come from the rows and the split of that script. Then the run can be repeated.
- **Tether runs.** Interrupted runs from scratch with `--tether-v3`, `--v4-selector` or `--v4-gdn` can be resumed, those of earlier versions too. The token cache is built once more. All ranks of a run have to start within five minutes. After that, a teacher can take as long as it needs to load. When one rank ends meanwhile, the others end too, within about five minutes. Without validation rows, only `latest/` is saved (DFlash2: `last/`). `patch-vllm` has nothing to do in a vLLM that knows `qwen4_moe` and says so.
- **Harvest.** Rates in the receipt cover the current call only, and every paid call counts, so they do not compare with older receipts. A call that was cut counts with its prompt and with what it had streamed. `min_token_yield_floor` is 0 by default, which leaves `--thinking-budget` alone. `--compaction-models NAME` calls that model. Before, a name that was not in `--model` was ignored and the solver compacted its own answers. A stop, a deadline or a signal cuts the calls in flight, keeps every finished trace and ends the run about a second later. It still waits for a verifier that is running, and for an answer that does not come as a stream, which cannot be cut. A second Ctrl-C does not wait for that answer. `cancel_stragglers` gives it up as well now, so its call is paid for and the next run asks again. After SIGTERM the exit status is 143, which systemd counts as a failure unless the unit has `SuccessExitStatus=143`. Each call runs in a thread of its own, so a client that keeps state per thread sees a new one every time.
- **Bench tools.** The file of `--out` is replaced by a complete report only. Until then the report is in `FILE.partial`. A tool that is copied out of `tools/quant` needs `out_file.py` beside it. Bad arguments, such as a missing directory or a task name twice, are refused before the first request. The windows of the Glimmer gate cover every source of a domain, and `compare` refuses a new run against an older one, so the BF16 reference has to be scored once more. When the model shows no answer, the next turn of `cache_probe` follows a text of about 300 words. A first request that hits the cache is reported as `first_cached`.
- **GPU lock.** It is in `~/.cache/myron/gpu-locks/`, for every tool that leases a GPU. The old place below `TMPDIR` is locked as well. Two accounts on one machine exclude each other only if they share it, or the directory in `DRINKME_GPU_UUID_LOCK_DIR`. A card that reports no memory use, as in a DGX Spark, can be leased now, with a warning.
- **4090 proof.** A reference in FP16 is measured again once. A cache without a record of its inputs is used with a warning when its shape and settings fit. It was refused before.
- **DeepSeek 1214.** Directories from before are used with a warning. A run with other settings is refused before the model loads, another `--head-k` after it. Once no part runs any more, a build can go on with another number of parts, as after a GPU is lost. Finished layers stay, and a layer that is not finished is refused until its part files are deleted. Two processes with the same part number are refused. Where two hosts do not see each other's locks, the second one logs a warning. A part that waits for one that is gone gives up after 10 minutes. SIGTERM ends a part in order. The launcher ends all parts when one fails, and after Ctrl-C or SIGTERM, and it kills one that has not ended after a minute. After a SIGKILL on another machine, in a container that mounts the volume for itself, or on a file system without locks, nothing shows whether a part still runs. The others wait for it, and a start with other settings or another number of parts is refused until its `alive` file is deleted. The message names that file. The launcher needs bash 4.3. Pass 0 replaces the layer files of an earlier run in `--out`, and the planner refuses statistics of two runs.
- **Glimmer and Inkling.** Glimmer import and verify refuse a release with a cut file or without one of its shards. The graft does so for the language build. Of the vision build it needs only the vision tensors, and it refuses a module without its scales or biases. The completion marker of the Inkling exporter is `inkling2_small_DONE.json` beside the receipt. Finished exports still pass the audit. To train on one of those, run `myron data mark` on its shards first.
- **Healed drafter.** A new export has other bytes. In ordinary weights about 2% of the INT8 codes move by one step, in rows of very small weights more. Weights that do not fit the format are refused.
- **Sealing.** `myron data seal --purge-local` writes a local archive to disk before it deletes the payload, which takes longer.

Tests: 4,543 passed and 142 skipped on an RTX PRO 6000 with torch 2.15.0. On an M5 Pro 4,406 passed, 204 were skipped and one failed. That one needs the `openai` package and fails on `main` too. 439 MLX tests passed there, and 23 were skipped. Tether and DFlash2 also trained on the PRO 6000 with vLLM 0.35.0. A Tether run of 40 steps that was killed at step 25 and resumed ended at 2.518 expected tokens per cycle, and the same run without a break at 2.515.

Still open: the 18 findings in the Flash v2 files, which are being changed on another branch. The 9 about published figures stay as they are.

---

## 2026-12-31 15:40 Jerusalem · Slice 21 · The shared prefix passes from a trained adapter

I ran the contrast gate again with one shared copy of the prefix, with and without `--fp32-sums`. Fused bf16, six candidates, the same trained adapter and rows as below, one RTX PRO 6000 Max-Q at 300 W, PyTorch 2.15.0+cu132, CUDA 13.2. One run each.

| Prefix | Sums | gradient cosine, 4 and 24 rows | gradient error, 4 and 24 rows | 24 rows, forward and backward | peak GiB |
| --- | --- | --- | --- | --- | --- |
| copied | bf16 | .9930, .9920 | .125, .127 | 19.1 s | 67.7 |
| copied | fp32 | .9974, .9968 | .073, .080 | 22.2 s | 73.9 |
| shared | bf16 | .9943, .9926 | .107, .123 | 8.2 s | 66.2 |
| shared | fp32 | .9982, .9969 | .061, .079 | 9.5 s | 71.8 |

All eight pass, with no leaks. The 4 rows are among the 24. Two things follow:

- **The shared prefix is not less exact here.** It is as close to fp32 as six copies, and 2.3x faster. The misses in the entry below came from fresh adapters with FP8 backward and from a weakly trained adapter in unfused bf16. So the adapter matters, and I was wrong to put the miss down to sharing alone.
- **`--fp32-sums` works on the GPU.** It cuts the gradient error by 35 to 43% and costs 16% more time and about 6 GiB. Shared with fp32 sums is still 2.0x faster than what a contrast run uses now, and more exact.

The third set of rows is missing: the run had 600 seconds, and they ended while it computed that reference. Also open are fresh adapters with `--fp32-sums`, and loss curves of shared against copied prefixes. The defaults do not change before that.

Receipt: `benchmarks/receipts/author_writer_pro6000.json`, under `shared_prefix_from_a_trained_adapter`.

## 2026-12-31 14:30 Jerusalem · Slice 21 · A causal LM that names the author of an answer

`myron author-writer` trains LoRA on a causal LM to write as each of its authors: p(answer | author tag, request, other replies). To attribute an answer, it scores the answer under every candidate author. The slice is open. What is missing is at the end.

**What others do.** PyTorch's [`varlen_attn`](https://docs.pytorch.org/docs/main/nn.attention.varlen.html) runs flash attention on packed rows. Its docs warn that the default split choice depends on the batch, so results can change with the neighbours of a row. [EpiLoRA](https://arxiv.org/abs/2611.03899) adds the adapters' up-projections in the epilogue of low-precision GEMMs and trains on FP8 weights. An [Unsloth change](https://github.com/unslothai/unsloth/pull/12027) shows how sensitive FP8 kernels are to `torch.compile`: 1,710 to 204 ms a step after taking it off. A [study of MXFP8 training](https://arxiv.org/abs/2610.34915) finds that it pays only above about 4,500 tokens per micro-batch. My baseline is packed flash attention with bf16 weights, fp32 adapters and an fp32 head, as in a good script of today.

**What I chose.** Adapters on frozen weights leave room that a general trainer cannot use. `fused_decoder.py` turns a decoder layer into three autograd functions. Projections that read the same input share one GEMM, with the adapters as extra columns. RMSNorm, SwiGLU and the rotation are single Triton kernels. Backward rebuilds what is cheap to rebuild, so no layer needs checkpointing at 8,192 tokens. The frozen matrices can carry the gradient back in FP8. The forward pass stays bf16.

**Speed.** Qwen3-14B-Base, r16 on all linears, packs of 8,192 tokens of public text, one RTX PRO 6000 Max-Q at 300 W, PyTorch 2.15.0+cu132, CUDA 13.2. One run each.

| Layers | tok/s | | mJ per token | peak GiB | layers checkpointed | gradient cosine / error |
| --- | --- | --- | --- | --- | --- | --- |
| unfused, the baseline | 2,398 | | 124.3 | 83.0 | 14 of 40 | .9993 / .036 |
| unfused, Myron's LoRA and head kernels | 2,527 | 1.05x | 117.9 | 82.8 | 14 of 40 | .9994 / .036 |
| fused | 4,011 | 1.67x | 74.3 | 68.6 | 0 | .9992 / .039 |
| fused, FP8 backward | 4,912 | 2.05x | 60.6 | 80.9 | 0 | .9958 / .091 |

All four pass the gate: at most 0.015 nats mean and 0.03 max per token against fp32, gradient cosine at least 0.99, relative gradient error at most 0.15, no leaks. On a Server Edition card at 600 W the first three reach 4,004, 4,258 and 6,017 tok/s. There, reading 18 candidate authors takes 0.22 s per answer with one copy of the prefix and 0.37 s with a copy per author.

**The contrast needs more precision.** With `--beta` the loss also compares the candidates of a row. Its gradient is a small difference of large ones, and rounding shows. From a trained adapter with six candidates, on three sets of rows:

| Layers, a copy of the prefix per candidate | gradient cosine | gradient error | |
| --- | --- | --- | --- |
| unfused bf16 | .9891 to .9933 | .121 to .148 | 1 of 3 pass |
| fused bf16 | .9919 to .9964 | .085 to .128 | 3 of 3 pass |
| fused, FP8 backward | .9703 to .9849 | .176 to .246 | 0 of 3 pass |

So a run with a contrast uses fused bf16 and copies the prefix. One update of four packs takes 7.79 s and peaks at 66.1 GiB. With one shared copy of the prefix, rows with a long prefix need about a third of the tokens. That fails the gate: with FP8 backward the cosine was .62 from fresh adapters, and unfused bf16 fails too (.937 from a weakly trained adapter, an observation without a receipt).

`--fp32-sums` is my attempt at that. It adds up the residual stream, the adapters' products and the head's inputs in fp32. On a tiny model on a CPU a prototype cut the noise of the scores from .027 to .015 nats and the gradient error from .015 to .011. That model does not show the shared prefix's miss, so the question is open until it runs on a GPU.

**What went wrong on the way.**

- The gate added noise to B in every case, so that fresh adapters have gradients to compare. From a trained adapter it measured other weights than the ones the run starts from, and one of three sets missed the limit by .0011. Noise now goes in only when all of B is zero.
- FP8 in the forward pass missed the gate. It is not in the code.
- Smaller MLP tiles, meant to stay in the cache, were slower: 4,684, 4,632 and 4,522 tok/s at 4,096, 2,048 and 1,024 rows against 4,935 without tiles.
- Computing the last layer for scored positions only is in the code, but its run had other rows and a lower clock (4,706 tok/s). It has no fair comparison yet.

**Tests.** `tests/test_author_writer.py` trains, stops, resumes, exports and reads a tiny model on the CPU, and two ranks give the weights of one within 2e-5. On synthetic authors with an easy style, all three layer variants name 100 of 100 held-out rows after 60 steps. That shows that the paths learn, not how well.

**Open.** Four cards against one card that accumulates the same packs, which has to pass before a long run. Four-card throughput and the cost of the all-reduce. The shared prefix with `--fp32-sums`. 200-step loss curves of unfused against FP8 backward. Longer packs and `torch.compile`. Stop and resume on a GPU with a contrast. Three runs per figure.

Receipt: `benchmarks/receipts/author_writer_pro6000.json`. Script: `benchmarks/bench_author_writer.py`.

## 2026-12-31 13:10 Jerusalem · Parquet needs pyarrow 26.0.1

pyarrow wheels before 26.0.1 carry the Brotli decoder of [CVE-2026-111497](https://github.com/advisories/GHSA-9v8h-qqgm-4m35), which writes out of bounds on a crafted stream. The [fixed wheel](https://arrow.apache.org/blog/2026/11/03/26.0.1-release) needs Python 3.11, so the lock gave 25.0.1 to Python 3.10, through `glimmer` and through the `datasets` package of `export`. The secret scan opens any Parquet file it is given, also inside an archive, and ran that decoder on a Brotli file.

`glimmer` and `export` now ask for pyarrow 26.0.1 on Python 3.11 and newer. On 3.10 they install neither pyarrow nor `datasets`. The secret scan, the Glimmer archive reader and the Hub text loader of `quant export` refuse an older pyarrow that is already installed. On 3.10 a Parquet file is therefore a `not_scanned` finding and the check fails, unless `--accept-findings` names the file.

The review found two ways around that, both older than this change. A Parquet file with a zip in its first cell, such as a `.docx`, was opened as the zip, and the rows passed unread. A file with an encrypted footer passed under any name that does not end in `.parquet`. The scan now looks for Parquet before zip and knows the magic of an encrypted footer. The new tests failed before the change. On the Apple M5 Pro the ten related test files passed 692 tests on Python 3.12.16 with pyarrow 26.0.1 and 661 on 3.10.22 without pyarrow. No GPU ran.

## 2026-12-31 05:13 Jerusalem · Counting the two sides of the Glimmer archive

I replayed all three training logs against the exact four input shards. Each arm's 128 batches accounted for 867,029 prompt tokens and 343,676 reply tokens. The new `compare --data` check follows the shuffle across partial batches and restarts. All three order digests match in the [M6 receipt](benchmarks/receipts/glimmer_dflash2_q24_m6.json). I added Glimmer to the delivery explorer as slice 20. The LoRA guard and automatic activation checkpointing occupy 18 and 19.

## 2026-12-31 05:07 Jerusalem · Identifying each update and turn

A log from a different arm passed the cursor check. The trainer now hashes the exact bytes it writes, and comparison verifies that digest. For the three original CUDA arms it verified the original manifest against both the metrics and training log. The serving check now catches copying even one follow-up into another run. It reports the paired wall change separately from the difference of the two medians. I reran both checks on the saved data. The counts in the [M6 receipt](benchmarks/receipts/glimmer_dflash2_q24_m6.json) stand.

## 2026-12-31 05:01 Jerusalem · Serving the trained Glimmer assistant

I kept the stock DFlash2 assistant. On an Instabox Apple M6 virtual Mac with 24 GiB, macOS 26.6.2 and MLX 0.33.0, I varied the order of stock and joint on the same ordered oMLX build based on `8cf635def`. The tests used the RTX PRO 6000 export below. The [48 turn pairs](benchmarks/receipts/glimmer_dflash2_q24_m6.json) covered four conversations repeated three times plus one pass carrying actual answers into follow-ups. Every pair matched the prompt, full answer, token counts and prefix hits. No pressure event or reclaim occurred.

The [DFlash paper](https://arxiv.org/abs/2602.06036) motivates drafting a block in one pass. The live cost also depends on how many rows the verifier uses. At 33K, joint saved nine cycles on Python (29.81 to 30.08 tok/s) and 12 on prose (15.83 to 15.90). The differences between unrounded wall medians were -1.10 and +0.24 seconds respectively. The medians of the paired wall changes were -1.10 and -0.96 seconds. Short Python needed seven more cycles. The new `serving` command checks the turn logs and separates cycle count, time per cycle and first-event wait. It reproduced the independent [timing comparison](docs/glimmer-dflash2.md#serving-result-on-the-24-gib-m6).

I checked the target's stop IDs against the assistant settings and the original run. Both used 200001 and 200008. All segment plans admitted at least 140,994 rows. The MLX capture used ordered candidates. The CPU recheck reproduced the original CUDA receipt including its failed full recomputation check. A fresh wheel reproduced the archive audit and the comparison of all three arms.

## 2026-12-31 00:41 Jerusalem · Glimmer Q24 DFlash2 adaptation

I measured the G128 assistant against three adaptations on the same frozen group-64 Q24 target. The [recipe](docs/glimmer-dflash2.md) links the block-diffusion, position-weighted supervision and overlap objectives. Glimmer needs a bidirectional draft block, five residual taps, absolute positions and a 1,024-row draft window. The causal Qwen4 path stays separate.

One Instabox NVIDIA RTX PRO 6000 Blackwell Server Edition ran PyTorch 2.15.0+cu132 and CUDA 13.2. The joint run peaked at 74,130,775,552 allocated bytes. The first resume test changed 29,114 BF16 values. Deterministic algorithms and a cuBLAS workspace of `:4096:8` reproduced the uninterrupted two-step export byte for byte. The MLX and CUDA language tensors had the same digest. Selector-only choices and trees matched at all 22 positions. Full BF16 recomputation matched 20 of 22 choices, so discrete parity failed. A refreshed greedy trajectory supplies its own labels. The replay reports separate batched argmax disagreement.

I reserved 16 conversation groups and regenerated up to 64 greedy tokens on each of 53 turns. The 3,346 observations include two stops and 51 window boundaries. I trained on sampled histories, pooled by reached position, clipped once per update and graded reloaded exports. Stock, projection, selector and joint accepted 3.6180, 3.6144, 3.6162 and 3.6233 proposals at width 8. Width 16 gave 5.1975, 5.1869, 5.1886 and 5.1975. Each arm saw 1,210,705 sequence positions over 128 updates. The joint arm qualified for a serving diagnostic only. The [CUDA receipt](benchmarks/receipts/glimmer_dflash2_q24_cuda.json) includes paired intervals, clipping counts, export digests and first misses at positions 2 through 5.

## 2026-12-30 21:15 Jerusalem · What the review of the audit branch changed

Two fresh reviews read the whole branch and ran it beside fe53c33: one the training side, one the data, fleet and quantization side. They found nothing wrong with automatic checkpointing or the queued EMA copy, and 22 other things. 19 are fixed in the code, each with a test that failed before. Three were wrong or missing statements, and the entries below are corrected.

The ones that matter most:

- **Leak audit.** The branch refused ordinary splits whose rows share a tool result, retrieved documents or a constant column. It also refused every split of a task set with one instruction, as fe53c33 does. An instruction passes now when more than half of the eval questions share it, and `--audit-field` covers the other cases. In 1,500 random splits a full copy of an eval row never passed.
- **`myron data restore`** deleted files that were added to a sealed stub, as on fe53c33. It stops now and names them.
- **`myron train`** failed at the first step on DeepSeek-V4 and GLM DSA, as on fe53c33. The default targets put LoRA on layers that cannot carry it.
- **MLX.** The runner put the whole model back into training mode after an evaluation, so a frozen encoder trained its BatchNorm statistics.
- **Harvest.** The first run on an older cache asked the teacher for every rejected item again.
- **Fleet.** A stage without eval slices, and a DoRA chain with a WiSE-FT grid, stopped with an error after all of their training.
- **Signature loader.** It refused GPT-OSS and Nemotron-H.

The secret scan is faster as well. Nearly all of its time went into one `scrump` on one core. Up to eight run side by side now. On a Mac with 18 cores, 960 MiB of JSONL take 6.9 s instead of 51.8 on fe53c33 (7.5x, best of three runs).

Tests: 3,625 pass on an RTX PRO 6000. On a Mac 3,513 pass and one fails, as on main: `test_vision_qual_requires_both_colors_and_label` needs the `openai` package. With MLX installed, 265 tests of the MLX code pass.

Numbers: `benchmarks/receipts/secret_scan_mac.json`. Script: `experiments/secret_scan_1230/bench_scan.py`.

---

## 2026-12-30 18:55 Jerusalem · `myron train` picks activation checkpointing by itself

`myron train` checkpointed every decoder layer, also on a nearly empty card. It now tries the widest micro-batch before the first step and checkpoints only the layers whose activations do not fit in free memory. This is the next step named in the entry on partial activation checkpointing.

Default flags on one RTX PRO 6000 (96 GB), r16 adapters, best of three runs, supervised tok/s:

| Run | fe53c33 | now | | layers checkpointed | memory held |
| --- | --- | --- | --- | --- | --- |
| Qwen3-1.7B | 15,089 | 22,068 | 1.46x | 28 → 0 of 28 | 6.0 → 19.8 GiB |
| Qwen3-8B | 4,375 | 6,290 | 1.44x | 36 → 0 of 36 | 22.7 → 56.0 GiB |
| Qwen3-8B, `--batch-size 8 --grad-accum 1` | 4,393 | 5,862 | 1.33x | 36 → 6 of 36 | 27.2 → 83.5 GiB |

When another process leaves only 14 GiB, the 1.7B run checkpoints 15 of its 28 layers and reaches 18,105 tok/s, against 15,558 with all of them. The final losses agree to 0.002.

Three changes make the difference:

- **The choice.** `--grad-ckpt-fraction auto` is the new default. It runs the widest micro-batch for real, first with no layer checkpointed and then by bisection. Only memory that is free at that moment counts, so a teacher server on the same card keeps what it holds. A tenth of the free memory is left alone: with 14 GiB free and nothing left alone, a run ran out of memory. If a step still does, the runner checkpoints every layer from there on and repeats the step. Other recipes can do the same with an `on_out_of_memory()` hook.
- **The EMA.** Averaging the adapter on the CPU took 13 ms of every step while the GPU waited. The weights now leave the GPU in one queued copy and are averaged during the next step. An update takes 1.3 ms and the averages are the same to the last bit. This part alone gives 5.9% without checkpointing and 3.7% with it.
- **The allocator.** Micro-batches differ in width, and PyTorch kept separate blocks for them: 94 GiB for the 8B run that needs 56. `myron train` now sets `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, unless that variable or `PYTORCH_ALLOC_CONF` is set already. Code that calls `train_causal_lm` has to set it itself, before the first CUDA allocation.

What changes for a user: runs take more GPU memory than before. `--grad-ckpt-fraction 1` brings back the lowest use.

On a GB10 the CPU shares the memory, and the kernel kills processes when it runs out. There the rule counts what Linux can free and leaves a fifth of the memory (24.3 GiB) to the host. Qwen3-1.7B on one DGX Spark:

| Run | fe53c33 | now | | layers checkpointed | least memory left to the host |
| --- | --- | --- | --- | --- | --- |
| default flags | 2,607 | 3,631 | 1.39x | 28 → 0 of 28 | 94.0 GiB |
| `--batch-size 24 --grad-accum 1` | 2,607 | 3,280 | 1.26x | 28 → 6 of 28 | 31.4 GiB |
| another program leaves 38 GiB | | 2,960 | | 18 of 28 | 25.5 GiB |
| another program leaves 28 GiB | | 2,695 | | 28 of 28 | 20.1 GiB |

In the last row the run does not fit beside the reserve even with every layer checkpointed. It takes the least it can and goes on. The kernel killed nothing. `torch.cuda.mem_get_info` is no guide there: after 60 GiB of files were read it reported 51.8 GiB free, and Linux could free 115.9.

Also measured on the PRO 6000:

- `myron train-style --last-layers 8` with the full Qwen3.8 W8 pack: 470 ms instead of 1,217 ms per step at 2,048 tokens (2.6x), 271 instead of 673 at 1,024 and 162 instead of 401 at 512. The losses agree to 0.002.
- The training loop of Campaign C on its own: 21,645 tok/s with no layer checkpointed, 14,645 on fe53c33 with all of them. TRL 1.20.0 gains from the same switch, from 7,478 to 9,994. The campaign scripts still checkpoint every layer on both sides.
- The silence benchmark of slice 6 now trains for 150 steps. After 40 steps the model output nothing, on speech either: 0% hallucination, but a score of 0.5. After 150 it transcribes the speech rows and stays silent on noise. It scores 1.0 on three seeds.

Fixed as well: `myron coserve verify` compares its unpacked integers with compressed-tensors again. The package moved that function in 0.15.0. The check was skipped from then on, and `verify` still said `exact`.

Tests: the entry above has the counts. On the Spark the 71 tests of the new memory and EMA code pass. Not run on any machine: 18 tests that need a Qwen4 module that mlx-lm 0.32.2 does not have, one that needs a Qwen4 checkpoint, and those for exllamav3 and for the A100.

Numbers: `benchmarks/receipts/auto_checkpointing_pro6000.json` and `auto_checkpointing_gb10.json`. Script: `experiments/auto_checkpointing_1230/bench_train.py`.

---

## 2026-12-30 08:45 Jerusalem · Correctness audit of the quantization, contract, command and tool code

The audit of 26 December covered the training math. This one read the quantization toolkit, the data contracts, the commands, the adapters, the MLX runner, the drafters and the tools at fe53c33, file by file, and then looked across files for precision, reruns, atomic writes, concurrency and receipts. 200 findings were checked a second time: 197 hold, 191 of them shown by a script that runs the real code, and 3 do not. Many describe one defect from different sides. They come to about 165.

This entry covers 108 of the 197. Each code fix has a test that fails on fe53c33, nearly all of them in `tests/audit_1229/` (1,186 cases, controls included). Some need CUDA, Triton, MLX or pyarrow. The first test machine had none of them and skipped those cases. They have since passed on an RTX PRO 6000 and with MLX installed.

| Area | Main defects on fe53c33 |
| --- | --- |
| Data governance | a finished Top-K run marked permanent shards as disposable, and `data clean --apply` then deleted them; a purge took every file below the marker; a failed remote listing was read as an empty remote; an interrupted `seal --purge-local` left an asset that could not be verified or restored |
| Secret scan | files above 64 MiB, `.env`, logs, scripts, `.bz2` and `.xz` were reported clean without being read; RSA, EC, DSA and OpenSSH keys passed on hosts without scrump |
| Leak audit | a row whose text it could not read counted as audited; a passage shared by 20% of the eval rows was allowed at any length |
| Quant export | the gate reused scores, importance matrix and held-out text that an earlier run left in `--out/.work`; exports from a Hub id lost `chat_template.jinja`; a failed rerun replaced the receipt of a finished export |
| Commands | `myron train` into a used `--out-dir` continued the old run under new data or settings; `--seed` did not seed the LoRA init; with EMA on, a held gate exported weights that were not the scored ones; harvest reused rejections made under other settings |
| Runners | an MLX resume forgot the gate and overwrote `best/`; an MLX checkpoint was three separate writes; WiSE-FT and SWA averaged LoRA factors instead of the update they stand for |
| Adapters | the stream loader replaced the embeddings of BERT-type trunks with random ones; expert LoRA was saved without its scaling; a save first deleted the whole target directory |
| Drafters and co-serve | routed MTP trained its full-rank weights in BF16, where most AdamW steps round away; the co-serve bench divided by the trainer's lifetime; DFlash2 regen overwrote finished shards; held-out tau multiplied pooled means |
| EXL3 and 1214 | calibration caches were reused for other inputs; ChatML control tokens were encoded as plain text; a plan that does not fit was written with exit 0 |
| Affine and sauce | weight groups beyond the FP16 range were stored as zeros; a model-wide cast rounded packed grids; wavefront offsets were int32; a measured table without a low-rate diagonal was mixed with defaults on another scale |

What changes for a user:

- `myron train` refuses a used `--out-dir` when inputs or settings differ. It also refuses run directories whose checkpoint is older than this change, since they have no `run_identity.json`. Old MLX checkpoints cannot be resumed either: start a new run from `ckpt/weights.safetensors`.
- The same `--seed` gives another initial adapter than before. With EMA on, `best_raw/` and the export hold the averaged weights that were scored.
- `data mark`, `verify` and `seal` read every byte, so they take longer. The scan runs up to eight `scrump` side by side to make up for it. Parquet files need `pyarrow` and zstd files the `zstd` command; without them the check fails. Assets with files above 64 MiB that were marked or sealed before today were never scanned and need a new scan.
- When you have checked a file yourself, `myron data mark --accept-findings GLOB` records what the secret scan reports in it and goes on. `verify` and `seal` accept those bytes only.
- Held-out data and corpora have to be of kind `evals`. One that was marked as `datasets` or `corpora` needs a new mark before it can be sealed. Held-out receipts, checkpoints and harnesses keep their kind.
- `myron data mark --thinking-policy required` and `forbidden` refuse an asset without rows, and one with row files they cannot read.
- Only temporary assets are ever consumed or purged. `myron capture-topk` marks its shards as temporary, and `myron data mark DIR --id ID --kind datasets` without `--ephemeral-distill` keeps them. With `--max-age-hours` the `batch_NNNN` files of a capture that was cut short go as well. Shards used before today need that option.
- `seal_asset(overwrite_remote=True)` also deletes the remote files that the asset no longer has.
- `myron audit-leak` and the preflight fail on rows whose question they cannot read, and name the columns. Tool calls and their results are never evidence of a leak. A system prompt and an unknown column count only inside the questions and answers of the training rows. An instruction that more than half of the eval questions share is no evidence either. For a set with several instructions, `--audit-field input` compares that column and leaves the instruction out.
- `myron harvest` checks every cached answer again with the current verifier. It asks again for a rejection whose settings have changed.
- A fleet stage without eval slices, or with `eval_every` 0, is refused before it trains.
- The signature loader keeps experts that it cannot store in 4-bit or adapt dense and frozen, as before, and now warns. A second classifier on a trunk that already carries LoRA is refused.
- `myron quant export` redoes the BF16 passes and the importance matrix in every run, skips finished compressed-tensors formats, and reports `UNGATED` for an export without a gate. A `FAIL` still exits 0.
- Routed MTP training needs more memory: by estimate 1.3 GiB more per step at hidden size 2,560 with four horizons.
- `myron train-style --last-layers N` now back-propagates the top N blocks only. With `--last-layers 8` on a 64-block model of the Qwen3.8 layout, small and with random weights, a step takes 1.07 s instead of 2.07 s on the CPU and 0.10 s instead of 0.34 s on MPS. The losses are the same. The full model on CUDA is in the entry above: up to 2.6x.
- The expert allocator can give another plan. Of 400 random models, 332 have a plan before and after, and 74 of those plans differ. The estimated distortion is lower for 72, by up to 16%, and higher for 2, by up to 0.03%.
- `probe_exl3_layer_2d_eps` fits and tests on different rows. The built-in table was measured the old way.
- `myron coserve parity` reads rank, alpha and targets from the adapter. The flags for them are gone.
- DFlash2 tau, co-serve TTFT, co-serve training rates and sauce ablation percentages cannot be compared with earlier logs. Kendall's tau now counts ties as pairs, so ties lower it.

Still open: 58 confirmed findings of lower severity in the harvester, the speech and signature recipes, the 4090 proof, the importers and the tools; 18 in the Flash v2 files, which are being changed on another branch; 9 about published figures, which stay as they are; and 4 others: `docs/quant` links to the old drinkme layout, receipt checksum lists that name `__pycache__` files, the `asr_transducer_loss` sample on the web page, and the INT8 and INT4 drafter packers, which round their scales to FP16 after choosing the codes. The training recipes, Tether, GRPO, the loss kernels, the harvester, the campaign drivers and part of the bench scripts had no full second reading.

---

## 2026-12-27 08:10 Jerusalem · LoRA subspace guard: review after the merge

The result holds. The guard option was merged after an automated pass only, so it was reviewed again, with a repeat of the study on another GPU.

One weakness in the study: its calibration text follows the 64 scored WikiText chunks, and its first 73% continues the last scored article. That article holds 25 of the 64 chunks. The two parts share the topic and one 8-word span, a ship measurement. The repeat calibrates on WikiText-2 train instead (two of the three seeds, one L4, same data, steps and loop):

| Mean of seeds 0 and 1 | plain LoRA | guard, calibrated on the train split |
| --- | --- | --- |
| rise, 64 scored WikiText chunks | 0.0189 | 0.0006 |
| rise, 256 later test chunks | 0.0162 | 0.0009 |
| rise, 256 validation chunks | 0.0177 | 0.0011 |
| rise, 64 C4 chunks | 0.0096 | 0.0013 |
| held-out tulu loss (base 2.4497) | 1.2981 | 1.3012 |

So the reduction does not depend on the shared article. One seed with the study's own calibration rose 0.0006 on the scored chunks, against 0.0010 for the same seed with the train split. That is too few runs to say whether the article helped a little. Two limits stay. 123 of the 500 held-out tulu rows share over half of their 8-word spans with training rows, so the held-out loss is partly a template score. The down_proj inputs of layers 2 and 27 put over 90% of their energy in one direction, so the guard protects one of 6,144 directions there.

The projection holds. |dW P| / |dW| is at most 3.1e-7 on the L4: `myron train` with a resume on the full model, and short runs of its first 6 layers with fused and foreach AdamW, activation checkpointing and a 4-bit base. On CPU a toy model stays below 1e-5 with SGD, Muon, gradient accumulation, DPO, EMA, WiSE-FT and two gloo ranks. The forward pass casts A to bf16, which leaves about 1e-3. Without the option, toy SFT and DPO runs write the same checkpoint, adapter and log as before the feature.

Fixed, each with a test that failed first:

- `--subspace-energy` without `--subspace-text` did nothing. It is an error now.
- A gzip, UTF-16 or Latin-1 file was read with its bad bytes dropped, and the guard was built on what was left. A `.json` or `.jsonl` file was read as raw lines. All are refused.
- The general text could be the run's own `--eval-jsonl`. A shared 12-word span, or a whole eval prompt of four words or more, is refused.
- A guard on a model that a recipe wraps, or an optimizer that steps other tensors, trained without the guard. The runner finds the first and refuses the second.
- Other trainable weights beside the LoRA are refused, because the guard does not cover them.
- Two layers were given one covariance when their first inputs were the same tensor. An input changed in place, or a layer used in two places, got the wrong one. The bases of the 6-layer Qwen3 did not change.
- An expert that got no token crashed the eigensolver. The error names it now.

`myron train` can reach the first three. The others need custom code or another model. Receipt: `review_1227` in `benchmarks/receipts/lora_subspace_guard_gb10.json`. Script: `experiments/lora_subspace_1226/repeat_1227.py`.

---

## 2026-12-27 00:10 Jerusalem · LoRA subspace guard: `--subspace-text`

A LoRA update that stays out of the input directions general text uses forgets less (Liu et al., arXiv 2612.02912). Before training, the base model reads 4,096 tokens of general text. For each layer input Myron keeps the top eigenvectors that hold 90% of its energy. LoRA A is projected off them at the start and after every optimizer step, so the update is zero on those directions.

Rules were fixed before the runs (`experiments/lora_subspace_1226/PREREG.md`). Qwen3-1.7B-Base, all-linear r16, 15,000 tulu-3 rows, three seeds an arm, one DGX Spark:

| Arm | WikiText loss rise | C4 loss rise | Held-out tulu loss (base 2.4490) |
| --- | --- | --- | --- |
| plain LoRA | 0.0176 | 0.0094 | 1.2975 |
| guard | 0.0013 | 0.0014 | 1.3007 |
| random directions, same count | 0.0172 | 0.0092 | 1.2982 |

The random arm shows that the directions matter, not the lost capacity. The task loss is 0.003 higher with the guard. MetaMath was tried first and forgot too little to measure (0.0065 on WikiText), so the study moved to tulu-3 as the rules say.

The option is off by default. Through `myron train` (275 steps, one seed) the C4 rise was 0.0007 with it and 0.0050 without, at final losses of 1.3505 and 1.3482. WikiText moved by +0.0003 with it and -0.0036 without. It takes 1.0 GiB more VRAM. DoRA is refused, because its magnitude changes the output on protected inputs too. A checkpoint resumes only under the same text and energy.

Limits: one small model, one dataset, no MoE run. Receipt: `benchmarks/receipts/lora_subspace_guard_gb10.json`.

---

## 2026-12-26 17:50 Jerusalem · Correctness audit against TRL, PEFT and reference math

Every training path was checked against a reference: TRL 1.20 (SFT, DPO, GRPO, GKD), PEFT 0.22, HF transformers 5.27, bitsandbytes NF4, and fp64 math. A finding counts only with a test that fails on d6431d5. Tests are in `tests/audit_1226/`. All tests ran on a DGX Spark (GB10, sm_121, CUDA 13, torch 2.15.0+cu132, Triton 3.9).

Confirmed and fixed (about 45 findings), by area:

| Area | Main defects on d6431d5 | Size where measured |
| --- | --- | --- |
| Loop | grad accumulation and DDP averaged per-micro-batch and per-rank token means; DDP zero-filled unused grads; MLX AdamW without bias correction; legacy resume restored RNG before the cursor seek; resume across world size or grad_accum unchecked | step-gradient cosine vs token-weighted 0.95 (median), 0.67 worst, on Qwen3-1.7B LoRA tulu batches |
| Data | multi-turn assistant spans ran into the next user turn on Qwen3-style templates; Tether multi-turn stream dropped later user headers; Tether effort rows dropped the reasoning; replay harvest truncated prompts on the right | 0.95% of supervised tokens wrong on tulu multi-turn rows, 5.65% with think blocks |
| Preference | `--mode dpo` used mean log-probs, beta 2.0 and an SFT anchor | TRL DPO 0.7689 vs 0.7043 on one batch |
| Eval gate | slice count was n_batches*16; score was the mean of per-batch means; NaN and missing slices passed; an unknown primary metric fell back silently | |
| RL | full fine-tune KL scored against the policy itself (always 0); DAPO overlong buffer capped at gen_len/2; logprobs ignored the sampling temperature; KL added after aggregation; DAPO normaliser per micro-batch; flat groups stayed in the normaliser; biased std; left padding unmasked; HF rollouts inherited the model's top_k | |
| Distill | ULD scored spans one row late; offline KD tempered only the student; online KD trained past EOS and ignored the softcap; shard rows shifted twice | ULD KL 3.93 on identical byte-level models |
| LoRA | WiSE-FT of DoRA did not return the base at alpha 0; PEFT rank/alpha patterns and modules_to_save dropped on load; DoRA dropout forward differed from PEFT | |
| Optimizer | weight decay on biases and norm weights in both runners (HF excludes them); betas fixed at (0.9, 0.95), now a RunConfig field with that default | |
| Tether | grad accumulation weighted by valid slots while the loss divides by survival-weight sums; trunk and selector clipped separately, codebooks by value; schedule sized at 124 steps when the loop ran 144 under --max-batch-tokens | 12.2% gradient error vs one big batch with the selector |
| Kernels | Triton row offsets in int32; out-of-vocab targets unchecked; shortlist KL zeroed at -inf teacher log-probs and lost the tail at tiny student mass | |
| Harvest, regen | `myron harvest` crashed on every call; verified CoT over 220 words rewritten by default; finish_reason ignored; thinking budget on by default; status lock deadlocked when every answer failed verification; dflash2 regen capped thinking at 4,096 tokens and training dropped long rows | 2 of 16 Qwen3-1.7B thinking traces pass 4,096 tokens |

The shared fix for loss normalisation: a recipe may define `loss_item_count(state, batch)`. The runner reads it for every micro-batch of a step before any backward, sums it across ranks, and scales micro-batch i by n_i * world_size / N. The SFT/preference, offline KD, online KD and GRPO recipes implement it. GRPO generates rollouts inside it and caches them on the batch.

Merged on `audit/usage-day-1226`. Each group's tests went from fail to pass. The dflash2 normaliser suspected in the first pass is correct (it divides by the rows that produced a loss). Behaviour changes a user will see: Tether v1/v2 slot-1 feedback refuses grad accumulation or more than one GPU (no exact split exists for two denominators on the same parameters); full fine-tune and Tether checkpoints from before the fixes refuse to resume; full fine-tune GRPO with beta > 0 holds a frozen reference copy (twice the weight memory, as in TRL); the clip setting of past Tether v3/v4 selector runs is not the one they ran with. A clean-context review of the merged diff found three regressions, all fixed: the eval CoT stub left supervised on Qwen3 with thinking on, one unalignable row aborting a dataset and hanging Tether ranks, and a JSD inf at K = V. The full suite passes on the merged branch, and so does the audit suite.

Limits of the loss-normalisation fix:
- Only the SFT/preference, offline KD, online KD and GRPO recipes define `loss_item_count`. These recipes still take the runner's fallback, which weighs every micro-batch of a step equally: `drafter_tether`, `healed_drafter`, `routed_likelihood`, `routed_mtp`, `asr_nbest`, `audio_mm`, `orthogonal_signature` and `qwen_style`. With grad_accum > 1 or DDP and ragged batches, their step is a mean of micro-batch means, not one big batch.
- The MLX runner reads no counts at all: it weighs micro-batches equally for every recipe.
- "Matches one big batch" is a correctness claim: the step's gradient equals the gradient of the stated objective over the pooled batch. It is not a measured gain. No run here measured whether pooled weighting improves a downstream metric, for example accepted tokens per cycle for Tether.
- A loss with several denominators on the same parameters needs one count per term. `loss_item_count` may return a mapping of term to count, and the recipe then returns each term's mean from `forward_and_loss_terms`. The runner normalises each term by its own global count (GRPO uses this for the policy and the SFT replay terms). When a count depends on the model's predictions (for example a prefix objective normalised by visited slots), it still needs a detached count pass whose masks the gradient pass reuses.

Second review round (PR 14), each fixed with a test that fails first:
- GRPO full fine-tune: the reference froze the policy when the builder returned the same model. It is now a frozen step-0 snapshot of every non-adapter trainable weight, swapped in by pointer for the reference pass (third round: the deep copy run through `functional_call` left the copy inside the policy when a module was reachable under two names, and scored a Parameter held by a closure live).
- Replay was dropped on steps whose groups were all flat.
- The distillation and RL eval slices averaged batch means, and an empty slice passed the gate. They are now token-weighted, and an empty slice breaches.
- DPO full fine-tune and online self-distillation used the policy as their own reference and stayed at ln 2. They now hold a frozen step-0 reference.
- The Tether token cache keyed on row ids. It now hashes the row content and the tokenizer.
- The Tether ids path rendered a generated `<think>` twice on Qwen3.
- Behaviour change: the SFT/preference recipe now refuses an optimizer step that mixes preference pairs and SFT tokens, because pairs and tokens have no common unit. The Gemma-3 and Inkling-2 campaign stage B streams now pad each kind to a multiple of grad_accum.
- Third round: a Tether turn cut by length after `</think>` got no supervision on its answer on Qwen3, which renders `</think>\n\n` first. Fixed; the token cache moves to v8.
- Third round: a head handed to a frozen reference (GRPO, DPO, self-distillation) as a detached view of a trainable weight, such as `emb.weight.detach()` with a tied embedding, was scored live. It now raises; hand over the parameter itself.
- Behaviour change: a GRPO run that starts from a loaded adapter and also trains weights outside the adapters now gets, as its KL reference, the adapter-off base plus the starting values of those other weights. Main scored the adapter-off model with the other weights live, and the deep copy in the second round scored the loaded starting point with its adapter on. DPO and self-distillation references behave the same way.

Known limits after PR 14:
- The mixed-step check in the SFT/preference recipe sees one rank's micro-batches, and the campaign stage B padding counts micro-batches per process, not per world. Under DDP a step can still mix kinds across ranks.
- The "step-0" frozen reference (DPO, self-distillation, GRPO) is the adapter-off base plus the snapshot of the other trainable weights. A run that starts from a loaded adapter gets the base without that adapter as its reference, not the loaded starting point.
- After an aborted step, a rollout cache entry left on a prompt batch can supply its replay batch to a later step, so that step trains on a replay batch other than the one the order would give.
- The Tether ids path strips the model's newlines after `</think>`, matching the Qwen3 family, which renders its own `\n\n`. A template that adds none would lose them. No template in use is affected.

Impact on past runs (read-only study):
- GA/DDP weighting touched the grad_accum > 1 and DDP arms of slices 8, 10 and 11, as a bias below step-to-step SGD noise.
- The 4,096 regen cap likely touched the Qwen4 agentic DFlash2 drafter. The share of cut rows cannot be told from the record.
- The other findings touched no recorded run: campaigns fed single-turn rows, Gemma-3, Inkling-2 and Qwen4-compat templates are prefix-consistent, harvests set explicit compaction caps, and no run used `dpo`.

transformers 5.27 loads Hub kernels (RMSNorm, SiLU-mul, rotary) by default. On GB10 they give 43% more throughput, and the parity against fp32 matches plain bf16 (LoRA grad rel-L2 2.97% vs 3.38%). Myron now kernelizes at wrap time, so an offline machine without the kernels fails at load with a clear message.

Throughput: LoRALinear now accumulates the adapter delta into the base output inside the GEMM (addmm epilogue, beta 1, in place; scaling folded into the [out, r] matrix). Before, the scale and add over full [tokens, out] tensors took about 22% of CUDA time at the production shape. Qwen3-1.7B, r16 all-linear, bs4 x GA2, 2048 tokens, checkpointing, alone on the GB10: up to 3,407 padded tok/s fused vs 2,976 unfused (+14.5%; means +11.3%), same 5.17 GiB peak. Main d6431d5 measured 2,976 in the same session, so the correctness fixes cost nothing. Receipt: `benchmarks/receipts/fused_lora_epilogue_gb10.json`.

Partial activation checkpointing: `--grad-ckpt-fraction f` keeps checkpointing on round(f * L) evenly spread decoder layers (transformers 5.27 checks the flag per layer). Same shape, fused LoRA, alone on the GB10, ABBA: f = 1 gives up to 3,555 tok/s at 5.17 GiB, 0.5 gives 4,051 (+14.0%) at 13.2 GiB, 0.25 gives 4,318 (+21.5%) at 17.5 GiB, 0 gives 4,703 (+32.3%) at 21.8 GiB. Each uncheckpointed layer costs 0.59 GiB at 8,192 tokens per micro-batch. Gradients are identical (CPU test). The default stays 1.0: picking the fraction from a memory probe at startup is the next step, and it has to account for co-located vLLM teachers. Receipt: `benchmarks/receipts/grad_ckpt_fraction_gb10.json`.

Not measured here: multi-GPU DDP on x86 CUDA cards for the token-weighted runner (tested with gloo on CPU and on one GB10), and bitsandbytes NF4 on x86.

## 2026-12-18 03:40 Jerusalem · Slice 14 · co-serve on one RTX 5090

vLLM 0.35 served Qwen3-8B (Myron's own W4A16 GPTQ export) with a live LoRA while `myron coserve train` ran QLoRA beside it on the same card. The trainer imports the served compressed-tensors file into Myron's group-affine codes; on all 252 matrices the decoded weights equal the textbook dequantization bit for bit, so the adapter trains on the exact base the server runs. Parity on 4,096 held-out positions: trainer vs server differs by 0.024 mean |Δ log-prob| with the adapter on (0.026 off), while the adapter itself moves log-probs by 0.45.

Closed-loop `vllm bench serve` load, per-session decode tok/s:

| Load | Serve only | Greedy trainer | Idle-only trainer |
| --- | ---: | ---: | ---: |
| 1K/256, 1 session | 176 | 82 (trains 1,525 tok/s) | 140 (trains 866) |
| 1K/256, 4 sessions | 165 | 75 (1,575) | 165 (733) |
| 8K/256, 2 sessions | 120 | 55 (1,578) | 120 (802) |

Training alone: 2,957 tok/s at 7.3 GiB peak. The `polite` governor never found a queued request under closed-loop load and matched `greedy`. LoRA costs vLLM 21% on its own (224 tok/s per session without `--enable-lora`). In the swap phase eight gated pushes were accepted, each answered by vLLM in about 30 ms (75 ms the first time), and held-out loss fell from 1.536 to 1.304.

UltraChat's `train_sft` and `test_sft` share templated text: 272 of the first 4,000 training rows had a 12-word shingle in the first 200 test rows. They were dropped before LeakageGuard passed.

## 2026-12-14 · Entry 001 — Clean-Sheet Genesis & SOTA Audit for Giant-Vocab Post-Training

### 1. Problem Statement: Why Existing Trainers Repeatedly Forced Custom Scripts
Audited five custom post-training codebases built over the last two months (`tether-qwen4`, `halo-nemotron` cached DDP drafter, `halo-private` `DeltaSidecar` / `Delta-Mamba-2`, `halo-hq/self_distill`, `mini-train` MLX `DFlash2`, and the dual-track Hebrew STT `Qwen3-ASR` + `Nemotron-3.5-RNNT` pipeline) against current open-source engines (`Axolotl`, `LLaMA-Factory`, `Unsloth`, `TRL`, `ms-swift`, `verl`, `DistillKit`, `EasyDistill`).

**Root structural defect across off-the-shelf frameworks:**
- Every major trainer couples its outer distributed loop (DDP/FSDP2, gradient accumulation, checkpointing, LR scheduling, eval callbacks) to an `AutoModelForCausalLM(input_ids)` assumption and promotes `best` checkpoints via a scalar `eval_loss` or mean reward.
- Whenever a workload consumes **page-cached hidden-state superbatch shards** (120B drafters), **non-causal anchored blocks** (`[token[a], MASK × (B-1)]`), **borrowed serving-quantized heads + CPU 3-gram PLE tables**, or **multi-lookahead streaming audio frames**, the inheritance hierarchy breaks and forces a standalone training loop.

**Architectural decision:**
- Build `myron` as a clean-sheet standalone engine around a 5-hook `TaskRecipe` composition seam (`build_state`, `build_data`, `parity_gate`, `forward_and_loss`, `evaluate_slice`) backed by pure-Python **Layer 0 Contracts** (`LeakageGuard`, `ShardFormat`, `ParityGate`, `ValDeltaGate`, `LibraryBridge`) and two native execution backends (`backends/torch_cuda` and `backends/mlx_metal`).

### 2. SOTA Research — Giant-Vocab (`V = 248,320`) Loss & Distillation Kernels
Reviewed current 2025–2026 large-vocabulary head optimizations:
1. **Apple Cut Cross-Entropy (CCE, Wijmans et al.)** and **LinkedIn Liger-Kernel (`LigerFusedLinearCrossEntropyLoss`)**:
   - Tile hidden states `[N, D]` in chunks so full `[N, V]` logits never hit global HBM, dropping classifier-head peak VRAM from `18–28 GiB` down to `< 1 GiB` on `248K–262K` vocabularies.
   - **Limitation:** Hard-label CE only (`1` gold index per token). Cannot supervise sparse Top-$K$ teacher distributions, compute residual tail-mass KL, or extract Top-16 speculative candidate shortlists + D-PACE survival weights in the same projection.
2. **Liger `LigerFusedLinearJSD` & `TRL GKDTrainer`**:
   - Compute chunked dual projections (`student_h @ W_s^T` and `teacher_h @ W_t^T`) online in fp32.
   - **Limitations:** Requires holding **both** teacher and student live in VRAM (impossible on 1–2 GPUs when distilling 100B+ teachers), runs **two** full-vocab forward projections per chunk, and suffers bf16 subnormal underflow on `248K` tails unless carefully stabilized in fp32 log-space.
3. **Arcee `DistillKit` Offline Logit Compression**:
   - Solves the `~497 GB / 1M tokens` raw fp16 logit storage explosion via quantized Top-$K$ offline caches, but relies on HF `Trainer` CausalLM plumbing without fused shortlist/D-PACE or analytical single-GEMM `grad_h`.

**`myron` Kernel Design (Slice 1 + Slice 2 Target to Measure on `instabox`):**
- **`ShardFormat` Offline Top-$K$ Bit-Packing:** Stores `uint24` vocab IDs (3 bytes, supporting `V` up to `16.7M`) + `int8` error-diffused quantized logprob deltas relative to `top1` + `fp16` `(top1_logp, tail_logmass)`. For `K = 128` at `V = 248,320`: `128 × 4 + 4 = 516 bytes/token` (`0.504 KB/tok` vs `496.64 KB/tok` dense fp16 = **`985.4×` compression**).
- **`FusedChunkedCE` & `FusedShortlistTopKKL` (`torch.autograd.Function`):**
  - Projects `[chunk, D] @ W^T` once (`chunk = 2,048`), upcasts the tile to fp32 only inside the `2,048 × V` scratch window (`~1.90 GiB` peak vs `30.31 GiB` unchunked 2-model KL at `N = 8,192`), computes exact online `logsumexp`, blends hard CE + sparse Top-$K$ Forward/Reverse KL with exact residual tail-mass conservation (zero subnormal NaNs), optionally extracts Top-16 candidates + D-PACE survival weights, writes analytical `dL/dz` in-place, and computes `grad_h = dL/dz @ W` (+ optional `grad_W = dL/dz^T @ h` when `lm_head` is unfrozen) with **zero PyTorch autograd graph over `[N, V]`**.

### 3. Next Action (Slice 1 & Slice 2 Delivery + Measurement)
- Implement Slice 1 (`contracts/`, `protocol.py`, `torch_cuda` & `mlx_metal` runners, `LengthMatchedGroupSampler`) and Slice 2 core (`chunked_head.py`, `shortlist_kl.py`, `lora.py`, `sidecars.py`, `ema_swa.py`, `wise_ft.py`, `sft_pref.py`).
- Provision an `instabox` GPU (`--meta project=myron`), run the full test & CUDA benchmark suite (`V = 248,320`, `N ∈ {2048, 4096, 8192, 16384}`), pull `benchmarks/receipts/slice1_2_cuda.json`, delete the sandbox immediately, and publish the empirical measurements into `JOURNAL.md`, `PLAN.md`, and `web/`.

---

## 2026-12-14 · Entry 002 — Slices 1 & 2 Measured on `instabox` RTX PRO 6000 Blackwell (`CUDA 13.2`)

### 1. Pre-GPU Bugs Caught by Local Deterministic Tests (`tests/test_slice1_2.py`)
Before provisioning cloud GPU compute, two subtle correctness traps surfaced in local CPU tests (`0.78s`):
1. **`torch.is_grad_enabled()` inside `torch.autograd.Function.forward`:** PyTorch forces `is_grad_enabled() == False` inside custom `Function.forward`. Checking `is_grad_enabled()` skipped analytical `grad_h` accumulation during training. Switched both `chunked_head.py` and `shortlist_kl.py` to inspect `ctx.needs_input_grad`, which properly suppresses `grad_h` under `with torch.no_grad():` while computing single-pass analytical gradients during training.
2. **Preempted slot LR schedule drift (`stop_at_step` vs `total_steps`):** Stopping a run early by setting `total_steps = 4` instead of `8` shortened the cosine decay denominator and produced a `3.53e-4` loss drift upon resume. Added `RunConfig.stop_at_step` so time-boxed or step-boxed preemption preserves the full planned cosine horizon; kill-and-resume loss drift dropped to **`0.0`**.

### 2. Hardware Environment & Sandbox Lifecycle
- **Sandbox:** `kiln-bench-s12` (`instabox create --gpu pro6000 --meta project=myron --delete-after 1h`)
- **Hardware:** `1× NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GiB` VRAM, Compute Capability `12.0`, 44 vCPUs, 144 GiB RAM)
- **Software:** `torch 2.15.0+cu132`, `CUDA 13.2`, `triton 3.9.0`, Python `3.12.15`
- **Receipt:** `benchmarks/receipts/slice1_2_cuda.json` (`SHA-256: b6e2036a9e6cc4aa6234b79a5cf350ab724199333857b4ec94754c3dcf8c00fa`)
- **Hygiene:** Receipt pulled and `kiln-bench-s12` deleted immediately (`0` active `myron` sandboxes, `$0/hr` idle spend).

### 3. Empirical Measurements (`V = 248,320`, `D = 2,048`, `K = 128`, `chunk_size = 2,048`)

| Active Tokens `N` | Unchunked CE (`GiB` / `tok/s`) | Unchunked 2-Model KL (`GiB` / `tok/s`) | `myron` Chunked CE (`GiB` / `tok/s`) | `myron` 1-GEMM Shortlist+Top128-KL (`GiB` / `tok/s`) | KL VRAM Reduction & Speedup |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`2,048`** | `7.58 GiB` · `76,690` | `13.26 GiB` · `32,690` | `3.80 GiB` · `65,664` | `3.80 GiB` · `41,104` | **`3.49×` lower VRAM · `1.26×` faster** |
| **`4,096`** | `15.16 GiB` · `71,990` | `26.52 GiB` · `31,824` | `5.70 GiB` · `66,468` | `6.65 GiB` · `41,153` | **`3.99×` lower VRAM · `1.29×` faster** |
| **`8,192`** | `30.31 GiB` · `76,563` | `53.05 GiB` · `32,890` | `5.71 GiB` · `66,881` | `6.67 GiB` · `41,638` | **`7.95×` lower VRAM · `1.27×` faster** |
| **`16,384`** | `60.63 GiB` · `76,158` | **`OOM (> 94.97 GiB)`** | **`5.75 GiB`** · `67,248` | **`6.70 GiB`** · **`41,827`** | **Eliminates 95 GiB OOM (`>15×` lower)** |

**Additional Verified Gate Metrics on Blackwell CUDA:**
- **`248,320`-Vocab FP32 Analytical Gradient Parity:** `loss_abs_err = 0.0`, `grad_max_abs_err = 3.42e-10`, `cosine_similarity = 1.000000`.
- **4-Rank Skewed-Length (`512..16,384`) Straggler Bubble (`2,048` seqs, `bs=4/rank`):** Naive random batching wasted **`66.93%`** of step capacity in NCCL straggler/padding bubbles; `LengthMatchedGroupSampler` reduced bubble waste to **`2.52%` (`26.61×` reduction)**.
- **Bit-Packed Top-128 Teacher Shard (`V = 248,320`):** **`516.0 B/tok`** vs `496,640 B/tok` dense fp16 = **`962.48×` compression** (`MAE = 0.02348` nats).
- **CUDA Mid-Run Kill/Resume (`DoRA` + `DeltaSidecar` + `CpuEmaTracker`):** Step-10 uninterrupted loss `8.37617445` vs step-5 killed-and-resumed loss `8.37617445` (**`abs_diff = 0.0` bit-exact**).

### 4. Engineering Follow-Up Note (Python Loop Tensor Lifetime)
Peak head delta stabilized at a flat `5.75 GiB` (`chunked_ce`) and `6.70 GiB` (`fused_shortlist_kl`) independent of `N` from `4K` to `16K`, ~3× the raw `1.90 GiB` `[2048, 248320]` fp32 tile because Python keeps the previous loop iteration's `z` / `grad_z` / `gz_cast` references alive until reassigned in the next iteration. Reusing a preallocated `[chunk_size, V]` scratch buffer (or explicitly freeing temporaries at the end of each tile iteration) in Slice 3 will drop the flat ceiling below `~2.8 GiB` for 16–24 GB consumer GPUs (`rtx4090`).

---

## 2026-12-14 · Entry 003 — Slice 3 Measured: Preallocated `2.44 GiB` 248K-Vocab Tiles & 4-Regime Distillation (`ULD` Subset-Mass Fix)

### 1. Mathematical Bug Caught in Literature-Style Cross-Tokenizer Hybrid ULD
While unit-testing `hybrid_cross_tokenizer_uld_loss` (`myron/backends/torch_cuda/kernels/uld_loss.py`) across mismatched vocabularies (`V_teacher = 180`, `V_student = 120`, 40 shared surface pieces), naive partial-support KL $\sum_{k \in M} p_k (\log p_k - \log q_{\pi(k)})$ drove `matched_kl_loss` to `0.0` while *increasing* the Optimal-Transport sorted-$L_1$ error (`0.648 → 1.015`).

**Root cause (Subset Mass Collapse):**
- Gibbs' inequality ($\operatorname{KL}(P \| Q) \ge 0$) only holds over a full probability simplex summing to `1.0`. Over a proper matched subset $M$ with teacher mass $m_T = \sum_{k \in M} p_k < 1$, the student can push its matched subset mass $m_S = \sum_{k \in M} q_{\pi(k)} \to 1.0 > m_T$, making $p_k(\log p_k - \log q_{\pi(k)})$ negative and starving all unmatched subwords.
- **Fix:** Added exact unmatched-complement mass conservation $(1 - m_T)\log\frac{1 - m_T}{1 - m_S}$ so $(p_{k \in M}, 1 - m_T) \| (q_{\pi(k) \in M}, 1 - m_S)$ forms a proper 2-partition simplex divergence. Both `matched_kl_loss` and `ot_l1_loss` then decreased monotonically together (`14/14` tests passing in `0.84s`).

### 2. Hardware Environment & Sandbox Lifecycle
- **GPU Cascade:** Checked `rtx4090` (`no_capacity`) $\rightarrow$ `rtx5090` (`1 queued`) $\rightarrow$ provisioned `myron-bench-s3` on `pro6000` (`NVIDIA RTX PRO 6000 Blackwell`, `94.97 GiB`, `CUDA 13.2`, `torch 2.15.0+cu132`) in 6s, and enforced a hard `24.0 GiB` per-process allocator cap (`torch.cuda.set_per_process_memory_fraction`) to certify 24 GB consumer-GPU viability alongside apples-to-apples Blackwell timings.
- **Receipt:** `benchmarks/receipts/slice3_cuda.json` (`SHA-256: d9427cf015ea641a7a666ad851474a49c5e1e8899dfc77fdaa83d6d5f0b26e8a`).
- **Hygiene:** Receipt pulled and `myron-bench-s3` deleted immediately (`$0/hr` idle spend).

### 3. Empirical Results (`V = 248,320`, `N = 16,384` Active Tokens, `D = 2,048`)

| Kernel Configuration (`N = 16,384`, `V = 248,320`) | Peak Head VRAM Delta | Median Step Time | Throughput (`tok/s`) | Hard `24.0 GiB` Cap |
| :--- | :--- | :--- | :--- | :--- |
| **Unchunked 2-Model KL** *(Slice 2 baseline)* | **`OOM (> 94.97 GiB)`** | — | — | Fails (`>95 GiB`) |
| **`myron` Slice 2 Dynamic-Alloc `shortlist_kl` (`C=2048`)** | `6.70 GiB` | `391.71 ms` | `41,827` | Passes |
| **`myron` Slice 3 Preallocated `shortlist_kl` (`C=2048`)** | **`4.81 GiB` (`-28.3%`)** | **`331.11 ms`** | **`49,483` (`+18.3%`)** | **Passes** |
| **`myron` Slice 3 Preallocated `shortlist_kl` (`C=1024`)** | **`2.44 GiB` (`2.75×` lower)** | **`348.86 ms`** | **`46,964` (`+12.3%`)** | **Passes (`2.44 GiB`)** |
| **`myron` Slice 3 Preallocated `chunked_ce` (`C=1024`)** | **`2.43 GiB` (`24.9×` vs unchunked CE)** | `265.06 ms` | `61,812` | **Passes (`2.43 GiB`)** |

**Cross-Tokenizer Hybrid ULD & Mid-CoT Surgical Nudge Measurements:**
- **`151,936` (Qwen) $\rightarrow$ `128,256` (Llama/Nemotron) Hybrid ULD (`D = 2,048`, `3,073` synchronized byte spans over `3,510` tokens):** **`3.47 GiB`** peak VRAM delta, **`97.89 ms` (`35,858 tok/s`)**, compatible with offline bit-packed Top-128 shards (`0 GiB` teacher VRAM).
- **Mid-CoT Surgical Nudge Harvester (`distill_nudge.py`):** `20/20` (`100%`) deterministic verifier repairs completed via raw `/v1/completions` prefill splicing and encoded into paired assistant-masked `SftBatch` + `SMPO` `PreferenceBatch` tensors.
- **Diagnostic Breakdown Note (Synthetic Un-Pretrained Teacher Entropy):** In `bench_offline_topk_kd_vs_sft`, an un-pretrained randomly initialized 3-layer `4,096`-vocab Transformer teacher outputs near-uniform white-noise distributions (`KL = 0.2521` nats from initialization), leaving negligible dark-knowledge structure above sampling noise (`0.2530` KD vs `0.2533` SFT in 80 steps), whereas peaked teachers (`scale >= 2.5` in `test_offline_topk_kd_beats_hard_sft_on_teacher_kl`) show clear KL separation. Real pretrained teacher-student pairs (`Qwen3` / `Nemotron`) should be used whenever benchmarking downstream quality deltas rather than random-weight teacher networks.

---

## 2026-12-14 · Entry 004 — Slice 4 Measured on `instabox` `2× A100-SXM4-40GB`: 248K-Vocab RL Logprobs, `19.7 ms` Delta Sync & `DAPO`/`GSPO`

### 1. SOTA Synthesis & Pre-GPU Causal-Context Catch
Implemented all four 2025–2026 RLVR modes in `myron/recipes/rl_grpo.py` (`grpo`, `dapo` asymmetric Clip-Higher `[0.80, 1.28]` + global active-token normalization + dynamic zero-std group filtering, `dr_grpo` unbiased constant-length denominator, and Qwen3 `gspo` sequence-likelihood geometric ratio) backed by `chunked_token_logprobs` and `AdapterDeltaSyncManager` (`InProcess`, `vLLM load_inplace=True`, `SGLang /update_weights_from_disk`).
- **Pre-GPU test catch:** An initial token-local test stub without causal prefix pooling jumped `7.2×` on prompt 0 (`44.8%`) while sharing continuation logits with prompt 1 (`8.3%`); adding causal prefix conditioning gave clean multi-prompt conditional separation (`17/17` local tests passing in `0.93s`).

### 2. Hardware Environment & Multi-Tier Cascade
- **Cascade:** `h100` reported `kernel_unavailable` on `gpu@2026-12-10` and `--fail-fast` immediately provisioned `myron-bench-s4` on **`a100:2` (`2× NVIDIA A100-SXM4-40GB`, `39.49 GiB`/GPU, Compute Capability `8.0`, `CUDA 13.2`, `torch 2.15.0+cu132`)**.
- **Receipt:** `benchmarks/receipts/slice4_cuda.json` (`SHA-256: 78f15fe9d30a6d32a72aab1001b577557cca1bc204dab58908f147618216cddd`), sandbox deleted immediately (`$0/hr` idle).

### 3. Empirical Results on 40 GB A100 (`V = 248,320`, `D = 2,048`)
- **`248,320`-Vocab Per-Token RL Logprobs (`TRL`-style unchunked `F.log_softmax` vs `myron chunked_token_logprobs`):**
  - `N = 4,096`: `15.16 GiB` (unchunked) vs **`2.37 GiB` (`6.40×` lower VRAM)** @ `40,000 tok/s`.
  - `N = 8,192`: `30.31 GiB` (unchunked) vs **`2.37 GiB` (`12.80×` lower VRAM)** @ `39,647 tok/s`.
  - `N = 16,384`: Unchunked `TRL`-style **CRASHED WITH CUDA OOM (`> 39.49 GiB`)** on A100-40GB; `myron chunked_token_logprobs` ran in a flat **`2.37 GiB`** @ **`40,010 tok/s`**.
- **Live Adapter Delta Broadcast (`LoRA + DeltaSidecar`):**
  - Payload shrunk **`8.62×`** (`5.25 MiB` delta vs `45.25 MiB` compact trunk; `>1,000×` on 30B+ trunks).
  - In-memory GPU delta sync median: **`19.67 ms`**; atomic PEFT `.safetensors` disk stage + sync (`vLLM`/`SGLang` hot-reload path): **`38.40 ms`**; post-sync logprob parity error: **`0.0` nats**.
- **30-Step CUDA RLVR Policy Climb (`0 GiB` `disable_adapters()` Reference KL):** Both `DAPO` and `GSPO` climbed **`84.7×` (`0.0059 → 0.5000`)** in 30 steps at **`0.1358 GiB`** total training peak VRAM delta.

---

## 2026-12-14 · Entry 005 — Slice 5 Measured on Bare-Metal `24 GB RTX 4090`: Zero-KV Tether Drafters at `V = 248,320` & `oMLX` Exporter

### 1. SOTA Synthesis (`Tether` / `DFlash` vs `EAGLE-3` & `Medusa`)
- **KV-Bearing Drafter Bottleneck:** Autoregressive feature drafters (`EAGLE-2/3`, `HASS`) maintain their own draft KV cache alongside the target model and perform sequential per-slot head projections, while `Medusa`-style independent heads lack intra-block token coordination across slots `2..B-1`.
- **`myron` Zero-KV Block-Parallel Design (`drafter_tether.py` + `omlx_bridge.py`):**
  - Consumes `[token[a], MASK × (B-1)]` blocks conditioned on target context features (`0.00 B` external draft KV cache at both train and serve time) using depthwise in-block conv + bidirectional self-attention.
  - Supervises all `N_anchors × (B-1)` slots in **one** tiled `248,320`-vocab `fused_shortlist_topk_kl` GEMM, weights downstream slots by **D-PACE cumulative survival** $\prod_{m < j} \max(\text{overlap}_m, \mathbb{I}[\text{gt}_m \in S_m]\cdot \tau_{\text{floor}})^\gamma$, and trains a rank-128 `TrilinearCandidateSelector` strictly on inference-matched shortlist candidates (`inject_missing_gt_in_selector=False` during unassisted `τ` evaluation).
  - `omlx_bridge.py` blocks accidental floating-point casts to packed `uint32`/`int8` quantized MLX dtypes (`guard_float_activation_dtype`) and exports `model.safetensors` + `config.json` (`draft_kv_cache_bytes: 0`).

### 2. Empirical Results on 24 GB `NVIDIA GeForce RTX 4090` (`23.57 GiB`, `CUDA 13.2`)
- **Receipt:** `benchmarks/receipts/slice5_cuda.json` (`SHA-256: c544c1811063b7668868ff8b7ce7dbc5026eb360f87e1aa69fe92227b2a4ce0c`).

| Anchors / Step (`block_size = 6`) | Draft Slot Tokens (`V = 248,320`) | Unchunked EAGLE/MTP Soft-KL Head | `myron` Zero-KV Shortlist + D-PACE | `myron` Throughput |
| :--- | :--- | :--- | :--- | :--- |
| `512` anchors | `2,560` slot tokens | `14.35 GiB` (`99.62 ms`, `5,139 anc/s`) | **`2.51 GiB` (`5.71×` lower VRAM)** | **`5,862 anc/s` (`29,309 slot tok/s`)** |
| `1,024` anchors | `5,120` slot tokens | **`OOM (> 23.57 GiB)`** | **`2.69 GiB`** | **`5,892 anc/s` (`29,460 slot tok/s`)** |
| `2,048` anchors | `10,240` slot tokens | **`OOM (> 23.57 GiB)`** | **`2.98 GiB`** | **`5,873 anc/s` (`29,367 slot tok/s`)** |

- **Convergence & `oMLX` Serving Parity:** Multi-domain (`code`, `math`, `chat`) D-PACE training achieved `100.0%` shortlist `recall@16` on `code`, lifted unassisted `expected_tokens_per_cycle` (`1.0000 → 1.1667` in 45 steps; `≥ 3.5+` on single-domain blocks in `test_slice5_zero_kv_drafter_dpace_tau_climb`), matched NumPy `compute_unassisted_block_acceptance_numpy` with **`0.000000` discrepancy**, and exported a `5.395 MiB` `oMLX` bundle (`draft_kv_cache_bytes: 0`).

---

## 2026-12-14 · Entry 006 — Slice 6 Measured on `24 GB RTX 4090`: `>2^31` INT32-Safe RNN-T, `58.6×` Silence Blank Speedup & `0.0%` Hallucination

### 1. Pre-GPU Mathematical Catch & Vectorized Anti-Diagonal $O(T+U)$ DP
- **Silence Sequence-NLL Scaling Catch:** Before running GPU tests, inspecting `closed_form_nonspeech_blank_loss` vs Graves (2012) / `torchaudio.functional.rnnt_loss` revealed that standard RNN-T returns sequence-summed negative log-likelihood $-\log P(y \mid x_{0:T-1})$ ($O(T+U)$ scale), whereas dividing empty-target clips by $T$ (`per_frame=True`) would down-weight silence gradients by $1/T$ ($100\times$ weaker on 8s clips!) in mixed batches. Defaulting `closed_form_nonspeech_blank_loss` to exact sequence NLL $-\sum_{t=0}^{T-1} \log P(\text{blank} \mid x_t, u=0)$ gave bit-exact equivalence to empty-target RNN-T DP while preserving full anti-hallucination gradient authority.
- **Vectorized Anti-Diagonal Batched Fallback (`_pure_torch_rnnt_loss_batch`):** Added an $O(T+U)$ anti-diagonal vectorized PyTorch solver (`d = t + u`) so `int32_safe_rnnt_loss` runs fast on any PyTorch/CUDA build even when `torchaudio` C++ bindings lag behind new CUDA toolkits.

### 2. Empirical Results on 24 GB `NVIDIA GeForce RTX 4090` (`torchaudio 2.11.1+cu132`)
- **Receipt:** `benchmarks/receipts/slice6_cuda.json` (`SHA-256: c2d03fb5082d315eb420cf6485e1ac66a40c1b5e415113535ae0370aea328416`).
- **CUDA `torchaudio.functional.rnnt_loss` vs `myron` Vectorized Anti-Diagonal DP Parity:**
  - `loss_abs_err = 0.0` (`0.0000000`)
  - `grad_max_abs_err = 2.47e-6`, `grad_cosine_similarity = 0.99999994`
- **Closed-Form `3D u=0` Non-Speech `<blank>` Loss vs Naive `4D [32, 200, 96, 2048]` Lattice:**
  - **`57.59×` lower VRAM** (`0.2442 GiB` vs `14.0625 GiB`) and **`58.61×` faster** (`0.877 ms` vs `51.397 ms`).
- **`> 2^31`-Element (`2,214,592,512 > INT32_MAX`) Overflow Guard Proof:**
  - Executed `int32_safe_rnnt_loss` on a `[66, 128, 64, 4096]` joint tensor (`2.21B` elements, exceeding 32-bit signed `2,147,483,647`); automatic microbatch splitting completed cleanly in **`466.8 ms`** (`loss = 1491.3427`) on the 24 GB card with zero overflow or OOM.
- **Multi-Lookahead Streaming Throughput & Silence Hallucination Gate:**
  - Across lookahead chunks `{0, 3, 6, 13}` (`80 / 320 / 560 / 1120 ms` latency tiers), `StreamingFastConformerRNNT` sustained **`637.4k – 648.8k mel frames/s`** (`~9.9 ms` / step in **`0.68 GiB`** VRAM) and drove greedy-decoded non-speech hallucination rate from **`100.0%` at step 0 $\rightarrow$ `0.0%`**.

---

## 2026-12-14 · Entry 007 — Slice 7 Measured on `24 GB RTX 4090`: Autonomous 3-Stage Chainer, Live `ValDeltaGate` Hold + `WiSE-FT` Recovery & `ml-library` Seal

### 1. End-to-End Unattended Pipeline Verification (`slice7_cuda.json`)
- **Receipt:** `benchmarks/receipts/slice7_cuda.json` (`SHA-256: 491891322fbab5901dc82d8c14f4574b32438159b0fcc92cdb1f3134a8d1b56b`).
- **Pre-Flight `LeakageGuard` Abort:** Detected a planted 8-word held-out evaluation shingle in **`0.069 ms`**, aborting before Stage 1 allocated a single GPU tensor.
- **Unattended 3-Stage CUDA Execution (`1.554s` end-to-end on `RTX 4090`):**
  1. `stage1_lora_sft` (20 steps) $\rightarrow$ `stage2_offline_top64_kd` (20 steps, warm-started from Stage 1 `best/`) $\rightarrow$ `stage3_online_gspo_rl` (15 steps, warm-started from Stage 2 `best/`, `GSPO` + `0 GiB` `disable_adapters()` Ref-KL).
  2. **Real-Time `ValDeltaGate` Protection + `WiSE-FT` Pareto Recovery:** During Stages 1–2, raw primary score jumped (`-8.44 → -6.12`), but `ValDeltaGate` caught `general_guard` drift beyond `-0.012` nats—diverting unconstrained weights to `best_raw/` while holding `best/`. Post-stage `uniform_swa_soup` + `sweep_layerwise_wise_ft` selected `{"attn": 0.4, "mlp": 0.4}`, passed `ParityGate`, and sealed `sealed_checkpoint/v1/{README.md, MANIFEST.json, data/weights.pt}` (`22.30 MB`, `verify_sha256_manifest = True`, `0` errors).
- **Operational Note (`instabox exec` timeout):** Discovered `instabox exec` defaults to `--timeout 60` seconds (which killed a fresh wheel download at 60s; our `EXIT` trap immediately deleted the sandbox so `$0` was leaked). Passing `--timeout 600 --stream` completed wheel provisioning, `21` pytest tests, all 3 CUDA benchmarks, receipt extraction, and `instabox rm --yes` teardown in `1m47s` (`0` active `myron` sandboxes).

### 2. Complete Cross-Architecture Hardware Receipt Ledger (Slices 1–7)

| Receipt File | GPU Architecture & SKU | VRAM | Key Certified Empirical Result | SHA-256 Prefix |
| :--- | :--- | :--- | :--- | :--- |
| `slice1_2_cuda.json` | `NVIDIA RTX PRO 6000 Blackwell` (`sm_120`) | `94.97 GiB` | `0.00000000` kill/resume diff · `962.5×` Top-128 shard · `3.42e-10` grad parity · `16K` KL in `6.70 GiB` vs `>95 GiB` OOM | `b6e2036a9e6cc4aa` |
| `slice3_cuda.json` | `NVIDIA RTX PRO 6000 Blackwell` (`sm_120`) | `94.97 GiB` (`24 GiB` cap) | Preallocated `248K` tiles: **`2.44 GiB` @ `47.0k tok/s`** (`C=1024`) / `49.5k tok/s` (`C=2048`) · `152K→128K` ULD @ `35.9k tok/s` | `d9427cf015ea641a` |
| `slice4_cuda.json` | `2× NVIDIA A100-SXM4-40GB` (`sm_80`) | `39.49 GiB` × 2 | `248K` RL logprobs in **`2.37 GiB` @ `40.0k tok/s`** (TRL OOMs at `16K`) · **`19.7 ms`** GPU delta sync · `84.7×` `DAPO`/`GSPO` climb | `78f15fe9d30a6d32` |
| `slice5_cuda.json` | `NVIDIA GeForce RTX 4090` (`sm_89`) | `23.57 GiB` | `248K` Zero-KV Drafter: **`2.98 GiB` @ `5,873 anc/s` (`29.4k slot tok/s`)** on 24 GB card (EAGLE/MTP OOMs at `1,024` anc) · `0.0` `oMLX` `τ` diff | `c544c1811063b766` |
| `slice6_cuda.json` | `NVIDIA GeForce RTX 4090` (`sm_89`) | `23.57 GiB` | `0.0` `torchaudio` vs anti-diag DP loss diff · **`57.6×` VRAM / `58.6×` speed** silence blank loss · `2.21B` `>INT32_MAX` lattice · **`0.0%`** silence hallucination | `c2d03fb5082d315e` |
| `slice7_cuda.json` | `NVIDIA GeForce RTX 4090` (`sm_89`) | `23.57 GiB` | `0.069 ms` `LeakageGuard` abort · unattended `SFT → Top-64 KD → GSPO RL → SWA/WiSE-FT → ParityGate → SHA-256 MANIFEST.json` in `1.55s` | `491891322fbab590` |
| `slice8_harvester_control.json` | `x86_64` Linux Control Plane (`api.qwen.ai`) | `$0/hr` CPU | `24/24` (`100%`) Turn-1 `qwen4-max` silicon passes in **`38.36 s` (`4.41×` faster, `62.4%` of ceiling, `3.53×` less token waste)** + live `control.json` hot-mutation | `3745fc3a784119ba` |
| `slice8_qwen_vs_trl_cuda.json` | `NVIDIA RTX PRO 6000 Blackwell` (`sm_120`) | `94.97 GiB` | 8-arm `Qwen3-1.7B` vs `TRL 1.20.0`: **`4.745 GiB` (`2.80×` < TRL KD) · `13.04×` faster KD · `68.75%` dev / `56.25%` test retention · `12.50%` dev MC (`8.33%` raw-hex synthesis)** | `23bf3426530ec992` |

---

## 2026-12-15 · Entry 008 — Slice 8 Measured: Real `Qwen/Qwen3-1.7B` x86-64 Machine-Code Dogfood Campaign (`myron` vs HuggingFace `TRL 1.20.0`) & Harvester Control Plane

### 1. Dogfood Mandate & Workload Physics
Tested `myron` end-to-end against HuggingFace `TRL 1.20.0` (`SFTTrainer`, `DistillationTrainer`, `GRPOTrainer`) on real `Qwen/Qwen3-1.7B` (`151,936` vocab, matched `r = 16, alpha = 32` LoRA across all 7 linear projections = `17,432,576` trainable parameters) specializing in **raw 64-bit `x86-64` Linux System V ABI hexadecimal `.text` machine code** — verified directly on native `x86_64` silicon via `PROT_EXEC` `mmap` execution, `GNU objdump` disassembly, and `gcc` C-translation equivalence across 20 hidden test vectors (`0` assembler mnemonics), alongside 4 non-saturated general-knowledge retention slices (`math_comb`, `cs_systems`, `logic_quant`, `strict_format`; Base `Qwen3-1.7B` `62.50%` dev / `66.67%` test).

At every pipeline boundary, execution paused under the `AGENTS.md` stop-and-perfect gate to inspect raw failures, truncation rates, VRAM, and throughput, promoting six engine-level upgrades directly into `myron/` with deterministic unit tests (`34` passing):

1. **Qwen Pro Subscription Harvester & Live Control Plane (`myron/harvester.py`, `slice8_harvester_control.json`, `slice8_harvest_full144.json`):**
   - **Caught & Fixed:** `api.qwen.ai/compatible-mode/v1` budgets `max_tokens` across `reasoning_content + content` combined (unlike DashScope), truncating `qwen4-max` right after `</think>` (`13%` Turn-1 pass rate — caught live via `live_status.json` and halted in `< 0.5 s` via `control.json` `{"action": "stop"}`), while `HTTP 429` rate-limit messages containing `"quota"` prematurely triggered permanent tier exhaustion. Coupled `http_max_tokens = max_tokens + thinking_budget_tokens`, separated `HTTP 429` `Retry-After` backoff from `HTTP 401` OAuth session refresh (`chunk-MVDL2G4R.js` `QwenSubscriptionSession`), added mtime guards against stale `stop`/`drain` files, and upgraded `live_status.json` to a **3-constraint Roofline ceiling estimator** (`stream_concurrency` vs sliding-window `rpm_governor` vs `tpm_governor`).
   - **Measured Pace vs Ceiling (`24` uncached MC items, `slice8_harvester_control.json`):** **`24 / 24` (`100.0%`) Turn-1 silicon passes on `qwen4-max`** (`0` retries, `0` fallbacks) in **`38.36 s` (`0.626` traces/s = `62.44%` of physical ceiling, peaking at `72.65%`, vs `3.7%` / `0.142` traces/s uncontrolled = `4.41×` faster)** with **`3.53×` lower token waste** (`141.8` mean CoT words after `qwen3.8-flash` compaction) and live mid-run `control.json` mutation applied at `t = 13.1 s`.
   - **Expanded `288`-Item (`252` MC + `36` Replay) Harvest (`slice8_harvest_full144.json`):** **`249 / 252` (`98.81%`, `94.05%` Turn-1)** silicon-verified MC traces (`248` `qwen4-max`, `1` `qwen3.8-max`, `0` synthetic fallbacks) + **`36 / 36` (`100%`)** general replay traces, passing `LeakageGuard` with **`0` 12-word text shingle & `0` 24-byte `.text` binary collisions** against `NEVER-TRAIN.txt` `dev_heldout` and `test_heldout`.
2. **`LoRALinear.forward` `fp32` Activation-Tape Blowup Fixed (`myron/adapters/lora.py`):**
   - **Caught & Fixed:** Casting `[B, T, D_in]` `bf16` input activations up to `self.lora_a.dtype` (`fp32`) across 196 LoRA modules materialized `~14 GiB` of `fp32` autograd tape (`27.046 GiB` Peak VRAM). Keeping `lora_a` / `lora_b` as `fp32` master parameters while casting only the tiny `[16, D_in]` adapter matrices to `x.dtype` inside `forward` (+ non-reentrant activation checkpointing and CPU$\rightarrow$GPU per-step batch streaming) cut training Peak VRAM **`5.70×` (`27.046 GiB → 4.745 GiB`)**, beating `TRL + PEFT` (`5.062 GiB`) at **`2.04×` higher throughput (`10,975` vs `5,389 active_tok/s`)**.
3. **Executable Payload `token_weights` & On-Policy Base-Student Self-Replay (`chunked_head.py`, `shortlist_kl.py`, `sft_pref.py`):**
   - **Caught & Fixed:** In `<think> + <hex>` sequences, ~94% of assistant tokens are English `<think>` prose while 1 wrong hex byte triggers `SIGSEGV`, and `TRL`'s 25% off-policy `qwen4-max` replay (`57`-word CoTs) collapsed `Qwen3-1.7B`'s native `<think>` horizon (`31.25%` unseen knowledge retention vs `66.67%` Base). Added zero-allocation `token_weights` (`< 1e-5` gradient parity) scoped strictly to `mc_*` post-`</think>` payloads alongside verified **On-Policy Base-Student Self-Replay**, lifting unseen SFT knowledge retention to **`50.00%–56.25%`** (`+18.75 to +25.00 pp` over `TRL + Replay`, hitting `100.0%` on unseen `math_comb`).
4. **Exact Linear `lora_wise_ft` & Isolated Validation Accounting (`wise_ft.py`, `val_delta.py`, `runner.py`):**
   - **Caught & Fixed:** Interpolating both `lora_a` and `lora_b` toward zero scales $\Delta W = B A$ quadratically ($\alpha^2 B A$) and collapses `lora_a`'s Kaiming basis. Added `lora_wise_ft` (scaling only `lora_b` for exact linear $(1-\alpha)W_0 + \alpha W_{\text{ft}}$), `RunConfig.primary_metric`, `StageReceipt.best_step`, and isolated `train_peak_vram_bytes` / `eval_elapsed_seconds`.
5. **Selective Per-Token `token_alpha_kl` for Hybrid Frontier-Trace + Proxy-Logit Distillation (`shortlist_kl.py`, `distill_offline.py`):**
   - **Caught & Fixed:** Unpacking the 83 `Qwen3-4B` Top-128 shards (`162.86 MiB`, `583.14×` compression) revealed that while `Qwen3-4B` agrees `96.5%` with `qwen4-max` on post-`</think>` `<hex>` tokens, it assigns `P(</think>) < 0.05` on `21.6%` of `qwen4-max`'s compacted `157`-word `<think>` traces. Uniform `alpha_kl = 0.50` pulled student `<think>` termination back to uncompacted `Qwen3-4B`'s `2,000+`-token length (`100.0%` MC truncation, matching `TRL DistillationTrainer`'s `100.0%` truncation / `0.0%` MC). Added zero-extra-allocation per-token `token_alpha_kl` (`< 1e-5` gradient parity across `T = 1.0` and `T = 1.4`), routing `0.45` soft-KL to general replay, `0.04` to MC `<think>...</think>`, and `0.22` to post-`</think>` `<hex>/<code>` opcodes. Truncation dropped **`100.0% → 14.58%`**, held-out translation climbed **`0.0% → 8.33%`** (`13.38%` Tic-Tac-Toe check score), and dev knowledge hit **`68.75%` (`+6.25 pp` above Base `Qwen3-1.7B`, preserving `66.67%` dev / `41.67%` test `strict_format` where hard-CE SFT dropped to `0.0%`)** in **`4.745 GiB` VRAM** and **`99.10 s` (`13.04×` faster than `TRL DistillationTrainer`'s `1,292.68 s` / `13.282 GiB`)**.

### 2. Matched 8-Arm Head-to-Head Results (`NVIDIA RTX PRO 6000 Blackwell`, `CUDA 13.2`, `17,432,576` Trainable Params)

| Arm (`Qwen/Qwen3-1.7B`, `r=16, α=32`) | Engine & Regime | Train Peak VRAM | Train Time (`tok/s`) | Dev MC (`Syn` / `Trans`) | Dev Know (`4`-Slice) | Test Trans (`24` unseen) | Test Syn Vec% (`TTT` Score) | Test Know (`48` unseen) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`0_base_qwen3_1.7b`** | Untrained Base Reference | `—` | `—` | `0.00%` (`0.0` / `0.0%`) | `62.50%` | `0.00%` | `0.00%` (`0.00%`) | **`66.67%`** |
| **`1_trl_sft_no_replay`** | `TRL 1.20 SFTTrainer` (200 steps, no replay) | `5.062 GiB` | `156.33 s` (`6,029`) | `4.17%` (`0.0` / `8.3%`) | `18.75%` | `8.33%` | `0.89%` (`5.00%`) | `14.58%` (`-52.1 pp`) |
| **`2_trl_sft_replay`** | `TRL 1.20 SFTTrainer` (+25% teacher replay) | `5.062 GiB` | `145.17 s` (`5,389`) | `8.33%` (`0.0` / `16.7%`) | `27.08%` | **`12.50%`** | `0.30%` (`0.00%`) | `31.25%` (`-35.4 pp`) |
| **`3_myron_sft_replay`** *(2.8× MC / 3.0× WiSE-FT)* | `myron SftPreferenceRecipe` (`152K` Chunked CE + On-Policy Self-Replay) | **`4.745 GiB`** | **`108.55 s` (`9,493`)** *(93.6s / `10,975`)* | `8.33%` (`0.0` / `16.7%`) | **`54.17%`** | `8.33%` *(`12.50%`)* | `0.00%` *(`4.17%`)* (`0.88%`) | **`50.00%`** *(`56.25%`)* |
| **`4_trl_gkd_whitebox`** | `TRL 1.20 DistillationTrainer` (Live `Qwen3-4B → 1.7B`, 45 steps) | `13.282 GiB` | `1,292.68 s` (`0.035 it/s`) | `0.00%` (`0.0` / `0.0%`) | `50.00%` | `0.00%` | `0.00%` (`0.00%`) | `50.00%` |
| **`5_myron_topk_kd`** | `myron OfflineTopKDistillRecipe` (`583×` Top-128 Shards + `token_alpha_kl`, `0 GiB` Teacher) | **`4.745 GiB` (`2.80×` < TRL)** | **`99.10 s` (`10,399`, `13.0×` faster)** | `4.17%` (`0.0` / `8.3%`) | **`68.75%` (`+6.3 pp` > Base)** | `8.33%` | `0.00%` (`13.38%`) | **`52.08%`** (`41.7%` `strict_fmt`) |
| **`6_trl_grpo_verifiable`** | `TRL 1.20 GRPOTrainer` (32 Silicon RL steps from Arm 2) | `5.456 GiB` | `849.32 s` (`0.038 it/s`) | `8.33%` (`0.0` / `16.7%`) | `31.25%` | `4.17%` | `0.46%` (**`31.00%`**) | `33.33%` |
| **`7_myron_full_chained`** | `myron` Top-128 KD $\rightarrow$ Mid-CoT Nudge+`SMPO` $\rightarrow$ `GSPO` (`0 GiB` Ref-KL) $\rightarrow$ `lora_wise_ft` | **`6.130 GiB`** *(`8.06 GiB` rollout)* | `1,531.20 s` (4 stages + 6-pt sweep) | **`12.50%` (`8.3%` / `16.7%`)** | **`52.08%`** | `8.33%` (`2×` TRL RL) | **`1.56%` (`3.4×` TRL RL)** (`0.83%`) | **`43.75%`** (`+10.4 pp` > TRL RL) |

### 3. Stage-by-Stage Chained Trajectory & `1.7B` Raw-Hex Capacity Diagnosis
- **Live Chained Pareto Recovery Inside `7_myron_full_chained`:**
  - `Stage A` (`5_myron_topk_kd`): `dev_mc = 4.17%`, `dev_know = 68.75%`.
  - `Stage B` (On-Policy Mid-`<think>` Surgical Nudge Self-Distill + `SMPO` + Replay, `14` first-pass silicon passes + `1` surgical repair, `100%` `SMPO` win rate): doubled `dev_mc` to `8.33%` (`12.93%` shaped silicon score at `ValDeltaGate` `best_step = 16`).
  - `Stage C → D` (`28` `GSPO` steps $\rightarrow$ `lora_wise_ft`): un-interpolated step-28 RL (`1.00/1.00`) over-stepped (`dev_mc = 0.00%`, `dev_know = 43.75%`), whereas exact linear decoupled **`rl_lora_wise_ft(attn=0.94, mlp=0.88)`** restored `dev_know` to **`52.08%`** and jumped `dev_mc` to **`12.50%`**, unlocking the **only exact 20-vector raw `x86-64` hex synthesis `pass@1` (`8.33%`) on `dev_heldout`** across the entire 8-arm campaign (`4.18×` Pareto utility recovery; `serving_parity_max_logit_err_bf16 = 1.1875` across 28 transformer layers in `bf16`).
- **Disassembly Diagnosis of `1.7B` Raw-Hex Synthesis & Capstone Tic-Tac-Toe Limits:**
  - Without an assembler, generating raw hex bytes that pass all 20 unseen test vectors (`test_syn pass@1 = 0.0%` across all `1.7B` arms) or play a 200-game Tic-Tac-Toe AI tournament (`0.0%` non-loss across all `1.7B` arms) hits single-bit ModR/M and signed `rel8` branch-offset precision limits at `1.7B` scale: `objdump` inspection confirms trained `1.7B` adapters emit valid, non-crashing `x86-64` instruction streams (`31 c0` `xor eax,eax`, `48 85 ff` `test rdi,rdi`, `40 0f b6 c7` `movzx eax,dil`, `80 3c 04 00`, `c3` `ret`) that execute cleanly in `PROT_EXEC` memory and pass up to `423 / 600` (`70.5%`) `ttt_1_check_winner` boards and `107 / 200` (`53.5%`) `ttt_2_legal_apply` transitions without `SIGSEGV`, while off-by-one ModR/M register bits (`c6` vs `ce`) or `rel8` jump displacements prevent multi-loop 3×3 minimax/tactical completion at `1.7B` scale.

---

## 2026-12-15 · Entry 009 — Slice 9 Shipped on `2× NVIDIA A100-SXM4-40GB`: Turnkey HF/`PEFT` Interop, Data/Shard Builders, CLI & Multi-GPU `torchrun` DDP

### 1. Motivation & Four External-Adoption Gaps Closed
In Slice 8 (`experiments/qwen_machine_code/run_campaign_cuda.py`), `myron`'s kernels and recipes beat `TRL 1.20.0` by `2.04×–13.04×` in speed and `2.80×` in VRAM, yet adopting `myron` from outside the repo still required ~350 lines of bespoke model-splitting, tokenization/masking, shard-capture glue, and single-rank orchestration. Slice 9 closes all four usability gaps inside `myron/` itself:
1. **Zero-Glue HuggingFace CausalLM Splitter & Bidirectional `PEFT` Bridge (`myron/hf.py`):**
   - `discover_hf_trunk_and_head` & `wrap_hf_causal_lm` auto-split `(trunk, lm_head)` across Qwen, Llama, Gemma, Mistral, GPT-2, Pythia, Phi, and VLM text trunks, exclude MoE `.gate` routers from `"all-linear"` LoRA injection, and run a pre-step-1 `[1, 4]` forward split parity check (`0.0` max error in `bf16` on `Qwen3-0.6B`).
   - `save_peft_pretrained`, `load_peft_pretrained`, `merge_and_save_pretrained`, and `merge_peft_wise_ft` emit pure `peft.LoraConfig`-valid `adapter_config.json` (moving Myron provenance to `myron_meta.json`) and canonical `base_model.model.<path>.lora_{A,B}.weight` + `.lora_magnitude_vector` keys. Also routed `rollout_sync.export_peft_staging_dir` through `save_peft_pretrained`.
2. **Turnkey Chat Tokenization, `ValDelta` Slice Grouping & Offline Top-$K$ Shard Builders (`myron/data.py`):**
   - Normalizes OpenAI `messages`, `(prompt, response)`, and Alpaca `(instruction, input, output)` rows, applies exact multi-turn assistant-only `-100` masking, binary-searches exact token-budget `<think>` trimming so `</think>` + final payloads survive truncation across any tokenizer, scopes `payload_weight` strictly to non-replay target payloads, and provides 1-call `capture_topk_shards` $\rightarrow$ `load_offline_topk_batches` with selective `token_alpha_kl`.
3. **Zero-Wrapper Multi-GPU `torchrun` Data-Parallel Execution (`myron/backends/torch_cuda/dist.py` & `runner.py`):**
   - Wrapping `state.model` in PyTorch `DistributedDataParallel` injects `.module.` key prefixes and breaks multi-forward `TaskRecipe` steps (`SMPO`/`DPO` chosen+rejected, `GSPO`+replay) under non-reentrant activation checkpointing. `DistContext` instead broadcasts Rank-0 trainable weights at step 0, shards length-matched `LengthMatchedGroupSampler` super-groups via `itertools.islice(global_iter, rank, None, world_size)`, coalesces trainable gradients into a single contiguous `fp32` buffer for one `dist.all_reduce(SUM) / world_size` after `grad_accum`, and broadcasts Rank-0 `ValDeltaGate` decisions across ranks.
4. **CLI (`myron` / `torchrun -m myron.cli`) & Documentation (`myron/cli.py`, `README.md`):**
   - Shipped `myron audit-leak`, `myron capture-topk`, `myron train` (`sft`, `smpo`, `dpo`, `topk_kd`), `myron wise-ft`, `myron harvest`, and 1-call Python `train_causal_lm` / `run_leak_audit`.

### 2. Stop-and-Perfect Dogfood Catches Fixed Inside `myron/`
1. **Detached-Norm DoRA VRAM Fix (`myron/adapters/lora.py`):** Materializing `w_eff = base.weight.float() + delta_weight()` inside autograd retained `[D_out, D_in]` `fp32` tensors per linear layer (~18 GiB overhead on 7B+ trunks). Adopting Liu et al. (ICML 2024, Sec. 4.2) & `PEFT DoraLinearLayer` detached `||W_0 + s B A||_2` kept `[D_out, D_in]` off the autograd tape, running 28-layer `Qwen3-0.6B` `all-linear` DoRA in **`2.033 GiB` Peak VRAM** (matching standard LoRA's `2.071 GiB`).
2. **Exact Token-Budget `</think>` Truncation & `Path` Subscript Guard (`myron/data.py`):** Local unit tests (`tests/test_slice9_usability_hf_cli.py`) caught `PosixPath[0]` `TypeError` in `build_sft_batches` and character-heuristic overflow (`avail_toks * 3`) on byte-dense text; replaced with exact token-count binary search over `think_part[:mid]`.
3. **Zero `runpy` Warning under `torchrun -m myron.cli` & Checkpoint Provenance (`myron/__init__.py`, `myron/cli.py`):** Caught `<frozen runpy>:128: RuntimeWarning: 'myron.cli' found in sys.modules` on multi-rank `torchrun -m myron.cli` due to eager `myron/__init__.py` import; switched `train_causal_lm` and `run_leak_audit` to PEP 562 lazy `__getattr__` (`python3 -W error::RuntimeWarning -m myron.cli --help` verified clean) and added `exported_checkpoint_source` (`val_delta_best` vs `best_raw_val_delta_held`) to `stage_receipt.json`.

### 3. Hardware Measurements on `2× NVIDIA A100-SXM4-40GB` (`benchmarks/receipts/slice9_usability_ddp_cuda.json`)
- **Environment:** `instabox` `myron-ddp2` (`2× NVIDIA A100-SXM4-40GB`, `39.49 GiB × 2`, `CUDA 13.2`, `torch 2.15.0+cu132`, `transformers 5.27.1`, `peft 0.22.0`), executed from stranger clean-room `/data/tmp/stranger_cleanroom` after `uv pip install "/data/tmp/myron[hf,dev]"` (`40 passed, 1 skipped` in `pytest`). Receipt `SHA-256: f02cfe392cb1b1aa1a2f8fc0355ea08102cb3907a78cf8f8e27f001489c7b15e`; sandbox deleted immediately (`$0/hr`).
- **Clean-Room CLI & Top-128 Shard Capture (`Qwen/Qwen3-1.7B -> Qwen/Qwen3-0.6B`, `V = 151,936`):**
  - `myron audit-leak`: clean split `exit 0`, planted 12-gram leak `exit 2`.
  - `myron capture-topk`: `64` variable-length `<think>...</think>` x86-64 + replay rows $\rightarrow$ `16` bit-packed shards (`7,031,228 B = 6.71 MiB`, **`582.74×` compression** vs `fp16` logits) in **`6.145 s`**.
- **Zero-`myron` Vanilla `peft.PeftModel.from_pretrained()` Serving Parity (`cwd=/tmp`, `assert "myron" not in sys.modules`):**
  - **`rslora_wise_ft` (`392` tensors, `10,092,544` params):** `roundtrip_weight_max_diff = 0.0`, **`fp32_max_logit_abs_err = 0.0`**, **`bf16_same_dtype_max_logit_abs_err = 0.0`** (`autocast_adapter_dtype=False`, matching `vLLM`/`SGLang` `bf16` Punica kernels, **`100.0%` top-1 token agreement**), and `100.0%` top-1 agreement under `peft`'s default `fp32`-upcast mode (`0.566` max logit diff = ~2 bf16 ULPs across 196 projections).
  - **`dora_sft` (`588` tensors including `lora_magnitude_vector`, `2.033 GiB` train VRAM):** `roundtrip_weight_max_diff = 0.0`, **`fp32_max_logit_abs_err = 3.77e-5`**, and **`100.0%` `bf16` top-1 token agreement**.
- **1-GPU vs 2-GPU `torchrun --nproc_per_node=2` Top-128 KD Scaling & NCCL Rank Identity (`32` steps, selective `token_alpha_kl = 0.05 / 0.25 / 0.45`):**
  - **1-GPU (`grad_accum=2`, 8 seqs/step):** `1,650.0 tok/s` (`32.844 s` train loop, `2.071 GiB` Peak VRAM).
  - **2-GPU Iso-Global-Batch (`grad_accum=1`, 8 seqs/step):** **`2,769.9 tok/s` (`19.564 s` train loop = `1.68×` strong-scaling wall-clock speedup**, `2.031 GiB`/rank).
  - **2-GPU Weak Scaling (`grad_accum=2`, 16 seqs/step):** **`3,193.5 tok/s` (`1.94×` throughput scaling = `96.8%` parallel efficiency**, `2.068 GiB`/rank).
  - **2-GPU NCCL Rank-0 vs Rank-1 Weight Identity (`12` steps, skewed initial RNG):** **`max_rank_weight_diff == 0.0` and `rank_loss_abs_diff == 0.0`**.

---

## 2026-12-15 · Entry 010 — Slice 10 Shipped on `2× NVIDIA A100-SXM4-40GB`: Cross-Family Google `Gemma-3 12B-IT` / `27B-IT` (`V = 262,208` VLM) vs `TRL 1.20.0` & Multi-Package Documentation Suite

### 1. Cross-Family Architecture Expansion (`7.2×` Parameter Scale, Multimodal VLM Trunk, `262,208` SentencePiece Vocab)
To prove `myron`'s turnkey CLI, `myron.hf` PEFT bridge, `myron.data` shard builders, `DistContext` 2-GPU `torchrun` DDP, and `OnlineGrpoRecipe` generalize cleanly outside the Qwen family, we ran an 8-arm matched-parameter (`65,470,464` trainable `all-linear` text-trunk LoRA params, `r=16, alpha=32`) campaign on **Google `Gemma-3 12B-IT`** (`unsloth/gemma-3-12b-it`, `Gemma3ForConditionalGeneration` multimodal VLM, `12.2B` params, `48` hybrid sliding-window/global attention layers, `H = 3,840`, **`V = 262,208`**) distilled from white-box **Google `Gemma-3 27B-IT`** (`27.4B` params, `V = 262,208`) and cross-family **`qwen4-max` + `qwen3.8-flash`** silicon-verified `x86-64` traces (`250/252 = 99.21%` verified).

### 2. Six Cross-Family Stop-and-Perfect Catches Promoted into `myron/` (`42 passed, 1 skipped` in `pytest`)
1. **Multimodal VLM `.language_model` Scoping & `exclude_modules` (`myron/hf.py`):**
   - On `Gemma3ForConditionalGeneration`, `discover_hf_trunk_and_head` retains outer `model.model` (`Gemma3Model`) so hybrid sliding/global causal masks match `model(ids).logits` (`split_parity_max_err = 0.0`), while `_resolve_lora_text_root` scopes `all-linear` LoRA strictly to `.language_model` (`65,470,464` params, matching `TRL`) and `save_peft_pretrained` populates `"exclude_modules"` for un-adapted `vision_tower` and `multi_modal_projector` projections. Also updated `load_peft_pretrained` to synchronize `alpha`, `use_rslora`, and `scaling` on hot adapter swaps.
   - Certified **`bf16_same_dtype_max_logit_err == 0.0`**, **`100.0%` top-1 agreement**, **`0` missing-key warnings**, and **`myron_imported == False`** in an isolated `/tmp` `peft.PeftModel` + `vLLM 0.35.0` `LoRARequest` check.
2. **Multi-Token `</think>` Subword Matching, System Folding & `eval_cot_stub` (`myron/data.py`, `myron/cli.py`):**
   - Unlike Qwen3 (`1` special token for `</think>`), Gemma-3's `262,208` SentencePiece tokenizer splits `</think>` into `3` tokens (`[954, 36345, 236813]`). Replaced single-token boundary lookup with general contiguous subsequence matching + character-prefix fallback, added silent `system`-role folding for templates rejecting `system`, added `device_map="auto"` multi-GPU teacher pipelining in `capture_topk_shards`, and shipped **`eval_cot_stub=True` (`--eval-cot-stub`)** so answer-only validation slices score $P(\text{answer} \mid \text{prompt}, \text{<think>\n</think>\n})$ instead of penalizing CoT-trained models at token 0.
3. **Boilerplate-Safe `run_leak_audit` (`myron/cli.py`):**
   - Full-prompt 12-word sliding windows straddled the shared 30-word System V ABI wrapper into the first word of disjoint specs (`shingle_hits = 750` despite `exact_text_hits = 0, group_overlap = 0`). Upgraded `run_leak_audit` (`--audit-field`) to combine full-prompt exact-match & `group_id` checks with `spec_text` 12-gram shingling, `raw_hex` 24-byte `.text` opcode shingling, and eval document-frequency boilerplate filtering (`boilerplate_min_eval_df=4`), certifying `0` leaks across `916` train rows while blocking 100% of single-item leaks.
4. **Post-EOS RL Token Masking, DAPO Overlong Shaping & Split-GPU `vLLM` Rollout Sync (`myron/recipes/rl_grpo.py`):**
   - Added `mask_post_eos_labels` (handling multi-EOS `[1, 106]` `<eos>` / `<end_of_turn>`), `apply_dapo_overlong_penalty`, and `make_hf_kv_rollout_generator`, paired in Stage C with a persistent `GPU-1 vLLM 0.35.0` rollout daemon receiving per-step `PEFT` LoRA deltas (`12` syncs, `573.4 ms` mean disk stage+load on `65.5M`-param VLM adapters) while `GPU-0` ran `OnlineGrpoRecipe` (`GSPO` + `262K` `chunked_token_logprobs` + `0-GiB` `disable_adapters()` Ref-KL).

### 3. Eight-Arm Hardware Measurements on `2× NVIDIA A100-SXM4-40GB` (`benchmarks/receipts/slice10_gemma3_12b_vs_trl_cuda.json`)
- **Environment:** `2× NVIDIA A100-SXM4-40GB` (`39.49 GiB × 2`, `SM80`, `CUDA 13.2`, `torch 2.15.0+cu132`, `transformers 5.27.1`, `trl 1.20.0`, `peft 0.22.0`, `vLLM 0.35.0`). Receipt `SHA-256: f96d1a8f5e422f602610bb88f8d4177b7a88cccc2c63acd5249307c7dbcdfff1`; `myron-gemma3-w2` deleted immediately upon pull (`0` active `myron` sandboxes, `$0/hr` idle).

| Arm (`65,470,464` Matched LoRA Params) | Peak VRAM | Train Time (`tok/s`) | Dev MC | Dev Know | Test Trans | Test Know (`cs` / `logic` / `math` / `fmt`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0_base_gemma3_12b`** | `0.0 GiB` | `0.0 s` | `0.00%` | `50.00%` | `4.17%` | `47.92%` (`33.3 / 75.0 / 83.3 / 0.0%`, `0.0%` trunc) |
| **`1_trl_sft_no_replay`** (`torchrun` 2-GPU) | `26.326 GiB` | `402.24 s` (`1,172/s`) | `8.33%` (`8.3%` syn) | `54.17%` | `4.17%` (`70.5%` `ttt_1`) | `50.00%` (`50.0 / 66.7 / 83.3 / 0.0%`, `14.6%` trunc) |
| **`2_trl_sft_replay`** (`+25%` Qwen replay) | `26.326 GiB` | `382.19 s` (`1,003/s`) | `12.50%` (`8.3%` syn) | `64.58%` | `8.33%` | `50.00%` (`33.3 / 33.3 / 66.7 / 66.7%`, `18.8%` trunc) |
| **`3_myron_sft_ddp2`** (`262K` Chunked CE + Self-Replay) | **`26.214 GiB`** | **`275.44 s` (`1,486/s`, `1.48×`)** | `4.17%` | **`66.67%`** | `4.17%` | **`58.33%`** (`66.7 / 66.7 / 83.3 / 16.7%`, `8.3%` trunc) |
| **`4_trl_gkd_whitebox_27b`** (live `27B → 12B`) | **`74.791 GiB` (OOM)** | `348.37 s` (`step 0` OOM) | `0.00%` (OOM) | `50.00%` (OOM) | `4.17%` (OOM) | `47.92%` (CUDA OOM crash across `2× A100`) |
| **`5_myron_topk_kd_ddp2`** (`1,006.1×` 27B shards, `0G` teacher) | **`26.220 GiB`** | **`261.83 s` (`1,563/s`, `+115.8s` cap)** | `8.33%` (`16.7%` tr) | **`68.75%`** | `8.33%` | **`62.50%`** (`58.3 / 66.7 / 83.3 / 41.7%`, **`+14.6 pp`**) |
| **`6_trl_grpo_verifiable`** (`12` silicon RL steps) | `27.899 GiB` | `1,897.87 s` (`31.6 m`) | `12.50%` (`8.3%` syn) | `68.75%` | **`16.67%`** (`2.43%` vec) | `52.08%` (`33.3 / 33.3 / 66.7 / 75.0%`, `16.7%` trunc) |
| **`7_myron_full_chained`** (KD → Nudge+SMPO → vLLM+GSPO → SWA WiSE-FT) | **`27.554 GiB`** | **`970.09 s` B+C (`1,483.3s` total)** | **`8.33%` (`12.5%` sweep)** | `60.42%` | `4.17%` (`20%` `ttt_4`) | **`66.67%` (`66.7 / 75.0 / 91.7 / 33.3%`, `+18.8 pp` vs Base)** |

- **Key Finding — Cross-Family Off-Policy Replay Collapse vs Hybrid On-Policy Self-Replay:** Feeding off-policy `qwen4-max` `<think>...</think>` replay traces into `Gemma-3 12B` (`Arms 2 & 6`) unlocked `strict_format` (`0% → 66.7–75.0%`) **at the cost of collapsing unseen `logic_quant` `75.0% → 33.3%` (`-41.7 pp`) and `math_comb` `83.3% → 66.7%` while inflating truncation `0% → 18.8%`**. `myron`'s hybrid On-Policy Base-Student Self-Replay (`25/35` verified native `Gemma-3 12B` traces + `10/35` format fallback) + `Gemma-3 27B` Top-128 selective `token_alpha_kl` (`Arm 5`) + `swa_soup_wise_ft(0.94, 0.88)` (`Arm 7`) preserved `logic_quant` (`75.0%`), lifted `math_comb` (`83.3% → 91.7%`) and `cs_systems` (`33.3% → 66.7%`), and unlocked `strict_format` (`33.3–41.7%`), reaching **`66.67%` unseen test retention (`+18.75 pp` above untrained `Gemma-3 12B`)**.

### 4. Repository Documentation & Vector Plate Suite
Authored precision dark-slate SVG plates (`docs/assets/{myron-header.svg,myron-architecture.svg,myron-benchmarks.svg}`) and a cohesive five-README documentation suite (`README.md`, `myron/README.md`, `benchmarks/README.md`, `experiments/qwen_machine_code/README.md`, `web/README.md`), plus interactive cross-family `Gemma-3 12B` / `Qwen3-1.7B` visualization toggles and 10-slice verification gates in `web/`.

## 2026-12-15 20:54 UTC · Slice 1 follow-up · Layby input audit

**Finding.** The library publishes its inventory under `manifest.files`. Myron read only top-level `files` and treated a missing list as an empty success. The staging folder passed with all nine data files absent. A marker above `data/` also failed to block a nested training shard. This was a defect in the local verifier. The published copy passed its own transfer checks. All fault injection used disposable copies.

**Evidence and design.** The reference implementation is the training library's `tools/library.py` at `e26f271`. Following the inventory principle in [RFC 8493 §2.1.3](https://www.rfc-editor.org/rfc/rfc8493#section-2.1.3), compare actual files with the entire declared payload. For the nested export, recompute the inner JSON digest with the publisher's serialization, check counts, then verify size and SHA-256 under `data/`. A native seal inventories the root. Reject contradictory protection flags, links, duplicates, extra files and incomplete copies. The caller must supply trusted metadata. An embedded digest cannot authenticate the author.

[ConTAM](https://arxiv.org/abs/2411.03923) motivates separating exact and partial overlap. [DataTrove](https://github.com/huggingface/datatrove/blob/main/src/datatrove/pipeline/decont/n_grams.py) and the [LM evaluation harness](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/decontamination.md) use related n-gram methods. Here each body is checked with the existing 12-word rule and no frequency filter. The new attribution API returns matching keys for local joins. The JSONL CLI checks user turns separately, catches task text copied into answers and keeps the existing document-frequency filter on unstructured partial matches. [Unicode normalization](https://www.unicode.org/reports/tr15/) handles canonical equivalents. Hebrew vowel and cantillation mark removal is an additional choice. Audio and license checks require the Python guard.

**Measurements.** Linux Intel Core Ultra 9 275HX, Python 3.12.13, PyTorch 2.14.0+cpu, PyArrow 25.0.1. This check uses no GPU or CUDA. Against `3376873`, correct outcomes rose from 7 to 26 on 26 targeted cases. The revised verifier accepted the 8,029,168-byte export and its restored copy. It rejected all six damaged library copies, including a one-bit mutation. Both ancestor-marker checks passed. The CLI passed all 14 synthetic cases. These are regression tests, with no estimate of general error rates. The original verifier skipped the file reads, so its timing is invalid as a performance baseline.

The real audit recovered 287 and 359 matching turn references from two withdrawn GLM schedules. It found all 825 eligible turns after reassignment to training. No replacement user, session or turn ID matched any of 3,653,558 rows in seven fit and development files. Header-free text still matched in 56 of 1,069 serving turns across 13 of 78 sessions, and in 29,202 of 36,920 chronological decisions across 582 of 595 sessions. Excluding whole matching sessions left 894 serving turns and 40 chronological decisions. The latter gave too few returns to update the calibrator. Body matches can reflect shared commands. A zero identity count alone cannot certify distinct text. The two guard implementations agreed on these counts. The final scan took 495 seconds on a shared CPU.

On Apple M5 Pro, Python 3.12.16 and PyTorch 2.15.0, 87 tests passed and the MLX smoke test was skipped. It passed separately with MLX 0.32.5 on CPU. No model download or new training run was required. [Receipt](benchmarks/receipts/layby_contracts.json) and [reproduction harness](benchmarks/bench_library_contracts.py). The split audit used private traces and exports counts only.

The web receipt table links to the corresponding journal entry. A wide table pushed the journal past the mobile viewport. The grid now lets that column shrink. Keyboard navigation and the audit entry were checked at widths of 390, 1440, 2560 and 5120 pixels.

## 2026-12-15 21:02 UTC · Slice 1 follow-up · Restrictions on measurement receipts

**Finding.** A receipt exported from the library had a training restriction and no held-out examples. After I laid out a local copy in Myron's flat format, the old builder wrote `TRAINABLE` despite the marker. The verifier accepted that contradiction. The separate training guard did block the file. The original library export remained intact.

**Design.** The library records two independent flags. A regular root marker sets `never_train` even when `held_out` remains false. A protected child must retain its own marker for export. The verifier rejects conflicting metadata, following the invalid-on-conflict option in [W3C ODRL §2.10](https://www.w3.org/TR/odrl-model/#conflict). A marker alone cannot count as a payload. A pointer to remote data cannot replace a restored copy. The guard recognizes older tag spellings, while verification requires the canonical spelling.

**Measurement.** On Linux with a Core Ultra 9 275HX, Python 3.12.13 and PyTorch 2.14.0+cpu, the baseline at `602fd6f` passed 6 of 12 targeted checks on the downloaded receipt and disposable copies. The revised builder and verifier passed all 12. The prior 26 cases produced identical outcomes on the same files. These are CPU checks with no GPU or CUDA calls. On the Apple M5 Pro with Python 3.12.16 and PyTorch 2.15.0, 99 tests passed and one MLX check was skipped. [Measurement receipt](benchmarks/receipts/receipt_markers.json) and [benchmark](benchmarks/bench_receipt_markers.py).

---

## 2026-12-16 · Entry 011 — Slice 11 Shipped on `NVIDIA RTX PRO 6000 Blackwell`: Third Architecture Family (`Inkling-2-Mini` `26.4B` Looped MoE / `drinkme` `594B` `Inkling-2-Small`), Strict Data Governance, and Runner/Speech Hardening

### 1. Third Model Family (`Inkling-2` Looped Sparse MoE, `V = 200,058`, `softcap = 30.0`) & `drinkme` `594B` Teacher Dogfooding
Slices 8 and 10 tested dense (`Qwen3-1.7B`, `V = 151,936`) and multimodal VLM (`Gemma-3 12B-IT`, `V = 262,208`) transformers. Slice 11 exercises a third architecture class: **ThinkingMachines `Inkling-2-Mini`** (`thinkingmachines/Inkling-2-Mini`, `Inkling2LoopForConditionalGeneration`, `26.4B` total / `3.4B–5.4B` active parameters, `24` physical blocks where core blocks `6–17` execute `3×` in weight-shared recurrence for `48` effective layer visits, `128` routed softcapped-SwiGLU experts top-`8`, `sconv_kernel_size = 4` short causal depthwise convolutions, block attention residuals, `unpadded_vocab_size = 200,058` / `201,024`, **`final_logit_softcapping = 30.0`**, and `<|content_thinking|>` / `<|content_text|>` control framing).
- **Teacher (`thinkingmachines/Inkling-2-Small`, `594B` total / `17B` active, `48` layers, `384` routed experts):** Quantized end-to-end with `drinkme` (`activation="inkling2"` softcapped-SwiGLU Jacobian over `18,432` experts, `4.1448 bpw` overall / `4.0104 bpw` routed EXL3; [`slice11_drinkme_inkling2_small_teacher.json`](benchmarks/receipts/slice11_drinkme_inkling2_small_teacher.json), `SHA-256: 5fa47fbdf9cc5d342ae0f6aec3bdcb7849c7aa09aa08fbb2c146f0b4822e5b0e`). On `84` held-out dev references (`18,379` tokens / `3,417` assistant tokens), the `4.14 bpw` EXL3 teacher achieved **`kl_nats = 0.011292`**, **`96.62%` top-1 agreement**, **`91.85%` top-128 overlap**, and **`+0.01025` nats** assistant NLL delta against the unquantized reference, then exported **`313` bit-packed Top-128 shards (`559.91 MiB` vs `429.9 GiB` `fp16` logits = `767.82×` compression)** across `1,252` training rows (`1,126,644` positions, `678,302` assistant targets).
- **Corpus & Bilingual Retention (`3,933` Real `gcc`/`objdump` Functions + Held-Out Hebrew):** Compiled `3,933` real `gcc` (`-O1/-O2/-Os`) + `objdump -d -M intel` `x86-64` tasks (`2,125` binary-to-C translations, `1,358` raw-hex syntheses, `450` `rel8` branch drills; `311` near-eval candidates dropped by pre-screen), harvested `49/52` verified on-policy base `Inkling-2-Mini` English + Hebrew replay traces, and added a fifth held-out retention slice (`hebrew_reasoning`, `12` dev + `12` test under `NEVER-TRAIN.txt`, `60` dev / `60` test total knowledge items). Certified `0` exact, `0` `group_id`, and `0` spec/hex shingle collisions via `myron audit-leak --audit-shingle-k 24`.

### 2. Execution & Kernel Catches Promoted into `myron/`
1. **Analytical `logit_softcap` Giant-Vocab Kernels & Thin-QR SVD Anchored `WiSE-FT` (`myron/backends/torch_cuda/kernels/{chunked_head.py,shortlist_kl.py,uld_loss.py}`, `myron/hf.py`):**
   - Added exact $z = c \tanh((h W^\top)/c)$ forward and $\operatorname{sech}^2 = 1 - (z/c)^2$ backward scaling inside the reusable `[C, V]` tile buffer (`< 2e-5` `fp32` gradient parity, zero `[N, V]` autograd allocation), automatic `final_logit_softcapping` detection, nested `.linear` wrapper LoRA injection (`q/k/v/o_proj.linear`, `gate_proj`, `relative_position_bias.linear` = `9,781,248` matched parameters), and Thin-QR SVD rank-`r` weight-space `merge_peft_wise_ft(..., anchor_dir=...)` (`< 1e-5` reconstruction error).
2. **`Inkling-2` MoE `grouped_mm`, 1-Kernel Triton `sconv`, and Hybrid-Cache RL Rollouts (`myron/hf.py`, `myron/recipes/rl_grpo.py`, `run_inkling2_mini_campaign_cuda.py`):**
   - HuggingFace's default Python expert loop ran `128` sequential expert launches × `48` loop visits (`6,144` Python loops/step). Setting `experts_implementation="auto"` activated PyTorch cuBLAS `grouped_mm` (**`44.2×` faster decode, `33.8×` faster train step**), and replacing the 4-tap Python `sconv` loop with a single Triton depthwise kernel cut rollout generation another **`2.7×`**.
   - Fixed `make_hf_kv_rollout_generator` (`myron/recipes/rl_grpo.py`) to enter `model.eval()` inside `try ... finally` and omit `cache_implementation="dynamic"`, allowing hybrid conv + KV caches (`Inkling-2`, `Gemma-3`, `Jamba`) to allocate their native stateful cache during online RL rollouts instead of falling back to quadratic cacheless recomputation.

### 3. Eight-Arm Hardware Measurements on `1× NVIDIA RTX PRO 6000 Blackwell` (`benchmarks/receipts/slice11_inkling2_mini_vs_trl_cuda.json`)
- **Environment:** `1× NVIDIA RTX PRO 6000 Blackwell Server Edition` (`94.97 GiB`, `SM120`, `CUDA 13.2`, `torch 2.15.0+cu132`, `transformers 5.27.1`, `trl 1.20.0`, `peft 0.22.0`). Receipt `SHA-256: bab03ab76383531f0e4fd7d3895af63c6b527db4fadeaffd20c36e8d5eb7c0cf`; all `myron` GPU sandboxes deleted upon verification (`0` active sandboxes, `$0/hr`).

| Arm (`9,781,248` Matched LoRA Params) | Peak VRAM | Train Time (`tok/s`) | Dev MC | Dev 5-Slice (`He`) | Test Trans (`C-eq`) | Test 5-Slice (`cs` / `he` / `logic` / `math` / `fmt`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0_base_inkling2_mini`** | `0.0 GiB` | `0.0 s` | `0.00%` (`100%` trunc) | `88.33%` (`91.7%`) | `0.00%` | `86.67%` (`75.0 / 91.7 / 66.7 / 100 / 100%`) |
| **`1_trl_sft_no_replay`** (`200` steps) | `60.421 GiB` | `1,214.05 s` (`729/s`) | `12.50%` (`25.0%` tr) | `81.67%` (`83.3%`) | **`45.83%`** (`45.8%`) | `75.00%` (`58.3 / 83.3 / 66.7 / 91.7 / 75.0%`, `-11.7 pp`) |
| **`2_trl_sft_replay`** (unweighted replay) | `60.422 GiB` | `1,200.77 s` (`718/s`) | `16.67%` (`33.3%` tr) | `66.67%` (`50.0%`) | `29.17%` (`25.0%`) | `61.67%` (`41.7 / 58.3 / 33.3 / 83.3 / 91.7%`, `-25.0 pp`) |
| **`3_myron_sft`** (`200K` softcap CE + `WiSE-FT`) | `61.355 GiB` | **`1,021.34 s` (`844/s`, `1.18×`)** | `12.50%` (`25.0%` tr) | **`86.67%`** (`83.3%`) | `37.50%` (`37.5%`) | **`88.33%`** (`66.7 / 91.7 / 83.3 / 100 / 100%`, **`+1.7 pp`**) |
| **`4_trl_gkd_whitebox_small`** (`594B → 26.4B`) | **`87.240 GiB` (OOM)** | **CUDA OOM (`1,143.6G` req)** | `0.00%` (OOM) | `0.00%` (OOM) | `0.00%` (OOM) | `0.00%` (Co-resident `594B` BF16 teacher OOM) |
| **`5_myron_topk_kd`** (`767.8×` `drinkme` shards) | **`61.356 GiB` (`+744 KiB`)** | **`1,069.57 s`** (`0G` teacher) | `16.67%` (`33.3%` tr) | `71.67%` (`91.7%`) | `29.17%` (`29.2%`) | `73.33%` (`83.3 / 91.7 / 91.7 / 100 / 0.0%`) |
| **`6_trl_grpo_verifiable`** (`16` silicon steps) | `61.425 GiB` | `1,228.68 s` | `16.67%` (`33.3%` tr) | `65.00%` (`58.3%`) | `29.17%` (`25.0%`) | `65.00%` (`50.0 / 50.0 / 66.7 / 83.3 / 75.0%`, `-21.7 pp`) |
| **`7_myron_full_chained`** (`KD → Nudge+SMPO → DAPO`) | `77.285 GiB` | `5,344.74 s` (Stages B+C+D) | `16.67%` (`33.3%` tr) | **`86.67%` (`100%` He)** | `29.17%` (`29.2%`) | **`85.00%` (`66.7 / 100 / 75.0 / 100 / 83.3%`, `+20.0 pp` vs TRL RL)** |

- **Where `myron` Won & Zero-Dependency `PEFT` Fidelity:**
  - `5_myron_topk_kd` distilled a **`594B` teacher into a `26.4B` student on a single `95 GiB` GPU** with **`+744 KiB` (`0.001 GiB`) extra VRAM** over student-only SFT (where `TRL DistillationTrainer` OOMed at `87.24 GiB`), lifting `Inkling-2-Mini`'s `logic_quant` `66.67% → 91.67%` (`+25.00 pp`) and `cs_systems` `75.00% → 83.33%` (`+8.33 pp`), while `strict_format` dropped to `0.0%` because `teacher_kd_train.jsonl` contained zero JSON-schema replay rows.
  - `3_myron_sft` ran **`1.18×` faster** than `TRL SFTTrainer` (`844` vs `718–729 tok/s`), beat matched-replay `2_trl_sft_replay` by **`+8.33 pp` unseen translation (`+12.50 pp` `gcc -O2` C-equivalence)** and **`+26.66 pp` 5-slice retention (`88.33%` vs `61.67%`)**, and exceeded Base `Inkling-2-Mini` retention (`88.33%` vs `86.67%`).
  - `7_myron_full_chained` recovered `strict_format` (`0.0% → 83.33%`), reached **`100.0%` held-out Hebrew reasoning on both dev and test (`+50.00 pp` over `6_trl_grpo_verifiable`)**, beat `6_trl_grpo_verifiable` by **`+20.00 pp` overall test retention (`85.00%` vs `65.00%`)**, and passed isolated `/tmp` zero-`myron` `peft.PeftModel` verification with **`bf16_same_dtype_max_logit_err = 0.0`, `100.0%` top-1 agreement, and `0` missing-key warnings**.
- **Where the 200-Step Rank-16 Looped-MoE Budget Broke Down:**
  - Unregularized target-only `1_trl_sft_no_replay` reached higher unseen binary-to-C translation (`45.83%` vs `37.50%` in `3_myron_sft` and `29.17%` in replay/KD/RL arms) at the cost of `-11.67 pp` 5-slice forgetting (`strict_format` `100% → 75%`, `cs_systems` `75% → 58.3%`).
  - Unlike dense `Qwen3-1.7B` (`8.33%` dev raw-hex synthesis `pass@1`), **all** `200`-step rank-`16` (`9.78M / 26.4B = 0.037%`) language-attention/gate LoRA arms on `Inkling-2-Mini` scored **`0.0%` unseen 20-vector raw-hex synthesis `pass@1`** (reaching `6.47%–8.99%` partial vector pass rates) and **`0.0%` zero-shot binary Tic-Tac-Toe `pass@5`**. Adapting only shared attention/gate projections without routed-expert LoRA across `3×`-looped core blocks (`6–17`) is sufficient to teach `objdump` disassembly-to-C reverse engineering (`29.2%–45.8%`) while preserving bilingual reasoning (`85.0%–88.3%`), but lacks the byte-table capacity to emit exact `rel8` displacements and ModR/M encodings without an assembler in `200` steps.

### 4. Strict Data Governance (`myron data`) & Multi-Session Runner / Speech Hardening
Alongside Slice 11, sibling dogfood audits exercised `myron`'s contracts, CUDA runner, and non-CausalLM speech & authorship recipes end-to-end (`1,570+` deterministic CPU tests passing, plus isolated Apple MLX and `NVIDIA GB10` / `4× RTX PRO 6000 Blackwell` CUDA checks):
1. **Data Governance, [`scrump`](https://github.com/avifenesh/scrump) Secret Scanning, Sealed Drive Lifecycle, Explicit File Guards & Exact PCM16 Identity / Fragment Overlap (`myron/contracts/{data_governance.py,secret_scan.py,leak_guard.py,pcm_overlap.py}`, `myron/cli.py`, `myron/data.py`):**
   - Shipped `myron data inspect|mark|verify|seal|restore|clean`: thinking-format detection (`<|content_thinking|>`, `<think>`, `reasoning_content`), `EPHEMERAL-DISTILL.txt` lineage on temporary Top-$K$ shards, strict `NEVER-TRAIN.txt` & `held_out` inheritance (rejecting `EPHEMERAL-DISTILL` + `NEVER-TRAIN` conflicts), format-aware secret scanning via [`scrump`](https://github.com/avifenesh/scrump) (`scrump scan --fail-on-hit` unpacking nested `.tar`/`.zst`/`.zip`/SQLite/capture members plus single-process `scrump --records scan --fail-on-hit -` batching over text/JSONL shards without emitting matched values, lazy cryptographic SHA-256 preimage-witness filtering so verified in-package 64-hex file digests under keys such as `"protocols"` pass while unbacked or real 64-hex credentials continue to fail closed, backed by zero-dependency Python regexes when `scrump` is absent), explicit regular-file JSONL row scanning across `.jsonl`/`.ndjson`/`.rows`/`.json`/`.txt`/suffixless inputs with a single shared `HELD_OUT_SPLITS` evaluation vocabulary (`confirmation`, `calibration`, `development`, `evaluation`, `validate`, `reserved`, etc.) enforced uniformly across `data_governance`, `LeakageGuard.audit_rows`, and streamed `jsonl_audit.run_leak_audit` `train_paths` while keeping split-disjoint evaluation controls valid ([`asr_role_cpu.json`](benchmarks/receipts/asr_role_cpu.json): `1,024 / 1,024` vs `798 / 1,024` synthetic protected rows across `4,096` rows, `36/36` conflicting train/eval assignment pairs and `36/36` streamed checks blocked, `7.25 ms` local inspection, no speed claim), bidirectional + one-way `rclone check` before local purge to `SEALED_ON_DRIVE.txt` + `METADATA.tar.zst`, sibling-staged restore verifying pinned `MANIFEST.json` SHA-256 (`84/84` disposable export/rclone/collision checks + `12/12` + `63/63` filename-form checks), disk-ceiling cleanup that never deletes `NEVER-TRAIN` assets, lossless integer `pcm16_md5` + explicit `1/32768`-grid `pcm16_from_normalized(..., channels_first=...)` audio leakage checks (`655,360` exact sample recoveries across mono/stereo synthetic FLAC `libsndfile 1.2.2`, rejecting implicit float truncation, out-of-range integer wrap, empty, and masked inputs while recording malformed `audio_lookup` entries in `invalid_audio_hashes` without discarding declared `audio_md5`/`pcm_md5` hits), and opt-in `pcm16_landmarks` + `pcm16_overlap_offsets` in `myron/contracts/pcm_overlap.py` for joined, padded, or cropped mono `16 kHz` PCM16 recordings (`76/76` independent selector controls, byte-verified `8,000`-frame signed offsets with explicit `UnsupportedPCMOverlap` `"short"`/`"inactive"`/`"dense"`/`"budget"` states; synthetic NumPy `2.4.6` `10 s` source vs `20 s` joined target median `1.72 ms` landmarks and `4.93 ms` pair offsets vs `1.11 ms` whole-clip MD5—protects exact PCM16 sample spans only, not lossy re-encoding, gain scaling, or resampling).
2. **CUDA Runner Restart & Numerical Reliability Guards (`myron/backends/torch_cuda/`):**
   - Atomic per-file `fsync` + `os.replace` checkpoint publication and optional `recipe.resume_identity()` cursor fingerprinting ([`asr_restart_cuda.json`](benchmarks/receipts/asr_restart_cuda.json): `57 µs` per 4-batch stream on `GB10`, bitwise `19 → 64` replay, shuffled stream rejected before restore); per-slice `{score, count, aux}` `log.jsonl` validation telemetry and protected core step telemetry fields (`event`, `step`, `loss`, `lr`, `world_size` isolated from rank-0 recipe metric spreads, preserving colliding keys under `recipe_metrics`); opt-in `Fp32Master` dense `bf16` master-weight wrapper ([`master_weights_cuda.json`](benchmarks/receipts/master_weights_cuda.json)); opt-in `1`-indexed cosine LR + `0.356 ms` on-device FP32 `lerp_` EMA (`"linear"` / `"uniform"` warmup) and opt-in `RunConfig.ema_start_step` delaying host/device EMA accumulation until post-warmup steps ([`update_policy_cuda.json`](benchmarks/receipts/update_policy_cuda.json), [`ema_warmup_cuda.json`](benchmarks/receipts/ema_warmup_cuda.json)); opt-in `torch_strict_optimizer_resume` binding ordered parameter names/shapes/dtypes and group options ([`optimizer_identity_cuda.json`](benchmarks/receipts/optimizer_identity_cuda.json): `0.854 ms` for `655` tensors); opt-in `torch_strict_partial_resume` binding tensor roles, tied aliases, persistent buffers, and frozen base parameter bytes before any `save_trainable_only` restore while checking per-device half-open physical byte spans so disjoint packed allocations such as flattened two-layer cuDNN `nn.LSTM(16, 16, 2)` (`17,408`-byte buffer on synthetic `NVIDIA GB10` `Torch 2.14.1+cu130` / `cuDNN 92400`: `17,608 / 17,408 / 8,704` saved bytes across full, external-frozen, and first-layer-frozen round-trips in `35,840` peak tensor bytes) resume bit-exact while real, interleaved-stride, and cross-storage-base overlaps fail closed ([`partial_resume_cpu.json`](benchmarks/receipts/partial_resume_cpu.json): 1-thread FP32 synthetic `32 MiB` frozen + `131,072` trainable capture `15.510 ms`, strict export `15.702 ms` vs ordinary partial export `0.052 ms`, payload check `0.101 ms`—explicit host scan cost on unsharded trusted checkpoints, no GPU speed claim); multi-rank distributed stream-exhaustion coordination failing all ranks before gradient `all_reduce` on empty or exhausted one-shot iterators; opt-in `torch_preserve_module_modes` keeping frozen sub-blocks in `.eval()` ([`module_mode_cuda.json`](benchmarks/receipts/module_mode_cuda.json)); opt-in post-reduction finite loss/grad-norm guard ([`finite_update_cuda.json`](benchmarks/receipts/finite_update_cuda.json): `+0.008 ms` clipped); opt-in per-rank RNG state recovery under uneven sequence shapes ([`rank_rng_cuda.json`](benchmarks/receipts/rank_rng_cuda.json)); standalone `ENOSPC` checkpoint/log skew `recovery_audit` ([`recovery_audit_cpu.json`](benchmarks/receipts/recovery_audit_cpu.json)); and optimizer-free `probe_backward` ([`backward_probe_cuda.json`](benchmarks/receipts/backward_probe_cuda.json): `+512 B` over direct eager backward).
3. **Synthetic-Verified Speech & Bounded RNN-T Primitives (`myron/recipes/asr_*.py`, `myron/asr_transducer_*.py`):**
   - **Disentangled Signature, Routed Multi-Author Likelihood & Sequential MTP Verifier Recipes (`myron/recipes/{orthogonal_signature.py,signature_batching.py,signature_varlen.py,routed_likelihood.py,routed_mtp.py}`):** Added `OrthogonalSignatureRecipe` (`MultiDepthSpanReadout` FP32 multi-depth + positional-thirds + learned-attention pooling with `OrthogonalSignatureHead`: orthogonal `u_sig ⊥ u_prompt` subspace projection, Gram/cross-covariance + GRL invariance, Sub-Center ArcFace, sibling-boosted SupCon, damped Sinkhorn, and prompt-similarity repulsion, plus opt-in `SignatureBatching` backbone-only BF16 autocast, exact within-minibatch DP length chunking/restoration before pairwise losses, and `packed_qwen3=True` isolated `torch.nn.attention.varlen` via per-call Hugging Face `ALL_ATTENTION_FUNCTIONS`; [`signature_batching_wrx.json`](benchmarks/receipts/signature_batching_wrx.json) on synthetic `4× RTX PRO 6000 Blackwell Max-Q`, `torch 2.15.0+cu132`, `transformers 5.27.1`, `peft 0.22.0`, `W = 320`, synchronized zero-LR full step: on skewed synthetic lengths `deberta-v3-large` `B = 32/rank` ran **`2.245×` faster (`572.16 → 254.86 ms`, `52.29 → 24.23 GiB`, `grad_cos = 0.999945`)** with BF16 + 3 chunks and `Qwen3-Embedding-4B` LoRA-32 `B = 24/rank` ran **`2.685×` faster (`1,120.94 → 417.45 ms`, `73.06 → 31.48 GiB`, `grad_cos = 0.999987`, `other_row_max_abs = 0.0`)** with BF16 + `varlen_attn`, whereas on uniform lengths packing/chunking automatically fall back to dense BF16 at **`1.452×`** and **`1.183×`** with `packed_native` at `0.999×`, and `packed_qwen3` refuses gradient checkpointing or attention dropout), `RoutedLikelihoodRecipe` (`RoutedAuthorCausalLM` wrapping any CausalLM trunk with $K$ virtual author prefixes, shared-$A$ / $K$-routed-$B$ `bmm` LoRA, activation-checkpointing route preservation, tiled per-token log-probabilities, length-normalized sibling contrastive LLR margin, and opt-in `training_head="precompute" | "recompute"` bounded frozen-head derivatives; [`routed_likelihood_wrx.json`](benchmarks/receipts/routed_likelihood_wrx.json) on deterministic synthetic `4× RTX PRO 6000 Blackwell Max-Q`, `Qwen3-4B-Base`, `B = 16/rank`, `334.2M` trainable, `CUBLAS_WORKSPACE_CONFIG=:4096:8`: `training_head="precompute"` + FP32 adapters + 8-layer checkpointing fits `width = 288` in `79.76 GiB` where `fp32_standard_cp8` OOMs, running **`1.333×` faster (`1,212.27 → 909.64 ms`)** at `width = 152` and **`1.319×` faster (`2,201.04 → 1,668.92 ms`)** at `width = 288` with **`0.0` loss error** and **`grad_cos >= 0.99992`**, whereas opt-in `adapter_bf16=True` reaches up to `1.881×` at `cp0` but drops `width = 288` gradient cosine to `0.9598` and is not recommended as default), and `RoutedMTPRecipe` (5-hook `TaskRecipe` over a frozen `bf16`/`fp16` multi-depth CausalLM trunk + FP32-master $K$-author sequential Multi-Token Prediction speculative verifier across horizons $t+1\dots t+4$ with prompt-cluster demeaned confidence fusion, `chunked_token_logprobs` biasless training recomputation, and opt-in `fused_accept_stats=True` Triton `selected_logprobs` inference scoring; [`mtp_chunked_wrx.json`](benchmarks/receipts/mtp_chunked_wrx.json) on synthetic `RTX PRO 6000 Blackwell Max-Q`, `BF16`, `H = 2,560`, `V = 151,936`, `16,384` tokens, `tile = 512`: cuts forward+backward peak allocation **`6.59×` from `11.102 → 1.684 GiB`** with **`0.0` `logp` and `dh` max abs error**, trading `18%` fully dense throughput (`58.4k` vs `71.3k tok/s`) for backward tile recomputation while running **`1.30×` faster (`58.7k` vs `45.1k` valid `tok/s` in `1.655 GiB`)** at `62.5%` valid tokens via padding skip, and running `B = 16, T = 512, K = 4, M = 4` synthetic 3-step AdamW in `38.08 GiB`; [`selected_logprobs_wrx.json`](benchmarks/receipts/selected_logprobs_wrx.json) on synthetic `RTX PRO 6000 Blackwell Max-Q`, `triton 3.9.0`, `512 × 151,936 × 2,560`: max-subtracted Triton reduction with deterministic first-index `argmax` runs **`1.77×` vs eager / `1.17×` vs `F.log_softmax` in FP16 (`3.38 / 2.23 → 1.91 ms`)** and **`1.81×` vs eager / `1.56×` vs `F.log_softmax` in BF16 (`3.30 / 2.84 → 1.83 ms`)**, cutting peak delta **`4.11×` (`741.9 → 180.4 MiB`)** with **`0` argmax flips** and **`max_logp_error <= 1.91e-6`**, while `backend="auto"` retains the `F.log_softmax` fallback on small tiles `rows < 64` or `vocab < 32,768`; complements Apple Cut Cross-Entropy, arXiv:2411.09009, and Liger).
   - Added differentiable listwise N-best expected-word-edit risk with opt-in position-scoped reference word-network DP and opt-in `exact_alternatives=True` whole-phrase-only jumps (`WordReference` / `WordAlternatives`, [`asr_nbest_cuda.json`](benchmarks/receipts/asr_nbest_cuda.json): `9.51e-9` loss / `1.79e-9` grad gap; [`asr_word_alternatives_cpu.json`](benchmarks/receipts/asr_word_alternatives_cpu.json): `10` hypotheses × `9` binary spans reuse `0.72 ms` vs pre-expanded Python `164.4 ms`, `48` binary spans `16.03 ms` without enumeration, matching `1,728` exhaustive `RapidFuzz` checks while compiled `RapidFuzz` beats pure-Python network DP on small enumerations; [`asr_exact_alternatives_cpu.json`](benchmarks/receipts/asr_exact_alternatives_cpu.json): `10` hypotheses literal / exact / network `0.126 / 0.203 / 0.232 ms` at `9` binary spans and `2.707 / 4.314 / 5.045 ms` at `48` spans, charging `2` edits instead of `1` on silence or unrelated 1-word hypotheses against a 2-word→1-word compound alternative; and read-only `summarize_nbest_supervision` in [`asr_nbest_supervision_cpu.json`](benchmarks/receipts/asr_nbest_supervision_cpu.json): `4,096 × 5` single `1.346 ms` / paired `3.067 ms` vs checked scalar `6.110 ms` on 1 CPU thread across `2,916` generated lists, auditing eligible choices, active cost spread, oracle headroom, and changes modulo per-row additive constants, paired with multi-mask `OpportunityRow` / `summarize_opportunities` in `myron/recipes/asr_opportunity.py` and [`asr_opportunity_cpu.json`](benchmarks/receipts/asr_opportunity_cpu.json): `4,096` rows / `1,024` groups / `3` masks median `15.37 ms` vs `25.33 ms` set-based reference scan on `arm64` Python `3.12.16` across `2,916` enumerated cases, separating available, strictly improving, forced, and tied sentence-optimal target repairs and regression risks with distinct recording-group support as integer feasibility preflights without gradient, model-score, or WER guarantees), sparse top-$K$ + reference ASR decoder distillation ([`asr_distill_cuda.json`](benchmarks/receipts/asr_distill_cuda.json): `961.6 MB → 78.2 MB` student incremental VRAM, `42.0 → 68.9 ms` memory-for-time tradeoff), grouped speech sequence preference scoring ([`asr_sequence_cuda.json`](benchmarks/receipts/asr_sequence_cuda.json): `835.8 MB → 70.2 MB`, `43.2 → 69.5 ms`), inference-only tiled tie-aware aligned-token evidence (`asr_token_evidence` in `myron/recipes/asr_token_evidence.py` and [`asr_token_evidence_gb10.json`](benchmarks/receipts/asr_token_evidence_gb10.json) on synthetic `NVIDIA GB10`, `CUDA 13.0`, `torch 2.14.1+cu130`, `D = 1,280`, `V = 50,258`, `BF16`, `tile = 64`: reports FP32 `log_probs`, target-minus-max `gap`, and uncentered 1-based `[best_rank, worst_rank]` intervals isolating top-$k$ cutoff ties; `512` positions cuts peak extra allocation **`269.95 → 33.77 MiB`** trading `7.76 → 10.68 ms` synchronized wall time and `8` positions `4.22 → 4.22 MiB` / `0.69 → 0.90 ms`, with `0` rank mismatches vs independent FP64 sort and `<= 1.79e-6` nats), post-decoding fixed-width beam ancestry auditing (`BeamStep` / `trace_reference` in `myron/recipes/asr_beam_trace.py` and [`asr_beam_trace_cpu.json`](benchmarks/receipts/asr_beam_trace_cpu.json): separates `"not_shortlisted"`, `"pruned"`, `"post_eot"`, `"horizon"`, and `"survived"` outcomes with `0` disagreements across `38,280` exhaustive small traces; `50` synthetic `190`-step width-`5` traces on `arm64` Python `3.12.16` run in `5.77 ms` / `4,432 B` peak vs `8.98 ms` / `23,456 B` full path reconstruction, prebuilt immutable traces excluding capture and model costs; cf. Wiseman & Rush EMNLP 2016 `D16-1137`, Zeyer et al. Interspeech 2018), partial-reference paired transcript error bounds (`TranscriptPair` / `paired_error_bounds` in `myron/recipes/asr_pair_bounds.py` and [`asr_pair_bounds_cpu.json`](benchmarks/receipts/asr_pair_bounds_cpu.json): bounds baseline-minus-trial `word_edits` and sequence `mismatch` via $|d(b, r) - d(t, r)| \le d(b, t)$, matching all `6,750` exhaustive completions and recovering exact `-454` edit / `-27` mismatch savings across `4,096` synthetic rows / `512` groups from labels on the `1,024` differing rows alone in `21.54 ms` / `238.2 KiB` peak vs `21.47 ms` complete; finite-panel paired differences only—absolute WER, reference denominators, and generalization require full human references), bounded intra-utterance RNN-T loss with optional `accumulate_feature_grads_fp32=True`, fused Triton edge normalization, exact FP64 Triton wavefront alignment, pooled microbatch/rank `asr_transducer_accumulation_scales`, and `plan_asr_transducer_batches` ([`asr_transducer_cuda.json`](benchmarks/receipts/asr_transducer_cuda.json), [`asr_transducer_batches_cuda.json`](benchmarks/receipts/asr_transducer_batches_cuda.json)), plus `torch`-free NumPy `asr_transducer_logprob`, batched time-synchronous `asr_transducer_beam_search` with explicit `omitted_logprob` accounting and opt-in `early_stop=True` intra-frame depth pruning, and per-utterance bounded `TransducerStateScorer` prefix-state caching with optional `batch_step` and `fingerprint` scalar-parity verification ([`asr_transducer_scores_cpu.json`](benchmarks/receipts/asr_transducer_scores_cpu.json), [`asr_transducer_search_cpu.json`](benchmarks/receipts/asr_transducer_search_cpu.json): `1.78e-15` max error across `269` exhaustive candidates; [`asr_transducer_stop_cpu.json`](benchmarks/receipts/asr_transducer_stop_cpu.json): `20 × 13,088` `B=4, K=10` cut callback calls `200 → 36`, joint rows `797 → 141`, and search time `107.27 → 17.24 ms` on Apple CPU / `114.42 → 18.59 ms` on `GB10` CPU with exact survivor bits and `1.60e-16` max omitted-log gap, while tiny masked ties `0.0306 → 0.0323 ms` and `forced_only` `0.704 → 0.718 ms` add minor check overhead; [`asr_transducer_state_cpu.json`](benchmarks/receipts/asr_transducer_state_cpu.json): `20 × 13,088` `B=4, K=10` cut 64-lane integer predictor transitions `6,933 → 721` full / `1,419 → 169` stopped with `43` / `38` peak retained states, `92.76` & `26.82 ms` vs `91.98` & `26.75 ms` direct hand cache on Apple CPU and `106.62` & `30.64 ms` vs `105.73` & `30.39 ms` on `GB10` CPU; and `TransducerJoint` in [`asr_transducer_joint_cpu.json`](benchmarks/receipts/asr_transducer_joint_cpu.json): `13,088` labels, short `129`-row path manual / scalar / byte-checked `10.67 / 10.75 / 11.27 ms` and full `637`-row path `52.54 / 54.12 / 55.78 ms`—an opt-in correctness verification cost running both scalar and batched evaluations on observed requests; neural forward costs excluded). All committed speech receipts use synthetic tensors only; numerical parity holds at fixed projection tile width (different BF16 projection tilings can shift zero-moment AdamW step directions despite matching first-order gradients within `bf16` tolerance).

## 2026-12-16 21:17 Jerusalem · Slice 2 follow-up · Qwen classification on a single 40 GB A100

I tested whether a frozen 27B dense model or a 35B MoE could backpropagate through the full text trunk at rank 16. [QLoRA](https://arxiv.org/abs/2305.14314) and [PEFT](https://huggingface.co/docs/peft/developer_guides/quantization) separate frozen weights from the trainable update. A linear-only replacement misses 60 GiB in the Qwen4 expert banks. drinkme packs their 3-D matrices and computes input gradients through them. Myron owns the [recipe](experiments/qwen_style/README.md), zero-init parity, split audit, FP32 head, validation, training and restore. The head pools nonpadding hidden states without an LM loss.

I used one A100-SXM4-40GB, PyTorch 2.15.0+cu132, Triton 3.9.0, Transformers 5.27.1, PEFT 0.22.0 and fla-core 0.6.1. At microbatch one and 512 / 1,024 / 2,048 tokens, [Qwen3.8](benchmarks/receipts/qwen_style/q38-a100-local-encode.jsonl) measured 422 / 810 / 919 training tokens/s at 34.55 / 35.04 / 36.03 GiB. [Qwen4](benchmarks/receipts/qwen_style/q4-a100-local-encode.jsonl) measured 73 / 97 / 172 at 36.22 / 36.94 / 38.58 GiB. These are medians of five and three optimizer steps respectively after two warmups per shape. Every adapter and head tensor had a finite nonzero gradient on step two (162 and 102 tensors). Both restored identical logits at 512. These are throughput checks, not convergence runs.

The first Qwen4 forward failed at the FP32/BF16 expert boundary. The next attempt exhausted memory during [FLA](https://github.com/fla-org/flash-linear-attention) backward autotuning. The successful run used a 32 × 64 WY tile, four warps, two stages and expandable allocator segments. [Output and the five input gradients](benchmarks/receipts/qwen_style/a100-gated-delta.json) stayed within 0.49% relative L2 of FP32 recurrence on both the full-run stack and PyTorch 2.14.1+cu126 with Triton 3.8.0. I tested the latter stack on the A100, not inside Colab.

Independent GPU encodes changed 130,535 bytes across the 64 Qwen3.8 decoder files. Replaying the A100 encoder reproduced all 64 digests. The [exact W8 pack](benchmarks/receipts/qwen_style/q38-a100.json) on an RTX 5090 Laptop had KL 0.00024133, 99.18% top-1 agreement and 99.08% top-128 overlap versus BF16 on 18,432 positions. W8 reduced KL on all 36 windows versus the [L4 layout](benchmarks/receipts/qwen_style/q38-l4.json). The [min/max control](benchmarks/receipts/qwen_style/q38-a100-minmax.json) slightly improved KL and top-5 over fitted W8 but lost four top-1 matches. All three and BF16 got 20/36 on the frozen mean-centroid probe. The [input audit](benchmarks/receipts/qwen_style/panel-audit.json) found one shared passage beyond token 2,048. Removing the unused suffix left all 108 tokenized inputs identical at every tested length. The [fresh-process CLI replay](benchmarks/receipts/qwen_style/q38-l4-cli-reload.json) checked labels and the confusion matrix on two examples. Physical L4 and downstream task accuracy remain open.

## 2026-12-16 21:31 Jerusalem · Slice 2 follow-up · Qwen4 checkpoint fidelity and the L4 ceiling

I compared the [stored W8 expert banks](benchmarks/receipts/qwen_style/q4-a100.json) with the original BF16 model, [W4](benchmarks/receipts/qwen_style/q4-l4.json) and [min/max W8](benchmarks/receipts/qwen_style/q4-a100-minmax.json) on an RTX 5090 Laptop, PyTorch 2.15.0+cu132. Each model chose its own routes. All 40 W8 files reproduced the separate A100 fingerprint pass. The streamed evaluator now retains each block’s output dtype when a hyper-connection promotes the residual to FP32. I scored the stored files with that change, rather than using the earlier on-device encoding.

Over 18,432 held-out positions W8 reduced KL from 0.08291 with W4 to 0.02566. Top-1 agreement rose from 86.21% to 92.12%, top-128 overlap from 85.03% to 91.77%. Min/max W8 scored 92.40% top-1 with 0.02580 KL. The fitted W8 mean-pooled features had 0.999704 cosine and matched all 36 BF16 centroid predictions, 21 correct. These results measure frozen feature drift, not a trained classifier’s accuracy.

On [GB10, PyTorch 2.14.0+cu130](benchmarks/receipts/qwen_style/q4-l4-layout-gb10.jsonl), the W4 profile passed all 102 gradients and exact adapter restoration. Peak allocation was 20.35 / 21.06 / 22.71 GiB at 512 / 1,024 / 2,048 tokens. The last shape exceeds a 22.5 GiB budget even before driver overhead. I also [reloaded every W8 block on CPU](benchmarks/receipts/qwen_style/q4-pack-cpu.json) with the notebook dependencies, checked boundary and repeated rows of the 128-part n-gram table and restored all 18 labels. The partial runner state held 20,136,288 bytes, including 280 bytes of persistent indexing buffers.

## 2026-12-16 22:15 Jerusalem · Slice 2 follow-up · Single-GPU L4 and A100 18-way QLoRA: 3-D MoE experts, packed varlen attention and stylistic head

I compared Myron (`load_hf_signature_classifier` in [`myron/adapters/moe_qlora.py`](myron/adapters/moe_qlora.py)) against `Transformers 5.27.1 + BitsAndBytes 0.51.0 + PEFT 0.22.0` on a physical **NVIDIA L4** (`22.036 GiB`, [`single_gpu_moe_qlora_l4.json`](benchmarks/receipts/single_gpu_moe_qlora_l4.json), `SHA-256: 0cf65c943a64186ba102e54420e9786da2c2b443823e6ca3aa6c3c144df7026f`) and a physical **NVIDIA A100-SXM4-40GB** (`39.494 GiB`, [`single_gpu_moe_qlora_a100.json`](benchmarks/receipts/single_gpu_moe_qlora_a100.json), `SHA-256: 34b7fe53df71322fcc0b9302323d0696ccc50fa4273cb44d8b22aa30a3b0fd41`), running PyTorch `2.15.0+cu132`, rank-`16` QLoRA / BF16 LoRA, and an 18-way head across `512`, `1,024` and `2,048` tokens (synthetic token IDs only, timed across forward, loss, backward, gradient clipping and fused AdamW after warmup).

Two failures surfaced immediately in the standard HuggingFace stack on sparse MoEs (`allenai/OLMoE-1B-7B-0125` and `Qwen/Qwen3-30B-A3B-Base`). First, `Transformers 5.27.1` stores routed experts as fused 3-D `nn.Parameter` tensors (`mlp.experts.gate_up_proj` and `down_proj`) rather than `nn.Linear` submodules. `BitsAndBytesConfig(load_in_4bit=True)` quantizes only the 2-D attention projections (`0.125 GiB` on `OLMoE-1B-7B`, ~4% of the model) and leaves 96% of the weights in BF16 (`12.0 GiB` on `OLMoE-1B-7B`, `54.0 GiB` on `Qwen3-30B-A3B`); `peft.prepare_model_for_kbit_training` then upcasts every non-4-bit tensor to FP32, inflating `OLMoE-1B-7B` "4-bit QLoRA" to `24.537 GiB` static VRAM (`32.773 GiB` peak at `2,048` tokens) so it crashes with CUDA OOM during load on the `22.04 GiB` L4, while `Qwen3-30B-A3B` cannot load on either card. Second, `AutoModelForSequenceClassification` rejects `OlmoeConfig`, and padded `[B, T]` attention wastes FLOPs and activation memory on variable-length 512–2,048 excerpts while last-token pooling overfits prompt prefixes.

I built `QuantizedLinear4bit` and `MoeExpertsLoRA` (`_PackedExpertBank4bit`) to stream safetensors shards directly onto a meta skeleton (supporting both v4 per-expert keys and v5 fused 3-D expert tensors without materializing full BF16 weights in host RAM), double-quantize all routed experts in 4-bit NF4 while keeping `.gate` routers unquantized and excluded from LoRA, route tokens via `torch.argsort(..., stable=True)` + `torch.bincount` with single-expert on-demand dequantization (`~6 MiB` workspace) and FP32-master per-expert rank-16 LoRA, run zero-pad causal `packed_varlen_states` compatible with non-reentrant activation checkpointing plus forward-hook `selective_trunk_states` (capturing only the 6 readout depths instead of all $L+1$ hidden states), and verify `bitsandbytes` `quant_state` digests in `PartialResume` (`torch_strict_partial_resume=True`).

| Hardware & Model (`rank = 16`, 18 classes) | `HF + PEFT QLoRA-16` (`512 / 1,024 / 2,048` ms · `2,048` GiB) | `Myron NF4 QLoRA-16 Varlen` (`512 / 1,024 / 2,048` ms · `2,048` GiB) | `Myron BF16 LoRA-16 Varlen` (`512 / 1,024 / 2,048` ms · `2,048` GiB) | Measured Result & Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`L4 22.04 GiB` · `Qwen3-Embedding-4B`** (`B = 8`, skewed) | `5,348 / 11,518 / 26,058 ms` · `15.03 GiB` | **`1,890 / 4,116 / 8,531 ms` · `6.78 GiB`** | **`1,775 / 3,981 / 8,411 ms` · `11.83 GiB`** | **`2.83× / 2.80× / 3.05×` faster** (`3.10×` in BF16), **`-8.25 GiB`** at `2,048` (`1.23×` on uniform `1,024`). |
| **`L4 22.04 GiB` · `OLMoE-1B-7B`** (`64`e top-`8`, `B = 8`) | **CUDA OOM at load (`> 22.04 GiB`)** | **`5,583 / 6,088 / 7,372 ms` · `8.01 GiB`** | **`4,183 / 4,610 / 5,891 ms` · `17.29 GiB`** | Trains all `64` experts + attn (`138.0M` FP32 params) in `8.01 GiB` where HF PEFT fails to load. |
| **`L4 22.04 GiB` · `Qwen3-30B-A3B`** (`128`e top-`8`, `B = 4`) | Refused (`54.0 GiB` BF16 experts) | Loads in `17.43 GiB`; **OOM at `B = 4` (`21.46 GiB`)** | Exceeds `22.04 GiB` | `658.9M` all-expert FP32 LoRA params + grads + AdamW exceed `22.04 GiB` by `16–20 MiB` at `B = 4`. |
| **`A100 40 GB` · `Qwen3-Embedding-4B`** (`B = 8`, skewed) | `1,182 / 2,433 / 5,411 ms` · `15.03 GiB` | **`866 / 1,038 / 1,962 ms` · `6.78 GiB`** | **`755 / 1,008 / 1,931 ms` · `11.83 GiB`** | **`1.37× / 2.34× / 2.76×` faster** (`2.80×` in BF16, `4,337` valid `tok/s` at `2,048`; `1.15×` uniform `1,024`). |
| **`A100 40 GB` · `OLMoE-1B-7B`** (`64`e top-`8`, `B = 8`) | `3,573 / 4,149 / 5,792 ms` · `32.77 GiB` (`4.2M` attn-only) | `6,064 / 6,620 / 8,101 ms` · **`8.00 GiB`** (`138.0M` all-expert) | `5,256 / 5,500 / 6,024 ms` · **`17.29 GiB`** (`138.0M` all-expert) | **`4.10×` lower peak VRAM**, but `0.715×` (`0.961×` BF16) step speed vs unquantized FP32 `_grouped_mm`. |
| **`A100 40 GB` · `Qwen3-30B-A3B`** (`128`e top-`8`, `B = 4`) | Refused (`54.0 GiB` BF16 experts) | **`24,625 / 26,030 / 29,211 ms` · `26.10 GiB`** (`658.9M` all-expert) | Exceeds `39.49 GiB` | Stream-loads in `< 1 GiB` host RAM and trains all `6,144` experts up to `2,048` tokens on one 40 GB A100. |

Where the per-expert NF4 loop slows down: on `A100 40 GB` where `OLMoE-1B-7B`'s `32.77 GiB` unquantized footprint fits, calling `bitsandbytes` NF4 dequantization per active expert inside Python during forward and checkpoint recomputation (`8.10 s` at `2,048`, adapting `138.0M` parameters) is slower than HF PEFT's unquantized FP32 `_grouped_mm` (`5.79 s`, adapting `4.23M` attention-only parameters). When `12–18 GiB` is available on L4 or A100, native **BF16 LoRA-16 + `packed_varlen`** on `Qwen3-Embedding-4B` (`11.83 GiB`, `4,337` valid `tok/s` on A100 / `995` valid `tok/s` on L4) or `OLMoE-1B-7B` (`17.29 GiB`) avoids 4-bit dequantization completely; for `27B–35B` models on one 40 GB A100, [`myron train-style`](experiments/qwen_style/README.md) uses `drinkme`'s grouped W8 Triton kernels instead of per-expert Python NF4 loops. On a 24-step synthetic 18-author prompt-shortcut probe (`85%` prompt confound, tested on prompt-swapped sequences), `MultiDepthSpanReadout` + `OrthogonalSignatureHead` on `OLMoE-1B-7B` scored `100.0%` on A100 (vs `98.61%` for HF PEFT last-token `SeqCls`) and `99.31%` on L4 (where HF PEFT OOMed), and deterministic `2 + 2`-step CUDA QLoRA `torch_strict_partial_resume=True` restarts matched uninterrupted weights with `0.0` max parameter difference on both GPUs.

## 2026-12-16 23:54 Jerusalem · Slice 2 follow-up · Do the public W8 downloads train?

The earlier A100 runs encoded the base weights on the same machine. I wanted to know whether a fresh download of each [published W8 pack](benchmarks/receipts/qwen_style/README.md) trains and restores the same way. `myron train-style --verify-updates` checks the learning rates, a finite nonzero gradient on every adapter and head tensor, an actual FP32 update on each of them, and the frozen weight hashes before and after training. PEFT initializes the LoRA B factor to zero, so the gradient check runs on step two. `python -m myron.recipes.qwen_style.verify` then starts a new process, restores the adapter and head, and compares the SHA-256 of every validation logit.

The workload was the same for both models: 72 training excerpts of 512 tokens from the 18-author panel, microbatch 1, accumulation 8, rank 16, nine optimizer steps, seed 42, adapter learning rate 1e-4 and head learning rate 5e-4, then 36 validation rows. Both runs used PEFT 0.22.0, Triton 3.8.0, fla-core 0.6.1 and Transformers 5.27.1.

[Qwen3.8](benchmarks/receipts/qwen_style/q38-a100-public/run.json), pack revision `8f85c81`, ran on one A100-SXM4-40GB with driver 595.112.07, CUDA 12.6 and PyTorch 2.14.1+cu126. All 162 gradients passed, the frozen weights were unchanged and the [replay](benchmarks/receipts/qwen_style/q38-a100-public/replay.json) reproduced the logits exactly. Peak allocation was 34.31 GiB. Training took 326.8 s, including cold Triton compilation.

[Qwen4](benchmarks/receipts/qwen_style/q4-gb10-public/run.json), pack revision `b418ccb`, ran on a GB10 (DGX Spark) with driver 580.196.07, CUDA 13.0 and PyTorch 2.14.0+cu130. All 102 gradients passed. The frozen weights and the 41.98 GB host table were unchanged, and the [replay](benchmarks/receipts/qwen_style/q4-gb10-public/replay.json) reproduced the logits exactly. Peak allocation was 36.28 GiB. Training took 172.0 s. The whole check took 6 min 42 s, including loading, hashing and the replay.

The Qwen4 row is a GB10 result. The same commands from the public pack on the A100 hit the job's 1,192 s limit (exit 124) before they wrote a result. The log was not kept, so I can't say what was slow. Qwen4 has trained on an A100 from weights encoded on that machine (the 21:17 entry), so the open item is the public download on an A100. The two runs used different hardware and PyTorch builds. They are not a speed comparison.

The check shows that training runs end to end from the download. It does not show a useful classifier. Probe cross-entropy on 18 training examples, one per class, fell from 3.051 to 1.467 for Qwen3.8 and from 3.021 to 1.810 for Qwen4. With LoRA disabled and the trained head kept, it was 1.492 and 1.843, so after nine steps the head accounts for almost all of the drop. Validation accuracy was 11/36 (macro-F1 0.280) for Qwen3.8 and 15/36 (0.304) for Qwen4, where a uniform guess gets 2/36. Thirty-six rows are too few to rank the two models.

## 2026-12-17 01:12 Jerusalem · Slice 2 follow-up · Qwen4 from the public pack on an A100

The earlier Qwen4 job on the A100 stopped at its 1,192 s limit without a result or a log. I reran the same commands from the same pinned pack (revision `b418ccb`) on one A100-SXM4-40GB with 11 vCPUs and 70 GiB of RAM: driver 595.112.07, CUDA 12.6, PyTorch 2.14.1+cu126, PEFT 0.22.0, Triton 3.8.0, fla-core 0.6.1 and Transformers 5.27.1. The layers stayed on `/data`, a 9p network filesystem without a page cache. The 41.98 GB n-gram table went to tmpfs. A sampler recorded free memory, GPU memory and use, and bytes read every 10 s.

[It passed](benchmarks/receipts/qwen_style/q4-a100-public/run.json). All 102 gradients were finite and nonzero on step two, the frozen weights and host table were unchanged, and a fresh process reproduced every validation logit. Peak allocation was 36.24 GiB. The frozen-weight hash and the host-table hash match the [GB10 run](benchmarks/receipts/qwen_style/q4-gb10-public/run.json) byte for byte, so both machines trained from identical frozen state. Probe cross-entropy fell from 3.027 to 1.814 (1.849 with LoRA disabled). Validation was 15/36, macro-F1 0.307, against 15/36 and 0.304 on the GB10.

The whole check took 22 min 30 s. The [timeline](benchmarks/receipts/qwen_style/q4-a100-public/sampler.log) splits the 1,052 s training process into about 5 min reading 80 GB, about 6 min before the first step with the GPU idle and no file reads, 174 s of optimizer steps including cold Triton compilation, and about 4 min for the second frozen-state hash and export. The replay process took 294 s. A single 16 MiB-block read from `/data` ran at 434 MB/s, so the reads alone don't explain the time; most of it is hashing every frozen byte before and after training, which `--verify-updates` asks for. The earlier job had 19 min 52 s left; this run needed 22 min 30 s. On the GB10 with local NVMe the same check took 6 min 42 s.

So the failure was a time budget, not a defect in the pack or the recipe. The 6 minutes of single-threaded hashing before the first step is the obvious next target if this check moves into routine runs. I haven't changed it.

## 2026-12-17 01:53 Jerusalem · Slice 11 follow-up · Opt-in signature terms and a healed drafter recipe

The NTL authorship session handed back `de1035f`. Its gates passed, but it changed behaviour for existing users. The classifier head always gained an `adv_prompt_to_writer` layer, so checkpoints saved earlier failed the strict reload in `load_signature_pretrained`. The loss also added a writer-adversarial term and a different sibling push by default. I sent it back. The rebased `b278019` makes every new term opt-in. I checked it against the `8b865ce` code rather than a copy of its formula: over five seeds the default loss and every gradient were bit-identical, and a default head has the old state_dict keys. `healed_drafter.py` adds group-64 INT4 and per-row INT8 drafter layers with FP32 LoRA healing, tested only on tiny synthetic models. No speed or accuracy claim until the Blackwell receipts arrive.

From the same session, `ba5344f` fixes `DistContext` broadcasts of non-contiguous parameters (transposed ByT5 weights under NCCL). Its Gloo test passed without the fix, because Gloo accepts non-contiguous tensors; `fd3ada0` makes the test reject them as NCCL does.

## 2026-12-17 02:30 Jerusalem · Slice 2 follow-up · Faster frozen-state checks in --verify-updates

The A100 check spent about 6 minutes before its first optimizer step with the GPU idle. I loaded the Qwen4 classifier once on the same A100 (11 vCPUs, PyTorch 2.14.1+cu126) and timed each part. The first 18-example probe pass took 121.8 s, nearly all cold Triton compilation (the second took 6.3 s). `PartialResume.capture` of the frozen weights took 121.9 s, and the 41.98 GB host-table digest took 122.3 s. All three ran one after another on one thread.

`PartialResume` stores one SHA-256 per frozen tensor and hashes that list, so the tensors can be hashed in any order. `capture` now hashes them on up to 8 threads; hashlib and the device-to-host copies release the GIL. [On the same loaded model](benchmarks/receipts/qwen_style/q4-a100-parallel-hash/hash_bench.json) the old code, the new code with one worker and the new code with eight workers gave the same identity as the earlier receipt, in 121.9 s, 121.9 s and 19.9 s. Larger copy blocks alone (4 to 16 MiB) changed nothing. The host-table digest is a single stream, and parallel chunks would change its value and break comparison with earlier receipts. Instead it now runs on a side thread during the probe pass and the frozen digests, and again during the after-training checks. A CPU test checks that the serial and parallel identities match and that a changed tensor and a NaN are still caught. A one-off script also matched the old module's identity on the same test model.

[The full check with the new code](benchmarks/receipts/qwen_style/q4-a100-parallel-hash/run.json) took 16 min 5 s against 22 min 30 s. The training process fell from 1,052 s to 679 s: 129.5 s before the first step instead of about 366 s, and 119.0 s after it instead of about 4 minutes. Frozen and table hashes, gradient count, peak memory (36.24 GiB) and validation (15/36) matched the first A100 run. Per-step losses differed in the third decimal, and so did the validation logit hash. The likely cause is cold Triton autotuning choosing kernels by timing. Each run's replay used its own warm cache and reproduced its logits exactly, but I haven't proved that cause. The table digest at about 330 MB/s is now the floor of the before phase. Making it faster means a new digest format, which I'll only do with a version field so older receipts stay comparable.

## 2026-12-17 02:52 Jerusalem · Slice 2 follow-up · Qwen3.8 on a physical L4

The `l4` layout had only been measured on an RTX 5090 Laptop and a GB10 against a 22.5 GiB budget. I ran the same `benchmarks/bench_qwen_style.py` command on one NVIDIA L4 (22.04 GiB, CUDA 12.6, PyTorch 2.14.1+cu126, Triton 3.8.0, fla-core 0.6.1, Transformers 5.27.1, PEFT 0.22.0), with the Qwen3.8-27B BF16 download at the pinned revision, the same panel file and seed, microbatch 1 and five timed steps after two warmups per length.

[It trained at every length](benchmarks/receipts/qwen_style/q38-l4-layout-l4.jsonl). Peak allocation was 19.28, 19.77 and 20.75 GiB at 512, 1,024 and 2,048 tokens, within 0.01 GiB of the RTX 5090 Laptop. All 162 gradient tensors were finite and nonzero on step two, and the adapter restored identical logits at 512. The [10 s sampler](benchmarks/receipts/qwen_style/q38-l4-layout-l4-sampler.log) peaked at 22,062 MiB used of 22,565, so about half a GiB was left at 2,048. The L4 ran 187, 205 and 223 training tokens/s, about 0.54× the laptop GPU. These are throughput and memory checks, not a trained classifier's accuracy. Qwen4 on an L4 is still open; its W4 run on a GB10 already allocated 22.71 GiB at 2,048 tokens.

## 2026-12-17 03:36 Jerusalem · Slice 2 follow-up · Qwen4 on a physical L4

Same benchmark for Qwen4-35B-A3B with the `l4` layout (W4 routed experts) and the panel used on the GB10, two timed steps per length. A one-L4 instabox machine has 36 GiB of host memory, less than the 41.98 GB n-gram table, so I used one GPU (`CUDA_VISIBLE_DEVICES=0`) of a two-L4 machine with 72 GiB. Host memory available fell to 21.1 GiB at its lowest, so about 51 GiB was in use.

[At 512 and 1,024 tokens it trained](benchmarks/receipts/qwen_style/q4-l4-layout-l4.jsonl): 102 finite nonzero gradients, an exact adapter reload, peaks of 20.31 and 21.02 GiB (GB10: 20.35 and 21.06) and 71 and 85 training tokens/s (GB10: 126 and 162). [At 2,048 it ran out of memory](benchmarks/receipts/qwen_style/q4-l4-layout-l4-2048.jsonl) with 21.75 GiB allocated, as the GB10's 22.71 GiB peak predicted. Loading and encoding the BF16 shards from network storage took about 15 minutes per process. For an L4, Qwen4 is limited to 1,024 tokens and needs a high-memory host; Qwen3.8 is the better fit.

## 2026-12-17 05:10 Jerusalem · Slice 2 follow-up · Versioned chunked digest for the host table

After the frozen digests went parallel, the 41.98 GB host-table digest was the slowest hash left, about 2 minutes on each side of training. It was one SHA-256 stream, so the only way to split it was a new value. `_digest_v2` hashes 64 MiB chunks on up to 8 threads, then hashes the item headers and chunk digests in order. History records it as `host_and_buffers_sha256_v2` with `host_digest_format`, so it can't be mistaken for the old field, and `MYRON_HOST_DIGEST=v1` still writes the old one. CPU tests check that the value doesn't depend on the worker count, changes with one byte, a reshape or the chunk size, and rejects trainable tensors.

On the loaded Qwen4 classifier on one A100 (11 vCPUs), [v1 took 125.3 s and v2 took 119.4, 29.7 and 15.5 s with 1, 4 and 8 workers](benchmarks/receipts/qwen_style/q4-a100-host-digest-v2/host_digest_bench.json). v1 still matched the earlier receipt, and v2 gave one value at every worker count. [The full check](benchmarks/receipts/qwen_style/q4-a100-host-digest-v2/run.json) took 14 min 49 s: 603 s for the training process, 129.9 s before the first step and 35.5 s after. The frozen identity, peak memory (36.24 GiB), probe loss before training (3.026519, exactly the first run's) and validation (15/36) matched. The 110.5 s probe pass before the first step is now the biggest audit cost, and it is cold Triton compilation, not hashing. Loading the pack from network storage took another 4 to 5 minutes.

## 2026-12-17 08:25 Jerusalem · Slice 11 follow-up · Hardware receipts for the signature terms and the healed drafter

The NTL authorship session handed back [one receipt](benchmarks/receipts/ntl_signature_and_healed_drafter_blackwell.json) for the `b278019` code, measured on an RTX 5090 Laptop (SM120, PyTorch 2.14.1+cu130), a GB10 (SM121) and 4× RTX PRO 6000 Blackwell (PyTorch 2.15.0+cu132). Raw logs stay on those machines; the receipt records each run's command, code commit and the SHA-256 of its raw output. I sent the first version back because its prose said more than its numbers: it called the cavity readout consistent while route_dev fell, reported a 1.76% step-time cost inside laptop timing noise (one 600-step run had the opt-in arm 39% faster), and compared a 3,000-step default with a 5,500-step opt-in DeBERTa run as if matched. The second version states all three. I replaced a home-directory interpreter path in the commands with `python` when I merged it.

Signature terms. Three seeds (11, 23, 37) on 36,000 StyleDistance passages, batch 36, same data and learning rate. With every opt-in term on, balanced accuracy trailed the default at both lengths: matched_dev (648 items) with the cavity readout was 32.46% against 37.09% at 600 steps and 40.64% against 42.64% at 1,800, and official_2699 was 31.69% against 33.98% and 40.00% against 40.58%. The terms did what they were built for on structure: the largest subcenter share fell from 0.356 to 0.314 at 1,800 steps and prompt-writer leakage from 38.17% to 38.01%, at 131 MiB more peak memory. That trade isn't worth an accuracy loss, so the terms stay off by default. The inference-time cavity readout alone lifted the default's matched_dev on all 6 seed runs (+1.18 pp mean at 600 steps, +0.72 pp at 1,800) but lowered route_dev, which has only 48 items, and rewrite_dev. On the full 641k corpus the opt-in DeBERTa-v3-large run scored higher on matched_dev (59.72% against 58.18%) and lower on official_2699 (56.24% against 57.95%) and on 5-fold OOF, but it ran 5,500 steps at length 512 against 3,000 at 768, so that pair doesn't isolate the terms.

Healed drafter. Three seeds, 360 steps each, on GLM-5.3-Flash-DFlash2 (154,880-token vocabulary) with frozen Qwen3-4B-Base features. Group-64 INT4 layers and per-row INT8 codebooks cut the static buffers from 2,071 to 586 MiB plus 82 MiB of FP32 bridge and LoRA, and inference peak memory from 2,976 to 1,583 MiB. After healing, the 4-bit drafter matched the BF16 drafter trained the same way: 4-horizon top-1 12.62% against 12.52% (0.06% before healing), τ 1.150 against 1.151, rival AUROC 0.551 against 0.552. Without checkpointing it needed 591 MiB more training memory; its 2% step-time difference is inside the per-seed spread. The absolute numbers are low: τ ≈ 1.15 with a 4B trunk that the drafter wasn't trained for, and the Kimi-K3 drafter's best rival AUROC (0.464) stayed below chance. These receipts show the 4-bit drafter loses nothing against BF16 here, not that it is a useful drafter for this trunk.

## 2026-12-17 11:50 Jerusalem · Slice 12 · Merging drinkme into Myron

Avi decided to merge drinkme into Myron so one package covers training and quantization. The drinkme session proposed the layout and I accepted it with two changes: the new `[quant]` extra takes version ranges, with the exact versions behind each receipt kept in a constraints file, and lint fixes wait until after the move so the move commit only renames files. drinkme's code goes under `myron/quant/`, with its history kept. The public W8 packs keep their on-disk names (`drinkme.json` and its format string), because renaming them would break the pinned revisions. drinkme's tree at `f7cde7c` has no secret-scan hits and no home paths. Nothing has moved yet: drinkme first fixes the serial hash of the n-gram files in `checkpoint.load`, then freezes its main.

## 2026-12-17 12:10 Jerusalem · Slice 12 · Rehearsing the drinkme merge

I rehearsed the merge on drinkme `f7cde7c` (87 commits, all Avi's) in a scratch copy: history rewritten with git-filter-repo into Myron's paths, then merged. The agreed layout split drinkme into `exl3`, `plan`, `inkling2` and `mlx` subpackages and rewrote imports. That breaks provenance: drinkme's receipt checkers hash `mlx_affine.py`, `mlx_swiglu.py` and the bench and check scripts and compare them with the receipts, so changed bytes fail every existing receipt. It also moved `sauce_encoder` out of the package, though the exl3 streamer and the Inkling-2 quantizer import it. So `src/drinkme/` now moves whole to `myron/quant/`, and a small `drinkme` alias package returns the same module objects. With that layout and path edits only in the tests and the verifier scripts, `tests/quant` gave 296 passed and 8 skipped, the same as drinkme on its own, and Myron's suite gave 1,607 passed. The real move waits for drinkme to freeze its main.

## 2026-12-17 12:20 Jerusalem · Slice 12 · drinkme imported into Myron

drinkme froze its main at `c15f883` after one last change: with read workers set, `checkpoint.load` now reads the text head and the 16 n-gram shards once, hashing as it reads and deserializing from that buffer, four files at a time, instead of hashing each one serially and reading it again. drinkme measured the 41.99 GB phase at 19.5–21.2 s before and 9.3–10.1 s after on local NVMe (`benchmarks/receipts/quant/loader-read-1217`); the A100 number on network storage comes with the Slice 12 gate.

I rewrote drinkme's history with git-filter-repo into Myron's paths and merged it: 88 commits, all Avi's, and the set of file contents is identical to drinkme's tree. The next commit adds the `drinkme` alias package, path edits in the quant tests and the report and check verifiers, `myron quant`, the `[quant]` extra and its constraints file, and switches qwen_style to `myron.quant.affine`. transformers 5.27 needs Python 3.11, so the extra's dependencies carry a `python_version >= '3.11'` marker rather than dropping 3.10 for all of Myron. On the Mac the merged tree passed 1,903 tests with 38 skipped: Myron's 1,607 and drinkme's 296, the same counts as each package alone. The affine loader tests skip there without triton, so they run in the A100 gate.

## 2026-12-17 13:35 Jerusalem · Slice 12 · A100 gate for the merged tree

I ran the gate on one A100-SXM4-40GB (11 vCPUs, 70 GiB RAM, no swap) from Myron `9ea2626`, installed with `.[quant]` and `docs/quant/constraints.txt` (Python 3.13.5, PyTorch 2.14.1+cu126, Triton 3.8.0, Transformers 5.27.1). Both packs were fetched with `python -m myron.quant.affine.fetch`, and `tests/quant` passed there with 307 passed and 6 skipped, including the triton loader tests that skip on the Mac. [Both packs matched](benchmarks/receipts/quant/merge-gate-a100/run.json) their earlier A100 receipts. Qwen3.8 had the same frozen identity, v1 host digest, peak allocation of 36,843,623,424 bytes and 11/36 validation. Qwen4 had the same frozen identity, v2 host digest, 38,909,250,048 bytes and 15/36. Both replays reloaded exactly. The Qwen4 check took 11 min 22 s against 14 min 49 s, with drinkme's `c15f883` reader loading the pack in 166.5 s, everything on uncached 9p.

The first attempt failed. I staged the n-gram table in `/dev/shm` as in the earlier receipts, and while loading Qwen4 free memory fell from 26.3 to 6.7 GiB in 30 s and the box hung, so I restarted it. `c15f883` copies each file into a private buffer, so a table already in tmpfs is held twice; the old `load_file` path shared those pages. drinkme's fix, `c05da0d`, maps the files instead. On the same box with the table in tmpfs it used about 9 GiB beyond the 38 GB in shm and stayed up, but loading took 286.0 s with everything on 9p against 166.5 s for `c15f883`, and 226.8 s with the table in tmpfs. Page faults on an uncached 9p mount are slower than large reads. I haven't merged it: the next version reads into a buffer by default and maps only files on tmpfs. Until then, keep the table off tmpfs on hosts without room for two copies.

## 2026-12-17 14:05 Jerusalem · Slice 12 · One reader for disk, 9p and tmpfs

drinkme's second fix (`08f70ad` on top of `c05da0d`) checks the filesystem with `statfs`: a file on tmpfs or ramfs is mapped copy-on-write and shares its pages, and anything else, 9p included, is read into one private buffer as `c15f883` did. I measured it on a new A100 box with the same stack. `tests/quant` passed there (309 passed, 6 skipped). [With the n-gram table staged in `/dev/shm`](benchmarks/receipts/quant/merge-gate-a100/dual-reader/run.json), the n-gram files took the mapped path and Qwen4 loaded in 134.5 s; free memory went from 31.8 to 22.9 GiB with 38 GB already in shm, so no second copy, where `c15f883` hung the first box. With everything on 9p the files took the read path and the load took 201.9 s. That is the same code that loaded in 166.5 s on the first box, so I read the gap as two machines on network storage, not a change in the reader. I merged the branch with one more commit that only formats drinkme's bench script for the lint gate.

## 2026-12-17 14:35 Jerusalem · Slice 12 · drinkme archived, cards updated

With Avi's OK I closed out the merge. Myron's Qwen style quick-start and Colab notebook now install from Myron alone (`.[quant]` with the receipt constraints) and call `myron.quant.affine`; `uv pip compile` for Linux, Python 3.13 and cu126 resolves to the same versions as the receipts (torch 2.14.1+cu126, Triton 3.8.0, Transformers 5.27.1, PEFT 0.22.0). I haven't rerun the notebook in Colab itself. drinkme's README now opens with a pointer to `myron.quant`, and the repository is archived read-only, so pinned commits and links still resolve. Both Hugging Face cards have new revisions (Qwen4 `777f794`, Qwen3.8 `d94e6e4`) with the Myron install command, a link to the merged-tree A100 check, and the physical L4 results in place of "not tested". The pack files and manifests are unchanged (`0b4454e0…`, `f094c508…`), and `myron.quant.affine.fetch` still pins the earlier revisions.

## 2026-12-17 15:30 Jerusalem · Slice 11 follow-up · Triton vocabulary head

The NTL session handed back `f09c4d5`: fused Triton kernels after the vocabulary GEMM in `chunked_token_logprobs`, `chunked_linear_cross_entropy` and `chunked_frozen_head_logprobs` (log-sum-exp, target log-prob and the in-place softmax gradient, with optional bias and softcap), plus an opt-in `training_head="precompute"` and BF16 adapters for `RoutedAuthorMTP`. Its `backend="auto"` default sends every caller on SM80+ CUDA with a vocabulary of at least 4,096 to Triton, so distillation, GRPO, ASR and ULD change kernels too, not only the MTP recipe. The [RTX 5090 receipt](benchmarks/receipts/chunked_head_triton_blackwell.json) covered one architecture and one end-to-end recipe, so I ran a second gate on one A100-SXM4-40GB (PyTorch 2.14.1+cu126, Triton 3.8.0). Myron's full suite with CUDA passed on main (1,945 passed, 10 skipped) and on the branch (1,953 passed, 10 skipped), which covers those callers on the new path. [On the same bench](benchmarks/receipts/chunked_head_triton_a100.json) the default was 1.74× to 2.75× faster than the old kernel across four shapes, with scratch memory down from 822 to 309–409 MiB at 152K vocabulary and from 2,505 to 645 MiB at 248K, log-prob error at most 1e-6 and gradient cosine 1.0. A `RoutedAuthorMTP` step took 493 ms against 682 ms. The opt-in precompute head reached 1.62× with FP32 adapters and 1.92× with BF16 adapters, at gradient cosine 0.9966 and 0.989 against the old path; those stay opt-in. I wrapped one long docstring line for the lint gate.

## 2026-12-17 17:30 Jerusalem · Slice 2 follow-up · The Colab notebook after the merge

The model cards now send people to the notebook, which I had changed to install from Myron alone without running it. After the power cut I ran every code cell in order on one A100-SXM4-40GB, with `google.colab` stubbed ([driver and logs](benchmarks/receipts/qwen_style/colab-notebook-a100/run.json)). The run used `q38`, `auto`, 512 tokens and the defaults. `books.py` rebuilt the audited Gutenberg panel byte for byte (train `81835a80…`, test `a553d02c…`). The install cell built the environment in 190 s at the receipt versions (PyTorch 2.14.1+cu126, Transformers 5.27.1, PEFT 0.22.0). `auto` found the public W8 pack through `myron.quant.affine.fetch`. Training took 9 steps at a 34.64 GiB peak and reached validation macro-F1 0.2798942 and accuracy 11/36, the same as the [earlier Qwen3.8 A100 receipt](benchmarks/receipts/qwen_style/q38-a100-public/run.json). The prediction cell then ran in a fresh process. The Colab runtime image and its upload and download widgets were not part of this test.

## 2026-12-17 17:40 Jerusalem · Coordination after the power cut

I closed two waits. drinkme had named five branches as unmerged (`feat/solver-constraints-1216`, `fix/discrete-layer-frontier-1216`, `fix/expert-floor-grid-1216`, `fix/layer-contract-1216`, `perf/exl3-encoder-1216`). On GitHub all five, and every other drinkme branch, are fully contained in drinkme `main`, so their pushed work is already in `myron/quant`. No local copy survived the reboot on this machine or on linux, so any unpushed commits on them are gone. The NTL authorship session confirmed that nothing more from its Stage 7 run is meant for Myron. Its Myron work is already on `main` (`a193854`, `70d9af9`, `e326261`), and its worktree is reset clean. Its reserved paths are released. The remaining open item in Slice 2, a result on the real data the 18-class recipe was built for, needs that data from Avi.

## 2026-12-17 18:45 Jerusalem · Slice 2 follow-up · First real-data result for the Qwen style recipe

The NTL authorship session ran `myron train-style --model q38 --verify-updates` from `5a0751e` on its own 18-writer data, on one RTX PRO 6000 Blackwell (PyTorch 2.15.0+cu132, Triton 3.9.0), and sent back numbers only ([receipt](benchmarks/receipts/qwen_style/ntl-18writer-wrx/run.json)). The run had 3,600 training rows, 648 validation rows, 450 steps in one epoch at a constant learning rate, and a 34.52 GiB peak. Every audit passed: 162 finite nonzero gradients on step two, frozen weights unchanged, exact reload. Validation accuracy was 31.8% (206/648), with macro-F1 0.262. A character 2–5-gram TF-IDF and Ridge model on the same 3,600 rows reached 28.4% and macro-F1 0.266, so the recipe leads by 3.4 points on accuracy and trails slightly on macro-F1. The NTL session's best models, trained on its 641k-row external corpus, reached about 58.8% and 0.575 on the same rows. They saw far more data, so that is not a same-data comparison. On this hardware fla-core 0.6.1 fell back to its PyTorch reference for two kernels, so the 3.07 s per step is not a tuned number. The recipe runs end to end on the real task, but at this data size and one epoch it is not competitive.

## 2026-12-17 20:15 Jerusalem · Slice 2 follow-up · Schedule and multi-depth readout for the Qwen style recipe

On the 18-writer data the recipe barely beat character TF-IDF. It trained at a constant learning rate and read only the final hidden state, though the runner already supports warmup and cosine decay. I added three opt-in flags with the defaults unchanged. `--warmup` and `--min-lr-ratio` pass through to the runner. `--pool-layers` takes the masked mean of several hidden states, scales each to unit RMS and concatenates them, which widens the head but adds no other trainable tensor, so the update audit is unchanged. The adapter records the pooled layers and refuses a mismatched reload. The 72-window Gutenberg panel is too small to rank changes, so `books.py` gained an opt-in `--windows`/`--chars` dev panel. LeakageGuard rejected the first version: 17 shingle hits, because some authors reuse passages across their two books. The dev panel now drops each test window the guard ties to training, 10 of 270.

On one RTX PRO 6000 Blackwell (PyTorch 2.14.1+cu132), Qwen3.8 W8 at 512 tokens, rank 16, four epochs and 540/260 windows ([receipt](benchmarks/receipts/qwen_style/dev-panel-schedule-readout/run.json)):

| Recipe | Accuracy | Macro-F1 | Val. cross-entropy |
| --- | --- | --- | --- |
| Character 2–5-gram TF-IDF + Ridge | 55.8% | 0.499 | – |
| Constant learning rate (default) | 62.3% | 0.563 | 2.50 |
| Warmup 27 steps + cosine to 0.1 | 65.8% | 0.599 | 1.95 |
| Same + layers 16, 32, 48, 64 | 67.7% | 0.626 | 1.93 |

At a constant learning rate the model memorized the panel: training loss reached 0.0007 and validation cross-entropy rose to 2.50 by the fourth epoch. The decaying schedule kept cross-entropy near 1.95. Pooling four depths added 20 MB of peak memory. This is one seed, and 260 rows carry about 3 points of standard error, so the readout's own +1.9 points is not separable from noise. The combined +5.4 points held at every epoch from the second on. Two GPU tests failed on the first run because of the test, not the code: the fake trunk lacked a checkpointing hook, and the reload seeded its frozen weights differently. After both fixes, 18 of 18 passed on a T4. The next gate is the same flags on the 18-writer data.

## 2026-12-18 00:10 Jerusalem · Slice 13 · `myron quant export` on Qwen3-8B and Granite-3.3-8B

`myron quant export` takes any Hugging Face causal LM and writes compressed-tensors checkpoints through llm-compressor 0.16.0 and GGUF files through llama.cpp at `7b923e6`. It gates each one against BF16 in the engine that will serve it: vLLM 0.35.0 for compressed-tensors, `llama-perplexity --kl-divergence` for GGUF. vLLM and llama.cpp's converter pin different library versions than llm-compressor, so each runs in its own environment. The held-out text was 64 × 512 WikiText-2 test windows, kept apart from the UltraChat calibration text by LeakageGuard. Hardware was one RTX PRO 6000 Blackwell (SM120), plus an L4 for INT8 ([receipts](benchmarks/receipts/quant/export/run.json)).

Qwen3-8B, vLLM (BF16 perplexity 13.71): FP8 13.85 at 95.2% top-1 agreement; NVFP4 14.09 at 86.6%; MXFP4 14.21 at 88.8%; W4A16 GPTQ 14.27 at 89.2%; W4A16 AWQ 14.86 at 88.8%. GGUF (BF16 perplexity 10.06 in llama.cpp's own segmentation): Q8_0 mean KL 0.0015, Q6_K 0.0062, Q5_K_M 0.0100, Q4_K_M 0.0288 at 93.3% top-1. The Q8_0 figure matches llama.cpp's published Llama-3-8B Q8_0 figure (0.00136). INT8 W8A8 exported fine, but vLLM 0.35 refused to serve it on SM120 ("Int8 not supported on SM120"; open vLLM issue #54311, where the CUTLASS INT8 kernel never declines and the working Triton fallback is never reached). On the L4, perplexity was 13.716 against 13.720, yet top-1 agreement was only 87.1%. Equal perplexity with that many flipped top tokens points at near-ties, so the gate now measures a noise floor (below).

Granite-3.3-8B-Instruct, vLLM (BF16 perplexity 9.73): FP8 9.95 at 90.0% top-1; the 4-bit formats agree on top-1 only 80–82% of the time, against about 89% for Qwen3-8B. INT8 W8A8 on the L4 reached 11.38 (+17%). GGUF Q8_0 came out at mean KL 0.060 with a maximum of 11 nats, worse than Q6_K (0.017). I diagnosed that on the same box with the same Q8_0 file ([diagnosis](benchmarks/receipts/quant/export/granite-q8-diagnosis/summary.txt)). On CUDA's default int8 kernels, which quantize each matmul input to 8-bit blocks of 32 with an FP16 scale, mean KL was 0.060. With the FP16 cuBLAS path and flash attention off it was 0.0075. On CPU, which quantizes activations to Q8_0 blocks, it was 0.46, while Q6_K on CPU, whose activations use 256-element blocks with an FP32 scale, was 0.014. So the Granite tail is activation quantization meeting Granite's muP-style scales (embedding ×12, logits ×16, residual ×0.22), not weight rounding. Keeping the tied token embedding and `attn_output` in BF16 lets those matmuls skip the int8 path: mean KL 0.0047 and p99 0.051 at 9.50 GB, against 8.68 GB for plain Q8_0. A 7-nat maximum remains with flash attention on and drops to 0.89 with it off. Keeping `ffn_down` or the attention q/k/v projections in BF16 did not help (0.069, 0.068).

That changed the gate. Each vLLM gate now scores the BF16 model twice, once with one sequence per batch, to measure how far BF16 drifts from itself. It reports tail statistics (p99, p99.9 and maximum log-prob change) and how many top-1 flips happened at near-ties. Every export gets a PASS/WARN/FAIL verdict against threshold tables that the code labels as Myron's proposals. A failing GGUF is retried with the token embedding, then the embedding and `attn_output`, kept in BF16, and the receipt records each attempt. These runs predate that code, so their receipts carry the numbers but no verdict. Myron also checks free disk before an export after Granite's GGUFs filled a 196 GB disk, and frees the GPU before the vLLM gate after the export process left a 22 GB L4 without room.

## 2026-12-18 22:45 Jerusalem · Slice 15 · Tether trainer moves into Myron

The Qwen4 Tether retrain for the RTX 4090 lane was running from `tether-qwen4/scripts/train_qwen4_tether_vllm.py`, outside Myron. The owner's rule is that Myron is the default trainer, so the v4 model, the vLLM-teacher trainer and the vLLM patch now live in `myron/tether/` and run as `myron tether train`. The code is unchanged except the import path and two fixes the A100 box needed. On 2× A100 40 GB with 140 GB host RAM, the first launch made the box unreachable: 20 tokenizer workers plus vLLM's prefetch and offload exhausted host memory. `TETHER_TOK_WORKERS=6` fixed that. The second launch ran out of GPU memory at its first step (32.2 GB allocated by PyTorch beside the teacher). Batch 2 × accumulation 12 (was 4 × 6, same effective batch), vLLM at 55% of the GPU and 24 GB of teacher weights in host RAM got it past loading. The warm-start validation of the published v4 on this box gave 4.32 expected tokens per cycle on agentic (48 rows). The run is warm-started from v4 mega-final over 184,927 conversations, 10,222 of them new (6,222 multilingual in 14 languages, 4,000 prose), generated greedily by the FP8 target with benchmark prompts and their 8-gram shingles excluded. Four CPU tests cover the package; the gate is the live run.

## 2026-12-18 23:55 Jerusalem · Slice 15 · Teacher and student on separate GPUs

With teacher and student on one A100 40 GB, vLLM held 11.9 GiB of the FP8 teacher and streamed the other 24 GiB of dense weights from host RAM on every forward (14–27 GB/s over PCIe 4), and the second A100 sat idle: 70–95 s per step. `TETHER_STUDENT_DEVICE=cuda:1` now puts the student on the second GPU. Batches are built there from the captured teacher features, the student uses its own copies of the frozen embedding and head, and the two teacher calls (`llm.generate`, the PLE table lookup) run under the teacher's device context. The current device is set to the student's, because a custom kernel launched on the teacher's GPU with student tensors gave an illegal memory access. With the teacher alone on GPU 0 (vLLM at 93%, 8 GiB in host RAM), the same run takes 14–15 s per step at batch 4 × 6, about 5.5× faster; warm-start validation is unchanged (agentic 4.34 expected tokens per cycle). A launcher bug cost two restarts: after `cd dir &&` the leading environment assignments applied to `cd`, not to Python.

## 2026-12-19 03:25 Jerusalem · Slice 16 · Glimmer 1.5: the trained INT4 grid in MLX, and what it is worth

Meta released Muse Glimmer 1.5 30B on 2026-12-18 with INT4 weights trained by quantization-aware distillation. The codes use groups of 256 with a fractional zero point, a layout no MLX engine reads. Research first: no MLX conversion existed, MLX refuses group 256 (`Quantization group size must be 32, 64 or 128`), Meta's own ExecuTorch MLX backend splits each group in two, and on Gemma 4 QAT a grid-keeping conversion matched full precision on 98 to 99% of next tokens against 92 to 94% for a re-quantized one (mlx-vlm #2951).

`myron quant import-glimmer` copies the code bytes and repeats each scale and bias. MLX packs 4-bit codes low nibble first in `uint32`, the same bytes the release stores, so the weight tensor is a byte copy. Only the stored scale and bias can move a weight: `bias = offset * scale` is exact in float32, loses 0.0023 steps RMS in FP16 and 0.023 in BF16. A nine-candidate search over the neighbours of the stored pair brings BF16 to 0.014 steps. The release's own BF16 rounding of each weight is 0.0044 steps. Two bugs on the way: the stem `lm_head` did not get its `language_model.` prefix (a unit test caught it), and one memory map per tensor ran out of file descriptors at 256 on macOS (now one map per file, with a test that lowers the limit).

The gate runs the BF16 release one layer at a time, 2.9 GiB peak, 88 s for 64 windows of 512 tokens (prose, code, eight languages, tool calls). The import equals the trained weights at the noise floor: KL 0.00043 against 0.00029 for BF16 scored twice. The trained INT4 model itself is KL 0.060 from BF16 with 91.4% top-1 agreement and +3.9% perplexity. BF16 rounded to 4 bits with no calibration at group 64 is not further away (0.055, 92.1%, +4.0%), and 5 and 6 bits are 4 and 14 times closer. So Meta's grid buys size (4.25 bits per weight at group 128), not closeness to full precision, on this panel. KL to BF16 is not task accuracy; Meta reports a 2.0% average accuracy loss for INT4.

In oMLX 0.8.7 the import loads unchanged. Group 128 decodes 6.5% faster than group 64 without a drafter (17.6 against 16.4 tok/s) and much slower with one (22.6 against 34.5): the fast multi-row verify path is written for group 64. On a group-64 target Meta's INT4 assistant on its trained grid and the BF16 assistant quantized by oMLX run the same (34.5 and 34.7 tok/s). oMLX quantized eleven more layers of the imported assistant at load, the ones Meta keeps in BF16; speed and acceptance did not change measurably. Keeping the drafter in BF16 cost 9% speed for no acceptance gain. My first two bench prompts were copy-heavy (99% acceptance, 72 tok/s) and are not in the tables; the task file replaces them.

At a 116K-token prompt the 13 global layers hold 13.3 KB of BF16 KV per token. oMLX's 8-bit and 4-bit KV cut that to 6.4 and 3.3 KB and decode faster (14.9 and 15.1 tok/s against 13.2). Their effect on output is not scored yet.

Receipts: `benchmarks/receipts/quant/glimmer15/`.

## 2026-12-19 05:10 Jerusalem · Slice 16 · A calibrated 5-bit build, a clean panel, and where the verify cycle goes

Before scoring a build calibrated by oMLX, LeakageGuard compared oMLX's three calibration files (3,286 texts) with the gate panel: 52 exact texts and 106 shared 12-word runs. All 120 tool-call rows came from the same dataset rows oMLX calibrates on, and 35 prose rows matched. The panel builder now takes `--exclude` and drops any row that shares an exact text or a 12-word run with the given texts. Every glaive row opens with the same system sentence, so the tool-call text keeps the function schemas and the chat only. The rebuilt panel passes the audit with zero hits, and every reference was scored again on it.

Clean panel, 32,704 positions, KL to BF16 / top-1 / perplexity (BF16 3.999, noise floor 0.0003 / 99.5%): Meta INT4 0.056 / 92.3% / 4.137. BF16 rounded with no calibration: 4-bit 0.053 / 92.4% / 4.156, 5-bit 0.0148 / 96.1% / 4.049, 6-bit 0.0042 / 97.8% / 4.016, 8-bit 0.0008 / 99.1% / 3.999. oQ5e from BF16 (base 5 bits at group 64, 23 modules at 6 bits, the head at 8): 0.0082 / 97.0% / 4.015. Calibration cut the 5-bit error by 45% and put it 6.8 times closer to full precision than Meta's INT4. The build took 20 minutes on the M5 Pro, calibrating on a 4-bit proxy because BF16 does not fit, and is 22 GB with the BF16 vision encoder.

Speed over the same eight tasks: oQ5e 13.4 tok/s plain, 31.7 with the BF16 assistant quantized by oMLX, 32.1 with Meta's INT4 assistant. The INT4 import at group 64 does 16.4 and 34.5. With a drafter the 5-bit build gives up 7% of the speed.

The verify cycle is not a kernel problem. MLX 0.32.5 quantized matmul takes the same time for 1 row and for 16 on every Glimmer projection, at group 64 and 128, 4 to 8 bits (0.43 ms for the 6656 to 19968 projection at 4 bits). The language model's forward on a warm cache costs 64 ms for one row and 72 ms for nine at group 64, 56 and 69 at group 128. The server's cycle costs 88 ms at group 64 and 150 ms at group 128. So 16 ms and 80 ms per cycle come from the speculative path around the forward. Finding them is next.

KV: 8 bits. The 4-bit format decodes 1% faster at 116K tokens and halves the cache, but it is not the format the weights were trained with and its effect on output is unscored.

## 2026-12-19 07:10 Jerusalem · Slice 16 · The verify overhead is kernel routing, the review fixes, and the 48 GB fit

An independent review of the import found two real gaps. Verify accepted any finite scale or bias, and it checked codes through the same helpers that wrote them. Verify now bounds every restored weight by the rounding the stored types allow and unpacks the codes from the written bytes itself. The import writes into a temporary directory, runs every layout check before the first byte, and writes the receipt only after verify passes. Receipts name the source by repo id, not by a home path. 30 tests, each new one shown to fail on the old code.

The gate rounded BF16 weights with BF16 scales, which costs up to half a step at 8 bits. It now rounds from float32. Rounded rows again on the clean panel (KL / top-1 / perplexity): 4-bit 0.0527 / 92.4% / 4.155, 5-bit 0.0146 / 96.2% / 4.048, 6-bit 0.0039 / 97.8% / 4.012, 8-bit 0.0005 / 99.4% / 3.999. The 8-bit row moved most. Nothing else in the table used that path.

The first panels never passed the 2048-token sliding window. A long pass now does: 16 windows of 4096 tokens, 65,520 positions, BF16 perplexity 3.029. Meta INT4 import 0.072 / 92.7% / 3.184. oQ5e 0.0116 / 97.3% / 3.050. Same order as the short panel, slightly wider gaps.

Image input works on both builds, Meta's quantized vision tower included: text, positions, colors, a wide and a tall image, three cards each, all answers right. Video is not checked.

The verify overhead is found. While a verify is armed, oMLX 0.8.7 sends multi-row quantized projections to its own kernels. MLX 0.32.5 runs 6 to 16 rows on the tensor unit by itself, and for Glimmer's wide projections that is faster. Forward with 9 rows, ms: group 128 stock 69.2, armed 160.2 (the mma kernel); group 64 stock 71.4, armed 94.1 (the skinny kernel). Sixteen rows cost 71.2 ms on stock at group 128, so the trained block of 16 is nearly free in the forward. With a one-time timing of each routed shape against stock, the server does 45.1 tok/s on the group 128 import (22.6 before) and 41.2 on group 64 (34.5 before), eight mixed tasks, sampled. Tool: `tools/quant/verify_route_profile.py`. The engine change goes upstream.

The 48 GB target, measured: the 5-bit build with the drafter loads at 26 GB of footprint. Three sessions at once with prompts of 55K, 72K and 78K tokens and 8-bit KV peaked at 31 GB. Three full-context sessions need 18.6 GiB of KV alone, so the 5-bit build does not fit 48 GB with three of them. The build for that target has to be about 17 GiB of weights. The sessions also showed the engine limits: prefill is served one request after another (365 tok/s for the first, 126 to 128 effective for the two that queued), decode fell to 7.4 to 7.9 tok/s while two ran together, and at this context with 8-bit KV a cycle spends 139 to 159 ms in the model with 58 to 69% of drafts accepted.

Published: the group 64 import and its drafter on Hugging Face. 2.4 GB went over the wire for 16 GB, because the codes are the bytes Meta already hosts.

Receipts: `benchmarks/receipts/quant/glimmer15/{gate-v2,gate-long,speed,fit,vision}/`.

## 2026-12-19 09:45 Jerusalem · Slice 16 · The 48 GB build, and what full context costs

The 48 GB build: language weights quantized from BF16 at 4 bits and group 128 with oMLX's calibrated oQ4e (103 modules raised to 5 or 6 bits), joined with Meta's quantized vision tower by the new `myron quant graft-glimmer-vision`. 16.5 GiB. Clean panel: KL 0.0343 / top-1 94.1% / perplexity 4.082, against 0.056 / 92.3% / 4.137 for Meta's INT4. The gate ran on the oQ4e build before the vision swap; the swap copies the language tensors byte for byte. Image input passes on the three layout cards. With the drafter and the routing fix it decodes at 40.5 tok/s and loads at 20 GB of footprint.

One real session at full context on it: 988,218 prompt tokens, 8-bit KV, drafter on. The engine reserved 6.4 GB of KV and the footprint peaked at 29 GB, 9 GB above the loaded 20 GB. Three such sessions project to 39 GB by the reserved KV and to 47 GB by the peak. Three at once are not measured. The speed is the problem: cold prefill averaged 131 tok/s, 2 h 05 min to the first token, and decode ran at 9.9 tok/s with 67% of drafts accepted and 2.1 tokens per cycle.

Prefill time over three sizes (55K, 116K, 988K tokens) fits 2.5 s per thousand tokens plus a term in the square of the context: the 13 global layers attend over everything read so far. At 1M tokens the squared term is about two thirds of the time. Decode pays the same attention once per cycle: about 205 ms per cycle at 1M tokens against 83 ms at short context. Tuning the global attention over long 8-bit KV comes before any more fit runs.

Receipts: `benchmarks/receipts/quant/glimmer15/fit48/`, `full/`, `gate-v2/ref--oq4e.json`.

## 2026-12-19 10:20 Jerusalem · Slice 15 · Tether v4 continuation: flat, stopped

Warm start from the published Tether v4 (mega-final) on 184,927 conversations (10,222 new: 6,222 multilingual in 14 languages, 4,000 prose, greedy FP8-target generations), 2x A100 40 GB with the student on the second card. Peak learning rate 5.5e-5 (the stage recipe's) regressed every domain by step 400 (expected tokens per cycle 3.932 -> 3.905, multilingual -0.051). Restarted at 1.5e-5 for 1,600 steps: step 400 3.923, step 1,200 overall -0.018 (agentic -0.052, software -0.034, multilingual -0.009, prose -0.001); the per-domain non-regression guard held `best/` at v4 throughout. Stopped at step 1,250 of 1,600 with the learning rate nearly decayed. More of the same data does not move this converged drafter; what lifts acceptance will have to change the drafter or its targets, not the volume. Receipt not written (no checkpoint beat the baseline).

## 2026-12-19 11:05 Jerusalem · Slice 16 · Where full-context time goes, and the prefix cache

`tools/quant/context_depth_profile.py` times a prefill chunk, a verify and a one-row step on a cache fabricated at any depth, split by component, the way the server dispatches them. A real 20K-token prefill and a fabricated cache agree within 3% on global attention. Integrating its chunk times over the 988K prompt gives 7,260 s; the server took 7,525 s.

Prefill at 1M tokens, 8-bit KV: a 2,048-token chunk takes 25.8 s. The instrumented pass (26.8 s) splits it: global attention 21.9 s, projections and MLP 4.5 s, sliding attention 0.3 s. MLX's fused attention runs at 10.2 to 10.7e12 multiply-accumulates per second on this GPU, a plain BF16 matmul at 4.4 to 4.8e12. At the fused rate the squared work of a 988K prompt is about 4,860 s. A cold read at full context is close to what this GPU does with exact attention. One exact saving: nothing reads the last layer's attention output in prefill, but the 8-bit path evaluates it. Skipping it takes a chunk at 1M from 25.82 to 24.32 s.

Decode at 1M tokens, 8-bit KV: a one-row step is 96 ms and a 9-row verify 319 ms; each extra row adds about 28 ms. The instrumented pass, which adds about 40 ms of synchronization to a decode forward, puts 37 ms of the step and 239 ms of the verify in global attention. Per layer the int8 kernel takes 18.3 ms for 9 rows and 12.6 for 6, where MLX's fused attention on BF16 takes 6.1 ms for 6 rows over twice the bytes. The one-row step is near the memory bandwidth floor (about 28 ms per forward). A plain step at 96 ms is 10.4 tok/s, so at this depth the drafter buys nothing today. The multi-row int8 attention is the next engine change.

The prefix cache was off in every run before this one. With it on, 8-bit KV and a 91,345-token prompt: first token after 262 s cold, 2.35 s for the next turn, 4.6 s for a different task on the same document, 0.54 s for a repeat, 1.7 s after a server restart. These are the server's times to first token; on the first request after a start the client waits about 3.5 s more, so 5.4 s after a restart. Decode at that depth runs at 21 to 23 tok/s on the warm requests; the cold request decoded at 8.7 and the two after the restart at 10.0 and 17.4. The cold read is paid once per document.

What the cache costs: 4.26 GB on disk for 91K tokens, 47 KB per token. 40 KB of that is the BF16 K/V of the 39 sliding layers, stored for every 2,048-token block although only the last window is ever attended. At 1M tokens that is about 47 GB per session on disk. A 12 GB hot cache raised the footprint from 20 to 25 GB.

Tool: `tools/quant/cache_probe.py`. Receipts: `benchmarks/receipts/quant/glimmer15/depth/`, `cache/`.

## 2026-12-19 12:15 Jerusalem · Slice 16 · The int8 attention for multi-row verifies: a rows kernel

The multi-row int8 attention was not waiting on memory. At 1M tokens a 9-row launch takes 18.3 ms a layer. With the key and value tiles read from a 512-token window that is already in cache it takes 17.6 ms, and with both matrix products removed 9.4 ms. One pass over a layer's packed codes is 2.3 ms. Half of the time is the softmax path: scores, probabilities and row state go through threadgroup memory with four barriers per 64-token tile, on 128 threads per 16 rows. The two products already run at about 9e12 multiply-accumulates per second.

The rows kernel (oMLX branch `perf/affine-attn-rows`, one commit on main, pushed to the fork, no pull request yet) keeps the same two MetalPerformancePrimitives products on the packed codes and moves the rest into registers: one simdgroup per 16 query rows, scores and value accumulators in its registers, the softmax reduced with two shuffles per row, 320 simdgroups a launch. It runs on tensor-unit GPUs up to head dim 128, where one timing on the running GPU finds it clearly faster for the shape and token count. The chunked kernel stays for everything else. Its output equals the chunked kernel's within one or two BF16 steps (0.6% of the largest output at worst over masks, sinks, left padding, row ends, 4 and 8 bits and head dims 32 to 512), and both sit at the same distance from float attention over the dequantized history.

Per global layer, 13 layers chained, main to change, ms. At 250K tokens: 0.71 to 0.62 (1 row), 1.21 to 0.62 (2), 1.55 to 0.75 (3), 2.79 to 1.51 (6), 4.07 to 2.02 (9). At 500K: 1.31 to 1.09, 2.35 to 1.12, 3.05 to 1.47, 5.54 to 2.75, 7.99 to 4.08. At 1M: 2.51 to 2.03, 4.44 to 2.19, 5.85 to 2.94, 11.00 to 5.55, 16.42 to 8.50. Whole forwards on the 48 GB build, 8-bit KV, fabricated cache: at 1M tokens a 9-row verify goes from 349 to 196 ms, a 3-row verify from 173 to 121 ms, a one-row step from 98 to 90 ms. At 250K: 160 to 114, 109 to 97, 73 to 72. Global attention inside the 9-row verify at 1M: 266 to 117 ms.

What did not work, at 1M tokens and 6 rows, against 11.6 ms for the chunked kernel. MLX's split-attention layout with hand-loaded register fragments: 13.2 ms. Unpacking and converting the codes in the shader costs more than the products; the same kernel on dense BF16 takes 8.5 ms and MLX's own 5.9. One product per tile with queries and probabilities in registers: 12.0 ms. 32 rows per simdgroup: 12.4 ms. 128-token tiles: 11.5 ms and up. Head dims 256 and 512 gain nothing from the rows kernel on this GPU (0.7 to 1.3 times), so they keep the chunked kernel.

Tools: `tools/quant/affine_attention_bench.py`; `context_depth_profile.py --experiments` now pins the chunked kernel where it changes that kernel's geometry. Receipts: `benchmarks/receipts/quant/glimmer15/depth/attention-rows/`.

## 2026-12-19 14:15 Jerusalem · Slice 16 · Three sessions speculate together, short caches with 8-bit KV, and what greedy identity is

Three sessions at once did not speculate at all. oMLX marks this drafter target single-row, so two or three requests fall back to plain batched decode, one token per shared forward. On the 48 GB build, three sampled sessions of 384 tokens ran at 13.1 tok/s each, 37.3 in total. Two oMLX changes fix it (branches `perf/rotating-row-rollback` and `perf/vlm-drafter-multirow`, on the fork, no pull requests yet): the batched sliding-window cache rolls each row back by its own count (restore the snapshot, replay the longest kept prefix with shorter rows right-padded), a multi-token update of a wrapped batch window is masked by its real length, and the verify of a VLM drafter target commits a list of accept counts. On tiny models each row's greedy tokens equal the same prompt decoded alone, through a late join, an early finish and a wrapped window. With them three sessions run at 25.1 tok/s each, up to 33.1, and 67.2 in total; two sessions go from 14.9 to 32.1 each. Against main alone, three sessions go from 13.6 to 23.1 each.

8-bit KV cost a third of the speed at short context: the eight tasks ran at 27.5 tok/s with it against 40.5 with native KV, same acceptance. Under 256 cached tokens the packed attention takes a fallback that evaluates its output in every layer, 13 stops in a forward. Left lazy for short caches (`perf/affine-short-cache`) the tasks run at 39.8 tok/s. Against main alone: 24.0 to 30.6.

Greedy text with the drafter is not identical to greedy text without it. The earlier check used one prompt. On three prompts with 8-bit KV, stock oMLX 0.8.7 departs from the plain greedy text on two, at tokens 97 and 22. With the routing change one prompt departs, at token 229, and two are identical to the end. Plain batched decode of three rows departs from the solo plain run in the same way, with no drafter involved, and so does batched speculation. At each of the 12 departures looked at, the top two tokens are 0 to 0.25 apart in log-probability and the other run took the runner-up. A BF16 logit near 20 moves in steps of 0.125, and a verify block, a batch and a one-row step run different kernels. The model cards and the oMLX pull request now say this.

A 252,544-token prompt on the real server with the cache on and the new engine: cold prefill 272 tok/s, first token on the client after 933 s. Then 8.0 s for the next turn, 5.0 s for another task on the document, 1.4 s for a repeat, 6.0 s after a restart with 3.8 s of model load. 11 GB on disk. The footprint is 22 GB with the restored cache and peaked at 27 GB in the cold read. Decode with the rows kernel ran at 17.1 tok/s median against 16.5 before it. At this depth a cycle carries 1.9 tokens, because 52 to 62% of first drafts are accepted under sampling at temperature 1.0, so most verifies have two or three rows. The kernel pays past 500K tokens.

The last layer's attention output in 8-bit prefill, left lazy (`perf/affine-prefill-final-layer`): a 2,048-token chunk at 1M tokens goes from 25.2 to 23.5 s, at 250K from 10.8 to 9.9 s, two interleaved runs each.

Tools: `tools/quant/depth_decode.py`, `conc_bench.py`, `conc_depth.py`, `context_depth_profile.py --final-layer`. Receipts: `benchmarks/receipts/quant/glimmer15/{server,greedy,multi,upstream,final-layer}/`.

## 2026-12-19 16:40 Jerusalem · Slice 16 · Full context on the real server with the cache on: what works and what does not fit

The cold read again, 988,214 tokens, 8-bit KV, the SSD cache on, the engine with every change of today: 132.9 tok/s, 2 h 04 min to the first token, 29 GB of footprint while reading. Without the cache it was 131.3. What the cache writes cost during the read is not separated.

The stored session takes 46 GB on disk. After a server restart the first token comes 10.8 s after the request on the client: 3.9 s of model load, 1.3 s to rebuild the cache from 483 blocks. A repeat takes 6.2 s, the next turn 7.4 s, another task on the same document 22.4 s because it reads the last 1,081 tokens again at that depth. The footprint with the restored session is 27 to 31 GB.

Decode at 988K tokens, one session, five sampled answers of 256 tokens: 14.8 tok/s median and up to 15.2 with the rows kernel, 11.2 and up to 11.4 with the routing change alone. 1.8 tokens per cycle, 58% of drafts accepted.

Two things broke at this size. Writing the session to the cache took the server from 30 to 49 GB for about a minute: the pool of blocks waiting for the disk is capped by a count, 252 here, sized for an estimated 27 MB a block, and a block of this model is 95 MB. And the next turn, sent 36 s after the first answer while that write was still running, reused nothing and started the two-hour read again. I stopped it by hand and ran the rest from the stored cache.

Three sessions on the document at once, each with its own task: 4.4 to 6.3 tok/s each, 43 to 46 GB of footprint while they run, and a 60 GB peak. That does not fit a 48 GB Mac. The steady part is the model, three times 6.4 GB of KV and about 5 GB more. The peak and the slow decode fit what the review of the batched stack warned about and I have not measured yet: at each 256-token cache boundary the batch is taken apart and merged again, a copy of every row's KV with the old and the new alive together.

Next in the engine: bound the write pool by what the machine can spare, let a follow-up turn use a store that is still in flight, and cross a cache boundary without copying the batch.

Tool: `tools/quant/conc_depth.py`. Receipts: `benchmarks/receipts/quant/glimmer15/full-cache/`.

## 2026-12-19 17:55 Jerusalem · Slice 16 · 8-bit KV costs nothing, the reviews, and what three long sessions really cost

8-bit KV against native KV, scored: 65,536 tokens of the clean panel through the model in 2,048-token chunks, three caches side by side (`tools/quant/kv_quality.py`). With every global layer at 8 bits: KL 0.00076, same top token 99.09%, perplexity 5.7589 against 5.7587. With the last layer left native, the engine's default: 0.00076, 99.11%, 5.7590. No drift with depth: the chunk at 0 tokens has KL 0.00055, the chunk at 63K has 0.00059. The weights cost 0.034. 8-bit KV on every global layer is the configuration from here on.

Two independent reviews read the five engine branches. They found a fallback bug in the rows kernel (a kernel that failed to compile was timed as instant and attention fell to the slow path), an unchecked lane layout, a memory growth in the short-cache change for models with many KV heads, a buffer copy the lazy last layer caused in one prefill loop, and thin tests in the batched stack. All fixed, each with a test that fails before. On the serving branch with the fixes: one session 41.6 tok/s with 8-bit KV; three sessions 28.1 tok/s each, up to 32.3, 68 in total; on a 64K-token document one session decodes at 30 tok/s and three at 15 to 18.5 each. The verify forward at 1M tokens is unchanged by the layout check: 196 ms for 9 rows.

Upstream: pull requests are open for the rows kernel (#6651), the lazy last layer (#6652), short caches (#6655), the wrapped-window mask (#6656) and the per-row rollback (#6657). The shared verify waits. Against main alone, three sessions, tok/s each: every global layer packed 12.7 to 22.7 at short context and 11.5 to 12.2 on a 64K document; the default packed layout 7.6 to 19.1 and 9.0 to 10.5; plain KV 9.8 to 23.1 at short context but 9.3 to 8.1 on the document, and 9.5 to 8.3 on top of #6641. The plain layers shift every lagging row's whole history on each ragged commit, the batch policy measures the loss and parks speculation, and the trial costs 13% on a 256-token answer. That realign is being removed before the pull request opens.

A correction to the 16:40 entry. The cache block of this model is 2,048 tokens, not 256, so a 256-token answer rarely crosses a boundary and the boundary rebuild does not explain that run. The rebuild is real and is fixed on a branch: at three 1M-token rows it would copy 28 GB. The 60 GB peak fits a join instead: a row that joins a batch re-places every row with the old and the new bank alive, 12 GB extra for the third row by a cache-level emulation. Not measured on the server yet. And three sessions at 1M tokens together make about the tokens per second of one: the attention over a million tokens is paid per row.

The cache store: the write pool is now bounded by bytes on a branch (in a replay of 200 real-size blocks it peaks at 6.5 GiB instead of 9 to 14), and a follow-up turn keeps waiting while the store makes progress instead of giving up after 4 s. Both wait for a server run.

Receipts: `benchmarks/receipts/quant/glimmer15/{kv-quality,serve-v2,upstream}/`.

## 2026-12-19 18:45 Jerusalem · Slice 16 · The 60 GB peak is a session leaving, not joining

The 17:55 entry guessed that the memory peak of three 1M-token sessions comes from a join. It does not. With the footprint sampled every second and a change that clears the buffer pool after each layer of a join, three sessions join in clean steps: 27, 34, 41, 43 GB. The jump comes when the first session finishes. The finished row is kept as a view of the old three-row buffer while the two others are copied out of it, about 14 GB, and the process goes from 43 to 57 GB.

On this 64 GB Mac that is the edge. Of two engines run on the same stored document, one got through with a 59 GB peak. The other hit the memory guard at 56.8 GB, the guard aborted the two sessions that were still running, and the GPU then timed out. The change under test did not touch leaves, and one run per engine does not say it made this more likely. Three full-context sessions are not safe yet, on this machine or on a 48 GB one. The leave is being fixed on top of the open #5729, which handles two sessions and not three.

Speed at that depth is settled by the work: three sessions decode at 3.9 to 6.3 tok/s each on 256-token answers and 6.1 to 7.4 on 700-token answers, leaving out the round that failed.

At 252K tokens the store bounded by bytes and the follow-up that waits for the store change nothing: that store takes 5.5 s. A 400K-token session is being run to test them where they matter.

Receipts: `benchmarks/receipts/quant/glimmer15/{three-1m,val-252k}/`.

## 2026-12-19 19:45 Jerusalem · Slice 16 · Three full-context sessions without the spike, and why a stored session was read again

A finished session now leaves the batch one layer at a time: gather the rows that stay, copy the finished row out, free the old buffer, next layer (oMLX branch `perf/leave-no-copy-v2`). By a probe on synthetic caches a leave from three 1M-token rows peaks at 1.6 GB, where main reaches 20.8 GB and 26.7 GB at the token after it. On the server, three sessions on the stored 988K-token document, five rounds, 15 answers of 256 and 700 tokens: the process peaks at 45 GB, 59 to 60 before. No aborts, no GPU timeouts. Speed is what it was, 5.2 to 7.1 tok/s each. The first round ran at 2.5 to 3.0 and I do not know why.

45 GB is not a 48 GB Mac yet. The model with its drafter is 20 GB and the KV of three sessions 19.2, so about 5 GB is overhead. That is next.

The follow-up turn that read a stored session again is explained, and not by the wait I blamed at 17:55. Reproduced at 398K tokens with a debug log: while the cache stores a session it evicts the head of that same session. Prefill parks one snapshot of the sliding layers per block on the cache disk, 194 of 82 MB here. The size limit takes those files for space lost to others and shrinks below the session being stored, and eviction goes oldest first, which is block 0. 46 blocks were gone, positions 0 to 45 of 195. The lookup found the chain, could not load the first block, and reused nothing. It needs a long session and a disk that is not mostly free: 29.9 GB here, 71 GB at 988K tokens. A fix is being written. The change that made the follow-up wait longer is shelved: nothing measured needs it.

Plain KV rows in the shared verify no longer move on a commit (they moved the whole history of every lagging row). The server check is running.

Receipts: `benchmarks/receipts/quant/glimmer15/{three-1m-leave-fix,store-400k}/`.

## 2026-12-19 21:20 Jerusalem · Slice 16 · Everything on one engine, repeated

One serving branch with every change of the day, 8-bit KV, the 48 GB build, the DFlash drafter, sampled answers. One test failed on it when the run started. The fix went in after the 988K part and before the rest; the next entry has the 988K part again on the fixed build. Three sessions at once, tok/s each:

- 988K-token document: 5.5 median and up to 7.1 on 256-token answers, 7.2 and up to 7.9 on 700-token answers. Peak 45 GB, no aborts, no GPU timeouts in 18 answers.
- 64K-token document, two fresh servers: 17.0 and 17.9 median with every global layer packed, up to 20.3. 14.9 and 15.1 in the engine's default layout, where the last global layer stays native. Stock oMLX main does 11.5 and 9.0.
- Short prompts: 28.0 and 28.0, up to 32.9, 64 to 68 in total. Main does 12.7.

Where the memory of three 988K sessions goes, from MLX's own counters: 38.8 GiB live, of which 18.9 is the model with its drafter and 19.8 the KV. The process adds about 3 GiB, and a join holds up to 6.7 GiB of freed buffers for a moment. The live part is the floor for this model at 8-bit KV. Three 1M-token sessions do not leave a 48 GB Mac room to run macOS. With 8 GB for the system my estimate is 2.3M tokens of context in total: two sessions of 1M, or three of about 750K.

The cache that evicted its own head is fixed for this setup and proven on the server: the same 398K-token session with 30 GB of free disk keeps all 195 blocks, and the next turn starts after 11 s where it read everything again. A review found cases the fix does not cover yet (the hot cache, a failed write, split-GDN models, the automatic size limit), so it is not offered upstream yet. The bound on the write pool made no difference at that size and waits for a measured case.

Reviews of the memory changes found two real defects, both fixed: a snapshot after several ragged commits copied every plain layer at once, and the alignment before a leave did the same to the packed ones. Combining the branches showed a third: a size check that read a cache through `state` realigned it and left one batch with two masks. The test for that failed on the combined build and on no branch alone.

Plain KV on a 64K document still does not gain from speculation (8.1 against 8.5 on main in one pair of runs, 8.3 against 9.5 in another) although its commits now move nothing. The cause is not known. 8-bit KV is the configuration used here.

Receipts: `benchmarks/receipts/quant/glimmer15/{all-fixes,memory-1m,store-398k-fixed}/`.

## 2026-12-19 23:05 Jerusalem · Slice 16 · The review, and the 988K run on the final build

An independent review found that the 21:20 numbers did not all come from one build. The 988K part ran before a fix for a failing test, the rest after it. The job scripts now stop when the engine's tests fail, and the 988K part ran again on the final build, 1,500 tests passing: three sessions at 5.7 tok/s each on 256-token answers (4.9 to 7.2, 12 answers) and 6.8 on 700-token answers (6.6 to 7.1, 6 answers), 45 GB peak, no aborts. The failing test covers the layout with a native last layer, which this run does not use.

The same review found a wrong median for even counts in three job scripts. The figures above are corrected in place, by at most 0.3 tok/s except plain KV on main, which was 8.5 and not 9.3. At 64K tokens the first round is left out because it compiles kernels. At 988K every round is counted.

The KV score above used prefill chunks, which take a different attention path than decoding. Scored again in blocks of 8 tokens, 16,384 positions, through the decode kernels: KL 0.0010, same top token 98.9%, perplexity 5.172 against 5.172. With the last layer native: 0.0010 and 98.8%.

The shared verify against main on fresh servers, one after the other, three sessions, tok/s each: short prompts 13.4 to 24.0, a 64K document 11.9 to 13.7. In the default layout 13.4 to 22.7 and 11.7 to 13.6. It is open as #6662. Both cache fixes are through their second review round and wait for their pull requests.

Receipts: `benchmarks/receipts/quant/glimmer15/{all-fixes/final-build,upstream/reviewed-heads,engine-probes,helpers}/`.

## 2026-12-20 00:55 Jerusalem · Slice 16 · A recipe that does not wait for merges, and a date that empties the cache

I built two sets of wheels from oMLX main `ac72c2f8` plus ten pull requests and two branches. Apple M5 Pro, 64 GB, macOS 27.2, MLX 0.32.5, 8-bit KV on all 13 global layers. No CUDA or PyTorch in the serving path.

On `glimmer15-recipe-1` one session generated 9,216 tokens in 229.5 s across 24 short answers, 40.2 tok/s overall (stock 24.0). Three sessions on short prompts: median 25.1 tok/s each (stock 13.4). Three on a 64K document: 17.6 each (stock 11.9). One at 988K: 14.2. The last two numbers exclude the first round. Three at 988K: 5.5 across all nine answers.

Both recipe builds quantized the drafter's remaining 11 BF16 linear layers to 4 bits, group 64. Stock left them in BF16. I missed this because the settings file said `false`. It had no version and oMLX discarded that flag during migration. The recipe now writes schema 4 and enables that pass explicitly to reproduce the measured configuration. The comparison includes the drafter difference.

On `glimmer15-recipe-2` three at 988K gave 5.4 tok/s each across nine answers, up to 6.8, with a 45 GB process peak. The [change](https://github.com/avifenesh/omlx/compare/glimmer15-recipe-1...glimmer15-recipe-2) adds a 50 ms wait after synchronization before clearing each large layer's buffers. I saw no panic on this Mac. The delay is a precaution for [oMLX #435](https://github.com/jundot/omlx/issues/435). The affected hardware remains untested.

At midnight the prompt template changed its date. That changed the first block of the cache key and forced a fresh prefill. The recipe now leaves the date empty. I tested a restart with that setting: 11,025 of 11,027 prompt tokens hit the cache (`nodate1.json`, `nodate2.json`). The 988K test used the date of the pre-existing cache.

Receipts: `benchmarks/receipts/quant/glimmer15/recipe/`.

## 2026-12-20 01:44 Jerusalem · Slice 16 · Public Mac install

I cloned the [recipe](https://github.com/avifenesh/glimmer15-mac-recipe) without credentials and installed the five public wheels on the same M5 Pro. I reused local weights after checking both sets of model files against the pinned Hugging Face revisions. The native kernels loaded. In `check.py`, six short answers had a median of 40.4 tok/s. Three batches of three gave a median of 24.7 each. All 15 hit the 384-token limit. These are throughput tests with different prompts from the earlier eight-task run.

For correctness I checked the answer to 19 + 23 and three image cards separately. The model answered 42, read the text in order on both the wide and tall cards, and identified the blue square, red circle and green triangle on the square card. The outputs stopped normally. Receipts: `benchmarks/receipts/quant/glimmer15/recipe/{check-engine2.txt,vision-engine2.json}`.

## 2026-12-20 01:51 Jerusalem · Slice 16 · Cache hits and video input

On the same public wheels a 64,286-token prompt took 163.09 s to the first token. The next turn reused 64,284 tokens and took 2.08 s. Five rounds of three sessions all hit the cache and all reached the 256-token cap. Median decode: 17.42 tok/s each, 17.59 after dropping round one, up to 18.58. No aborts or GPU timeouts. The dated cache used for the earlier 988K run was separate. A six-second inline MP4 returned HTTP 400: this engine rejects video for Glimmer.

I checked the explicit schema 4 settings on a new server. The log confirmed the same 11 drafter layers at 4 bits, group 64, and all 13 global layers at 8-bit KV. I ran the throughput tests before making the settings explicit. `benchmarks/receipts/quant/glimmer15/recipe/` holds `public-check.json` (short requests and configuration), `first-64k-engine2.json`, `three-64k-engine2.json` and `video-engine2.json`.

## 2026-12-20 02:15 Jerusalem · Slice 16 · Glimmer reads video on the Mac

The [model card](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) lists video input. The second engine returned HTTP 400 before a frame reached the model. The MLX vision tower already accepted a temporal grid, but the Glimmer processor only prepared images. I followed the [reference processor](https://github.com/huggingface/transformers/tree/main/src/transformers/models/muse_glimmer) for sample positions, the order of patches and timestamp markers. The [third engine](https://github.com/avifenesh/omlx/commit/c5c70c0d) samples at most 64 frames per clip, at 2 fps or less for long clips. It groups two frames per patch and counts the visual tokens against the context limit.

I ran the installed wheel on an Apple M5 Pro with 64 GB, macOS 27.2, MLX 0.32.5 and 8-bit KV. The same question on two six-second MP4s gave blue, red, green and then green, red, blue. The reversed clip reused zero prompt tokens. A replay of the first reused 1,378 of 1,380. Glimmer also read four colors in order across 40 seconds and identified the colors of two clips in one request. A malformed MP4 returned HTTP 400. The three image cards and the text question still passed.

These synthetic clips check frame order and cache isolation. They do not measure accuracy on natural scenes. Audio is ignored. The [receipt](benchmarks/receipts/quant/glimmer15/recipe/video-engine3.json) includes the wheel digest and responses. Run `check_video.py` from the [recipe](https://github.com/avifenesh/glimmer15-mac-recipe#video-input) to repeat the order and replay checks.

## 2026-12-20 03:21 Jerusalem · Slice 16 · Three 988K sessions, 5.12 to 6.45 tok/s each

I ran the third public engine and [the decode changes](https://github.com/avifenesh/omlx/compare/c5c70c0d...4ff42dd0) on the same 64 GB M5 Pro, macOS 27.2, MLX 0.32.5, oQ4e target, INT4 assistant and 8-bit KV on every global layer. CUDA and PyTorch are outside this serving path. For each build I ran three batches of three requests on the same stored document. Median round time fell from 80.98 to 67.95 seconds. All 18 responses reached the 256-token cap while reasoning. I missed the candidate's peak footprint when I changed the harness during the run. The HTTP results were complete.

MLX can run the affine projections for 16 input rows on the M5 tensor unit. Three requests with nine positions each exceed that width. With five positions each they fit. I also stopped passing a million-column mask to a packed attention kernel that already knows each row's padding and end. A mixed batch with a dense global layer still needs the mask. On the portable fallback the first query of a short row could see a later key. I reproduced it with a high-scoring future key, then passed the per-row mask to the tiled fallback. The same pair of decode changes raised the short median from 24.93 to 26.75 tok/s each and the 64K median from 15.59 to 16.76.

The group-128 projection prototype lost its advantage once I included the rest of the model. Fixed depth eight with the prototype gave 28.98 nominal tok/s per session during shared verification, against 28.92 without it. I dropped it. I also dropped the confidence thresholds tested in `million3`: one verified proposal ran faster on that document. The public comparison keeps adaptive depth. [Commands, timings and scope](benchmarks/receipts/quant/glimmer15/ceiling/).

## 2026-12-20 03:34 Jerusalem · Slice 16 · What the SSD reader brings back

MLX loads tensors lazily. The oMLX prefetch worker read 43.12 GiB for each of three sessions on the same 988K document, including every sliding-window snapshot. Reconstruction only uses the last one. I kept the full final block and all global KV, leaving 6.40 GiB of reads. The intermediate packed singleton that `extend` copies into a batch now holds views. I kept the delay before freeing large banks.

On `f6dc5aa9` on the same 64 GB M5 Pro with MLX 0.32.5, 8-bit KV and the same sampling settings, the median server time to first token fell from 27.49 s on engine 3 to 13.37 s. The median round of three 256-token responses fell from 80.98 to 57.65 s. Median decode was 6.27 tok/s per request, below the 6.45 with just the decode changes. Peak footprint was 45 GB. On a separate first-line recall check, three requests each at 64K and 988K all returned the identifier in the requested format and stopped normally.

I measured the real batched cycle with extra synchronizations. At 988K, two positions per session took 189.33 ms: 167.59 ms target, 19.59 ms assistant, 0.64 ms sampling. The isolated global layers account for about 86 ms of the target. Reading the projection weights and three packed global banks once at the 260 to 280 GB/s I measured takes 127 to 136 ms. A single-session target step took 89.03 ms against 78 to 84 ms for one read. Neither estimate includes the rest of the forward. The [receipts](benchmarks/receipts/quant/glimmer15/ceiling/) separate the synthetic probes from server measurements and include the cases that got slower on upstream main.

## 2026-12-20 04:32 Jerusalem · Slice 16 · The cost of reading Glimmer's weights

The installed build here is oMLX `glimmer15-recipe-4` (`f6dc5aa9`), including selective SSD prefetch and packed join views. The 03:21 entry measures the decode changes alone at `4ff42dd0`.

I replayed all 417 target projections on the installed fourth engine, same M5 Pro with 64 GB, macOS 27.2, MLX 0.32.5. The 15.14 GB of projection weights took 54.35 ms for one row and 58.72 ms for six rows. That works out to 278.51 and 257.79 GB/s against the best streaming median of 279.72. At 15 rows it took 66.45 ms, at 18 it took 82.44. MLX's own route beat the verify route on some shapes. In five rounds of three short responses I measured 69.29 versus 69.00 aggregate tok/s when bypassing verify routing for 6 to 16 target rows. At 988K the stable cycle was slightly slower. I kept the existing route.

On the installed wheel, three rounds of 512 generated tokens on the cached 988K document gave 14.44 tok/s for a single session and 8.00 each for three. I repeated both tests with a two-position draft block and one verified proposal: 14.67 and 7.75. All 24 requests stopped at the cap during reasoning. Median three-request wall time was within a second between the modes.

The projection stream is close to this Mac's read limit. Three independent packed KV banks still cost about 86 ms for the 13 global attention calls at two positions each. A trained assistant that gets more accepted tokens per target pass could move the limit. The [receipt](benchmarks/receipts/quant/glimmer15/ceiling/) records this operating point and the separate tests that returned completed answers.

## 2026-12-20 02:23 Jerusalem · Slice 17 · Flash expert widths on GB10

I sampled expert zero from 21 Mistral 5 Flash layers at revision `5941d164b2d55751022d52304750b9878eafac29`. On NVIDIA GB10, driver 580.196.07, PyTorch 2.14.0+cu130, CUDA 13.0, I compared the [TTGAI layer widths](https://huggingface.co/TTGAI/NemoChonk-Flash-422B-A24B-MXFP4-MXFP8-1xB300) with an allocation that minimizes the largest fraction of discarded ReLU² energy in any one expert. Each expert received the same 128 Gaussian latent inputs. In the [pilot](benchmarks/receipts/quant/flash/pilot.json), the largest FP32 relative L2 error fell from 0.082872 to 0.004570 at 175,951,104 versus 175,751,168 packed bytes, including a second copy of remapped down scales. The BF16 figures were 0.082883 and 0.005085. I used TTGAI's widths in my own encoder. No TTGAI weights, router, language task or serving kernel ran in this comparison.

With a separate 1e-12 energy limit on each expert, I measured 4.26e-7 maximum FP32 error at 183,606,272 bytes. The three comparisons took 3.30 s together and peaked at 468,918,272 bytes of CUDA allocation. Reassigning down-projection columns to new scale groups would add rounding error. I kept each column’s original group and tested both halves of a channel split on one device. [Research, format and replay commands](docs/quant/flash.md). The 195 GiB limit applies to the packed text payload. Full-model replay and two-device serving are separate gates.

The [RTX 4090 parity run](benchmarks/receipts/quant/flash/parity.json) passed 11 tests in 2.107 s on PyTorch 2.15.0+cu132, CUDA 13.2, safetensors 0.8.0 and NumPy 2.5.5. The first remote test run lacked NumPy for safetensors readback. All 11 also passed on the GB10. These tests exercise synthetic fixtures. They include the gradient of the clamped activation and exact reconstruction across all finite BF16 bit patterns.

## 2026-12-20 02:56 Jerusalem · Slice 17 · Variable-width expert graphs and Tether

I split each input projection by channels and tiled its matching output columns in groups of 128 for Flare. The two partitions recovered the same FP32 outputs as the Myron reader on 21 sampled experts. One rank of the [CUDA graph test](benchmarks/receipts/quant/flash/graph-compact.json) ran 10 routes per row on a GB10 with PyTorch 2.14.0+cu130 and driver 580.196.07. Median times for one, four and 64 rows were 0.311, 1.006 and 14.374 ms. Relative L2 errors against the BF16 matrix reference ranged from 0.00161 to 0.00317. This isolates the two projections, clamped activation and weighted sum with synthetic inputs. It excludes routing, communication, attention and the rest of the decoder.

Flash Tether consumes the previous committed readout and the pending token embedding. It predicts three positions together. During training a disagreement between the teacher and the observed continuation masks subsequent positions. I reconstructed the two original test splits of the registered Nemotron replay archive and excluded all 265 distinct prompt hashes before choosing training or development rows. The training and reload test used a synthetic sequence. Actual acceptance and service speed require the trained checkpoint and exported cores.

## 2026-12-20 03:19 Jerusalem · Slice 17 · Flash conversion memory

Linux stopped the first conversion after five expert layers. The process held 87,168,676 KiB of anonymous memory when the host ran out. The log does not isolate the allocation responsible. I switched the source reader to `pread`, bounded the BF16 exponent lookup to 8,388,608 entries at a time, capped the CUDA allocator at 16 GiB and added a 20 GiB host reserve. I track reserved bytes alongside live tensors because [PyTorch caches CUDA allocations](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management).

On a GB10 with PyTorch 2.14.0+cu130, CUDA 13.0 and driver 580.196.07, the [bounded conversion check](benchmarks/receipts/quant/flash/bounded-probe.json) reproduced all five encoded fields of the 262,144 × 5,632 input embedding and every decoded BF16 bit. The check took 28.06 s and peaked at 8.97 GiB of reserved CUDA memory. The first 64 experts in layer 5 reproduced the original loss and size curves exactly. This check covers one matrix and a subset of one layer.

## 2026-12-20 03:23 Jerusalem · Slice 17 · Down-projection scales per rank

Each half of an expert needs the scales for its own columns. A boundary can split a group of 32 between the two halves, so I kept shared groups on both ranks and renumbered the rest in source order. On the GB10 host CPU with PyTorch 2.14.0+cu130, I checked [both halves of 21 experts](benchmarks/receipts/quant/flash/scale-groups.json) at a discarded energy limit of 1e-12. Each half used 103 to 122 of the 224 groups. Padding the sample to 122 groups took 7,870,464 bytes for both ranks, down from 14,450,688. Every code and scale lookup matched. The full export pads each layer to its own maximum across 512 experts, so the sample cannot establish total savings.

## 2026-12-20 03:31 Jerusalem · Slice 17 · Flash teacher replay

The shortcut reads the residual streams before the mixer, so it can group tokens across batches without changing the attention inputs. I used the same dispatch and restore pattern as [Megatron Core](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/token_dispatcher.py) and kept each token’s ten outputs in router order for the FP32 sum. Myron reads each active expert once per layer and limits each projection to 4,096 rows.

The [GB10 check](benchmarks/receipts/quant/flash/shortcut.json) used layer 5 with the router restricted to the first 21 real experts, synthetic BF16 streams and four batches of 32 × 16 tokens. With PyTorch 2.14.0+cu130, CUDA 13.0 and driver 580.196.07, the median of five measurements fell from 191.84 to 52.01 ms. Expert reads fell from 82 to 21. The router chose the same IDs, and the relative L2 difference was 0.0000701. Peak allocated CUDA memory rose from 346 to 396 MiB. Conversion shared the GPU, and the test excluded disk access, attention and the rest of the model.

## 2026-12-20 03:52 Jerusalem · Slice 17 · Flash replay inputs

The original replay joined a question and a reply with two newlines. Flare’s Mistral 5 template adds settings and instruction tokens, and the archive contains many incomplete reasoning traces. I used the template’s single-turn text segments, skipped questions over 128 tokens and kept partial replies without adding an end marker. The 384-token limit cuts 379 of 512 replies. Each domain contributes 96 reasoning prefixes and 32 direct replies. This sample covers early generation more often than endings.

On the GB10 host, [all 512 input sequences](benchmarks/receipts/quant/flash/replay-inputs.json) matched the Flare tokenizer on the same segments. None overlapped the 265 archived validation prompt hashes. The 416 training prompts contain 109,599 labeled positions. Another 48 prompts select the epoch and 48 are reserved for a separate reload check. Each split has equal counts from software, prose, structured output and agentic tasks.

## 2026-12-20 03:56 Jerusalem · Slice 17 · Full Flash conversion

The [conversion manifest](benchmarks/receipts/quant/flash/myron-flash.json) covers all 36 routed layers and 18,432 experts. Myron narrowed 6,600 experts, retaining 112,848,128 of 132,120,576 channels. The discarded fraction under the energy proxy was zero at the precision used. The largest relative L2 difference across experts was 6.64e-7 on 64 synthetic inputs per expert. The two-rank text budget includes duplicate scale tables and totals 191.71 GiB. The projected Flare layout expands BF16 and scale values to 204.08 GiB before graphs, cache or draft weights. The single-GB10 conversion took 2,152 s with PyTorch 2.14.0+cu130, CUDA 13.0 and driver 580.196.07. It reserved up to 10.10 GiB through the CUDA allocator.

I also compared [two rank-local CUDA graphs](benchmarks/receipts/quant/flash/compact-width-bench.json) on one GB10 with PyTorch 2.14.1+cu132. The optimized graph converts two E2M1 values per instruction and uses the fixed 32-column scale boundaries for full-width experts. At four rows, the median fell from 1.403 to 1.070 ms on synthetic full-width weights and from 0.665 to 0.568 ms on the actual layer 5 bank. Both graphs produced identical BF16 outputs at 1, 4 and 64 rows with synthetic inputs. A separate two-host layer 5 check exercised every expert and returned identical rank outputs after the reduction. These measurements cover expert execution only.

## 2026-12-20 04:14 Jerusalem · Slice 17 · Paired language replay

I compared the full vocabulary after every input token in [five short passages](benchmarks/receipts/quant/flash/eval-bounded.json). On one GB10, with PyTorch 2.14.0+cu130, CUDA 13.0 and driver 580.196.07, each arm chose its own expert routes and used BF16 keys and values. The packed and native models agreed on 259 of 262 next-token choices. They disagreed once each on Hebrew, math and JSON. Token-weighted mean KL was 0.001219 nats. Mean NLL was 1.31128 for native and 1.30920 for packed. The run took 966.90 seconds including checkpoint checks and peaked at 7.75 GiB of allocated CUDA memory.

JSON had the largest mean KL, 0.002770, and the largest single-position KL, 0.06104. Route overlap fell as low as 87.97% including padding. The energy proxy alone missed this effect. Changing matrix width can change BF16 reduction order even when every removed output column is zero. This comparison leaves long-context retrieval, served precision and task quality open.

## 2026-12-20 04:32 Jerusalem · Slice 17 · Flash teacher and two-host diagnostics

I streamed the packed teacher through [512 single-turn conversations](benchmarks/receipts/quant/flash/harvest.json) on one GB10 with PyTorch 2.14.0+cu130 and driver 580.196.07. The 384-token cap kept every question intact and cut 379 replies short. I scored 135,079 reply positions in 940.16 seconds, or 143.68 scored positions per second including file checks and feature writes. Peak CUDA allocation was 22.72 GiB. Mean NLL was 1.024 nats, lowest for software at 0.921 and highest for prose at 1.187. I checked the stored token IDs and masks against the archive. The split provided 108,351 training anchors, 12,690 for epoch selection and 12,502 for verification.

Flare's equal split needed more RAM than the second Spark had available. I split the expert channels 55/45, dropped additional columns only when all down-projection codes had zero magnitude and packed the exponents relative to a local minimum. I kept the original exponent bytes whenever a delta exceeded 15. Layer 5 occupied 1,219,142,148 and 1,001,818,884 bytes on the two ranks. The two ranks produced identical reduced outputs at 1, 4, 52, 128, 256 and 512 rows. The largest relative L2 against unsharded PyTorch was 0.003064.

With PyTorch 2.14.1+cu132 on the second GB10, [grouping 256 synthetic input rows by expert](benchmarks/receipts/quant/flash/grouped-prefill.json) took 6.04 ms versus 30.45 ms for separate matrix-vector products on the same layer 5 weights. The router selected ten of 512 experts per row. [Three indexed draft draws](benchmarks/receipts/quant/flash/shortlist-bench.json) took 0.102 ms versus 0.185 ms for dense staging with the same synthetic scores at batch one. I measured individual CUDA graphs during other qualification work. Both measurements exclude inter-rank communication and target verification.

I served a [four-block diagnostic](benchmarks/receipts/quant/flash/diagnostic-native.json) with two RoCE links and native Flare. The export timed out during assembly after transfer. I verified both staged inputs and resumed the native assembly and signing step. Each mode returned 101 tokens across seven requests, and each restored the 13-token preamble six times. All seven first tokens matched across plain decode and MTP. The repeated 216-token prompt produced different continuations at the same seed in both modes. This truncated model tests the serving path only.

## 2026-12-20 04:35 Jerusalem · Slice 17 · Trained Flash Tether

I [trained Tether](benchmarks/receipts/quant/flash/train.json) for 24 epochs on one GB10 with PyTorch 2.14.0+cu130. The run took 67.23 seconds and peaked at 4.64 GiB allocated. I selected [epoch 22, counting from zero](benchmarks/receipts/quant/flash/draft.json), by mean development yield across four domains. Training loss fell to 0.0056 while development yield leveled off near 1.75. That gap makes the independent check important.

I reloaded the BF16 weights in a fresh process. On [12,502 anchors from 48 separate conversations](benchmarks/receipts/quant/flash/verify.json), the first proposal matched the teacher’s most likely token 46.85% of the time. Counting the pending token, Tether scored 1.774 tokens per anchor versus 1.041 for always proposing the most frequent training token. Prose was lowest at 1.641 and structured output highest at 1.880. Later positions count only while the proposals match the teacher and the replay follows the same prefix. Sampling and target verification can produce different acceptance rates in service.

Flare loaded the same draft with PyTorch 2.14.1+cu132. All [307,249,152 scores](benchmarks/receipts/quant/flash/flare-score-parity.json) matched after aligning columns by token ID. Sorting the vocabulary for indexed sampling changed the winner of 143 tied maxima out of 37,506 proposals. With ascending token IDs the replay score was 1.775. The stored drafter adds 37,032,448 bytes including its vocabulary.

## 2026-12-20 04:42 Jerusalem · Slice 17 · Unequal expert partitions

I checked every routed layer in the [resident layout](benchmarks/receipts/quant/flash/resident-inventory.json). Rank zero stores 97,051,272,080 bytes of expert weights and rank one stores 79,550,375,312 bytes. The total text payload fell from 204.08 GiB in the equal split to 194.95 GiB. Flare validated 4,143 tensors including Tether, archived MTP and vision. Ignition estimated 114.87 and 98.57 GiB for the one-request Tether export on two GB10s, with 116.09 and 99.82 GiB available. Native MTP would need 117.89 and 101.59 GiB. The estimates include a reserve and still require an actual load check.

## 2026-12-20 04:53 Jerusalem · Slice 17 · Flash decode projections

Myron preserves the MXFP4 scale group for every remaining column. I checked when Flare can calculate that group from the column number. A single missing column can invalidate the shortcut, so the loader compares the entire map with `column // 32` separately for each expert. On layer 86, 507 of 512 experts per rank passed. On layers 5 and 16, none did. I kept the original up-projection reduction after a different tile size changed BF16 results on synthetic inputs.

I ran the [routed projections](benchmarks/receipts/quant/flash/decode-grid.json) on one NVIDIA GB10 with PyTorch 2.14.1+cu132 and CUDA 13.2. I timed the two rank slices separately, alternating the original and revised CUDA graphs. All 18 combinations of layer, rank and width gave identical outputs on 52 input rows with synthetic routes. At width four on rank zero, median time fell from 1.562 to 1.175 ms on layer 86 and from 0.461 to 0.433 ms on layer 16. Layer 5 took 0.632 ms, up from 0.613 ms. These timings exclude communication and the rest of the decoder.

On the two Sparks, I repeated the layer 5 reduction at capacities 1, 2, 4, 52, 128, 256 and 512. Both ranks returned identical values. The largest relative L2 error against the unsharded calculation was 0.003064. In a separate four-block native test, Tether restored a 21-token prompt and resumed generation for a second choice. Repeating a 216-token prompt at the same seed matched the first five likelihoods but diverged at the second sampled token.

## 2026-12-20 05:04 Jerusalem · Slice 17 · Signed Flash export

I [exported all 52 blocks](benchmarks/receipts/quant/flash/native-export.json) across two NVIDIA GB10s with PyTorch 2.14.1+cu132 and CUDA 13.2. Ignition captured 14 CUDA graphs on each host. The text core includes plain decode and Tether with one, two or four target rows. It handles one request at a time with 256-token prefill. Native MTP and vision stayed in the source checkpoint.

The first full load left too little free memory for the 8 GiB compiler reserve. I disabled ahead-of-time compilation of the maintenance functions. The second run stopped at the last expert bank because loading it would have left less than 4 GiB free. Splitting the BF16 embedding table by column saved 1.375 GiB on each Spark. I reassembled the two halves exactly and used a row gather for both the target and Tether. The final export retained 106.73 and 90.43 GiB on the two hosts, including numeric weights and fixed storage. The lowest observed system memory available during export was 4.35 and 3.06 GiB. Serving allocates cache separately.

## 2026-12-20 05:13 Jerusalem · Slice 17 · Plain decode through native Flare

I served the [signed text core](benchmarks/receipts/quant/flash/native-export.json) with `flare run`, two GB10s, driver 580.196.07, two RoCE rails, one request at a time, a 65,536-token cache and a 3 GiB reserve on each host. I used the model defaults, low reasoning effort and seed 1220. Startup took 337.3 seconds. The second Spark read its files over SSHFS, spending 129.2 seconds on verification and 184.5 seconds on weight loading.

The [plain baseline](benchmarks/receipts/quant/flash/native-plain.json) delivered 12.19 generated tokens/s over 756 intervals. Counting the prompt and first token gave 11.75 tokens/s. I measured three cold repetitions each of code, prose, Hebrew and JSON prompts, after a separate warmup. All 12 stopped during reasoning at the 64-token cap. Median first generated token latency was 279 ms. The 216-token prompt took 383 ms to the first token with a 13-token prefix hit and 13 ms on full restore. The two continuations agreed for four tokens before sampling different fifth tokens at the same seed. All five comparable modes agreed.

The served model matched the packed teacher's first choice on 143 of 144 positions. The mismatch was in software at reply offset 16. Mean NLL was 2.491 served and 2.499 for the teacher. Twelve archived replies began with answer text where the teacher expected the reasoning opener. Those positions alone averaged 20.39 NLL in Flare. I kept them in the aggregate and recorded scores by segment and offset. In a separate check, I replayed 92 generated prefixes from scratch. The top choice agreed at 91 positions. The one disagreement had a 0.011 log-probability margin.

## 2026-12-20 05:21 Jerusalem · Slice 17 · Adaptive Tether on both Sparks

I enabled [adaptive Tether](benchmarks/receipts/quant/flash/native-adaptive.json) on the same 52-block core and both GB10s. The 12 cold requests went from 12.19 to 13.33 generated tokens/s, a 9.3% gain. All 12 were faster. Including prompt processing, throughput rose from 11.75 to 12.78 tokens/s. Median first generated token latency was 280 ms, compared with 279 ms for plain decode. Both modes reached 64 tokens during reasoning on every timed request.

The target accepted 140 of 589 first proposals. The 27 second and 26 third proposals all failed to extend the accepted prefix. Flare used one proposal in 562 of 616 rounds. Average GPU time was 82.68 ms with zero proposals, 91.57 ms with one and 109.94 ms with three. These widths ran on different positions chosen by the scheduler. At 91 of 92 generated prefixes, a fresh prefill agreed with the committed target's top choice.

I also let four short requests finish naturally. The model gave the expected answers for arithmetic, Hebrew, JSON and a Python expression. The first visible text arrived after 2.26 seconds at the median. These are four functional checks; broader task accuracy is still open.

## 2026-12-20 05:24 Jerusalem · Slice 17 · Recover the Flash sampling probabilities

The first Tether learned the teacher's most likely token. Flare samples at temperature 1 with min-p 0.005. Following the [overlap objective](docs/quant/flash.md#match-the-sampling-distribution), I projected the frozen readouts again on a GB10 with PyTorch 2.14.0+cu130 and CUDA 13.0. All 196,096 modes matched the first harvest. The [128 saved probabilities](benchmarks/receipts/quant/flash/overlap-targets.json) retained 99.923% of target mass on average across 135,079 reply positions but only 1.60% at the worst position. This took 66.34 seconds with 10.28 GiB peak CUDA allocation.

I [recomputed all 206 rows](benchmarks/receipts/quant/flash/overlap-complete.json) that filled the 128 slots. One had 7,599 nonzero probabilities among Tether's 8,192 token IDs. Every probability shared with the original slice matched exactly. This pass took 28.28 seconds with 9.22 GiB peak CUDA allocation. The new labels keep the original split and continuation limits, including the 379 shortened replies.

## 2026-12-20 05:26 Jerusalem · Slice 17 · Tether with soft labels

I [trained for eight more epochs](benchmarks/receipts/quant/flash/overlap-train.json) on the same 108,351 training positions. The GB10 took 50.84 seconds under PyTorch 2.14.0+cu130 with 10.83 GiB peak CUDA allocation. I kept FP32 master weights and evaluated BF16 after each epoch. All eight epochs improved both development metrics. The last [checkpoint](benchmarks/receipts/quant/flash/overlap-draft.json) had the best recorded prefix mass.

In a fresh process on the [12,502 verification positions](benchmarks/receipts/quant/flash/overlap-verify.json), first-proposal overlap rose from 44.38% to 46.70%. The prefix score rose from 1.717 to 1.749 with gains in all four domains. Both scores use the recorded histories. The target can visit other histories in a live request.

I compared the [Flare loader and trained module](benchmarks/receipts/quant/flash/overlap-flare-parity.json) under PyTorch 2.14.1+cu132. All 307,249,152 logits matched within that environment. Comparing the training and serving environments at batch 256, the relative L2 difference was 0.00189 and 57 of 37,506 top choices changed. Toggling reduced-precision BF16 reductions in the serving environment left all winners unchanged. The greedy replay yield was 1.79691 on the training build and 1.79651 on the serving build.

## 2026-12-20 05:40 Jerusalem · Slice 17 · One proposal per round

I fixed the original Tether at [one proposed token](benchmarks/receipts/quant/flash/native-one.json) per round with `--mtp-draft-tokens 1 --no-mtp-adaptive-verification` on the same two GB10s. Flare delivered 13.90 generated tokens/s across the 12 cold requests. That was 14.0% above plain decode and 4.3% above adaptive verification. The target accepted 162 of 576 proposals. Each of 594 rounds took 91.50 ms on average. The 64-token samples all stopped inside reasoning. The four separate short answers were correct and took 1.93 seconds to first visible text at the median.

Replaying 92 prefixes from scratch matched 90 top choices. Both disagreements had log-probability margins below 0.020. All 16 sampled tokens matched after restoring the repeated 216-token prompt, though the alternative scores differed. I kept the same seed across widths. The number of sampling draws and the visited histories can change with the width, so this comparison measures the complete serving policy.

## 2026-12-20 05:45 Jerusalem · Slice 17 · Replace the draft without loading the target again

The second GB10 fell 451 MiB short of the 4 GiB reserve at the last expert bank during another full export. I released unused buffers and avoided a copy on each network read. The next attempt still fell 294 MiB short. I kept the reserve and added a [CPU refit path](benchmarks/receipts/quant/flash/native-refit.json) to Flare for replicated BF16 tensors in local development cores.

The converter checked the existing signatures and every payload. It matched each named tensor against its expected bytes, wrote a separate signed directory and verified the result. The two verification passes covered 211,131,707,079 bytes each and took 52 and 50 seconds. I checked all 104 target layer files, eight execution files, two frontend assets and the shortlist. They were identical. Every changed weight byte belonged to one of the six BF16 draft tensors. Both rank descriptions matched after substituting the two updated payload IDs, including all 14 CUDA graphs per rank.

## 2026-12-20 05:54 Jerusalem · Slice 17 · Distilled Tether on two GB10s

I ran the [distilled draft](benchmarks/receipts/quant/flash/native-soft-one.json) with one proposal per round. Native Flare used the same target graphs prepared with PyTorch 2.14.1+cu132 and CUDA 13.2. The driver was 580.196.07. Across four cold prompts repeated three times, delivery rose from 13.90 to 14.27 generated tokens/s, up 2.6% over the original Tether and 17.0% over plain decode. Ten of twelve pairs improved over the original draft. The target accepted 176 of 562 proposals, up from 162 of 576. Mean round time changed from 91.50 to 91.29 ms. Recomputing 92 prefixes from scratch matched all 92 top choices.

The 64-token budget ended during reasoning on all twelve requests. Including prompt processing, I measured 13.63 tokens/s. On four separate questions, all answers finished correctly but median time to first visible text rose from 1.93 to 2.02 seconds.

I tested the [draft calibration](https://arxiv.org/abs/2611.33111) idea with the [single-proposal objective](https://arxiv.org/abs/2612.04869). Each trial divided the original BF16 head in FP32 and rounded back to BF16. The [ten temperatures](benchmarks/receipts/quant/flash/overlap-calibrate.json) took 12.59 seconds on one GB10 under PyTorch 2.14.0+cu130, with 10.83 GiB peak CUDA allocation. Among 12,690 development anchors, temperature 0.7 raised first-proposal overlap from 46.03% to 46.95%. That fell short of my one-percentage-point gate. I kept the unscaled draft for serving.

## 2026-12-20 06:02 Jerusalem · Slice 17 · Where Flare spends a verification round

I profiled the signed distilled core on both GB10s with [Nsight Systems 2025.3.2](benchmarks/receipts/quant/flash/native-trace.json). I tied kernel events to CUDA graph launches and checked the launch count against Flare’s counters. Both ranks ran 76 rounds at width two, with the same 1,467 kernel nodes per round within each rank. The median span from first kernel to last was 91.72 ms on each host. The separate uninstrumented run averaged 91.29 ms per round.

BF16 matrix-vector projections took 71.05 and 72.24 ms of summed kernel time per round. That includes 30.08 and 30.59 ms for the 40 fused GDP input projections. Each host stores 6.92 GB of weights for those projections alone. Reading them once per round would require about 230 and 226 GB/s during those kernels, against [273 GB/s peak per Spark](https://docs.nvidia.com/dgx/dgx-spark/hardware.html). The driver did not expose unified memory traffic. Routed expert projections took 19.65 and 15.73 ms on a side stream. Some kernels overlap, so their times cannot be added to predict serving speed.

## 2026-12-20 06:04 Jerusalem · Slice 17 · Train for one proposal

The first 63 proposal opportunities matter most in a 64-token test. I doubled their weight in the first-position overlap loss and kept a smaller loss on the full three-position block. I [trained for 12 more epochs](benchmarks/receipts/quant/flash/single-train.json) on the same 108,351 training positions. On one GB10 with PyTorch 2.14.0+cu130, training and development scoring took 83.56 seconds with 10.83 GiB peak CUDA allocation. I tested the unscaled head and the temperature selected on development prompts. Six of the 24 combinations gained a full percentage point of overlap both early and overall without reducing prefix mass. I froze [epoch 11 with temperature 0.7](benchmarks/receipts/quant/flash/single-draft.json) before verification.

On the [48 verification prompts](benchmarks/receipts/quant/flash/single-verify.json), first-proposal overlap rose from 46.70% to 48.34% across 12,502 recorded positions. On the first 3,015 eligible positions across those prompts it rose from 54.24% to 55.82%. Each domain improved. The [loaded Flare head](benchmarks/receipts/quant/flash/single-flare-parity.json) matched all 307,249,152 Myron logits under PyTorch 2.14.1+cu132. Switching from the training build to the serving build changed 49 of 37,506 top choices. These are replay results. Live acceptance requires a separate run.

## 2026-12-20 06:18 Jerusalem · Slice 17 · Loading the second Spark

The second Spark had 42 GiB of free disk for a 90.1 GiB weight shard. I used a read-only SSHFS mount with four connections. A single file can occupy just one connection. I changed Flare to start larger verification jobs first and interleave GPU upload reads across files on FUSE. Both ranks still verify the full signed payloads. The [matched plain launches](benchmarks/receipts/quant/flash/native-reader.json) took 337.3 and 278.3 seconds to start. Loading the peer’s weights took 184.5 and 130.1 seconds. That is one launch per build, with no control over filesystem cache state.

On [twelve short requests](benchmarks/receipts/quant/flash/native-reader-plain.json), plain decode stayed close to the original rate at 12.22 versus 12.19 generated tokens/s. All four short answers were correct, with median time to visible text of 3.28 seconds. The 48 separate verification prompts reached 12.15 tokens/s. Only one request closed its reasoning segment within 64 tokens.

I added `myron.quant.flash_reference` to rebuild the private likelihood probes from the training build’s readouts on one GB10 under PyTorch 2.14.0+cu130. All 144 positions matched exactly. `myron.quant.flash_native` checks each nested prefix and marks the 12 archived answers that omit the expected reasoning opener. Their first tokens averaged 20.39 nats of negative log likelihood. The other 132 positions averaged 0.863 nats on Flare and 0.872 on the teacher. The two native builds produced identical recorded likelihoods at all 144 positions.

I also [refitted the one-proposal draft](benchmarks/receipts/quant/flash/single-refit.json) into a separate signed core. The converter verified 211,131,707,079 bytes twice. All 104 target layer files, eight execution files, two frontend assets and 14 graph descriptions per rank matched the original target. I checked every differing weight byte against the six replacement tensors.

## 2026-12-20 06:31 Jerusalem · Slice 17 · Exact repeats and changed questions

The [draft trained for one proposal](benchmarks/receipts/quant/flash/native-focused-one.json) reached 13.96 generated tokens/s versus 12.22 plain on the 12 short requests. I used native Flare on two GB10s with the same reader build and target graphs prepared under PyTorch 2.14.1+cu132. The short test ended inside reasoning every time. Four separate answers finished correctly, with a median 1.97 seconds to visible text. Fresh prefills matched 89 of 92 top choices, including all 20 positions identified from token bursts. The largest disagreement margin was 0.193 nats. The repeated 216-token prompt diverged after eight tokens.

I put a question after a list of facts in the same user message. I asked for nine values in order, repeated the message, then changed which nine values I requested. All six answers across the two list lengths were correct. A 3,136-token prompt took 5.82 seconds to the first token and 11.58 ms on repeat. A 9,285-token prompt took 16.33 seconds and 10.93 ms on repeat. Changing the question left 3,099 or 9,248 shared tokens but only 13 reusable tokens. Flare had a checkpoint at the end of the instruction. The facts ended inside that instruction.

## 2026-12-20 06:54 Jerusalem · Slice 17 · Four matched serving runs

I compared the [same 48 verification questions](benchmarks/receipts/quant/flash/native-cohort.json) on the same two GB10s, with the same native Flare binary, signed target weights, CUDA graphs prepared with PyTorch 2.14.1+cu132 and one active request. Each domain contributed 12 questions. The tokenizer reproduced all 3,722 input tokens exactly. Each request started cold, used a fixed seed per prompt and generated 64 tokens with EOS ignored. No speculative response closed its reasoning segment within that budget. These rates measure delivery between the first and last generated tokens.

| Policy | Generated tokens/s | Including prefill | Accepted / offered | Wins vs plain |
| --- | ---: | ---: | ---: | ---: |
| Plain | 12.15 | 11.55 | — | — |
| Original Tether | 13.58 | 12.81 | 587 / 2,355 | 47 / 48 |
| Probability-distilled Tether | 13.77 | 12.98 | 618 / 2,331 | 47 / 48 |
| Tether trained for the first proposal | 14.06 | 13.23 | 675 / 2,268 | 48 / 48 |

The last draft beat plain decode by 15.66%. The 95% interval was 13.55% to 17.83% across 10,000 paired resamples within domains. The interval excludes variation between server launches. It beat the original draft by 3.52% and the probability-distilled draft by 2.04%. The ranking changed on the four shorter prompts repeated three times: [original](benchmarks/receipts/quant/flash/native-reader-one.json) 13.92, [probability-distilled](benchmarks/receipts/quant/flash/native-reader-soft-one.json) 14.35 and [first-proposal](benchmarks/receipts/quant/flash/native-focused-one.json) 13.96 tokens/s. All three answered the four separate short questions correctly.

With the probability-distilled draft I repeated the nine-value retrieval test in two formats. Changing the question inside a 9,285-token message took 16.15 seconds to the first token. Placing the facts in a completed user turn with an assistant acknowledgement produced a 9,300-token prompt. Flare restored 9,255 tokens for the changed question and took 276 ms. All 12 answers were correct. The two formats use different token sequences. A cold request still took 16.72 seconds in the second format.

## 2026-12-20 07:05 Jerusalem · Slice 17 · Smaller peer reads

I tested [smaller staging buffers](benchmarks/receipts/quant/flash/native-staging-plain.json) against [interleaved reads](benchmarks/receipts/quant/flash/native-reader-plain.json) with plain decode on the same signed Flare core on two GB10s. The graphs came from PyTorch 2.14.1+cu132. The second host loaded 90.1 GiB over SSHFS in 119.0 seconds versus 130.1. Verification took 125.5 seconds versus 122.0. Startup took 273.8 seconds versus 278.3. I kept the interleaved reader. Its four launches ranged from 267.2 to 281.4 seconds, so one 4.5-second difference gives little evidence of an additional gain.

The 144 recorded likelihoods were byte-identical. The smaller buffers gave 12.28 tokens/s on the short test and all four natural answers passed. The repeated 216-token prompt diverged after 11 generated tokens. Fresh prefills matched 90 of 92 target modes, with a maximum disagreement margin of 0.143 nats. Plain decode shows variation too.

## 2026-12-20 07:26 Jerusalem · Slice 17 · Verification width and cache boundaries

I compared [one proposal, three proposals and adaptive verification](benchmarks/receipts/quant/flash/native-depths.json) on the same signed core and native Flare binary on two GB10s. PyTorch 2.14.1+cu132 prepared the graphs. On the 48 cold prompts, fixed one reached 14.06 generated tokens/s, [adaptive](benchmarks/receipts/quant/flash/native-focused-adaptive.json) 13.79 and [fixed three](benchmarks/receipts/quant/flash/native-focused-three.json) 12.42. Plain decode reached 12.15. Adaptive beat fixed one on 16 prompts, fixed three on five. The adaptive run closed reasoning once within the 64-token budget. Each policy answered the four separate short questions correctly.

Three proposals saved 78 verification rounds across the 48 prompts but each round took longer. On the separate short workload, fixed one and fixed three both accepted 163 tokens over 593 rounds. Their mean GPU times per round were 91.30 and 106.38 ms. Fixed three accepted 18 proposals at position two and none at position three. I kept fixed one for this draft and workload. I measured no general hardware ceiling.

I [replayed the same tokens](benchmarks/receipts/quant/flash/native-prefix.json) at every fixed-one disagreement and the position before it. The three disagreements cover two distinct histories because an original request and its repeat still shared the same tokens. All 32 paths hit the intended prefix lengths. An exact restore reproduced all five cold log probabilities at every position. Priming only the first 13 tokens changed the most likely token at both disputed histories, matching the original generated modes. The previous positions kept the same top choice throughout. These selected cases show sensitivity to prefill boundaries. They do not isolate a kernel or establish same-seed repeatability. The largest disagreement margin in the separate adaptive run was 0.309 nats.

## 2026-12-20 07:28 Jerusalem · Slice 17 · Refit source identity

The diagnostic and full checkpoints contain identical original Tether weights. I added a [check against the signed preparation path](benchmarks/receipts/quant/flash/refit-binding.json) and tested the rebuilt binding on the CPU of one GB10 host with a 12 GiB memory limit. Supplying the full checkpoint as the base for a four-block core failed before creating any output. With the correct base, both ranks kept all four layer files and received the six replacement BF16 tensors. Flare verified 10,861,451,753 bytes before and after the update. The two full serving refits used the earlier binding and have separate file comparisons.

## 2026-12-20 07:46 Jerusalem · Slice 17 · Time to a complete answer

I let [six cold requests](benchmarks/receipts/quant/flash/native-answers.json) finish naturally on each of three native Flare launches. All 18 responses stopped within 768 tokens, closed reasoning and returned the exact JSON values and types requested. The tasks covered inventory arithmetic, a Hebrew sorting instruction, Python evaluation, a midnight train connection, a 12-row table and filtering records. I used one active request on two GB10s, the same binary and target weights, PyTorch 2.14.1+cu132 for graph preparation, low reasoning effort and matched per-task seeds. I checked the rendered prompt IDs and sampling defaults on every pair.

| Method | Generated tokens | Median first visible text | Median finish | Total response time |
| --- | ---: | ---: | ---: | ---: |
| Plain | 670 | 4.91 s | 7.47 s | 56.32 s |
| First-proposal Tether | 622 | 4.58 s | 6.19 s | 47.44 s |
| Probability-distilled Tether | 667 | 4.06 s | 5.93 s | 47.20 s |

The probability-distilled draft finished all six requests faster than plain decode and cut total response time by 16.2%. The two drafts finished within 0.25 seconds of each other in total and generated different token counts. Six single runs give little evidence for choosing between them. The first-proposal draft remains the default based on the larger fixed-length comparison. The launcher checked authentication and one arithmetic answer before each run. Startup took 265.5 to 267.2 seconds, excluded from the response timings.

## 2026-12-20 10:40 Jerusalem · Slice 17 · Native MTP on two GB10s

With over 115 GiB available on each Spark, I could [export the original MTP layer](benchmarks/receipts/quant/flash/balanced-export.json) alongside plain text generation. I split the 110,535,680 routed channels equally to the nearest 128-channel tiles within each layer. This left 55,269,120 channels on the first host and 55,266,560 on the second. The largest difference from the 55/45 Tether run is the placement of the same expert values. Native MTP also needs its own cache and a replicated embedding.

Flare with PyTorch 2.14.1+cu132 captured 14 graphs per rank in a 588.7-second export. The two ranks verified 220,484,907,482 bytes in total. Available memory stayed above 6.11 GiB on both hosts. The kernel argument scan flagged values inside gaps in the address range, as it also did on the Tether export. It cannot distinguish numeric constants from stale pointers. Both signatures passed inspection. Generation and likelihood checks are separate.

## 2026-12-20 11:08 Jerusalem · Slice 17 · First GDP mixer

The native trace put about 30 ms per verification round in the 40 Gated DeltaProduct input projections. I tested the [optional MXFP8 projections](benchmarks/receipts/quant/flash/gdp-mxfp8.json) on the first mixer with PyTorch 2.14.1+cu132 on one GB10. Each TP2 slice ran separately. At width four, the two medians fell from 0.792 and 0.808 ms with BF16 to 0.431 and 0.426 ms with MXFP8. I used nine CUDA event intervals of 40 graph replays each.

I checked 144 suffixes of the 48 held-out prompts, resetting state for each one. Only 56 final tokens were distinct. At width four there were 104 distinct suffixes. After summing the partial outputs in FP32, the aggregate cosine was 0.99966 and the worst token cosine was 0.99947. Relative L2 error was 2.61%. These local measurements exclude communication, recurrent history and downstream routing. BF16 remains the reference until a full lower-precision core passes the generation and likelihood checks.

## 2026-12-20 11:19 Jerusalem · Slice 17 · Native MTP delivers 21 tokens/s

I ran the [balanced signed text core](benchmarks/receipts/quant/flash/native-balanced.json) through the same Flare executable as the Tether comparison on two GB10s. The core used BF16 GDP projections and the original MTP layer. I kept one request active, the same 48 cold prompts, sampling defaults and seeds, and a 65,536-token KV allocation. The rates below count the 63 delivery intervals in each 64-token sample. They exclude startup and prompt processing.

| Policy | Delivered tokens/s | Accepted / offered | Tokens per round | Prompts above 25 tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Balanced plain | 12.23 | — | 1.00 | 0 |
| Adaptive MTP, up to three proposals | 21.05 | 1,890 / 3,100 | 2.67 | 6 |
| Fixed three proposals | 21.06 | 1,913 / 3,139 | 2.72 | 8 |

Fixed three won 21 of 48 prompt pairs against adaptive. Its aggregate advantage was 0.05%, with a paired 95% bootstrap interval of −2.41% to +2.64% across prompts. Both beat focused Tether on all 48 pairs. That comparison includes the change from a 55/45 split to balanced expert placement. At 2.72 tokens per round, fixed three would need to cut about 20.4 ms from its 129.3 ms average round to reach 25 tokens/s.

All 96 MTP samples ended during reasoning. Each policy passed four separate short answers and matched 92/92 cold replay choices. I let fixed three finish the [six longer tasks](benchmarks/receipts/quant/flash/native-answers.json) after the cohort. The request hashes matched the earlier trials. All six answers passed in 27.87 seconds, including prompt processing. Focused Tether took 47.44 seconds. Both generated 622 tokens in total, with different lengths per task. Fixed three finished five tasks faster. The runs used different warmups.

Balanced plain agreed with the teacher on 142 of 144 positions, down from 143. Both disagreements were at offset 16 and neither was a near tie. On the additional disagreement the reference token’s negative log likelihood rose from 0.67 to 1.90. The mean change across all positions was +0.0138, with a paired 95% bootstrap interval of −0.0130 to +0.0443. I resampled whole prompts within each domain, keeping the three offsets together. These checks leave long-context accuracy and repeatability across prefill boundaries open.

## 2026-12-20 11:52 Jerusalem · Slice 17 · Published Flash weights

I verified [both public releases](benchmarks/receipts/quant/flash/public-models.json) without credentials. The MXFP4 checkpoint has 45 files totaling 214,656,283,769 bytes. The focused and distilled Tether heads share a separate eight-file release totaling 74,078,100 bytes. These totals exclude the Hub’s `.gitattributes`. I checked SHA-256 and size against Hub metadata for large files and downloaded the small files to hash them. The pack manifest matches the conversion receipt, both head digests match the verified training outputs and both releases carry the same Mistral license. The [download and conversion commands](docs/quant/flash.md#download-the-tested-weights) pin the two revisions.

## 2026-12-20 11:58 Jerusalem · Slice 17 · MXFP8 reaches 25.63 tokens/s with a replay tradeoff

The first-mixer result justified a full [two-host MXFP8 trial](benchmarks/receipts/quant/flash/native-mxfp8.json). I used the balanced checkpoint, PyTorch 2.14.1+cu132 for preparation, two GB10s and two RoCE links. Flare stored the 40 GDP input and output projections in MXFP8 and added a separate MXFP8 draft head. The target vocabulary head stayed in BF16. The recipe also verified proposals using rank-local vocabulary shards. This comparison measures the combined changes.

With a fixed three proposals, Flare delivered 25.63 tokens/s across 48 cold prompts, or 23.00 including prompt processing. The inputs ranged from 26 to 131 tokens including chat formatting, with a median of 74.5. Median decode speed was 25.85 tokens/s. Of 3,171 proposals, 1,901 were accepted. A round took 105.06 ms on average. Twenty-seven prompts exceeded 25 tokens/s. Resampling prompts within domains gave a 95% interval of 24.56 to 26.73 tokens/s. All 48 samples ended during reasoning at 64 tokens. In a separate run all six tasks finished correctly in 22.81 seconds, with 57 to 100 input tokens each and 637 generated tokens in total.

Plain decode reached 15.12 tokens/s. It matched 143 of 144 teacher choices but only 88 of 92 cold replay choices. Fixed three matched all 92 on its own generated histories. Mean negative log likelihood for the plain control rose by 0.0074 relative to the balanced BF16 run. The paired interval spans zero. I kept the BF16 reference because the plain control missed the replay and mean likelihood requirements. The automatic policy can quantize activations during long prefills while retaining BF16 inputs for small decode graphs. Testing the same weights with BF16 inputs at every capacity can isolate that difference.

## 2026-12-20 12:37 Jerusalem · Slice 17 · Exactly 8,192 input tokens

I selected four examples per task from [LongBench](https://github.com/THUDM/LongBench/tree/2e00731f8d0bff23dc4325161044d0ed8af94c1e/LongBench) before running either core. The [selection file](benchmarks/flash-longbench-8k.json) identifies the original rows and the exact middle cuts. I removed 32 to 324 tokens of context to keep each rendered request at 8,192 tokens. Cropping can remove evidence. The [reproducer](docs/quant/flash.md#reproduce-the-8k-longbench-subset) rebuilt every request hash and reproduced all 24 scores from the recorded completions.

The two GB10s ran the same native binary with three fixed proposals and one active request. I used Mistral’s temperature 1, top-p 1 and min-p 0.005, high reasoning effort and normal stopping. Prompt reuse was zero on all requests. Each run reached the 2,048-token limit on one GovReport item. I kept those responses in the measurements and scoring.

The automatic MXFP8 configuration delivered 25.22 tokens/s versus 20.83 for the BF16 reference. It won all 12 pairs on decode speed and 10 on elapsed time. The two runs generated 10,710 and 9,041 tokens respectively. Total request time fell from 624.06 to 605.74 seconds, a 2.9% reduction. The 95% interval for MXFP8 decode was 24.87 to 25.52 tokens/s across matched prompt resamples. Four examples per task leave substantial uncertainty about performance on other inputs.

## 2026-12-20 12:43 Jerusalem · Slice 17 · What a fourth proposal costs

With three proposals, automatic MXFP8 delivered 10,698 tokens after the first token of each response in 3,953 speculative rounds. That is 2.706 tokens per round in 107.29 ms. A fourth proposal has to earn about 0.25 additional tokens per round for every 10 ms of extra work. The [speculative decoding algorithm](https://arxiv.org/abs/2211.17192) accepts a prefix, so the fourth proposal can only contribute after three acceptances. I added checks for the actual verification width and per-position counts to `myron.quant.flash_longbench`.

I tested the routed projections on a single NVIDIA GB10 (SM121, PyTorch 2.14.1+cu132, CUDA 13.2) with real rank-zero weights from layers 5, 12 and 86. The [tile measurements](benchmarks/receipts/quant/flash/expert-tiles.json) use random ten-expert routes, seven randomized timing trials and 36 captured replays per trial. Each of 63 configurations matched the baseline output with `torch.equal` across 14 input sets, including invalid routes and scratch filled with NaNs.

Keeping four output rows per warp and increasing the down projection from one warp to four changed median time at five input rows from 0.641 to 0.648 ms on layer 5, 0.467 to 0.434 ms on layer 12 and 1.345 to 1.275 ms on layer 86. Four input rows already used four warps. These component timings omit communication, sampling and every other layer.

## 2026-12-20 12:54 Jerusalem · Slice 17 · Activation precision at 8K

The [three 8K runs](benchmarks/receipts/quant/flash/native-longbench-8k.json) used the same reader on two NVIDIA GB10s with PyTorch 2.14.1+cu132 for export. I checked that the two MXFP8 exports shared all 106 weight files. Rebuilding the requests with the pinned tokenizer and rescoring the visible responses reproduced all 36 request hashes and scores. No request reused a prefix or triggered a sampling clamp.

Keeping BF16 inputs to the GDP projections delivered 25.32 decode tokens/s, compared with 25.22 for automatic inputs. The paired 95% interval for the relative change was −1.03% to +1.95%. Median time to the first token increased from 15.09 to 17.41 seconds. Two GovReport answers reached the limit with BF16 inputs, compared with one for each other configuration. Both ended mid-sentence. I kept the budget and the scoring rule fixed. A single longer answer reduced 2Wiki F1 from 58.33 to 48.81. MultiFieldQA F1 increased from 21.28 to 26.47 and GovReport ROUGE-L fell from 34.23 to 33.46.

The BF16-input run accepted 2,790 first, 1,995 second and 1,405 third proposals in 3,623 rounds. At the observed first three acceptance counts, adding a token in every round that accepted three would raise 9,798 delivered intervals to at most 11,203. With no added latency that would mean 28.95 tokens/s. This calculation holds the histories fixed. It directs the next measurement toward reducing round time.

## 2026-12-20 12:55 Jerusalem · Slice 17 · Reusing expert weights across adjacent tokens

I used [Triton's grouped launch ordering](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) to test whether repeated routes could reuse weights in L2. On one GB10, I compared six alternative grids with the ordinary grid on the same [three real banks](benchmarks/receipts/quant/flash/expert-bands.json). Each test used synthetic inputs, randomized trial order and identical routes across variants. I checked the BF16 bits of both intermediate buffers and the final output across 15 inputs before timing each shape.

At four rows, visiting 16 output tiles at a time across routes reduced median layer 86 projection time by 2.15% for distinct experts, 10.62% for two shared experts out of ten, and 22.85% for five. With distinct experts the same grid slowed layer 12 by 1.30%. I restricted the candidate to wider banks. The actual number of repeated experts during generation remains unmeasured.

## 2026-12-20 20:58 Jerusalem · Slice 17 · BF16 replay control and banded decode throughput

On the two GB10s the banded BF16 target matched 142 of 144 teacher choices, 90 of 92 cold replay choices and all four short answers. The original BF16 export matched 92 of 92. Against the [same-reader BF16 control](benchmarks/receipts/quant/flash/native-precision-matched.json), unbanded MXFP8 GDP weights with BF16 inputs matched 143 of 144 and 91 of 92. Mean NLL changed by −0.0066, with a paired 95% interval of −0.047 to +0.030. Automatic inputs matched 143 of 144 but only 88 of 92 on replay. The exports use different recipe sources; the cause of the drift remains open.

I exported MXFP8 GDP weights with BF16 inputs and banding as a cached core that shares all 106 weight files with the unbanded export. On the same 12 cold 8K requests it delivered [26.88 decode tokens/s](benchmarks/receipts/quant/flash/native-a16-bands.json) and 17.05 end to end, versus 25.32 and 16.42 without banding. The decode ratio was 1.062, with a paired 95% interval of 1.044 to 1.081. GPU time per round fell from 107.01 to 102.22 ms, and all 12 requests ran faster rounds. Eleven requests stopped naturally. Every response contained visible text. Scores were 35.62 for MultiFieldQA F1, 51.67 for 2Wiki F1 and 33.86 for GovReport ROUGE-L.

The BF16 target with banding and an MXFP8 draft head [delivered 22.83 tokens/s](benchmarks/receipts/quant/flash/native-bf16-bands.json), versus 20.83 for the older BF16 export. Its rounds took 118.57 ms, compared with 130.38. One GovReport response reached the 2,048-token limit before producing any visible text, and two others also reached the limit. That run's GovReport score fell to 22.66. I kept the original output budget. With four samples per task at temperature 1, these scores mainly show truncation at that budget. They are not a precision comparison.

## 2026-12-20 22:02 Jerusalem · Slice 17 · Prefill at 8K

On two GB10s, [changing tuned prefill from 256 to 1,024 tokens](benchmarks/receipts/quant/flash/native-prefill-chunk.json) reduced median time to first token from 17.46 to 12.58 seconds. The same 106 weight files, reader, recipe source and 12 request identities were verified. Decode stayed near 26.8 tokens/s. First visible text took longer among responses with visible text (28.39 versus 32.18 seconds), and MultiFieldQA F1 fell by 14.16 points. One of the twelve responses hit the output cap. This is a first-token latency result on one launch per core.

## 2026-12-20 22:24 Jerusalem · Slice 17 · Quality on the measured banded cores

I ran plain decode on [the same two signed cores used for 8K timing](benchmarks/receipts/quant/flash/native-bound-quality.json). The 26.88 decode tokens/s core matched 143/144 teacher choices and 91/92 replay choices. Its 144 likelihood observations had the same digest as the unbanded A16 core. The 1,024-token core matched 142/144 and 89/92. Both answered all four short questions correctly. Mean NLL increased by 0.00086 and 0.00777 respectively against original BF16. Neither core earns promotion; only the 256-token core meets all four thresholds against the same-reader BF16 control.

## 2026-12-20 22:40 Jerusalem · Slice 17 · BF16 reader control

On the two GB10s, [both readers ran the original signed BF16 core](benchmarks/receipts/quant/flash/native-reader-control.json). All 144 teacher observations matched byte for byte. Each reader matched 92/92 cold replay choices, and the four short answer texts were identical. Six of 12 non-warmup sampled streams differed. Changing the reader alone did not reproduce the replay failures on this core; one launch per reader cannot separate reader effects on sampled continuations from launch-to-launch variation.

## 2026-12-27 08:30 Jerusalem · Slices F2-1, F2-2, F2-4 · Mistral 5 Flash v2 2-Spark quant, 116-row 7-arm ablation, and Hyperflare main rebase

Confirmed no DFlash drafter exists on Hugging Face for Mistral 5 Flash 422B (DFlash2 exists only for Nano 95B), so v2 keeps native 3-token MTP with all 512 MTP routed experts intact (measured average 5.8 dead neurons/expert vs thousands in early trunk layers).

Built `myron/quant/flash_v2.py` (`myron.flash.mxfp4.2`), `myron/quant/flash_eval_large.py` (exact 8-head FP8 Sparse-DSA `topk=2048` + fused Triton GDP recurrence matching PyTorch to `1.49e-8` at 461 ms for `[16, 3072, 40, 128]`), `myron/quant/flash_eval_corpus.py`, `myron/quant/flash_ablate_v2.py`, and `myron/quant/flash_bench_v2.py` (`9/9` unit tests passing).

Ran a single-pass streaming 7-arm ablation on `spark-cb33` (NVIDIA GB10, CUDA 13.2, PyTorch 2.14.1+cu132) over 116 held-out rows (`115,145` exact 262,144-vocab positions across 9 domains including 27 long-context `>2,048`-token Sparse-DSA rows, `benchmarks/receipts/quant/flash-v2/ablation-v2-116rows.json`, elapsed 3,072.7s):

- `eps0_lossless_dense`: mean KL `0.001754` (med `0.001684`), Top-1 `98.57%`, Top-5 `99.99%`, PPL `3.6198 -> 3.6178` (`-0.055%`).
- `eps0_gdp_mxfp8`: mean KL `0.003181` (med `0.003076`), Top-1 `97.97%`, Top-5 `99.99%`, PPL `3.6198 -> 3.6219` (`+0.057%`).
- `eps0_balanced_mxfp8` (GDP + shared experts + dense FFN + MTP dense in OCP MXFP8; Sparse MQA, MoE latent up/down, `lm_head`, embeddings lossless): mean KL `0.003889` (med `0.004069`), Top-1 `97.64%`, Top-5 `99.99%`, PPL `3.6198 -> 3.6200` (`+0.006%`).
- `eps1e5_balanced_mxfp8` (selected champion): mean KL `0.004003` (med `0.004252`), Top-1 `97.69%`, Top-5 `99.99%`, PPL `3.6198 -> 3.6198` (`+0.001%`).
- `eps0_full_trunk_mxfp8`: mean KL `0.005100`, Top-1 `97.42%`; `+lmhead_mxfp8`: `0.005472`, Top-1 `97.17%`; `eps1e4_full_trunk_mxfp8`: `0.005429`, Top-1 `97.32%`.

**Correction, 1 January 2027.** The two values (`0.0157` and `0.0214`) measure JSON instruction text. The two builds also used different energy caps. The 1 January entry compares the rebuilt tool rows at the same cap.

`eps=1e-5` saved ~3 GiB at `+0.00011` KL and `+0.001%` ΔPPL. I packed `checkpoint-v2-tp2` on a DGX Spark. The `190.64 GiB` pack holds `161.46 GiB` of 50/50 routed MXFP4 with lossless scale overflow, `20.17 GiB` of dense weights, `5.84 GiB` of MTP and `3.16 GiB` of lossless Pixtral Vision. I verified bit-exact Vision parity (`275/275` tensors, `max_abs_error=0.0`), `4,443/4,443` Flare tensor inventory, and `SHA256SUMS`.

Rebased `01-balanced50` + `02-spark` (8 `gb10*.cu` kernels + `_gb10_lt.py`) onto `NVIDIA/hyperflare-inference@4264e26`, `local-inference-lab/hyperflare-recipes@47494bda`, and `local-inference-lab/flashinfer@94cd1e3c7`, integrating PR #743 (RoCE ABI-15) and PR #755 (`--dual-nvfp4-decode` + MXFP8 `lm_head`) and fixing two GB10 `b12x` bugs (`varlen/api.py` `SymInt` fake_impl for Vision AOT; `bf12_csr_gemv/_weight.py` TP2 padded `csr_col_val` validation). Verified 457/457 CPU tests + live GB10 CUDA tests (Vision AOT + 1540x1540 CUDA graphs, CSF, Packed Prefill, DCP, GB10 kernels) on `spark-b23d`. Measured GB10 `b23d` LPDDR5X read ceiling `236.7 GB/s`, TP2 `lm_head` at `M=4`: BF16 `6.33 ms`, lossless BF12+CSR `4.53 ms` (`1.39x`, `244 GB/s`), MXFP8-A16 `3.39 ms` (`1.87x`, `225 GB/s`).

First 2-Spark export (`Vision + c=8 + Packed/Mixed Prefill + DCP=2 2.33M KV + MTP k=3 + BF12`) passed kernel prep (`111.5s`), weight load (`80.1s`, `104.8 GB/rank`), and rank-1 graph capture (`22.85s`) with only `863 MiB` free because `[memory] reserve` defaulted to `0`, wedging `spark-cb33` in a GB10 unified-memory livelock during serialization. Added `[memory] reserve = "6G"`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,garbage_collection_threshold:0.5`, and `systemd-run --user --scope -p MemoryMax=115G -p MemorySwapMax=0` for the retry once `spark-cb33` was power-cycled.

## 2026-12-27 12:45 Jerusalem · Slices F2-3, F2-5 · Live 2-Spark Full-Capability Qualification, Hardware-Ceiling Tuning, and Hugging Face Publication

Completed full 2-Spark RoCE export (`gb10-tp2-cluster`, 2x 200GbE RoCE MTU 9000, `1,048,576` KV tokens allocated in `4.7 GiB`/Spark via DCP=2, full Pixtral Vision `image_concurrency=2`, `max_concurrency=8`, Contract 3 `--packed-prefill` + `--mixed-prefill`, `temperature=1.0`, `top_p=1.0`, `min_p=0.005`) and pushed decode to the GB10 LPDDR5X hardware roofline across two cores:

- **Core 1 (`gb10-tp2-202612270849`: lossless BF12+CSR `lm_head`, MTP `k=3`, `--autotune-effort off`, `prefill_chunk=4096`, `bench-core1-bf12.json`, `qual-v2-full-bf12.json`, `qual-v2-1m-needle.json`):**
  - Cold boot: `49.3s` (`97.9 GiB`/rank loaded in `10.8s`, `77` graphs).
  - Pixtral Vision (`512x384` + `1024x768` colors + OCR): `PASS` (`0.72s` / `1.50s` TTFT, `44.15 tok/s`). OpenAI Tool Calling: `PASS` (`0.30s` TTFT, `47.22 tok/s`).
  - 3-trial medians: Short `40.33 tok/s` (`280.5 ms` TTFT); 10K (`10,362` tok) `43.65 tok/s` (`4.58 s` TTFT); `c=1/2/4/8` per-user `40.62 / 36.16 / 31.15 / 23.83 tok/s`, aggregate E2E `37.94 / 69.20 / 97.68 / 123.05 tok/s` (best `143.45`).
  - Long-context needle retrieval: `69,021` tok `PASS` (`43.78 tok/s`), `275,981` tok `PASS` (`43.06 tok/s`), **`1,005,302` tok (1M) `PASS` (`30.78 tok/s`, `562.3s` TTFT)**.
  - GPU round timing (`roofline-gb10.json`, `width=1 / width=4`): `49.36 ms` / `68.07 ms`.

- **Core 2 (`gb10-tp2-202612271018`: `--dual-nvfp4-decode`, `--lm-head-quantization mxfp8`, `--mtp-draft-tokens 5`, `--autotune-effort default` racing 427 GB10 kernel tactics, `86` graphs, `1,381` kernels, `bench-core2-ceiling.json`, `bench-core2-fixed5.json`, `qual-core2-1m-needle.json`, `roofline-gb10.json`):**
  - Fixed `bootstrap.py` shared-scratch BF16 allocation (`prefill_all_fused` + `prefill_gdp_bf16`) for `--dual-nvfp4-decode` and lowered `[memory] reserve` to `4G` so all 36 deferred banks + NVFP4 decode copies fit cleanly (`100.6 GiB`/rank loaded in `9.5s`, `4.7 GiB` 1M KV).
  - Adaptive MTP `k=5` (3-trial medians): Short **`50.22 tok/s`** (best `50.29`, `+27.7%` vs Dec 23 `39.34`); 10K **`52.68 tok/s`** (best **`54.36`**, `4.46 s` TTFT); `c=1/2/4/8` per-user **`52.14 / 47.32 / 32.95 / 27.46 tok/s`**, aggregate E2E `46.77 / 66.68 / 99.74 / 149.87 tok/s` (best `154.38`).
  - **1,005,302-token (1M) needle retrieval on Core 2: `PASS` (`COBALT-CEILING-1M`), **`47.19 tok/s`** (`+53.3%` vs Core 1), `483.5s` TTFT (`2,079 tok/s` sustained 1M prefill).** Vision (`512x384` + `1024x768`) & Tool Calling: `PASS`.
  - Fixed MTP `k=5` + `--scheduler-policy throughput` (3-trial medians, `bench-core2-fixed5.json`): `c=1` **`52.77 tok/s`**; `c=4` **`33.94` per-user / `110.99` agg**; `c=8` **`26.48` per-user / `166.22 tok/s` median agg (best `171.18 tok/s`)**. Adaptive `k=5` remains faster on short high-reasoning single-stream (`50.22` vs `42.49 tok/s`).
- **Core 3 (`gb10-tp2-202612271332`: Core 2 + `--draft-head-quantization nvfp4` + NVFP4 `weights.mtp` dense projections + bit-exact lossless BF12+CSR on all 12 Sparse MQA `qkv_proj`/`wo`, patch `0012`, `bench-core3-ceiling.json`, `bench-core3-fixed5.json`, `qual-core3-1m-needle.json`, `roofline-gb10.json`):**
  - On GB10 SM121 microbenchmarks, bit-exact BF12+CSR beat BF16 by `1.16x–1.32x` across every `M=1..48` on Sparse MQA `qkv_proj`/`wo` (`+1.06 to +1.43 ms`/step, `0.0000` KL loss), while BF16 Tensor Cores won at `M=48` on `moe_down`/`moe_up`, so BF12+CSR is scoped strictly to Sparse MQA `qkv_proj`/`wo`.
  - New records: `c=1` fixed `k=5` **`55.61 tok/s`** per-user (`52.14` agg median, `52.44` best); `c=8` adaptive `k=5` **`163.40 tok/s`** agg median (best **`170.40`**); `1,008,061`-token (1M) needle **PASS** (`OBSIDIAN-CEILING-C3-1M`) with TTFT cut from `483.5 s -> 455.02 s` (`2,215 tok/s` sustained 1M prefill, `45.59 tok/s` decode); Vision (`512x384` + `1024x768`, colors + OCR) & Tool Calling: `PASS`.
  - Trade-off measured honestly: 4-bit NVFP4 on MTP dense + `draft_head` cut GPU step time across every width (`b1_w1` `35.58 ms`, `b1_w4` `55.62 ms`, `b1_w6` `67.36 ms`) while slightly reducing draft acceptance on high-entropy reasoning (`Short` `50.22 -> 47.74 tok/s`, `10K` `52.68 -> 51.81 tok/s`, `c=8` fixed5 `166.22 -> 145.32 tok/s`).
  - **Hardware roofline (`roofline-gb10.json`):** Across `22` warmed rounds, Core 3 `b1_w1` runs in **`35.577 ms`** across `~7.68 GB/rank` active decode weights = **`215.87 GB/s` sustained = `92.1%` of `spark-b23d`'s measured `234.27 GB/s` contiguous read ceiling (`94.8%` of `227.68 GB/s` memcpy ceiling)**, including 104 RoCE all-reduces (`< 2.8 ms` total non-DRAM overhead). Across `1,168` warmed rounds, `b1_w4` runs in `55.616 ms`; across `1,494` warmed rounds, `b1_w6` runs in **`67.356 ms`**; across `38` warmed rounds, `b8_w6` delivers **`200.51 tok/s` pure GPU** (`29.66 tok/round`).
- **Core 4 (`gb10-tp2-202612271920`: `nsys`-guided super-ceiling — screened exact-BF16 MTP draft head (`--screened-bf16-proposals` `PackedReadout`/`SplitProposal`) paired with MXFP8 target `lm_head` + intact MXFP8/BF16 MTP dense + `ordered_up`/`sparse_ordered` enabled at `M=24, 36, 48`, patches `0013`–`0015`, `nsys-core3-profile.json`, `bench-core4-ceiling.json`, `bench-core4-fixed5.json`, `qual-core4-1m-needle.json`, `roofline-gb10.json`):**
  - `nsys --cuda-graph-trace=node` on Core 3 (`nsys-core3-profile.json`: `99.3%` GPU busy across `11,990.9 ms` capture) showed NVFP4 `draft_head` (`grid=(8192,1)`) averaged `1,723.5 us` (`1.72 ms`) across `468` calls (`806.6 ms` total, `max 2,225.2 us`) while Triton `_up` consumed `2,012.3 ms` (`15.7%` of summed kernel time) because `gb10_order.cu` (`ordered_up`) only whitelisted `M in (8, 10, 12, 16, 32, 64)` and skipped `M=24, 36, 48` (`b4_w6`, `b6_w6`, `b8_w6`).
  - Core 4 sets new single-stream and `c=2` records across every workload (3-trial medians, Vision + Tool Calling PASS, full `1,048,576` KV tokens with `--memory-limit=-2G`):
    - Adaptive `k=5`: Short **`52.20 tok/s`** (best **`53.84`**, `+7.1%` peak vs Core 2); 10K **`53.07 tok/s`** (best **`57.03`**); **`c=1` `63.45 tok/s`** per-user / **`60.27`** median agg (best **`60.32`**, **`+21.7%`** vs Core 2); **`c=2` `85.73 tok/s`** median agg (best **`86.15`**, **`+28.6%`** vs Core 2).
    - Fixed `k=5` + `--scheduler-policy throughput`: 10K **`53.82 tok/s`** median (best `53.93`); `c=1` **`58.43 tok/s`**; `c=4` `106.52` median agg; `c=8` **`165.48 tok/s`** median agg (best **`167.30`**, **`199.85` pure GPU tok/s** at `30.41 tok/round`).
    - Exact **`1,008,059`-token (1M) needle**: **PASS** (`TITAN-SCREENED-C4-1M`, `455.21 s` TTFT = `2,214 tok/s` prefill, `29.58 tok/s` decode).
    - **New warmed GPU step records (`roofline-gb10.json`):** `b1_w4` dropped to **`53.335 ms`** (`1,190` rounds, `52.66` GPU tok/s), `b1_w6` dropped to **`63.874 ms`** (`1,425` rounds, `-4.60 ms` below Core 2), `b2_w4` **`64.902 ms`** (`91.72` GPU tok/s), `b4_w6` **`113.578 ms`** (`52` rounds).

Published `checkpoint-v2-tp2` (`190.64 GiB`, with `SHA256SUMS`, `myron-flash-v2.json`, `ablation-v2-116rows.json`, `benchmarks/*.json`, `README.md`, `LICENSE.md`) to Hugging Face (`Avifenesh/NemoChonk-Flash-422B-A24B-Preview-Myron-v2-Spark-TP2`). Released `sparklock` cleanly on both Sparks.


