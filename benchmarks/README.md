# `myron/benchmarks` — Hardware Benchmark Suite & Receipt Ledger

Every kernel, distributed collective, serving bridge, runner guard, and full-model campaign in `myron` is certified on physical silicon across four GPU microarchitectures—**NVIDIA Blackwell (`SM120` & `GB10`)**, **NVIDIA Ampere (`SM80`)**, and **NVIDIA Ada Lovelace (`SM89`)**—plus Apple Silicon (`MLX Metal` / CPU) and an x86-64 Linux subscription harvesting control plane.

Machine-readable JSON receipts live in [`receipts/`](receipts/) and drive the charts in [`../web/`](../web/README.md) directly.

---

## Certified Receipt Ledger

| Receipt File | Hardware & Stack | Primary Measured Proof | SHA-256 Digest |
| :--- | :--- | :--- | :--- |
| [`receipts/slice1_2_cuda.json`](receipts/slice1_2_cuda.json) | `1× RTX PRO 6000 Blackwell` (`94.97 GiB`, `CUDA 13.2`, `torch 2.15.0+cu132`) | `0.00000000` mid-run kill/resume diff (`DoRA` + `DeltaSidecar` + `EMA`); `26.61×` straggler bubble reduction (`66.93% → 2.52%`); `962.48×` Top-128 shard compression (`0.0235` nat MAE); `3.42e-10` `fp32` grad parity (`cos 1.0`). | `b6e2036a9e6cc4aa...` |
| [`receipts/slice3_cuda.json`](receipts/slice3_cuda.json) | `1× RTX PRO 6000 Blackwell` (`24.0 GiB` hard allocator cap verified) | Preallocated `V = 248,320` tiles at `N = 16,384`: **`2.44 GiB` @ `46,964 tok/s`** (`C=1024`) & **`49,483 tok/s`** (`C=2048`) vs `>95 GiB` unchunked KL OOM; `152K → 128K` Hybrid ULD in **`3.47 GiB` @ `35,858 tok/s`**. | `d9427cf015ea641a...` |
| [`receipts/slice4_cuda.json`](receipts/slice4_cuda.json) | `2× A100-SXM4-40GB` (`39.49 GiB × 2`, `SM80`) | `V = 248,320` RL per-token logprobs (`N = 16,384`): **`2.37 GiB` @ `40,010 tok/s`** (TRL unchunked `log_softmax` OOMs `>39.5 GiB`); **`19.67 ms`** in-memory / **`38.40 ms`** PEFT disk delta sync (`0.0` nat drift); **`84.7×`** `DAPO`/`GSPO` climb (`0 GiB` Ref-KL). | `78f15fe9d30a6d32...` |
| [`receipts/slice5_cuda.json`](receipts/slice5_cuda.json) | `1× GeForce RTX 4090` (`23.57 GiB`, `SM89`) | Zero-KV Tether drafter (`V = 248,320`, `2,048` anchors = `10,240` draft tokens): **`2.98 GiB` @ `5,873 anc/s`** (EAGLE/MTP OOMs at `1,024` anchors); `0.00 B` draft KV; **`0.0`** PyTorch-vs-`oMLX` `τ` diff. | `c544c1811063b766...` |
| [`receipts/slice6_cuda.json`](receipts/slice6_cuda.json) | `1× GeForce RTX 4090` (`23.57 GiB`, `torchaudio 2.11.1+cu132`) | `0.0` loss diff & `2.47e-6` grad err vs CUDA `torchaudio` `rnnt_loss`; **`57.59×` lower VRAM (`14.06 → 0.24 GiB`) & `58.61×` speedup** on `U=0` silence; **`2.21B`-element (`>INT32_MAX`)** lattice without overflow; **`100% → 0.0%`** silence hallucination. | `c2d03fb5082d315e...` |
| [`receipts/slice7_cuda.json`](receipts/slice7_cuda.json) | `1× GeForce RTX 4090` (`23.57 GiB`, `SM89`) | **`0.069 ms`** pre-flight `LeakageGuard` abort; unattended 3-stage `SFT → Top-64 KD → GSPO RL → SWA + WiSE-FT → ParityGate → SHA-256 MANIFEST.json`. | `491891322fbab590...` |
| [`receipts/slice8_harvester_control.json`](receipts/slice8_harvester_control.json) | x86-64 Linux Control Plane (`api.qwen.ai`, `qwen4-max` + `qwen3.8-flash`) | Uncached 24-task silicon harvest: **`24/24` Turn-1 passes in `38.36 s` (`4.41×` faster, `62.44%` Roofline ceiling, `3.53×` lower token waste)** + live `control.json` hot-mutation at `t = 13.1 s`. | `3745fc3a784119ba...` |
| [`receipts/slice8_harvest_full144.json`](receipts/slice8_harvest_full144.json) | x86-64 Linux (`PROT_EXEC` silicon verifier + `gcc` C-equivalence) | Full training pool harvest: **`249/252` (`98.81%`, `94.05%` Turn-1)** verified `x86-64` traces + **`36/36` (`100%`)** replay traces (`332` admitted rows). | `8c529757ec155502...` |
| [`receipts/slice8_step0_base_qwen3_1.7b.json`](receipts/slice8_step0_base_qwen3_1.7b.json) | `1× RTX PRO 6000 Blackwell` (`94.97 GiB`) | Pre-training Step-0 calibration of `Qwen/Qwen3-1.7B` (`0.0%` raw `x86-64` MC due to `100%` `<think>` truncation; `62.5%` dev / `66.7%` test 4-slice knowledge). | `02fafdc8f29e783a...` |
| [`receipts/slice8_qwen_vs_trl_cuda.json`](receipts/slice8_qwen_vs_trl_cuda.json) | `1× RTX PRO 6000 Blackwell` (`TRL 1.20.0`, `17,432,576` matched LoRA params) | 8-arm `Qwen3-1.7B` (`V = 151,936`): **`2.04×` faster SFT** (`4.745 GiB`), **`13.04×` faster & `2.80×` lower-VRAM KD** (`583.1×` Top-128 shards), **`56.3%` unseen retention** vs `14.6–31.3%` TRL, **`12.5%` dev MC (`8.3%` raw-hex synthesis `pass@1`)**. | `23bf3426530ec992...` |
| [`receipts/slice9_usability_ddp_cuda.json`](receipts/slice9_usability_ddp_cuda.json) | `2× A100-SXM4-40GB` (`peft 0.22.0`, clean-room `/tmp` install) | **`0.0` `fp32` & `0.0` `bf16` vanilla `peft.PeftModel` error** (`0` `myron` imports; `3.77e-5` DoRA in `2.033 GiB`); **`0.0` NCCL Rank-0/1 weight diff**; **`1.68×` strong-scale & `1.94×` weak-scale (`96.8%` eff)** 2-GPU KD. | `f02cfe392cb1b1aa...` |
| [`receipts/slice10_gemma3_12b_vs_trl_cuda.json`](receipts/slice10_gemma3_12b_vs_trl_cuda.json) | `2× A100-SXM4-40GB` (`TRL 1.20.0`, `vLLM 0.35.0`, `65,470,464` matched VLM LoRA params) | 8-arm `Gemma-3 12B-IT` (`V = 262,208`) distilled from `Gemma-3 27B-IT` + `qwen4-max`: **`1,006.13×` Top-128 shards (`145.3 MiB`) in `26.22 GiB`/rank** where `TRL DistillationTrainer` OOMs at **`74.79 GiB` (`step 0`)**; **`0.0` `bf16` zero-`myron` `PEFT` error**; **`66.67%` unseen test retention (`+18.75 pp` vs Base)**. | `f96d1a8f5e422f60...` |
| [`receipts/slice11_drinkme_inkling2_small_teacher.json`](receipts/slice11_drinkme_inkling2_small_teacher.json) | `4× RTX PRO 6000 Blackwell` (`SM120`, `drinkme` EXL3 streaming over `18,432` softcapped-SwiGLU experts) | `594B` `Inkling-2-Small` (`V = 200,058`, `softcap = 30.0`) quantized to **`4.1448 bpw` EXL3**: **`0.01129` KL nats**, **`96.62%` top-1 agreement**, **`91.85%` top-128 overlap** vs natural reference; `1,252` KD rows (`1,126,644` positions / `678,302` targets). | `5fa47fbdf9cc5d34...` |
| [`receipts/slice11_inkling2_mini_vs_trl_cuda.json`](receipts/slice11_inkling2_mini_vs_trl_cuda.json) | `1× RTX PRO 6000 Blackwell` (`94.97 GiB`, `TRL 1.20.0`, `9,781,248` matched Looped-MoE LoRA params) | 8-arm `Inkling-2-Mini` (`26.4B` looped MoE, `V = 200,058`, `softcap = 30.0`) vs `TRL 1.20.0`: **`767.82×` `594B` Top-128 KD in `61.356 GiB` (`+744 KiB` teacher VRAM)** vs **`87.24 GiB` TRL OOM**; **`88.33%` SFT (`1.18×` faster)** & **`85.00%` Chained (`100%` Hebrew, `+20.0 pp` vs TRL RL)** 5-slice retention; **`0.0` `bf16` zero-`myron` `PEFT` error** (limit: `0.0%` raw-hex synthesis `pass@1` across all 200-step `r=16` attn-only arms). | `bab03ab76383531f...` |
| [`receipts/layby_contracts.json`](receipts/layby_contracts.json) & [`receipts/receipt_markers.json`](receipts/receipt_markers.json) | Linux `Core Ultra 9 275HX` & Apple `M5 Pro` (CPU contract audit) | Nested `manifest.files` SHA-256 verification (`26/26` damaged-copy rejections), `NEVER-TRAIN.txt` ancestor & non-eval receipt marker enforcement (`12/12`), and `14/14` synthetic JSONL leak-audit cases. | `310437e6...` / `e01ff751...` |
| `receipts/{asr_restart,update_policy,master_weights,optimizer_identity,ema_warmup,module_mode,finite_update,rank_rng,backward_probe}_{cpu,cuda}.json`, [`receipts/partial_resume_cpu.json`](receipts/partial_resume_cpu.json) & [`receipts/recovery_audit_cpu.json`](receipts/recovery_audit_cpu.json) | `NVIDIA GB10` (`CUDA 13.0`) & Apple `arm64` CPU (synthetic fixtures only) | Atomic `fsync` + `os.replace` restart & `57 µs` stream fingerprint; `0.356 ms` device FP32 EMA (`linear`/`uniform`); `Fp32Master` parity; `0.854 ms` strict 655-tensor optimizer bind; `torch_strict_partial_resume` (`32 MiB` frozen capture `15.51 ms`, strict export `15.70 ms` vs `0.052 ms` ordinary partial, `0.101 ms` payload check, plus disjoint packed cuDNN `nn.LSTM` byte-span verification); frozen `.eval()` preservation; `+0.008 ms` finite guard; per-rank RNG recovery; `ENOSPC` skew audit; `+512 B` zero-optimizer `probe_backward`. | See `shasum -a 256` |
| [`receipts/signature_batching_wrx.json`](receipts/signature_batching_wrx.json) | `4× RTX PRO 6000 Blackwell Max-Q` (`CUDA 13.2`, `torch 2.15.0+cu132`, `transformers 5.27.1`, `peft 0.22.0`, synthetic tokens only) | `SignatureBatching` (`W = 320` synchronized full step): skewed `deberta-v3-large` (`B=32/rank`) **`572.16 → 254.86 ms` (`2.245×`, `52.29 → 24.23 GiB`, `grad_cos = 0.999945`)** via BF16 + 3 chunks; skewed `Qwen3-Embedding-4B` LoRA-32 (`B=24/rank`) **`1,120.94 → 417.45 ms` (`2.685×`, `73.06 → 31.48 GiB`, `grad_cos = 0.999987`, `other_row = 0.0`)** via BF16 + `varlen_attn`; uniform lengths auto-fall back to dense BF16 (`1.452×` / `1.183×`; `packed_native` `0.999×`). | `d66c56503e1b3762...` |
| [`receipts/mtp_chunked_wrx.json`](receipts/mtp_chunked_wrx.json) | `1× RTX PRO 6000 Blackwell Max-Q` (`CUDA 13.2`, `torch 2.15.0+cu132`, synthetic tensors only) | `RoutedAuthorMTP` biasless `chunked_token_logprobs` (`BF16`, `H = 2,560`, `V = 151,936`, `16,384` tok, `tile = 512`): **`11.102 → 1.684 GiB` (`6.59×` cut, `0.0` `logp` & `dh` err)**; `58.4k` vs `71.3k tok/s` fully dense, **`58.7k` vs `45.1k` valid `tok/s` (`1.30×`)** at `62.5%` valid; `B=16, T=512, K=4, M=4` in `38.08 GiB`. | `29aaca90e744218a...` |
| `receipts/{asr_nbest,asr_distill,asr_sequence,asr_transducer,asr_transducer_batches}_{cpu,cuda}.json`, `receipts/asr_transducer_{scores,search,stop,state,joint}_cpu.json`, `receipts/asr_{word,exact}_alternatives_cpu.json`, [`receipts/asr_nbest_supervision_cpu.json`](receipts/asr_nbest_supervision_cpu.json) & [`receipts/asr_opportunity_cpu.json`](receipts/asr_opportunity_cpu.json) | `NVIDIA GB10` (`CUDA 13.0`) & Apple `arm64` CPU (synthetic tensors only) | `9.51e-9` N-best edit-risk loss gap + `summarize_nbest_supervision` (`4,096 × 5` single `1.35 ms` / paired `3.07 ms`) + `summarize_opportunities` (`4,096` rows / `1,024` groups / `3` masks `15.37 ms` vs `25.33 ms` set scan, feasibility only) + `WordReference` network & `exact_alternatives` DP (`48` spans `2.71 / 4.31 / 5.05 ms`; compiled `RapidFuzz` faster on small enumerations); `961.6 → 78.2 MB` sparse ASR KD & `835.8 → 70.2 MB` grouped sequence preference; bounded RNN-T (`770 → 52 MB`, Triton edge & FP64 wavefront); NumPy `asr_transducer_logprob` (`1.14e-13`), `asr_transducer_beam_search` (`1.78e-15`), `early_stop=True` (`200 → 36` calls), `TransducerStateScorer` (`1,419 → 169` rows), and `TransducerJoint` (`10.67 / 10.75 / 11.27 ms` byte-exact check). | See `shasum -a 256` |

---

## Reproducing Microbenchmarks

Run any benchmark script on a CUDA workstation or sandbox and emit a fresh JSON receipt:

```bash
# Slices 1 & 2: 248,320-vocab head roofline, fp32 gradient parity, Top-128 shard compression, kill/resume
python3 benchmarks/bench_slice1_2_cuda.py --out benchmarks/receipts/slice1_2_cuda.json

# Slice 3: Preallocated 2.44 GiB 16K-token tiles (<24 GiB cap), Cross-Tokenizer Hybrid ULD, Mid-CoT Nudge
python3 benchmarks/bench_slice3_cuda.py --out benchmarks/receipts/slice3_cuda.json

# Slice 4: 248K RL token logprobs, 19.7 ms GPU delta weight sync, GRPO / DAPO / Dr.GRPO / GSPO
python3 benchmarks/bench_slice4_cuda.py --out benchmarks/receipts/slice4_cuda.json

# Slices 5, 6 & 7: Zero-KV 248K drafters + oMLX bundle, >2^31 INT32-safe RNN-T + silence blank, 3-stage chainer
python3 benchmarks/bench_slice5_6_7_cuda.py --out-dir benchmarks/receipts

# Slice 9: Clean-room CLI, 0-myron PEFT round-trip (RsLoRA + DoRA), and 2-GPU torchrun NCCL scaling
python3 benchmarks/bench_slice9_usability_ddp_cuda.py --out benchmarks/receipts/slice9_usability_ddp_cuda.json
```

Verify receipt checksums at any time with:

```bash
shasum -a 256 benchmarks/receipts/*.json
```
