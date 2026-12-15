# Repository Rules (`AGENTS.md`)

<!-- no-ai-attribution:start -->
## 1. HARD RULE: No AI Attribution, Ever

The owner is the only author of this codebase and its contributions.

- NEVER add a `Co-Authored-By` trailer naming any AI model, agent, or bot to a commit.
- NEVER add "Generated with ...", "Created by ...", "AI-assisted", or similar wording to commits, PRs, code comments, docs, receipts, or web copy.
- Never bypass `~/.config/git/hooks`.
<!-- no-ai-attribution:end -->

---

## 2. Mandatory 6-Step Continuous Engineering & Dogfood Loop

Every feature, kernel, harvester, adapter, or recipe in `myron` follows **deliver, dogfood, and measure** — no `v1 / v2 / v3` deferrals, no unmeasured claims, no throwaway script hacks masking engine gaps, and no `AutoModelForCausalLM` inheritance lock-in.

**HARD DOGFOOD GATE (Stop & Perfect at Every Step):**
At **every individual stage** of a real training or evaluation pipeline (1. Benchmark/Eval calibration, 2. Teacher harvesting, 3. SFT/Replay, 4. White-Box KD, 5. On-policy Self-Distillation & RL, 6. WiSE-FT & Final Eval):
- **STOP** and inspect the raw outputs, failure reasons, truncation rates, VRAM, and throughput.
- Explicitly ask: **"What is NOT perfect at this step, and what do I need to build or fix inside `myron` itself to perfect it?"**
- If an experiment script works around a missing engine capability, or if an evaluation has a truncation/formatting artifact, **fix and promote the capability into `myron/` with unit tests and re-verify that step** before proceeding to the next stage.

Before and after every slice or substantive change, execute all steps in order:

1. **Research SOTA (`research sota`):**
   - Check the strongest current literature and open-source implementations (e.g., Apple Cut Cross-Entropy, Liger-Kernel, DistillKit, TRL GKD/GOLD, verl OPD, Flash-Linear-Attention, torchaudio CUDA RNNT) before writing code.
   - Identify exact numerical precision traps (bf16 subnormal underflow, LR rounding without fp32 master weights, uint32 packed-weight cast bugs, tokenizer boundary drift) and define the strongest fair baseline to beat or match.
2. **Update Arranged Plan (`update plan`):**
   - Keep `PLAN.md` strictly ordered by vertical delivery slices with explicit file targets, `instabox` GPU tier selection, and hard pass/kill verification gates.
   - Update slice status (`pending` / `in_progress` / `measured & shipped`) whenever starting or completing work.
3. **Measure on Real Hardware (`measure`):**
   - Run deterministic unit and gradient-parity tests (`pytest tests/`).
   - Benchmark CUDA workloads on **`instabox`** (`--meta project=myron`), choosing the GPU SKU that fits the physics of the test:
     - `rtx4090` (24 GB) / `rtx5090` (32 GB): consumer VRAM ceiling & giant-vocab OOM-elimination proofs.
     - `pro6000` (96 GB RTX PRO 6000 Blackwell): Blackwell kernels, FP8/NVFP4, 248K-vocab shortlist+KL throughput, and `INT32`-safe streaming `rnnt_loss`.
     - `a100` / `a100:2` (40/80 GB) or `h100` (80 GB): multi-GPU DDP length-matched 0-straggler scaling, FSDP2, and Hopper throughput baselines.
   - Pull machine-readable JSON receipts into `benchmarks/receipts/` before tearing down compute.
4. **Update Working Journal (`update journal`):**
   - Append a dated, timestamped entry to `JOURNAL.md` recording: SOTA research findings, architectural choice, exact GPU/CUDA/PyTorch versions, measured numbers vs baseline, bugs or edge cases caught, and receipt path.
5. **Update Architecture & Data-Viz Web Page (`update web page`):**
   - Sync `web/` (`web/index.html`, `web/app.js`, `web/styles.css`) with every newly measured receipt, slice gate status, and journal finding.
   - Run `.agents/skills/impeccable/scripts/impeccable detect --json` (`[]` required) and verify multi-viewport layout (`390px`, `1440px`, `2560px`, `5120x1440`) whenever UI structure or charts change.

---

## 3. Infrastructure, Compute & Storage Hygiene

- **Instabox Isolation & `$0/hr` Idle Rule:**
  - Always check `instabox ls` first. **NEVER** touch, start, stop, or delete sandboxes belonging to other active tasks.
  - Tag every sandbox created for this repo with `--meta project=myron` and a `--delete-after` backstop.
  - Pull receipts via `instabox pull` / `instabox cp` immediately upon completion and run `instabox rm --yes <box>` so zero GPU hours burn idle.
  - Never print, log, or commit API keys, secrets, or `ssh-token` strings.
- **Local Mac Workstation:**
  - Never run heavy training, large dataset unpacking, or multi-GB model downloads on the local Mac unless explicitly cleared by the owner for an `MLX` / `oMLX` parity or serving A/B slot (`lockf /tmp/benchq.lock` + `memguard`).
- **Canonical Dataset & Checkpoint Publishing (`drive:ml-library`):**
  - Any reusable dataset, held-out eval (`NEVER-TRAIN.txt`), checkpoint, or receipt published to Google Drive must follow `~/AGENTS.md` (`drive:ml-library/<kind>/<id>/<version>/` with `README.md`, `MANIFEST.json`, `data/`, verified via `rclone check --one-way`).
