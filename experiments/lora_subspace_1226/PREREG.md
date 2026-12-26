# LoRA principal input-subspace projection: rule set before the runs (2026-12-26 17:13 Jerusalem, commit 367b58b)

Source: Liu et al., arXiv 2612.02912. For each adapted linear, Sigma = E[x x^T] of its input on general text
(the base model, 16 WikiText-2 test chunks of 256 tokens taken after the 64 forgetting-eval chunks). P = top
eigenvectors covering a fraction e of tr(Sigma). LoRA A is projected A <- A - A P P^T at init and after every
optimizer step, so Delta W P = 0. New for Myron: it has no forgetting control inside the adapter's geometry
(it has WiSE-FT and replay, both outside training).

What this run adds beyond the paper: a Qwen3 base model, Myron's production LoRA (all-linear, r16, alpha 32,
fp32 adapters on a bf16 base) and three seeds in the all-linear setting (the paper ran one seed there and saw a
4-point task loss).

## Setup (identical across arms except the projection)
- Model: Qwen/Qwen3-1.7B-Base, bf16, sdpa, transformers Hub kernels on, no gradient checkpointing.
- LoRA: Myron `wrap_hf_causal_lm`, all-linear (q, k, v, o, gate, up, down in all 28 layers), r 16, alpha 32,
  dropout 0. q/k/v share one input and one projector, gate/up share one.
- Data: 15,000 MetaMathQA rows of GSM-derived types, drawn once with seed 1226 (same rows for every run).
  Prompt `Question: {query}\nAnswer:`, then ` {response}` and EOS. Loss on the response and EOS only.
  Rows over 512 tokens are dropped and counted.
- Optimizer: AdamW (0.9, 0.999), lr 2e-4, no weight decay, batch 16 (token-mean loss over the batch), one epoch,
  6% linear warmup then linear decay to 0, global grad-norm clip 1.0.
- Seed s sets the LoRA init and the data order. Seeds 0, 1, 2.

## Arms
- `base`: no training (task score of the base model).
- `lora`: plain LoRA (the matched baseline).
- `principal`: projection with e = 0.90.
- `random`: projection on a random orthonormal basis with the same k per input group (mechanism control).

## Metrics
- Forgetting (primary): Delta LM loss vs the base model on the first 64 chunks of 256 tokens of the WikiText-2
  raw test split (token mean). Secondary: the same on 64 chunks from the C4 English validation shard 0.
- Task: GSM8K exact match on the first 500 test problems, zero-shot, greedy, at most 256 new tokens, generation
  cut at the next `\nQuestion:`; the prediction is the number after `The answer is`, else the last number.

## Decision rule
Ship `principal` as a Myron option only if all three hold over the three seeds:
1. mean Delta-WikiText(principal) <= 0.5 x mean Delta-WikiText(lora), and lower than `lora` in every seed pair;
2. mean GSM8K(principal) >= mean GSM8K(lora) - 2.0 points;
3. mean Delta-WikiText(random) >= 0.8 x mean Delta-WikiText(lora) (a same-size random subspace does not explain it).

Otherwise the result is negative: it goes into JOURNAL.md with the numbers, and the code is deleted.
If 1 and 3 hold and 2 fails, one follow-up arm at e = 0.80 (three seeds) is run and judged by the same rule,
reported as a second test. Default stays off either way: forgetting control is a per-run choice.

## Contingency, added 2026-12-26 17:28 before any full-epoch run
The debug run (40 steps) showed a train loss of 0.16 by step 20, so Qwen3-1.7B-Base may already know MetaMath,
leaving little forgetting to remove. The study runs `lora` seed 0 first. If its final Delta-WikiText is below
0.02 nats, the setting cannot show a 2x reduction clearly, and the study switches to SFT on allenai/tulu-3
(chat-format instruction data, a larger shift for a base model; same arms, seeds, optimizer and rule).
Rows are taken from the local shard, the first 15,000 rows of at most 512 tokens, rendered with the Qwen3 chat
template, with the loss on assistant turns. Criterion 2 becomes: held-out tulu NLL of `principal` at most
lora + 0.02 nats, on 500 rows not used in training. The MetaMath `lora` number is reported either way.
