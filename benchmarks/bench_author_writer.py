"""Speed, memory, energy and quality gate of author-writer training on one card.

One process measures one variant, so that no variant inherits another's memory:

    python benchmarks/bench_author_writer.py --model Qwen/Qwen3-14B-Base --text wiki.txt --variant fused --out fused.json

Under torchrun every card trains on packs of its own and the gradients are averaged as in training. The token rate is then
that of all cards, energy and memory are those of rank 0.

Variants:
    plain    HF layers, adapters added by autograd, an fp32 copy of the head, checkpointed logit chunks
    epilogue HF layers with Myron's fused adapter epilogue and frozen-head kernel
    fused    fused decoder layers, fp32 logits from the bf16 head
    fp8      the recipe as shipped: fused, and the frozen matrices carry gradients back in FP8

Rows are public text cut to the shape of a style corpus: an author tag, 69% bare answers, 31% with up to 492 tokens of
context, answers of at most 288 tokens. Every variant sees the same rows, packs and adapter initialization.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import platform
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from myron.adapters.lora import LoRALinear
from myron.backends.torch_cuda.dist import DistContext
from myron.hf import wrap_hf_causal_lm
from myron.protocol import RunConfig
from myron.recipes import author_writer
from myron.recipes.author_writer import AuthorRows, AuthorWriterRecipe, WriterConfig, equal_author_weight, score_authors
from myron.recipes.signature_varlen import packed_varlen_hidden


class Meter:
    """Energy counter, power and clock of the visible card, through NVML."""

    def __init__(self) -> None:
        self.nvml = ctypes.CDLL("libnvidia-ml.so.1")
        self.nvml.nvmlInit_v2()
        self.card = ctypes.c_void_p()
        uuid = f"GPU-{torch.cuda.get_device_properties(0).uuid}".encode()
        if self.nvml.nvmlDeviceGetHandleByUUID(uuid, ctypes.byref(self.card)):
            raise RuntimeError("NVML does not know this card")

    def joules(self) -> float:
        value = ctypes.c_ulonglong()
        if self.nvml.nvmlDeviceGetTotalEnergyConsumption(self.card, ctypes.byref(value)):
            raise RuntimeError("NVML gives no energy counter for this card")
        return value.value / 1e3

    def clock(self) -> int:
        value = ctypes.c_uint()
        self.nvml.nvmlDeviceGetClockInfo(self.card, 1, ctypes.byref(value))
        return value.value

    def limit(self) -> float:
        value = ctypes.c_uint()
        self.nvml.nvmlDeviceGetEnforcedPowerLimit(self.card, ctypes.byref(value))
        return value.value / 1e3

    def __enter__(self) -> Meter:
        self.clocks: list[int] = []
        self.done = threading.Event()

        def sample() -> None:
            while not self.done.wait(0.2):
                self.clocks.append(self.clock())

        self.thread = threading.Thread(target=sample, daemon=True)
        self.thread.start()
        torch.cuda.synchronize()
        self.start, self.t0 = self.joules(), time.perf_counter()
        return self

    def __exit__(self, *_: Any) -> None:
        torch.cuda.synchronize()
        self.seconds = time.perf_counter() - self.t0
        self.used = self.joules() - self.start
        self.done.set()
        self.thread.join()


def make_rows(
    text: Path, tokenizer: Any, count: int, authors: int, seed: int, candidates: int = 1, with_prefix: float = 0.31,
    style: float = 0.04,
) -> AuthorRows:
    """Prefixes and answers from anywhere in the text. An author's style is three words of its own, which replace a
    share `style` of its answers' tokens, so the tag carries information that the prefix does not."""
    stream = np.asarray(tokenizer.encode(text.read_text()[:40_000_000], add_special_tokens=False), np.int32)
    rng = np.random.default_rng(seed)
    tags = [tokenizer.encode(f"Author: writer-{a}\n", add_special_tokens=False) for a in range(authors)]
    common = np.argsort(-np.bincount(stream))[200 : 200 + 3 * authors]
    words = rng.permutation(common).reshape(authors, 3)
    prefixes, targets, table = [], [], []
    for _ in range(count):
        a = int(rng.integers(authors))
        answer = int(np.clip(rng.normal(150, 85), 8, 288))
        context = int(rng.integers(290, 493)) if rng.random() < with_prefix else 0
        at = int(rng.integers(len(stream) - answer - context))
        prefixes.append(stream[at : at + context])
        target = stream[at + context : at + context + answer].copy()
        marked = rng.random(answer) < style
        target[marked] = rng.choice(words[a], marked.sum())
        targets.append(target)
        table.append([a, *rng.permutation([b for b in range(authors) if b != a])[: candidates - 1]])
    table = np.asarray(table)
    parts = {}
    for name, pieces in (("ctx", prefixes), ("target", targets), ("tag", tags)):
        parts[f"{name}_ids"] = np.concatenate(pieces)
        parts[f"{name}_offsets"] = np.cumsum([0, *map(len, pieces)])
    return AuthorRows(candidate_id=table, correct_slot=np.zeros(count, np.int32),
                      row_weight=equal_author_weight(table[:, 0]), **parts)


def plain_lora_forward(self: LoRALinear, x: torch.Tensor) -> torch.Tensor:
    out = self.base(x)
    h = (F.linear(x, self.lora_a.to(x.dtype)) * self.scaling).to(out.dtype)
    return torch.addmm(
        out.reshape(-1, self.out_features), h.reshape(-1, self.rank), self.lora_b.to(out.dtype).t()
    ).view(out.shape)


class PlainHead:
    """An fp32 copy of the head and checkpointed chunks of 512 tokens."""

    def __init__(self, checkpointed: bool) -> None:
        self.weight: torch.Tensor | None = None
        self.checkpointed = checkpointed

    def __call__(self, wrapped: Any, batch: Any, chunk_size: int = 512) -> tuple[torch.Tensor, ...]:
        if self.weight is None:
            self.weight = wrapped.lm_head_weight.detach().float()
        batch.rows.calls = 0
        states = packed_varlen_hidden(wrapped.trunk, batch.input_ids, batch.positions, batch.rows)
        hidden = states[max(states)][0].index_select(0, batch.take).float()
        if not self.checkpointed:
            lp = author_writer.chunked_frozen_head_logprobs(hidden, self.weight, batch.targets, chunk_size=1024)
            return lp.split(batch.counts)

        def piece(h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return -F.cross_entropy(h @ self.weight.t(), y, reduction="none")

        parts = [
            checkpoint(piece, h, y, use_reentrant=False)
            for h, y in zip(hidden.split(512), batch.targets.split(512), strict=True)
        ]
        return torch.cat(parts).split(batch.counts)


def whole_last_layer(wrapped: Any, batch: Any, chunk_size: int = 1024) -> tuple[torch.Tensor, ...]:
    """The recipe's pass, but the last layer computes every token and not only those that are scored."""
    batch.rows.calls = 0
    states = packed_varlen_hidden(wrapped.trunk, batch.input_ids, batch.positions, batch.rows)
    hidden = states[max(states)][0].index_select(0, batch.take)
    lp = author_writer.chunked_frozen_head_logprobs(
        hidden, wrapped.lm_head_weight, batch.targets, chunk_size=chunk_size, logit_softcap=wrapped.logit_softcap,
        fp32_logits=True,
    )
    return lp.split(batch.counts)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--text", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--variant", choices=("plain", "epilogue", "fused", "fp8"), default="fp8")
    ap.add_argument("--checkpointed-layers", type=int, default=None, help="default: 1 in 3 for HF layers, else fitted")
    ap.add_argument("--pack", type=int, default=8192)
    ap.add_argument("--rows", type=int, default=4000)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--beta", type=float, help="add the contrast between --candidates authors")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--candidates", type=int, default=6)
    ap.add_argument("--copy-prefix", action="store_true")
    ap.add_argument("--with-prefix", type=float, default=0.31, help="share of the rows that have a prefix")
    ap.add_argument("--held", type=int, default=0, help="score this many rows that were not trained on, at the end")
    ap.add_argument("--read", type=int, default=0, help="also time reading this many rows under every author")
    ap.add_argument("--authors", type=int, default=18)
    ap.add_argument("--style", type=float, default=0.04, help="share of an answer's tokens that are its author's words")
    ap.add_argument("--fp32-sums", action="store_true")
    ap.add_argument("--init-adapter", type=Path, help="PEFT directory to start from, instead of fresh adapters")
    ap.add_argument("--whole-last-layer", action="store_true", help="compute the last layer for every token")
    ap.add_argument("--compile", action="store_true", help="torch.compile every decoder layer (plain and epilogue only)")
    ap.add_argument("--profile", type=Path, help="write a table of one step's kernels here")
    args = ap.parse_args()

    ctx = DistContext.detect_and_init()
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    wrapped = wrap_hf_causal_lm(args.model, lora_r=args.rank, lora_alpha=2.0 * args.rank, dtype=torch.bfloat16,
                                device=ctx.device, attn_implementation="sdpa")
    if args.init_adapter:
        wrapped.load_peft_pretrained(args.init_adapter)
    candidates = 1 if args.beta is None else args.candidates
    rows = make_rows(args.text, wrapped.tokenizer, args.rows + args.held, args.authors, 0, candidates, args.with_prefix,
                     args.style)
    held, rows = rows.take(np.arange(args.rows, len(rows))) if args.held else None, rows.take(np.arange(args.rows))
    layers = len(wrapped.trunk.layers)
    count = args.checkpointed_layers
    fuse = args.variant in ("fused", "fp8")
    if args.whole_last_layer:
        author_writer.target_logprobs = whole_last_layer
    if not fuse:
        if args.variant == "plain":
            LoRALinear.forward = plain_lora_forward
        author_writer.target_logprobs = PlainHead(args.variant == "plain")
        count = math.ceil(layers / 3) if count is None else count
    recipe = AuthorWriterRecipe(wrapped, rows, WriterConfig(max_tokens=args.pack, seed=args.seed, beta=args.beta, alpha=args.alpha,
                                                              share_prefix=not args.copy_prefix),
                                world_size=ctx.world_size, fuse=fuse, fp8_backward=args.variant == "fp8",
                                fp32_sums=args.fp32_sums, checkpointed_layers=count, gradient_rows=0)
    if args.compile:
        for layer in wrapped.trunk.layers:
            layer.compile(dynamic=True)
    steps = args.warmup + args.steps
    cfg = RunConfig(run_dir=args.out.parent, total_steps=max(steps, 1), lr=args.lr, weight_decay=0.02)
    state = recipe.build_state(cfg)
    gate = recipe.parity_gate(state)
    print("gate", gate.passed, gate.detail, flush=True)

    params = [p for g in state.optimizer.param_groups for p in g["params"]]
    stream = iter(recipe.build_data(cfg)[0])
    losses: list[float] = []
    reduced: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    ramp = max(1, round(0.05 * steps))

    # Every branch as a full sequence, whatever the variant saves of it.
    whole = rows.ctx_tokens + rows.target_tokens
    if args.beta is None:
        whole = whole + rows.tag_tokens[rows.authors]
    else:
        whole = whole * args.candidates + rows.tag_tokens[rows.candidate_id].sum(1)

    def step(k: int) -> tuple[torch.Tensor, np.ndarray]:
        items = next(stream)
        for g in state.optimizer.param_groups:
            g["lr"] = args.lr * g["lr_mult"] * min(1.0, (k + 1) / ramp)
        loss, info = recipe.forward_and_loss(state, items)
        loss.backward()
        if ctx.is_distributed:
            marks = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ctx.barrier()  # Waiting for the slowest card is not part of the reduction.
            marks[0].record()
            ctx.all_reduce_trainable_grads(params)
            marks[1].record()
            reduced.append(marks)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        state.optimizer.step()
        state.optimizer.zero_grad(set_to_none=True)
        picks = [i for i, _ in items]
        return loss.detach(), np.asarray([whole[picks].sum(), recipe.unit_lengths()[picks].sum(), len(picks)])

    kept = [step(k)[0] for k in range(args.warmup)]
    torch.cuda.reset_peak_memory_stats()
    meter = Meter()
    done = np.zeros(3)
    with meter:
        for k in range(args.steps):
            loss, n = step(args.warmup + k)
            kept.append(loss)
            done += n
    losses = torch.stack(kept).tolist()
    done = np.asarray([ctx.all_reduce_sum(float(n), ctx.device) for n in done])
    tokens = done[0]
    result = {
        "variant": args.variant,
        "model": args.model,
        "pack": args.pack,
        "rows_per_pack": len(rows) / recipe.pack_count,
        "mean_row_tokens": float(whole.mean()),
        "candidates": 1 if args.beta is None else args.candidates,
        "beta": args.beta,
        "alpha": args.alpha,
        "copy_prefix": args.copy_prefix,
        "rows_per_second": done[2] / meter.seconds,
        "fed_tokens_per_second": done[1] / meter.seconds,
        "rank": args.rank,
        "checkpointed_layers": recipe.checkpointed_layers,
        "layers": layers,
        "fused_layers": recipe.fused_layers,
        "tokens_per_second": tokens / meter.seconds,
        "ms_per_step": 1e3 * meter.seconds / args.steps,
        "world_size": ctx.world_size,
        "all_reduce_ms": [a.elapsed_time(b) for a, b in reduced[args.warmup :]],
        "fp32_sums": args.fp32_sums,
        "whole_last_layer": args.whole_last_layer,
        "compiled": args.compile,
        "with_prefix": args.with_prefix,
        "authors": args.authors,
        "style": args.style,
        "trained_adapter": args.init_adapter is not None,
        "joules_per_token": meter.used * ctx.world_size / tokens,
        "watts": meter.used / meter.seconds,
        "power_limit_watts": meter.limit(),
        "sm_clock_mhz": float(np.mean(meter.clocks)) if meter.clocks else None,
        "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "gate": json.loads(gate.detail) | {"passed": gate.passed},
        "seed": args.seed,
        "loss_per_answer": losses,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
    }
    if args.profile:
        from torch.profiler import ProfilerActivity, profile

        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=True) as prof:
            step(0)
            torch.cuda.synchronize()
        args.profile.write_text(
            prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=45)
            + prof.key_averages(group_by_input_shape=True).table(sort_by="self_cuda_time_total", row_limit=45)
        )
    if held is not None:
        metric = recipe.evaluate_slice(state, "held", [held])
        result["held"] = {"score": metric.score, **metric.aux}
    if args.read:
        some = rows.take(np.arange(args.read))
        everyone = np.tile(np.arange(args.authors), (args.read, 1))
        for share in (True, False):
            score_authors(wrapped, some, everyone, share=share)
            with meter:
                got = score_authors(wrapped, some, everyone, share=share)
            result["read_shared" if share else "read_copied"] = {
                "answers_per_second": args.read / meter.seconds,
                "joules_per_answer": meter.used / args.read,
                "named": float((got.argmax(1) == some.authors).mean()),
                "scores": got[:8].tolist(),
            }
    if ctx.is_main:
        args.out.write_text(json.dumps(result, indent=1) + "\n")
        print(json.dumps({k: v for k, v in result.items() if k != "loss_per_answer"}))
    ctx.cleanup()


if __name__ == "__main__":
    main()
