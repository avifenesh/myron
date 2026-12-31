"""Speed, memory, energy and quality gate of author-writer training on one card.

One process measures one variant, so that no variant inherits another's memory:

    python benchmarks/bench_author_writer.py --model Qwen/Qwen3-14B-Base --text wiki.txt --variant fused --out fused.json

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
from myron.hf import wrap_hf_causal_lm
from myron.protocol import RunConfig
from myron.recipes import author_writer
from myron.recipes.author_writer import AuthorRows, AuthorWriterRecipe, WriterConfig, equal_author_mass, score_authors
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


def make_rows(text: Path, tokenizer: Any, count: int, authors: int, seed: int) -> AuthorRows:
    """Every author's answers come from a stretch of the text of its own, so there is something to learn."""
    stream = np.asarray(tokenizer.encode(text.read_text()[: 40_000_000], add_special_tokens=False), np.int32)
    rng = np.random.default_rng(seed)
    tags = tuple(tuple(tokenizer.encode(f"Author: writer-{a}\n", add_special_tokens=False)) for a in range(authors))
    stretch = len(stream) // authors
    parts, shared, starts, owner = [], [], [], []
    for _ in range(count):
        a = int(rng.integers(authors))
        answer = int(np.clip(rng.normal(150, 85), 8, 288))
        context = int(rng.integers(290, 493)) if rng.random() < 0.31 else 0
        at = int(a * stretch + rng.integers(stretch - answer - context))
        piece = stream[at : at + context + answer]
        parts += [piece[:context], np.asarray(tags[a], np.int32), piece[context:]]
        shared.append(context)
        starts.append(context + len(tags[a]))
        owner.append(a)
    lengths = [sum(len(p) for p in parts[3 * i : 3 * i + 3]) for i in range(count)]
    return AuthorRows(
        np.concatenate(parts), np.r_[0, np.cumsum(lengths)].astype(np.int64), np.asarray(shared, np.int32),
        np.asarray(starts, np.int32), np.asarray(owner, np.int32), equal_author_mass(owner), tags,
    )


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
    ap.add_argument("--read", type=int, default=0, help="also time reading this many rows under every author")
    ap.add_argument("--profile", type=Path, help="write a table of one step's kernels here")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    wrapped = wrap_hf_causal_lm(args.model, lora_r=args.rank, lora_alpha=2.0 * args.rank, dtype=torch.bfloat16,
                                device="cuda", attn_implementation="sdpa")
    rows = make_rows(args.text, wrapped.tokenizer, args.rows, 18, 0)
    layers = len(wrapped.trunk.layers)
    count = args.checkpointed_layers
    fuse = args.variant in ("fused", "fp8")
    if not fuse:
        if args.variant == "plain":
            LoRALinear.forward = plain_lora_forward
        author_writer.answer_logprobs = PlainHead(args.variant == "plain")
        count = math.ceil(layers / 3) if count is None else count
    recipe = AuthorWriterRecipe(wrapped, rows, WriterConfig(max_tokens=args.pack, seed=args.seed),
                                fuse=fuse, fp8_backward=args.variant == "fp8", checkpointed_layers=count)
    steps = args.warmup + args.steps
    cfg = RunConfig(run_dir=args.out.parent, total_steps=max(steps, 1), lr=args.lr, weight_decay=0.02)
    state = recipe.build_state(cfg)
    gate = recipe.parity_gate(state)
    print("gate", gate.passed, gate.detail, flush=True)

    params = [p for g in state.optimizer.param_groups for p in g["params"]]
    stream = iter(recipe.build_data(cfg)[0])
    losses: list[float] = []
    ramp = max(1, round(0.05 * steps))

    def step(k: int) -> tuple[torch.Tensor, int]:
        items = next(stream)
        for g in state.optimizer.param_groups:
            g["lr"] = args.lr * g["lr_mult"] * min(1.0, (k + 1) / ramp)
        loss, info = recipe.forward_and_loss(state, items)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        state.optimizer.step()
        state.optimizer.zero_grad(set_to_none=True)
        return loss.detach() / info["mass"], int(sum(rows.lengths[i] for i, _ in items))

    kept = [step(k)[0] for k in range(args.warmup)]
    torch.cuda.reset_peak_memory_stats()
    meter = Meter()
    tokens = 0
    with meter:
        for k in range(args.steps):
            loss, n = step(args.warmup + k)
            kept.append(loss)
            tokens += n
    losses = torch.stack(kept).tolist()
    result = {
        "variant": args.variant,
        "model": args.model,
        "pack": args.pack,
        "rows_per_pack": len(rows) / recipe.pack_count,
        "mean_row_tokens": float(rows.lengths.mean()),
        "scored_share": float((rows.lengths - rows.starts).sum() / rows.lengths.sum()),
        "rank": args.rank,
        "checkpointed_layers": recipe.checkpointed_layers,
        "layers": layers,
        "fused_layers": recipe.fused_layers,
        "tokens_per_second": tokens / meter.seconds,
        "ms_per_step": 1e3 * meter.seconds / args.steps,
        "joules_per_token": meter.used / tokens,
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
    if args.read:
        keep = np.arange(args.read)
        cut = rows.offsets[args.read]
        some = AuthorRows(rows.tokens[:cut], rows.offsets[: args.read + 1], rows.shared[keep], rows.starts[keep],
                          rows.authors[keep], equal_author_mass(rows.authors[keep]), rows.tags)
        for share in (True, False):
            score_authors(wrapped, some, share=share)
            with meter:
                got = np.stack(score_authors(wrapped, some, share=share))
            result[f"read_shared_{share}".lower()] = {
                "answers_per_second": args.read / meter.seconds,
                "joules_per_answer": meter.used / args.read,
                "named": float((got.argmax(1) == some.authors).mean()),
            }
            result.setdefault("read_scores", []).append(got[:8].tolist())
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("loss_per_answer", "read_scores")}))


if __name__ == "__main__":
    main()
