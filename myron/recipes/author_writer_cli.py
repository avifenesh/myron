"""`myron author-writer`: encode rows, train on one or several cards, and score candidate authors."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _pair(text: str) -> tuple[str, float]:
    key, sep, value = text.rpartition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"{text!r} is not PATTERN=NUMBER")
    return key, float(value)


def _steps(text: str) -> tuple[int, ...]:
    return tuple(int(s) for s in text.split(",") if s.strip())


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="myron author-writer", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    e = sub.add_parser("encode", help="Tokenize JSONL records into an .npz of rows")
    e.add_argument("--tokenizer", required=True, help="model directory or id")
    e.add_argument("--records", type=Path, required=True,
                   help='JSONL of {"author", "answer", "prompt"?, "companions"?, "rivals"?, "weight"?}')
    e.add_argument("--format", type=Path, required=True,
                   help='JSON with {"authors": [...]} and any other field of AuthorFormat')
    e.add_argument("--out", type=Path, required=True)

    t = sub.add_parser("train", help="Train adapters; start it with torchrun for several cards")
    t.add_argument("--model", required=True)
    t.add_argument("--rows", type=Path, required=True, help=".npz of AuthorRows")
    t.add_argument("--run-dir", type=Path, required=True)
    t.add_argument("--eval", action="append", default=[], metavar="NAME=FILE", help="held-out .npz, repeatable")
    t.add_argument("--init-adapter", type=Path, help="PEFT directory to start from; its rank and alpha then apply")
    t.add_argument("--rank", type=int, default=16)
    t.add_argument("--lora-alpha", type=float, default=32.0)
    t.add_argument("--rank-pattern", type=_pair, action="append", default=[], metavar="MODULE=RANK")
    t.add_argument("--lora-alpha-pattern", type=_pair, action="append", default=[], metavar="MODULE=ALPHA")
    t.add_argument("--alpha", type=float, default=1.0, help="weight of the likelihood term")
    t.add_argument("--beta", type=float, help="inverse temperature of the contrast between candidates; leave out for none")
    t.add_argument("--learn-beta", action="store_true", help="train beta from there, without weight decay")
    t.add_argument("--weighting", choices=("step", "pass"), default="step")
    t.add_argument("--share-prefix", action="store_true",
                   help="one copy of the prefix for all branches of a row; the gate decides whether that is exact enough")
    t.add_argument("--plan", type=Path,
                   help=".npz with order [rows] and packet_offsets [packs + 1] to follow instead of the own packing")
    t.add_argument("--probe", type=Path,
                   help=".json with packs of training rows whose S goes to watch/probe_step_N.json")
    t.add_argument("--probe-steps", type=_steps, default=(0,), metavar="N,N,...")
    t.add_argument("--held", type=Path, help=".npz of other rows whose S goes to watch/held_step_N.json")
    t.add_argument("--held-plan", type=Path, help="as --plan, for --held")
    t.add_argument("--held-steps", type=_steps, default=(0,), metavar="N,N,...")
    t.add_argument("--lr", type=float, required=True,
                   help="peak learning rate. Search for it, and choose with rows held back from training (--held). Start "
                        "the search at 1.5e-4 for a fresh adapter and ten times lower with --init-adapter (seen in one "
                        "search, without a receipt)")
    t.add_argument("--lr-mult", type=_pair, action="append", default=[], metavar="REGEX=MULTIPLE")
    t.add_argument("--beta-lr", type=float, help="peak rate of the learned beta, on the same schedule; default: --lr")
    t.add_argument("--warmup-steps", type=int, default=0)
    t.add_argument("--min-lr-ratio", type=float, default=0.1)
    t.add_argument("--weight-decay", type=float, default=0.02)
    t.add_argument("--max-grad-norm", type=float, default=1.0)
    t.add_argument("--max-tokens", type=int, default=8192, help="capacity of a pack")
    t.add_argument("--grad-accum", type=int, default=1, help="packs per card and step")
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--steps", type=int, help="length of the schedule; default: every pass in full")
    t.add_argument("--stop-at-step", type=int, help="pause here; the same command without it resumes")
    t.add_argument("--save-steps", type=_steps, default=(), metavar="N,N,...", help="keep the adapter of these steps")
    t.add_argument("--ckpt-every", type=int, default=100)
    t.add_argument("--eval-every", type=int, help="steps between scores of --eval; default: the start and the end only")
    t.add_argument("--fp8-backward", action=argparse.BooleanOptionalAction, default=None,
                   help="carry the frozen matrices' backward in FP8; default: where supported, without a contrast. The "
                        "gate before the first step decides whether that is exact enough; if it fails, turn this off")
    t.add_argument("--fp32-sums", action="store_true",
                   help="add the residual stream, the adapters and the logits up in fp32; default: only the logits")
    t.add_argument("--gradient-rows", type=int, default=32, metavar="N",
                   help="rows, drawn at random and the same in every run, on which the gate compares the gradient; 0 "
                        "takes its four rows, where a single row can decide")
    t.add_argument("--checkpointed-layers", type=int, help="default: the fewest that fit")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--dry-run", action="store_true", help="print the packing and stop")

    r = sub.add_parser("read", help="Score every row under its candidate authors, or under all")
    r.add_argument("--model", required=True)
    r.add_argument("--adapter", type=Path, required=True)
    r.add_argument("--rows", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True, help=".npz with S [rows, K] and author_id [rows, K]")
    r.add_argument("--all-authors", action="store_true")
    r.add_argument("--max-tokens", type=int, default=16384)
    return p


def _load(model: str, adapter: Path | None, device: Any, **lora: Any) -> Any:
    import torch

    from myron.hf import wrap_hf_causal_lm

    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    wrapped = wrap_hf_causal_lm(model, dtype=dtype, device=device, attn_implementation="sdpa", load_tokenizer=False,
                                **lora)
    if adapter is not None:
        wrapped.load_peft_pretrained(adapter)
    return wrapped


def _encode(args: argparse.Namespace) -> dict[str, Any]:
    from transformers import AutoTokenizer

    from myron.recipes.author_writer import AuthorFormat, encode_author_rows

    spec = json.loads(args.format.read_text(encoding="utf-8"))
    fmt = AuthorFormat(**{**spec, "authors": tuple(spec["authors"])})
    with args.records.open(encoding="utf-8") as f:
        rows = encode_author_rows((json.loads(line) for line in f if line.strip()),
                                  AutoTokenizer.from_pretrained(args.tokenizer), fmt)
    rows.save(args.out)
    return {"rows": len(rows), "candidates": rows.candidate_id.shape[1], "ctx_tokens": len(rows.ctx_ids),
            "target_tokens": len(rows.target_ids), "sha256": rows.sha256()}


def _export(wrapped: Any, recipe: Any, out: Path, step: int) -> None:
    from dataclasses import asdict

    wrapped.save_peft_pretrained(out)
    settings = {"step": step, "beta": recipe.beta, "config": asdict(recipe.config)}
    (out / "author_writer.json").write_text(json.dumps(settings, indent=1) + "\n", encoding="utf-8")


def _train(args: argparse.Namespace) -> dict[str, Any] | None:
    from dataclasses import asdict

    import torch

    from myron.backends.torch_cuda.dist import DistContext
    from myron.backends.torch_cuda.runner import CudaEngineRunner
    from myron.protocol import RunConfig
    from myron.recipes.author_writer import (
        LOG_BETA,
        AuthorRows,
        AuthorWriterRecipe,
        WriterConfig,
        branch_tokens,
        load_held,
        load_plan,
        load_probe,
        plan_packs,
    )

    rows = AuthorRows.load(args.rows)
    lr_mult = tuple(args.lr_mult)
    if args.beta_lr is not None:
        lr_mult = ((f"^{LOG_BETA}$", args.beta_lr / args.lr), *lr_mult)
    config = WriterConfig(
        max_tokens=args.max_tokens, epochs=args.epochs, alpha=args.alpha, beta=args.beta, learn_beta=args.learn_beta,
        weighting=args.weighting, share_prefix=args.share_prefix, lr_mult=lr_mult, seed=args.seed,
    )
    if args.dry_run:
        authors = rows.authors[:, None] if args.beta is None else rows.candidate_id
        group = int(os.environ.get("WORLD_SIZE", "1")) * args.grad_accum
        lengths = branch_tokens(rows, authors, config.share_prefix)
        plan = (load_plan(args.plan, lengths, args.max_tokens, group) if args.plan
                else plan_packs(lengths, args.max_tokens, group, args.seed))
        return {"rows": len(rows), "branches": int(authors.size), "packed_tokens": int(plan.tokens.sum()),
                "steps_per_pass": plan.steps, "unused_capacity": plan.unused_capacity,
                "straggler_share": plan.straggler_share}
    evals = dict(spec.split("=", 1) for spec in args.eval)
    ctx = DistContext.detect_and_init()
    try:
        torch.manual_seed(args.seed)  # The same fresh adapters on every rank.
        torch.cuda.manual_seed_all(args.seed)
        wrapped = _load(
            args.model, args.init_adapter, ctx.device, lora_r=args.rank, lora_alpha=args.lora_alpha,
            lora_rank_pattern={k: int(v) for k, v in args.rank_pattern} or None,
            lora_alpha_pattern=dict(args.lora_alpha_pattern) or None,
        )
        watch = []
        if args.probe:
            watch.append(load_probe(args.probe, rows, args.probe_steps))
        if args.held:
            watch.append(load_held(args.held, args.held_plan, args.max_tokens, args.held_steps, args.share_prefix))
        recipe = AuthorWriterRecipe(
            wrapped, rows, config, world_size=ctx.world_size, grad_accum=args.grad_accum,
            eval_rows={name: AuthorRows.load(path) for name, path in evals.items()},
            fp8_backward=args.fp8_backward, fp32_sums=args.fp32_sums,
            checkpointed_layers=args.checkpointed_layers, plan=args.plan, watch=watch,
            checkpoint=args.run_dir / "ckpt" / "latest" / "trainer_state.pt", gradient_rows=args.gradient_rows,
        )
        plan = recipe.plans[0]
        total = args.steps or sum(p.steps for p in recipe.plans)  # Some may have a pack more than others.
        receipt = CudaEngineRunner(
            RunConfig(
                run_dir=args.run_dir, total_steps=total, stop_at_step=args.stop_at_step, lr=args.lr,
                warmup_steps=args.warmup_steps, min_lr_ratio=args.min_lr_ratio, weight_decay=args.weight_decay,
                adam_betas=(0.9, 0.999), grad_accum=args.grad_accum, max_grad_norm=args.max_grad_norm,
                eval_every=(total if args.eval_every is None else args.eval_every) if evals else 0, ckpt_every=args.ckpt_every, save_trainable_only=True,
                seed=args.seed, torch_cosine_at_step_end=True, torch_require_finite_update=True,
                torch_strict_optimizer_resume=True, torch_save_steps=args.save_steps,
            )
        ).run(recipe)
        if not ctx.is_main:
            return None
        trained = {n for n, p in wrapped.model.named_parameters() if p.requires_grad}
        adapters = [args.run_dir / "adapter"]
        _export(wrapped, recipe, adapters[0], receipt.completed_steps)
        for saved in sorted(args.run_dir.glob("saves/step_*/weights.pt")):
            state = torch.load(saved, map_location=ctx.device, weights_only=True)
            wrapped.model.load_state_dict({k: v for k, v in state.items() if k in trained}, strict=False)
            adapters.append(saved.parent)
            _export(wrapped, recipe, saved.parent, int(saved.parent.name.removeprefix("step_")))
        result = {
            **asdict(receipt),
            "steps_per_pass": plan.steps,
            "unused_capacity": plan.unused_capacity,
            "straggler_share": plan.straggler_share,
            "fused_layers": recipe.fused_layers,
            "fp8_backward": recipe.fp8_backward,
            "fp32_sums": recipe.fp32_sums,
            "checkpointed_layers": recipe.checkpointed_layers,
            "parity": asdict(recipe.parity) | {"passed": recipe.parity.passed},
            "adapters": [str(a) for a in adapters],
        }
        names = ("rows", "plan", "init_adapter", "probe", "held", "held_plan")
        inputs = {k: getattr(args, k) for k in names if getattr(args, k)}
        files = {k: v / "adapter_model.safetensors" if v.is_dir() else v for k, v in inputs.items()}
        record = {
            "arguments": vars(args), "world_size": ctx.world_size, "total_steps": total, "result": result,
            "sha256": {k: hashlib.sha256(f.read_bytes()).hexdigest() for k, f in files.items()},
            "adamw": [{k: v for k, v in g.items() if k != "params"} | {"tensors": len(g["params"])}
                      for g in recipe.optimizer.param_groups],
        }
        (args.run_dir / "receipt.json").write_text(json.dumps(record, indent=1, default=str) + "\n", encoding="utf-8")
        return result
    finally:
        ctx.cleanup()


def _read(args: argparse.Namespace) -> dict[str, Any] | None:
    import numpy as np
    import torch
    import torch.distributed as dist

    from myron.backends.torch_cuda.dist import DistContext
    from myron.backends.torch_cuda.kernels.fused_decoder import fuse_decoder_layers
    from myron.recipes.author_writer import AuthorRows, named_share, score_authors

    rows = AuthorRows.load(args.rows)
    authors = rows.candidate_id
    if args.all_authors:
        authors = np.tile(np.arange(len(rows.tag_tokens), dtype=np.int32), (len(rows), 1))
    ctx = DistContext.detect_and_init()
    try:
        wrapped = _load(args.model, args.adapter, ctx.device)
        fuse_decoder_layers(wrapped.trunk)
        scores = score_authors(wrapped, rows, authors, args.max_tokens, rank=ctx.rank, world_size=ctx.world_size)
        if ctx.is_distributed:
            table = torch.from_numpy(scores).to(ctx.device)
            dist.all_reduce(table)
            scores = table.cpu().numpy()
        if not np.isfinite(scores).all():
            raise FloatingPointError(f"{int((~np.isfinite(scores)).any(1).sum())} of {len(rows)} rows have scores that "
                                     "are not finite. The adapter or the base model is broken")
        if not ctx.is_main:
            return None
        with args.out.open("wb") as f:
            np.savez(f, S=scores, author_id=authors, target_tokens=rows.target_tokens)
        own = torch.from_numpy((authors == rows.authors[:, None]).argmax(1))
        named = float(named_share(torch.from_numpy(scores), own).mean())
        return {"rows": len(rows), "candidates": int(authors.shape[1]), "named": named}
    finally:
        ctx.cleanup()


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    # It is read at the first CUDA allocation. The user's own setting stays.
    if not {"PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"} & os.environ.keys():
        os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    result = {"encode": _encode, "train": _train, "read": _read}[args.command](args)
    if result is not None:
        print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
