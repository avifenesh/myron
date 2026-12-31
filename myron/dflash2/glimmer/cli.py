"""Train and validate a Glimmer DFlash2 assistant for the packed Q24 target."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import Counter
from dataclasses import replace
from pathlib import Path


def parser():
    p = argparse.ArgumentParser(prog="myron dflash2 glimmer", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    audit = sub.add_parser(
        "audit", help="verify exact token hashes and split integrity before GPU use"
    )
    parity = sub.add_parser(
        "parity", help="compare the assistant with an independent MLX capture"
    )
    train = sub.add_parser(
        "train", help="adapt a packed assistant and score the reloaded export"
    )
    report = sub.add_parser(
        "compare", help="check matched runs and attribute first rejections"
    )
    live = sub.add_parser(
        "serving", help="compare repeated greedy sessions with matched MTP turn logs"
    )
    live.add_argument(
        "--pair",
        metavar=("STOCK", "CANDIDATE"),
        nargs=2,
        type=Path,
        required=True,
        action="append",
        help="one pair of JSONL turn logs per repetition of the same workload",
    )
    live.add_argument("--turns", required=True, type=int, help="expected turns per log")
    report.add_argument(
        "runs", type=Path, nargs="+", help="directories containing metrics.json"
    )
    report.add_argument(
        "--data",
        type=Path,
        help="replay the original archive cursor to verify batches and count reply tokens",
    )
    report.add_argument(
        "--primary",
        type=int,
        choices=(8, 16),
        default=8,
        help="width used to select a serving diagnostic",
    )
    for item in (audit, train):
        item.add_argument(
            "--data",
            type=Path,
            required=True,
            help="Q24 data/rows directory or one Parquet shard",
        )
        item.add_argument(
            "--holdout",
            type=int,
            required=True,
            help="number of conversation groups to reserve",
        )
        item.add_argument("--seed", type=int, default=0)
        item.add_argument(
            "--diverse",
            action="store_true",
            help="prioritize held-out domain, context and turn coverage",
        )
    for item in (parity, train):
        item.add_argument(
            "--target",
            type=Path,
            required=item is train,
            help="Q24 G64 model directory. Omit for assistant-only parity.",
        )
        item.add_argument(
            "--init", type=Path, required=True, help="G128 MLX DFlash2 directory"
        )
        item.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
        item.add_argument(
            "--dtype", choices=("float32", "bfloat16"), default="bfloat16"
        )
        item.add_argument("--prefill-chunk", type=int, default=2048)
        item.add_argument(
            "--attention", choices=["sdpa", "flash_attention_2"], default="sdpa"
        )
        item.add_argument(
            "--window",
            type=int,
            default=1024,
            help="serving context window including the anchor",
        )
    parity.add_argument(
        "--oracle",
        type=Path,
        required=True,
        help="capture from tools/dflash2/glimmer_oracle.py",
    )
    train.add_argument(
        "--out",
        type=Path,
        required=True,
        help="new directory for state, metrics, and MLX export",
    )
    train.add_argument(
        "--steps",
        type=int,
        required=True,
        help="total optimizer steps including resumed steps",
    )
    train.add_argument(
        "--mode", choices=["projection", "selector", "joint"], required=True
    )
    train.add_argument("--lr", type=float, required=True)
    train.add_argument(
        "--also",
        choices=["projection", "selector", "joint"],
        nargs="+",
        help="run these additional modes from the same untouched initializer",
    )
    train.add_argument(
        "--reuse-gib",
        type=float,
        default=0.0,
        help="host memory budget for frozen teacher features within this process",
    )
    train.add_argument(
        "--batch-rows",
        type=int,
        default=1,
        help="sequences per pooled optimizer update",
    )
    train.add_argument("--policy", choices=["greedy", "sampled"], required=True)
    train.add_argument(
        "--path",
        choices=["chain", "tree"],
        default="chain",
        help="stop at first top-1 miss or first miss in the full greedy tree",
    )
    train.add_argument(
        "--greedy-holdout",
        type=int,
        metavar="TOKENS",
        help="replace validation replies with fresh greedy Q24 continuations",
    )
    train.add_argument("--loss", choices=["ce", "tv"], required=True)
    train.add_argument(
        "--unary",
        type=float,
        default=1.0,
        help="full vocabulary CE weight in joint mode",
    )
    train.add_argument("--max-norm", type=float, default=1.0)
    train.add_argument(
        "--widths", nargs="+", type=int, choices=[8, 16], default=[8, 16]
    )
    train.add_argument("--anchors", type=int, default=16)
    train.add_argument("--head-chunk", type=int, default=64)
    train.add_argument(
        "--vocabulary",
        type=Path,
        help="MLX capture with --omlx-vocabulary. Omit for full-head proposals.",
    )
    train.add_argument("--resume", type=Path, help="step file from a matching run")
    train.add_argument(
        "--save-every",
        type=int,
        default=0,
        help="additional checkpoint interval (last always saved)",
    )
    return p


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "serving":
        from .serving import compare_sessions

        print(
            json.dumps(
                compare_sessions(args.pair, args.turns), indent=2, allow_nan=False
            )
        )
        return 0
    if args.command == "compare":
        from .compare import compare

        print(
            json.dumps(
                compare(args.runs, args.primary, data=args.data),
                indent=2,
                allow_nan=False,
            )
        )
        return 0
    if args.command == "audit":
        from .data import Archive, strata

        data = Archive(
            args.data,
            vocab=202048,
            seed=args.seed,
            holdout=args.holdout,
            diverse=args.diverse,
        )
        rows = data.train + data.held
        print(
            json.dumps(
                {
                    "digest": data.digest,
                    "counts": data.counts,
                    "domains": Counter(x.domain for x in rows),
                    "thinking": Counter(x.effort for x in rows),
                    "longest": max(len(x.ids) for x in rows),
                    "held": Counter(k for x in data.held for k in strata(x)),
                }
            )
        )
        return 0

    import torch

    # CUDA backward reductions can change a BF16 export after restoring
    # identical AdamW state. Request deterministic kernels before the first
    # forward and restore the caller's policy, even on an invalid checkpoint.
    previous = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    workspace = args.device == "cuda" and "CUBLAS_WORKSPACE_CONFIG" not in os.environ
    try:
        if workspace:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
        return _execute(args)
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn)
        if workspace:
            os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)


def _execute(args):
    import torch

    from ..model import D2Config
    from .teacher import Reuse, Teacher
    from .weights import Affine, assistant

    initial = Affine(args.init, group=128)
    cfg = D2Config.from_json(args.init / "config.json")
    if args.command == "train":
        if args.greedy_holdout is not None and (
            args.policy != "greedy" or args.greedy_holdout < 2
        ):
            raise ValueError(
                "greedy holdout requires greedy policy and two or more tokens"
            )
        from .data import Archive
        from .engine import Recipe
        from .objective import Vocabulary
        from .run import run

        if args.out.exists():
            raise FileExistsError(args.out)
        modes = [args.mode, *(args.also or [])]
        if len(set(modes)) != len(modes) or (args.also and args.resume):
            raise ValueError("comparison needs distinct modes and a fresh start")
        if not math.isfinite(args.reuse_gib) or args.reuse_gib < 0:
            raise ValueError("invalid reuse budget")
        if (
            min(args.steps, args.holdout, args.batch_rows) < 1
            or args.save_every < 0
            or not all(math.isfinite(f) and f > 0 for f in [args.lr, args.max_norm])
            or not math.isfinite(args.unary)
            or args.unary < 0
        ):
            raise ValueError(
                "invalid steps, holdout, batch size, learning rate, clipping, or loss"
            )
        recipe = Recipe(
            tuple(args.widths),
            args.anchors,
            args.head_chunk,
            args.policy,
            args.loss,
            args.unary if args.mode == "joint" else 0.0,
            args.path,
        )
        if max(recipe.widths) > cfg.block:
            raise ValueError("width exceeds draft block")
        data = Archive(
            args.data,
            vocab=cfg.vocab,
            holdout=args.holdout,
            seed=args.seed,
            diverse=args.diverse,
        )
        vocabulary = (
            Vocabulary.from_oracle(
                args.vocabulary, args.target / "tokenizer.json", cfg.vocab
            )
            if args.vocabulary
            else None
        )
        torch.manual_seed(args.seed)

    dtype = getattr(torch, args.dtype)
    teacher = None
    if args.target is not None:
        target = Affine(args.target, group=64)
        family = target.config["text_config"]
        dims = (
            family["vocab_size"],
            family["hidden_size"],
            family["num_hidden_layers"],
        )
        if dims != (cfg.vocab, cfg.hidden, initial.config["num_target_layers"]):
            raise ValueError("target vocabulary, hidden width, or layer count mismatch")
        teacher = Teacher(
            target,
            taps=cfg.taps,
            device=args.device,
            dtype=dtype,
            chunk=args.prefill_chunk,
            attention=args.attention,
        )

    def fresh():
        return assistant(initial, device=args.device, dtype=dtype, window=args.window)

    if args.command == "parity":
        from .parity import parity

        result = parity(fresh(), args.oracle, teacher=teacher)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result["discrete_match"] else 1
    if args.reuse_gib:
        teacher = Reuse(teacher, int(args.reuse_gib * (1 << 30)), window=args.window)
    if args.also:
        args.out.mkdir(parents=True, exist_ok=False)
    control = None
    for mode in modes:
        child = argparse.Namespace(**vars(args))
        child.mode = mode
        if args.also:
            child.out = args.out / mode
        if args.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(args.seed)
        result = run(
            child,
            data,
            initial,
            target,
            teacher,
            fresh(),
            replace(recipe, unary=args.unary if mode == "joint" else 0.0),
            vocabulary,
        )
        match = (result["holdout"], result["tokens"], result["rows"])
        if control is not None and control != match:
            raise RuntimeError("holdout or training cursor changed across modes")
        control = match
    return 0
