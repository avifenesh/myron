"""A bounded, reproducible comparison to the original packed assistant."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from .data import strata
from .engine import example_loss, summarize, update
from .paired import paired_summary
from .weights import Affine, assistant, export_assistant, trainable


def file_hash(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def identity(source):
    names = {"config.json", "model.safetensors.index.json", *source.shards.values()}
    return {name: file_hash(source.root / name) for name in sorted(names)}


@torch.no_grad()
def evaluate(model, teacher, held, recipe, seed, vocabulary, *, decoded):
    rng = random.Random(f"held/{seed}")
    stats = [
        example_loss(
            model, teacher, row, recipe, rng, vocabulary, decoded=decoded
        ).stats
        for row in held
    ]
    grouped = defaultdict(list)
    for row, item in zip(held, stats, strict=True):
        for key in strata(row):
            grouped[key].append(item)
    # Preserve matched rows for conversation-level resampling. The numeric
    # group ID is local to this split. Do not include prompt or response IDs.
    per_row = []
    for item in stats:
        per_row.append(
            {
                width: {
                    "anchors": int(v["valid"][0]),
                    "accepted": v["accepted"].tolist(),
                    "reached": v["reached"].tolist(),
                    "valid": v["valid"].tolist(),
                    "fixed_first": v["fixed_first"].tolist(),
                    "fixed_top3": v["fixed_top3"].tolist(),
                    "fixed_hit": v["fixed_hit"].tolist(),
                }
                for width, v in item.items()
            }
        )
    return (
        summarize(stats),
        {key: summarize(items) for key, items in grouped.items()},
        per_row,
    )


def save(path, data):
    if path.exists():
        raise FileExistsError(path)
    # A partially written file must never look like a resumable step.
    with tempfile.TemporaryDirectory(dir=path.parent) as stage:
        tmp = Path(stage) / path.name
        with tmp.open("wb") as f:
            torch.save(data, f)
            f.flush()
            os.fsync(f.fileno())
        tmp.rename(path)


def restore(path, contract, params, optimizer, train, *, previous_stops=None):
    state = torch.load(path, map_location="cpu", weights_only=True)
    # The first Glimmer pilot wrote the holdout digest, but no stop list.
    # Accept that schema only if the old rule selected exactly these IDs.
    if (
        contract.get("stop_ids") is not None
        and "stop_ids" not in state["contract"]
        and previous_stops == contract["stop_ids"]
    ):
        state["contract"]["stop_ids"] = previous_stops
    if state["contract"] != contract or list(params) != list(state["model"]):
        raise ValueError(
            "checkpoint contract mismatch: model, data, split, or training settings changed"
        )
    size = contract["batch_rows"]
    step = state["step"]
    epoch, index = divmod(step, math.ceil(len(train) / size))
    prefix = train.copy()
    random.Random(contract["seed"] + epoch).shuffle(prefix)
    rows = epoch * len(train) + index * size
    tokens = epoch * sum(len(x.ids) for x in train) + sum(
        len(x.ids) for x in prefix[: index * size]
    )
    if step < 1 or rows != state["rows"] or tokens != state["tokens"]:
        raise ValueError("checkpoint data cursor disagrees with step")
    opt = state["optimizer"]
    if opt["param_groups"] != optimizer.state_dict()["param_groups"] or len(
        opt["state"]
    ) != len(params):
        raise ValueError("checkpoint optimizer groups mismatch")
    for i, p in enumerate(params.values()):
        entry = opt["state"].get(i, {})
        if (
            entry.get("step") != step
            or any(
                k not in entry
                or entry[k].shape != p.shape
                or entry[k].dtype != torch.float32
                or not torch.isfinite(entry[k]).all()
                for k in ("exp_avg", "exp_avg_sq")
            )
            or (entry["exp_avg_sq"] < 0).any()
        ):
            raise ValueError("checkpoint optimizer step or moments invalid")
    with torch.no_grad():
        for name, p in params.items():
            value = state["model"][name]
            if (
                value.shape != p.shape
                or value.dtype != p.dtype
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"invalid checkpoint tensor {name}")
            p.copy_(value)
    optimizer.load_state_dict(state["optimizer"])
    return (
        state["step"],
        state["rows"],
        state["tokens"],
        state["before"],
        state["before_by_group"],
        state["before_rows"],
    )


def _held_rows(rows, teacher, limit, stops):
    valid = []
    digest = hashlib.sha256()
    generated = 0
    start = time.perf_counter()
    ended = 0
    for row_index, row in enumerate(rows, 1):
        if limit:
            prompt = row.ids[: row.p0]
            tokens = teacher.greedy(
                torch.from_numpy(prompt).long(), limit, stop_ids=stops
            )
            generated += len(tokens)
            ended += int(tokens[-1].item() in stops)
            print(
                json.dumps(
                    {
                        "stage": "validation_rollout",
                        "row": row_index,
                        "prompt": len(prompt),
                        "generated": len(tokens),
                        "stopped": tokens[-1].item() in stops,
                        "elapsed": time.perf_counter() - start,
                    }
                ),
                flush=True,
            )
            row = replace(
                row, ids=np.concatenate((prompt, tokens.numpy().astype(np.int32)))
            )
        digest.update(row.key.encode())
        digest.update(row.ids.astype("<i4", copy=False).tobytes())
        if len(row.ids) > row.p0 + 1:
            valid.append(row)
    return valid, {
        "source": "q24-greedy" if limit else "archive",
        "generated": generated,
        "stopped": ended,
        "at_limit": len(rows) - ended if limit else 0,
        "digest": digest.hexdigest(),
        "scored": len(valid),
        "too_short": len(rows) - len(valid),
    }


def _eos_ids(value, vocab):
    if value is None:
        return []
    ids = value if isinstance(value, list) else [value]
    if any(type(i) is not int or not 0 <= i < vocab for i in ids):
        raise ValueError("invalid EOS token ID")
    return sorted(set(ids))


def _target_stops(target):
    """Glimmer combines language EOS with the chat stops in generation_config."""
    text = target.config["text_config"]
    vocab = text["vocab_size"]
    stops = set()
    sources = [text, target.config]
    generation = target.root / "generation_config.json"
    if generation.is_file():
        sources.append(json.loads(generation.read_bytes()))
    for cfg in sources:
        stops.update(_eos_ids(cfg.get("eos_token_id"), vocab))
    if not stops:
        raise ValueError("greedy validation requires target EOS token IDs")
    return sorted(stops)


def run(args, data, initial, target, teacher, model, recipe, vocabulary):
    device = teacher.head.device
    train = [x for x in data.train if len(x.ids) > x.p0 + 1]
    stops = _target_stops(target) if args.greedy_holdout else []
    valid, held = _held_rows(
        data.held,
        teacher,
        args.greedy_holdout,
        stops,
    )
    if not train or not valid:
        raise ValueError(
            "need training and validation conversations with at least two reply tokens"
        )
    backend = {
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "cublas_workspace": os.getenv("CUBLAS_WORKSPACE_CONFIG")
        if device.type == "cuda"
        else None,
        "device": torch.cuda.get_device_name(device)
        if device.type == "cuda"
        else str(device),
        "matmul_precision": torch.get_float32_matmul_precision(),
    }
    contract = {
        "format": "myron-glimmer-dflash2-2",
        "backend": backend,
        "data": data.digest,
        "init": identity(initial),
        "target": identity(target),
        "vocabulary": file_hash(args.vocabulary) if args.vocabulary else None,
        "recipe": asdict(recipe),
        "seed": args.seed,
        "holdout": args.holdout,
        "diverse": args.diverse,
        "greedy_holdout": args.greedy_holdout,
        "holdout_digest": held["digest"],
        "reuse_gib": args.reuse_gib,
        "mode": args.mode,
        "dtype": args.dtype,
        "window": args.window,
        "batch_rows": args.batch_rows,
        "lr": args.lr,
        "max_norm": args.max_norm,
        "prefill_chunk": args.prefill_chunk,
        "attention": args.attention,
    }
    if args.greedy_holdout:
        contract["stop_ids"] = stops
    params = trainable(model, args.mode)
    opt = torch.optim.AdamW(
        list(params.values()), lr=args.lr, weight_decay=0.0, fused=device.type == "cuda"
    )
    if args.resume:
        old_stops = None
        if args.greedy_holdout:
            legacy = initial.config.get(
                "eos_token_id", teacher.model.config.eos_token_id
            )
            if isinstance(legacy, int):
                legacy = [legacy]
            if isinstance(legacy, list) and all(type(i) is int for i in legacy):
                old_stops = sorted(set(legacy))
        step, rows, tokens, before, before_groups, before_rows = restore(
            args.resume, contract, params, opt, train, previous_stops=old_stops
        )
        if step >= args.steps:
            raise ValueError("total steps must exceed the checkpoint step")
    else:
        step = rows = tokens = 0
        before, before_groups, before_rows = evaluate(
            model,
            teacher,
            valid,
            recipe,
            args.seed,
            vocabulary,
            decoded=bool(args.greedy_holdout),
        )

    args.out.mkdir(parents=True, exist_ok=False)
    start_step = step
    profile = {
        **backend,
        "trainable": sum(p.numel() for p in params.values()),
        "source": dict(data.counts),
        "holdout": held,
        "no_proposal": len(data.train) + len(data.held) - len(train) - len(valid),
        "resumed_step": step,
        "before": before,
        "before_by_group": before_groups,
        "contract": contract,
    }
    (args.out / "run.json").write_text(
        json.dumps(profile, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "stage": "before",
                "mode": args.mode,
                "anchors": {w: d["anchors"] for w, d in before.items()},
                "replay_prefix": {w: d["replay_prefix"] for w, d in before.items()},
                "trainable": profile["trainable"],
                "resume": step,
            }
        ),
        flush=True,
    )

    # Steps, not estimated token counts, define the cursor. Keep a partial
    # last batch. Row and anchor order reconstruct exactly at an epoch boundary.
    batches = math.ceil(len(train) / args.batch_rows)
    training_start = time.perf_counter()
    start_tokens, start_rows = tokens, rows
    epoch = None
    log_digest = hashlib.sha256()
    with (args.out / "train.jsonl").open("xb") as fp:
        while step < args.steps:
            current, index = divmod(step, batches)
            if current != epoch:
                order = train.copy()
                random.Random(args.seed + current).shuffle(order)
                epoch = current
            batch = order[index * args.batch_rows : (index + 1) * args.batch_rows]
            tick = time.perf_counter()
            metrics = update(
                model,
                teacher,
                params,
                opt,
                batch,
                recipe,
                random.Random(f"{args.seed}/{step}"),
                max_norm=args.max_norm,
                vocabulary=vocabulary,
            )
            step += 1
            tokens += metrics["tokens"]
            rows += len(batch)
            record = {"step": step, "elapsed": time.perf_counter() - tick, **metrics}
            line = (json.dumps(record, allow_nan=False) + "\n").encode()
            fp.write(line)
            fp.flush()
            log_digest.update(line)
            print(
                json.dumps({k: v for k, v in record.items() if k != "blocks"}),
                flush=True,
            )
            if step == args.steps or (args.save_every and step % args.save_every == 0):
                save(
                    args.out / f"step-{step:08d}.pt",
                    {
                        "step": step,
                        "rows": rows,
                        "tokens": tokens,
                        "contract": contract,
                        "model": {name: p.detach() for name, p in params.items()},
                        "optimizer": opt.state_dict(),
                        "before": before,
                        "before_by_group": before_groups,
                        "before_rows": before_rows,
                    },
                )
    training_elapsed = time.perf_counter() - training_start
    out = args.out / "assistant"
    deltas = export_assistant(initial, params, out)
    # Validate what is shipped, including BF16 rounding. Never select on the
    # unrounded FP32 optimizer weights.
    reloaded = assistant(
        Affine(out, group=128),
        device=device,
        dtype=teacher.head.dtype,
        window=args.window,
    )
    after, after_groups, after_rows = evaluate(
        reloaded,
        teacher,
        valid,
        recipe,
        args.seed,
        vocabulary,
        decoded=bool(args.greedy_holdout),
    )
    groups = {}
    paired = [
        {
            "group": groups.setdefault(row.group, len(groups)),
            "domain": row.domain,
            "turn": row.turn,
            "prompt": row.p0,
            "before": a,
            "after": b,
        }
        for row, a, b in zip(valid, before_rows, after_rows, strict=True)
    ]
    result = {
        **profile,
        "step": step,
        "resumed_step": start_step,
        "rows": rows,
        "tokens": tokens,
        "after": after,
        "after_by_group": after_groups,
        "paired": paired,
        "paired_summary": paired_summary(paired, seed=args.seed),
        "training_seconds_with_saves": training_elapsed,
        "training_log_sha256": log_digest.hexdigest(),
        "training_sequence_tokens": tokens - start_tokens,
        "training_rows": rows - start_rows,
        "reuse": dict(getattr(teacher, "stats", {})),
        "export_changes": deltas,
        "peak_device_bytes": torch.cuda.max_memory_allocated(device)
        if device.type == "cuda"
        else None,
    }
    (args.out / "metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                "stage": "after",
                "step": step,
                "replay_prefix": {w: d["replay_prefix"] for w, d in after.items()},
                "export": str(out),
            }
        ),
        flush=True,
    )
    return result
