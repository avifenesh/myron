"""Compare like-for-like replay results without loading a model or a checkpoint."""

from __future__ import annotations

import hashlib
import json
import math
import random

from .paired import paired_summary


def first_misses(slots, path):
    """Partition greedy first rejections by the last stage that kept the token.

    At a reached position the recorded predecessor is still correct. The tree
    can take three children per parent. The chain can only take the first.
    Unreached positions and censored histories add no failures.
    """

    def counts(rows):
        filtered = shortlist = ranking = budget = 0
        for s in rows:
            n = s["reached"]
            if not n:
                continue
            # The writer divides integer counts by the number reached.
            # Undo that division per slot, before summing across slots.
            available, hit, kept = (
                round(n * s[field])
                for field in ("available", "hit", "top3" if path == "tree" else "first")
            )
            taken = s["accepted"]
            if not (0 <= taken <= kept <= hit <= available <= n):
                raise ValueError("greedy stage counts mismatch")
            if path == "chain" and taken != kept:
                raise ValueError("greedy chain acceptance mismatch")
            filtered += int(n) - available
            shortlist += available - hit
            ranking += hit - kept
            budget += kept - int(taken)
        return {
            "filtered": filtered,
            "outside_topk": shortlist,
            "ranking": ranking,
            "budget": budget,
        }

    return {"all": counts(slots), "positions_2_5": counts(slots[1:5])}


def _reference(run):
    """Only the parameter selection and joint unary term vary between arms."""
    contract = dict(run["contract"])
    contract.pop("mode")
    contract["recipe"] = {k: v for k, v in contract["recipe"].items() if k != "unary"}
    return (
        contract,
        run["step"],
        run["rows"],
        run["tokens"],
        run["holdout"],
        run["before"],
        [{k: v for k, v in row.items() if k != "after"} for row in run["paired"]],
    )


def _check(rows, stage, width, block):
    # The paired data and aggregate counters must describe the same export.
    if len(block["slots"]) != int(width) - 1:
        raise ValueError("replay width mismatch")
    slots = block["slots"]
    if block["anchors"] != slots[0]["valid"] or not math.isclose(
        block["replay_prefix"], sum(s["accepted"] for s in slots) / slots[0]["valid"]
    ):
        raise ValueError("replay prefix or anchor count mismatch")
    for i, slot in enumerate(block["slots"]):
        for key in ("valid", "accepted", "reached"):
            count = sum(r[stage][width][key][i] for r in rows)
            if not math.isclose(count, slot[key], rel_tol=1e-6, abs_tol=1e-6):
                raise ValueError(
                    f"replay mismatch at {stage} width {width} slot {i + 1} {key}"
                )
        valid = slot["valid"]
        for key in ("fixed_first", "fixed_top3", "fixed_hit"):
            count = sum(r[stage][width][key][i] for r in rows)
            rate = slot[key]
            if not (
                (not valid and not count and rate is None)
                or (
                    valid
                    and rate is not None
                    and 0 <= rate <= 1
                    and math.isclose(count, valid * rate, rel_tol=0, abs_tol=1e-6)
                )
            ):
                raise ValueError(
                    f"rank count mismatch at {stage} width {width} slot {i + 1} {key}"
                )


def _training_digest(directory, run, raw):
    if "training_log_sha256" in run:
        return run["training_log_sha256"]
    # The original pilot stored the two file hashes together, before the
    # trainer wrote the digest directly into metrics.json. Validate the
    # exact bytes we parsed and never follow a path from the manifest.
    manifest = directory / "SHA256SUMS"
    if manifest.is_file():
        found = {}
        for line in manifest.read_text().splitlines():
            digest, _, name = line.partition("  ")
            if name in ("metrics.json", "train.jsonl"):
                if name in found:
                    raise ValueError("ambiguous legacy training log digest")
                found[name] = digest
        if found.get("metrics.json") == hashlib.sha256(raw).hexdigest():
            return found.get("train.jsonl")
    raise ValueError("missing training log digest or unverified legacy metrics")


def _replay(archive, contract, first):
    """Recreate a resumed segment without the model, including partial batches."""
    train = [r for r in archive.train if len(r.ids) > r.p0 + 1]
    size = contract["batch_rows"]
    if not train or size < 1:
        raise ValueError("empty training archive or invalid batch size")
    epoch, start = divmod(first, math.ceil(len(train) / size))
    while True:
        order = train.copy()
        random.Random(contract["seed"] + epoch).shuffle(order)
        for i in range(start * size, len(order), size):
            yield order[i : i + size]
        epoch, start = epoch + 1, 0


def training_exposure(log, run, expected, archive=None):
    """Count anchors once and actual loss weight at each width in this segment.

    A resumed log starts after its checkpoint. Sampled prefixes have fractional
    reach, so keep the sums in floating point and allow FP32 reduction noise.
    """
    recipe = run["contract"]["recipe"]
    greedy = recipe["policy"] == "greedy"
    tolerance = 0.0 if greedy else 1e-6
    first = run["resumed_step"]
    if archive is not None:
        batches = _replay(archive, run["contract"], first)
        prompts = replies = 0
        order = hashlib.sha256()
    counts = {
        str(w): {k: [0] * (w - 1) for k in ("valid", "reached", "accepted")}
        for w in recipe["widths"]
    }
    tokens = rows = anchors = updates = 0
    digest = hashlib.sha256()
    with log.open("rb") as stream:
        for line in stream:
            digest.update(line)
            step = json.loads(line)
            updates += 1
            blocks = step["blocks"]
            if step["step"] != first + updates or blocks.keys() != counts.keys():
                raise ValueError("training step or width mismatch")
            n = next(iter(blocks.values()))["anchors"]
            if archive is not None:
                batch = next(batches)
                if (
                    len(batch) != step["rows"]
                    or sum(len(r.ids) for r in batch) != step["tokens"]
                    or sum(min(recipe["anchors"], len(r.ids) - r.p0 - 1) for r in batch)
                    != n
                ):
                    raise ValueError("training step differs from archive replay")
                for r in batch:
                    prompts += r.p0
                    replies += len(r.ids) - r.p0
                    order.update(bytes.fromhex(r.key))
            weight = 0
            for width, totals in counts.items():
                block = blocks[width]
                slots = block["slots"]
                if (
                    type(n) is not int
                    or n < step["rows"]
                    or block["anchors"] != n
                    or len(slots) != int(width) - 1
                    or slots[0]["valid"] != n
                    or slots[0]["reached"] != n
                ):
                    raise ValueError("training anchor mismatch")
                previous = available = n
                for i, slot in enumerate(slots):
                    valid, reached, taken = (
                        slot["valid"],
                        slot["reached"],
                        slot["accepted"],
                    )
                    if not (
                        type(valid) is int
                        and 0 <= taken <= reached <= valid <= available
                        and (
                            reached <= previous
                            or math.isclose(reached, previous, rel_tol=tolerance)
                        )
                    ):
                        raise ValueError("training prefix count mismatch")
                    for k, values in totals.items():
                        if greedy and int(slot[k]) != slot[k]:
                            raise ValueError("fractional greedy training count")
                        values[i] += int(slot[k]) if greedy else slot[k]
                    weight += reached
                    previous, available = taken, valid
            if not math.isclose(weight, step["weight"], rel_tol=tolerance):
                raise ValueError("training denominator mismatch")
            anchors += n
            rows += step["rows"]
            tokens += step["tokens"]
    if digest.hexdigest() != expected:
        raise ValueError("training log digest mismatch")
    if (
        updates == 0
        or updates + first != run["step"]
        or tokens != run["training_sequence_tokens"]
        or rows != run["training_rows"]
    ):
        raise ValueError("training log disagrees with final cursor")
    result = {
        "log_sha256": digest.hexdigest(),
        "resumed_step": first,
        "updates": updates,
        "sequence_tokens": tokens,
        "rows": rows,
        "anchors": anchors,
        "reached": sum(sum(v["reached"]) for v in counts.values()),
        "per_width": counts,
    }
    if archive is not None:
        result["archive"] = {
            "data_sha256": archive.digest,
            "order_sha256": order.hexdigest(),
            "prompt_tokens": prompts,
            "reply_tokens": replies,
        }
    return result


def compare(directories, primary, *, data=None):
    """Choose a serving diagnostic. A replay comparison cannot promote a model."""
    reference = None
    archive = None
    arms = {}
    for directory in directories:
        raw = (directory / "metrics.json").read_bytes()
        run = json.loads(raw)
        recipe = run["contract"]["recipe"]
        mode = run["contract"]["mode"]
        if mode in arms:
            raise ValueError(f"duplicate comparison mode {mode}")
        if reference is None:
            reference = _reference(run)
            widths = [str(w) for w in recipe["widths"]]
            if str(primary) not in widths:
                raise ValueError("primary width was not evaluated")
            if data is not None:
                from .data import Archive

                contract = run["contract"]
                archive = Archive(
                    data,
                    vocab=202048,
                    holdout=contract["holdout"],
                    seed=contract["seed"],
                    diverse=contract["diverse"],
                )
                if archive.digest != contract["data"]:
                    raise ValueError("training archive digest mismatch")
        elif _reference(run) != reference:
            raise ValueError(
                f"baseline, contract, holdout or training cursor mismatch for {mode}"
            )
        rows = run["paired"]
        stats = paired_summary(rows, seed=run["contract"]["seed"])
        # Recompute confidence intervals from raw observations. Different
        # NumPy releases can draw different bootstrap samples.
        for width in widths:
            for stage in ("before", "after"):
                if not math.isclose(
                    stats["all"][width]["prefix"][stage],
                    run[stage][width]["replay_prefix"],
                    rel_tol=1e-6,
                    abs_tol=1e-6,
                ):
                    raise ValueError(f"paired observations mismatch for {mode}")

        summary = {
            "trainable": run["trainable"],
            "training": training_exposure(
                directory / "train.jsonl",
                run,
                _training_digest(directory, run, raw),
                archive,
            ),
            "bf16_changed": sum(x["changed"] for x in run["export_changes"].values()),
            "paired": stats,
        }
        if recipe["policy"] == "greedy":
            summary["first_misses"] = {w: {} for w in widths}
        for w in widths:
            for stage in ("before", "after"):
                block = run[stage][w]
                _check(rows, stage, w, block)
                if "first_misses" in summary:
                    summary["first_misses"][w][stage] = first_misses(
                        block["slots"], recipe["path"]
                    )
        arms[mode] = summary

    if not arms:
        raise ValueError("no completed arms supplied")

    def delta(arm, width):
        return arms[arm]["paired"]["all"][width]["prefix"]["delta"]

    gains = [arm for arm in arms if all(delta(arm, w) > 0 for w in widths)]
    # Prefer broad gains, then the primary width, then fewer trained parameters.
    chosen = max(
        gains or arms, key=lambda k: (delta(k, str(primary)), -arms[k]["trainable"])
    )
    return {
        "candidate": chosen,
        "purpose": "Serving diagnostic only. Compare against the untouched assistant on independent sessions.",
        "improved_all_widths": gains,
        "primary": primary,
        "steps": run["step"],
        "rows": run["rows"],
        "tokens": run["tokens"],
        "policy": recipe["policy"],
        "path": recipe["path"],
        "holdout": run["holdout"],
        "arms": arms,
    }
