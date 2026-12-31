"""`myron pair-specialist`: train small specialists for one pair of authors fold by fold, over a grid of models and
shares of the data, combine the seeds, and score texts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

SCORES = ("ce", "dpo", "dpo_logit", "classifier", "length")
PARTS = ("ce_a", "ce_b", "residual_a", "residual_b")
CHANCES = ("p_ce", "p_dpo", "p_classifier")  # of A, calibrated inside the training folds
FULL = "full"


def _floats(text: str) -> tuple[float, ...]:
    return tuple(float(x) for x in text.split(",") if x.strip())


def _words(text: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in text.split(",") if x.strip())


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="myron pair-specialist", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="Search, train and score the arms on every fold, on one card")
    r.add_argument("--model", required=True)
    r.add_argument("--share", type=float, default=1.0, help="of the training pairs, for a learning curve")
    r.add_argument("--pairs", type=Path, required=True,
                   help="JSONL of {pair, fold, component, a, b}; other fields come back in the scores")
    r.add_argument("--arms", type=_words, default=("ce", "dpo", "classifier"))
    g = sub.add_parser("grid", help="'run' for blocks of pairs, models, arms and shares, on every free card")
    g.add_argument("--block", nargs=4, action="append", required=True, metavar=("PAIRS", "MODELS", "ARMS", "SHARES"),
                   help="comma lists; every combination of a block is run, and blocks go in the order given")
    g.add_argument("--dry-run", action="store_true", help="print the commands and stop")
    for r in (r, g):
        _run_options(r)

    c = sub.add_parser("combine", help="Average the seeds and compare the arms")
    c.add_argument("--out", type=Path, required=True, help="the directory of the runs")
    c.add_argument("--draws", type=int, default=1000, help="bootstrap draws over components")

    s = sub.add_parser("score", help="Score single texts with kept weights")
    s.add_argument("--run", type=Path, required=True, help="a directory of weights that 'run' kept")
    s.add_argument("--texts", type=Path, required=True, help="JSONL of {id, text}")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--model", help="default: the base model of the run")
    return p


def _run_options(r: argparse.ArgumentParser) -> None:
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--folds", type=_words, default=(),
                   help=f"held-out folds, default all of them; '{FULL}' trains on every pair and keeps the weights")
    r.add_argument("--seeds", type=_words, default=("0",), help="they share a search, which is seed 0's")
    r.add_argument("--train", choices=("lora", "full"), default="lora", help="adapters or every weight")
    r.add_argument("--rank", type=int, default=64)
    r.add_argument("--max-text-tokens", type=int, default=1024)
    r.add_argument("--max-tokens", type=int, default=8192, help="capacity of a pack; a pack is a step")
    r.add_argument("--margin", choices=("mean", "sum"), default="mean")
    r.add_argument("--anchor", type=float, default=1.0, help="weight of the loss on each text alone")
    r.add_argument("--epochs", type=int, default=4, help="the most; the search picks how many")
    r.add_argument("--lrs", type=_floats, default=(), help="where the search starts; default: 6 rates, 50-fold")
    r.add_argument("--betas", type=_floats, default=())
    r.add_argument("--first-part", type=float, default=1 / 3, help="the share of its steps that every rate runs")
    r.add_argument("--keep", type=int, default=2, help="how many rates run the rest")
    r.add_argument("--save", action="store_true", help="keep the weights of every fold")


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write(path: Path, text: str) -> None:
    """All of the file or none of it: a finished file marks a finished fold."""
    part = path.with_name(path.name + ".part")
    part.write_text(text, encoding="utf-8")
    part.replace(path)


def _load(model: str, config: Any) -> Any:
    import torch

    from myron.hf import wrap_hf_causal_lm
    from myron.recipes.pair_specialist import PairModel

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" and config.train == "lora" else torch.float32
    wrapped = wrap_hf_causal_lm(
        model, lora_r=config.rank if config.train == "lora" else 0, lora_alpha=float(config.rank), dtype=dtype,
        device=device, attn_implementation="sdpa", load_tokenizer=False,
    )
    return PairModel(wrapped, config)


def _free_cards() -> list[str]:
    """The cards this process was given, or those that nobody uses."""
    given = os.environ.get("CUDA_VISIBLE_DEVICES")
    if given:
        return given.split(",")
    query = ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"]
    lines = subprocess.run(query, check=True, capture_output=True, text=True).stdout.splitlines()
    return [card.strip() for card, used in (line.split(",") for line in lines) if int(used) < 500]


CONFIG = ("train", "rank", "max_text_tokens", "max_tokens", "margin", "anchor", "epochs", "first_part", "keep", "lrs",
          "betas")


def _settings(args: argparse.Namespace, model: str, pairs: Path, arms: Sequence[str], share: float) -> dict[str, Any]:
    """What must be the same for finished files to count."""
    from myron.recipes.pair_specialist import PairConfig

    config = PairConfig(arms=tuple(arms), **{k: getattr(args, k) for k in CONFIG})
    return {"model": str(model), "share": share, "config": json.loads(json.dumps(asdict(config))),
            "pairs_sha256": hashlib.sha256(pairs.read_bytes()).hexdigest()}


def _finished(path: Path, settings: dict[str, Any]) -> dict[str, Any] | None:
    if not path.exists():
        return None
    got = json.loads(path.read_text(encoding="utf-8"))
    if any(got["settings"].get(k) != v for k, v in settings.items()):
        raise ValueError(f"{path} is from other settings or pairs; use another --out")
    return got


def _grid(args: argparse.Namespace) -> dict[str, Any]:
    """A job is one seed of one fold. The first seed's job searches, and the other seeds wait for what it found.

    A free card takes the first job that can start, so a later block fills the cards that an earlier one leaves idle.
    A cell is one block's model, share and pairs. When its last job ends, its scores and grid.json are written."""
    import time

    cells: dict[Path, dict[str, Any]] = {}
    jobs: list[dict[str, Any]] = []
    passed = [x for k in CONFIG if (v := getattr(args, k)) != ()
              for x in (f"--{k.replace('_', '-')}", ",".join(map(str, v)) if isinstance(v, tuple) else str(v))]
    passed += ["--save"] if args.save else []
    for pairs, models, arms, shares in args.block:
        for share in _floats(shares):
            for model in _words(models):
                for path in map(Path, _words(pairs)):
                    kind = "+".join(_words(arms))
                    home = args.out / path.stem / Path(model).name / f"share_{share:g}" / kind
                    if home in cells:
                        raise ValueError(f"two cells have the directory {home}")
                    folds = args.folds or tuple(sorted({str(r["fold"]) for r in _jsonl(path)}))
                    settings = _settings(args, model, path, _words(arms), share)
                    cells[home] = {"pairs": path.stem, "name": f"{Path(model).name}/{share:g}", "left": 0,
                                   "scored": any(f != FULL for f in folds)}
                    command = [sys.executable, "-m", "myron.cli", "pair-specialist", "run", "--model", model,
                               "--pairs", str(path), "--arms", arms, "--share", str(share), "--out", str(home), *passed]
                    begin, rest = [], []
                    for fold in folds:
                        search = home / f"fold_{fold}_search.json"
                        _finished(search, settings)
                        for n, seed in enumerate(args.seeds):
                            if _finished(home / f"fold_{fold}_seed_{seed}.json", settings) is not None:
                                continue
                            cells[home]["left"] += 1
                            (rest if n else begin).append({
                                "home": home, "log": home / f"fold_{fold}_seed_{seed}.log", "search": search,
                                "command": [*command, "--folds", fold, "--seeds", seed]})
                    # Without the first seed's job, the first of the others searches.
                    started = {j["search"] for j in begin}
                    for job in list(rest):
                        if job["search"] not in started and not job["search"].exists():
                            started.add(job["search"])
                            rest.remove(job)
                            begin.append(job)
                    jobs += [{**j, "searches": True} for j in begin] + [{**j, "searches": False} for j in rest]
    if args.dry_run:
        return {"jobs": len(jobs), "commands": [j["command"] for j in jobs]}
    cards = _free_cards()
    if not cards:
        raise RuntimeError("no card is free")
    count, waiting, running, failed = len(jobs), jobs, {}, []
    report: dict[str, Any] = {"cells": {}, "refused": {}}
    for home, cell in cells.items():
        if not cell["left"]:
            _finish_cell(args.out, home, cell, report)
    try:
        while waiting or running:
            for card in cards:
                job = next((j for j in waiting if j["searches"] or j["search"].exists()), None)
                if card in running or job is None:
                    continue
                waiting.remove(job)
                job["home"].mkdir(parents=True, exist_ok=True)
                env = {**os.environ, "CUDA_VISIBLE_DEVICES": card}
                with job["log"].open("a", encoding="utf-8") as log:
                    running[card] = job, subprocess.Popen(job["command"], env=env, stdout=log, stderr=subprocess.STDOUT)
            ended = [(card, *x) for card, x in running.items() if x[1].poll() is not None]
            for card, job, process in ended:
                del running[card]
                if process.returncode:
                    failed.append(str(job["log"]))
                    if not job["search"].exists():  # The other seeds would wait for ever.
                        lost = [j for j in waiting if j["search"] == job["search"]]
                        failed += [str(j["log"]) for j in lost]
                        waiting = [j for j in waiting if j["search"] != job["search"]]
                else:
                    cells[job["home"]]["left"] -= 1
                print(json.dumps({"log": str(job["log"]), "exit": process.returncode,
                                  "left": len(waiting) + len(running)}), flush=True)
            for home in dict.fromkeys(job["home"] for _, job, _ in ended):
                if not cells[home]["left"]:
                    _finish_cell(args.out, home, cells[home], report)
            if not ended:
                time.sleep(0.5)
    finally:
        for _, process in running.values():
            process.terminate()
    if failed:
        raise RuntimeError(f"{len(failed)} of {count} jobs failed; the same command runs only those again: {failed}")
    return {"jobs": count, "cards": cards, "cells": report["cells"],
            "refused": {k: sorted(v) for k, v in report["refused"].items()}}


def _finish_cell(out: Path, home: Path, cell: dict[str, Any], report: dict[str, Any]) -> None:
    """Combine the seeds of a cell, add it to grid.json and to the scores of its pairs."""
    for f in sorted(home.glob("fold_*_search.json")):
        if got := json.loads(f.read_text(encoding="utf-8"))["refused"]:
            report["refused"][str(f)] = got
    if cell["scored"]:
        _combine(argparse.Namespace(out=home, draws=1000))
        summary = json.loads((home / "summary.json").read_text(encoding="utf-8"))["ensemble"]
        report["cells"][str(home.relative_to(out))] = {k: v for k, v in summary.items() if k in SCORES}
        path = out / cell["pairs"] / "out_of_fold.jsonl"
        rows = {(str(x["pair"]), x["side"]): x for x in (_jsonl(path) if path.exists() else ())}
        for line in _jsonl(home / "ensemble.jsonl"):
            known = {k: v for k, v in line.items() if k not in (*SCORES, *PARTS, *CHANCES, "seeds")}
            row = rows.setdefault((str(line["pair"]), line["side"]), known)
            row |= {f"{cell['name']}/{k}": line[k] for k in (*SCORES, *CHANCES) if k in line}
        _write(path, "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows.values()))
    _write(out / "grid.json", json.dumps(report, indent=1) + "\n")


def _run(args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np
    import torch
    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    from myron.recipes.pair_specialist import (
        PairConfig,
        PairRun,
        both_texts,
        encode_pairs,
        length_baseline,
        score_texts,
        start_tokens,
        take_share,
    )

    if not 0 < args.share <= 1:
        raise ValueError("--share must be above 0 and at most 1")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    start = start_tokens(tokenizer)
    settings = _settings(args, args.model, args.pairs, args.arms, args.share) | {"start": start}
    config = PairConfig(**settings["config"])
    texts = encode_pairs(_jsonl(args.pairs), tokenizer, start, config.max_text_tokens)
    folds = np.array([str(r["fold"]) for r in texts.records])
    chosen = args.folds or tuple(sorted(set(folds)))
    if unknown := set(chosen) - set(folds) - {FULL}:
        raise ValueError(f"no pair is in folds {sorted(unknown)}")
    args.out.mkdir(parents=True, exist_ok=True)
    model, done = None, []

    for fold in chosen:
        left = [int(s) for s in args.seeds if _finished(args.out / f"fold_{fold}_seed_{s}.json", settings) is None]
        if not left:
            continue
        model = model or _load(args.model, config)
        everything = np.arange(len(folds))
        train, held = everything[folds != fold], everything[folds == fold]
        if not len(train):
            raise ValueError(f"every pair is in fold {fold}; nothing is left to train on")
        train = take_share(texts, train, args.share)
        searched = args.out / f"fold_{fold}_search.json"
        search = _finished(searched, settings)
        if search is None:
            run = PairRun(model, texts, 0)
            search = {"settings": settings, **run.choose(train), "gates": run.gates, "timing": _speeds(run.timing)}
            _write(searched, json.dumps(search, indent=1) + "\n")
        beta = search["picks"].get("dpo", {}).get("beta")
        for seed in left:
            name = f"fold_{fold}_seed_{seed}"
            run = PairRun(model, texts, seed, search["gates"])
            states = run.train(train, search["picks"])
            if len(held):
                picks, known = both_texts(held).reshape(-1), both_texts(train).reshape(-1)
                got = score_texts(model, texts.rows, picks, states, beta)
                got |= {f"p_{arm}": 1 / (1 + np.exp(-(slope * got[arm] + shift)))
                        for arm, (slope, shift) in search["calibration"].items()}
                got["length"] = length_baseline(texts.full_tokens[known], known % 2 == 0, texts.full_tokens[picks])
                lines = [{**texts.records[t // 2], "side": "ab"[t % 2], "seed": seed,
                          "tokens": int(texts.full_tokens[t]), "tokens_read": int(texts.tokens[t]),
                          **{k: float(v[n]) for k, v in got.items()}} for n, t in enumerate(picks.tolist())]
                _write(args.out / f"{name}.scores.jsonl",
                       "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))
            if args.save or fold == FULL:
                kept = args.out / name
                kept.mkdir(exist_ok=True)
                for arm, state in states.items():
                    save_file({f"{i:05d}": t.contiguous() for i, t in enumerate(state)}, kept / f"{arm}.safetensors")
                _write(kept / "pair_specialist.json", json.dumps({**settings, "beta": beta}, indent=1) + "\n")
            record = {
                "settings": settings, "fold": fold, "seed": seed, "train_pairs": len(train), "held_pairs": len(held),
                "picks": search["picks"], "refused": search["refused"], "gates": run.gates,
                "timing": _speeds(run.timing),
                "checkpointed_layers": model.checkpointed,
                "peak_gib": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None,
            }
            _write(args.out / f"{name}.json", json.dumps(record, indent=1) + "\n")
            done.append(name)
            print(json.dumps({"done": name, "timing": record["timing"]}), flush=True)
    return {"done": done}


def _speeds(timing: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    return {arm: {**t, "tokens_per_second": t["tokens"] / t["seconds"]} for arm, t in timing.items()}


def _combine(args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np

    from myron.recipes.pair_specialist import auc

    files = sorted(args.out.glob("fold_*_seed_*.scores.jsonl"))
    if not files:
        raise ValueError(f"{args.out} has no scores")
    settings = [json.loads(Path(str(f).replace(".scores.jsonl", ".json")).read_text(encoding="utf-8"))["settings"]
                for f in files]
    if any(s != settings[0] for s in settings):
        raise ValueError("the runs in this directory have different settings or pairs")
    rows: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    seeds: dict[str, set[int]] = defaultdict(set)
    for f in files:
        for line in _jsonl(f):
            rows[str(line["pair"]), line["side"]].append(line)
            seeds[str(line["fold"])].add(line["seed"])
    if len({frozenset(s) for s in seeds.values()}) != 1:
        raise ValueError(f"the folds do not have the same seeds: { {k: sorted(v) for k, v in seeds.items()} }")
    lines = [line for group in rows.values() for line in group]
    names = [k for k in lines[0] if k != "seed" and all(k in line for line in lines)]
    partial = sorted({k for line in lines for k in line} - set(names) - {"seed"})  # the gate refused these somewhere
    scores = [k for k in SCORES if k in names]
    values = [k for k in names if k in (*SCORES, *PARTS, *CHANCES)]
    merged = []
    for group in rows.values():
        merged.append({**{k: group[0][k] for k in names if k not in values}, "seeds": len(group),
                       **{k: float(np.mean([g[k] for g in group])) for k in values}})
    _write(args.out / "ensemble.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in merged))

    def figures(lines: list[dict[str, Any]], draws: int = 0) -> dict[str, Any]:
        is_a = np.array([x["side"] == "a" for x in lines])
        fold = np.array([str(x["fold"]) for x in lines])
        pair = np.unique([str(x["pair"]) for x in lines], return_inverse=True)[1]
        table = {k: np.array([x[k] for x in lines]) for k in scores}
        out: dict[str, Any] = {"texts": len(lines)}
        for k, v in table.items():
            order = np.lexsort((~is_a, pair))
            a, b = v[order][::2], v[order][1::2]
            by_fold = {f: auc(v[fold == f], is_a[fold == f]) for f in sorted(set(fold))}
            right = float(((a > b) + 0.5 * (a == b)).mean())
            out[k] = {"auc": auc(v, is_a), "auc_by_fold": by_fold, "right_in_pair": right}
            if f"p_{k}" in names:
                p = np.array([x[f"p_{k}"] for x in lines]).clip(1e-7, 1 - 1e-7)
                out[k] |= {"log_loss": float(-np.log(np.where(is_a, p, 1 - p)).mean()),
                           "accuracy": float(((p > 0.5) == is_a).mean())}
        if draws:
            component = np.unique([str(x["component"]) for x in lines], return_inverse=True)[1]
            members = [np.flatnonzero(component == c) for c in range(component.max() + 1)]
            rng, got = np.random.default_rng(0), defaultdict(list)
            for _ in range(draws):
                take = np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
                drawn = {k: auc(v[take], is_a[take]) for k, v in table.items()}
                for k, v in drawn.items():
                    got[k].append(v)
                    if "ce" in drawn and k != "ce":
                        got[f"{k} - ce"].append(v - drawn["ce"])
            out["auc_95"] = {k: np.nanpercentile(v, [2.5, 97.5]).tolist() for k, v in got.items()}
        return out

    single = defaultdict(list)
    for group in rows.values():
        for line in group:
            single[line["seed"]].append(line)
    result = {"settings": settings[0], "left_out": partial, "ensemble": figures(merged, args.draws),
              "by_seed": {str(k): figures(v) for k, v in sorted(single.items())}}
    if all("primary" in x for x in merged) and 0 < sum(bool(x["primary"]) for x in merged) < len(merged):
        result["ensemble_primary"] = figures([x for x in merged if x["primary"]], args.draws)
    _write(args.out / "summary.json", json.dumps(result, indent=1) + "\n")
    return {k: result[k] for k in result if k.startswith("ensemble")}


def _score(args: argparse.Namespace) -> dict[str, Any]:
    import numpy as np
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    from myron.recipes.pair_specialist import PairConfig, encode_texts, score_texts

    kept = json.loads((args.run / "pair_specialist.json").read_text(encoding="utf-8"))
    config = PairConfig(**kept["config"])
    base = args.model or kept["model"]
    records = _jsonl(args.texts)
    rows, full = encode_texts((r["text"] for r in records), AutoTokenizer.from_pretrained(base), kept["start"],
                              config.max_text_tokens)
    model = _load(base, config)
    model.use(model.modes()[-1] if model.full else "fused")
    model.wrapped.model.eval()
    states = {f.stem: list(dict(sorted(load_file(f).items())).values()) for f in args.run.glob("*.safetensors")}
    got = score_texts(model, rows, np.arange(len(records)), states, kept["beta"])
    lines = ({"id": r["id"], "tokens": int(full[n]), "tokens_read": int(rows.target_tokens[n]),
              **{k: float(v[n]) for k, v in got.items()}} for n, r in enumerate(records))
    _write(args.out, "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))
    return {"texts": len(records), "scores": sorted(got)}


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not {"PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"} & os.environ.keys():
        os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    result = {"run": _run, "grid": _grid, "combine": _combine, "score": _score}[args.command](args)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
