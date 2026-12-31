"""`myron pair-specialist`: train small specialists for one pair of authors fold by fold, combine seeds, score texts."""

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
FULL = "full"


def _floats(text: str) -> tuple[float, ...]:
    return tuple(float(x) for x in text.split(",") if x.strip())


def _words(text: str) -> tuple[str, ...]:
    return tuple(x.strip() for x in text.split(",") if x.strip())


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="myron pair-specialist", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("run", help="Search, train and score the arms on every fold")
    r.add_argument("--model", required=True)
    r.add_argument("--pairs", type=Path, required=True,
                   help="JSONL of {pair, fold, component, a, b}; other fields come back in the scores")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--folds", type=_words, default=(),
                   help=f"held-out folds, default all of them; '{FULL}' trains on every pair and keeps the weights")
    r.add_argument("--seeds", type=_words, default=("0",), help="more than one: a process per card, one seed each")
    r.add_argument("--arms", type=_words, default=("ce", "dpo", "classifier"))
    r.add_argument("--train", choices=("lora", "full"), default="lora", help="adapters or every weight")
    r.add_argument("--rank", type=int, default=64)
    r.add_argument("--max-text-tokens", type=int, default=1024)
    r.add_argument("--max-tokens", type=int, default=8192, help="capacity of a pack; a pack is a step")
    r.add_argument("--margin", choices=("mean", "sum"), default="mean")
    r.add_argument("--anchor", type=float, default=1.0, help="weight of the loss on each text alone")
    r.add_argument("--epochs", type=int, default=6, help="the most; the search picks how many")
    r.add_argument("--lrs", type=_floats, default=(), help="where the search starts; default: 6 rates, 50-fold")
    r.add_argument("--betas", type=_floats, default=())
    r.add_argument("--save", action="store_true", help="keep the weights of every fold")

    c = sub.add_parser("combine", help="Average the seeds and compare the arms")
    c.add_argument("--out", type=Path, required=True, help="the directory of the runs")
    c.add_argument("--draws", type=int, default=1000, help="bootstrap draws over components")

    s = sub.add_parser("score", help="Score single texts with kept weights")
    s.add_argument("--run", type=Path, required=True, help="a directory of weights that 'run' kept")
    s.add_argument("--texts", type=Path, required=True, help="JSONL of {id, text}")
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--model", help="default: the base model of the run")
    return p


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
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    wrapped = wrap_hf_causal_lm(
        model, lora_r=config.rank if config.train == "lora" else 0, lora_alpha=float(config.rank), dtype=dtype,
        device=device, attn_implementation="sdpa", load_tokenizer=False,
    )
    return PairModel(wrapped, config)


def _spawn(args: argparse.Namespace, argv: Sequence[str]) -> dict[str, Any]:
    """One process per card, each with the next seed as soon as a card is free."""
    import time

    import torch

    given = os.environ.get("CUDA_VISIBLE_DEVICES")
    cards = given.split(",") if given else [str(i) for i in range(torch.cuda.device_count())]
    if not cards:
        raise RuntimeError("several seeds need at least one card")
    args.out.mkdir(parents=True, exist_ok=True)
    waiting, running, failed = list(args.seeds), {}, []
    try:
        while waiting or running:
            for card in cards:
                if card not in running and waiting:
                    seed = waiting.pop(0)
                    log = (args.out / f"seed_{seed}.log").open("w", encoding="utf-8")
                    command = [sys.executable, "-m", "myron.cli", "pair-specialist", *argv, "--seeds", seed]
                    process = subprocess.Popen(command, env={**os.environ, "CUDA_VISIBLE_DEVICES": card},
                                               stdout=log, stderr=subprocess.STDOUT)
                    running[card] = seed, process, log
            for card, (seed, process, log) in list(running.items()):
                if process.poll() is not None:
                    log.close()
                    del running[card]
                    if process.returncode:
                        failed.append(seed)
            time.sleep(0.5)
    finally:
        for _, process, _ in running.values():
            process.terminate()
    if failed:
        raise RuntimeError(f"seeds {failed} failed, see seed_N.log in {args.out}")
    return {"seeds": list(args.seeds), "cards": cards}


def _run(args: argparse.Namespace, argv: Sequence[str]) -> dict[str, Any]:
    if len(args.seeds) > 1:
        return _spawn(args, argv)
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
        start_token,
    )

    names = ("arms", "train", "rank", "max_text_tokens", "max_tokens", "margin", "anchor", "epochs", "lrs", "betas")
    config = PairConfig(**{k: getattr(args, k) for k in names})
    seed = int(args.seeds[0])
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    start = start_token(tokenizer)
    texts = encode_pairs(_jsonl(args.pairs), tokenizer, start, config.max_text_tokens)
    folds = np.array([str(r["fold"]) for r in texts.records])
    chosen = args.folds or tuple(sorted(set(folds)))
    if unknown := set(chosen) - set(folds) - {FULL}:
        raise ValueError(f"no pair is in folds {sorted(unknown)}")
    settings = {"model": str(args.model), "start": start, "config": json.loads(json.dumps(asdict(config))),
                "pairs_sha256": hashlib.sha256(args.pairs.read_bytes()).hexdigest()}
    args.out.mkdir(parents=True, exist_ok=True)
    model, done = None, []
    for fold in chosen:
        name = f"fold_{fold}_seed_{seed}"
        report = args.out / f"{name}.json"
        if report.exists():
            if json.loads(report.read_text(encoding="utf-8"))["settings"] != settings:
                raise ValueError(f"{report} is from other settings or pairs; use another --out")
            continue
        if model is None:
            model = _load(args.model, config)
        everything = np.arange(len(folds))
        train, held = everything[folds != fold], everything[folds == fold]
        if not len(train):
            raise ValueError(f"every pair is in fold {fold}; nothing is left to train on")
        run = PairRun(model, texts, seed)
        search = run.choose(train)
        states = run.train(train, search["picks"])
        beta = search["picks"].get("dpo", {}).get("beta")
        if len(held):
            picks = both_texts(held).reshape(-1)
            known = both_texts(train).reshape(-1)
            got = score_texts(model, texts.rows, picks, states, beta)
            got["length"] = length_baseline(texts.full_tokens[known], known % 2 == 0, texts.full_tokens[picks])
            lines = [{**texts.records[t // 2], "side": "ab"[t % 2], "seed": seed, "tokens": int(texts.full_tokens[t]),
                      "tokens_read": int(texts.tokens[t]), **{k: float(v[n]) for k, v in got.items()}}
                     for n, t in enumerate(picks.tolist())]
            _write(args.out / f"{name}.scores.jsonl", "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in lines))
        if args.save or fold == FULL:
            kept = args.out / name
            kept.mkdir(exist_ok=True)
            for arm, state in states.items():
                save_file({f"{i:05d}": t.contiguous() for i, t in enumerate(state)}, kept / f"{arm}.safetensors")
            _write(kept / "pair_specialist.json", json.dumps({**settings, "beta": beta}, indent=1) + "\n")
        timing = {arm: {**t, "tokens_per_second": t["tokens"] / t["seconds"]} for arm, t in run.timing.items()}
        record = {
            "settings": settings, "fold": fold, "seed": seed, "train_pairs": len(train), "held_pairs": len(held),
            "search": search, "gates": run.gates, "timing": timing, "checkpointed_layers": model.checkpointed,
            "peak_gib": torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None,
        }
        _write(report, json.dumps(record, indent=1) + "\n")
        done.append(name)
        print(json.dumps({"fold": fold, "seed": seed, "picks": search["picks"], "timing": timing}), flush=True)
    return {"done": done}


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
    scores = [k for k in SCORES if k in next(iter(rows.values()))[0]]
    names = [k for k in next(iter(rows.values()))[0] if k not in ("seed",)]
    values = [k for k in names if k in (*SCORES, "ce_a", "ce_b", "residual_a", "residual_b")]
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
    result = {"settings": settings[0], "ensemble": figures(merged, args.draws),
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
    argv = list(sys.argv[1:] if argv is None else argv)
    args = _parser().parse_args(argv)
    if not {"PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"} & os.environ.keys():
        os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    result = _run(args, argv) if args.command == "run" else {"combine": _combine, "score": _score}[args.command](args)
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
