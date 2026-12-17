"""Audit the Qwen4 oQ4e suffix, cache, continuation and full-vocabulary controls on CPU."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np

from check_w8_states import unique
from report_qwen4_decode import RECORDED, ROOT
from report_w8 import COLUMNS, RESAMPLES, SEED, digest, require, sha
from report_w8_refit import PINS, mean_intervals


ARCHIVE = "c54e0491a3618aa094f921acc600e8150c00e9ae86abd1631d181bc6f2b0c331"
ORIGINAL_MODULE = "5ab1ddd0c7ec6d821aa961753429db2aefb57ba266dbeebab4f8fb7a973da9d4"
SOURCE = "7e149bc7621821554ab3e81fa5f916fe21c39fe6cd25349a7c3573e9e2ac62e9"
ARMS = ("serial", "batched", "ordinary")
CENSUS = {
    "QuantizedEmbedding:4:32": 16, "QuantizedEmbedding:8:64": 1,
    "QuantizedLinear:6:64": 1, "QuantizedLinear:8:128": 120,
    "QuantizedLinear:8:64": 404, "QuantizedSwitchLinear:4:64": 120,
}


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique)


def timing(screen, first):
    controls = {}
    for arm in ARMS:
        state = json.dumps(first[arm]["cache"], separators=(",", ":")).encode()
        controls[arm] = dict(logits=first[arm]["logits"], cache=sha256(state).hexdigest())
    require(screen["controls"] == controls, "timed output differs from window zero")
    order = [(r, arm) for r in range(-1, 5) for arm in (reversed(ARMS) if r % 2 else ARMS)]
    events = screen["timings"]
    require(len(events) == len(order), "missing measurement")
    times = {arm: [] for arm in ARMS}
    for (rep, arm, ns, record), slot in zip(events, order, strict=True):
        require((rep, arm) == slot and type(ns) is int and ns > 0 and record == controls[arm],
                "invalid order, timer or repeat output")
        if rep >= 0:
            times[arm].append(ns)
    ratios = [s / b for s, b in zip(times["serial"], times["batched"], strict=True)]
    return dict(median_ms={k: median(v) / 1e6 for k, v in times.items()},
                serial_over_batched=median(times["serial"]) / median(times["batched"]),
                paired_range=[min(ratios), max(ratios)], batched_wins=sum(r > 1 for r in ratios))


def validate(run, source, dense, *, archived=True):
    pins = dense["identity"]
    scripts = [ROOT / "tools/quant" / name for name in
               ("check_packed_suffix.py", "check_qwen4_decode.py", "inspect_w8_readout.py")]
    program = {p.name: sha(p) for p in [*scripts, ROOT / "myron/quant/mlx_decode.py"]}
    if archived:
        program["mlx_decode.py"] = ORIGINAL_MODULE
    program["utils.py"] = PINS["utils"]
    require(run["identity"] == dict(model=source["repository"], revision=source["revision"],
            source_sha256=SOURCE, dense_sha256=RECORDED, mlx=pins["mlx"], device=pins["device"],
            text_bytes=33811775840, inputs=pins["inputs"], census=CENSUS, program=program,
            prefix=192, suffix=64, vocab=248320, arms=list(ARMS), columns=COLUMNS),
            "different checkpoint, evaluation program or inputs")
    require(type(run["peak_bytes"]) is int and run["peak_bytes"] >= 33811775840, "missing memory census")
    rows = run["windows"]
    require(len(rows) == 16, "partial panel")
    seen = {k: set() for k in ARMS}
    cache_diffs = []
    for i, (row, ref) in enumerate(zip(rows, dense["windows"], strict=True)):
        require(row["index"] == i and row["dense"] == ref["serial_sha256"] == ref["batched_sha256"],
                "different dense reference")
        require(row["serial"] == row["batched"] and set(row["against_dense"]) == set(ARMS)
                and row["against_dense"]["serial"] == row["against_dense"]["batched"], "serial mismatch")
        for arm in ARMS:
            result = row[arm]
            cache = result["cache"]
            require(set(result) == {"logits", "cache", "continuation"} and digest(result["logits"])
                    and digest(result["continuation"]) and result["logits"] not in seen[arm]
                    and result["continuation"] != result["logits"], "missing or repeated output")
            seen[arm].add(result["logits"])
            require(len(cache) == 40 and all(len(bank) == (4 if l == 1 or l % 4 == 3 else 2)
                    and all(map(digest, bank)) for l, bank in enumerate(cache)), "cache coverage")
        cache_diffs.append(sum(a != b for s, o in zip(row["serial"]["cache"], row["ordinary"]["cache"], strict=True)
                               for a, b in zip(s, o, strict=True)))
    scores = {k: np.asarray([r["against_dense"][k] for r in rows]) for k in ("serial", "ordinary")}
    scores["ordinary_from_serial"] = np.asarray([r["ordinary_from_serial"] for r in rows])
    for z in scores.values():
        require(z.shape == (16, 64, 3) and z.dtype.kind in "iuf" and np.isfinite(z).all()
                and (z >= 0).all() and np.isin(z[..., 1], [0, 1]).all(), "invalid token score")
    serial, ordinary, drift = (scores[k] for k in ("serial", "ordinary", "ordinary_from_serial"))
    require(np.array_equal(ordinary[..., 2], drift[..., 2])
            and not np.any(serial[..., 1] + ordinary[..., 1] + drift[..., 1] == 2),
            "inconsistent argmax or label likelihood")
    for i, row in enumerate(rows):
        if row["serial"]["logits"] == row["ordinary"]["logits"]:
            require(np.array_equal(serial[i], ordinary[i]) and (drift[i, :, 0] == 0).all()
                    and (drift[i, :, 1] == 1).all(), "identical outputs but different scores")
    summary = {k: dict(agreement=int(s[..., 1].sum()), **mean_intervals(s.mean(axis=1), COLUMNS))
               for k, s in scores.items()}
    dense_nll = np.asarray([r["nll"] for r in dense["windows"]])
    return dict(first_window=timing(run["screen"], rows[0]), positions=1024, logits=1024 * 248320,
                cache_arrays=16 * 102, next_token_logits=16 * 248320, peak_bytes=run["peak_bytes"],
                ordinary_changed_cache_arrays=cache_diffs,
                ordinary_changed_continuations=sum(r["ordinary"]["continuation"] != r["serial"]["continuation"]
                                                   for r in rows),
                scores=summary, paired_windows=dict(draws=RESAMPLES, seed=SEED),
                serial_minus_dense_nll=mean_intervals((serial[..., 2] - dense_nll).mean(axis=1)[:, None], ["nll"]),
                ordinary_minus_serial_against_dense=mean_intervals((ordinary - serial).mean(axis=1), COLUMNS))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    p.add_argument("--run", type=Path, help="verify fresh results, progress and timing journals")
    args = p.parse_args()
    packed = args.run / "results.json" if args.run else args.results / "qwen4-oq4e-decode.json"
    source, dense = (args.results / f"qwen4-{key}.json" for key in ("oq4e-source", "bf16-decode"))
    archived = sha(packed) == ARCHIVE
    require(sha(source) == SOURCE and sha(dense) == RECORDED and (args.run or archived),
            "changed archived inputs")
    run = read(packed)
    if args.run:
        require(read(args.run / "progress.json") == {k: run[k] for k in ("identity", "screen", "windows")}
                and read(args.run / "timing.json") == run["screen"], "inconsistent run journals")
    report = validate(run, read(source), read(dense), archived=archived)
    print(json.dumps(dict(receipt_sha256=sha(packed), **report), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
