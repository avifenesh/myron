"""Score both saved Qwen4 trajectories against both dense references at a fixed readout."""

import argparse
import json
from pathlib import Path
import subprocess

import mlx.core as mx
import numpy as np

import bench_qwen4_stream as stream
import inspect_w8_readout as prior
from bench_qwen4_stream import Tokenizer, check, identity, q4, save_json, score, sha, windows
from check_w8_states import inspect, unique


PHASES = ("prefill", "decode")
ARMS = ("bf16", "stock64", "grid64", "moment64", "oqfit64", "refit64")


def evaluate(mixer, head, states, seqs, index, control):
    """Always project one row. Keep complete cell scores and within-arm execution changes."""
    labels = mx.array(seqs[index, -64:])

    def project(arm, phase):
        h = states[f"{arm}.{phase}"][index:index + 1]
        return prior.project(mixer, head, h, "single")

    def compare(p, q):
        values = score(p, q, labels)
        check(values.shape == (64, 3) and np.isfinite(values).all() and (values >= 0).all(), "score")
        return values.tolist()

    refs = {phase: project("bf16", phase) for phase in PHASES}
    matched, shifts = {}, {}
    for arm in ARMS:
        logits = refs if arm == "bf16" else {phase: project(arm, phase) for phase in PHASES}
        pairs = {}
        for ref in PHASES:
            for candidate in PHASES:
                values = compare(refs[ref], logits[candidate])
                if ref == candidate:
                    check(values == control[ref + ".single"][arm], f"changed {ref} score {arm} {index}")
                else:
                    pairs[f"{ref}.{candidate}"] = values
        matched[arm] = pairs
        if arm != "bf16":
            shifts[arm] = {f"{p}.{q}": compare(logits[p], logits[q]) for p, q in (PHASES, PHASES[::-1])}
        del logits
    return {"cross": matched, "within": shifts}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "tokenizer", "data", "stack", "results", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--yield-to-waiters", action="store_true")
    args = p.parse_args()
    temp = args.out.with_suffix(".partial")
    check(not args.out.exists() and temp.exists() == args.resume, "use a fresh path or resume a partial")
    receipt = args.results / "qwen4-w8-refit.json"
    control = args.results / "qwen4-w8-readout.json"
    run = json.loads(receipt.read_bytes(), object_pairs_hook=unique)
    saved = json.loads(control.read_bytes(), object_pairs_hook=unique)
    ident = run["identity"]
    check(ident["arms"] == list(ARMS) and ident["cached_windows"] == 16 and ident["revision"] == stream.REV
          and ident["columns"] == saved["columns"] == ["kl", "top1", "nll"]
          and ident["device"] == mx.device_info()["device_name"] and ident["mlx"] == mx.__version__,
          "parent identity")
    for path in (Path(stream.__file__), Path(q4.__file__), Path(__file__).with_name("capture_qwen4_mlx.py")):
        check(sha(path) == ident["source"][path.name], "parent dependency")
    check(sha(Path(prior.__file__)) == saved["code_sha256"], "different readout")
    check(sha(args.tokenizer) == stream.TOKENIZER_SHA == ident["tokenizer"], "tokenizer")
    seqs, meta = windows(args.data, "test", Tokenizer.from_file(str(args.tokenizer)), 16, 257)
    check(meta == saved["inputs"] == ident["inputs"] and len(saved["windows"]) == 16, "different rows")
    state = args.stack / "state-40.safetensors"
    signatures = {f: identity(f) for f in (receipt, control, state)}
    audit = inspect(receipt, args.stack)
    check(audit == saved["audit"], "residual provenance")
    mx.set_memory_limit(12 * 2**30)
    mx.set_cache_limit(2**30)
    states = mx.load(str(state))
    mx.eval(states)
    mixer, head, sources = prior.projections(args.root, run)
    signatures.update(sources)
    bound = dict(code_sha256=sha(Path(__file__)), readout_sha256=sha(control), audit=audit,
                 inputs=meta, columns=ident["columns"], readout="single", phases=list(PHASES), arms=list(ARMS))
    rows = []
    if args.resume:
        part = json.loads(temp.read_bytes(), object_pairs_hook=unique)
        rows = part.pop("windows")
        check(part == bound and 0 < len(rows) < 16, "partial provenance or length")
    for index in range(len(rows), 16):
        row = evaluate(mixer, head, states, seqs, index, saved["windows"][index])
        check(all(identity(f) == sig for f, sig in signatures.items()), "changed inputs")
        rows.append(row)
        save_json(temp, {**bound, "windows": rows})
        print("matched single-row cells", index + 1, "of 16", flush=True)
        if index < 15 and args.yield_to_waiters and subprocess.run(["gpulock", "waiting"]).returncode == 0:
            raise SystemExit(75)
    temp.rename(args.out)


if __name__ == "__main__":
    main()
