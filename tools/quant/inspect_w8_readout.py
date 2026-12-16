"""Cross saved Qwen4 residual streams with wide or one-row mixer and head evaluation."""

import argparse
import json
from pathlib import Path
import subprocess

import mlx.core as mx
import numpy as np

import bench_qwen4_stream as runner
from bench_qwen4_stream import TEXT, Tokenizer, check, identity, loaded, q4, save_json, score, sha, windows
from check_w8_states import inspect, unique


def projections(root, run):
    """Verify just the shards used by the final mixer and output projection."""
    pins = run["identity"]
    for key, h in runner.LOCK.items():
        check(sha(root / key) == h == pins["lock"][key], key)
    config = json.loads((root / "config.json").read_bytes(), object_pairs_hook=unique)
    index = json.loads((root / "model.safetensors.index.json").read_bytes(), object_pairs_hook=unique)["weight_map"]
    files = {line[66:]: line[:64] for line in (root / "source.sha256").read_text().splitlines()}
    keys = {k for k in index if k.startswith((TEXT + "hyper_connection_mixer.", "lm_head."))}
    check(len(keys) == 4 and "lm_head.weight" in keys, "incomplete mixer and head")
    used = {index[k] for k in keys}
    check(used == {f"model-{n:05}-of-00033.safetensors" for n in (32, 33)}, "different head shards")
    signature, raw = {}, {}
    for name in sorted(used):
        path = root / name
        signature[path] = identity(path)
        check(sha(path) == files[name], name)
        bank = mx.load(str(path))
        raw.update({k: bank[k] for k in keys if index[k] == name})
        del bank
    model = q4.Model(q4.ModelArgs.from_dict(config))
    model.eval()
    params = model.sanitize(raw)
    mixer = loaded(model.model.hyper_connection_mixer, params, "model.hyper_connection_mixer.")
    head = loaded(model.lm_head, params, "lm_head.")
    check(head.weight.shape == (248320, 2048) and head.weight.dtype == mx.bfloat16, "wrong output projection")
    return mixer, head, signature


def project(mixer, head, hidden, shape):
    # Preserve both exact readout shapes in the parent, including the original 256-wide prefill.
    if shape == "wide":
        logits = head(mixer(hidden))[0]
    else:
        logits = mx.concatenate([head(mixer(hidden[:, j:j + 1]))[0] for j in range(192, 256)], axis=0)
    check(logits.shape == (256 if shape == "wide" else 64, 248320), "logit shape")
    mx.eval(logits)
    return logits


def evaluate(run, states, mixer, head, seqs, index):
    rows = {}
    for mode in ("prefill", "decode"):
        for shape in ("wide", "single"):
            key = f"{mode}.{shape}"
            rows[key] = {}
            for arm in run["identity"]["arms"]:
                h = states[f"{arm}.{mode}"][index:index + 1]
                output = project(mixer, head, h, shape)
                if arm == "bf16":
                    reference = output
                labels = mx.array(seqs[index, -len(output):])
                values = score(reference, output, labels)
                check(np.isfinite(values).all() and (values >= 0).all(), "invalid score")
                if key == "prefill.wide":
                    check(values.mean(axis=0).tolist() == run["results"]["prefill"][arm]["windows"][index]
                          and values[-64:].mean(axis=0).tolist() == run["results"]["tail"][arm][index],
                          f"prefill mismatch at {index} {arm}")
                if key == "decode.single":
                    check(values.mean(axis=0).tolist() == run["results"]["decode"][arm]["windows"][index],
                          f"cached mismatch at {index} {arm}")
                rows[key][arm] = values[-64:].tolist()
                del output
            del reference
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "tokenizer", "data", "stack", "receipt", "out"):
        p.add_argument(arg, type=Path)
    p.add_argument("--yield-to-waiters", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    tmp = args.out.with_suffix(".partial")
    check(not args.out.exists() and args.resume == tmp.exists(), "use fresh output or resume the partial")
    run = json.loads(args.receipt.read_bytes(), object_pairs_hook=unique)
    pins = run["identity"]
    check(pins["arms"] == ["bf16", "stock64", "grid64", "moment64", "oqfit64", "refit64"]
          and pins["cached_windows"] == 16 and pins["revision"] == runner.REV
          and mx.device_info()["device_name"] == pins["device"] and mx.__version__ == pins["mlx"], "parent arithmetic")
    for path in (Path(runner.__file__), Path(q4.__file__), Path(__file__).with_name("capture_qwen4_mlx.py")):
        check(sha(path) == pins["source"][path.name], f"source mismatch: {path}")
    check(sha(args.tokenizer) == runner.TOKENIZER_SHA == pins["tokenizer"], "tokenizer")
    seqs, meta = windows(args.data, "test", Tokenizer.from_file(str(args.tokenizer)), 16, 257)
    check(meta == pins["inputs"], "different evaluation contexts")
    mx.set_cache_limit(1024**3)
    state = args.stack / "state-40.safetensors"
    before = identity(state)
    audit = inspect(args.receipt, args.stack)
    states = mx.load(str(state))
    mx.eval(states)
    mixer, head, signatures = projections(args.root, run)
    signatures[state] = before
    bound = dict(audit=audit, inputs=meta, code_sha256=sha(Path(__file__)), columns=pins["columns"])
    records = []
    if args.resume:
        previous = json.loads(tmp.read_bytes(), object_pairs_hook=unique)
        records = previous.pop("windows")
        check(previous == bound and 0 < len(records) < 16, "readout resume mismatch")
    for i in range(len(records), 16):
        rows = evaluate(run, states, mixer, head, seqs, i)
        check(all(identity(path) == sig for path, sig in signatures.items()), "changed state or head")
        records.append(rows)
        save_json(tmp, dict(**bound, windows=records))
        print("window", i, "cached refit KL", [np.mean(np.asarray(row["refit64"])[:, 0]) for row in rows.values()],
              flush=True)
        if i < 15 and args.yield_to_waiters and subprocess.run(["gpulock", "waiting"]).returncode == 0:
            raise SystemExit(75)
    tmp.rename(args.out)


if __name__ == "__main__":
    main()
