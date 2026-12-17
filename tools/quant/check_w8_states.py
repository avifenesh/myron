"""Hash the final BF16 residuals for the Qwen4 stream and route experiments.

No MLX installation needed. Stream bytes in offset order and check the full
file, tensor geometry, and layer history before reporting individual digests.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def unique(items):
    data = dict(items)
    require(len(data) == len(items), "duplicate JSON key")
    return data


def history(run):
    body = {k: run[k] for k in ("identity", "layers")}
    return sha256(json.dumps(body, sort_keys=True, allow_nan=False).encode()).hexdigest()


def inspect(receipt, folder):
    raw = receipt.read_bytes()
    run = json.loads(raw, object_pairs_hook=unique)
    require([r["index"] for r in run["layers"]] == list(range(40)) and run["text_tensors"] == 1102,
            "incomplete text stack")
    progress = json.loads((folder / "progress.json").read_bytes(), object_pairs_hook=unique)
    require(progress == {k: run[k] for k in ("identity", "layers", "state_sha256")}, "stale progress")
    ident = run["identity"]
    windows = len(ident["inputs"]["offsets"])
    cached = ident["cached_windows"]
    require(type(cached) is int and 0 <= cached <= windows and windows > 0, "bad window count")
    shapes = {f"{name}.{mode}": count for name in ident["arms"]
              for mode, count in (("prefill", windows), ("decode", cached)) if count}
    if ident.get("calibration"):
        shapes["calibration"] = len(ident["calibration"]["offsets"])
    path = folder / "state-40.safetensors"
    full = sha256()
    tensors = {}
    with path.open("rb") as f:
        prefix = f.read(8)
        n = int.from_bytes(prefix, "little")
        require(len(prefix) == 8 and 0 < n <= 2**20, "invalid state header")
        header = f.read(n)
        require(len(header) == n, "short header")
        full.update(prefix + header)
        entries = json.loads(header, object_pairs_hook=unique)
        require(entries.pop("__metadata__")["history_sha256"] == history(run)
                and entries.keys() == shapes.keys(), "wrong state history or tensor names")
        offset = 0
        for name, item in sorted(entries.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            end = offset + shapes[name] * 256 * 8192 * 2
            require(item == dict(dtype="BF16", shape=[shapes[name], 256, 8192],
                                 data_offsets=[offset, end]), f"wrong BF16 layout: {name}")
            h = sha256()
            while offset < end:
                data = f.read(min(end - offset, 2**20))
                require(data, f"truncated tensor: {name}")
                offset += len(data)
                h.update(data)
                full.update(data)
            tensors[name] = h.hexdigest()
        require(not f.read(1) and full.hexdigest() == run["state_sha256"], "changed final state")
    return dict(receipt_sha256=sha256(raw).hexdigest(), history_sha256=history(run),
                state_sha256=full.hexdigest(), residual_sha256=tensors)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "stream_dir", "routes_dir"):
        p.add_argument(name, type=Path)
    p.add_argument("--refit-dir", type=Path)
    args = p.parse_args()
    data = {name: inspect(args.results / f"qwen4-w8-{name}.json", folder)
            for name, folder in (("stream", args.stream_dir), ("routes", args.routes_dir))}
    if args.refit_dir:
        data["refit"] = inspect(args.results / "qwen4-w8-refit.json", args.refit_dir)
    print(json.dumps(data, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
