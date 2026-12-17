"""Measure sensitivity to splitting a numerical batch. Synthetic tensors only."""

import argparse
import hashlib
import json
from pathlib import Path

import bench_exl3_encoder as bench
import torch
from compare_trellis_k4 import BASELINE_BATCH

from drinkme.trellis_k4 import K4Search


def split(data, first, end):
    args = data.copy()
    for key in ("W1", "W3", "W2", "x_routed", "g_routed"):
        args[key] = data[key][first:end]
    args["seed"] = data["seed"] + first * 3
    return args


def aggregate(hashes):
    return hashlib.sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def portions(rows):
    return [{p: {k: v.detach().cpu() for k, v in pieces.items()} for p, pieces in row.items()} for row in rows]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--pinned", action="store_true")
    args = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    search = K4Search(args.library)
    bench.emit("config", library=bench.digest(args.library), torch=torch.__version__,
               gpu=torch.cuda.get_device_name(), pinned=args.pinned,
               source={p.name: bench.digest(p) for p in (
                   Path(__file__), Path(bench.__file__), Path(bench.batch.__file__), Path(bench.encoder.__file__),
                   Path(bench.q.__file__), Path(bench.batch.wavefront.__code__.co_filename),
                   Path(K4Search.__call__.__code__.co_filename))})
    for h, n in [(256, 128)] + ([(4608, 2304)] if args.full else []):
        data = bench.fixture(4, h, n, 1216)
        if h == 256:
            data["activation"] = "silu"
        original = None
        for batch in (4, 2, 1, 4):
            actual = []
            for first in range(0, 4, batch):
                job = split(data, first, first + batch)
                rows = bench.encoder.encode_swiglu_expert_batch_sauce(**job, k4_search=search)
                actual.extend(portions(rows))
                del rows
            signature = bench.stored(actual)
            if original is None:
                original = actual
                if args.pinned and h == 4608 and aggregate(signature) != BASELINE_BATCH:
                    raise ValueError("initial batch differs from the pinned control")
            delta = {}
            for i, (ref, got) in enumerate(zip(original, actual, strict=True)):
                for name in ref:
                    for key, a in ref[name].items():
                        b = got[name][key]
                        if a.shape != b.shape or a.dtype != b.dtype:
                            raise ValueError("layout changed")
                        if not torch.equal(a, b):
                            delta[f"{i}.{name}.{key}"] = int((a != b).sum())
            bench.emit("geometry", hidden=h, intermediate=n, batch=batch, seed=data["seed"],
                       routed=[len(x) for x in data["x_routed"]], signature=signature,
                       aggregate=aggregate(signature), changed_elements=delta)
            if batch == 4 and delta:
                raise ValueError("same-geometry control drift")
    bench.emit("complete")


if __name__ == "__main__":
    main()
