"""Profile resident K4 batches on one stream. Time uninstrumented controls separately."""

import argparse
import hashlib
import json
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import bench_exl3_encoder as bench
import torch
from compare_trellis_k4 import BASELINE_BATCH

from drinkme.gpu_lease import check_gpu_thermals
from drinkme.trellis_k4 import K4Search


@contextmanager
def profile(records):
    stack = []
    with ExitStack() as patches:
        def wrap(module, name, *, dim=False, search=False):
            fn = getattr(module, name)

            @wraps(fn)
            def timed(*args, **kwargs):
                row = dict(label="quantize_tiles" if search else name,
                           parent=stack[-1] if stack else None)
                if dim:
                    row["dim"] = args[0].size(-1)
                if search:
                    row["tiles"] = len(args[1])
                stack.append(len(records))
                records.append(row)
                row["start"] = bench.event()
                try:
                    return fn(*args, **kwargs)
                finally:
                    row["end"] = bench.event()
                    stack.pop()

            patches.enter_context(patch.object(module, name, timed))

        for name in ("_regularize", "_factor", "wavefront", "refit_two_sided", "refit_cross_w2"):
            wrap(bench.batch, name, dim=name == "_factor")
        for name in ("scales", "ldlq"):
            wrap(K4Search, name)
        wrap(K4Search, "__call__", search=True)
        wrap(bench.q, "pack_trellis")
        wrap(bench.encoder, "_refit_solve", dim=True)
        wrap(torch.linalg, "cholesky", dim=True)
        wrap(torch.linalg, "inv", dim=True)
        wrap(torch, "cholesky_solve")
        yield


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("--pinned", action="store_true", help="require the original SM120 B4 digest")
    args = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    search = K4Search(args.library)
    impl = Path(K4Search.__call__.__code__.co_filename)
    files = (Path(__file__), Path(bench.__file__), Path(bench.encoder.__file__), Path(bench.batch.__file__),
             Path(bench.batch.wavefront.__code__.co_filename), Path(bench.q.__file__), impl, impl.with_suffix(".cu"))
    bench.emit("config", gpu=torch.cuda.get_device_name(), torch=torch.__version__, triton=bench.triton.__version__,
               library=bench.digest(args.library), upstream=bench.digest(bench.q.ext.__file__), pinned=args.pinned,
               source={path.name: bench.digest(path) for path in files})
    data = bench.fixture(4, 4608, 2304, 1216)

    def encode():
        return bench.encoder.encode_swiglu_expert_batch_sauce(**data, k4_search=search)

    reference = None
    for rep in range(-1, 5):
        check_gpu_thermals(max_temp_c=89)
        records = []
        calls, rows = search.calls, search.rows
        if rep in (0, 2, 4):
            with profile(records):
                result, times = bench.measure(encode)
        else:
            result, times = bench.measure(encode)
        signature = bench.stored(result)
        del result
        digest = hashlib.sha256(json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if reference is None:
            reference = digest
        if digest != reference or (args.pinned and digest != BASELINE_BATCH):
            raise ValueError(f"changed packed projection: {digest}")
        if (search.calls - calls, search.rows - rows) != (579, 594864):
            raise ValueError("wrong K4 dispatch")
        if records:
            spans = bench.summarize(records, times["cuda_ms"])
            if spans["tiles"] != {"quantize_tiles:scales": 97200, "quantize_tiles:wavefront": 331776,
                                  "quantize_tiles:ldlq": 165888}:
                raise ValueError("missing measured tiles")
            bench.emit("profile", rep=rep, aggregate=digest, **times, **spans)
        else:
            bench.emit("control", rep=rep, aggregate=digest, **times)
    bench.emit("complete")


if __name__ == "__main__":
    main()
