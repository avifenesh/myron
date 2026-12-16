"""Identify batch-dependent inputs before the first two-sided EXL3 wavefront."""

import argparse
from pathlib import Path
from unittest.mock import patch

import bench_exl3_encoder as bench
import torch
from probe_expert_geometry import split

from drinkme.trellis_k4 import K4Search


class Captured(Exception):
    pass


def capture(job, search, local):
    """Run the original preparation, then stop at the first wavefront entrance."""
    batch = bench.batch
    values = {}
    count = len(job["W1"])

    def record(name, x):
        for projection, i in (("w1", local), ("w3", count + local)):
            values[f"{projection}.{name}"] = x[i].clone()

    def project(w, hin, hout, seeds, args, k4_search):
        expected = job["seed"] + 3 * local
        if (seeds[local], seeds[count + local]) != (expected, expected + 1):
            raise ValueError("projection seeds changed")
        record("weights", w)
        record("input_moment", hin)
        record("output_moment", hout)
        record("output_diagonal", batch._diag(hout))
        record("weight_column_ms", w.square().mean(1))
        had = batch._had

        def tapped(x, left):
            tag = "left" if left else "right"
            record("before_" + tag, x)
            result = had(x, left)
            record("after_" + tag, result)
            return result

        def scales(samples, cfg):
            record("scale_tiles", samples)
            grid = K4Search.scales(k4_search, samples, cfg)
            record("scale", w.new_tensor(grid).view(-1, 1))
            return grid

        with patch.object(batch, "_had", tapped), patch.object(k4_search, "scales", scales):
            r, su, sv = batch._regularize(w, hout, seeds, args, k4_search)
        record("input_signs", su.sign())
        record("output_signs", sv.sign())
        record("input_scale", su)
        record("output_scale", sv)
        record("wavefront_input", r)
        record("left_factor", batch._factor(hin, su))
        record("right_factor", batch._factor(hout, sv, args["sigma_reg"]))
        raise Captured

    try:
        with patch.object(batch, "_project", project):
            bench.encoder.encode_swiglu_expert_batch_sauce(**job, k4_search=search)
    except Captured:
        return values
    raise ValueError("missing projection")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    args = p.parse_args()
    torch.set_float32_matmul_precision("highest")
    search = K4Search(args.library)
    data = bench.fixture(4, 4608, 2304, 1216)
    bench.emit("config", torch=torch.__version__, gpu=torch.cuda.get_device_name(), library=bench.digest(args.library),
               sources={p.name: bench.digest(p) for p in (
                   Path(__file__), Path(split.__code__.co_filename), Path(bench.__file__),
                   Path(bench.batch.__file__), Path(bench.encoder.__file__), Path(bench.q.__file__),
                   Path(K4Search.__call__.__code__.co_filename))})
    for expert in (0, 3):
        baseline = capture(data, search, expert)
        bench.emit("reference", expert=expert, sha256={k: bench.bytes_sha(v) for k, v in baseline.items()})
        for batch in (2, 1, 4):
            first = expert // batch * batch
            job = split(data, first, first + batch)
            trial = capture(job, search, expert - first)
            delta = {}
            for key, a in baseline.items():
                b = trial[key]
                if a.shape != b.shape or a.dtype != b.dtype or not torch.isfinite(b).all():
                    raise ValueError(key)
                if not torch.equal(a, b):
                    delta[key] = dict(max_abs=(a - b).abs().max().item(), changed=int((a != b).sum()),
                                      elements=a.numel(), sha256=bench.bytes_sha(b))
            bench.emit("trace", expert=expert, batch=batch, routed_rows=len(data["x_routed"][expert]), delta=delta)
            if batch == 4 and delta:
                raise ValueError("same batch drift")
            del trial
        del baseline
    search.check()
    bench.emit("complete")


if __name__ == "__main__":
    main()
