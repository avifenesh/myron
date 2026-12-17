"""Run fixed-batch synthetic EXL3 workers, optionally as independent processes.

Use a separate output path for each experiment. Only the coordinator verifies
the whole layer and decodes it. A missing batch never starts replay.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import bench_exl3_encoder as bench
import safetensors
import torch
from compare_trellis_k4 import BASELINE_BATCH
from exllamav3.modules.quant.exl3 import LinearEXL3
from safetensors.torch import load_file

from drinkme import expert_shards
from drinkme.expert_shards import ExpertLayer, LayerStore, encode_part
from drinkme.gpu_lease import check_gpu_thermals
from drinkme.trellis_k4 import K4Search

PROJECTIONS = ("w1", "w3", "w2")
FIELDS = ("trellis", "suh", "svh", "mul1")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def tensor(x):
    return [str(x.dtype), list(x.shape), bench.bytes_sha(x)]


def fixture(full, sources):
    h, n, b = (4608, 2304, 4) if full else (256, 128, 3)
    experts = 16 if full else 13
    rates = (4, 4) if full else (3.5, 4)
    data, weights, routing = {}, [], []
    for first in range(0, experts, b):
        job = bench.fixture(min(b, experts - first), h, n, 1216 + first)
        for k in ("x_prior", "H_all_prior_mean"):
            if first:
                job[k] = data[0][k]
        for k in ("k_gu", "k_d", "seed"):
            del job[k]
        if not full:
            job["activation"] = "silu"
        data[first] = job
        weights.append([tensor(job[k]) for k in ("W1", "W3", "W2")])
        routing.append([[tensor(t) for t in job[k]] for k in ("x_routed", "g_routed")])
    prior = [tensor(data[0][k]) for k in ("x_prior", "H_all_prior_mean")]
    parameters = {k: data[0][k] for k in ("activation", "limit", "tau", "mean_g2_layer", "tok_weights")}
    plan = ExpertLayer(0, experts, b, h, n, *rates, 1316, digest(weights), digest(parameters),
                       digest(routing), digest(prior), digest(sources))
    return data, plan


def reload_layer(store, data, pinned):
    manifest_rows = []
    emitted = []

    def load(batch, path):
        tensors = load_file(path, device="cuda:0")
        blocks = [{name: {k: tensors[f"experts.{i}.{name}.{k}"] for k in FIELDS} for name in PROJECTIONS}
                  for i in range(batch.first, batch.end)]
        signature = bench.stored(blocks)
        if not batch.first and pinned and digest(signature) != BASELINE_BATCH:
            raise ValueError("first batch did not match the original 12 projections")
        manifest_rows.extend(signature)
        source = data[batch.first]
        gen = torch.Generator(device="cuda").manual_seed(17199 + batch.first)
        x = torch.randn(17, store.plan.hidden, generator=gen, device="cuda").half()
        for offset, record in enumerate(blocks):
            layers = []
            for key in PROJECTIONS:
                shape = source[key.upper()][offset].shape
                linear = LinearEXL3(None, shape[1], shape[0], **record[key])
                if not linear.mul1 or linear.K != (store.plan.k_down if key == "w2" else store.plan.k_gu):
                    raise ValueError("wrong reloaded rate")
                layers.append(linear)
            gate, up, down = layers
            output = bench.encoder.swiglu(gate.forward(x, {}).float(), up.forward(x, {}).float(),
                                          activation=source["activation"])
            result = down.forward(output.half().contiguous(), {}, out_dtype=torch.float)
            reference = bench.encoder.swiglu(x.float() @ source["W1"][offset].float().mT,
                                             x.float() @ source["W3"][offset].float().mT,
                                             activation=source["activation"]) @ source["W2"][offset].float().mT
            nmse = (result - reference).square().sum() / reference.square().sum()
            if result.shape != x.shape or not 0 < nmse.item() < 0.5:
                raise ValueError("invalid decoded expert")
            emitted.append({"expert": batch.first + offset, "output": bench.bytes_sha(result), "nmse": nmse.item()})

    seal = store.reload(load)
    return dict(seal=seal, signature=manifest_rows, reconstructed=emitted)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("library", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("--full", action="store_true", help="16 experts, K4, four batches of 4608 by 2304")
    p.add_argument("--pinned", action="store_true", help="require the recorded B4 stored hashes")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--part", help="zero-based P/N, for example 0/4")
    mode.add_argument("--verify", action="store_true", help="verify and decode all worker outputs")
    mode.add_argument("--compare", action="store_true", help="one-card identity check for 1, 2 and 4 logical workers")
    args = p.parse_args()
    if args.pinned and not args.full:
        p.error("--pinned requires --full")
    if args.compare:
        args.directory.mkdir(parents=True, exist_ok=False)
    if args.verify and not (args.directory / "layer.json").is_file():
        p.error("missing worker directory")
    torch.set_float32_matmul_precision("highest")
    search = K4Search(args.library)
    files = [Path(__file__), Path(expert_shards.__file__), Path(bench.__file__), Path(bench.q.__file__),
             Path(bench.batch.__file__), Path(bench.encoder.__file__), Path(bench.batch.wavefront.__code__.co_filename),
             Path(K4Search.__call__.__code__.co_filename), Path(LinearEXL3.__init__.__code__.co_filename)]
    sources = dict(torch=torch.__version__, cuda=torch.version.cuda, triton=bench.triton.__version__,
                   safetensors=safetensors.__version__, gpu=torch.cuda.get_device_name(), sms=search.slots,
                   library=bench.digest(args.library), upstream=bench.digest(bench.q.ext.__file__),
                   files={f.name: bench.digest(f) for f in files})
    data, plan = fixture(args.full, sources)
    bench.emit("config", sources=sources, plan=expert_shards.asdict(plan), full=args.full, pinned=args.pinned,
               part=args.part, compare=args.compare, verify=args.verify)

    def provider(batch):
        check_gpu_thermals(max_temp_c=89)
        return data[batch.first]

    def run(store, part):
        bench.sync()
        start = time.monotonic()
        before = search.calls, search.rows
        events = encode_part(store, part, provider, k4_search=search)
        bench.sync()
        bench.emit("worker", part=part, seconds=time.monotonic() - start, events=events,
                   calls=search.calls - before[0], tiles=search.rows - before[1])

    if args.part or args.verify:
        store = LayerStore(args.directory, plan)
        if args.part:
            run(store, args.part)
        else:
            bench.emit("reload", **reload_layer(store, data, args.pinned))
    else:
        original = None
        for count in (1, 2, 4):
            store = LayerStore(args.directory / str(count), plan)
            for rank in reversed(range(count)):
                run(store, f"{rank}/{count}")
                if count == 4 and rank == 2:
                    try:
                        store.verify()
                    except ValueError as e:
                        if "missing or extra" not in str(e):
                            raise
                    else:
                        raise ValueError("incomplete layer was accepted")
                    # The first half finished; an elastic retry now has two partitions.
                    run(LayerStore(store.root, plan), "1/2")
            result = reload_layer(store, data, args.pinned)
            bench.emit("reload", workers=count, **result)
            if original is None:
                original = result
            if result != original:
                raise ValueError("worker count changed the files or decoded outputs")
    bench.emit("complete")


if __name__ == "__main__":
    main()
