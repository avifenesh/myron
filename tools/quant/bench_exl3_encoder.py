"""Time the installed EXL3 encoder on deterministic synthetic matrices.

No model files are needed. Run inside a GPU lease. The end-to-end timer
does not include tensor generation, auditing or the instrumented pass.
"""

import argparse
import json
import math
import statistics
import time
from collections import Counter
from contextlib import contextmanager
from functools import partial, wraps
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
import triton

from drinkme import sauce_batch as batch
from drinkme import sauce_encoder as encoder

q = batch.q


def emit(kind, **fields):
    print(json.dumps(dict(kind=kind, **fields), allow_nan=False), flush=True)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def sync():
    torch.cuda.synchronize()


def event():
    stamp = torch.cuda.Event(enable_timing=True)
    stamp.record()
    return stamp


def measure(fn):
    sync()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    a = event()
    out = fn()
    b = event()
    sync()
    return out, {
        "wall_ms": (time.perf_counter() - start) * 1000,
        "cuda_ms": a.elapsed_time(b),
        "peak_bytes": torch.cuda.max_memory_allocated(),
    }


def cpu(x):
    return x.detach().cpu().contiguous().numpy()


def bytes_sha(x):
    return sha256(cpu(x).tobytes()).hexdigest()


def stored(result):
    """Bind the keys, shapes, dtypes and bytes, independently for each projection."""
    digests = []
    for record in result:
        if set(record) != {"w1", "w2", "w3"}:
            raise ValueError("missing projection")
        row = {}
        for k, tensors in sorted(record.items()):
            h = sha256()
            if set(tensors) != {"trellis", "suh", "svh", "mul1"}:
                raise ValueError("wrong format")
            for key, x in sorted(tensors.items()):
                a = cpu(x)
                if not np.isfinite(a).all():
                    raise ValueError("nonfinite output")
                h.update(f"{key}:{a.shape}:{a.dtype}:".encode())
                h.update(a.tobytes())
            row[k] = h.hexdigest()
        digests.append(row)
    return digests


def fixture(b, h, n, seed):
    rng = torch.Generator(device="cuda").manual_seed(seed)

    def normal(*dims):
        return torch.randn(dims, device="cuda", generator=rng)

    matrices = [(normal(b, i, j) / math.sqrt(j)).half() for i, j in ((n, h), (n, h), (h, n))]
    prior = normal(2048, h).half()
    # Include unvisited, lightly represented and hot experts. The prior
    # covariance uses independent rows as well as the 2048 sampled examples.
    all_x = torch.cat((prior, normal(h, h).half())).float()
    hp = all_x.mT @ all_x / len(all_x)
    lengths = [0, 39, 243, 891, 64, 103, 321, 2049]
    xs = [normal(lengths[i % len(lengths)], h).half() for i in range(b)]
    gs = [normal(len(x)).sigmoid() * 0.25 for x in xs]
    return {
        "W1": matrices[0],
        "W3": matrices[1],
        "W2": matrices[2],
        "x_routed": xs,
        "g_routed": gs,
        "tok_weights": None,
        "x_prior": prior,
        "H_all_prior_mean": hp,
        "mean_g2_layer": 0.02,
        "k_gu": 4,
        "k_d": 4,
        "limit": 0.0,
        "tau": 128.0,
        "seed": seed + 100,
        "work_dir": ".",
        "activation": "inkling2",
    }


def unpack(packed, rate):
    """Read the 16-bit windows ending after each integer or half-bit step."""
    bits2 = int(rate * 2)
    if rate != bits2 / 2 or not 2 <= bits2 <= 16:
        raise ValueError("invalid bitrate")
    words = np.ascontiguousarray(packed).view("<u4").reshape(-1, 4 * bits2)
    starts = ((np.arange(1, 257) * bits2 // 2) - 16) % (128 * bits2)
    idx, offset = divmod(starts, 32)
    pair = words[:, idx].astype(np.uint64) << 32
    pair |= words[:, (idx + 1) % words.shape[1]]
    return (pair >> (48 - offset).astype(np.uint64)).astype(np.uint16)


def mul1(words):
    h = words.astype(np.uint32) * np.uint32(0x83DCD12D)
    value = 1024.0 + sum((h >> k) & 255 for k in (0, 8, 16, 24))
    scale, bias = np.array([0x1EEE, 0xC931], dtype=np.uint16).view(np.float16).astype(float)
    return (value * scale + bias).astype(np.float16).astype(np.float32)


def validate_tiles(x, values, codes, packed, rate):
    p = cpu(packed)
    if p.shape != (1, len(x), int(rate * 16)) or p.dtype != np.int16:
        raise ValueError("packed shape or dtype")
    mse = 0.0
    for first in range(0, len(x), 1024):
        sl = slice(first, first + 1024)
        decoded = unpack(p[0, sl], rate)
        if not np.array_equal(decoded, cpu(codes[sl]).view(np.uint16)):
            raise ValueError(f"broken ring at group {first}")
        y = mul1(decoded)
        if not np.array_equal(y.view(np.uint32), cpu(values[sl]).view(np.uint32)):
            raise ValueError(f"wrong reconstruction at group {first}")
        mse += np.square(cpu(x[sl]).astype(float) - y).sum()
    return {"mse": float(mse / x.numel()), "bytes": p.nbytes, "sha256": sha256(p.tobytes()).hexdigest()}


def reference(x, rate):
    args = {"K": rate, "mul1": True}
    y, c = q.quantize_tiles(x, args)
    return y, c, q.pack_trellis(c.unsqueeze(0), args)


def sample(count, seed):
    rng = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(count, 256, device="cuda", generator=rng)
    x[:2] = 0
    x[2] = 0.125
    x[3] = torch.linspace(-3, 3, 256, device=x.device)
    x[4:8] = x[4:8].sign()
    x[8:16, ::8] *= 3
    return x


def tile_gate(seed, h, n):
    for rate, count in ((3.5, 257), (4, h * n // 256)):
        x = sample(count, seed)
        reference(x[:32], rate)
        first = None
        for rep in range(3):
            res, times = measure(partial(reference, x, rate))
            proof = validate_tiles(x, *res, rate)
            if first is not None and proof != first:
                raise ValueError("nondeterministic trellis")
            first = proof
            emit("tiles", rate=rate, count=count, rep=rep, **times, **proof)
            del res
        q.clear_temp_buffers()
        torch.cuda.empty_cache()


@contextmanager
def profile(records):
    """CUDA spans include child calls. Only subtract events in the same timing tree."""
    stack = []
    originals = []

    def wrap(module, key, name=None):
        old = getattr(module, key)
        originals.append((module, key, old))

        @wraps(old)
        def timed(*args, **kwargs):
            label = name or key
            row = {"label": label, "parent": stack[-1] if stack else None, "start": event()}
            if key == "_factor":
                row["dim"] = args[0].size(-1)
            if key == "quantize_tiles":
                row["tiles"] = len(args[0])
            stack.append(len(records))
            records.append(row)
            try:
                return old(*args, **kwargs)
            finally:
                row["end"] = event()
                stack.pop()

        setattr(module, key, timed)

    try:
        for key in ("_regularize", "_factor", "wavefront", "refit_two_sided", "refit_cross_w2"):
            wrap(batch, key)
        for key in ("g_scale_search_batch", "ldlq_batched", "pack_trellis", "quantize_tiles"):
            wrap(q, key)
        wrap(encoder, "_refit_solve")
        yield
    finally:
        for module, key, old in reversed(originals):
            setattr(module, key, old)


def summarize(records, total):
    inclusive = Counter()
    children = Counter()
    calls = Counter()
    tiles = Counter()
    order = []
    for i, row in enumerate(records):
        ms = row["start"].elapsed_time(row["end"])
        label = row["label"]
        if "dim" in row:
            label += f":{row['dim']}"
        parent = row["parent"]
        if parent is not None:
            children[order[parent]] += ms
        if "tiles" in row:
            label += ":" + order[parent]
            tiles[label] += row["tiles"]
        inclusive[label] += ms
        calls[label] += 1
        order.append(label)
    exclusive = {k: v - children[k] for k, v in inclusive.items()}
    exclusive["outside"] = total - sum(exclusive.values())
    return {"inclusive_ms": inclusive, "exclusive_ms": exclusive, "calls": calls, "tiles": tiles}


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--hidden", type=int, default=4608)
    ap.add_argument("--intermediate", type=int, default=2304)
    ap.add_argument("--seed", type=int, default=1216)
    ap.add_argument("--tiles-only", action="store_true")
    a = ap.parse_args()
    b, h, n = a.batch, a.hidden, a.intermediate
    if min(b, h, n) < 1 or h % 128 or n % 128:
        ap.error("positive batch and 128-aligned matrix dimensions required")
    torch.set_float32_matmul_precision("highest")
    props = torch.cuda.get_device_properties(0)
    emit(
        "config",
        **vars(a),
        name=props.name,
        sms=props.multi_processor_count,
        cc=torch.cuda.get_device_capability(0),
        total_bytes=props.total_memory,
        torch=torch.__version__,
        triton=triton.__version__,
        cuda=torch.version.cuda,
        scratch=q.ext.quantize_tiles_scratch(0, 4, False, True, 256),
        files={
            Path(f).name: digest(f)
            for f in (
                __file__,
                q.__file__,
                q.ext.__file__,
                batch.__file__,
                encoder.__file__,
                batch.wavefront.__code__.co_filename,
            )
        },
    )
    tile_gate(a.seed, h, n)
    if a.tiles_only:
        return
    data = fixture(b, h, n, a.seed)

    def encode():
        return encoder.encode_swiglu_expert_batch_sauce(**data)

    expected = None
    samples = []
    for rep in range(-1, 5):
        result, times = measure(encode)
        hashes = stored(result)
        del result
        if expected is not None and expected != hashes:
            raise ValueError(f"unstable packed output in repetition {rep}")
        expected = hashes
        emit("batch", rep=rep, hashes=hashes, **times)
        if rep >= 0:
            samples.append(times["wall_ms"] / b)
        if rep == 2 and (max(samples) - min(samples)) / statistics.median(samples) <= 0.005:
            break
    for rep in range(3):
        records = []
        with profile(records):
            result, times = measure(encode)
        if stored(result) != expected:
            raise ValueError("instrumentation changed packed output")
        del result
        spans = summarize(records, times["cuda_ms"])
        tiles = spans["tiles"]
        if (
            tiles["quantize_tiles:wavefront"] != 2 * b * h * n // 256
            or tiles["quantize_tiles:ldlq_batched"] != b * h * n // 256
        ):
            raise ValueError(f"missing scheduled tiles: {tiles}")
        emit("profile", rep=rep, **times, **spans)
    emit("complete", median_ms_per_expert=statistics.median(samples), repetitions=len(samples))


if __name__ == "__main__":
    main()
