"""Measure streaming reads and Glimmer's packed weight traffic on an Apple GPU.

Usage: python glimmer_bandwidth.py TARGET DRAFTER --out FILE
Counts bytes in the checkpoint, excluding the vision tower and token lookup.
The draft head shares the target head and can use a subset of its rows.
"""
import argparse
import json
import statistics
import struct
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from out_file import out_file, save


def sizes(folder):
    totals = Counter()
    for path in folder.glob("*.safetensors"):
        with path.open("rb") as fh:
            length = struct.unpack("<Q", fh.read(8))[0]
            tensors = json.loads(fh.read(length))
        for name, tensor in tensors.items():
            if name == "__metadata__":
                continue
            start, end = tensor["data_offsets"]
            if "vision_" in name or "perception" in name:
                key = "vision"
            elif "embed_tokens." in name:
                key = "embedding"
            elif "lm_head." in name:
                key = "head"
            elif ".mlp." in name:
                key = "mlp"
            elif ".self_attn." in name:
                key = "attention"
            else:
                key = "other"
            totals[key] += end - start
    if not totals:
        raise ValueError(f"No weights found in {folder}")
    return totals


def stream(mx, size, unroll, runs):
    # Each lane reads consecutive stripes of float4s. One checksum per SIMD
    # group makes the reads observable without measuring a full-size write.
    count = size // 4
    threads = count // (4 * unroll)
    values = mx.ones((count,), dtype=mx.float32)
    mx.eval(values)
    kernel = mx.fast.metal_kernel(
        name=f"stream_read_{unroll}",
        input_names=["x"],
        output_names=["sums"],
        source="""
            uint lane = thread_index_in_threadgroup;
            uint base = threadgroup_position_in_grid.x * 256 * Stripes + lane;
            auto data = reinterpret_cast<const device float4*>(x);
            float4 acc(0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < Stripes; ++i) acc += data[base + i * 256];
            float total = simd_sum(acc.x + acc.y + acc.z + acc.w);
            if (thread_index_in_simdgroup == 0) sums[thread_position_in_grid.x / 32] = total;
        """,
    )
    rates = []
    for i in range(3 + runs):
        mx.synchronize()
        start = time.perf_counter()
        (result,) = kernel(
            inputs=[values], template=[("Stripes", unroll)], grid=(threads, 1, 1),
            threadgroup=(256, 1, 1), output_shapes=[(threads // 32,)], output_dtypes=[mx.float32],
        )
        mx.eval(result)
        mx.synchronize()
        elapsed = time.perf_counter() - start
        if i >= 3:
            rates.append(round(size / elapsed / 1e9, 2))
    if int(mx.sum(result).item()) != count:
        raise RuntimeError("stream checksum mismatch")
    return {"bytes": size, "stripes": unroll, "GB_s": rates, "median_GB_s": statistics.median(rates)}


def main():
    import mlx.core as mx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("--out", type=out_file, required=True)
    args = parser.parse_args()
    target = sizes(args.target)
    draft = sizes(args.draft)
    reads = [stream(mx, 2**30, n, 9) for n in (1, 2, 4, 8, 16)]
    rate = max(row["median_GB_s"] for row in reads)
    body = target["attention"] + target["mlp"] + target["head"]
    report = {
        "device": mx.device_info()["device_name"], "mlx": mx.__version__,
        "target_bytes": target, "draft_checkpoint_bytes": draft, "reads": reads,
        "fastest_median_GB_s": rate, "target_projection_bytes": body,
        "target_projection_stream_ms": round(body / rate / 1e6, 3),
        "interpretation": "One read of stored projection bytes at the best synthetic median. Not measured inference time.",
    }
    save(report, args.out, indent=2)
    print(rate, report["target_projection_stream_ms"])


if __name__ == "__main__":
    main()
