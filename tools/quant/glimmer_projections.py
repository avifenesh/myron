"""Replay the Glimmer target's quantized projections without attention, norms or activations.

Run with the installed recipe Python. Each linear layer sees synthetic BF16
inputs. All outputs stay live until the end of a pass. This measures weight
traffic and launch costs for the real shapes, without the dependencies of
the full decoder. It does not measure tokens per second.
"""
import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from out_file import out_file, save


def projections(lm):
    for layer in lm.model.layers:
        attn = layer.self_attn
        yield from (attn.q_proj, attn.k_proj, attn.v_proj, attn.gate_proj, attn.o_proj)
        yield from (layer.mlp.gate_proj, layer.mlp.up_proj, layer.mlp.down_proj)
    yield lm.lm_head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--out", type=out_file, required=True)
    args = parser.parse_args()
    import mlx.core as mx
    from glimmer_bandwidth import sizes
    from omlx.patches.mlx_vlm_muse_glimmer_compat import (
        apply_mlx_vlm_muse_glimmer_compat_patch,
    )

    apply_mlx_vlm_muse_glimmer_compat_patch()
    from mlx_vlm.utils import load
    from omlx.patches import qwen35_verify_qmm as qmm

    mx.random.seed(7)
    model, _ = load(str(args.target))
    layers = list(projections(model.language_model))
    mx.eval(model.parameters())
    qmm.apply_verify_qmm_patch()
    count = sum(a.nbytes for layer in layers for a in (layer.weight, layer.scales, layer.biases))
    by_name = sizes(args.target)
    if count != sum(by_name[k] for k in ("attention", "mlp", "head")):
        raise ValueError("Loaded projections disagree with the checkpoint byte count")
    widths = [layer.weight.shape[-1] * 32 // layer.bits for layer in layers]
    report = {"device": mx.device_info()["device_name"], "mlx": mx.__version__, "layers": len(layers),
              "bytes": count, "samples": []}
    for batch, width in [(1, 1), (1, 2), (1, 9), (3, 2), (3, 3), (3, 4), (3, 5), (3, 6), (3, 9)]:
        inputs = {k: mx.random.normal((batch, width, k)).astype(mx.bfloat16) for k in sorted(set(widths))}
        mx.eval(list(inputs.values()))
        results = {}
        times = {"mlx": [], "verify": []}
        for trial in range(12):
            for mode in (("mlx", "verify") if trial % 2 else ("verify", "mlx")):
                results.pop(mode, None)
                mx.synchronize()
                qmm.set_verify_qmm_armed(mode == "verify")
                try:
                    start = time.perf_counter()
                    results[mode] = [layer(inputs[k]) for layer, k in zip(layers, widths)]
                    mx.eval(results[mode])
                    mx.synchronize()
                    elapsed = (time.perf_counter() - start) * 1000
                finally:
                    qmm.set_verify_qmm_armed(False)
                if trial >= 3:
                    times[mode].append(round(elapsed, 3))
        ratios = []
        for ref, out in zip(results["mlx"], results["verify"]):
            ref = ref.astype(mx.float32)
            ratios.append(mx.sum(mx.square(out.astype(mx.float32) - ref)) / mx.sum(mx.square(ref)))
        drift = float(mx.sqrt(mx.max(mx.stack(ratios))))
        if not 0 <= drift < 0.02:
            raise ValueError(f"Projection relative L2 drift: {drift}")
        medians = {k: statistics.median(v) for k, v in times.items()}
        sample = {"batch": batch, "positions": width, "median_ms": medians, "max_layer_relative_l2": drift,
                  "effective_GB_s": {k: round(count / v / 1e6, 2) for k, v in medians.items()}, "runs_ms": times}
        print(batch, width, medians, sample["effective_GB_s"], round(drift, 6), flush=True)
        report["samples"].append(sample)
        save(report, args.out, finished=False)
    save(report, args.out)


if __name__ == "__main__":
    main()
