"""Measure a Glimmer DFlash round without target verification or HTTP.

The assistant and shared output head are real. The input is synthetic
captured hidden state, so these timings cannot measure draft acceptance.
"""
import argparse
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from out_file import out_file, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target")
    parser.add_argument("draft")
    parser.add_argument("--automatic", action="store_true", help="Use the loaded drafter's own default batch width")
    parser.add_argument("--out", type=out_file, required=True)
    args = parser.parse_args()
    from omlx.patches.mlx_vlm_muse_glimmer_compat import (
        apply_mlx_vlm_muse_glimmer_compat_patch,
    )

    apply_mlx_vlm_muse_glimmer_compat_patch()
    from mlx_vlm.utils import load
    from omlx.patches import qwen35_verify_qmm as qmm
    from omlx.patches.mlx_lm_mtp import cache_rollback, drafter_target
    from omlx.speculative.dflash import load_dflash_drafter, selection
    from omlx.utils.sampling import make_sampler

    mx.random.seed(42)
    before = mx.get_active_memory()
    model, processor = load(args.target)
    mx.eval(model.parameters())
    mx.synchronize()
    target_bytes = mx.get_active_memory() - before
    cache_rollback.apply()
    drafter_target.apply(model.language_model)
    qmm.apply_verify_qmm_patch()
    tokenizer = processor.tokenizer
    draft = load_dflash_drafter(args.draft, model, tokenizer=tokenizer, quant_enabled=True)
    mx.synchronize()
    loaded_bytes = mx.get_active_memory() - before
    sampler = make_sampler(temp=1.0, top_p=0.95, top_k=64)
    width = model.language_model.args.hidden_size * len(draft.target_layer_ids)
    history = tokenizer.encode("Here is an example of how to do this in Python.")
    report = {
        "device": mx.device_info()["device_name"], "mlx": mx.__version__, "automatic": args.automatic,
        "committed_rows": 3, "window": draft.window, "measurements": [],
        "mlx_active_bytes_above_start": {"target": target_bytes, "target_with_drafter": loaded_bytes},
    }
    for batch in (1, 3):
        for requested in ([None] if args.automatic else [3, 5, 9, 16]):
            draft.clear()
            if requested is not None:
                draft.fixed_block = requested
                draft.batch_row_budget = None
            states = [SimpleNamespace(uid=i, depth_sizer=None) for i in range(batch)]
            block = draft._next_block(states)
            if requested is not None and block != requested:
                raise RuntimeError("Requested draft width not reached")
            head = draft.vocabulary.select([history] * batch) if draft.vocabulary else None
            measured = []
            for step in range(21):
                count = draft.ring_slots if step == 0 else 3
                hidden = mx.random.normal((batch, count, width)).astype(mx.bfloat16)
                anchors = mx.array([history[-1]] * batch, dtype=mx.int32)
                mx.eval(hidden, anchors)
                inputs = [
                    (state, draft._row(i), hidden[i:i + 1], anchors[i:i + 1], sampler)
                    for i, state in enumerate(states)
                ]
                mx.synchronize()
                start = time.perf_counter()
                qmm.set_verify_qmm_armed(True)
                try:
                    proposals = draft._draft_batched(inputs, head_rows=head)
                finally:
                    qmm.set_verify_qmm_armed(False)
                mx.eval([(ids, selection.q_arrays(q)) for ids, q in proposals])
                mx.synchronize()
                ms = 1000 * (time.perf_counter() - start)
                if len(proposals) != batch or any(ids.size != block - 1 for ids, _ in proposals):
                    raise RuntimeError("Unexpected proposal shape")
                if step >= 6:
                    measured.append(round(ms, 3))
            row = {
                "batch": batch, "block": block, "head_rows": head.rows if head else None,
                "median_ms": statistics.median(measured), "samples_ms": measured,
            }
            print(batch, block, row["median_ms"], flush=True)
            report["measurements"].append(row)
            save(report, args.out, finished=False)
    save(report, args.out)


if __name__ == "__main__":
    main()
