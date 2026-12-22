#!/usr/bin/env python3
"""Write an MLX affine Glimmer quant back out as a BF16 checkpoint with the release's own tensor names.

Every language tensor is the quant's: quantized matrices are expanded with MLX's own mx.dequantize
(so the values are exactly the ones MLX computes with), unquantized tensors are copied. Vision tensors
come from the BF16 release. vLLM or SGLang can then serve the quant's weights on CUDA, for example as
the distillation teacher of a drafter meant for that quant.

    python glimmer_dequant_export.py BF16_DIR QUANT_DIR OUT_DIR
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from myron.quant.glimmer import Checkpoint, mlx_name  # noqa: E402

COPY = ("config.json", "generation_config.json", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json",
        "processor_config.json", "special_tokens_map.json", "LICENSE", "USAGE_POLICY.md")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bf16")
    ap.add_argument("quant")
    ap.add_argument("out")
    ap.add_argument("--shard-gib", type=float, default=5.0)
    args = ap.parse_args()
    src, q, out = Path(args.bf16), Path(args.quant), Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads((q / "config.json").read_text())
    quant = config["quantization"]
    base = {"group_size": quant["group_size"], "bits": quant["bits"]}
    qnames = {name: row[0].name for name, row in Checkpoint(q).tensors.items()}
    text_only = not any(n.startswith("language_model.") for n in qnames)
    loaded = {}

    def qget(name):
        shard = qnames[name]
        if shard not in loaded:
            loaded.clear()
            loaded[shard] = mx.load(str(q / shard))
        return loaded[shard][name]

    names = sorted(json.loads((src / "model.safetensors.index.json").read_text())["weight_map"])
    bf16 = Checkpoint(src)
    shard, size, n, weight_map, report = {}, 0, 0, {}, {"dequantized": 0, "copied": 0, "vision_from_bf16": 0}

    def flush():
        nonlocal shard, size, n
        if not shard:
            return
        n += 1
        fname = f"model-{n:05d}.safetensors"
        mx.save_safetensors(str(out / fname), shard, metadata={"format": "pt"})
        for k in shard:
            weight_map[k] = fname
        shard, size = {}, 0

    for name in names:
        m = mlx_name(name, "muse_glimmer")
        if text_only and m.startswith("language_model."):
            m = m[len("language_model."):]  # oQ text-only output: mlx-lm names
        stem = m[:-len(".weight")] if m.endswith(".weight") else None
        if stem and stem + ".scales" in qnames:
            spec = quant.get(stem, quant.get(stem.replace("language_model.", "", 1), base))
            w = mx.dequantize(qget(m), qget(stem + ".scales"), qget(stem + ".biases"),
                              group_size=int(spec["group_size"]), bits=int(spec["bits"]))
            t = w.astype(mx.bfloat16)
            report["dequantized"] += 1
        elif m in qnames:
            t = qget(m).astype(mx.bfloat16)
            report["copied"] += 1
        else:
            dt = bf16.dtype(name)
            if dt == "BF16":
                t = mx.array(np.array(bf16.array(name, np.uint16))).view(mx.bfloat16)
            elif dt in ("F32", "F16"):
                t = mx.array(np.array(bf16.array(name, np.float32 if dt == "F32" else np.float16))).astype(mx.bfloat16)
            else:
                raise SystemExit(f"{name}: unexpected source dtype {dt}")
            report["vision_from_bf16"] += 1
        mx.eval(t)
        shard[name] = t
        size += t.nbytes
        if size >= args.shard_gib * 2**30:
            flush()
    flush()
    total = n
    renamed = {}
    for i in range(1, total + 1):
        old = out / f"model-{i:05d}.safetensors"
        new = out / f"model-{i:05d}-of-{total:05d}.safetensors"
        old.rename(new)
        renamed[old.name] = new.name
    weight_map = {k: renamed[v] for k, v in weight_map.items()}
    (out / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=2))
    for f in COPY:
        if (src / f).exists():
            shutil.copy2(src / f, out / f)
    receipt = {"format": "myron-glimmer-dequant/1", "bf16": str(src), "quant": str(q),
               "quant_receipt_sha256": hashlib.sha256((q / "myron-oq.json").read_bytes()).hexdigest()
               if (q / "myron-oq.json").exists() else None, **report}
    (out / "myron-dequant.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
