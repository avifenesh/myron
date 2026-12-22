#!/usr/bin/env python3
"""Write an MLX affine Glimmer quant as a vLLM checkpoint that keeps the quant's own 4-bit weights.

Every language tensor is copied byte for byte: packed weights (MLX uint32, eight 4-bit codes per word,
low nibble first along the input dim) are stored as int32, scales and biases stay BF16, norms stay as
they are. Names follow the BF16 release (model.language_model.*, lm_head.*), with .scales / .biases next
to each .weight. config.json gets quantization_config {"quant_method": "mlx_affine"}, which
myron.quant.vllm_mlx_affine registers in vLLM. Its kernels dequantize with MLX's exact arithmetic
(w = bf16(bf16(s*q) + b)), so the teacher matches the BF16 dequant export (glimmer_dequant_export.py)
bit for bit at about a third of its memory. Vision tensors are left out (the teacher runs text only).

    python glimmer_affine_export.py QUANT_DIR OUT_DIR
"""
import argparse
import json
import shutil
import struct
from pathlib import Path

COPY = ("generation_config.json", "chat_template.jinja", "tokenizer.json", "tokenizer_config.json",
        "processor_config.json", "special_tokens_map.json", "LICENSE", "USAGE_POLICY.md")


def read_header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(n))
    header.pop("__metadata__", None)
    return header, 8 + n


def release_name(mlx):
    """Inverse of myron.quant.glimmer.mlx_name for language tensors."""
    if mlx.startswith("language_model.model."):
        return "model.language_model." + mlx[len("language_model.model."):]
    if mlx.startswith("language_model.lm_head."):
        return mlx[len("language_model."):]
    raise ValueError(f"not a language tensor: {mlx}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("quant")
    ap.add_argument("out")
    ap.add_argument("--shard-gib", type=float, default=4.0)
    args = ap.parse_args()
    q, out = Path(args.quant), Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads((q / "config.json").read_text())
    quant = config.pop("quantization")
    config.pop("quantization_config", None)
    if quant.get("mode", "affine") != "affine":
        raise SystemExit(f"unsupported MLX mode {quant.get('mode')}")
    bits, group = int(quant["bits"]), int(quant["group_size"])
    overrides = {k: v for k, v in quant.items() if isinstance(v, dict) and not k.startswith("vision")}
    odd = {k: v for k, v in overrides.items() if (int(v["bits"]), int(v["group_size"])) != (bits, group)}
    if bits != 4 or odd:
        raise SystemExit(f"only uniform 4-bit language weights are handled here (base {bits}/{group}, odd {list(odd)[:4]})")

    tensors = []  # (release name, dtype, shape, file, begin, end)
    for f in sorted(q.glob("*.safetensors")):
        header, base = read_header(f)
        for name, meta in header.items():
            if not name.startswith("language_model."):
                continue
            dtype = meta["dtype"]
            if name.endswith(".weight") and name[:-len(".weight")] + ".scales" in header:
                if dtype != "U32":
                    raise SystemExit(f"{name}: packed weight is {dtype}")
                dtype = "I32"
            b, e = meta["data_offsets"]
            tensors.append((release_name(name), dtype, meta["shape"], f, base + b, base + e))
    tensors.sort(key=lambda t: t[0])

    limit = int(args.shard_gib * 2**30)
    shards, cur, size = [], [], 0
    for t in tensors:
        if cur and size + (t[5] - t[4]) > limit:
            shards.append(cur)
            cur, size = [], 0
        cur.append(t)
        size += t[5] - t[4]
    shards.append(cur)
    weight_map, total = {}, 0
    for i, shard in enumerate(shards, 1):
        fname = f"model-{i:05d}-of-{len(shards):05d}.safetensors"
        header, off = {"__metadata__": {"format": "pt"}}, 0
        for name, dtype, shape, _, b, e in shard:
            header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [off, off + e - b]}
            off += e - b
            weight_map[name] = fname
        blob = json.dumps(header, separators=(",", ":")).encode()
        blob += b" " * (-len(blob) % 8)
        with open(out / fname, "wb") as dst:
            dst.write(struct.pack("<Q", len(blob)))
            dst.write(blob)
            for _, _, _, src, b, e in shard:
                with open(src, "rb") as fh:
                    fh.seek(b)
                    left = e - b
                    while left:
                        chunk = fh.read(min(left, 64 << 20))
                        dst.write(chunk)
                        left -= len(chunk)
        total += off
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2))
    config["quantization_config"] = {"quant_method": "mlx_affine", "bits": bits, "group_size": group,
                                     "modules": "language_model"}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for f in COPY:
        if (q / f).exists():
            shutil.copy2(q / f, out / f)
    receipt = {"format": "myron-glimmer-affine/1", "quant": str(q), "tensors": len(tensors),
               "bytes": total, "shards": len(shards), "bits": bits, "group_size": group}
    (out / "myron-affine.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
