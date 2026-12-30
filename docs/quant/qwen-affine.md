# Frozen Qwen W8 and W4 text backbones

`drinkme-affine-text-v1` is a group-affine safetensors format. It preserves the text backbone, input embeddings and original tokenizer. Qwen4 also retains the original BF16 n-gram table, sharded for mapped host lookup. The language-model head, MTP and vision tower are omitted. This is a different format from EXL3, bitsandbytes NF4 and standard Transformers weight directories.

## Download a verified W8 pack

Install `python -m pip install -e '.[quant]'` in this checkout on Linux with CUDA. Choose one pack:

| Checkpoint | Download | Frozen device weights | Command |
| --- | ---: | ---: | --- |
| [Qwen3.8-27B](https://huggingface.co/Avifenesh/Qwen3.8-27B-drinkme-W8-QLoRA) | 35.79 GiB | 33.41 GiB | `python -m myron.quant.affine.fetch q38 ./q38-w8` |
| [Qwen4-35B-A3B](https://huggingface.co/Avifenesh/Qwen4-35B-A3B-drinkme-W8-QLoRA) | 74.35 GiB | 35.24 GiB | `python -m myron.quant.affine.fetch q4 ./q4-w8` |

The downloader checks the pinned manifest. The loader verifies file sizes and SHA-256 before placing the weights. On a network or remote disk, set `DRINKME_AFFINE_READ_WORKERS` to 1–4 to read layers ahead in parallel; each layer is then hashed from the same bytes it is decoded from. Keep Qwen4 on local SSD for the 38.15 GiB host table. The device column excludes activations and optimizer state. See [Myron’s measurements](https://github.com/avifenesh/myron/tree/main/benchmarks/receipts/qwen_style) for peak training memory and comparisons with BF16.

## Export

Start with a Linux CUDA installation of PyTorch 2.14 or 2.15. Install `python -m pip install -e '.[quant]'` in this checkout. Download one original model:

```bash
hf download Qwen/Qwen3.8-27B --revision 37561816e66b5b9153b1b64c10968c18c1e6f4a0 --local-dir q38-original
python -m myron.quant.affine.checkpoint q38 a100 q38-original q38-packed
```

```bash
hf download Qwen/Qwen4-35B-A3B --revision c93e56b88723044caa5fb44d752795e41f7a0cc8 --local-dir q4-original
python -m myron.quant.affine.checkpoint q4 a100 q4-original q4-packed
```

The exporter checks all original shard hashes, packs each block, then reloads it and compares the tensors. Keep both the original and the output on local SSD during conversion. Budget at least 90 GiB total for Qwen3.8 and 185 GiB for Qwen4. Use `l4` instead of `a100` for the lower-memory layout.

| Layout | Qwen3.8-27B | Qwen4-35B-A3B |
| --- | --- | --- |
| `a100` | W8 groups of 16 on MLP projections, other weights BF16 | W8 groups of 64 on routed experts, other weights BF16 |
| `l4` | W4 groups of 64 on MLPs, W8 groups of 64 on selected mixer matrices | W4 groups of 128 on routed experts |

Each group adds one FP16 scale and one FP16 offset. W4 stores the first code in the low nibble. The encoder checks min/max and two least-squares fits against stored-grid BF16 reconstruction. The grouped kernel applies the packed expert matrices in either direction. `drinkme.json` records every file size and digest. Treat that manifest as part of the checkpoint: separately encoding a source on two GPU generations need not produce identical bytes.

For an 18-way head, PEFT adapters, supervised training, prediction and Colab, use [Myron’s Qwen recipe](https://github.com/avifenesh/myron/tree/main/experiments/qwen_style).
