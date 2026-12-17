# Verified reads of the Qwen4 W8 pack's text and n-gram files

`load()` used to hash `text.safetensors` and the 16 n-gram shards one after another, then read them all a second time with `load_file`. That is 41,986,452,320 bytes, before any layer is touched. With `DRINKME_AFFINE_READ_WORKERS` set, those 17 files now go through the same path as the layers. Each file is read once into one buffer and hashed as it is read. Its tensors are views of that buffer.

[bench_read.py](bench_read.py) times only this phase on `Avifenesh/Qwen4-35B-A3B-drinkme-W8-QLoRA` at revision `b418ccb8` (manifest `0b4454e0…`, the pinned one). It evicts the files from the page cache before each arm. The host was a Linux machine with 24 threads, local NVMe and 51 GB of free RAM. That is not the A100 box, whose files are read over 9p.

| Arm | Seconds |
| --- | --- |
| serial: hash each file, then `load_file` (the old path) | 21.2, 19.5 |
| 4 workers, the new reader | 9.3, 10.1 |
| 8 workers, the new reader | 7.6 |

The first version of the parallel reader deserialized with `safetensors.torch.load(bytes)`. That holds two copies of each in-flight file, and with the tables kept it ran out of free memory: 26.7 s and 27.2 s with 4 workers, 35.1 s with 8 ([copying-reader.jsonl](copying-reader.jsonl)). The view reader holds one copy, the file itself ([view-reader.jsonl](view-reader.jsonl)).

The tensors are byte-equal to `load_file` for `text.safetensors`, `ngram-00` and `ngram-15` of the same pack, and `tests/test_affine_checkpoint.py` checks mixed dtypes, odd offsets, a flipped byte and an appended byte. On the A100 the old serial digest of the same 41.98 GB took 125.3 s in Myron's bench. That box's number for this change comes from the merge's A100 gate.
