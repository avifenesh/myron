# Verified reads: a private buffer on disk, a shared mapping on tmpfs

The checkpoint loader hashes each safetensors file and builds its tensors from the same bytes. This directory measures two ways of holding those bytes on the pinned Q4 W8 pack (`Avifenesh/Qwen4-35B-A3B-drinkme-W8-QLoRA` at `b418ccb8`, manifest `0b4454e0…`). The host was Linux with 24 threads, 60 GiB of RAM and local NVMe. [bench_read.py](bench_read.py) runs each arm in its own process, evicts the files from the page cache first (except on tmpfs) and samples `/proc` for private memory (`RssAnon`) and `MemAvailable`. [run.sh](run.sh) has the commands.

c15f883 read every file into private memory. With the Q4 n-gram table staged on `/dev/shm`, the table was held twice, and the 70 GiB A100 gate box hung. c05da0d mapped every file instead. That fixed tmpfs, but on the A100's uncached 9p `/data` a Q4 load took 286.0 s, against 166.5 s for c15f883.

The reader now does both. It checks `statfs` `f_type`: a file on tmpfs or ramfs is mapped copy-on-write and shares its pages, and anything else is read into one private buffer.

| Files | Reader | Seconds | Peak private memory | MemAvailable change |
| --- | --- | --- | --- | --- |
| 4 n-gram shards on `/dev/shm` (10.24 GB) | c15f883, 4 workers | 1.71 | 9,991 MiB | −9.8 GiB |
| same | this reader (mapped), 4 workers | 0.67 | 299 MiB | none |
| text and 16 n-gram shards on NVMe (41.99 GB) | serial hash, then `load_file` | 28.5 | 427 MiB | none |
| same | this reader (read), 4 workers | 9.44 | 40,320 MiB | −39 GiB, the table itself |
| same | this reader (read), 8 workers | 7.81 | 40,331 MiB | −39 GiB |

[dual-reader-tmpfs.jsonl](dual-reader-tmpfs.jsonl) and [dual-reader-nvme.jsonl](dual-reader-nvme.jsonl) hold these runs. [mapped-only-c05da0d-tmpfs.jsonl](mapped-only-c05da0d-tmpfs.jsonl) and [mapped-only-c05da0d-nvme.jsonl](mapped-only-c05da0d-nvme.jsonl) hold the c05da0d runs. On NVMe, the mapped-only reader took 7.2 to 7.3 s and kept the table as reclaimable cache. That was faster here, but 9p has no such cache.

These numbers come from local disk and tmpfs, not from 9p. On 9p the file takes the read path, which is c15f883's reader, the 166.5 s case above. A private mapping still shows later writes to pages it has not touched yet. On tmpfs, the hash therefore binds the bytes only for a pack that nobody rewrites during the load.
