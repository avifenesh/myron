# Verifying a streaming teacher

The producer can start reading back one layer while encoding the next. It still reloads every quantized block and advances every training batch through it (313 in my run). Only the held-out reference uses natural execution. The first ten training batches supply calibration from the quantized prefix before each MLP.

## Storage and restart

* Put `INKLING_DRIVE` on durable storage. Set `INKLING_MOUNT` to its mount point to require that mount at startup. `packed/` holds the expert files. A cross-filesystem transfer checks the copy before removing the source.
* Keep `INKLING_WORK` and its layer records across a restart. Put `INKLING_STATES` on a fast local filesystem with enough space for the live residual states. A resume needs the states at its current boundary. A volatile directory cannot survive a host loss.
* Resume with the same source, input binding, plan and calibration. The original plan pins the configuration and tensor index by SHA-256. A plan without those bindings cannot resume under this exporter. The process checks the ordered expert ranges and hashes every retained layer again. Use a fresh output location for a different teacher.

## What the queue checks

`VerificationWindow` uses four readers with at most eight outstanding reads by default. When the queue fills, the producer waits for any completion. A slow first file does not block retirement of later files. The log separates time waiting for room from the final wait for outstanding hashes. Measure both when comparing runs.

The final manifest must match every submitted path and SHA-256 digest in layer and expert order. Replacing a file with identical bytes still invalidates its recorded identity. The completion marker is `inkling2_small_DONE.json`, beside the receipt. A retry removes the previous one before rewriting the receipt or shards. The exporter rechecks the plan, inputs, model metadata and layer records, then validates shard hashes, labels, probabilities and the offline Myron reader before publishing a new marker. `shard_manifest.json` holds the SHA-256 of every shard, and the reader and `python -m myron.quant.inkling2_verify` check them. The checks assume a single writer and a filesystem with stable file identities. They do not lock external writers.

Run the synthetic CPU checks with `python -m pytest -q tests/quant/test_artifacts.py tests/quant/test_inkling2_records.py`. The tests force out-of-order reads, corrupt a resumed prefix, change an input during a read, and replace a checked output. The [throughput target](https://github.com/avifenesh/drinkme/issues/1) requires a separate timed run from staged weights through verified export.
