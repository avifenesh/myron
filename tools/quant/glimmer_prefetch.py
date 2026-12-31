"""Measure the SSD warm-up pass on an existing Glimmer prefix, without loading the model.

Use a dedicated, idle oMLX cache directory. The longest complete chain wins.
The reported bytes are read by the process. OS caching and readahead affect
physical traffic. No pages are forced out and no cache files are written.
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from out_file import out_file, save


def longest_prefix(folder, model):
    index = {}
    for path in sorted(folder.rglob("*.safetensors")):
        with path.open("rb") as stream:
            length = int.from_bytes(stream.read(8), "little")
            if not 0 < length <= 8 * 1024**2:
                continue
            metadata = json.loads(stream.read(length)).get("__metadata__", {})
        if metadata.get("model_name") != model or metadata.get("block_hash") != path.stem:
            continue
        index[path.stem] = (path, metadata.get("parent_hash"), int(metadata["token_count"]))
    best = 0
    result = []
    for key in sorted(index.keys() - {parent for _, parent, _ in index.values()}):
        seen = set()
        tokens = 0
        chain = []
        while key in index and key not in seen:
            seen.add(key)
            path, key, count = index[key]
            chain.append((path, path.stat().st_size))
            tokens += count
        if not key and tokens > best:
            best = tokens
            result = chain[::-1]
    if not result:
        raise ValueError("No complete prefix for this model")
    return best, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--model", default="glimmer15")
    parser.add_argument("--out", type=out_file, required=True)
    args = parser.parse_args()
    from omlx.cache.paged_ssd_cache import PagedSSDCacheManager

    tokens, files = longest_prefix(args.folder, args.model)
    report = {"tokens": tokens, "blocks": len(files), "stored_bytes": sum(size for _, size in files)}
    start = time.perf_counter()
    count, read = PagedSSDCacheManager.warm_files(files, threading.Event())
    report["seconds"] = round(time.perf_counter() - start, 4)
    report["read_bytes"] = read
    if count != len(files) or not 0 < read <= report["stored_bytes"]:
        raise RuntimeError("Incomplete SSD prefetch")
    print(report)
    save(report, args.out)


if __name__ == "__main__":
    main()
