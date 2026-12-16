"""Verify the published runtime files and discard their read-ahead on unified memory."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path


def identity(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def main(root, cache):
    manifest = Path(__file__).with_name("checkpoint.sha256").read_bytes()
    if (
        hashlib.sha256(manifest).hexdigest()
        != "fc9be921a3438aacda939472159c67603db303776bf4d0bbd8a3c9159be40276"
    ):
        raise ValueError("wrong 1214 manifest")
    files = {s[66:]: s[:64] for s in manifest.decode().splitlines() if not s.endswith("  README.md")}
    tensors = {n for n in files if n.endswith(".safetensors")}
    if {p.name for p in root.glob("*.safetensors")} != tensors:
        raise ValueError("unexpected or missing safetensors shards; use a clean 1214 --local-dir")
    receipt = cache / "verified.json"
    saved = json.loads(receipt.read_text()) if receipt.is_file() else {}
    verified = {}
    for name, digest in files.items():
        path = root / name
        if not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
            raise ValueError(f"{name}: download the snapshot with --local-dir, not external symlinks")
        record = [digest, identity(path)]
        if name not in tensors or saved.get(name) != record:
            result = subprocess.check_output(["sha256sum", path], text=True)
            if result.split()[0] != digest or record[1] != identity(path):
                raise ValueError(f"{name}: SHA-256 mismatch or file changed while hashing")
        if name in tensors:
            with path.open("rb") as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        verified[name] = record
    index = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    if set(index.values()) != tensors:
        raise ValueError("checkpoint and index disagree")
    for layer, shard in ((1, 47), (14, 48)):
        name = f"model-{shard:05d}-of-00048.safetensors"
        for kind in ("weight", "scale"):
            if index[f"layers.{layer}.engram.embed.{kind}"] != name:
                raise ValueError(f"wrong Engram mapping at layer {layer}")
        print(f"Engram layer {layer}: {name} {files[name]}", flush=True)
    tmp = receipt.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(verified))
    tmp.replace(receipt)
    print(f"1214: {len(verified)} verified entries including {len(tensors)} weight shards")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
