"""Verify the published runtime files and discard their read-ahead on unified memory."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

QUANT = "Avifenesh/DeepSeek-V4.1-Flash-1214-EXL3-2.8bpw"
UPSTREAM = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
ENGRAM = {"model-00047-of-00048.safetensors", "model-00048-of-00048.safetensors"}


def identity(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def runtime_files():
    manifest = Path(__file__).with_name("checkpoint.sha256").read_bytes()
    if (
        hashlib.sha256(manifest).hexdigest()
        != "fc9be921a3438aacda939472159c67603db303776bf4d0bbd8a3c9159be40276"
    ):
        raise ValueError("wrong 1214 manifest")
    return {s[66:]: s[:64] for s in manifest.decode().splitlines() if not s.endswith("  README.md")}


def download(root, files):
    """Fetch only missing files. Never replace an existing shard or follow a link outside the model."""
    missing = set()
    present = 0
    for name in files:
        path = root / name
        if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
            raise ValueError(f"{path}: use real files under --model")
        if path.is_file():
            present += path.stat().st_size
        else:
            missing.add(name)
    if not missing:
        print(f"All runtime files present in {root}; skipping download.")
        return
    if not shutil.which("hf"):
        raise RuntimeError("Install the Hugging Face CLI (hf) on each Spark and make it available over SSH.")
    root.mkdir(parents=True, exist_ok=True)
    needed = max(0, 406_750_004_094 - present)
    if shutil.disk_usage(root).free < needed:
        raise RuntimeError(f"{root}: need {needed / 1e9:.1f} GB for missing files, plus cache space")
    for repo, revision, names in (
        (QUANT, "a3b1cfea181a49f459b0a7874b98cb1a94837472", missing - ENGRAM),
        (UPSTREAM, "8108c1f477ea07125394e8be834696f6f9b13cfe", missing & ENGRAM),
    ):
        if names:
            print(f"Downloading {len(names)} files from {repo} to {root}", flush=True)
            subprocess.run(
                ["hf", "download", repo, *sorted(names), "--revision", revision, "--local-dir", root],
                check=True,
            )


def main(root, cache, fetch=False):
    files = runtime_files()
    tensors = {n for n in files if n.endswith(".safetensors")}
    extra = {p.name for p in root.glob("*.safetensors")} - tensors
    if extra:
        raise ValueError(f"{root}: unexpected shard {min(extra)}; use a clean 1214 --model directory")
    if fetch:
        download(root, files)
    missing = [n for n in files if not (root / n).is_file()]
    if missing:
        raise ValueError(
            f"{root}: missing {len(missing)} files including {missing[0]}. "
            "Set --model to the directory on both Sparks or run launch with --download."
        )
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
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3:] == ["--download"])
