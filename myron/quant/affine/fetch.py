"""Download exactly one frozen A100 classifier pack, pinned by its file inventory."""

import argparse
import json
from pathlib import Path
import shutil

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from .checkpoint import FORMAT, filenames
from .qwen import SOURCES, sha256


PACKS = {
    "q4": ("Avifenesh/Qwen4-35B-A3B-drinkme-W8-QLoRA",
           "acd15c455b8dac97ebfb17fbba403752c5147633ee8d36c44aad1cfb0430f659"),
    "q38": ("Avifenesh/Qwen3.8-27B-drinkme-W8-QLoRA",
            "57c4cba0b01e2b380b8c3209ead207689e4237b4c74909638bdbff9a8220eb07"),
}


def fetch(name, root):
    repo, expected = PACKS[name]
    revision = HfApi().model_info(repo).sha
    lock = Path(hf_hub_download(repo, "drinkme.json", revision=revision))
    if sha256(lock) != expected:
        raise ValueError("Unexpected weight manifest. Check the drinkme recipe revision.")
    info = json.loads(lock.read_bytes())
    if (info["model"] != name or info["revision"] != SOURCES[name].revision or info["profile"] != "a100"
            or info["format"] != FORMAT or set(info["files"]) != set(filenames(name))):
        raise ValueError("Wrong source or weight layout")
    saved = root / "drinkme.json"
    if saved.exists() and sha256(saved) != expected:
        raise ValueError("Destination already contains a different model")
    root.mkdir(exist_ok=True, parents=True)
    needed = sum(row["bytes"] for key, row in info["files"].items()
                 if not (root / key).is_file() or (root / key).stat().st_size != row["bytes"])
    print(f"Fetching {repo}@{revision}; up to {needed / 2**30:.2f} GiB", flush=True)
    if shutil.disk_usage(root).free < needed:
        raise OSError("Not enough local space for the checkpoint")
    snapshot_download(repo, revision=revision, local_dir=root,
                      allow_patterns=list(info["files"]) + ["drinkme.json"], max_workers=4)
    if sha256(saved) != expected:
        raise ValueError("Downloaded manifest changed")
    print(f"Ready at {root}. The training loader verifies each tensor file before use.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=PACKS)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    fetch(args.model, args.out)
