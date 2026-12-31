"""Identify a frozen Q24 language model before choosing a runtime or a GPU.

Hash raw tensor bytes in physical order, then sort the small dictionary.
The CUDA export renames the language module, omits vision and may store
packed uint32 words in int32 containers. None of these changes the bits.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def language_name(name):
    if name.startswith("model.language_model."):
        return "language_model.model." + name.removeprefix("model.language_model.")
    if name.startswith("lm_head."):
        return "language_model." + name
    return name


def language_digest(directory):
    root = Path(directory).resolve()
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    expected = {
        name for name in index if language_name(name).startswith("language_model.")
    }
    seen = {}
    for filename in sorted({index[k] for k in expected}):
        path = (root / filename).resolve()
        if path.parent != root or path.suffix != ".safetensors":
            raise ValueError("invalid shard path")
        with path.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            if not 1 <= size <= 100_000_000:
                raise ValueError("bad safetensors header length")
            header = json.loads(stream.read(size))
            for name in sorted(
                (k for k in expected if index[k] == filename),
                key=lambda k: header[k]["data_offsets"][0],
            ):
                field = header[name]
                start, end = field["data_offsets"]
                key = language_name(name)
                if key in seen or not 0 <= start < end:
                    raise ValueError(f"duplicate or malformed tensor {key}")
                stream.seek(8 + size + start)
                h = hashlib.sha256()
                remaining = end - start
                while remaining:
                    chunk = stream.read(min(remaining, 8 << 20))
                    if not chunk:
                        raise ValueError(f"truncated tensor {key}")
                    remaining -= len(chunk)
                    h.update(chunk)
                dtype = field["dtype"]
                seen[key] = (
                    "U32" if dtype == "I32" else dtype,
                    field["shape"],
                    h.hexdigest(),
                )
    if not seen:
        raise ValueError("no language tensors found")
    payload = json.dumps(seen, sort_keys=True, separators=(",", ":")).encode()
    return {"tensors": len(seen), "sha256": hashlib.sha256(payload).hexdigest()}


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    print(json.dumps(language_digest(p.parse_args().directory)))
