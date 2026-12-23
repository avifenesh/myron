"""Packed pre-tokenized rows for Tether teachers: billions of tokens without Python lists in RAM.

A shard is three files next to each other:
  NAME.tok   uint32 token ids, all rows concatenated
  NAME.msk   uint8  1 where a position is a target (assistant reply, or text after the first tokens)
  NAME.idx   JSON lines are too slow at this scale: int64 [n, 4] = offset, length, domain code, turns,
             stored as .npy
  NAME.json  {"domains": [...], "rows": n, "tokens": t, "source": ..., "split": ...}
Readers memory-map the token and mask files, so a row costs a view, not a copy.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np


class PackedWriter:
    def __init__(self, path_stem: str | Path, *, source: str = "", split: str = "train"):
        self.stem = Path(path_stem)
        self.stem.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = {ext: Path(str(self.stem) + f".{ext}.part") for ext in ("tok", "msk")}
        self.f_tok = open(self.tmp["tok"], "wb")  # noqa: SIM115 - open until close()
        self.f_msk = open(self.tmp["msk"], "wb")  # noqa: SIM115 - open until close()
        self.rows: list[tuple[int, int, int, int]] = []
        self.domains: list[str] = []
        self.dom_code: dict[str, int] = {}
        self.off = 0
        self.source, self.split = source, split
        self.tokens = 0
        self.targets = 0

    def add(self, ids, mask, domain: str, turns: int = 1) -> None:
        ids = np.asarray(ids, dtype=np.uint32)
        msk = np.asarray(mask, dtype=np.uint8)
        assert ids.shape == msk.shape
        code = self.dom_code.setdefault(domain, len(self.dom_code))
        if code == len(self.domains):
            self.domains.append(domain)
        self.f_tok.write(ids.tobytes())
        self.f_msk.write(msk.tobytes())
        self.rows.append((self.off, len(ids), code, int(turns)))
        self.off += len(ids)
        self.tokens += len(ids)
        self.targets += int(msk.sum())

    def close(self) -> dict[str, Any]:
        self.f_tok.close()
        self.f_msk.close()
        idx = np.asarray(self.rows, dtype=np.int64).reshape(-1, 4)
        np.save(str(self.stem) + ".idx.npy", idx)
        os.replace(self.tmp["tok"], str(self.stem) + ".tok")
        os.replace(self.tmp["msk"], str(self.stem) + ".msk")
        head = {"domains": self.domains, "rows": len(self.rows), "tokens": self.tokens, "targets": self.targets,
                "source": self.source, "split": self.split}
        Path(str(self.stem) + ".json").write_text(json.dumps(head))
        return head


def read_packed(path_stem: str | Path) -> Iterator[tuple[np.ndarray, np.ndarray, str, int]]:
    """Rows of one shard as (ids view, mask view, domain, turns)."""
    stem = str(path_stem)
    head = json.loads(Path(stem + ".json").read_text())
    tok = np.memmap(stem + ".tok", dtype=np.uint32, mode="r")
    msk = np.memmap(stem + ".msk", dtype=np.uint8, mode="r")
    idx = np.load(stem + ".idx.npy")
    doms = head["domains"]
    for off, ln, code, turns in idx:
        yield tok[off : off + ln], msk[off : off + ln], doms[code], int(turns)


def shard_stems(glob_pat: str) -> list[str]:
    import glob

    return sorted(p[: -len(".json")] for p in glob.glob(glob_pat) if p.endswith(".json") and Path(p[:-5] + ".tok").is_file())


def select_shards(stems: list[str], island: int, islands: int) -> list[str]:
    """Shard k belongs to island k % islands (shards are numbered by their position in the sorted list)."""
    return [s for i, s in enumerate(stems) if islands <= 1 or i % islands == island]


def _raise_fd_limit() -> None:
    """Each shard keeps two memory maps open (tokens, masks); hundreds of shards pass the usual 1024."""
    try:
        import resource

        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = hard if hard != resource.RLIM_INFINITY else 1 << 16
        if soft < want:
            resource.setrlimit(resource.RLIMIT_NOFILE, (want, hard))
    except (ImportError, ValueError, OSError):
        pass


def load_packed_rows(glob_pat: str, *, island: int = 0, islands: int = 1, max_len: int = 0) -> list[tuple[Any, Any, str, int]]:
    _raise_fd_limit()
    rows = []
    for stem in select_shards(shard_stems(glob_pat), island, islands):
        for ids, msk, dom, turns in read_packed(stem):
            if max_len and len(ids) > max_len:
                ids, msk = ids[:max_len], msk[:max_len]
            rows.append((ids, msk, dom, turns))
    return rows
