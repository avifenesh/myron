"""Held-out rows that stay held out when a corpus grows, and the record of them that every checkpoint keeps.

Whether a row is held out follows from a digest of its tokens, not from its place in the corpus. The record in a
checkpoint names the rows its weights have seen, so that a run which starts from it does not validate on them.
"""

from __future__ import annotations

import hashlib
import io
import os
from collections import Counter
from collections.abc import Iterable, Set
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SPLIT_FILE = "row_split.npz"


def digest(*parts: bytes) -> int:
    """The first 8 bytes of the SHA-1 of `parts`, as a number."""
    h = hashlib.sha1(usedforsecurity=False)
    for part in parts:
        h.update(part)
    return int.from_bytes(h.digest()[:8], "big")


def row_digest(ids: list[int], mask: Iterable[bool] = ()) -> int:
    """Digest of a row's token ids and assistant mask."""
    return digest(np.asarray(ids, dtype="<i4").tobytes(), bytes(mask))


def hold_out(rows: Iterable[int], n: float, trained: Set[int] = frozenset()) -> set[int]:
    """The digests to hold out, given the digest of every row: the smallest ones, until they make up n rows.

    Equal rows stay together, and nothing in `trained` is held out. When rows are added and n stays the same, a row can
    leave the held-out set, but no row that was left to train enters it.
    """
    copies = Counter(rows)
    held: set[int] = set()
    taken = 0
    for d in sorted(copies.keys() - trained):
        if taken >= n:
            break
        held.add(d)
        taken += copies[d]
    return held


def _digests(rows: Iterable[int]) -> np.ndarray:
    return np.array(sorted(set(rows)), dtype=np.uint64)


@dataclass
class RowSplit:
    """The rows behind a checkpoint, as digests. A run from scratch starts from an empty record.

    validation: the rows the run is validated on.
    trained: the rows its weights have seen, in this run and in the runs before it, by the number of tokens the rows of
        a run were cut at (0: the digests do not depend on that).
    tokenization: names the tokenizer, template and code that made the token ids. Digests of other ones do not compare.
    gap: why rows can be missing from `trained`, or "".
    by_position: the split of an older run, which held rows out by their place in the shuffled corpus.
    """

    validation: np.ndarray = field(default_factory=lambda: _digests(()))
    trained: dict[int, np.ndarray] = field(default_factory=dict)
    tokenization: str = ""
    gap: str = ""
    by_position: bool = False

    @classmethod
    def of_checkpoint(cls, directory: str | Path, tokenization: str = "") -> RowSplit:
        """The record in a checkpoint directory, for a run that starts from its weights."""
        path = Path(directory) / SPLIT_FILE
        if not path.is_file():
            return cls(gap=f"{directory} has no {SPLIT_FILE}, so it is not known what it was trained on")
        split = cls.from_bytes(path.read_bytes())
        if not split.gap and split.tokenization != tokenization:
            split.gap = f"{directory} was trained with another tokenizer, chat template or tokenizing code"
        return split

    def seen(self, limit: int = 0) -> set[int]:
        """Rows in `trained` that were cut at `limit` tokens."""
        return set(self.trained[limit].tolist()) if limit in self.trained else set()

    def with_run(self, validation: Iterable[int], trained: Iterable[int], limit: int = 0, tokenization: str = "",
                 by_position: bool = False) -> RowSplit:
        """The record of a run that starts from these weights and trains on `trained`."""
        rows = {**self.trained, limit: _digests(self.seen(limit).union(trained))}
        return RowSplit(_digests(validation), rows, tokenization, self.gap, by_position)

    def to_bytes(self) -> bytes:
        out = io.BytesIO()
        np.savez(out, validation=self.validation, tokenization=self.tokenization, gap=self.gap,
                 by_position=self.by_position, **{f"trained_{n}": rows for n, rows in self.trained.items()})
        return out.getvalue()

    @classmethod
    def from_bytes(cls, raw: bytes) -> RowSplit:
        with np.load(io.BytesIO(raw)) as f:
            trained = {int(name.removeprefix("trained_")): f[name] for name in f.files if name.startswith("trained_")}
            return cls(f["validation"], trained, str(f["tokenization"]), str(f["gap"]), bool(f["by_position"]))

    def save(self, directory: Path) -> None:
        tmp = directory / f".{SPLIT_FILE}.tmp-{os.getpid()}"
        tmp.write_bytes(self.to_bytes())
        os.replace(tmp, directory / SPLIT_FILE)
