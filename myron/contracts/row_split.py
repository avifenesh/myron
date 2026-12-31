"""Which rows a run holds out for validation, and the record of them that every checkpoint keeps.

A run that starts from a checkpoint reads in the record which rows the weights have seen, and holds out others. A row is
known by a digest of its conversation, so neither its place in the corpus nor the tokenizer matters.
"""

from __future__ import annotations

import hashlib
import io
import os
from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SPLIT_FILE = "row_split.npz"
# A run may hold out this many of the rows that are new to its start checkpoint, however few there are.
FEW_ROWS = 24


def digest(*parts: bytes) -> int:
    """The first 8 bytes of the SHA-1 of `parts`, as a number."""
    h = hashlib.sha1(usedforsecurity=False)
    for part in parts:
        h.update(len(part).to_bytes(8, "little"))
        h.update(part)
    return int.from_bytes(h.digest()[:8], "big")


def shares(n: int, sizes: Mapping[Hashable, int]) -> dict[Hashable, int]:
    """`n` rows shared out over the strata in proportion to their sizes. Each one gets a row before any gets a second."""
    out = dict.fromkeys(sizes, 0)
    for _ in range(n if sizes else 0):
        out[max(sizes, key=lambda s: (not out[s], sizes[s] / (2 * out[s] + 1)))] += 1
    return out


def hold_out(rows: Sequence[tuple[int, Hashable]], want: Mapping[Hashable, int], own: Set[int] = frozenset(),
             seen: Set[int] = frozenset()) -> set[int]:
    """The groups to hold out of `rows`, which gives the group and the stratum of every row.

    Each stratum gives whole groups until it has given `want` rows: first those in `own`, the held-out groups of the
    start checkpoint, then the ones with the smallest digests. A group belongs to the stratum of its first row. Nothing
    in `seen` is held out, and one group of each stratum always trains.

    Groups that are new to the start checkpoint are there to be trained on. So they give no more of all wanted rows than
    their share of the corpus, or FEW_ROWS where that is less. Where rows are missing, the other groups in `own` give
    them, whatever their stratum: on the corpus of the start checkpoint a run keeps its validation rows.
    """
    size = Counter(group for group, _ in rows)
    stratum: dict[int, Hashable] = {}
    for group, s in rows:
        stratum.setdefault(group, s)
    strata: dict[Hashable, list[int]] = {}
    for group in sorted(size):
        strata.setdefault(stratum[group], []).append(group)
    held: set[int] = set()

    def take(groups: list[int], n: int) -> int:
        """Hold out groups until they make up n rows. Returns how many rows are missing."""
        for group in groups:
            if n <= 0:
                break
            held.add(group)
            n -= size[group]
        return max(0, n)

    kept: list[int] = []
    new: dict[Hashable, list[int]] = {}
    missing: dict[Hashable, int] = {}
    for s, groups in strata.items():
        free = [g for g in (groups[:-1] if seen.isdisjoint(groups) else groups) if g not in seen]
        new[s] = [g for g in free if g not in own]
        old = [g for g in free if g in own]
        kept += old
        missing[s] = min(take(old, want.get(s, 0)), sum(size[g] for g in new[s]))
    n_new = sum(n for g, n in size.items() if g not in seen and g not in own)
    most = max(FEW_ROWS, round(sum(want.values()) * n_new / max(1, len(rows))))
    if sum(missing.values()) > most:
        missing = shares(most, {s: n for s, n in missing.items() if n})
    for s, n in missing.items():
        take(new[s], n)
    take([g for g in kept if g not in held], sum(want.values()) - sum(size[g] for g in held))
    return held


def _digests(rows: Iterable[int]) -> np.ndarray:
    return np.array(sorted(set(rows)), dtype=np.uint64)


@dataclass
class RowSplit:
    """The rows behind a checkpoint, as digests of their conversations. A run from scratch starts from an empty record.

    validation: the conversations the run was validated on.
    trained: the conversations its weights have seen, in this run and in the runs before it.
    gap: why rows can be missing from `trained`, or "".
    by_position: Tether holds rows out by their place in the shuffled corpus, as in every run before 2026-12-31. That
        is for such a run when it is resumed, and for a run that starts from a checkpoint without a record: on the same
        corpus and with the same options it is then validated on the rows that the checkpoint was validated on.
    """

    validation: np.ndarray = field(default_factory=lambda: _digests(()))
    trained: np.ndarray = field(default_factory=lambda: _digests(()))
    gap: str = ""
    by_position: bool = False

    @classmethod
    def of_checkpoint(cls, directory: str | Path) -> RowSplit:
        """The record in a checkpoint directory, for a run that starts from its weights."""
        path = Path(directory) / SPLIT_FILE
        if not path.is_file():
            return cls(gap=f"{directory} has no {SPLIT_FILE}", by_position=True)
        split = cls.from_bytes(path.read_bytes())
        split.by_position = False
        return split

    def with_run(self, validation: Iterable[int], trained: Iterable[int]) -> RowSplit:
        """The record of a run that starts from these weights and trains on `trained`."""
        return RowSplit(_digests(validation), _digests({*self.trained.tolist(), *trained}), self.gap, self.by_position)

    def to_bytes(self) -> bytes:
        out = io.BytesIO()
        np.savez(out, validation=self.validation, trained=self.trained, gap=self.gap, by_position=self.by_position)
        return out.getvalue()

    @classmethod
    def from_bytes(cls, raw: bytes) -> RowSplit:
        with np.load(io.BytesIO(raw)) as f:
            return cls(f["validation"], f["trained"], str(f["gap"]), bool(f["by_position"]))

    def save(self, directory: Path) -> None:
        tmp = directory / f".{SPLIT_FILE}.tmp-{os.getpid()}"
        tmp.write_bytes(self.to_bytes())
        os.replace(tmp, directory / SPLIT_FILE)

    def save_to_earlier_run(self, out: Path) -> None:
        """Write the record into the checkpoints of a finished run that have none."""
        checkpoints = [d for d in (out, *sorted(out.glob("*"))) if (d / "model.safetensors").is_file()]
        if not checkpoints:
            raise FileNotFoundError(f"{out} has no checkpoint (a directory with model.safetensors) to write {SPLIT_FILE} to")
        for d in checkpoints:
            if (d / SPLIT_FILE).is_file():
                print(f"{d} has a {SPLIT_FILE} already")
            else:
                self.save(d)
                print(f"wrote {d / SPLIT_FILE}: trained on {len(self.trained)} conversations, validated on {len(self.validation)}")
