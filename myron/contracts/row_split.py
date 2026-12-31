"""Which rows a run holds out for validation, and the record of them that every checkpoint keeps.

A run that starts from a checkpoint reads in the record which rows the weights have seen, and holds out others. A row is
known by a digest of its conversation, so neither its place in the corpus nor the tokenizer matters.
"""

from __future__ import annotations

import hashlib
import io
import os
import shlex
from collections import Counter
from collections.abc import Hashable, Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, field, fields, replace
from pathlib import Path

import numpy as np

SPLIT_FILE = "row_split.npz"
UNKNOWN_START = "?"
# A run may hold out this many of the rows that are new to its start checkpoint, however few there are.
FEW_ROWS = 24


def digest(*parts: bytes) -> int:
    """The first 8 bytes of the SHA-1 of `parts`, as a number."""
    h = hashlib.sha1(usedforsecurity=False)
    for part in parts:
        h.update(len(part).to_bytes(8, "little"))
        h.update(part)
    return int.from_bytes(h.digest()[:8], "big")


def shares(n: int, sizes: Mapping[Hashable, int], most: Mapping[Hashable, int]) -> dict[Hashable, int]:
    """`n` rows shared out over the strata in proportion to their sizes, to none more than its `most`.

    Each stratum gets a row before any gets a second.
    """
    out = dict.fromkeys(sizes, 0)
    for _ in range(min(n, sum(most[s] for s in sizes))):
        out[max((s for s in sizes if out[s] < most[s]), key=lambda s: (not out[s], sizes[s] / (2 * out[s] + 1)))] += 1
    return out


def hold_out(rows: Sequence[tuple[int, Hashable, Hashable]], want: Mapping[Hashable, int], own: Set[int] = frozenset(),
             seen: Set[int] = frozenset()) -> set[int]:
    """The groups to hold out of `rows`, which gives the group, the part and the domain of every row.

    `want` is the number of rows to hold out of each part, and each domain in it gives its share of them. The domain gives
    whole groups until it has given that many rows: first those in `own`, the held-out groups of the start checkpoint,
    then the ones with the smallest digests. A group belongs to the part and the domain of its first row. Nothing in
    `seen` is held out, and one group of each domain always trains.

    Groups that are new to the start checkpoint are there to be trained on. So they give no more of all wanted rows than
    their share of the corpus, or FEW_ROWS where that is less. Where rows are missing, the other groups in `own` give
    them, whatever their stratum: on the corpus of the start checkpoint a run keeps its validation rows.
    """
    size = Counter(group for group, _, _ in rows)
    stratum: dict[int, tuple[Hashable, Hashable]] = {}
    for group, part, domain in rows:
        stratum.setdefault(group, (part, domain))
    strata: dict[tuple[Hashable, Hashable], list[int]] = {}
    for group in sorted(size):
        strata.setdefault(stratum[group], []).append(group)
    free = {s: [g for g in (groups[:-1] if seen.isdisjoint(groups) else groups) if g not in seen]
            for s, groups in strata.items()}
    n_rows, n_free = ({s: sum(size[g] for g in groups) for s, groups in x.items()} for x in (strata, free))
    share: dict[tuple[Hashable, Hashable], int] = {}
    for part, n in want.items():
        share |= shares(n, {s: n_rows[s] for s in strata if s[0] == part}, n_free)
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
    new: dict[tuple[Hashable, Hashable], list[int]] = {}
    missing: dict[tuple[Hashable, Hashable], int] = {}
    for s, groups in free.items():
        new[s] = [g for g in groups if g not in own]
        old = [g for g in groups if g in own]
        kept += old
        missing[s] = min(take(old, share[s]), sum(size[g] for g in new[s]))
    n_new = sum(n for g, n in size.items() if g not in seen and g not in own)
    most = max(FEW_ROWS, round(sum(want.values()) * n_new / max(1, len(rows))))
    if sum(missing.values()) > most:
        missing = shares(most, {s: n for s, n in missing.items() if n}, missing)
    for s, n in missing.items():
        take(new[s], n)
    take([g for g in kept if g not in held], sum(want.values()) - sum(size[g] for g in held))
    return held


def _digests(rows: Iterable[int]) -> np.ndarray:
    return np.array(sorted(set(rows)), dtype=np.uint64)


def short_name(directory: str | Path) -> str:
    """The last two names in its path, or one for a directory right in the home directory.

    A record stays with a checkpoint that is published, and should not name an account.
    """
    path = Path(os.path.abspath(directory))
    return str(Path(*path.parts[-1 if path.parent == Path(os.path.expanduser("~")) else -2:]))


@dataclass
class RowSplit:
    """The rows behind a checkpoint, as digests of their conversations. A run from scratch starts from an empty record.

    validation: the conversations the run was validated on.
    trained: the conversations its weights have seen, in this run and in the runs before it.
    gap: why rows can be missing from `trained`, or "".
    start: the short name of the checkpoint the run started from, "" for a run from scratch, or UNKNOWN_START for a run
        that began before there was a record.
    by_position: Tether holds rows out by their place in the shuffled corpus, as in every run before 2026-12-31. That
        is for such a run when it is resumed, and for a run that starts from a checkpoint without a record: on the same
        corpus and with the same options it is then validated on the rows that the checkpoint was validated on.
    both_sides: a conversation can have one row in the validation rows and others in the corpus. Runs before 2026-12-31
        trained on those, and Tether goes on with them when such a run is resumed.
    """

    validation: np.ndarray = field(default_factory=lambda: _digests(()))
    trained: np.ndarray = field(default_factory=lambda: _digests(()))
    gap: str = ""
    start: str = ""
    by_position: bool = False
    both_sides: bool = False

    @property
    def origin(self) -> str:
        return {"": "from scratch", UNKNOWN_START: "from an unknown start"}.get(self.start, f"from {self.start}")

    @property
    def missing(self) -> str:
        """Why a run from this start can validate on rows that its weights have seen, and which commands help."""
        if self.by_position:  # the start has no record
            return f"{self.start} has no {SPLIT_FILE}. If this trainer made it, repeat its first command with --record-split"
        return (f"the {SPLIT_FILE} of {self.start} can miss some, because {self.gap}. If this trainer made that one, repeat "
                "its first command with --record-split, then that of each run since")

    @classmethod
    def of_checkpoint(cls, directory: str | Path, made: Iterable[Path] | None = None) -> RowSplit:
        """The record in a checkpoint directory, for a run that starts from its weights.

        --record-split passes the checkpoints that the run has `made`. The start can be deleted by then. When it is newer
        than one of them, another run can have replaced it, and its record is not used.
        """
        path, start, weights = Path(directory) / SPLIT_FILE, short_name(directory), Path(directory) / "model.safetensors"
        if made is None and not weights.is_file():
            raise FileNotFoundError(f"{directory} has no model.safetensors to start from")
        if not path.is_file():
            return cls(gap=f"{start} had no {SPLIT_FILE}", start=start, by_position=True)
        if weights.is_file() and (first := made_before(weights, made or ())):
            print(f"{directory} is newer than {first}, so another run can have replaced it since, and its {SPLIT_FILE} is not "
                  "used. If it is a copy of the weights that the run began from, repeat this command after\n"
                  f"  touch -r {shlex.quote(str(first / 'model.safetensors'))} {shlex.quote(str(weights))}")
            return cls(gap=f"{start} was written after it", start=start, by_position=True)
        return replace(cls.from_bytes(path.read_bytes()), start=start, by_position=False, both_sides=False)

    def with_run(self, validation: Iterable[int], trained: Iterable[int]) -> RowSplit:
        """The record of a run that starts from these weights and trains on `trained`."""
        return replace(self, validation=_digests(validation), trained=_digests({*self.trained.tolist(), *trained}))

    def completed(self, directory: Path) -> RowSplit:
        """This record from the training state of an interrupted run, or the one beside the state in `directory` when
        --record-split has closed the gap since."""
        path = directory / SPLIT_FILE
        if self.gap and path.is_file():
            recorded = RowSplit.from_bytes(path.read_bytes())
            if not self.validation.size or np.array_equal(recorded.validation, self.validation):
                return recorded
        return self

    def to_bytes(self) -> bytes:
        out = io.BytesIO()
        np.savez(out, **{f.name: getattr(self, f.name) for f in fields(self)})
        return out.getvalue()

    @classmethod
    def from_bytes(cls, raw: bytes) -> RowSplit:
        with np.load(io.BytesIO(raw)) as f:
            return cls(f["validation"], f["trained"], str(f["gap"]), str(f["start"]), bool(f["by_position"]),
                       bool(f["both_sides"]))

    def save(self, directory: Path) -> None:
        tmp = directory / f".{SPLIT_FILE}.tmp-{os.getpid()}"
        tmp.write_bytes(self.to_bytes())
        os.replace(tmp, directory / SPLIT_FILE)


def made_before(file: Path, made: Iterable[Path]) -> Path | None:
    """The first of the checkpoints that a run has `made`, when it is older than `file` from the start of that run. Another
    run can have written the file since."""
    times = {d: (d / "model.safetensors").stat().st_mtime for d in made}
    first = min(times, key=times.__getitem__, default=None)
    own = any((d / file.name).is_file() and file.samefile(d / file.name) for d in times)
    return first if first and not own and file.stat().st_mtime > times[first] else None


def unfinished_records(out: Path, names: Sequence[str]) -> dict[Path, RowSplit | None]:
    """The checkpoints that a run left in `out` without a record (None), or with one that has a gap.

    The trainer writes them under `names`. One with another name is a copy, and can be from an earlier run.
    """
    found = [d for d in (out, *sorted(out.glob("*"))) if (d / "model.safetensors").is_file()]
    if not found:
        raise FileNotFoundError(f"{out} has no checkpoint (a directory with model.safetensors) to write {SPLIT_FILE} to")
    unfinished: dict[Path, RowSplit | None] = {}
    for d in found:
        old = RowSplit.from_bytes((d / SPLIT_FILE).read_bytes()) if (d / SPLIT_FILE).is_file() else None
        if old is not None and not old.gap:
            print(f"{d} has a {SPLIT_FILE} already")
        elif d != out and d.name not in names:
            print(f"{d} is left out: the trainer writes only {', '.join(names)}. To record it, move those away, give it one "
                  "of these names and repeat the command of its run")
        else:
            unfinished[d] = old
    return unfinished


def record_run(unfinished: Mapping[Path, RowSplit | None], split: RowSplit, trained: Set[int]) -> None:
    """Write `split`, the record of a finished run that trained on `trained`, into its `unfinished_records`.

    One that has a record already has to be from the same run: with these validation rows and training rows, and from
    the same start checkpoint. Otherwise nothing is written.
    """
    for d, old in unfinished.items():
        if old is None:
            continue
        if old.start not in (split.start, UNKNOWN_START):
            hint, began = "", d.parent / Path(old.start).name
            if old.start == short_name(began) and unfinished.get(began):
                hint = ". It replaced the checkpoint that it began from, so the rows of that one stay unknown"
            elif old.both_sides:  # it was written by such a command, from the start named there
                hint = f". If this is the right command, delete {d / SPLIT_FILE} and repeat it"
            raise ValueError(f"the run that made {d} began {old.origin}, and this command begins {split.origin}{hint}")
        if not np.array_equal(old.validation, split.validation) or not trained <= set(old.trained.tolist()):
            raise ValueError(f"the run that made {d} had other rows than this command, by its {SPLIT_FILE}")
    for d, old in unfinished.items():
        seen = split.trained if old is None else _digests({*old.trained.tolist(), *split.trained.tolist()})
        record = replace(split, trained=seen)
        record.save(d)
        print(f"wrote {d / SPLIT_FILE} for a run that began {record.origin}: trained on {len(record.trained)} "
              f"conversations, validated on {len(record.validation)}"
              + (f". There can be others, because {record.gap}" if record.gap else ""))
