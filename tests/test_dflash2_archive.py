"""A Q24 row is a history, not a new label for every previous turn."""

import hashlib

import numpy as np
import pytest

from myron.dflash2.glimmer.data import Archive, fingerprint

pa = pytest.importorskip("pyarrow")
pq = pytest.importorskip("pyarrow.parquet")


def row(group, prompt, reply, **overrides):
    r = {
        "train_eligible": True,
        "split_reason": "train",
        "sha": hashlib.sha256(group.encode()).hexdigest(),
        "finish": "stop",
        "source_model": "meta-models/Muse-Glimmer-1.5-30B",
        "teacher_quant": "oq4e-c435-g64-vl",
        "bits": 4,
        "group_size": 64,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
        "sampling_mode": "sample",
        "turn": 1,
        "thinking_level": "high",
        "domain": "code",
        "used_for_1b": True,
        "prompt_tokens": len(prompt),
        "response_tokens": len(reply),
        "sequence_tokens": len(prompt) + len(reply),
    }
    for key, tokens in (("prompt", prompt), ("response", reply)):
        r[key + "_ids"] = tokens
        r[key + "_sha256"] = hashlib.sha256(
            np.array(tokens, "<i4").tobytes()
        ).hexdigest()
    return dict(r, **overrides)


def write(directory, rows, name="part-000-base.parquet"):
    pq.write_table(pa.Table.from_pylist(rows), directory / name, row_group_size=1)


def test_shards_are_not_read_with_the_vulnerable_brotli_decoder(tmp_path, monkeypatch):
    write(tmp_path, [row("a", [1], [3]), row("b", [2], [4])])
    monkeypatch.setattr(pa, "cpp_version_info", (26, 0, 0))
    with pytest.raises(ImportError, match="CVE-2026-111497"):
        Archive(tmp_path, vocab=10, holdout=1, seed=3)


def test_replay_uses_exact_ids_and_groups_leakage_across_shards(tmp_path):
    x = row("a", [1], [3, 4])
    write(tmp_path, [x, row("b", [1], [2]), row("c", [4], [2, 1])])
    write(tmp_path, [row("b", [1, 2], [8]), x], "part-001-parquet.parquet")
    d = Archive(tmp_path, vocab=10, holdout=1, seed=3)
    train, valid = list(d.epoch(0)), list(d.validation())
    assert len(train) + len(valid) == 4
    assert d.counts["duplicates"] == 1
    assert len({r.group for r in train}) == len({r.group for r in valid}) == 1
    assert {r.group for r in train}.isdisjoint(r.group for r in valid)
    assert any(r.ids.tolist() == [1, 2, 8] and r.p0 == 2 for r in train + valid)
    assert [r.key for r in train] == [r.key for r in d.epoch(0)]
    assert d.digest == Archive(tmp_path, vocab=10, holdout=1, seed=3).digest
    assert fingerprint(np.array([1, 2])) == row("b", [1, 2], [8])["prompt_sha256"]


@pytest.mark.parametrize(
    "fields",
    [
        {"never_train": True},
        {"role": "validation"},
        {"split_reason": "linked_prompt_group"},
        {"split_reason": "fit48_conversation"},
        {"train_eligible": False},
    ],
)
def test_excluded_rows_abort_before_optimization(tmp_path, fields):
    write(tmp_path, [row("a", [1], [2], **fields)])
    with pytest.raises(PermissionError):
        Archive(tmp_path, vocab=10, holdout=0, seed=5)


def test_protected_parent_and_symlink(tmp_path):
    p = tmp_path / "blocked"
    p.mkdir()
    (p / "NEVER-TRAIN.txt").touch()
    write(p, [row("a", [1], [2])])
    (tmp_path / "part-000.parquet").symlink_to(p / "part-000-base.parquet")
    with pytest.raises(PermissionError):
        Archive(tmp_path, vocab=10, holdout=0, seed=1)


@pytest.mark.parametrize(
    "change",
    [
        {"group_size": 128},
        {"top_k": 20},
        {"sampling_mode": "greedy"},
        {"response_sha256": "bad"},
        {"prompt_tokens": 0},
        {"finish": "length"},
        {"sha": None},
    ],
)
def test_corrupt_or_other_recipe(tmp_path, change):
    write(tmp_path, [row("a", [1], [2], **change)])
    with pytest.raises(ValueError):
        Archive(tmp_path, vocab=10, holdout=0, seed=8)


def test_no_silent_context_drop(tmp_path):
    write(tmp_path, [row("a", [2] * 65, [3] * 32)])
    d = Archive(tmp_path, vocab=10, holdout=0, seed=7)
    assert len(next(d.epoch(0)).ids) == 97
    with pytest.raises(ValueError, match="holdout"):
        Archive(tmp_path, vocab=10, holdout=1, seed=7)


def test_diverse_holdout_reserves_long_followups_and_domains_by_conversation(tmp_path):
    rows = [row(str(i), [i + 2], [1, 2], turn=0) for i in range(12)]
    rows += [
        row("a", [1, 2], [2, 3], domain="prose", turn=0),
        row("a", [3] * 33000, [3, 4], domain="prose", turn=1),
        row("b", [4, 5], [1, 2], domain="tool", turn=1),
    ]
    write(tmp_path, rows)
    a = Archive(tmp_path, vocab=16, holdout=3, seed=7, diverse=True)
    assert {x.domain for x in a.held} == {"code", "prose", "tool"}
    assert sum(x.p0 >= 32768 for x in a.held) == 1
    assert len(a.held) == 4 and len(a.train) == 11
    assert {x.group for x in a.held}.isdisjoint(x.group for x in a.train)
    b = Archive(tmp_path, vocab=16, holdout=3, seed=7, diverse=True)
    assert [x.key for x in a.held] == [x.key for x in b.held]
