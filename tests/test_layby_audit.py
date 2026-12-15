"""Synthetic boundary cases for training input audits."""

import json

import pytest

from myron.cli import main, run_leak_audit, train_causal_lm
from myron.contracts import LeakageGuard
from myron.contracts.leak_guard import normalize_text, word_shingles


def _rows(path, *rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_attribution_threshold_unicode_and_short_matches():
    guard = LeakageGuard(shingle_k=3, min_shingle_matches=2)
    guard.register_held_out_text("one two three four five", group_id=0)
    result = guard.match_text("two three four x")
    assert not result.exact and not result.shingle_hit
    assert result.shared == word_shingles("two three four", 3) and result.total_shingles == 2
    assert guard.is_text_leaked("one two three four") == (False, True)
    assert guard.match_text("one two three four five").exact
    assert guard.audit_rows([{"group_id": 0}]).train_val_group_overlap == 1
    assert not guard.audit_rows([]).passed
    empty = guard.audit_rows([{"group_id": "a"}, {}, {"text": " "}])
    assert not empty.passed and empty.unauditable_rows == 2
    assert normalize_text("Café") == normalize_text("Cafe\u0301") != normalize_text("Cafe")
    assert normalize_text("שָׁלוֹם עולם") == normalize_text("שלום עולם")
    assert normalize_text("Straße") == normalize_text("STRASSE")
    for k in (-1, 0):
        with pytest.raises(ValueError):
            LeakageGuard(shingle_k=k)


def test_train_and_eval_multi_turn_both_directions(tmp_path):
    multi = {
        "messages": [
            {"role": "system", "content": "house style"},
            {"role": "user", "content": "earlier"},
            {"role": "assistant", "content": "answer"},
            {"role": "user", "content": "moon height"},
        ]
    }
    single = {"prompt": "Moon, height?"}
    for a, b in ((single, multi), (multi, single)):
        result = run_leak_audit([_rows(tmp_path / "a", a)], [_rows(tmp_path / "b", b)])
        assert not result.passed and result.exact_text_hits == 1
    guard = LeakageGuard()
    guard.register_held_out_text("moon height")
    assert not guard.audit_rows([multi]).passed
    clean = {
        "messages": [{"role": "user", "content": "earlier moon"}, {"role": "user", "content": "height other"}]
    }
    result = run_leak_audit([_rows(tmp_path / "a", clean)], [_rows(tmp_path / "b", multi)], shingle_k=3)
    assert result.passed


@pytest.mark.parametrize("col", ["response", "output", "answer", "reference", "reasoning_content", "chosen"])
def test_response_can_copy_a_heldout_task(tmp_path, col):
    trg = {"text": "How big is the moon?"}
    row = {"text": "Other prompt", col: trg["text"], "id": "sample"}
    receipt = run_leak_audit([_rows(tmp_path / "a", row)], [_rows(tmp_path / "b", trg)])
    assert receipt.exact_text_hits == 1 and not receipt.passed


def test_common_label_and_template_retained_but_long_answer_copy_blocked(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    frame = "Select one answer from these available choices"
    _rows(b, *[{"prompt": f"{frame} {i}", "response": "no"} for i in range(10)])
    _rows(a, {"prompt": f"{frame} train", "response": "no"})
    assert run_leak_audit([a], [b], shingle_k=4).passed
    _rows(a, {"prompt": f"{frame} 1"})
    assert not run_leak_audit([a], [b], shingle_k=4).passed
    _rows(b, {"prompt": "alpha", "response": "a long answer about astronomy"})
    _rows(
        a,
        {
            "prompt": "beta",
            "messages": [{"role": "assistant", "reasoning_content": "long answer about astronomy"}],
        },
    )
    assert run_leak_audit([a], [b], shingle_k=4).shingle_hits == 1


def test_row_counts_and_non_text_groups(tmp_path):
    a = _rows(
        tmp_path / "a",
        {"id": "same", "prompt": "one two three", "response": "one two three"},
        {"group_id": 0},
    )
    b = _rows(tmp_path / "b", {"id": "same", "prompt": "one two three"}, {"group_id": 0})
    r = run_leak_audit([a], [b], shingle_k=3)
    assert r.train_val_group_overlap == r.total_rows == 2
    assert r.exact_text_hits == r.shingle_hits == 1


def test_empty_unreadable_and_sealed_inputs(tmp_path, capsys):
    clean = _rows(tmp_path / "clean", {"prompt": "sample"})
    empty = _rows(tmp_path / "empty")
    with pytest.raises(ValueError):
        run_leak_audit([clean], [])
    with pytest.raises(ValueError):
        run_leak_audit([], [clean])
    with pytest.raises(ValueError):
        run_leak_audit([clean, empty], [clean])
    invalid = [
        empty,
        tmp_path / "missing",
        _rows(tmp_path / "x", {}),
        _rows(tmp_path / "y.jsonl.zst", {"prompt": "hidden"}),
    ]
    for bad in invalid:
        for a, b in ((bad, clean), (clean, bad)):
            assert main(["audit-leak", "--train-jsonl", str(a), "--eval-jsonl", str(b)]) == 2
            assert json.loads(capsys.readouterr().out)["passed"] is False
    (tmp_path / "SEALED_ON_DRIVE.txt").touch()
    with pytest.raises(RuntimeError, match="protected dataset"):
        train_causal_lm("unloaded", out_dir=tmp_path / "output", train_jsonl=clean)


def test_infrequent_shingle_document_frequency_is_per_row(tmp_path):
    shard = "gamma delta epsilon"
    multi = {"messages": [{"role": "user", "content": f"{i} {shard}"} for i in range(8)]}
    b = _rows(tmp_path / "b", multi, *[{"prompt": str(i)} for i in range(8)])
    a = _rows(tmp_path / "a", {"prompt": f"copy {shard}"})
    assert run_leak_audit([a], [b], shingle_k=3).shingle_hits == 1
