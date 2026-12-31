"""Exercise the measured MTP turn format through the public CLI."""

import json

import pytest

from myron.dflash2.cli import main


def session(path, *, first, decode, cycles):
    rows = [
        {
            "turn": i,
            "input_sha": str(i) * 64,
            "request_sha": "b" * 64,
            "output_sha": "c" * 64,
            "prompt_tokens": 128 * i,
            "restore": (i - 1) * 124,
            "decoded": 40 * i,
            "log_tokens": 40 * i + 2,
            "finish": "stop",
            "pressure": 0,
            "cycles": k,
            "first": f,
            "decode": d,
            "wall": f + d,
        }
        for i, (f, d, k) in enumerate(zip(first, decode, cycles, strict=True), 1)
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


@pytest.fixture
def args(tmp_path):
    control = session(
        tmp_path / "control", first=[3, 1], decode=[2, 10], cycles=[10, 50]
    )
    test = session(tmp_path / "test", first=[4, 1], decode=[2, 9.5], cycles=[10, 40])
    return ["glimmer", "serving", "--turns", "2", "--pair", control, test]


def test_measured_sessions_pool_decode_and_explain_a_wall_regression(
    args, capsys, tmp_path
):
    # Three repetitions. Vary the clocks, keep requests and replies fixed.
    for i in (1, 2):
        args += [
            "--pair",
            session(
                tmp_path / f"a{i}",
                first=[3 + i / 4, 1 + 3 * i / 4],
                decode=[2, 10 + i],
                cycles=[10, 50],
            ),
            session(
                tmp_path / f"b{i}",
                first=[4 + i / 4, 1 + 3 * i / 4],
                decode=[2, 9.5 + i],
                cycles=[10, 40],
            ),
        ]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["paired_turns"] == 6
    t = result["trials"][0]
    assert t["stock"]["tps"] == 10
    assert t["stock"]["follow_tps"] == 8
    assert t["candidate"]["tps"] == pytest.approx(120 / 11.5)
    assert t["delta_s"] == pytest.approx(
        {"cycles": -2, "per_cycle": 1.5, "wait": 1, "wall": 0.5}
    )
    assert result["median"]["stock"]["tps"] == pytest.approx(120 / 13)
    assert result["median"]["candidate"]["wall_s"] == 18.5
    assert result["decode_wins"] == 3 and result["wall_wins"] == 0
    assert args[-1] not in json.dumps(result)


def test_serving_rejects_copying_only_the_followup(args, tmp_path):
    copied = tmp_path / "test"
    # The first turns and whole-file digests differ. Restore the stock
    # follow-up verbatim, but reorder its keys and change its whitespace.
    first = copied.read_text().splitlines()[0]
    follow = json.loads((tmp_path / "control").read_text().splitlines()[1])
    copied.write_text(
        first + "\n" + json.dumps(follow, sort_keys=True, separators=(",", ":")) + "\n"
    )
    with pytest.raises(ValueError, match="reused.*turn 2"):
        main(args)


def test_different_wall_summaries_can_disagree(tmp_path, capsys):
    args = ["glimmer", "serving", "--turns", "1"]
    # The control and candidate medians come from different launches.
    for i, (a, b) in enumerate(((10, 9), (11, 13), (15, 12))):
        args += [
            "--pair",
            session(tmp_path / f"a{i}", first=[1], decode=[a - 1], cycles=[6]),
            session(tmp_path / f"b{i}", first=[1], decode=[b - 1], cycles=[5]),
        ]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["wall_delta_s"] == {
        "difference_of_medians": 1,
        "median_of_differences": -1,
    }
    assert "follow_tps" not in result["median"]["candidate"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("input_sha", "6" * 64),
        ("request_sha", "0" * 64),
        ("output_sha", "f" * 64),
        ("output_sha", None),
        ("prompt_tokens", 222),
        ("restore", 120),
        ("turn", 3),
        ("log_tokens", 76),
        ("decoded", 39),
        ("pressure", 1),
        ("finish", "length"),
        ("wall", float("inf")),
        ("first", -1),
        ("decode", float("nan")),
        ("cycles", 0),
        ("cycles", True),
    ],
)
def test_serving_rejects_changed_work_or_invalid_counts(args, tmp_path, field, value):
    p = tmp_path / "test"
    rows = p.read_text().splitlines()
    rows[1] = json.dumps(dict(json.loads(rows[1]), **{field: value}))
    p.write_text("\n".join(rows))
    with pytest.raises(ValueError, match="turn 2"):
        main(args)


def test_serving_rejects_missing_or_reused_trials_and_changed_repeats(args, tmp_path):
    with pytest.raises(ValueError, match="reused"):
        main([*args, *args[-3:]])
    with pytest.raises(ValueError, match="turn count"):
        main([*args[:3], "3", *args[4:]])
    changed = []
    for i, path in enumerate(args[-2:]):
        f = tmp_path / f"changed{i}"
        f.write_text((tmp_path / path).read_text().replace("c" * 64, "a" * 64))
        changed.append(str(f))
    with pytest.raises(ValueError, match="repeat"):
        main([*args, "--pair", *changed])
