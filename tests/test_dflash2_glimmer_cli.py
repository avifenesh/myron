"""A real, tiny Glimmer forward and actual CLI. No network or accelerator."""

import hashlib
import json

import pytest
import torch
from safetensors.torch import load_file
from test_dflash2_archive import row, write
from test_dflash2_glimmer_teacher import target
from test_dflash2_glimmer_weights import draft

from myron.dflash2.cli import main


def test_cli_resume_matches_an_uninterrupted_run_and_refuses_drift(
    tmp_path, monkeypatch
):
    monkeypatch.setattr("sys.argv", ["myron"])
    source = tmp_path / "draft"
    draft(source)
    target(tmp_path / "teacher")
    rows = tmp_path / "rows"
    rows.mkdir()
    data = [row(str(i), [1, 3, i + 5, 12], [i + 12, 15, 7, 10, 9, 2]) for i in range(6)]
    write(rows, data)
    common = [
        "glimmer",
        "train",
        "--init",
        str(source),
        "--target",
        str(tmp_path / "teacher"),
        "--data",
        str(rows),
        "--holdout",
        "2",
        "--seed",
        "3",
        "--device",
        "cpu",
        "--dtype",
        "float32",
        "--lr",
        "0.0001",
        "--mode",
        "joint",
        "--policy",
        "sampled",
        "--loss",
        "ce",
        "--anchors",
        "3",
        "--batch-rows",
        "3",
        "--prefill-chunk",
        "5",
    ]

    def run(name, steps, extra=None):
        dest = tmp_path / name
        assert (
            main([*common, "--out", str(dest), "--steps", str(steps), *(extra or [])])
            == 0
        )
        return dest

    full = run("full", 3)
    initial = run("interrupted", 1)
    resume = ["--resume", str(initial / "step-00000001.pt")]
    restored = run("restart", 3, resume)
    report = json.loads((restored / "metrics.json").read_text())
    assert report["resumed_step"] == 1
    assert report["step"] == 3
    assert report["rows"] == 7  # three rows, partial one, three after reshuffle
    assert report["after"] == json.loads((full / "metrics.json").read_text())["after"]
    assert report["before"]["8"]["anchors"] == 6
    assert report["after"]["16"]["anchors"] == 6
    assert report["after_by_group"]["domain/code"] == report["after"]
    assert report["before_by_group"]["followup"] == report["before"]
    assert len(report["paired"]) == 2
    assert report["paired"][0]["before"]["16"]["anchors"] == 3
    from myron.dflash2.glimmer.compare import compare

    sample = compare([restored], 16)
    trained = sample["arms"]["joint"]["training"]
    history = [
        json.loads(s) for s in (restored / "train.jsonl").read_text().splitlines()
    ]
    assert trained["resumed_step"] == 1 and trained["updates"] == 2
    assert trained["reached"] == pytest.approx(sum(s["weight"] for s in history))
    assert trained["anchors"] == sum(s["blocks"]["16"]["anchors"] for s in history)
    assert trained["sequence_tokens"] == report["training_sequence_tokens"]
    replayed = compare([restored], 16, data=rows)["arms"]["joint"]["training"]
    assert replayed["archive"]["reply_tokens"] == 4 * 6
    assert replayed["archive"]["prompt_tokens"] == 4 * 4
    assert replayed["archive"]["data_sha256"] == report["contract"]["data"]
    assert (
        sample["policy"] == "sampled" and "first_misses" not in sample["arms"]["joint"]
    )

    def state(p):
        return load_file(p / "assistant" / "model.safetensors")

    direct = state(full)
    again = state(restored)
    assert direct.keys() == again.keys()
    assert all(torch.equal(direct[k], again[k]) for k in direct)
    raw = load_file(source / "model.safetensors")
    # Three 1e-4 updates do not move BF16 ones. A zero-initialized
    # convolution can move. Grade the reload, not the optimizer state.
    conv = "layers.0.attention_conv.kernel_projection.weight"
    assert not torch.equal(direct[conv], raw[conv])
    assert report["export_changes"][conv]["changed"] > 0
    assert report["export_changes"]["norm.weight"]["changed"] == 0
    master = torch.load(full / "step-00000003.pt", weights_only=True)["model"]
    assert not torch.equal(master["norm.weight"], raw["norm.weight"].float())
    assert torch.equal(direct["fc.weight"], raw["fc.weight"])
    fresh = run(
        "greedy",
        1,
        ["--policy", "greedy", "--greedy-holdout", "5", "--path", "tree", "--diverse"],
    )
    measured = json.loads((fresh / "metrics.json").read_text())
    assert measured["holdout"]["source"] == "q24-greedy"
    assert measured["contract"]["recipe"]["path"] == "tree"
    assert measured["contract"]["diverse"]
    assert 0 < measured["holdout"]["generated"] <= 10
    assert measured["contract"]["data"] == report["contract"]["data"]
    assert (
        measured["contract"]["holdout_digest"] != report["contract"]["holdout_digest"]
    )
    assert main(["glimmer", "audit", "--data", str(rows), "--holdout", "1"]) == 0
    with pytest.raises(ValueError, match="contract"):
        run("changed", 3, [*resume, "--batch-rows", "2"])
    damaged = torch.load(initial / "step-00000001.pt", weights_only=True)
    path = tmp_path / "damaged.pt"
    damaged["rows"] += 1
    torch.save(damaged, path)
    with pytest.raises(ValueError, match="cursor"):
        run("badcursor", 3, ["--resume", str(path)])
    damaged["rows"] -= 1
    group = damaged["optimizer"]["param_groups"][0]
    group["maximize"] = True
    torch.save(damaged, path)
    with pytest.raises(ValueError, match="optimizer"):
        run("maximize", 3, ["--resume", str(path)])
    group["maximize"] = False
    damaged["optimizer"]["state"][0]["exp_avg"].view(-1)[0] = float("nan")
    torch.save(damaged, path)
    with pytest.raises(ValueError, match="optimizer"):
        run("badopt", 3, ["--resume", str(path)])
    with pytest.raises(FileExistsError):
        run("full", 3)
    data[0] = row("0", [1, 3, 5, 12], [45, 15, 7, 10, 9, 2])
    write(rows, data)
    with pytest.raises(ValueError, match="contract"):
        run("changed-data", 3, resume)
    (rows / "NEVER-TRAIN.txt").touch()
    with pytest.raises(PermissionError):
        run("leak", 3, resume)
    assert not (tmp_path / "leak").exists()


def test_comparison_reuses_teacher_without_sharing_draft_or_optimizer(tmp_path, capsys):
    draft(tmp_path / "init")
    target(tmp_path / "q24")
    rows = tmp_path / "rows"
    rows.mkdir()
    write(
        rows, [row(str(i), [1, i + 5, 2], [19, 4, i + 15, 9, 4, 1]) for i in range(6)]
    )
    out = tmp_path / "paired"
    argv = [
        "glimmer",
        "train",
        "--init",
        str(tmp_path / "init"),
        "--target",
        str(tmp_path / "q24"),
        "--data",
        str(rows),
        "--holdout",
        "2",
        "--out",
        str(out),
        "--mode",
        "projection",
        "--also",
        "joint",
        "--reuse-gib",
        "0.01",
        "--steps",
        "2",
        "--lr",
        "0.001",
        "--policy",
        "greedy",
        "--path",
        "tree",
        "--loss",
        "ce",
        "--greedy-holdout",
        "6",
        "--device",
        "cpu",
        "--dtype",
        "float32",
        "--window",
        "8",
    ]
    previous = torch.are_deterministic_algorithms_enabled()
    assert main(argv) == 0
    assert torch.are_deterministic_algorithms_enabled() == previous
    a, b = (
        json.loads((out / k / "metrics.json").read_text())
        for k in ("projection", "joint")
    )
    assert a["before"] == b["before"] and a["holdout"] == b["holdout"]
    assert a["tokens"] == b["tokens"] and a["trainable"] < b["trainable"]
    assert a["reuse"]["greedy_misses"] == b["reuse"]["greedy_misses"] == 2
    assert b["reuse"]["greedy_hits"] == 2
    assert b["reuse"]["replay_hits"] > a["reuse"]["replay_hits"]
    assert a["reuse"]["replay_misses"] == b["reuse"]["replay_misses"] == 2
    assert b["reuse"]["bytes"] < 0.01 * 2**30
    assert all(slot["prefix_survival"] <= 1 for slot in a["before"]["8"]["slots"])
    assert (
        a["before"]["8"]["slots"][0]["fixed_top3"]
        == a["before"]["8"]["slots"][0]["top3"]
    )
    assert set(a["export_changes"]) < set(b["export_changes"])
    assert a["contract"]["backend"]["deterministic"] is True
    assert a["paired_summary"]["all"]["8"]["prefix"]["before"] == pytest.approx(
        a["before"]["8"]["replay_prefix"]
    )
    capsys.readouterr()
    compare = ["glimmer", "compare", str(out / "projection"), str(out / "joint")]
    assert main(compare) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["candidate"] in {"projection", "joint"}
    assert result["steps"] == 2
    assert main([*compare, "--data", str(rows)]) == 0
    replay = json.loads(capsys.readouterr().out)
    inputs = replay["arms"]["joint"]["training"]["archive"]
    assert inputs["reply_tokens"] == 12 and inputs["prompt_tokens"] == 6
    assert inputs == replay["arms"]["projection"]["training"]["archive"]
    other = tmp_path / "other-rows"
    other.mkdir()
    write(
        other, [row(str(i), [1, i + 5, 2], [19, 4, i + 15, 9, 4, 2]) for i in range(6)]
    )
    with pytest.raises(ValueError, match="archive"):
        main([*compare, "--data", str(other)])
    assert result["arms"]["joint"]["paired"] == b["paired_summary"]
    assert result["arms"]["joint"]["bf16_changed"] == sum(
        x["changed"] for x in b["export_changes"].values()
    )
    training = result["arms"]["joint"]["training"]
    log = out / "joint/train.jsonl"
    original = log.read_text()
    steps = [json.loads(line) for line in original.splitlines()]
    assert training["resumed_step"] == 0 and training["updates"] == 2
    assert training["reached"] == sum(step["weight"] for step in steps)
    assert training["anchors"] == sum(step["blocks"]["8"]["anchors"] for step in steps)
    for width in ("8", "16"):
        t = training["per_width"][width]
        assert t["reached"][0] == training["anchors"]
        assert t["accepted"][1] == sum(
            step["blocks"][width]["slots"][1]["accepted"] for step in steps
        )
    for field in ("step", "weight", "tokens", "rows"):
        steps[0][field] += 1
        log.write_text("".join(json.dumps(step) + "\n" for step in steps))
        with pytest.raises(ValueError, match="training"):
            main(compare)
        steps[0][field] -= 1
    steps[0]["blocks"]["8"]["slots"][0]["accepted"] = -1
    log.write_text("".join(json.dumps(step) + "\n" for step in steps))
    with pytest.raises(ValueError, match="training"):
        main(compare)
    log.write_text(original)
    stats = result["arms"]["joint"]["first_misses"]["8"]
    for section in ("before", "after"):
        slots = b[section]["8"]["slots"]
        assert sum(stats[section]["all"].values()) == sum(
            s["reached"] - s["accepted"] for s in slots
        )
    saved = out / "joint/metrics.json"
    # Both arms saw exactly the same examples and training cursor. A log
    # copied from another arm must still fail even if every slot is valid.
    log.write_bytes((out / "projection/train.jsonl").read_bytes())
    with pytest.raises(ValueError, match="training log digest"):
        main(compare)
    log.write_text(original)
    assert b["training_log_sha256"] == hashlib.sha256(log.read_bytes()).hexdigest()
    assert training["log_sha256"] == b["training_log_sha256"]
    # Original pilot directories have independently recorded hashes of
    # both files in SHA256SUMS. Never silently accept an unbound old log.
    legacy = b.copy()
    del legacy["training_log_sha256"]
    saved.write_text(json.dumps(legacy))
    with pytest.raises(ValueError, match="training log digest"):
        main(compare)
    sums = saved.parent / "SHA256SUMS"
    sums.write_text(
        "".join(
            f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}\n"
            for f in (log, saved)
        )
    )
    assert main(compare) == 0
    assert json.loads(capsys.readouterr().out)["arms"]["joint"]["training"] == training
    saved.write_text(json.dumps(legacy, indent=2))
    with pytest.raises(ValueError, match="training log digest"):
        main(compare)
    saved.write_text(json.dumps(legacy))
    log.write_bytes((out / "projection/train.jsonl").read_bytes())
    with pytest.raises(ValueError, match="training log digest"):
        main(compare)
    log.write_text(original)
    for metric in ("fixed_first", "fixed_top3", "fixed_hit"):
        altered = json.loads(json.dumps(b))
        altered["paired"][0]["after"]["8"][metric][1] += 1
        saved.write_text(json.dumps(altered))
        with pytest.raises(ValueError, match="mismatch"):
            main(compare)
    altered = json.loads(json.dumps(b))
    altered["after"]["8"]["replay_prefix"] += 0.2
    saved.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="mismatch"):
        main(compare)
    for key in ("contract", "paired", "after"):
        drifted = json.loads(json.dumps(b))
        if key == "contract":
            drifted[key]["data"] = "other"
        elif key == "paired":
            drifted[key][0]["turn"] += 1
        else:
            drifted[key]["8"]["slots"][0]["accepted"] += 1
        saved.write_text(json.dumps(drifted))
        with pytest.raises(ValueError, match="mismatch"):
            main(compare)


@pytest.mark.parametrize("draft_stop", [None, 37, [2, 3, 4]])
def test_greedy_uses_teacher_and_generation_stops(tmp_path, draft_stop):
    from unittest.mock import patch

    from myron.dflash2.glimmer.compare import compare
    from myron.dflash2.glimmer.teacher import Teacher

    src = tmp_path / "assistant"
    draft(src)
    target(tmp_path / "q24")

    def put(src, stops):
        file = src / "config.json"
        file.write_text(
            json.dumps({**json.loads(file.read_bytes()), "eos_token_id": stops})
        )

    put(src, draft_stop)
    put(tmp_path / "q24", [2, 3])
    (tmp_path / "q24" / "generation_config.json").write_text(
        json.dumps({"eos_token_id": [2, 4]})
    )
    rows = tmp_path / "rows"
    rows.mkdir()
    write(
        rows, [row(str(i), [1, 3, i + 5, 12], [12, 15, 7, 10, 9, 2]) for i in range(4)]
    )
    dest = tmp_path / "pilot"
    args = [
        "glimmer",
        "train",
        "--policy",
        "greedy",
        "--loss",
        "ce",
        "--data",
        str(rows),
        "--init",
        str(src),
        "--target",
        str(tmp_path / "q24"),
        "--out",
        str(dest),
        "--device",
        "cpu",
        "--dtype",
        "float32",
        "--mode",
        "projection",
        "--steps",
        "1",
        "--lr",
        "0.001",
        "--holdout",
        "1",
        "--greedy-holdout",
        "5",
    ]
    with patch.object(Teacher, "greedy", return_value=torch.tensor([19, 4])) as checked:
        assert main(args) == 0
    assert checked.call_args.kwargs["stop_ids"] == [2, 3, 4]
    report = json.loads((dest / "metrics.json").read_bytes())
    assert report["contract"]["stop_ids"] == [2, 3, 4]
    assert report["holdout"]["stopped"] == 1
    assert compare([dest], 8)["holdout"]["stopped"] == 1
    # The first Q24 pilot stored the holdout IDs in its digest but did not
    # record the stop list. Only identical stop policies may use that format.
    old = torch.load(dest / "step-00000001.pt", weights_only=True)
    del old["contract"]["stop_ids"]
    backup = tmp_path / "old.pt"
    torch.save(old, backup)
    rerun = [
        *args,
        "--steps",
        "2",
        "--out",
        str(tmp_path / "resume"),
        "--resume",
        str(backup),
    ]
    with patch.object(Teacher, "greedy", return_value=torch.tensor([19, 4])):
        if draft_stop == [2, 3, 4]:
            assert main(rerun) == 0
        else:
            with pytest.raises(ValueError, match="contract mismatch"):
                main(rerun)
        # Extra target stop, identical generated labels. The recipe still changed.
        (tmp_path / "q24" / "generation_config.json").write_text(
            json.dumps({"eos_token_id": [2, 4, 5]})
        )
        with pytest.raises(ValueError, match="contract mismatch"):
            main(
                [
                    *args,
                    "--steps",
                    "2",
                    "--out",
                    str(tmp_path / "changed"),
                    "--resume",
                    str(dest / "step-00000001.pt"),
                ]
            )


def test_first_misses_use_reached_greedy_positions_only():
    from myron.dflash2.glimmer.compare import first_misses

    slot = {
        "reached": 20.0,
        "accepted": 8.0,
        "available": 0.95,
        "hit": 0.75,
        "top3": 0.6,
        "first": 0.4,
    }
    missed = first_misses([slot], "tree")
    assert missed["all"] == {
        "filtered": 1,
        "outside_topk": 4,
        "ranking": 3,
        "budget": 4,
    }
    assert sum(missed["positions_2_5"].values()) == 0
    assert first_misses([slot], "chain")["all"]["budget"] == 0
    assert first_misses([slot], "chain")["all"]["ranking"] == 7
    # If a candidate misses, do not count it again as a ranking error.
    empty = {
        "reached": 0.0,
        "accepted": 0.0,
        "available": None,
        "hit": None,
        "top3": None,
    }
    assert first_misses([empty, slot], "tree")["positions_2_5"] == missed["all"]


def test_paired_intervals_resample_whole_conversations():
    from myron.dflash2.glimmer.paired import paired_summary

    def item(g, before, after, turn):
        def slots(n):
            hits = [int(i < n) for i in range(7)]
            return {
                8: {
                    "anchors": 1,
                    "accepted": hits,
                    "valid": [1] * 7,
                    "fixed_first": hits,
                    "fixed_top3": hits,
                    "fixed_hit": hits,
                }
            }

        return {
            "group": g,
            "prompt": 33000 if g else 100,
            "turn": turn,
            "before": slots(before),
            "after": slots(after),
        }

    rows = [item(0, 1, 3, 0), item(0, 3, 1, 1), item(1, 1, 2, 1)]
    stats = paired_summary(rows, seed=123)
    assert stats == paired_summary(rows, seed=123)
    assert stats["all"][8]["groups"] == 2
    assert stats["all"][8]["prefix"]["delta"] == pytest.approx(1 / 3)
    # The two opposite effects in group 0 always cancel.
    assert stats["all"][8]["prefix"]["ci95"] == [0, 1]
    assert stats["all"][8]["survival_2_5"]["delta"] == pytest.approx(1 / 12)
    assert stats["all"][8]["fixed_hit_2_5"]["delta"] == pytest.approx(1 / 12)
    assert stats["long_followup"][8]["prefix"]["ci95"] is None
    assert stats["long_followup"][8]["prefix"]["delta"] == 1
    assert stats["short"][8]["prefix"]["delta"] == 0
