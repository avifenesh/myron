import pytest
import torch
from copy import deepcopy

from myron.quant.flash_native import score_position, summarize, validate_reference
from myron.quant.flash_reference import check_reference, project_reference


def reference():
    records = []
    for row, gold in enumerate((34, 200)):
        prompt = [1, 36, 51, 37, 3, 90 + row, 4]
        for offset in (0, 16, 32):
            records.append(dict(row=row, offset=offset, domain="code", prompt=prompt,
                                gold=gold, gold_lp=-1.5, ids=list(range(34, 54)),
                                lps=[-1. - i for i in range(20)]))
            prompt = prompt + [gold] + [8] * 15
    return dict(held_out=True, never_train=True, records=records[::-1])


def test_segments_follow_actual_continuation_and_preserve_boundary_scores():
    ref = reference()
    segments = validate_reference(ref)
    assert segments == {0: "reasoning", 1: "direct_answer"}
    extra_requests = []

    def fetch(prompt, extra):
        values = {f"token_id:{i}": -1. - i + 34 for i in range(34, 54)}
        if extra:
            extra_requests.append(extra)
            values["token_id:200"] = -19.
        return dict(usage=dict(prompt_tokens=len(prompt), completion_tokens=1),
                    choices=[dict(finish_reason="length", logprobs=dict(top_logprobs=[values]))])

    rows = [score_position(item, segments[item["row"]], fetch) for item in ref["records"]]
    assert extra_requests == [[200, 34]] * 3
    assert all("prompt" not in x and "gold" not in x for x in rows)
    report = summarize(rows)
    assert report["overall"]["count"] == 6 and report["overall"]["native_nll"] == 10.
    assert report["by_skipped_opener"]["True"]["native_nll"] == 19.
    assert report["by_skipped_opener"]["False"]["count"] == 5


@pytest.mark.parametrize("change", ["history", "gold", "duplicate", "missing", "score", "split", "mode"])
def test_reference_requires_held_out_nested_prefixes(change):
    data = reference()
    records = data["records"]
    if change == "history":
        records[0]["prompt"][5] += 1
    elif change == "gold":
        records[1]["gold"] = 88
    elif change == "duplicate":
        records.append(records[0])
    elif change == "missing":
        records.pop()
    elif change == "score":
        records[0]["lps"][0] = float("nan")
    elif change == "split":
        data["never_train"] = False
    else:
        records[-1]["ids"][0] = 33
    with pytest.raises(ValueError):
        validate_reference(data)


@pytest.mark.parametrize("drift", [.02, None])
def test_explicit_id_probe_rejects_distribution_drift_and_missing_gold(drift):
    def fetch(prompt, extra):
        values = {f"token_id:{i}": -1. - i + 34 for i in range(34, 54)}
        if extra and drift:
            values.update({"token_id:34": -1. + drift, "token_id:200": -19.})
        return dict(usage=dict(prompt_tokens=len(prompt), completion_tokens=1),
                    choices=[dict(finish_reason="length", logprobs=dict(top_logprobs=[values]))])

    with pytest.raises(ValueError, match="explicit-ID"):
        score_position(reference()["records"][0], "direct_answer", fetch)


def test_reprojection_uses_previous_hidden_and_rejects_mask_gaps_or_mode_changes():
    tokens = torch.full((2, 48), 8, dtype=torch.long)
    mask = torch.zeros_like(tokens, dtype=torch.bool)
    hidden = torch.zeros(2, 48, 2)
    head = torch.zeros(64, 2)
    head[34, 0] = head[11, 1] = 3.
    for r, n in enumerate([7, 8]):
        tokens[r, :n] = torch.tensor([1, 36, 46, 37, 3, *([9] * (n-6)), 4])
        tokens[r, n] = 34 if r == 0 else 12
        mask[r, n:] = True
        hidden[r, n-1, 0] = 1.
        hidden[r, n:, 1] = 1.
    teacher = (hidden @ head.T).argmax(-1)
    args = hidden, tokens, mask, teacher, head, ["prose", "code"]
    rows = project_reference(*args)
    assert [(x["offset"], x["ids"][0]) for x in rows[::2]] == [(0, 34), (16, 11), (32, 11)]
    assert validate_reference(dict(records=rows, held_out=True, never_train=True)) == {0:"reasoning",1:"direct_answer"}
    teacher[0, 6] = 3
    with pytest.raises(ValueError, match="mode"):
        project_reference(*args)
    mask[1, 15] = False
    with pytest.raises(ValueError, match="incomplete"):
        project_reference(*args)


def test_reprojection_checks_nonwinning_likelihoods_and_cutoff_ties():
    data = dict(reference(), source="pack", feature="archive")
    saved = deepcopy(data)
    saved["records"][0]["ids"][-1] = 150
    assert check_reference(data, saved)["cutoff_tie_rows"] == 1
    saved["records"][0]["ids"][1] = 100
    with pytest.raises(ValueError, match="likelihoods"):
        check_reference(data, saved)
    with pytest.raises(ValueError, match="source"):
        check_reference(data, dict(data, feature="changed"))
