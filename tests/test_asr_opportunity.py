"""An available correction and a compulsory correction have different uses."""

from dataclasses import asdict, replace
from itertools import product

import pytest

from myron.recipes.asr_opportunity import (
    OpportunityRow,
    Support,
    summarize_opportunities,
)


def example():
    return OpportunityRow(
        key="clip-1",
        group="side-1",
        edits=(3, 1, 1),
        target_edits=(1, 0, 1),
        masks={"all": (True, True, True), "skip": (True, False, True)},
    )


def test_tie_disappears_after_masking_and_is_distinct_from_forcing():
    row = example()
    result = summarize_opportunities([row])
    both = result["all"]
    assert both.population == both.repairs.available == Support(1, 1)
    assert (
        both.repairs.better
        == both.repairs.tied
        == both.target_contrast
        == Support(1, 1)
    )
    assert both.repairs.forced == both.risks.available == Support(0, 0)
    kept = result["skip"]
    assert kept.min_edits == both.min_edits == 1
    assert kept.min_target_edits == 1 and both.min_target_edits == 0
    assert kept.repairs.available == kept.target_contrast == Support(0, 0)
    assert kept.eligible_paths == 2 and both.eligible_paths == 3
    forced = summarize_opportunities([replace(row, target_edits=(1, 0, 0))])["all"]
    assert forced.repairs.forced == Support(1, 1)
    assert forced.repairs.tied == Support(0, 0)


def test_repeated_groups_ragged_choices_and_opposite_outcomes():
    a = example()
    b = replace(a, key="clip-2", target_edits=(2, 0, 0))
    c = replace(a, key="clip-3", target_edits=(0, 2, 1))
    d = OpportunityRow(
        "clip-4", "side-2", (5,), (0,), {"skip": (True,), "all": (True,)}
    )
    rows = [a, b, c, d]
    totals = summarize_opportunities(iter(rows))
    assert totals == summarize_opportunities(reversed(rows))
    t = totals["all"]
    assert (t.first_edits, t.min_edits, t.first_target_edits, t.min_target_edits) == (
        14,
        8,
        3,
        0,
    )
    assert t.population == Support(4, 2)
    assert t.first_exact == Support(2, 2)
    assert t.target_contrast == Support(3, 1)
    assert t.repairs.available == t.repairs.better == Support(2, 1)
    assert t.repairs.tied == t.repairs.forced == Support(1, 1)
    assert t.risks.forced == t.risks.better == t.risks.available == Support(1, 1)
    assert t.risks.tied == Support(0, 0)
    assert "clip-" not in str(asdict(t)) and "side-" not in str(asdict(t))


def test_exact_integers_dominated_choice_ties_and_ignored_zeros():
    big = 1 << 70
    a = replace(example(), edits=(big + 2, big + 1, big), target_edits=(5, 0, 1))
    b = replace(a, key="clip-2", edits=(big + 2, 0, big + 1), target_edits=(0, 1, 2))
    c = summarize_opportunities([a, b])
    assert c["skip"].min_edits == 2 * big + 1
    assert c["all"].first_edits == 2 * big + 4
    assert c["all"].repairs.better == Support(1, 1)
    assert c["all"].repairs.forced == c["all"].repairs.tied == Support(0, 0)
    assert c["skip"].risks.forced == Support(1, 1)
    assert c["skip"].repairs.available == Support(0, 0)


def test_distinct_changing_masks_and_defensive_snapshot():
    masks = {"A": (True, True, False), "B": (True, False, True)}
    row = replace(example(), masks=masks)
    masks.clear()
    with pytest.raises(TypeError):
        row.masks["extra"] = (True,) * 3
    assert summarize_opportunities([row])["A"].repairs.forced == Support(1, 1)
    assert summarize_opportunities([row])["B"].repairs.available == Support(0, 0)


def test_every_small_mask_and_cost_combination():
    count = 0
    for main, target, bits in product(
        product(range(3), repeat=3),
        product(range(3), repeat=3),
        product([False, True], repeat=2),
    ):
        mask = (True, *bits)

        def rev(t):
            return (t[0], t[2], t[1])

        row = OpportunityRow("s", "g", main, target, {"view": mask})
        report = summarize_opportunities([row])["view"]
        other = OpportunityRow("s", "g", rev(main), rev(target), {"view": rev(mask)})
        assert report == summarize_opportunities([other])["view"]
        keep = {i for i, ok in enumerate(mask) if ok}
        winners = {i for i in keep if all(main[i] <= main[j] for j in keep)}
        switched = {i for i in keep if bool(target[i]) != bool(target[0])}
        assert report.eligible_paths == len(keep)
        assert report.min_target_edits == min(target[i] for i in keep)
        assert report.min_edits == min(main[i] for i in keep)
        assert report.target_contrast.rows == any(target[i] != target[0] for i in keep)
        assert report.first_exact.rows == int(target[0] == 0)
        change, opposite = (
            (report.repairs, report.risks)
            if target[0]
            else (report.risks, report.repairs)
        )
        assert opposite.available.rows == 0
        assert change.available.rows == bool(switched)
        assert change.better.rows == any(main[i] < main[0] for i in switched)
        assert change.forced.rows == (winners <= switched)
        assert change.tied.rows == bool(winners & switched and winners - switched)
        count += 1
    assert count == 2916


@pytest.mark.parametrize(
    "changed",
    [
        {"key": ""},
        {"key": " id"},
        {"group": " "},
        {"group": None},
        {"target_edits": (False, 0, 0)},
        {"edits": (2, 0, -1)},
        {"target_edits": (1, 2.0, 3)},
        {"edits": [1, 2, 3]},
        {"target_edits": (2, 3)},
        {"edits": (), "target_edits": (), "masks": {"A": ()}},
        {"masks": {}},
        {"masks": None},
        {"masks": {"bad": (False, True, True)}},
        {"masks": {"bad": (True, False)}},
        {"masks": {"": (True, True, True)}},
        {"masks": {"bad": (True, False, 1)}},
        {"masks": {"bad": [True, False, True]}},
        {"masks": {"A": (True, False, False)}, "target_edits": (1, -1, 0)},
    ],
)
def test_rejects_ambiguous_or_invalid_values(changed):
    with pytest.raises((ValueError, TypeError)):
        summarize_opportunities([replace(example(), **changed)])


def test_rejects_incomplete_or_duplicate_streams():
    row = example()
    for data in (
        [],
        [None],
        [row, replace(row, group="other")],
        [row, replace(row, key="new", masks={"other": (True, True, True)})],
    ):
        with pytest.raises((ValueError, TypeError)):
            summarize_opportunities(iter(data))
