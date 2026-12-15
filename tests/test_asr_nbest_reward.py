"""Hebrew particles are legitimate prefixes at code switches."""

import pytest

from myron.recipes.audio_mm import compute_verifiable_asr_reward as reward


@pytest.mark.parametrize("prefix", list("בהוכלמש"))
def test_prefix_is_not_corruption(prefix: str) -> None:
    # Word-level edits still count when the spacing differs from the reference.
    ref = f"בדקנו את {prefix} API היום"
    joined = f"בדקנו את {prefix}API היום"
    assert reward(joined, joined) == pytest.approx(1.15)
    assert reward(ref, joined) == pytest.approx(1.15 - 2 / 5)
    assert reward(ref, joined.replace("API", "API!")) == pytest.approx(1.15 - 2 / 5)
    assert reward(ref, joined + "!") == pytest.approx(1.15 - 3 / 5)


def test_reference_spelling_and_punctuation() -> None:
    ref = "הצוות בדק (בSlack), וגם APIים"
    assert reward(ref, ref) == pytest.approx(1.15)
    assert reward(ref, ref.replace("בדק", "ראה")) == pytest.approx(1.15 - 1 / 5)
    assert reward(ref, ref.replace("בדק", "בדקAPI")) == pytest.approx(1.15 - 1 / 5 - 0.35)


@pytest.mark.parametrize("bad", ["בדקתיAPI", "בЖ", "APIקל", "םSlack", "בAPIים", "בAPIב"])
def test_real_script_corruption_keeps_penalty(bad: str) -> None:
    assert reward("דיברנו על API היום", f"דיברנו על API {bad}") == pytest.approx(1.15 - 1 / 4 - 0.35)


def test_correct_switches_do_not_erase_other_penalties() -> None:
    assert reward("", "בAPI", is_nonspeech=True) == pytest.approx(-0.6)
    assert reward("בדקנו בAPI", "בדקנו בAPI API API API API") < 0
    ref = "הצוות בAPI היום"
    assert reward(ref, "הצוות בAPIעכשיו היום") == pytest.approx(1.15 - 1 / 3 - 0.35)


def test_reference_exception_is_limited_to_the_attested_count() -> None:
    ref = "מוצגים כמה APIים"
    assert reward(ref, ref + " APIים") == pytest.approx(1.15 - 1 / 3 - 0.35)
