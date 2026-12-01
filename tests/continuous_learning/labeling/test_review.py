import time

import pytest

from continuous_learning.labeling.label_index import LabelEntry
from continuous_learning.labeling.review import (
    UNKNOWN_LEVEL,
    ReviewCounts,
    has_suggestion,
    is_held_back,
    is_pending,
    review_counts,
    review_rank,
    shows_suggestion,
)

LABELED = LabelEntry("a", 1, "c001", "human", suggested="c002", level="likely")
BATCH = LabelEntry("i", 1, "c002", "accepted_batch")
LIKELY = LabelEntry("b", 0, None, None, suggested="c001", level="likely")
UNCERTAIN = LabelEntry("c", 0, None, None, suggested="c002", level="uncertain")
DONT_KNOW = LabelEntry("d", 0, None, None, suggested=None, level="dont_know")
HELD = LabelEntry("e", 0, None, None, reference="c001", suggested="c001", level="likely")
SEEN = LabelEntry("f", 0, None, None, reference="c001", seen=True, suggested="c001", level="uncertain")
NOTHING = LabelEntry("g", 0, None, None)
NO_LEVEL = LabelEntry("h", 0, None, None, suggested="c001")


def test_a_labelled_image_never_has_a_suggestion_to_review():
    assert not has_suggestion(LABELED) and not is_pending(LABELED, include_reference=True)
    assert not shows_suggestion(LABELED)


def test_an_image_without_a_file_or_a_guess_is_not_pending():
    assert not is_pending(None) and not is_pending(NOTHING) and not is_held_back(None)


@pytest.mark.parametrize("entry", [LIKELY, UNCERTAIN, DONT_KNOW, SEEN, NO_LEVEL])
def test_an_unlabelled_image_with_a_guess_is_pending(entry):
    assert is_pending(entry) and shows_suggestion(entry)


def test_an_image_kept_to_measure_is_held_back_unless_asked():
    assert is_held_back(HELD) and not is_pending(HELD) and not shows_suggestion(HELD)
    assert is_pending(HELD, include_reference=True)
    assert not shows_suggestion(HELD)  # even when included, a list never shows what the model guessed for it
    assert not is_held_back(SEEN)  # a person already labelled it once: it left the measure


def test_levels_filter_the_pending_images():
    assert is_pending(LIKELY, ("likely", "uncertain")) and not is_pending(DONT_KNOW, ("likely",))


def test_an_image_kept_to_measure_matches_no_level_even_when_included():
    assert not is_pending(HELD, ("likely",), include_reference=True)
    assert is_pending(SEEN, ("uncertain",), include_reference=True)  # it left the measure: a plain image


def test_an_image_kept_to_measure_has_no_place_by_level():
    assert review_rank(HELD) == UNKNOWN_LEVEL and review_rank(SEEN) != UNKNOWN_LEVEL


def test_the_review_order_is_uncertain_dont_know_then_likely():
    ranked = sorted([LIKELY, NO_LEVEL, DONT_KNOW, UNCERTAIN], key=review_rank)
    assert ranked == [UNCERTAIN, DONT_KNOW, LIKELY, NO_LEVEL]
    assert review_rank(None) == UNKNOWN_LEVEL


def test_the_three_buckets_add_up_and_a_suggestion_is_never_a_label():
    entries = [LABELED, LIKELY, UNCERTAIN, DONT_KNOW, HELD, SEEN, NOTHING, NO_LEVEL, None, BATCH]
    counts = review_counts(entries)
    assert counts == ReviewCounts(
        total=10,
        to_label=3,
        to_review=5,
        labeled=2,
        likely=1,
        uncertain=2,
        dont_know=1,
        held_back=1,
        batch_accepted=1,
    )
    assert counts.to_label + counts.to_review + counts.labeled == counts.total
    included = review_counts(entries, include_reference=True)
    assert (included.to_label, included.to_review, included.likely, included.held_back) == (2, 6, 1, 1)


def test_ten_thousand_images_are_counted_and_filtered_in_a_blink():
    levels = ("likely", "uncertain", "dont_know", None)
    entries = [
        LabelEntry(f"{n:016x}", 0, None, None, suggested="c001", level=levels[n % 4]) for n in range(10_000)
    ]
    start = time.perf_counter()
    counts = review_counts(entries)
    pending = sorted((entry for entry in entries if is_pending(entry, ("likely",))), key=review_rank)
    assert time.perf_counter() - start < 1.0  # about a few milliseconds; generous for slow machines
    assert counts.to_review == 10_000 and len(pending) == 2_500
