import time

import pytest

from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.classes.review import (
    REJECTED_MAX,
    TOP_KEPT,
    TOP_SHOWN,
    UNKNOWN_LEVEL,
    ReviewCounts,
    apply_rejections,
    has_suggestion,
    is_check,
    is_held_back,
    is_pending,
    rejected_classes,
    rejected_none,
    rejects_none,
    review_counts,
    review_rank,
    shown_level_counts,
    shows_suggestion,
    side_rejections,
    skip_none,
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


def test_the_buckets_add_up_and_a_suggestion_is_never_a_label():
    entries = [LABELED, LIKELY, UNCERTAIN, DONT_KNOW, HELD, SEEN, NOTHING, NO_LEVEL, None, BATCH]
    counts = review_counts(entries)
    assert counts == ReviewCounts(
        total=10,
        to_label=2,
        unseen=2,
        to_review=5,
        labeled=2,
        likely=1,
        uncertain=2,
        dont_know=1,
        held_back=1,
        batch_accepted=1,
        kept=1,
    )
    assert counts.to_label + counts.to_review + counts.labeled + counts.kept == counts.total
    included = review_counts(entries, include_reference=True)
    assert (included.to_label, included.to_review, included.likely, included.held_back) == (2, 6, 1, 1)
    assert included.kept == 0


def test_an_image_whose_suggestion_was_rejected_is_to_label_but_not_unseen():
    rejected = LabelEntry("r", 1, None, None, rejected=("c001",))
    counts = review_counts([rejected, None, LIKELY])
    assert (counts.to_label, counts.unseen, counts.to_review) == (2, 1, 1)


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


GUESS = {
    "class": "c001",
    "score": 0.81,
    "level": "likely",
    "margin": 0.4,
    "top": [
        {"class": "c001", "score": 0.81},
        {"class": "c002", "score": 0.41},
        {"class": "c003", "score": 0.2},
    ],
    "model": 3,
    "run": "j0009",
}


def test_the_mask_offers_the_next_class_with_its_margin_and_at_most_uncertain():
    assert apply_rejections(GUESS, ()) is GUESS and apply_rejections(GUESS, ("c009",)) is GUESS
    masked = apply_rejections(GUESS, ("c001",))
    assert (masked["class"], masked["score"], masked["margin"], masked["level"]) == (
        "c002",
        0.41,
        0.21,
        "uncertain",
    )
    assert masked["rejected"] == ["c001"] and [item["class"] for item in masked["top"]] == ["c002", "c003"]
    assert (masked["model"], masked["run"]) == (3, "j0009")
    two = apply_rejections(GUESS, ("c002", "c001"))
    assert (two["class"], two["margin"], two["rejected"]) == ("c003", 0.2, ["c001", "c002"])
    unsure = apply_rejections({**GUESS, "level": "dont_know"}, ("c001",))
    assert unsure["level"] == "dont_know" and unsure["class"] == "c002"


def test_a_multi_label_set_loses_the_rejected_classes_even_below_top():
    several = {**GUESS, "classes": [{"class": "c001", "score": 0.81}, {"class": "c004", "score": 0.6}]}
    assert apply_rejections(several, ("c002",))["classes"] == several["classes"]
    masked = apply_rejections(several, ("c004",))
    assert masked["classes"] == [{"class": "c001", "score": 0.81}] and masked["rejected"] == ["c004"]
    both = apply_rejections(several, ("c001", "c004"))
    assert (both["class"], both["classes"], both["rejected"]) == ("c002", [], ["c001", "c004"])
    assert "classes" not in apply_rejections(GUESS, ("c001",))


def test_every_class_rejected_gives_dont_know_with_no_class():
    masked = apply_rejections(GUESS, ("c001", "c002", "c003"))
    assert (masked["class"], masked["level"], masked["top"]) == (None, "dont_know", [])
    old = {"class": "c001", "score": 0.9, "level": "likely", "model": 1, "run": "j1"}  # made before ``top``
    assert apply_rejections(old, ("c001",))["class"] is None


def test_the_rejected_classes_drop_the_label_boxes_none_of_these_and_repeats_and_keep_the_newest():
    none = {"kind": "class", "class": "c003", "classes": []}  # a rejected "none of these" rejects no class
    items = [
        {"class": "c001"},
        {"class": "c002"},
        {"class": "c001"},
        {"kind": "box", "class": "c004"},
        none,
        {"x": 1},
    ]
    assert rejects_none(none) and not rejects_none({"class": "c003", "classes": [{"class": "c003"}]})
    assert rejected_classes(items) == ("c002", "c001")
    assert rejected_classes(items, label_class="c001") == ("c002",)
    assert rejected_none(items) and not rejected_none([{**none, "forgotten_at": "t"}, {"class": "c001"}])
    many = [{"class": f"c{number:03d}"} for number in range(REJECTED_MAX + 3)]
    assert rejected_classes(many) == tuple(f"c{number:03d}" for number in range(3, REJECTED_MAX + 3))


RANKED = [{"class": f"c00{n}", "score": round(0.9 - 0.1 * n, 2)} for n in range(1, 7)]
LONG = {**GUESS, "class": "c001", "score": 0.8, "top": RANKED}


def test_a_class_is_offered_after_the_three_shown_ones_are_rejected():
    assert TOP_KEPT == TOP_SHOWN + REJECTED_MAX
    masked = apply_rejections(LONG, ("c001", "c002", "c003"))
    assert (masked["class"], masked["level"]) == ("c004", "uncertain")
    assert masked["rejected"] == ["c001", "c002", "c003"]
    assert [item["class"] for item in masked["top"]] == ["c004", "c005", "c006"]
    last = apply_rejections({**LONG, "top": RANKED[:4]}, ("c001", "c002", "c003", "c004"))
    assert (last["class"], last["level"]) == (None, "dont_know")


def test_the_stored_ranking_shows_at_most_the_top_classes():
    assert len(apply_rejections(LONG, ())["top"]) == TOP_SHOWN
    assert len(apply_rejections(LONG, ("c001",))["top"]) == TOP_SHOWN


def test_side_rejections_widen_a_rejected_defect_class_to_every_defect_class():
    assert side_rejections((), ("d1", "d2")) == ()
    assert side_rejections(("n",), ("d1", "d2")) == ("n",)  # a rejected Normal stays as it is
    assert side_rejections(("d2",), ("d1", "d2", "d3")) == ("d2", "d1", "d3")
    assert side_rejections(("n", "d1"), ("d1", "d2")) == ("n", "d1", "d2")


def test_the_level_counts_use_the_capped_level_of_the_mask():
    guesses = {"a": GUESS, "b": GUESS, "c": {**GUESS, "level": "uncertain"}}
    counts = shown_level_counts(guesses, {"a": ("c001",), "x": ("c001",)})
    assert dict(counts) == {"uncertain": 2, "likely": 1}
    assert dict(shown_level_counts(guesses, {})) == {"likely": 2, "uncertain": 1}
    none = {**GUESS, "classes": []}  # "none of these", rejected on "n" only
    counts = shown_level_counts({"n": none, "m": none}, {}, none_rejected={"n"})
    assert dict(counts) == {"uncertain": 1, "likely": 1}


def test_an_image_marked_as_having_no_object_with_a_suggested_box_is_to_check_and_still_to_review():
    nothing = LabelEntry("j", 2, None, None, suggested="c001", level="likely", complete=True)
    absent = LabelEntry("k", 2, None, None, suggested="c001", level="likely", absent=("c001",))
    drawn = LabelEntry(
        "l", 2, None, None, 1, suggested="c001", level="likely", boxes=(("c002", 1),), complete=True
    )
    assert [is_check(entry) for entry in (nothing, absent, drawn, LIKELY, NOTHING, None)] == [
        True,
        True,
        False,
        False,
        False,
        False,
    ]
    counts = review_counts([nothing, absent, drawn, LIKELY])
    assert (counts.to_review, counts.check, counts.labeled) == (4, 2, 0)


def test_a_rejected_none_of_these_gives_way_to_the_best_class_not_rejected():
    none = {**LONG, "classes": []}
    shown = skip_none(apply_rejections(none, ("c001",)))
    assert (shown["class"], shown["level"], shown["rejected_none"]) == ("c002", "uncertain", True)
    assert shown["classes"] == [{"class": "c002", "score": 0.7}]
    assert skip_none(LONG) is LONG  # a suggestion that is not "none of these" stays as it is
    every = apply_rejections({**none, "top": RANKED[:1]}, ("c001",))
    assert skip_none(every) is every  # nothing left to offer: Don't know
