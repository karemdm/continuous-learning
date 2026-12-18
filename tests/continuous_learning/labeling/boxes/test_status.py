import itertools
import random

import pytest

from continuous_learning.labeling.boxes.status import (
    COMPLETE,
    IN_PROGRESS,
    NO_OBJECT,
    STATUSES,
    TO_LABEL,
    StatusCounts,
    box_status,
    has_status,
    status_counts,
)
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.classes.review import review_counts


def entry(boxes=0, complete=False, absent=(), **extra):
    """Build an entry of a type of boxes with ``boxes`` boxes of class c001.

    Args:
        boxes: how many boxes.
        complete: the complete mark.
        absent: the classes marked absent.
        **extra: other fields (reference, suggested, level).

    Returns:
        The entry.
    """
    return LabelEntry(
        "a" * 16,
        1,
        None,
        None,
        objects=boxes,
        boxes=(("c001", boxes),) if boxes else (),
        complete=complete,
        absent=tuple(absent),
        **extra,
    )


@pytest.mark.parametrize(
    ("boxes", "complete", "absent", "expected"),
    [
        (0, False, (), TO_LABEL),
        (0, True, (), NO_OBJECT),
        (1, True, (), COMPLETE),
        (3, True, ("c002",), COMPLETE),
        (0, True, ("c002",), NO_OBJECT),
        (1, False, (), IN_PROGRESS),
        (3, False, ("c002",), IN_PROGRESS),
        (0, False, ("c002",), IN_PROGRESS),  # only "class C is not here": not complete, so in progress
    ],
)
def test_the_table_of_states(boxes, complete, absent, expected):
    assert box_status(entry(boxes, complete, absent)) == expected


def test_an_image_without_a_label_file_is_to_label():
    assert box_status(None) == TO_LABEL


def test_every_combination_is_in_one_state_labeled_is_complete_and_started_is_not_to_label():
    for boxes, complete, absent in itertools.product((0, 1, 3), (False, True), ((), ("c002",))):
        item = entry(boxes, complete, absent)
        assert box_status(item) in STATUSES
        assert item.labeled == (box_status(item) in (COMPLETE, NO_OBJECT))
        assert item.started == (box_status(item) != TO_LABEL)
        assert sum(has_status(item, [state]) for state in STATUSES) == 1


def test_to_label_leaves_out_the_images_pending_review_and_the_ones_kept_to_measure():
    pending = entry(suggested="c001", level="likely")
    held = entry(reference="boxes", suggested="c001", level="likely")
    kept = entry(reference="boxes")
    assert not has_status(pending, [TO_LABEL]) and has_status(entry(), [TO_LABEL])
    assert not has_status(held, [TO_LABEL]) and not has_status(held, [TO_LABEL], include_reference=True)
    assert not has_status(kept, [TO_LABEL]) and has_status(kept, [TO_LABEL], include_reference=True)


def test_the_images_kept_to_measure_are_counted_apart_and_never_in_to_label():
    entries = [entry(), entry(reference="boxes"), entry(reference="boxes", seen=True), None]
    counts = status_counts(entries)
    assert (counts.to_label, counts.kept) == (3, 1)  # the one a person saw left the measure
    included = status_counts(entries, include_reference=True)
    assert (included.to_label, included.kept) == (4, 0)


@pytest.mark.parametrize("include_reference", [False, True])
def test_the_buckets_add_up_to_the_scope_for_random_entries(include_reference):
    rng = random.Random(371)
    entries = [
        entry(
            rng.choice((0, 0, 1, 3)),
            rng.random() < 0.4,
            rng.choice(((), ("c002",))),
            **rng.choice(
                (
                    {},
                    {"suggested": "c001", "level": "likely"},
                    {"reference": "boxes", "suggested": "c001", "level": "uncertain"},
                )
            ),
        )
        for _ in range(500)
    ] + [None, None]
    states = status_counts(entries, include_reference)
    review = review_counts(entries, include_reference)
    assert states.complete + states.no_object == review.labeled  # an image in progress is still to label
    assert states.to_label + states.in_progress == review.to_label and states.kept == review.kept
    assert review.to_label + review.to_review + review.labeled + review.kept == review.total == len(entries)
    assert isinstance(states, StatusCounts)
