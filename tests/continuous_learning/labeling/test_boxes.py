import math

import pytest

from continuous_learning.core.errors import BoxDegenerate, BoxInvalid, BoxOutside
from continuous_learning.labeling.boxes import (
    BoxInput,
    box_counts,
    clean_bbox,
    dataset_item,
    merge_boxes,
    next_id,
)

STAMP = "2026-12-01T10:00:00+00:00"
LATER = "2026-12-02T10:00:00+00:00"


def test_a_box_inside_the_image_is_kept_and_rounded():
    assert clean_bbox([0.1, 0.2, 0.3, 0.4], 0, 100, 100) == (0.1, 0.2, 0.3, 0.4)
    assert clean_bbox([0.1234567891, 0, 0.5, 0.5], 0, 100, 100)[0] == 0.123457


def test_a_box_that_crosses_the_border_is_clamped_to_the_image():
    assert clean_bbox([-0.1, 0.9, 0.3, 0.3], 0, 100, 100) == (0.0, 0.9, 0.2, 0.1)


@pytest.mark.parametrize(
    ("bbox", "error"),
    [
        ([0.1, 0.1, 0.0, 0.2], BoxDegenerate),
        ([0.1, 0.1, 0.2, -0.1], BoxDegenerate),
        ([0.1, 0.1, 0.001, 0.2], BoxDegenerate),  # under one pixel of a 100 px image
        ([1.2, 0.1, 0.2, 0.2], BoxOutside),
        ([-0.5, 0.1, 0.4, 0.2], BoxOutside),
        ([0.1, 0.1, 0.2], BoxInvalid),
        ([0.1, 0.1, 0.2, math.nan], BoxInvalid),
        ([0.1, 0.1, 0.2, math.inf], BoxInvalid),
        ([0.1, 0.1, True, 0.2], BoxInvalid),
    ],
)
def test_degenerate_outside_or_malformed_boxes_are_refused_with_a_code(bbox, error):
    with pytest.raises(error) as caught:
        clean_bbox(bbox, 3, 100, 100)
    assert caught.value.params == {"index": 3}


def test_next_id_follows_the_largest_number():
    assert next_id(set()) == "o1"
    assert next_id({"o1", "o7", "x9", "oz"}) == "o8"


def test_new_boxes_get_ids_the_provenance_sent_and_the_time():
    merged = merge_boxes(
        (),
        [
            BoxInput(None, "c001", [0.1, 0.1, 0.2, 0.2]),
            BoxInput("o5", "c002", [0.5, 0.5, 0.1, 0.1], "confirmed"),
        ],
        100,
        100,
        STAMP,
    )
    assert [item["id"] for item in merged] == ["o6", "o5"]
    assert merged[0] == {
        "id": "o6",
        "kind": "box",
        "class": "c001",
        "bbox": [0.1, 0.1, 0.2, 0.2],
        "source": "human",
        "at": STAMP,
    }
    assert merged[1]["source"] == "confirmed"


def test_an_unchanged_box_keeps_everything_and_an_edited_one_follows_the_transitions():
    stored = (
        {
            "id": "o1",
            "kind": "box",
            "class": "c001",
            "bbox": [0.1, 0.1, 0.2, 0.2],
            "source": "human",
            "at": STAMP,
        },
        {
            "id": "o2",
            "kind": "box",
            "class": "c001",
            "bbox": [0.5, 0.5, 0.2, 0.2],
            "source": "confirmed",
            "at": STAMP,
            "from": {"model": 3},
        },
        {
            "id": "o3",
            "kind": "box",
            "class": "c002",
            "bbox": [0.7, 0.1, 0.2, 0.2],
            "source": "human",
            "at": STAMP,
        },
        {"id": "m1", "kind": "mask", "class": "c009", "png": "masks/x.png", "source": "human"},
    )
    merged = merge_boxes(
        stored,
        [
            BoxInput("o1", "c001", [0.1, 0.1, 0.2, 0.2]),
            BoxInput("o2", "c002", [0.5, 0.5, 0.2, 0.2], "human"),
            BoxInput("o3", "c002", [0.6, 0.1, 0.2, 0.2]),
        ],
        100,
        100,
        LATER,
    )
    assert merged[0]["kind"] == "mask"  # another kind stays as it was
    assert merged[1] == stored[0]
    assert (merged[2]["source"], merged[2]["from"], merged[2]["at"]) == ("corrected", {"model": 3}, LATER)
    assert (merged[3]["source"], merged[3]["bbox"]) == ("human", [0.6, 0.1, 0.2, 0.2])
    assert len(merged) == 4  # o-ids that were not sent are deleted


def test_an_id_sent_twice_or_empty_is_invalid():
    twice = [BoxInput("o1", "c001", [0.1, 0.1, 0.2, 0.2]), BoxInput("o1", "c001", [0.5, 0.5, 0.2, 0.2])]
    with pytest.raises(BoxInvalid) as caught:
        merge_boxes((), twice, 100, 100, STAMP)
    assert caught.value.params == {"index": 1}
    with pytest.raises(BoxInvalid):
        merge_boxes((), [BoxInput("", "c001", [0.1, 0.1, 0.2, 0.2])], 100, 100, STAMP)


def test_box_counts_are_per_class_in_order_of_appearance():
    objects = (
        {"kind": "box", "class": "c002"},
        {"kind": "mask", "class": "c009"},
        {"kind": "box", "class": "c001"},
        {"kind": "box", "class": "c002"},
    )
    assert box_counts(objects) == (("c002", 2), ("c001", 1))
    assert box_counts(()) == ()


def test_dataset_item_keeps_support_boxes_and_the_marks():
    objects = (
        {
            "id": "o1",
            "kind": "box",
            "class": "c001",
            "bbox": [0.1, 0.1, 0.2, 0.2],
            "source": "human",
            "at": STAMP,
        },
        {"id": "m1", "kind": "mask", "class": "c009", "png": "x.png", "source": "human"},
    )
    line = dataset_item("a" * 16, objects, True, ["c002"], frozenset({"human"}))
    assert line == {
        "image_id": "a" * 16,
        "objects": [{"kind": "box", "class": "c001", "bbox": [0.1, 0.1, 0.2, 0.2]}],
        "absent": ["c002"],
        "complete": True,
    }
    assert dataset_item("a" * 16, (), False, [], frozenset({"human"})) is None
