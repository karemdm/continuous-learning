import math

import pytest

from continuous_learning.core.errors_labels import BoxDegenerate, BoxInvalid, BoxOutside
from continuous_learning.labeling.boxes.boxes import (
    BoxInput,
    box_counts,
    clean_bbox,
    clean_import,
    dataset_item,
    flags_of,
    held_counts,
    is_example,
    merge_boxes,
    object_signature,
    reference_objects,
    same_boxes,
    track_of,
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
    line = dataset_item("a" * 16, objects, True, ["c002"])
    assert line == {
        "image_id": "a" * 16,
        "objects": [{"kind": "box", "class": "c001", "bbox": [0.1, 0.1, 0.2, 0.2]}],
        "absent": ["c002"],
        "complete": True,
    }
    assert dataset_item("a" * 16, (), False, []) is None


def test_an_import_keeps_the_good_boxes_and_says_why_the_others_went():
    items = [
        BoxInput(None, "c1", [0.1, 0.1, 0.5, 0.5]),
        BoxInput(None, "c1", [0.1, 0.1, 0.0, 0.5]),
        BoxInput(None, "c1", [1.5, 0.1, 0.5, 0.5]),
        BoxInput(None, "c1", [0.1, 0.1, math.nan, 0.5]),
        BoxInput(None, "c2", [-0.2, 0.5, 0.4, 0.8]),
    ]
    kept, refused = clean_import(items, 100, 100)
    assert [item.class_id for item in kept] == ["c1", "c2"]
    assert kept[1].bbox == (0.0, 0.5, pytest.approx(0.2), 0.5)
    assert refused == [(1, "box_degenerate"), (2, "box_outside"), (3, "box_invalid")]


def test_the_signature_does_not_depend_on_order_ids_or_rounding():
    one = [{"id": "o1", "kind": "box", "class": "c1", "bbox": [0.1, 0.2, 0.3, 0.4]}]
    two = [
        {"id": "o9", "kind": "box", "class": "c2", "bbox": [0.5, 0.5, 0.1, 0.1]},
        {"id": "r1", "kind": "box", "class": "c1", "bbox": [0.1, 0.2, 0.3, 0.4000000001]},
        {"id": "p1", "kind": "polygon", "class": "c1", "bbox": [0, 0, 1, 1]},
    ]
    assert object_signature(one) == object_signature(two[1:2])
    assert object_signature(two) == object_signature(reversed(two))
    assert len(object_signature(two)) == 2


def test_the_boxes_of_a_reference_have_ids_and_no_provenance():
    items = [BoxInput(None, "c1", [0.1, 0.1, 0.5, 0.5]), BoxInput(None, "c2", [0.0, 0.0, 1.0, 1.0])]
    objects = reference_objects(items, 10, 10)
    assert objects == (
        {"id": "r1", "kind": "box", "class": "c1", "bbox": [0.1, 0.1, 0.5, 0.5]},
        {"id": "r2", "kind": "box", "class": "c2", "bbox": [0.0, 0.0, 1.0, 1.0]},
    )
    with pytest.raises(BoxOutside):
        reference_objects([BoxInput(None, "c1", [2.0, 0.0, 0.5, 0.5])], 10, 10)


def test_a_new_box_keeps_where_it_came_from():
    drawn = merge_boxes((), [BoxInput(None, "c1", [0.1, 0.1, 0.5, 0.5])], 100, 100, STAMP)
    made = merge_boxes((), [BoxInput(None, "c1", [0.1, 0.1, 0.5, 0.5], via="import")], 100, 100, STAMP)
    assert made[0]["via"] == "import" and "via" not in drawn[0]


def test_a_bulk_accepted_box_is_an_example_only_with_its_explicit_flag():
    def accepted(box_id, **extra):
        return {
            "id": box_id,
            "kind": "box",
            "class": "c001",
            "bbox": [0.1, 0.1, 0.2, 0.2],
            "source": "accepted_batch",
            **extra,
        }

    objects = (accepted("o1"), accepted("o2", use_as_example=True), accepted("o3", use_as_example=False))
    line = dataset_item("a" * 16, objects, True, [])
    assert line is not None and len(line["objects"]) == 1 and line["complete"] is False
    assert dataset_item("a" * 16, objects[:2], True, [])["complete"] is False  # o1 left out
    assert dataset_item("a" * 16, objects[1:2], True, [])["complete"] is True
    other = {**objects[0], "source": "human", "use_as_example": False}
    assert dataset_item("a" * 16, (other,), True, [])["complete"] is True


def test_flags_are_stored_only_when_on_and_a_flag_change_keeps_the_provenance():
    made = merge_boxes(
        (), [BoxInput(None, "c001", [0.1, 0.1, 0.2, 0.2], flags=frozenset({"difficult"}))], 100, 100, STAMP
    )
    assert made[0]["difficult"] is True
    assert "occluded" not in made[0]
    stored = [{**made[0], "source": "confirmed"}]
    same = BoxInput("o1", "c001", [0.1, 0.1, 0.2, 0.2], "confirmed", flags=frozenset({"occluded"}))
    changed = merge_boxes(stored, [same], 100, 100, LATER)[0]
    assert changed["occluded"] is True
    assert "difficult" not in changed
    assert (changed["source"], changed["at"]) == ("confirmed", STAMP)
    moved = BoxInput("o1", "c001", [0.2, 0.1, 0.2, 0.2], flags=frozenset({"occluded"}))
    assert merge_boxes(stored, [moved], 100, 100, LATER)[0]["source"] == "corrected"


def test_a_client_that_sends_no_flags_keeps_the_stored_ones_and_old_labels_read_as_off():
    old = {
        "id": "o1",
        "kind": "box",
        "class": "c001",
        "bbox": [0.1, 0.1, 0.2, 0.2],
        "source": "human",
        "at": STAMP,
    }
    assert flags_of(old) == frozenset()
    flagged = {**old, "truncated": True}
    kept = merge_boxes([flagged], [BoxInput("o1", "c001", [0.1, 0.1, 0.2, 0.2])], 100, 100, LATER)
    assert kept == (flagged,)
    cleared = merge_boxes(
        [flagged], [BoxInput("o1", "c001", [0.1, 0.1, 0.2, 0.2], flags=frozenset())], 100, 100, LATER
    )
    assert cleared == (old,)


def test_reference_boxes_keep_their_flags():
    items = [BoxInput(None, "c001", [0.1, 0.1, 0.2, 0.2], flags=frozenset({"occluded", "difficult"}))]
    made = reference_objects(items, 100, 100)[0]
    assert (made["occluded"], made["difficult"]) == (True, True)
    assert flags_of(made) == frozenset({"occluded", "difficult"})


def test_same_boxes_pair_boxes_of_one_class_within_a_pixel():
    first = [{"kind": "box", "class": "c1", "bbox": [0.1, 0.1, 0.2, 0.2]}, {"kind": "mask", "class": "c1"}]
    near = [{"kind": "box", "class": "c1", "bbox": [0.105, 0.1, 0.2, 0.2]}]
    assert same_boxes(first, near, 100, 100)
    assert not same_boxes(first, near, 1000, 100)  # 5 px at this width
    assert not same_boxes(first, [{"kind": "box", "class": "c2", "bbox": [0.1, 0.1, 0.2, 0.2]}], 100, 100)
    assert not same_boxes(first, near * 2, 100, 100)


def test_a_track_is_stored_only_when_set_kept_when_not_sent_and_cleared_with_zero():
    made = merge_boxes((), [BoxInput(None, "c001", [0.1, 0.1, 0.2, 0.2], track=3)], 100, 100, STAMP)
    assert made[0]["track"] == 3 and "interpolated" not in made[0]
    plain = merge_boxes((), [BoxInput(None, "c001", [0.1, 0.1, 0.2, 0.2])], 100, 100, STAMP)
    assert "track" not in plain[0] and track_of(plain[0]) is None
    kept = merge_boxes(made, [BoxInput("o1", "c001", [0.1, 0.1, 0.2, 0.2])], 100, 100, LATER)
    assert kept == made
    moved = merge_boxes(made, [BoxInput("o1", "c001", [0.3, 0.1, 0.2, 0.2])], 100, 100, LATER)[0]
    assert (moved["track"], moved["at"]) == (3, LATER)
    other = merge_boxes(made, [BoxInput("o1", "c001", [0.1, 0.1, 0.2, 0.2], track=5)], 100, 100, LATER)[0]
    assert (other["track"], other["at"], other["source"]) == (5, STAMP, "human")
    cleared = merge_boxes(made, [BoxInput("o1", "c001", [0.1, 0.1, 0.2, 0.2], track=0)], 100, 100, LATER)
    assert cleared == plain


def test_an_interpolated_box_is_not_an_example_until_a_person_edits_or_confirms_it():
    filled = {**merge_boxes((), [BoxInput(None, "c001", [0.1, 0.1, 0.2, 0.2], track=2)], 100, 100, STAMP)[0]}
    filled["interpolated"] = True
    assert not is_example(filled) and held_counts((filled,)) == (("c001", 1),)
    assert dataset_item("a" * 16, (filled,), True, []) is None
    same = merge_boxes([filled], [BoxInput("o1", "c001", [0.1, 0.1, 0.2, 0.2])], 100, 100, LATER)
    assert same == (filled,)
    sent = BoxInput("o1", "c001", [0.1, 0.1, 0.2, 0.2], interpolated=True)
    assert merge_boxes([filled], [sent], 100, 100, LATER) == (filled,)
    confirmed = merge_boxes(
        [filled], [BoxInput("o1", "c001", [0.1, 0.1, 0.2, 0.2], interpolated=False)], 100, 100, LATER
    )[0]
    assert "interpolated" not in confirmed and is_example(confirmed) and confirmed["track"] == 2
    moved = merge_boxes([filled], [BoxInput("o1", "c001", [0.2, 0.1, 0.2, 0.2])], 100, 100, LATER)[0]
    assert "interpolated" not in moved and (moved["source"], moved["track"]) == ("human", 2)
    forged = merge_boxes(
        (), [BoxInput(None, "c001", [0.1, 0.1, 0.2, 0.2], interpolated=True)], 100, 100, STAMP
    )
    assert "interpolated" not in forged[0]


def test_reference_boxes_keep_their_track():
    made = reference_objects([BoxInput(None, "c001", [0.1, 0.1, 0.2, 0.2], track=4)], 100, 100)[0]
    assert made["track"] == 4 and "interpolated" not in made
