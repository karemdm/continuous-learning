import pytest

from continuous_learning.labeling.checks.box_checks import (
    box_issues,
    boxes_of,
    contains,
    cut_boxes,
    duplicate_boxes,
    nested_boxes,
    tiny_boxes,
)
from continuous_learning.labeling.checks.issues import CUT, DUPLICATE, INSIDE, TINY, Limits

LIMITS = Limits()


def box(object_id, bbox, class_id="c001"):
    return {"id": object_id, "kind": "box", "class": class_id, "bbox": bbox}


def kinds(issues):
    return [(item.object_id, item.kind) for item in issues]


def test_only_well_formed_boxes_are_read():
    objects = [
        box("o1", [0.1, 0.1, 0.2, 0.2]),
        {"id": "o2", "kind": "polygon", "class": "c001", "points": []},
        box("o3", [0.1, 0.1, 0.2]),
        box("o4", ["a", 0, 0, 0]),
    ]
    assert boxes_of(objects) == [("o1", "c001", [0.1, 0.1, 0.2, 0.2])]


def test_a_box_under_the_area_threshold_is_tiny_and_the_numbers_come_with_it():
    boxes = boxes_of([box("o1", [0.2, 0.2, 0.01, 0.01]), box("o2", [0.2, 0.2, 0.3, 0.3])])
    [issue] = tiny_boxes(boxes, 1000, 500, LIMITS)
    assert (issue.object_id, issue.kind) == ("o1", TINY)
    assert issue.values == {"area": 0.0001, "min_area": 0.0005, "width_px": 10.0, "height_px": 5.0}


def test_the_area_threshold_is_exclusive_and_a_zero_area_box_is_tiny():
    exact = boxes_of([box("o1", [0, 0.2, 0.05, 0.01])])  # 0.0005 exactly
    assert tiny_boxes(exact, 100, 100, LIMITS) == []
    assert tiny_boxes(exact, 100, 100, Limits(min_area=0.0006)) != []
    flat = boxes_of([box("o2", [0.1, 0.1, 0.0, 0.3])])
    assert tiny_boxes(flat, 100, 100, LIMITS)[0].values["area"] == 0.0


def test_two_boxes_of_one_class_above_the_iou_threshold_are_duplicates_on_the_later_one():
    boxes = boxes_of([box("o1", [0.1, 0.1, 0.4, 0.4]), box("o2", [0.101, 0.1, 0.4, 0.4])])
    [issue] = duplicate_boxes(boxes, LIMITS)
    assert (issue.object_id, issue.kind, issue.values["other"]) == ("o2", DUPLICATE, "o1")
    assert 0.9 < issue.values["iou"] < 1


def test_duplicates_need_the_same_class_and_an_iou_strictly_above_the_threshold():
    other_class = boxes_of([box("o1", [0.1, 0.1, 0.4, 0.4]), box("o2", [0.1, 0.1, 0.4, 0.4], "c002")])
    assert duplicate_boxes(other_class, LIMITS) == []
    same = boxes_of([box("o1", [0.1, 0.1, 0.4, 0.4]), box("o2", [0.1, 0.1, 0.4, 0.4])])
    assert duplicate_boxes(same, Limits(duplicate_iou=1.0)) == []
    assert kinds(duplicate_boxes(same, Limits(duplicate_iou=0.99))) == [("o2", DUPLICATE)]


def test_three_identical_boxes_give_a_pair_for_each_later_box():
    boxes = boxes_of([box(f"o{n}", [0.1, 0.1, 0.4, 0.4]) for n in (1, 2, 3)])
    found = [(item.object_id, item.values["other"]) for item in duplicate_boxes(boxes, LIMITS)]
    assert found == [("o2", "o1"), ("o3", "o1"), ("o3", "o2")]


def test_a_box_fully_inside_another_of_its_class_is_nested_on_the_inner_one():
    boxes = boxes_of([box("o1", [0.1, 0.1, 0.6, 0.6]), box("o2", [0.2, 0.2, 0.2, 0.2])])
    [issue] = nested_boxes(boxes, LIMITS)
    assert (issue.object_id, issue.kind, issue.values["other"]) == ("o2", INSIDE, "o1")
    assert issue.values["share"] == round(0.04 / 0.36, 6)


def test_a_nested_box_of_another_class_or_only_overlapping_is_not_reported():
    other_class = boxes_of([box("o1", [0.1, 0.1, 0.6, 0.6]), box("o2", [0.2, 0.2, 0.2, 0.2], "c002")])
    assert nested_boxes(other_class, LIMITS) == []
    partial = boxes_of([box("o1", [0.1, 0.1, 0.4, 0.4]), box("o2", [0.4, 0.4, 0.4, 0.4])])
    assert nested_boxes(partial, LIMITS) == []


def test_sharing_a_side_counts_as_inside_and_a_near_duplicate_is_left_to_the_duplicate_check():
    shared = boxes_of([box("o1", [0.1, 0.1, 0.6, 0.6]), box("o2", [0.1, 0.1, 0.3, 0.3])])
    assert kinds(nested_boxes(shared, LIMITS)) == [("o2", INSIDE)]
    same = boxes_of([box("o1", [0.1, 0.1, 0.4, 0.4]), box("o2", [0.1, 0.1, 0.4, 0.4])])
    assert nested_boxes(same, LIMITS) == []
    assert contains([0.1, 0.1, 0.4, 0.4], [0.1 - 1e-7, 0.1, 0.4, 0.4])
    assert not contains([0.1, 0.1, 0.4, 0.4], [0.09, 0.1, 0.4, 0.4])


def test_a_box_on_the_image_edge_is_cut_and_the_sides_are_named():
    boxes = boxes_of(
        [
            box("o1", [0.0, 0.2, 0.3, 0.3]),
            box("o2", [0.7, 0.7, 0.3, 0.3]),
            box("o3", [0.0, 0.0, 1.0, 1.0]),
            box("o4", [0.1, 0.1, 0.3, 0.3]),
        ]
    )
    found = {item.object_id: item.values["sides"] for item in cut_boxes(boxes, 100, 100, LIMITS)}
    assert found == {"o1": "left", "o2": "right,bottom", "o3": "left,top,right,bottom"}


def test_the_edge_is_exact_unless_a_margin_is_given():
    near = boxes_of([box("o1", [0.01, 0.2, 0.3, 0.3])])  # 1 px from the left of 100
    assert cut_boxes(near, 100, 100, LIMITS) == []
    assert kinds(cut_boxes(near, 100, 100, Limits(edge_margin_px=1.0))) == [("o1", CUT)]
    assert cut_boxes(near, 100, 100, Limits(edge_margin_px=0.5)) == []
    rounded = boxes_of([box("o2", [0.2, 0.2, 0.800001, 0.3])])  # 1e-6 past the edge by rounding
    assert kinds(cut_boxes(rounded, 100, 100, LIMITS)) == [("o2", CUT)]


@pytest.mark.parametrize("size", [(0, 0), (1, 1)])
def test_a_degenerate_image_size_does_not_divide_by_zero(size):
    boxes = boxes_of([box("o1", [0.0, 0.0, 0.5, 0.5])])
    assert cut_boxes(boxes, *size, Limits(edge_margin_px=2.0))


def test_every_box_check_runs_on_a_label_and_other_kinds_are_left_alone():
    objects = [
        box("o1", [0.0, 0.0, 0.6, 0.6]),
        box("o2", [0.1, 0.1, 0.2, 0.2]),
        box("o3", [0.5, 0.5, 0.001, 0.001]),
        {"id": "o4", "kind": "mask", "class": "c001", "png": "x", "bbox": [0, 0, 1, 1]},
    ]
    assert kinds(box_issues(objects, 100, 100, LIMITS)) == [
        ("o3", TINY),
        ("o2", INSIDE),
        ("o3", INSIDE),
        ("o1", CUT),
    ]
    assert box_issues([], 100, 100, LIMITS) == []
