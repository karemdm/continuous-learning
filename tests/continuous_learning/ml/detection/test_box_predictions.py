import json

import pytest

from continuous_learning.core.errors_ml import WorkerProtocol
from continuous_learning.ml.detection.box_predictions import (
    BOXES_FILE,
    PredictedBox,
    clean_boxes,
    contained_share,
    drop_contained,
    is_number,
    read_boxes,
    suppress,
)

SIZES = {"a": (100, 50), "b": (100, 50)}


def write(tmp_path, *lines):
    path = tmp_path / BOXES_FILE
    path.write_text("".join((line if isinstance(line, str) else json.dumps(line)) + "\n" for line in lines))
    return path


def box(class_id="c1", bbox=(0.1, 0.1, 0.2, 0.2), score=0.5):
    return {"class": class_id, "bbox": list(bbox), "score": score}


def test_a_file_is_read_checked_and_clamped(tmp_path):
    path = write(
        tmp_path,
        {"image_id": "a", "boxes": [box(score=0.9), box(bbox=(0.9, 0.9, 0.5, 0.5), score=1)]},
        "",
        {"image_id": "b", "boxes": [box(bbox=(2, 2, 0.1, 0.1)), box(bbox=(0.1, 0.1, 0.001, 0.5))]},
    )
    found = read_boxes(path, {"c1"}, SIZES)
    assert found["a"] == [
        PredictedBox("c1", (0.1, 0.1, 0.2, 0.2), 0.9),
        PredictedBox("c1", (0.9, 0.9, 0.1, 0.1), 1.0),  # clamped to the image
    ]
    assert found["b"] == []  # outside, and under one pixel: dropped
    assert found["a"][0].to_json() == {"class": "c1", "bbox": [0.1, 0.1, 0.2, 0.2], "score": 0.9}


def test_a_missing_file_has_no_prediction(tmp_path):
    assert read_boxes(tmp_path / BOXES_FILE, {"c1"}, SIZES) == {}


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("not json", "not JSON"),
        ([1, 2], "not {image_id, boxes}"),
        ({"image_id": "a", "boxes": {}}, "not {image_id, boxes}"),
        ({"image_id": "z", "boxes": []}, "unexpected image"),
        ({"image_id": "a", "boxes": ["x"]}, "not an object"),
        ({"image_id": "a", "boxes": [box(bbox=(0, 0, 1))]}, "four finite"),
        ({"image_id": "a", "boxes": [{**box(), "bbox": [0, 0, True, 1]}]}, "four finite"),
        ({"image_id": "a", "boxes": [box(class_id="c9")]}, "unknown class"),
        ({"image_id": "a", "boxes": [box(score=1.5)]}, "score out of range"),
        ({"image_id": "a", "boxes": [box(score="high")]}, "score out of range"),
    ],
)
def test_a_line_that_breaks_the_format_is_a_protocol_error(tmp_path, line, reason):
    with pytest.raises(WorkerProtocol) as caught:
        read_boxes(write(tmp_path, line), {"c1"}, SIZES)
    assert reason in caught.value.params["reason"]
    assert "line 1" in caught.value.params["reason"]


def test_an_image_written_twice_is_refused(tmp_path):
    path = write(tmp_path, {"image_id": "a", "boxes": []}, {"image_id": "a", "boxes": []})
    with pytest.raises(WorkerProtocol):
        read_boxes(path, {"c1"}, SIZES)


def test_is_number_refuses_booleans_and_infinity():
    assert is_number(1) and is_number(0.5)
    assert not is_number(True) and not is_number(float("inf")) and not is_number("1")


def test_suppression_is_per_class_and_keeps_the_best_first():
    best = PredictedBox("c1", (0.1, 0.1, 0.4, 0.4), 0.9)
    copy = PredictedBox("c1", (0.12, 0.1, 0.4, 0.4), 0.8)
    other_class = PredictedBox("c2", (0.1, 0.1, 0.4, 0.4), 0.7)
    apart = PredictedBox("c1", (0.6, 0.6, 0.3, 0.3), 0.95)
    assert suppress([copy, other_class, best, apart], 0.5) == [apart, best, other_class]
    assert suppress([copy, best], 0.99) == [best, copy]  # not enough overlap at that IoU


def test_clean_boxes_applies_the_threshold_nms_and_the_cap():
    boxes = [PredictedBox("c1", (0.01 * n, 0.0, 0.01, 0.01), 0.1 + 0.001 * n) for n in range(90)]
    boxes.append(PredictedBox("c1", (0.0, 0.5, 0.1, 0.1), 0.05))
    kept = clean_boxes(boxes, score_threshold=0.1, nms_iou=0.5, max_boxes=10)
    assert len(kept) == 10 and kept[0].score == pytest.approx(0.189)
    assert all(item.score >= 0.1 for item in clean_boxes(boxes))
    assert clean_boxes(kept, score_threshold=0.1) == kept  # idempotent: a family that did it loses nothing


def test_contained_share_is_the_part_of_the_inner_box_inside_the_other():
    assert contained_share((0.2, 0.2, 0.1, 0.1), (0.0, 0.0, 0.5, 0.5)) == pytest.approx(1.0)
    assert contained_share((0.4, 0.0, 0.2, 0.1), (0.0, 0.0, 0.5, 0.5)) == pytest.approx(0.5)
    assert contained_share((0.6, 0.6, 0.1, 0.1), (0.0, 0.0, 0.5, 0.5)) == 0.0
    assert contained_share((0.1, 0.1, 0.0, 0.1), (0.0, 0.0, 0.5, 0.5)) == 0.0


def test_an_uncertain_part_of_a_better_box_of_its_class_is_not_suggested():
    person = PredictedBox("c1", (0.2, 0.1, 0.3, 0.8), 0.7)
    legs = PredictedBox("c1", (0.22, 0.5, 0.26, 0.38), 0.4)  # inside the person: NMS keeps it (IoU about 0.4)
    head = PredictedBox("c1", (0.3, 0.05, 0.1, 0.1), 0.35)  # half outside: 0.5 of it inside, below the share
    dog = PredictedBox("c2", (0.25, 0.6, 0.1, 0.1), 0.3)  # another class inside the person stays
    found = [person, legs, head, dog]
    assert suppress(found, 0.5) == found
    assert drop_contained(found, keep_from=0.8) == [person, head, dog]


def test_a_likely_or_better_box_inside_another_stays():
    adult = PredictedBox("c1", (0.2, 0.1, 0.3, 0.8), 0.6)
    child = PredictedBox("c1", (0.25, 0.5, 0.15, 0.4), 0.9)  # scores higher than the box around it
    group = PredictedBox("c1", (0.0, 0.0, 1.0, 1.0), 0.3)
    near = PredictedBox("c1", (0.3, 0.3, 0.1, 0.1), 0.5)  # inside a better box but Likely at 0.5
    assert drop_contained([adult, child, group], keep_from=0.8) == [adult, child, group]
    assert drop_contained([adult, near], keep_from=0.5) == [adult, near]
    assert drop_contained([adult, near], keep_from=0.8) == [adult]
