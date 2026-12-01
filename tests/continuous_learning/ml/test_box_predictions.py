import json

import pytest

from continuous_learning.core.errors import WorkerProtocol
from continuous_learning.ml.box_predictions import (
    BOXES_FILE,
    PredictedBox,
    clean_boxes,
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
