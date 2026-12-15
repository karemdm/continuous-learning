"""Tests of detection.measured_boxes."""

import pytest

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.ml.detection.box_matching import Detection, ImageBoxes
from continuous_learning.ml.detection.measured_boxes import (
    MEASURED_FILE,
    read_measured_boxes,
    scored_boxes,
    write_measured_boxes,
)
from continuous_learning.ml.versions.models import version_dir


def test_only_the_measured_images_are_kept_with_every_box_in_the_order_of_the_measure():
    images = [
        ImageBoxes("b", [], [Detection("cat", [0.1, 0.1, 0.2, 0.2], 0.05)]),
        ImageBoxes(
            "a", [], [Detection("cat", [0.0, 0.0, 0.5, 0.5], 0.9), Detection("dog", [0, 0, 1, 1], 0.01)]
        ),
        ImageBoxes("c", [], []),
    ]
    kept = scored_boxes(images, [{"image_id": "a"}, {"image_id": "b"}])
    assert list(kept) == ["b", "a"]
    low = {"class": "dog", "bbox": [0, 0, 1, 1], "score": 0.01}  # under any score threshold
    assert kept["a"]["boxes"][1] == low


def test_the_scored_boxes_are_written_and_read_back(tmp_path):
    version_dir(tmp_path, 1).mkdir(parents=True)
    assert read_measured_boxes(tmp_path, 1) is None  # measured before they were kept
    boxes = {"z": {"boxes": []}, "a": {"boxes": [{"class": "cat", "bbox": [0, 0, 1, 1], "score": 0.5}]}}
    write_measured_boxes(tmp_path, 1, boxes)
    found = read_measured_boxes(tmp_path, 1)
    assert found == boxes and list(found) == ["z", "a"]


def test_a_damaged_file_is_refused(tmp_path):
    folder = version_dir(tmp_path, 1)
    folder.mkdir(parents=True)
    (folder / MEASURED_FILE).write_text('{"format_version": 1, "images": []}', encoding="utf-8")
    with pytest.raises(DamagedFile):
        read_measured_boxes(tmp_path, 1)
