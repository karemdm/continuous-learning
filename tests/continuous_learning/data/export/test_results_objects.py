"""Tests of export.results_objects."""

import numpy as np

from continuous_learning.data.export.results_objects import (
    coco_results,
    object_cells,
    objects_of,
    pixels,
    segmentation,
)
from continuous_learning.data.media.image_records import ImageRecord
from continuous_learning.labeling.shapes.mask_files import write_mask
from continuous_learning.labeling.shapes.mask_pixels import encode_png
from continuous_learning.projects.project_models import ProjectClass

IMAGE = "a" * 16
RECORD = ImageRecord(IMAGE, "a.jpg", (), ".jpg", "x", 1, 40, 20, "2026-01-01", "g")
CLASSES = {"c001": ProjectClass("c001", "Crack", "#ff0000", "segmentation")}


def test_pixels_scale_a_relative_box():
    assert pixels([0.5, 0.25, 0.5, 0.5], 40, 20) == [20.0, 5.0, 20.0, 10.0]


def test_a_mask_answer_is_traced_into_a_polygon_in_pixels(tmp_path):
    mask = np.zeros((20, 40), dtype=bool)
    mask[5:15, 10:30] = True
    write_mask(tmp_path, IMAGE, "s1-0000.png", encode_png(mask))
    guess = {
        "kind": "mask",
        "class": "c001",
        "png": f"masks/{IMAGE}/s1-0000.png",
        "bbox": [0.25, 0.25, 0.5, 0.5],
    }
    rings = segmentation(tmp_path, RECORD, guess)
    assert len(rings) == 1
    xs, ys = rings[0][0::2], rings[0][1::2]
    assert (min(xs), max(xs), min(ys), max(ys)) == (10.0, 30.0, 5.0, 15.0)
    assert segmentation(tmp_path, RECORD, {**guess, "png": "masks/elsewhere/x.png"}) == []
    assert segmentation(tmp_path, RECORD, {"kind": "box", "bbox": [0, 0, 1, 1]}) == []


def test_objects_cells_and_coco(tmp_path):
    guesses = [
        {
            "kind": "box",
            "class": "c001",
            "bbox": [0, 0, 0.5, 0.5],
            "score": 0.9,
            "level": "likely",
            "model": 3,
        },
        {
            "kind": "box",
            "class": "c009",
            "bbox": [0, 0, 0.1, 0.1],
            "score": 0.2,
            "level": "uncertain",
            "model": 3,
        },
    ]
    row = objects_of(tmp_path, RECORD, guesses, CLASSES)
    assert row["version"] == 3 and [item["answer"] for item in row["objects"]] == ["Crack", ""]
    assert object_cells(row) == {
        "image_id": IMAGE,
        "file": "a.jpg",
        "objects": 2,
        "likely": 1,
        "uncertain": 1,
        "version": 3,
    }
    coco = coco_results(tuple(CLASSES.values()), [row])
    assert coco["images"] == [{"id": 1, "file_name": "a.jpg", "width": 40, "height": 20}]
    assert len(coco["annotations"]) == 1  # the class that is gone is left out
    assert (
        coco["annotations"][0]["bbox"] == [0.0, 0.0, 20.0, 10.0] and coco["annotations"][0]["area"] == 200.0
    )
    assert coco["annotations"][0]["score"] == 0.9
