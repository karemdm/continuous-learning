"""Shared fixtures and helpers of the tests in this folder."""

import json

import numpy as np
import pytest
from PIL import Image
from tests.continuous_learning.data.conftest import HEIGHT, WIDTH, corners, rect_mask

from continuous_learning.labeling.shapes.mask_pixels import rle_encode

SEGMENTATION = "segmentation"
CELL_RECT = (4, 4, 24, 24)
DUST_RECT = (16, 10, 40, 30)


@pytest.fixture
def pid(stack):
    return stack[0].create("Cells", types=[SEGMENTATION, "detection"]).id


def ring_mask():
    """A Cell with a hole, only expressible as a run-length or a mask."""
    mask = rect_mask(44, 4, 58, 36)
    mask[10:30, 48:54] = False
    return mask


def write_coco(root):
    ring = rle_encode(ring_mask())
    data = {
        "images": [{"id": 1, "file_name": "a.jpg"}, {"id": 2, "file_name": "b.jpg"}],
        "annotations": [
            {"id": 3, "image_id": 1, "category_id": 1, "segmentation": ring},
            {"id": 1, "image_id": 1, "category_id": 1, "segmentation": [corners(*CELL_RECT)]},
            {"id": 2, "image_id": 1, "category_id": 2, "segmentation": [corners(*DUST_RECT)]},
        ],
        "categories": [{"id": 1, "name": "Cell"}, {"id": 2, "name": "Dust"}],
    }
    path = root / "ann.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def write_masks(root):
    pixels = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    pixels[rect_mask(*CELL_RECT)] = 1
    pixels[rect_mask(*DUST_RECT)] = 2
    pixels[ring_mask()] = 1
    Image.fromarray(pixels).save(root / "images" / "a.png")
    Image.fromarray(np.zeros((HEIGHT, WIDTH), dtype=np.uint8)).save(root / "images" / "b.png")
    (root / "classes.txt").write_text("background\nCell\nDust\n", encoding="utf-8")
    return root


@pytest.fixture
def pictures(tmp_path, make_image):
    root = tmp_path / "set"
    make_image(root / "images" / "a.jpg", seed=1, size=(WIDTH, HEIGHT))
    make_image(root / "images" / "b.jpg", seed=2, size=(WIDTH, HEIGHT))
    return root
