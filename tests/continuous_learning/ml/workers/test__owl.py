"""The NumPy side of OWLv2 by example: padding, boxes, regions, exemplar queries and the fake network."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from continuous_learning.ml.core.runner import RUN_SCRIPT

sys.path.insert(0, str(Path(RUN_SCRIPT).parent))
try:
    import _owl
finally:
    sys.path.remove(str(Path(RUN_SCRIPT).parent))


def found_of(boxes: list[list[float]], objectness: list[float], vectors: list[list[float]]) -> dict:
    """The patches of an image as the network gives them."""
    return {
        "boxes": np.asarray(boxes, dtype=np.float32),
        "objectness": np.asarray(objectness, dtype=np.float32),
        "vectors": np.asarray(vectors, dtype=np.float32),
    }


def test_pad_square_keeps_the_image_at_the_top_left_and_pads_in_grey():
    image = Image.new("RGB", (40, 20), (255, 0, 0))
    square = np.asarray(_owl.pad_square(image))
    assert square.shape == (40, 40, 3)
    assert tuple(square[0, 0]) == (255, 0, 0) and tuple(square[39, 0]) == _owl.PAD_GREY


def test_relative_boxes_turn_square_centres_into_image_shares_clipped():
    centres = np.asarray([[0.25, 0.25, 0.5, 0.5], [0.5, 0.9, 0.2, 0.4]], dtype=np.float32)
    boxes = _owl.relative_boxes(centres, 50, 100)  # a 100 x 50 image padded to a 100 square
    np.testing.assert_allclose(boxes[0], [0.0, 0.0, 0.5, 1.0], atol=1e-6)
    np.testing.assert_allclose(boxes[1], [0.4, 1.0, 0.2, 0.0], atol=1e-6)  # below the image: no height


def test_top_regions_keep_the_most_likely_objects_first():
    found = found_of(
        [[0, 0, 0.1, 0.1], [0.2, 0, 0.1, 0.1], [0.4, 0, 0.1, 0.1]], [0.1, 0.9, 0.5], [[1, 0]] * 3
    )
    regions = _owl.top_regions(found, 2)
    np.testing.assert_allclose(regions["boxes"][:, 0], [0.2, 0.4])
    assert regions["vectors"].shape == (2, 2) and regions["vectors"].dtype == np.float32


def test_query_embedding_takes_the_most_likely_patch_among_the_best_overlaps():
    found = found_of(
        [[0.1, 0.1, 0.4, 0.4], [0.12, 0.1, 0.4, 0.4], [0.6, 0.6, 0.3, 0.3]],
        [0.2, 0.8, 0.9],
        [[1, 0], [0, 1], [0.6, 0.8]],
    )
    np.testing.assert_allclose(_owl.query_embedding(found, [0.1, 0.1, 0.4, 0.4]), [0, 1])


def test_the_fake_network_gives_a_box_an_objectness_and_a_unit_vector_per_patch():
    rgb = np.full((48, 64, 3), 128, dtype=np.uint8)
    rgb[8:32, 8:32] = (250, 40, 40)
    found = _owl.FakeOwl({}).patches(rgb)
    count = _owl.FAKE_GRID**2
    assert found["boxes"].shape == (count, 4) and found["objectness"].shape == (count,)
    np.testing.assert_allclose(np.linalg.norm(found["vectors"], axis=1), 1.0, atol=1e-5)
    assert (
        float(found["boxes"].min()) >= 0.0
        and float((found["boxes"][:, :2] + found["boxes"][:, 2:]).max()) <= 1
    )
    assert int(np.argmax(found["objectness"])) // _owl.FAKE_GRID < 4  # the red square is in the top half
