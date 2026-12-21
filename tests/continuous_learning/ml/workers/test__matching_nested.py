import numpy as np

from continuous_learning.ml.workers import _matching_nested as nested

WHOLE = [0.1, 0.1, 0.6, 0.6]
PART = [0.2, 0.2, 0.1, 0.1]


def disk_and_square():
    """Masks of a 20 x 20 image: a square object, a part of it, and the background around it."""
    masks = np.zeros((3, 20, 20), dtype=bool)
    masks[0, 4:12, 4:12] = True
    masks[1, 5:7, 5:7] = True
    masks[2] = ~masks[0]
    boxes = np.asarray([[0.2, 0.2, 0.4, 0.4], [0.25, 0.25, 0.1, 0.1], [0.0, 0.0, 1.0, 1.0]], dtype=np.float32)
    return masks, boxes


def test_shares_of_boxes_and_masks():
    assert round(nested.box_share(PART, WHOLE), 6) == 1.0
    assert round(nested.box_share(WHOLE, PART), 6) == round(1 / 36, 6)
    assert nested.box_share([0, 0, 0, 0], WHOLE) == 0.0
    inner = np.zeros((4, 4), dtype=bool)
    inner[:2, :2] = True
    assert (
        nested.mask_share(inner, inner) == 1.0 and nested.mask_share(np.zeros((4, 4), dtype=bool), inner) == 0
    )


def test_a_box_part_goes_even_when_it_scores_above_the_whole_and_only_above_the_threshold():
    boxes = np.asarray([WHOLE, PART, PART], dtype=np.float32)
    labels = np.asarray([0, 0, 1])
    assert nested.left_out(boxes, labels, np.asarray([0.6, 0.95, 0.9]), 0.5) == {1}  # another class stays
    assert nested.left_out(boxes, labels, np.asarray([0.4, 0.95, 0.9]), 0.5) == set()  # a doubtful whole


def test_a_box_over_the_whole_image_holds_nothing():
    boxes = np.asarray([[0.0, 0.0, 1.0, 1.0], PART], dtype=np.float32)
    assert nested.left_out(boxes, np.asarray([0, 0]), np.asarray([0.9, 0.9]), 0.5) == set()


def test_with_masks_the_background_and_the_part_go_and_the_object_stays():
    masks, boxes = disk_and_square()
    labels = np.zeros(3, dtype=np.int64)
    assert nested.left_out(boxes, labels, np.asarray([0.8, 0.95, 0.9]), 0.5, masks) == {1, 2}


def test_two_equal_regions_keep_the_first():
    boxes = np.asarray([WHOLE, WHOLE], dtype=np.float32)
    assert nested.left_out(boxes, np.asarray([0, 0]), np.asarray([0.6, 0.9]), 0.5) == {1}
