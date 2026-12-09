"""The Mask R-CNN engine without PyTorch: the boxes of masks and the size it works out."""

import sys
from pathlib import Path

import numpy as np

from continuous_learning.ml.core.runner import RUN_SCRIPT

sys.path.insert(0, str(Path(RUN_SCRIPT).parent))
try:
    import _maskrcnn
finally:
    sys.path.remove(str(Path(RUN_SCRIPT).parent))


def test_the_box_of_a_mask_is_tight_with_the_far_edge_one_pixel_past():
    masks = np.zeros((2, 10, 12), bool)
    masks[0, 2:5, 3:9] = True
    masks[1, 9, 11] = True
    assert _maskrcnn.boxes_of(masks).tolist() == [[3, 2, 9, 5], [11, 9, 12, 10]]


def test_the_resolution_of_the_parameters_wins_over_the_component_and_the_default():
    spec = {"params": {"resolution": 640}, "component": {"detector": {"size": 512}}}
    assert _maskrcnn.MaskRcnnEngine(spec).size == 640
    assert _maskrcnn.MaskRcnnEngine({"component": {"detector": {"size": 384}}}).size == 384
    engine = _maskrcnn.MaskRcnnEngine({})
    assert engine.size == _maskrcnn.DEFAULT_SIZE and engine.check_size() == _maskrcnn.CHECK_SIZE
