"""The map of labels of a dataset view of masks and polygons."""

import sys
from pathlib import Path

import numpy as np
from PIL import Image

from continuous_learning.ml.runner import RUN_SCRIPT

sys.path.insert(0, str(Path(RUN_SCRIPT).parent))
try:
    import _mask_view
finally:
    sys.path.remove(str(Path(RUN_SCRIPT).parent))


def test_polygons_with_holes_and_other_classes_paint_the_class_map():
    line = {
        "objects": [
            {
                "kind": "polygon",
                "class": "a",
                "points": [[0, 0], [1, 0], [1, 1], [0, 1]],
                "holes": [[[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]],
            },
            {"kind": "polygon", "class": "z", "points": [[0, 0], [1, 0], [1, 1]]},
            {"kind": "box", "class": "a"},
        ]
    }
    found = _mask_view.class_map(line, ["a"], (20, 20))
    assert found[1, 1] == 1 and found[10, 10] == 0


def test_a_mask_of_another_size_is_stretched_to_the_image(tmp_path):
    Image.fromarray(np.ones((5, 5), dtype=bool)).save(tmp_path / "m.png")
    found = _mask_view.class_map(
        {"objects": [{"kind": "mask", "class": "a", "png": str(tmp_path / "m.png")}]}, ["a"], (8, 6)
    )
    assert found.shape == (6, 8) and found.all()
