"""The images of the fine-tuning worker: decoded once, and the random training views made from them."""

import importlib.util
import sys

import numpy as np
from PIL import Image

from continuous_learning.ml.core.runner import RUN_SCRIPT

WORKERS = RUN_SCRIPT.parent


def load_views():
    """Import the module the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location("cls_views_under_test", WORKERS / "_cls_views.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


views = load_views()


class Session:
    def __init__(self):
        self.warnings = []

    def warning(self, code, message, params):
        self.warnings.append((code, params))


def test_load_pixels_squashes_the_images_and_warns_about_one_it_cannot_read(tmp_path):
    good = tmp_path / "a.png"
    Image.fromarray(np.full((20, 10, 3), 200, dtype=np.uint8)).save(good)
    bad = tmp_path / "b.png"
    bad.write_bytes(b"not an image")
    session = Session()
    kept, pixels = views.load_pixels([{"id": "a", "path": good}, {"id": "b", "path": bad}], 8, session)
    assert (
        [item["id"] for item in kept] == ["a"] and pixels.shape == (1, 8, 8, 3) and pixels.dtype == np.uint8
    )
    assert session.warnings == [("bad_image", {"image": "b"})]
    assert views.load_pixels([], 8, session)[1].shape == (0, 8, 8, 3)


def test_a_view_without_augmentation_is_the_image_on_a_0_to_1_scale():
    pixels = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    view = views.augment(pixels, np.random.default_rng(0), "none", False)
    assert view.dtype == np.float32 and np.allclose(view, pixels / 255.0)


def test_the_views_are_the_same_for_the_same_seed_and_stay_on_the_scale():
    pixels = np.random.default_rng(1).integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    first = views.augment(pixels, np.random.default_rng(7), "strong", True)
    again = views.augment(pixels, np.random.default_rng(7), "strong", True)
    assert np.array_equal(first, again) and first.shape == (16, 16, 3)
    assert 0.0 <= first.min() and first.max() <= 1.0
