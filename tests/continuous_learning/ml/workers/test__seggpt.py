"""The SegGPT helpers of the regions worker: prompt choice, painting and the tiny network (needs ``torch`` and
``transformers``; skipped otherwise)."""

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torch")
pytest.importorskip("transformers")
seggpt = pytest.importorskip("continuous_learning.ml.workers._seggpt")

pytestmark = pytest.mark.ml


def test_the_first_shot_is_the_largest_region_and_the_next_is_the_most_unlike():
    looks = [np.array([1.0, 0.0]), np.array([0.99, 0.14]), np.array([0.0, 1.0])]
    assert seggpt.choose_shots([0.2, 0.5, 0.1], looks, 2) == [1, 2]
    assert seggpt.choose_shots([0.2, 0.5, 0.1], looks, 1) == [1]


def test_a_tie_goes_to_the_earlier_image_and_there_are_never_more_shots_than_images():
    looks = [np.array([1.0, 0.0]), np.array([0.0, 1.0])]
    assert seggpt.choose_shots([0.3, 0.3], looks, 4) == [0, 1]


def test_a_mask_is_painted_white_on_black_and_a_picture_is_normalised():
    mask = np.zeros((seggpt.SIDE, seggpt.SIDE), dtype=bool)
    mask[:, :10] = True
    painted = seggpt.paint(mask)
    assert painted.shape == (seggpt.SIDE, seggpt.SIDE, 3) and painted[0, 0].tolist() == [255, 255, 255]
    assert painted[0, 20].tolist() == [0, 0, 0]
    tensor = seggpt.to_tensor(np.zeros((seggpt.SIDE, seggpt.SIDE, 3), dtype=np.uint8))
    assert tuple(tensor.shape) == (3, seggpt.SIDE, seggpt.SIDE) and float(tensor.max()) < 0


def test_a_flat_picture_has_a_zero_thumbnail_and_another_has_unit_length():
    flat = seggpt.thumbnail(Image.new("RGB", (30, 20), (9, 9, 9)))
    assert not flat.any()
    noisy = Image.fromarray(np.random.default_rng(0).integers(0, 255, (30, 20, 3), dtype=np.uint8))
    assert abs(float(np.linalg.norm(seggpt.thumbnail(noisy))) - 1.0) < 1e-5


def test_the_weights_file_is_needed_without_the_tiny_network(tmp_path):
    with pytest.raises(FileNotFoundError):
        seggpt.build_model(tmp_path / "missing.safetensors", False, "cpu")
    with pytest.raises(FileNotFoundError):
        seggpt.build_model(None, False, "cpu")


def test_the_tiny_network_gives_one_probability_per_pixel_and_ensembles_shots():
    model = seggpt.build_model(None, True, "cpu")
    rng = np.random.default_rng(1)
    picture = rng.integers(0, 255, (seggpt.SIDE, seggpt.SIDE, 3), dtype=np.uint8)
    mask = np.zeros((seggpt.SIDE, seggpt.SIDE), dtype=bool)
    mask[:, :100] = True
    for shots, ensemble in ((1, True), (2, True), (2, False)):
        found = seggpt.region_probability(model, picture, [(picture, mask)] * shots, ensemble)
        assert found.shape == (seggpt.SIDE, seggpt.SIDE) and found.dtype == np.float32
        assert 0.0 <= float(found.min()) and float(found.max()) <= 1.0
