"""The MobileSAM adapter: the contract of the SAM worker on the real network with random weights (needs
``torch`` and ``mobile_sam``, the ``mobilesam`` extra; skipped otherwise)."""

import numpy as np
import pytest

from continuous_learning.ml.workers import _mobilesam as mobile

pytestmark = pytest.mark.ml

HEIGHT, WIDTH = 40, 60


@pytest.fixture(scope="module")
def adapter():
    pytest.importorskip("torch")
    pytest.importorskip("mobile_sam")
    spec = {
        "component": {"id": "mobilesam", "model": "vit_t", "weights": None},
        "test": {"random_weights": True},
    }
    built = mobile.MobileSamAdapter(spec)
    built.load()
    return built


@pytest.fixture(scope="module")
def picture():
    generator = np.random.default_rng(0)
    return generator.integers(0, 256, (HEIGHT, WIDTH, 3), dtype=np.uint8)


def test_a_missing_weights_file_is_refused():
    pytest.importorskip("torch")
    with pytest.raises(FileNotFoundError):
        mobile.MobileSamAdapter({"component": {"model": "vit_t", "weights": "/no/such/file.pt"}}).load()


def test_the_embedding_has_the_shape_of_sam_and_is_deterministic(adapter, picture):
    first, again = adapter.encode(picture), adapter.encode(picture)
    assert first["image_embed"].shape == (1, 256, 64, 64) and first["image_embed"].dtype == np.float32
    assert np.allclose(first["image_embed"], again["image_embed"], atol=1e-4)


def test_decode_gives_three_masks_for_one_point_one_for_a_box_and_none_for_nothing_to_ask(adapter, picture):
    features = adapter.encode(picture)
    point = np.asarray([[10.0, 20.0]], dtype=np.float32)
    masks, scores = adapter.decode(features, (HEIGHT, WIDTH), point, np.ones(1, dtype=np.int32), None, True)
    assert masks.shape == (3, HEIGHT, WIDTH) and masks.dtype == bool and scores.shape == (3,)
    box = np.asarray([5.0, 5.0, 40.0, 30.0], dtype=np.float32)
    boxed, boxed_scores = adapter.decode(
        features, (HEIGHT, WIDTH), np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=np.int32), box, False
    )
    assert boxed.shape == (1, HEIGHT, WIDTH) and boxed_scores.shape == (1,)


def test_a_batch_of_points_gives_low_resolution_logits_over_the_whole_image(adapter, picture):
    features = adapter.encode(picture)
    coords = np.asarray([[10.0, 10.0], [50.0, 30.0]], dtype=np.float32)
    logits, scores = adapter.decode_points(features, (HEIGHT, WIDTH), coords)
    assert logits.shape == (2, 3, adapter.low_res, adapter.low_res) and scores.shape == (2, 3)
