"""The NumPy stand-in for RF-DETR segmentation: learning, predicting, saving and loading its class means."""

import numpy as np
from tests.continuous_learning.ml.workers.conftest import load_worker

fake = load_worker("_rfdetr_seg_fake")
GRID = fake.FAKE_GRID


def trained() -> object:
    """An engine of two classes that saw twice a red image of class 1 with its top half masked."""
    engine = fake.FakeEngine({})
    engine.build(["a", "b"], False)
    pixels = np.zeros((1, 3, 8, 8), np.float32)
    pixels[0, 0] = 1.0
    mask = np.zeros((1, GRID, GRID), bool)
    mask[0, : GRID // 2] = True
    target = [(np.zeros((1, 4)), np.asarray([1]), mask)]
    assert engine.train_step(pixels, target) > engine.train_step(pixels, target) > 0
    return engine


def test_only_the_learnt_class_is_found_with_its_mask():
    engine = trained()
    pixels = np.zeros((1, 3, 8, 8), np.float32)
    pixels[0, 0] = 1.0
    ((classes, scores, logits),) = engine.predict(pixels)
    assert classes.tolist() == [1] and logits.shape == (1, GRID, GRID) and 0 < scores[0] <= 1
    assert (logits[0, : GRID // 2] > 0).all() and (logits[0, GRID // 2 :] < 0).all()


def test_an_epoch_slows_the_learning_down():
    engine = fake.FakeEngine({})
    engine.end_epoch()
    assert engine.rate < 0.5


def test_the_saved_means_load_back_and_warm_start_a_new_engine(tmp_path):
    engine = trained()
    name = engine.save(tmp_path)
    again = fake.FakeEngine({})
    again.load(tmp_path, ["a", "b"], name)
    assert np.array_equal(again.state()["masks"], engine.state()["masks"])
    warm = fake.FakeEngine({})
    warm.build(["a", "b"], False, start=tmp_path / name)
    assert warm.seen.tolist() == [0.0, 1.0] and "numpy" in warm.versions()
