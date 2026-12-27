"""The NumPy stand-in for Mask R-CNN: learning the colour of a class, finding it, saving and loading it."""

import numpy as np
from tests.continuous_learning.ml.workers.conftest import load_worker

fake = load_worker("_maskrcnn_fake")


def red_square() -> tuple[np.ndarray, np.ndarray]:
    """A black 8 x 8 image with a red 4 x 4 square, and the mask of the square."""
    image = np.zeros((3, 8, 8), np.float32)
    mask = np.zeros((8, 8), bool)
    mask[2:6, 2:6] = True
    image[0][mask] = 1.0
    return image, mask


def trained() -> object:
    """An engine of two classes that learnt the red square as class 1."""
    engine = fake.FakeEngine({})
    engine.build(["a", "b"], pretrained=True)
    image, mask = red_square()
    assert engine.train_step([image], [(np.zeros((1, 4)), np.asarray([1]), mask[None])]) == 0.0
    return engine


def test_the_learnt_colour_is_found_as_one_object_of_its_class():
    image, mask = red_square()
    ((labels, scores, masks),) = trained().predict([image])
    assert labels.tolist() == [1] and np.array_equal(masks[0], mask) and 0.5 < scores[0] <= 1


def test_an_engine_that_learnt_nothing_finds_nothing():
    engine = fake.FakeEngine({})
    engine.build(["a"], pretrained=False)
    ((labels, _, masks),) = engine.predict([red_square()[0]])
    assert labels.shape == (0,) and masks.shape == (0, 8, 8)


def test_the_saved_means_load_back(tmp_path):
    engine = trained()
    name = engine.save(tmp_path)
    again = fake.FakeEngine({})
    again.load(tmp_path, ["a", "b"], name)
    assert np.array_equal(again.state(), engine.state()) and again.versions() == {}
    again.load_state(np.zeros_like(engine.state()))
    assert not again.state().any()
