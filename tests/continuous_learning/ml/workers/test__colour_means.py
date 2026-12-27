"""The mean colours the NumPy stand-ins share: starting, saving, loading and the state."""

import numpy as np
from tests.continuous_learning.ml.workers.conftest import load_worker

means = load_worker("_colour_means")


def test_build_starts_one_row_per_class_and_the_background_at_zero():
    engine = means.ColourMeans()
    engine.build(["a", "b"], pretrained=True)
    assert engine.colours.shape == (3, 3) and not engine.colours.any() and not engine.counts.any()


def test_saved_means_load_back_and_the_state_is_a_copy(tmp_path):
    engine = means.ColourMeans()
    engine.build(["a"], pretrained=False)
    engine.colours[1] = (1.0, 0.0, 0.0)
    file = engine.save(tmp_path)
    again = means.ColourMeans()
    again.load(tmp_path, ["a"], file)
    assert file == means.MODEL_FILE and np.array_equal(again.colours, engine.colours)
    state = again.state()
    state[1] = 0.0
    assert again.colours[1, 0] == 1.0
    again.load_state(state)
    assert not again.colours.any() and again.versions() == {}
