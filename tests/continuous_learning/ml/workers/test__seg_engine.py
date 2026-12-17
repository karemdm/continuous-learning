"""The choice of the network of the semantic fine-tuning worker, and its NumPy stand-in."""

import sys
from pathlib import Path

import numpy as np

from continuous_learning.ml.core.runner import RUN_SCRIPT

sys.path.insert(0, str(Path(RUN_SCRIPT).parent))
try:
    import _seg_engine
    import _segformer
    import _unet
finally:
    sys.path.remove(str(Path(RUN_SCRIPT).parent))


def test_the_segformer_component_gets_the_segformer_engine():
    spec = {"component": {"dino": {"id": "segformer", "config": {"depths": [1]}}}}
    assert isinstance(_seg_engine.network(spec), _segformer.SegformerEngine)


def test_any_other_component_gets_the_unet():
    assert isinstance(_seg_engine.network({"component": {"dino": {"id": "resnet"}}}), _unet.UnetEngine)
    assert isinstance(_seg_engine.network({}), _unet.UnetEngine)


def test_the_fake_engine_learns_the_mean_colour_of_each_label_and_keeps_it(tmp_path):
    engine = _seg_engine.FakeEngine({})
    assert engine.size == _seg_engine.FAKE_SIZE
    engine.build(["c1"], pretrained=False)
    pixels = np.zeros((1, 3, 4, 4), np.float32)
    pixels[:, :, :, 2:] = 1.0
    masks = np.zeros((1, 4, 4), np.int64)
    masks[:, :, 2:] = 1
    assert engine.train_step(pixels, masks) == 0.0
    probs = engine.predict(pixels)
    assert probs.shape == (1, 2, 4, 4) and (probs.argmax(axis=1) == masks).all()
    file = engine.save(tmp_path)
    again = _seg_engine.FakeEngine({})
    again.load(tmp_path, ["c1"], file)
    assert np.array_equal(again.state(), engine.state())
