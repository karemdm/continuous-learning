"""The networks of the DETR fine-tuning worker: the NumPy stand-in and the choice of the engine."""

import sys
from pathlib import Path

import numpy as np
import pytest

from continuous_learning.ml.core.runner import RUN_SCRIPT

sys.path.insert(0, str(Path(RUN_SCRIPT).parent))
try:
    import _deimv2
    import _det_engine
    import _dfine
    import _rfdetr
finally:
    sys.path.remove(str(Path(RUN_SCRIPT).parent))


def test_the_engine_follows_the_component_of_the_job():
    assert _det_engine.engine_class({"component": {"detector": {"id": "dfine"}}}) is _dfine.DFineEngine
    assert _det_engine.engine_class({"component": {"detector": {"id": "deimv2"}}}) is _deimv2.DeimEngine
    assert _det_engine.engine_class({"component": {"detector": {"id": "rfdetr"}}}) is _rfdetr.RfDetrEngine
    assert _det_engine.engine_class({"component": {"detector": {"id": "other"}}}) is _rfdetr.RfDetrEngine
    assert _det_engine.engine_class({}) is _rfdetr.RfDetrEngine


def test_the_fake_engine_learns_the_box_of_a_class_and_scores_its_colour():
    engine = _det_engine.FakeEngine({})
    engine.build(["a", "b"], False)
    image = np.full((1, 3, _det_engine.FAKE_SIZE, _det_engine.FAKE_SIZE), 0.2, np.float32)
    target = (np.array([[0.5, 0.5, 0.2, 0.2]], np.float32), np.array([1]))
    for _ in range(20):
        engine.train_step(image, [target])
    boxes, classes, scores = engine.predict(image)[0]
    assert classes.tolist() == [1] and scores[0] == pytest.approx(1.0, abs=1e-4)
    assert boxes[0].tolist() == pytest.approx([0.4, 0.4, 0.2, 0.2], abs=1e-4)


def test_the_fake_engine_saves_and_loads_its_means(tmp_path):
    engine = _det_engine.FakeEngine({})
    engine.build(["a"], False)
    engine.train_step(np.ones((1, 3, 4, 4), np.float32), [(np.array([[0.5, 0.5, 0.2, 0.2]]), np.array([0]))])
    name = engine.save(tmp_path)
    again = _det_engine.FakeEngine({})
    again.load(tmp_path, ["a"], name)
    assert np.allclose(again.boxes, engine.boxes) and again.seen.tolist() == [1.0]
    assert again.versions() == {"numpy": np.__version__}
