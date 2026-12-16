"""The RF-DETR segmentation engine: the real network with random weights (marked ``ml``; skipped without
``torch``, ``transformers`` and ``scipy``, the ``rfdetr`` extra)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.core.runner import RUN_SCRIPT

sys.path.insert(0, str(Path(RUN_SCRIPT).parent))
try:
    import _rfdetr_seg as seg
finally:
    sys.path.remove(str(Path(RUN_SCRIPT).parent))

pytestmark = pytest.mark.ml


@pytest.fixture(scope="module")
def engine():
    for name in ("torch", "transformers", "scipy"):
        pytest.importorskip(name)
    component = Components().get("rfdetr-seg")
    config = component.variant_config(component.variant("seg_nano"))
    config.pop("resolution")
    built = seg.RfDetrSegEngine(
        {"test": {"random_weights": True}, "component": {"detector": {"config": config, "size": 312}}}
    )
    built.size = built.check_size()
    built.random_weights = True
    built.build(["a", "b"], pretrained=False)
    return built


def test_the_grid_of_the_masks_is_the_input_over_the_downsample_ratio(engine):
    assert engine.grid() == engine.size // 4


@pytest.mark.slow
def test_a_step_with_masks_gives_a_finite_loss_and_the_prediction_gives_a_mask_per_query(engine):
    grid, size = engine.grid(), engine.size
    pixels = np.random.default_rng(0).standard_normal((2, 3, size, size)).astype(np.float32)
    mask = np.zeros((1, grid, grid), bool)
    mask[0, 2:10, 3:12] = True
    boxes = np.asarray([[0.2, 0.2, 0.3, 0.3]], np.float32)
    targets = [(boxes, np.asarray([0], np.int64), mask), (boxes, np.asarray([1], np.int64), mask)]
    assert np.isfinite(engine.train_step(pixels, targets))
    engine.end_epoch()
    labels, scores, logits = engine.predict(pixels)[0]
    assert len(labels) == len(scores) == logits.shape[0] <= seg.MAX_INSTANCES
    assert logits.shape[1:] == (grid, grid) and bool(np.all((scores >= 0) & (scores <= 1)))
    assert np.all(np.diff(scores) <= 1e-6)  # the best queries first


def test_the_export_gives_the_mask_logits_after_the_scores_and_the_boxes(engine, tmp_path):
    pytest.importorskip("onnx")
    pixels = np.random.default_rng(2).standard_normal((1, 3, engine.size, engine.size)).astype(np.float32)
    scores, boxes, masks = engine.export(Path(tmp_path / "model.onnx"), pixels)
    assert engine.OUTPUTS == ("scores", "boxes", "masks") and (tmp_path / "model.onnx").is_file()
    assert scores.shape[:2] == boxes.shape[:2] == masks.shape[:2] and boxes.shape[2] == 4
    assert masks.shape[2:] == (engine.grid(), engine.grid())
