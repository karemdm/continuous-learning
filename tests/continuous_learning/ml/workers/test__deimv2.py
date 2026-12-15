"""The DEIMv2 engine: the input side, the names it uses, and the real network with random weights.

The real network needs the model code, downloaded on demand: those tests read it through ``deimv2_code``.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.core.runner import RUN_SCRIPT

WORKERS = str(Path(RUN_SCRIPT).parent)
if WORKERS not in sys.path:  # the engine imports its sibling ``_deimv2_code`` as a top-level module
    sys.path.insert(0, WORKERS)
import _deimv2  # noqa: E402
import _rfdetr  # noqa: E402


def detector(variant: str, code: dict | None = None) -> dict:
    """The detector block of a spec for a variant of the component, as the server writes it."""
    component = Components().get("deimv2")
    config = component.variant_config(component.variant(variant))
    size = config.pop("resolution")
    block = {"id": "deimv2", "config": config, "size": size, "mean": [0.0] * 3, "std": [1.0] * 3}
    return {**block, "code": code} if code else block


def spec(variant: str = "n", resolution: str = "auto", code: dict | None = None) -> dict:
    return {"params": {"resolution": resolution}, "component": {"detector": detector(variant, code)}}


def test_the_input_side_is_a_multiple_of_the_stride_and_defaults_to_the_one_of_the_variant():
    assert _deimv2.DeimEngine(spec("atto")).size == 320
    assert _deimv2.DeimEngine(spec("femto")).size == 416
    assert _deimv2.DeimEngine(spec("n")).size == 640
    assert _deimv2.DeimEngine(spec("n", "500")).size == 512
    assert _deimv2.DeimEngine(spec("n", "10")).size == _deimv2.STRIDE


def test_the_engine_reuses_the_loop_of_rfdetr_with_its_own_network_names():
    engine = _deimv2.DeimEngine(spec())
    assert isinstance(engine, _rfdetr.RfDetrEngine)
    assert engine.BACKBONE_PREFIX == "backbone" and engine.BACKBONE_FACTOR == _deimv2.BACKBONE_LR_FACTOR < 1
    assert engine.check_size() == _deimv2.CHECK_SIZE and engine.check_size() % _deimv2.STRIDE == 0
    assert engine.export_function() is _deimv2.deim_export_forward
    engine.prepare_export(None)  # nothing to fix before the export


def test_a_missing_weights_file_is_reported(deimv2_code):
    block = {**detector("n", deimv2_code), "weights": "/nope"}
    engine = _deimv2.DeimEngine({**spec(), "component": {"detector": block}})
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("scipy")
    with pytest.raises(FileNotFoundError):
        engine.build(["a"], pretrained=True)


def test_a_spec_without_the_downloaded_code_is_refused_before_anything_is_built():
    pytest.importorskip("torch")
    with pytest.raises(FileNotFoundError, match="not downloaded"):
        _deimv2.DeimEngine(spec()).build(["a"], pretrained=False)


@pytest.mark.ml
@pytest.mark.parametrize("variant", ["atto", "femto", "pico", "n"])
def test_every_variant_trains_a_step_and_predicts_with_random_weights(variant, deimv2_code):
    for name in ("torch", "torchvision", "scipy"):
        pytest.importorskip(name)
    engine = _deimv2.DeimEngine({**spec(variant, code=deimv2_code), "test": {"random_weights": True}})
    engine.size = engine.check_size()
    engine.plan(1, 1)
    engine.build(["a", "b"], pretrained=False)
    pixels = np.random.default_rng(0).random((2, 3, engine.size, engine.size)).astype(np.float32)
    targets = [
        (np.asarray([[0.5, 0.5, 0.4, 0.4]], np.float32), np.asarray([0], np.int64)),
        (np.zeros((0, 4), np.float32), np.zeros(0, np.int64)),  # an image with no box
    ]
    assert np.isfinite(engine.train_step(pixels, targets))
    engine.end_epoch()
    boxes, labels, scores = engine.predict(pixels)[0]
    assert boxes.shape[1] == 4 and len(labels) == len(scores) and 0 <= scores.min() <= scores.max() <= 1
    assert set(engine.versions()) == {"torch", "torchvision"}


@pytest.mark.ml
def test_weights_are_copied_wherever_the_shape_fits_and_the_class_heads_are_left(tmp_path, deimv2_code):
    for name in ("torch", "torchvision", "scipy"):
        pytest.importorskip(name)
    save_file = pytest.importorskip("safetensors.torch").save_file
    first = _deimv2.DeimEngine({**spec("atto", code=deimv2_code), "test": {"random_weights": True}})
    first.build(["a", "b", "c"], pretrained=False)
    save_file(first.state(), str(tmp_path / "model.safetensors"))
    second = _deimv2.DeimEngine(
        {
            **spec("atto"),
            "component": {
                "detector": {**detector("atto", deimv2_code), "weights": str(tmp_path / "model.safetensors")}
            },
        }
    )
    second.build(["a", "b"], pretrained=True)
    assert any("score_head" in name for name in second.dropped)
    own = second.model.state_dict()
    assert np.allclose(
        own["backbone.stem.stem1.conv.weight"].numpy(),
        first.state()["backbone.stem.stem1.conv.weight"].numpy(),
    )
