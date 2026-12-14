"""The SegFormer engine: its sides and files without PyTorch, and a tiny random network (``ml``)."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from continuous_learning.ml.core.runner import RUN_SCRIPT

sys.path.insert(0, str(Path(RUN_SCRIPT).parent))
try:
    import _segformer
finally:
    sys.path.remove(str(Path(RUN_SCRIPT).parent))

TINY = {"test": {"tiny": True}, "params": {"resolution": 64}}
NEEDS_TORCH = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None,
    reason="torch and transformers are not installed",
)


def test_the_side_is_a_multiple_of_the_stride_and_at_least_one():
    assert [_segformer.snap(side) for side in (10, 256, 300, 500)] == [32, 256, 288, 512]


def test_the_tile_size_wins_and_the_config_comes_from_the_component():
    params = {"resolution": 384, "tile_size": 256}
    spec = {"params": params, "component": {"dino": {"config": {"depths": [1]}}}}
    engine = _segformer.SegformerEngine(spec)
    assert engine.size == 256 and engine.config == {"depths": [1]} and not engine.random_weights
    assert _segformer.SegformerEngine({}).size == _segformer.DEFAULT_SIZE
    assert _segformer.SegformerEngine(TINY).config == _segformer.TINY_CONFIG


def test_a_file_is_linked_or_copied_with_the_same_bytes(tmp_path):
    source = tmp_path / "a.bin"
    source.write_bytes(b"weights")
    _segformer.link_or_copy(source, tmp_path / "b.bin")
    assert (tmp_path / "b.bin").read_bytes() == b"weights"


def test_the_checkpoint_must_exist(tmp_path):
    engine = _segformer.SegformerEngine({"component": {"dino": {"weights": str(tmp_path / "none")}}})
    with pytest.raises(FileNotFoundError):
        engine.load_checkpoint(["a"])


@pytest.mark.ml
@NEEDS_TORCH
def test_a_tiny_network_learns_predicts_and_reloads(tmp_path):
    engine = _segformer.SegformerEngine(TINY)
    engine.plan(2)
    engine.build(["a", "b"], pretrained=True)
    rng = np.random.default_rng(0)
    pixels = rng.standard_normal((1, 3, 64, 64)).astype(np.float32)
    masks = rng.integers(0, 3, (1, 64, 64))
    assert np.isfinite(engine.train_step(pixels, masks))
    engine.end_epoch()
    probs = engine.predict(pixels)
    assert probs.shape == (1, 3, 64, 64) and np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
    file = engine.save(tmp_path)
    again = _segformer.SegformerEngine(TINY)
    again.load(tmp_path, ["a", "b"], file)
    assert np.allclose(again.predict(pixels), probs, atol=1e-5)
    assert set(engine.versions()) == {"torch", "transformers"}


@pytest.mark.ml
@NEEDS_TORCH
def test_a_weights_file_of_other_classes_does_not_fit(tmp_path):
    engine = _segformer.SegformerEngine(TINY)
    engine.build(["a", "b"], pretrained=False)
    file = engine.save(tmp_path)
    with pytest.raises(ValueError):
        _segformer.SegformerEngine(TINY).load(tmp_path, ["a"], file)


@pytest.mark.ml
@NEEDS_TORCH
def test_the_onnx_file_answers_the_softmax_at_the_input_side(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(RUN_SCRIPT).parent))  # run.py puts the workers on the path
    engine = _segformer.SegformerEngine(TINY)
    engine.build(["a"], pretrained=False)
    example = np.random.default_rng(1).standard_normal((2, 3, 64, 64)).astype(np.float32)
    expected = engine.export(tmp_path / "model.onnx", example)
    assert expected.shape == (2, 2, 64, 64) and (tmp_path / "model.onnx").stat().st_size > 0
    if importlib.util.find_spec("onnxruntime") is not None:
        onnxruntime = importlib.import_module("onnxruntime")
        file = str(tmp_path / "model.onnx")
        runtime = onnxruntime.InferenceSession(file, providers=["CPUExecutionProvider"])
        assert np.allclose(runtime.run(["probs"], {"image": example})[0], expected, atol=1e-4)
