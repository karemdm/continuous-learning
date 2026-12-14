"""The ONNX wrapper of the SegFormer: the softmax at the side of the input (``ml``, needs torch)."""

import sys
from pathlib import Path

import numpy as np
import pytest

from continuous_learning.ml.core.runner import RUN_SCRIPT

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

sys.path.insert(0, str(Path(RUN_SCRIPT).parent))
try:
    import _segformer
    import _segformer_onnx
finally:
    sys.path.remove(str(Path(RUN_SCRIPT).parent))


@pytest.mark.ml
def test_the_wrapper_answers_what_the_engine_predicts():
    engine = _segformer.SegformerEngine({"test": {"tiny": True}, "params": {"resolution": 64}})
    engine.build(["a", "b"], pretrained=False)
    pixels = np.random.default_rng(0).standard_normal((1, 3, 64, 64)).astype(np.float32)
    with torch.inference_mode():
        wrapped = _segformer_onnx.Stretched(engine.net).eval()(torch.from_numpy(pixels)).numpy()
    assert wrapped.shape == (1, 3, 64, 64)
    assert np.allclose(wrapped, engine.predict(pixels), atol=1e-5)
