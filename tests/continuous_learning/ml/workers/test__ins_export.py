"""The check of the ONNX export of the instance fine-tunes, on a one-node ONNX file (no PyTorch)."""

import io
import sys
from pathlib import Path

import numpy as np
import pytest

from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.workers._protocol import Session

sys.path.insert(0, str(Path(RUN_SCRIPT).parent))
try:
    import _ins_export as ie
finally:
    sys.path.remove(str(Path(RUN_SCRIPT).parent))


def identity_file(path: Path) -> Path:
    """Write an ONNX file whose output ``out`` is its input ``image``."""
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    helper = onnx.helper
    graph = helper.make_graph(
        [helper.make_node("Identity", ["image"], ["out"])],
        "identity",
        [helper.make_tensor_value_info("image", onnx.TensorProto.FLOAT, None)],
        [helper.make_tensor_value_info("out", onnx.TensorProto.FLOAT, None)],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))
    return path


def test_the_file_passes_when_it_gives_what_pytorch_gave(tmp_path):
    feed = np.random.default_rng(0).random((2, 3)).astype(np.float32)
    result = ie.runtime_check(identity_file(tmp_path / "m.onnx"), feed, (feed + 1e-5,))
    assert result["check"] == "passed" and result["max_difference"] == pytest.approx(1e-5, abs=1e-6)


def test_the_file_fails_above_the_tolerance_or_with_another_number_of_objects(tmp_path):
    target = identity_file(tmp_path / "m.onnx")
    feed = np.zeros((2, 3), np.float32)
    assert ie.runtime_check(target, feed, (feed + 0.1,))["check"] == "failed"
    other = ie.runtime_check(target, feed, (np.zeros((3, 3), np.float32),))
    assert other == {"check": "failed", "check_reason": "the file finds another number of objects"}


def test_no_object_found_by_both_passes(tmp_path):
    feed = np.zeros((0, 4), np.float32)
    result = ie.runtime_check(identity_file(tmp_path / "m.onnx"), feed, (feed,))
    assert (result["check"], result["max_difference"]) == ("passed", 0.0)


def test_an_engine_without_export_writes_a_stand_in_and_skips_the_check(tmp_path):
    result = ie.write_and_check(
        object(), tmp_path / "out", np.zeros((1,), np.float32), Session("j1", io.StringIO())
    )
    assert (result["check"], result["check_reason"]) == ("skipped", ie.FAKE_REASON)
    assert (tmp_path / "out" / "model.onnx").read_bytes() == b"fake" and result["bytes"] == 4
