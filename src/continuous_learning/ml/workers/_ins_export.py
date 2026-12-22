"""The ONNX export of the instance fine-tunes (``ins-finetune-rfdetr`` and ``ins-finetune-maskrcnn``).

Both workers take their ``export`` from here: it loads the version of ``inputs.weights``, writes
``model.onnx`` with the engine, then runs it once in ONNX Runtime, when installed, on the same input and
compares every output with PyTorch (``check``: ``passed`` up to ``ONNX_TOLERANCE``, the masks up to
``MASK_TOLERANCE``, ``failed`` above it or
when the file finds another number of objects, ``skipped`` without ONNX Runtime). When RF-DETR's file took
near-equal encoder proposals in another order, it is compared with the network taking the same ones
(``_rfdetr.file_order``). An engine with no
``export`` (the NumPy stand-in of the tests) writes a stand-in file and skips the check.

- RF-DETR: input ``image`` float32 ``(N, 3, size, size)``, normalised; outputs ``scores`` ``(N, queries,
  classes)``, ``boxes`` ``(N, queries, 4)`` relative ``cx, cy, w, h`` and ``masks`` ``(N, queries, grid,
  grid)``, the mask logits on a grid of the input side over ``ratio``.
- Mask R-CNN: input ``image`` float32 ``(3, h, w)`` in 0 to 1, any size; outputs ``scores`` ``(n,)``,
  ``labels`` ``(n,)`` from 1, ``boxes`` ``(n, 4)`` in pixels and ``masks`` ``(n, h, w)``, the probabilities
  pasted on the image.
"""

import importlib
import importlib.util
from pathlib import Path
from typing import Any

import numpy as np
from _common import ONNX_OPSET, ONNX_TOLERANCE
from _rfdetr import file_order, reorder_reason

MODEL_FILE = "model.onnx"
EXPORT_BATCH = 2  # images in the example batch of a file with a batch axis
FAKE_REASON = "fake engine"
MASKS = "masks"  # the output of the masks: probabilities or logits, thresholded by the app
# A mask pasted on the image (bilinear resize) can differ by a few thousandths at its edge pixels between
# PyTorch and ONNX Runtime; far from the threshold, it draws the same mask.
MASK_TOLERANCE = 1e-2


def relative_difference(got: Any, want: np.ndarray) -> float:
    """Give the largest difference between two outputs, on the scale of the output.

    Scores, probabilities and logits up to 1 are compared as they are; boxes in pixels are divided by their
    largest coordinate, so a file that moves a box by a thousandth of the image still passes.

    Args:
        got: the output of ONNX Runtime.
        want: the output of PyTorch.

    Returns:
        The largest absolute difference over ``max(1, max |want|)``.
    """
    scale = max(1.0, float(np.max(np.abs(want))))
    return float(np.max(np.abs(np.asarray(got, np.float64) - want))) / scale


def differences(
    names: list[str], exported: list[Any], expected: tuple[np.ndarray, ...]
) -> tuple[float, float]:
    """Give the largest relative difference of the outputs but the masks, and that of the masks.

    Args:
        names: the names of the outputs of the file.
        exported: the outputs of ONNX Runtime.
        expected: the outputs of PyTorch, in the same order.

    Returns:
        ``(difference, masks)``.
    """
    found = {
        name: relative_difference(got, want)
        for name, got, want in zip(names, exported, expected, strict=True)
        if want.size
    }
    return max((value for name, value in found.items() if name != MASKS), default=0.0), found.get(MASKS, 0.0)


def runtime_check(
    target: Path, feed: np.ndarray, expected: tuple[np.ndarray, ...], engine: Any = None
) -> dict[str, Any]:
    """Run the file once in ONNX Runtime and compare every output with what PyTorch gave.

    Args:
        target: the ``model.onnx`` file.
        feed: the input the network was given.
        expected: the outputs of the network, in the order of the outputs of the file.
        engine: the engine, when it can run the network on the proposals the file took
            (``selected_outputs``), to compare again with those when the first comparison fails.

    Returns:
        ``{check, check_reason, max_difference, mask_difference}``; ``check`` is ``passed`` when every
        output but the masks is within ``ONNX_TOLERANCE`` and the masks within ``MASK_TOLERANCE``, ``failed``
        otherwise, ``skipped`` without ONNX Runtime.
    """
    if importlib.util.find_spec("onnxruntime") is None:  # optional: the check is skipped without it
        return {"check": "skipped", "check_reason": "onnxruntime is not installed"}
    onnxruntime = importlib.import_module("onnxruntime")
    runtime = onnxruntime.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    exported = runtime.run(None, {"image": feed})
    names = [item.name for item in runtime.get_outputs()]
    pairs = list(zip(names, exported, expected, strict=True))
    if any(np.asarray(got).shape != want.shape for _, got, want in pairs):
        return {"check": "failed", "check_reason": "the file finds another number of objects"}
    difference, masks = differences(names, exported, expected)
    reason = ""
    if not (difference <= ONNX_TOLERANCE and masks <= MASK_TOLERANCE) and hasattr(engine, "selected_outputs"):
        again = file_order(engine, target, feed)
        if again is not None:  # near-equal proposals taken in another order: compare with the same ones
            difference, masks = differences(names, exported, again[0])
            reason = reorder_reason(again[1])
    return {
        "check": "passed" if difference <= ONNX_TOLERANCE and masks <= MASK_TOLERANCE else "failed",
        "check_reason": reason,
        "max_difference": difference,
        "mask_difference": masks,
    }


def write_and_check(engine: Any, out_dir: Path, feed: np.ndarray, session: Any) -> dict[str, Any]:
    """Write ``model.onnx`` with the engine and check it.

    Args:
        engine: the engine of the loaded version.
        out_dir: the output folder of the job.
        feed: the example input.
        session: the protocol session (progress ``export``).

    Returns:
        ``{file, bytes, opset, check, check_reason[, max_difference]}``.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / MODEL_FILE
    session.progress("export", 0, 2)
    if getattr(engine, "export", None) is None:
        target.write_bytes(b"fake")
        session.progress("export", 2, 2)
        return {
            "file": target.name,
            "bytes": target.stat().st_size,
            "opset": ONNX_OPSET,
            "check": "skipped",
            "check_reason": FAKE_REASON,
        }
    expected = tuple(np.asarray(item) for item in engine.export(target, feed))
    session.progress("export", 1, 2)
    check = runtime_check(target, feed, expected, engine)
    session.progress("export", 2, 2)
    return {"file": target.name, "bytes": target.stat().st_size, "opset": ONNX_OPSET, **check}


def export_rfdetr(self: Any, session: Any) -> dict[str, Any]:
    """The ``export`` of ``ins-finetune-rfdetr``: scores, boxes and mask logits of every query.

    Args:
        self: the worker (``load_model``, ``engine``, ``seed``, ``out_dir``).
        session: the protocol session.

    Returns:
        ``{file, bytes, opset, layout, size, grid, check, check_reason, max_difference}``.
    """
    self.load_model()
    size = int(self.engine.size)
    rng = np.random.default_rng(self.seed)
    feed = rng.standard_normal((EXPORT_BATCH, 3, size, size)).astype(np.float32)
    result = write_and_check(self.engine, Path(self.out_dir), feed, session)
    return {**result, "layout": "queries", "size": size, "grid": int(self.engine.grid())}


def export_maskrcnn(self: Any, session: Any) -> dict[str, Any]:
    """The ``export`` of ``ins-finetune-maskrcnn``: the objects of one image, masks pasted on it.

    Args:
        self: the worker (``load_model``, ``engine``, ``seed``, ``out_dir``).
        session: the protocol session.

    Returns:
        ``{file, bytes, opset, layout, size, check, check_reason, max_difference}``; ``size`` is the short
        side the network brings an image to inside.
    """
    self.load_model()
    size = int(self.engine.size)
    rng = np.random.default_rng(self.seed)
    feed = rng.random((3, size, size)).astype(np.float32)
    result = write_and_check(self.engine, Path(self.out_dir), feed, session)
    return {**result, "layout": "objects", "size": size}
