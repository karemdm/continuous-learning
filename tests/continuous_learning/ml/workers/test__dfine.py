"""The D-FINE engine without PyTorch: the input side, the self-check side, the classes it builds."""

import sys
from pathlib import Path

from continuous_learning.ml.core.runner import RUN_SCRIPT

sys.path.insert(0, str(Path(RUN_SCRIPT).parent))
try:
    import _dfine
    import _rfdetr
finally:
    sys.path.remove(str(Path(RUN_SCRIPT).parent))


def spec(resolution: str = "auto") -> dict:
    """A spec with the D-FINE detector at 640 px."""
    return {"params": {"resolution": resolution}, "component": {"detector": {"config": {}, "size": 640}}}


def test_the_input_side_is_a_multiple_of_the_stride():
    assert _dfine.DFineEngine(spec()).size == 640
    assert _dfine.DFineEngine(spec("500")).size == 512
    assert _dfine.DFineEngine(spec("10")).size == _dfine.STRIDE


def test_the_engine_names_the_dfine_classes_and_a_slower_backbone():
    engine = _dfine.DFineEngine(spec())
    assert isinstance(engine, _rfdetr.RfDetrEngine)
    assert (engine.CONFIG_CLASS, engine.MODEL_CLASS) == ("DFineConfig", "DFineForObjectDetection")
    assert engine.BACKBONE_FACTOR == _dfine.BACKBONE_LR_FACTOR < 1
    assert engine.check_size() == _dfine.CHECK_SIZE and engine.check_size() % _dfine.STRIDE == 0
    engine.prepare_export(None)  # nothing to fix before the export
