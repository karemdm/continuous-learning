"""The choice of the network of the semantic fine-tuning worker."""

import sys
from pathlib import Path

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
