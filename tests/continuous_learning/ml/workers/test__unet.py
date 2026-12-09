"""The U-Net engine without PyTorch: the names and sides it works out before the network is built."""

import sys
from pathlib import Path

from continuous_learning.ml.core.runner import RUN_SCRIPT

sys.path.insert(0, str(Path(RUN_SCRIPT).parent))
try:
    import _unet
finally:
    sys.path.remove(str(Path(RUN_SCRIPT).parent))


def test_the_encoder_is_the_timm_architecture_of_the_model():
    assert _unet.encoder_name("resnet18.a1_in1k") == "tu-resnet18"
    assert _unet.encoder_name("efficientnet_b0.ra_in1k") == "tu-efficientnet_b0"


def test_the_side_is_a_multiple_of_the_stride_and_at_least_one():
    assert [_unet.snap(side) for side in (10, 256, 300, 500)] == [32, 256, 288, 512]


def test_the_tile_size_wins_over_the_resolution_and_the_default_is_kept():
    spec = {
        "params": {"resolution": 384, "tile_size": 256},
        "component": {"dino": {"model": "resnet34.a1_in1k"}},
    }
    engine = _unet.UnetEngine(spec)
    assert engine.size == 256 and engine.model_name == "resnet34.a1_in1k"
    assert (
        _unet.UnetEngine({}).size == _unet.DEFAULT_SIZE
        and _unet.UnetEngine({}).check_size() == _unet.CHECK_SIZE
    )
