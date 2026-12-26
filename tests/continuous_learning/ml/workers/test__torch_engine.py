"""The shared part of the PyTorch engines: the schedule, the best epoch and the weights file (``ml``)."""

import importlib.util
import sys
from pathlib import Path

import pytest

from continuous_learning.ml.core.runner import RUN_SCRIPT

sys.path.insert(0, str(Path(RUN_SCRIPT).parent))
try:
    import _torch_engine
finally:
    sys.path.remove(str(Path(RUN_SCRIPT).parent))

NEEDS_TORCH = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None or importlib.util.find_spec("safetensors") is None,
    reason="torch and safetensors are not installed",
)


class LinearEngine(_torch_engine.TorchEngine):
    """A one-layer engine: as many outputs as classes."""

    def build(self, classes: list[str], pretrained: bool, start: Path | None = None) -> None:
        torch = importlib.import_module("torch")
        self.net = torch.nn.Linear(2, len(classes))
        if start is not None:
            self.load_weights(start)


def test_the_side_is_a_multiple_of_the_stride_and_at_least_one():
    assert [_torch_engine.snap(side) for side in (10, 256, 300, 500)] == [32, 256, 288, 512]


def test_the_settings_come_from_the_spec_and_the_tile_size_wins_over_the_resolution():
    engine = _torch_engine.TorchEngine({"params": {"resolution": 384, "tile_size": 300}, "device": "cuda:0"})
    assert (engine.size, engine.device, engine.interpolation) == (288, "cuda:0", "bilinear")
    assert _torch_engine.TorchEngine({}).size == _torch_engine.DEFAULT_SIZE


def test_the_plan_keeps_at_least_one_epoch_and_the_check_is_small():
    engine = _torch_engine.TorchEngine({})
    engine.plan(0)
    assert engine.epochs == 1 and engine.check_size() == _torch_engine.CHECK_SIZE
    with pytest.raises(NotImplementedError):
        engine.build(["a"], pretrained=False)


@pytest.mark.ml
@NEEDS_TORCH
def test_a_saved_version_loads_back_and_a_copy_of_the_state_puts_the_weights_back(tmp_path):
    engine = LinearEngine({})
    engine.build(["a", "b"], pretrained=False)
    kept = engine.state()
    file = engine.save(tmp_path)
    assert file == _torch_engine.WEIGHTS_FILE
    again = LinearEngine({})
    again.load(tmp_path, ["a", "b"], file)
    assert all((again.net.state_dict()[name] == value).all() for name, value in kept.items())
    with importlib.import_module("torch").no_grad():
        engine.net.weight.add_(1.0)
    engine.load_state(kept)
    assert (engine.net.weight == kept["weight"]).all()


@pytest.mark.ml
@NEEDS_TORCH
def test_a_weights_file_of_other_classes_does_not_fit(tmp_path):
    engine = LinearEngine({})
    engine.build(["a", "b"], pretrained=False)
    file = engine.save(tmp_path)
    with pytest.raises(ValueError, match="does not fit"):
        LinearEngine({}).load(tmp_path, ["a"], file)
