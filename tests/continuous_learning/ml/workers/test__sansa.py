"""SANSA on the sam2 package: the adapters, the weights, the memory of the examples and the logits.

Marked ``ml``: skipped when the Python of the tests lacks torch or sam2. The tiny SAM 2 with random weights
stands in for Large."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from continuous_learning.ml.core.runner import RUN_SCRIPT

torch = pytest.importorskip("torch")
pytest.importorskip("sam2")
pytestmark = pytest.mark.ml

WORKERS = Path(RUN_SCRIPT).parent


def load_module():
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location("sansa_under_test", WORKERS / "_sansa.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


sansa = load_module()


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    model = sansa.build_model(None, None, True, "cpu")
    with torch.no_grad():  # the adapters start as nothing (zero up-projection): make them count
        for name, value in model.named_parameters():
            if "adapter.up_proj" in name:
                value.normal_(0, 0.05)
    return model


def pictures(count, side=sansa.LOAD):
    rng = np.random.default_rng(1)
    images = [rng.integers(0, 255, (side, side, 3), dtype=np.uint8) for _ in range(count)]
    masks = []
    for number in range(count):
        mask = np.zeros((side, side), dtype=bool)
        mask[100 + 20 * number : 400, 50 : 300 + 30 * number] = True
        masks.append(mask)
    return images, masks


def test_the_last_two_stages_of_hiera_get_an_adapter_of_their_width(tiny):
    blocks = tiny.image_encoder.trunk.blocks
    adapted = [number for number, block in enumerate(blocks) if hasattr(block, "adapter")]
    assert adapted == list(range(3, 12))  # Hiera-T: stages of 1, 2, 7 and 2 blocks
    first = blocks[3]  # widens the features: the bottleneck follows its input width
    assert first.adapter.up_proj.out_features == first.dim_out
    assert first.adapter.down_proj.out_features == int(first.dim * sansa.CHANNEL_FACTOR)


def test_the_weights_of_both_files_are_loaded_and_a_missing_one_is_refused(tiny, tmp_path):
    state = tiny.state_dict()
    sam = {name: value for name, value in state.items() if "adapter" not in name}
    adapters = {f"sam.{name}": value + 1 for name, value in state.items() if "adapter" in name}
    torch.save({"model": sam}, tmp_path / "sam.pt")
    torch.save({"model": adapters}, tmp_path / "sansa.pth")
    other = sansa.build_model(None, None, True, "cpu")
    sansa.load_weights(other, tmp_path / "sam.pt", tmp_path / "sansa.pth")
    name = next(name for name in state if "adapter" in name)
    assert torch.equal(other.state_dict()[name], state[name] + 1)
    torch.save({"model": {}}, tmp_path / "sansa.pth")
    with pytest.raises(RuntimeError, match="missing"):
        sansa.load_weights(other, tmp_path / "sam.pt", tmp_path / "sansa.pth")


def test_a_missing_checkpoint_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        sansa.build_model(tmp_path / "none.pt", tmp_path / "none.pth", False, "cpu")


def test_a_mask_is_stretched_and_read_above_zero():
    mask = np.zeros((4, 4), dtype=bool)
    mask[0, 0] = True
    stretched = sansa.mask_tensor(mask, 8)
    assert stretched.shape == (1, 1, 8, 8) and set(stretched.unique().tolist()) <= {0.0, 1.0}
    assert stretched[0, 0, 0, 0] == 1 and stretched[0, 0, 7, 7] == 0


@pytest.mark.parametrize("shots", [1, 3, 6])
def test_the_new_image_reads_the_memory_of_its_examples(tiny, shots):
    images, masks = pictures(shots + 1)
    with torch.inference_mode():
        features = [sansa.encode(tiny, image) for image in images]
        bank = [sansa.memory_of_example(tiny, features[n], masks[n]) for n in range(shots)]
        logits = sansa.segment(tiny, features[-1], bank)
        again = sansa.segment(tiny, features[-1], bank)
        other = sansa.segment(tiny, features[-1], bank[::-1])
    side = sansa.TINY_IMAGE // 4
    assert logits.shape == (side, side) and torch.isfinite(logits).all()
    assert torch.equal(logits, again)
    assert shots == 1 or not torch.equal(logits, other)  # the order of the examples is their place in time
    plane = sansa.probability(logits, 32)
    assert plane.shape == (32, 32) and plane.dtype == np.float32 and 0 <= plane.min() and plane.max() <= 1
