"""The ResNet the PaDiM and PatchCore workers share (needs ``torch`` and ``timm``; skipped otherwise)."""

import numpy as np
import pytest
from tests.continuous_learning.ml.workers.conftest import load_worker


@pytest.fixture(scope="module")
def patches():
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    return load_worker("_resnet_patches")


def family(patches, **component):
    spec = {"component": {"model": "resnet18", **component}, "params": {"resolution": 64}, "device": "cpu"}
    built = patches.ResNetFamily({**spec, "test": {"random_weights": not component}})
    built.OUT_INDICES = (2, 3)  # layers 2 and 3: 128 and 256 channels
    return built


def test_the_layers_give_the_grid_of_8_and_the_width_of_the_empty_embeddings(patches):
    built = family(patches)
    built.load()
    assert built.grid() == (8, 8) and built.channels() == 128 + 256
    assert built.stack_vectors([]).shape == (0, 384)
    stacked = built.stack_vectors([np.ones(384, dtype=np.float32)] * 2)
    assert stacked.shape == (2, 384) and stacked.dtype == np.float16


def test_a_missing_weights_file_is_refused(patches, tmp_path):
    with pytest.raises(FileNotFoundError):
        family(patches, weights=str(tmp_path / "none.safetensors")).load()
