"""The networks behind the SAM worker: the fake network, the choice of the real one, the embedding files."""

import importlib.util
import sys

import numpy as np
import pytest

from continuous_learning.ml.core.runner import RUN_SCRIPT

WORKERS = RUN_SCRIPT.parent


def load_adapters():
    """Import the module the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location("sam_adapters_under_test", WORKERS / "_sam_adapters.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


adapters = load_adapters()


def test_the_fake_network_decodes_a_batch_of_point_prompts_to_one_mask_each():
    fake = adapters.FakeAdapter({})
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    rgb[:16, :16] = 255
    found = fake.encode(rgb)
    single = fake.decode_prompts(found, (32, 32), np.asarray([[[4.0, 4.0]], [[24.0, 24.0]]], np.float32)) > 0
    both = fake.decode_prompts(found, (32, 32), np.asarray([[[4.0, 4.0], [24.0, 24.0]]], np.float32)) > 0
    assert single.shape == (2, adapters.FAKE_LOW, adapters.FAKE_LOW) and both.shape == (
        1,
        adapters.FAKE_LOW,
        adapters.FAKE_LOW,
    )
    assert single[0, 0, 0] and not single[0, -1, -1] and single[1, -1, -1]
    assert np.array_equal(both[0], single[0] | single[1])  # the masks of every point of the prompt


def test_the_worker_picks_the_network_of_the_component_in_the_spec():
    mobile = adapters.real_adapter({"component": {"id": "mobilesam", "model": "vit_t"}})
    assert type(mobile).__name__ == "MobileSamAdapter" and mobile.model_type == "vit_t"
    assert type(adapters.real_adapter({"component": {"id": "sam21", "model": "m"}})).__name__ == "Sam2Adapter"
    hq = adapters.real_adapter({"component": {"id": "samhq", "model": "vit_tiny"}})
    assert type(hq).__name__ == "SamHqAdapter" and hq.config == "vit_tiny"


def test_a_file_that_is_not_an_embedding_is_refused(tmp_path):
    np.savez(tmp_path / "x.npz", other=np.zeros(2))
    with pytest.raises(ValueError):
        adapters.read_embedding(tmp_path / "x.npz")
