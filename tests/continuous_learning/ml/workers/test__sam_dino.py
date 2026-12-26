"""SAM 2.1 and DINOv2 of the matching workers, with the fake networks: one load and the SAM cache."""

import importlib.util
import sys

import numpy as np

from continuous_learning.ml.core.runner import RUN_SCRIPT

WORKERS = RUN_SCRIPT.parent


def load_module():
    """Import the module the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location("sam_dino_under_test", WORKERS / "_sam_dino.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


sam_dino = load_module()


class Counted:
    """A network that counts its loads."""

    def __init__(self, spec):
        self.loads = 0

    def load(self):
        self.loads += 1


def test_the_real_dino_class_is_the_one_given_and_both_networks_load_once():
    networks = sam_dino.SamDino({"component": {"sam": {"model": "sam2.1_hiera_t"}}}, Counted)
    networks.sam = Counted({})
    networks.load()
    networks.load()
    assert networks.sam.loads == 1 and networks.dino.loads == 1


def test_a_kept_embedding_is_read_back_from_the_cache_only_for_an_image_of_the_same_size(tmp_path):
    networks = sam_dino.SamDino({"test": {"fake": True}, "inputs": {"sam_cache": str(tmp_path)}})
    rgb = np.full((20, 30, 3), 120, dtype=np.uint8)
    assert networks.embedding("a", rgb, keep=False) and not list(tmp_path.iterdir())
    first = networks.embedding("a", rgb, keep=True)
    assert [path.name for path in tmp_path.iterdir()] == ["a.f16.npz"]
    networks.sam = None  # a cached image does not encode again
    again = networks.embedding("a", rgb, keep=False)
    assert np.allclose(again["image_embed"], first["image_embed"], atol=1e-3)


def test_without_a_cache_folder_nothing_is_kept():
    networks = sam_dino.SamDino({"test": {"fake": True}})
    assert networks.sam_cache is None
    assert (
        networks.embedding("a", np.zeros((8, 8, 3), dtype=np.uint8), keep=True)["image_embed"].shape[0] == 1
    )
