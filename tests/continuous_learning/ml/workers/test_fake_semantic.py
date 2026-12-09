import importlib.util
import io
import sys
from pathlib import Path

import numpy as np

from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.segmentation.mask_predictions import read_regions, region_class_map
from continuous_learning.ml.workers._protocol import Session

WORKERS = Path(RUN_SCRIPT).parent


def load_worker(name):
    """Import a worker the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location(f"{name}_under_test", WORKERS / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


worker = load_worker("fake_semantic")
Family, image_probs = worker.Family, worker.image_probs

MODEL = {"a": {"bbox": [0.0, 0.0, 0.5, 1.0], "n": 2}, "b": {"bbox": [0.5, 0.0, 0.5, 1.0], "n": 2}}


def test_fake_semantic_passes_the_segmentation_contract(mask_contract, tmp_path, monkeypatch):
    mask_contract.check_family("fake-semantic", tmp_path, monkeypatch)


def test_the_manifest_declares_a_segmentation_family_of_regions_with_real_scores():
    family = Families().get("fake-semantic")
    assert (family.functionality, family.produces) == ("segmentation", ("region_probs",))
    assert family.provides_scores is True


def test_probabilities_depend_on_the_bytes_and_the_seed_and_stay_in_range():
    first = image_probs(b"x", MODEL, ["a", "b"], 0, 16)
    assert first.shape == (2, 16, 16) and first.dtype == np.float16
    assert 0.0 <= float(first.min()) and float(first.max()) <= 1.0
    assert np.array_equal(first, image_probs(b"x", MODEL, ["a", "b"], 0, 16))
    assert not np.array_equal(first, image_probs(b"y", MODEL, ["a", "b"], 0, 16))
    assert not np.array_equal(first, image_probs(b"x", MODEL, ["a", "b"], 1, 16))
    assert image_probs(b"x", {}, ["z"], 0, 8).shape == (1, 8, 8)  # a class with no box: the middle


def test_the_class_map_of_a_prediction_puts_each_class_on_its_mean_box(tmp_path):
    worker = Family({"params": {"grid": 16}, "seed": 1, "inputs": {"classes": ["a", "b"]}})
    worker.write_image(tmp_path / "x.npz", b"bytes", (64, 48), MODEL)
    region = read_regions(tmp_path / "x.npz", ["a", "b"])
    found = region_class_map(region, (64, 48))
    assert found[24, 8] == 0 and found[24, 56] == 1


def test_a_family_without_the_classes_of_the_job_uses_the_ones_of_the_model(tmp_path):
    Family({"params": {}}).write_image(tmp_path / "x.npz", b"bytes", (8, 8), MODEL)
    with np.load(tmp_path / "x.npz") as data:
        assert list(data["classes"]) == ["a", "b"]


def test_self_check_stops_when_cancelled():
    live = Session("j1", io.StringIO())
    live.request_cancel()
    assert Family({}).self_check(live) == {"ok": False, "steps": 0, "checks": []}
