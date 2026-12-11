"""The worker of ``sem-matching-sansa`` in-process.

The contract runs on a fake network (no torch, no download); the tests marked ``ml`` build the tiny SAM 2 with
random weights and are skipped without torch and sam2; the test marked ``gpu`` runs the real checkpoints the
application downloaded, when they are in its workspace."""

import importlib
import importlib.util
import io
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.catalog.weights import is_cached, weights_path
from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.segmentation.mask_predictions import read_regions
from continuous_learning.ml.workers._protocol import Session

WORKERS = Path(RUN_SCRIPT).parent
FAKE = {"test": {"fake_network": True}}
TINY = {"test": {"random_weights": True}}


def load_worker():
    """Import the worker the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location(
            "sansa_regions_under_test", WORKERS / "sansa_regions.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


worker = load_worker()


@pytest.fixture(autouse=True)
def workers_on_the_path(monkeypatch):
    """The worker imports its network when it builds it: the workers are on the path, as under run.py."""
    monkeypatch.syspath_prepend(str(WORKERS))


def dataset(tmp_path, count=3):
    lines = []
    for number in range(count):
        pixels = np.random.default_rng(number).integers(0, 255, (28, 42, 3), dtype=np.uint8)
        path = tmp_path / f"i{number}.png"
        Image.fromarray(pixels).save(path)
        grid = np.zeros((28, 42), dtype=bool)
        grid[:, number * 7 : number * 7 + 14] = True
        Image.fromarray(grid).save(tmp_path / f"m{number}.png")
        lines.append(
            {
                "image_id": f"i{number}",
                "path": str(path),
                "w": 42,
                "h": 28,
                "objects": [{"kind": "mask", "class": "a", "png": str(tmp_path / f"m{number}.png")}],
                "absent": [],
                "complete": True,
            }
        )
    view = tmp_path / "dataset.jsonl"
    view.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    return view, [{"id": line["image_id"], "path": line["path"]} for line in lines]


def spec(tmp_path, params=None, extra=None, **inputs):
    return {
        **(extra or FAKE),
        "seed": 3,
        "device": "cpu",
        "params": params or {},
        "out_dir": str(tmp_path / "out"),
        "inputs": {"classes": ["a"], **inputs},
    }


def test_sem_matching_sansa_passes_the_segmentation_contract_on_a_fake_network(
    mask_contract, tmp_path, monkeypatch
):
    mask_contract.check_family("sem-matching-sansa", tmp_path, monkeypatch, extra=FAKE)


def test_a_fit_saves_the_prompts_at_the_side_of_sansa_and_writes_the_grid(tmp_path):
    view, items = dataset(tmp_path)
    found = worker.Family(spec(tmp_path, {"shots": 2}, dataset=str(view), predict=items[:1])).fit(
        Session("j1", io.StringIO())
    )
    assert found["trained"] is True and found["prompts"] == 2 and set(found["thresholds"]) == {"a"}
    with np.load(tmp_path / "out" / "weights" / "prompts.npz") as stored:
        assert (
            stored["images_0"].shape == (2, worker.LOAD, worker.LOAD, 3) and stored["masks_0"].dtype == bool
        )
    probs = read_regions(tmp_path / "out" / "regions" / "i0.npz", ["a"]).probs
    assert probs.shape == (1, worker.GRID, worker.GRID) and probs.max() <= 1.0


def test_the_fake_network_paints_the_mean_of_the_example_masks(tmp_path):
    family = worker.Family(spec(tmp_path))
    family.classes = ["a", "b"]
    left = np.zeros((worker.LOAD, worker.LOAD), dtype=bool)
    left[:, : worker.LOAD // 2] = True
    image = np.zeros((worker.LOAD, worker.LOAD, 3), dtype=np.uint8)
    probs = family.image_probs({0: [(image, left), (image, ~left)]}, Image.fromarray(image))
    assert probs.shape == (2, worker.GRID, worker.GRID)
    assert np.allclose(probs[0], 0.5) and not probs[1].any()  # b has no example


def test_the_weights_files_are_needed_without_random_weights():
    pytest.importorskip("torch")
    pytest.importorskip("sam2")
    with pytest.raises(FileNotFoundError):
        worker.Family({"params": {}}).self_check(Session("j1", io.StringIO()))


def test_the_manifest_declares_gpu_only_regions_on_sam2_and_the_adapters():
    family = Families().get("sem-matching-sansa")
    assert (family.functionality, family.produces, family.artefact) == (
        "segmentation",
        ("region_probs",),
        "references",
    )
    assert family.provides_scores is True and family.approach == "matching" and family.extra == "sam"
    assert family.devices == {"cuda": "good", "mps": "no", "cpu": "no"}
    assert family.licence["research_only"] is False and family.maturity == "experimental"
    assert family.variants[0]["component_variants"] == ["sam2:large", "sansa:universal"]


@pytest.mark.ml
def test_sem_matching_sansa_passes_the_segmentation_contract_on_the_tiny_sam2(
    mask_contract, tmp_path, monkeypatch
):
    pytest.importorskip("torch")
    pytest.importorskip("sam2")
    mask_contract.check_family("sem-matching-sansa", tmp_path, monkeypatch, extra=TINY)


@pytest.mark.ml
def test_the_memory_of_an_example_is_encoded_once_for_every_image(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("sam2")
    view, items = dataset(tmp_path)
    family = worker.Family(spec(tmp_path, {"shots": 2}, TINY, dataset=str(view), predict=items))
    _sansa = importlib.import_module("_sansa")
    calls = []
    original = _sansa.memory_of_example
    monkeypatch.setattr(_sansa, "memory_of_example", lambda *args: calls.append(1) or original(*args))
    family.fit(Session("j1", io.StringIO()))
    assert len(calls) == 3  # each of the 3 images is encoded once, though it is a prompt of several sets


@pytest.mark.gpu
def test_on_a_gpu_the_real_sansa_finds_the_region_of_the_example(cuda_python, tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("sam2")
    home = os.environ.get("CONTINUOUS_LEARNING_HOME")
    components = Components()
    parts = [(components.get("sam2"), "large"), (components.get("sansa"), "universal")]
    found = [(component, component.variant(variant)) for component, variant in parts]
    if not home or not all(is_cached(Path(home), component, variant) for component, variant in found):
        pytest.skip("the SAM 2 Large and SANSA checkpoints are not in CONTINUOUS_LEARNING_HOME")
    paths = [str(weights_path(Path(home), component, variant)) for component, variant in found]
    family = worker.Family(
        {
            "component": {"sam": {"weights": paths[0]}, "dino": {"weights": paths[1]}},
            "device": "cuda:0",
            "params": {},
            "inputs": {"classes": ["disc"]},
            "out_dir": str(tmp_path),
        }
    )
    rng = np.random.default_rng(0)
    yy, xx = np.mgrid[0 : worker.LOAD, 0 : worker.LOAD]

    def picture(cy, cx):
        pixels = rng.integers(90, 160, (worker.LOAD, worker.LOAD, 3), dtype=np.uint8)
        disc = (yy - cy) ** 2 + (xx - cx) ** 2 < 90**2
        pixels[disc] = (220, 30, 30)
        return pixels, disc

    example, example_mask = picture(200, 220)
    query, truth = picture(420, 400)
    probs = family.image_probs({0: [(example, example_mask)]}, Image.fromarray(query))[0].astype(np.float32)
    small = truth.reshape(worker.GRID, 4, worker.GRID, 4).mean(axis=(1, 3)) > 0.5
    found_mask = probs > 0.5
    assert (found_mask & small).sum() / (found_mask | small).sum() > 0.8
