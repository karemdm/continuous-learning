"""The worker of ``sem-matching-frost`` in-process: DINOv3 ViT-S/16 with random weights (no download) at
64 px, so a patch grid of 4 x 4. Marked ``ml``: skipped when the Python of the tests lacks torch or timm."""

import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.segmentation.mask_predictions import read_regions
from continuous_learning.ml.workers._frost import ClassModel
from continuous_learning.ml.workers._protocol import Session

pytest.importorskip("torch")
pytest.importorskip("timm")
pytestmark = pytest.mark.ml

WORKERS = Path(RUN_SCRIPT).parent
TEST = {"test": {"random_weights": True}}
SMALL = {"resolution": 64}


def load_worker():
    """Import the worker the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location(
            "frost_regions_under_test", WORKERS / "frost_regions.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


worker = load_worker()


def dataset(tmp_path, count=3):
    lines = []
    for number in range(count):
        pixels = np.random.default_rng(number).integers(0, 255, (32, 48, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(tmp_path / f"i{number}.png")
        grid = np.zeros((32, 48), dtype=bool)
        grid[:, number * 8 : number * 8 + 16] = True
        Image.fromarray(grid).save(tmp_path / f"m{number}.png")
        lines.append(
            {
                "image_id": f"i{number}",
                "path": str(tmp_path / f"i{number}.png"),
                "w": 48,
                "h": 32,
                "objects": [{"kind": "mask", "class": "a", "png": str(tmp_path / f"m{number}.png")}],
                "absent": [],
                "complete": True,
            }
        )
    view = tmp_path / "dataset.jsonl"
    view.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    return view, [{"id": line["image_id"], "path": line["path"]} for line in lines]


def only_the_first_image_shows_b(view):
    """Give the class b to the first image only, and let the levels count the first and the last."""
    lines = [json.loads(text) for text in view.read_text(encoding="utf-8").splitlines()]
    lines[0]["objects"][0]["class"] = "b"
    lines[1]["complete"] = False
    lines[2].update(complete=False, absent=["b"])
    view.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")


def spec(tmp_path, params=None, **inputs):
    return {
        **TEST,
        "seed": 3,
        "device": "cpu",
        "params": {**SMALL, **(params or {})},
        "out_dir": str(tmp_path / "out"),
        "inputs": {"classes": ["a"], **inputs},
    }


def test_sem_matching_frost_passes_the_segmentation_contract(mask_contract, tmp_path, monkeypatch):
    mask_contract.check_family("sem-matching-frost", tmp_path, monkeypatch, params=SMALL, extra=TEST)


def test_a_fit_keeps_the_support_and_gives_probabilities_on_the_grid(tmp_path):
    view, items = dataset(tmp_path)
    found = worker.Family(spec(tmp_path, {"anchor_size": 1000}, dataset=str(view), predict=items[:1])).fit(
        Session("j1", io.StringIO())
    )
    assert (
        found["trained"] is True
        and found["anchors"] == found["patches"]
        and set(found["thresholds"]) == {"a"}
    )
    with np.load(tmp_path / "out" / "weights" / "support.npz") as stored:
        assert stored["tokens"].dtype == np.float16 and stored["labels"].shape[0] == found["anchors"]
    probs = read_regions(tmp_path / "out" / "regions" / "i0.npz", ["a"]).probs
    assert probs.shape == (1, 4, 4) and 0.0 <= float(probs.min()) and float(probs.max()) <= 1.0


def test_a_fit_scores_the_support_images_the_levels_count_without_their_own_anchors(tmp_path):
    view, items = dataset(tmp_path)
    only_the_first_image_shows_b(view)
    family = spec(tmp_path, dataset=str(view), predict=items[:1])
    family["inputs"]["classes"] = ["a", "b"]
    worker.Family(family).fit(Session("j1", io.StringIO()))
    folder = tmp_path / "out" / "support.regions"
    assert sorted(path.name for path in folder.iterdir()) == ["i0.npz", "i2.npz"]  # i1 counts in no level
    alone = read_regions(folder / "i0.npz", ["a", "b"]).probs
    assert alone.shape == (2, 4, 4) and not alone[1].any()  # b has no anchor without its own patches
    assert read_regions(tmp_path / "out" / "regions" / "i0.npz", ["a", "b"]).probs[1].any()


def test_leaving_an_image_out_drops_its_anchors_from_both_sides_and_keeps_the_rest():
    models = {0: ClassModel(np.arange(3)[:, None], np.arange(4)[:, None], np.eye(1), 0.2)}
    labels = np.array([1, 0, 1, 0, 1, 0, 0])  # the class: anchors 0, 1, 2; the rest: anchors 0, 1, 2, 3
    owners = np.array([0, 0, 1, 1, 1, 2, 2])
    smaller = worker.Family.left_out(models, labels, owners, 1)[0]
    assert smaller.fg[:, 0].tolist() == [0] and smaller.bg[:, 0].tolist() == [0, 2, 3]
    assert smaller.white is models[0].white and smaller.sigma == models[0].sigma
    assert worker.Family.left_out(models, labels, np.zeros(7, np.int64), 0) == {}


def test_a_small_cap_samples_the_support(tmp_path):
    view, items = dataset(tmp_path)
    found = worker.Family(spec(tmp_path, {"anchor_size": 6}, dataset=str(view), predict=items[:1])).fit(
        Session("j1", io.StringIO())
    )
    assert found["anchors"] <= 6 < found["patches"]


def test_predict_reads_the_classes_and_the_size_from_the_support(tmp_path):
    view, items = dataset(tmp_path)
    worker.Family(spec(tmp_path, dataset=str(view), predict=[])).fit(Session("j1", io.StringIO()))
    other = spec(
        tmp_path / "p",
        {"resolution": 448},
        weights=str(tmp_path / "out" / "weights" / "support.npz"),
        predict=items[:1],
    )
    other["inputs"]["classes"] = []
    result = worker.Family(other).predict(Session("j1", io.StringIO()))
    assert result["predicted"] == 1
    assert read_regions(tmp_path / "p" / "out" / "regions" / "i0.npz", ["a"]).probs.shape == (1, 4, 4)


def test_two_fits_give_the_same_files(tmp_path):
    view, items = dataset(tmp_path)
    for run in ("one", "two"):
        worker.Family(spec(tmp_path / run, dataset=str(view), predict=items[:1])).fit(
            Session("j1", io.StringIO())
        )
    first, second = (
        read_regions(tmp_path / run / "out" / "regions" / "i0.npz", ["a"]).probs for run in ("one", "two")
    )
    assert np.array_equal(first, second)


def test_a_support_without_a_labelled_patch_is_refused(tmp_path):
    view, _ = dataset(tmp_path)
    with pytest.raises(ValueError, match="no patch"):
        worker.Family(spec(tmp_path, {"patch_label_threshold": 1.5}, dataset=str(view), predict=[])).fit(
            Session("j1", io.StringIO())
        )


def test_the_weights_file_is_needed_without_random_weights():
    with pytest.raises(FileNotFoundError):
        worker.Family({"params": {}}).self_check(Session("j1", io.StringIO()))


def test_the_manifest_declares_regions_with_scores_and_two_dinov3_sizes():
    family = Families().get("sem-matching-frost")
    assert (family.functionality, family.produces, family.artefact) == (
        "segmentation",
        ("region_probs",),
        "references",
    )
    assert family.provides_scores is True and family.approach == "matching" and family.maturity == "practical"
    assert [item["component_variants"][0] for item in family.variants] == ["dinov3:vits16", "dinov3:vitl16"]
    assert family.licence["kind"] == "custom" and family.recommended_for == ("cpu", "mps")
