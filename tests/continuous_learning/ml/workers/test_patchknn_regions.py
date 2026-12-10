"""The worker of ``sem-matching-patchknn`` in-process: DINOv2 ViT-S/14 with random weights (no download)
at 56 px, so a patch grid of 4 x 4. Marked ``ml``: skipped when the Python of the tests lacks torch or timm.
"""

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
from continuous_learning.ml.workers._protocol import Session

pytest.importorskip("torch")
pytest.importorskip("timm")
pytestmark = pytest.mark.ml

WORKERS = Path(RUN_SCRIPT).parent
TEST = {"test": {"random_weights": True}}
SMALL = {"resolution": 56}


def load_worker():
    """Import the worker the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location(
            "patchknn_regions_under_test", WORKERS / "patchknn_regions.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


worker = load_worker()


def picture(path, value):
    pixels = np.random.default_rng(value).integers(0, 255, (28, 42, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    return str(path)


def mask(path, left):
    pixels = np.zeros((28, 42), dtype=bool)
    pixels[:, left : left + 14] = True
    Image.fromarray(pixels).save(path)
    return str(path)


def dataset(tmp_path, count=3):
    lines = []
    for number in range(count):
        lines.append(
            {
                "image_id": f"i{number}",
                "path": picture(tmp_path / f"i{number}.png", number),
                "w": 42,
                "h": 28,
                "objects": [
                    {"kind": "mask", "class": "a", "png": mask(tmp_path / f"m{number}.png", number * 7)}
                ],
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


def test_sem_matching_patchknn_passes_the_segmentation_contract(mask_contract, tmp_path, monkeypatch):
    mask_contract.check_family("sem-matching-patchknn", tmp_path, monkeypatch, params=SMALL, extra=TEST)


def test_a_fit_gives_a_bank_and_probabilities(tmp_path):
    view, items = dataset(tmp_path)
    found = worker.Family(spec(tmp_path, {"k": 3}, dataset=str(view), predict=items[:1])).fit(
        Session("j1", io.StringIO())
    )
    assert found["trained"] is True and found["patches"] > 0 and found["bank"] == found["patches"]
    assert set(found["thresholds"]) == {"a"}
    probs = read_regions(tmp_path / "out" / "regions" / "i0.npz", ["a"]).probs
    assert probs.shape == (1, 4, 4) and 0.0 <= float(probs.min()) and float(probs.max()) <= 1.0


def test_the_manifest_declares_regions_with_real_scores_and_a_bank():
    family = Families().get("sem-matching-patchknn")
    assert (family.functionality, family.produces, family.artefact) == (
        "segmentation",
        ("region_probs",),
        "bank",
    )
    assert family.provides_scores is True and family.approach == "matching"


def test_a_second_fit_reads_every_image_from_the_cache_and_gives_the_same_files(tmp_path):
    view, items = dataset(tmp_path)
    cache = tmp_path / "cache"
    results = []
    for run in ("one", "two"):
        live = Session("j1", io.StringIO())
        found = worker.Family(spec(tmp_path / run, dataset=str(view), predict=items, cache=str(cache))).fit(
            live
        )
        results.append((found, read_regions(tmp_path / run / "out" / "regions" / "i0.npz", ["a"]).probs))
    # the support is read again to score it leaving each image out, then the images to predict
    assert results[0][0]["cache_hits"] == 2 * len(items) and results[1][0]["cache_hits"] == 3 * len(items)
    assert np.array_equal(results[0][1], results[1][1])
    assert sorted(path.name for path in cache.iterdir()) == ["i0.npz", "i1.npz", "i2.npz"]


def test_a_fit_scores_the_support_images_the_levels_count_without_their_own_patches(tmp_path):
    view, items = dataset(tmp_path)
    only_the_first_image_shows_b(view)
    family = spec(tmp_path, {"k": 3}, dataset=str(view), predict=items[:1])
    family["inputs"]["classes"] = ["a", "b"]
    worker.Family(family).fit(Session("j1", io.StringIO()))
    folder = tmp_path / "out" / "support.regions"
    assert sorted(path.name for path in folder.iterdir()) == ["i0.npz", "i2.npz"]  # i1 counts in no level
    alone = read_regions(folder / "i0.npz", ["a", "b"]).probs
    assert alone.shape == (2, 4, 4) and not alone[1].any()  # only its own patches have b: they do not vote
    assert read_regions(tmp_path / "out" / "regions" / "i0.npz", ["a", "b"]).probs[1].any()


def test_refined_edges_give_a_grid_four_times_finer(tmp_path):
    view, items = dataset(tmp_path)
    worker.Family(spec(tmp_path, {"refine_edges": True}, dataset=str(view), predict=items[:1])).fit(
        Session("j1", io.StringIO())
    )
    assert read_regions(tmp_path / "out" / "regions" / "i0.npz", ["a"]).probs.shape == (1, 16, 16)


def test_predict_reads_the_classes_and_the_size_from_the_bank(tmp_path):
    view, items = dataset(tmp_path)
    worker.Family(spec(tmp_path, dataset=str(view), predict=[])).fit(Session("j1", io.StringIO()))
    head = tmp_path / "out" / "weights" / "bank.npz"
    other = {**spec(tmp_path / "p", {"resolution": 448}, weights=str(head), predict=items[:1])}
    other["inputs"]["classes"] = []
    result = worker.Family(other).predict(Session("j1", io.StringIO()))
    assert result["predicted"] == 1
    assert read_regions(tmp_path / "p" / "out" / "regions" / "i0.npz", ["a"]).probs.shape == (1, 4, 4)


def test_a_small_bank_cap_samples_the_support_and_warns(tmp_path):
    view, items = dataset(tmp_path)
    found = worker.Family(spec(tmp_path, {"bank_size": 5}, dataset=str(view), predict=items[:1])).fit(
        Session("j1", io.StringIO())
    )
    assert found["bank"] == 5 and found["patches"] > 5
    with np.load(tmp_path / "out" / "weights" / "bank.npz") as stored:
        assert stored["tokens"].shape[0] == 5


def test_two_fits_give_the_same_files(tmp_path):
    view, items = dataset(tmp_path)
    for run in ("one", "two"):
        worker.Family(spec(tmp_path / run, {"bank_size": 5}, dataset=str(view), predict=items[:1])).fit(
            Session("j1", io.StringIO())
        )
    first, second = (
        read_regions(tmp_path / run / "out" / "regions" / "i0.npz", ["a"]).probs for run in ("one", "two")
    )
    assert np.array_equal(first, second)


def test_a_support_without_any_labelled_patch_is_refused(tmp_path):
    view, items = dataset(tmp_path)
    with pytest.raises(ValueError, match="no patch"):
        worker.Family(spec(tmp_path, {"patch_label_threshold": 1.5}, dataset=str(view), predict=[])).fit(
            Session("j1", io.StringIO())
        )


def test_a_broken_cache_file_is_encoded_again(tmp_path):
    view, items = dataset(tmp_path, 1)
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "i0.npz").write_bytes(b"broken")
    found = worker.Family(spec(tmp_path, dataset=str(view), predict=[], cache=str(cache))).fit(
        Session("j1", io.StringIO())
    )
    assert found["cache_hits"] == 1  # encoded again, then read from the cache to score it left out
    with np.load(cache / "i0.npz") as stored:
        assert stored["tokens"].dtype == np.float16 and stored["tokens"].shape[:2] == (4, 4)


def test_self_check_needs_the_weights_file_without_random_weights():
    with pytest.raises(FileNotFoundError):
        worker.Family({"params": {}}).self_check(Session("j1", io.StringIO()))


def test_a_fit_on_cached_images_never_builds_the_network(tmp_path, monkeypatch):
    view, items = dataset(tmp_path)
    cache = tmp_path / "cache"
    worker.Family(spec(tmp_path / "one", dataset=str(view), predict=items, cache=str(cache))).fit(
        Session("j1", io.StringIO())
    )
    again = worker.Family(spec(tmp_path / "two", dataset=str(view), predict=items, cache=str(cache)))
    monkeypatch.setattr(again, "load", lambda: pytest.fail("the network was built"))
    assert again.fit(Session("j1", io.StringIO()))["trained"] is True
