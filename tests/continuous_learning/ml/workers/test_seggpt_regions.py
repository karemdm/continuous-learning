"""The worker of ``sem-matching-seggpt`` in-process: a tiny SegGPT with random weights (no download). Marked
``ml``: skipped when the Python of the tests lacks torch or transformers."""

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
from continuous_learning.ml.workers._common import read_lines
from continuous_learning.ml.workers._protocol import Session
from continuous_learning.ml.workers._shots import pick_prompts

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytestmark = pytest.mark.ml

WORKERS = Path(RUN_SCRIPT).parent
TEST = {"test": {"random_weights": True}}


def load_worker():
    """Import the worker the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location(
            "seggpt_regions_under_test", WORKERS / "seggpt_regions.py"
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
        "params": params or {},
        "out_dir": str(tmp_path / "out"),
        "inputs": {"classes": ["a"], **inputs},
    }


def test_sem_matching_seggpt_passes_the_segmentation_contract(mask_contract, tmp_path, monkeypatch):
    mask_contract.check_family("sem-matching-seggpt", tmp_path, monkeypatch, extra=TEST)


def test_a_fit_saves_the_prompts_and_gives_probabilities_on_the_grid(tmp_path):
    view, items = dataset(tmp_path)
    found = worker.Family(spec(tmp_path, {"shots": 2}, dataset=str(view), predict=items[:1])).fit(
        Session("j1", io.StringIO())
    )
    assert found["trained"] is True and found["prompts"] == 2 and set(found["thresholds"]) == {"a"}
    with np.load(tmp_path / "out" / "weights" / "prompts.npz") as stored:
        assert stored["images_0"].shape == (2, 448, 448, 3) and stored["masks_0"].dtype == bool
    probs = read_regions(tmp_path / "out" / "regions" / "i0.npz", ["a"]).probs
    assert probs.shape == (1, worker.GRID, worker.GRID)


def test_a_fit_paints_the_support_images_the_levels_count_with_prompts_of_the_others(tmp_path):
    view, items = dataset(tmp_path)
    only_the_first_image_shows_b(view)
    family = spec(tmp_path, dataset=str(view), predict=items[:1])
    family["inputs"]["classes"] = ["a", "b"]
    worker.Family(family).fit(Session("j1", io.StringIO()))
    folder = tmp_path / "out" / worker.SUPPORT
    assert sorted(path.name for path in folder.iterdir()) == ["i0.npz", "i2.npz"]  # i1 counts in no level
    alone = read_regions(folder / "i0.npz", ["a", "b"]).probs
    assert alone.shape == (2, worker.GRID, worker.GRID) and not alone[1].any()  # b had no other prompt
    assert read_regions(tmp_path / "out" / "regions" / "i0.npz", ["a", "b"]).probs[1].any()


def test_predict_reads_the_classes_and_the_prompts_from_the_artefact(tmp_path):
    view, items = dataset(tmp_path)
    worker.Family(spec(tmp_path, dataset=str(view), predict=[])).fit(Session("j1", io.StringIO()))
    other = spec(tmp_path / "p", weights=str(tmp_path / "out" / "weights" / "prompts.npz"), predict=items[:1])
    other["inputs"]["classes"] = []
    result = worker.Family(other).predict(Session("j1", io.StringIO()))
    assert result["predicted"] == 1
    assert read_regions(tmp_path / "p" / "out" / "regions" / "i0.npz", ["a"]).probs.shape[0] == 1


def test_a_support_without_a_mask_is_refused(tmp_path):
    view, _ = dataset(tmp_path)
    other = spec(tmp_path, dataset=str(view))
    other["inputs"]["classes"] = ["other"]
    with pytest.raises(ValueError, match="no image"):
        worker.Family(other).fit(Session("j1", io.StringIO()))


def test_a_class_without_a_prompt_gets_zero_probability(tmp_path):
    view, items = dataset(tmp_path)
    family = worker.Family(spec(tmp_path, dataset=str(view), predict=items[:1]))
    family.classes = ["a", "b"]
    prompts = pick_prompts(family.candidates(read_lines(view), Session("j1", io.StringIO())), family.shots)
    probs = family.image_probs(prompts, Image.open(items[0]["path"]).convert("RGB"))
    assert probs.shape == (2, worker.GRID, worker.GRID) and not probs[1].any()


def test_the_weights_file_is_needed_without_random_weights():
    with pytest.raises(FileNotFoundError):
        worker.Family({"params": {}}).self_check(Session("j1", io.StringIO()))


def test_the_manifest_declares_regions_with_scores_and_references():
    family = Families().get("sem-matching-seggpt")
    assert (family.functionality, family.produces, family.artefact) == (
        "segmentation",
        ("region_probs",),
        "references",
    )
    assert family.provides_scores is True and family.approach == "matching"
    assert family.maturity == "practical" and family.recommended_for == ("cuda",)
    assert family.extra == "seggpt" and family.devices["cpu"] == "slow"
