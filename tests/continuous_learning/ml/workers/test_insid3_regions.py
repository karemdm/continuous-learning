"""The worker of ``sem-matching-insid3`` in-process: DINOv3 ViT-S/16 with random weights (no download)
at 64 px, so a patch grid of 4 x 4. Marked ``ml``: skipped when the Python of the tests lacks torch or timm.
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
SMALL = {"resolution": 64}


def load_worker():
    """Import the worker the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location(
            "insid3_regions_under_test", WORKERS / "insid3_regions.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


worker = load_worker()


def picture(path, value):
    pixels = np.random.default_rng(value).integers(0, 255, (32, 48, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path)
    return str(path)


def mask(path, left):
    pixels = np.zeros((32, 48), dtype=bool)
    pixels[:, left : left + 16] = True
    Image.fromarray(pixels).save(path)
    return str(path)


def dataset(tmp_path, count=3):
    lines = []
    for number in range(count):
        lines.append(
            {
                "image_id": f"i{number}",
                "path": picture(tmp_path / f"i{number}.png", number),
                "w": 48,
                "h": 32,
                "objects": [
                    {"kind": "mask", "class": "a", "png": mask(tmp_path / f"m{number}.png", number * 8)}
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


def spec(tmp_path, **inputs):
    return {
        **TEST,
        "seed": 3,
        "device": "cpu",
        "params": dict(SMALL),
        "out_dir": str(tmp_path / "out"),
        "inputs": {"classes": ["a"], **inputs},
    }


def test_sem_matching_insid3_passes_the_segmentation_contract(mask_contract, tmp_path, monkeypatch):
    mask_contract.check_family("sem-matching-insid3", tmp_path, monkeypatch, params=SMALL, extra=TEST)


def test_the_worker_uses_dinov3_patches_of_16_pixels_and_the_prototype_head():
    found = worker.Family(spec(Path("x")))
    assert found.model_name == "vit_small_patch16_dinov3.lvd1689m" and found.patch == 16
    assert found.kind == "prototype" and found.grid() == (4, 4)


def test_a_fit_gives_probabilities_on_the_grid_without_training(tmp_path):
    view, items = dataset(tmp_path)
    found = worker.Family(spec(tmp_path, dataset=str(view), predict=items[:1])).fit(
        Session("j1", io.StringIO())
    )
    assert found["trained"] is True and found["patches"] > 0 and set(found["thresholds"]) == {"a"}
    probs = read_regions(tmp_path / "out" / "regions" / "i0.npz", ["a"]).probs
    assert probs.shape == (1, 4, 4) and 0.0 <= float(probs.min()) and float(probs.max()) <= 1.0


def test_a_fit_scores_the_support_images_the_levels_count_with_prototypes_of_the_others(tmp_path):
    view, items = dataset(tmp_path)
    only_the_first_image_shows_b(view)
    family = spec(tmp_path, dataset=str(view), predict=items[:1])
    family["inputs"]["classes"] = ["a", "b"]
    worker.Family(family).fit(Session("j1", io.StringIO()))
    folder = tmp_path / "out" / "support.regions"
    assert sorted(path.name for path in folder.iterdir()) == ["i0.npz", "i2.npz"]  # i1 counts in no level
    alone = read_regions(folder / "i0.npz", ["a", "b"]).probs
    assert alone.shape == (2, 4, 4) and not alone[1].any()  # b has no prototype without its own patches
    assert read_regions(tmp_path / "out" / "regions" / "i0.npz", ["a", "b"]).probs[1].any()


def test_a_support_of_one_image_leaves_nothing_to_score_it_with(tmp_path):
    view, _ = dataset(tmp_path, 1)
    worker.Family(spec(tmp_path, dataset=str(view), predict=[])).fit(Session("j1", io.StringIO()))
    assert not any((tmp_path / "out" / "support.regions").iterdir())


def test_the_manifest_declares_a_custom_licence_an_experimental_matching_family_never_recommended():
    family = Families().get("sem-matching-insid3")
    assert (family.functionality, family.approach, family.produces) == (
        "segmentation",
        "matching",
        ("region_probs",),
    )
    assert family.components == ("dinov3",) and family.maturity == "experimental"
    assert family.licence["kind"] == "custom" and family.licence["weights"] == "dinov3-license"
    assert family.licence["gated"] is False and family.recommended_for == ()
    assert family.devices["cpu"] == "slow" and "head" not in family.params["properties"]
