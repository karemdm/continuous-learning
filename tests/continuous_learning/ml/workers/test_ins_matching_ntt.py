"""The worker of ``ins-matching-ntt`` with the fake networks (NumPy only)."""

import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.segmentation.mask_predictions import read_instances
from continuous_learning.ml.workers._protocol import Session

WORKERS = Path(RUN_SCRIPT).parent
FAKE = {"test": {"fake": True}}
FAST = {"points_per_side": 8}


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


worker = load_worker("ins_matching_ntt")


def picture(path: Path, shade: int, square: tuple[int, int, int, int]) -> dict:
    """A grey picture with a bright square, as ``{id, path}``."""
    pixels = np.full((48, 64, 3), shade, dtype=np.uint8)
    x0, y0, x1, y1 = square
    pixels[y0:y1, x0:x1] = (250, 40, 40)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels).save(path)
    return {"id": path.stem.rjust(16, "0"), "path": str(path)}


def mask_png(path: Path, square: tuple[int, int, int, int]) -> str:
    """Write a 1-bit mask of the picture size with the square set."""
    pixels = np.zeros((48, 64), dtype=bool)
    x0, y0, x1, y1 = square
    pixels[y0:y1, x0:x1] = True
    Image.fromarray(pixels).save(path, format="PNG")
    return str(path)


def spec_of(folder: Path, **inputs) -> dict:
    support = [picture(folder / "s" / f"{n}.png", 60 + n, (8 + n, 8, 32 + n, 32)) for n in range(3)]
    lines = [
        {
            "image_id": item["id"],
            "path": item["path"],
            "w": 64,
            "h": 48,
            "objects": [
                {
                    "kind": "mask",
                    "class": "c001",
                    "png": mask_png(folder / f"m{n}.png", (8 + n, 8, 32 + n, 32)),
                }
            ],
            "absent": [],
            "complete": True,
        }
        for n, item in enumerate(support)
    ]
    (folder / "dataset.jsonl").write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    return {
        **FAKE,
        "seed": 3,
        "params": FAST,
        "out_dir": str(folder / "out"),
        "inputs": {"classes": ["c001"], "dataset": str(folder / "dataset.jsonl"), **inputs},
    }


def test_ins_matching_passes_the_segmentation_contract(mask_contract, tmp_path, monkeypatch):
    mask_contract.check_family("ins-matching-ntt", tmp_path, monkeypatch, extra=FAKE, params=FAST)


def test_the_manifest_declares_instances_by_example_with_the_components_of_detection():
    family = Families().get("ins-matching-ntt")
    detection = Families().get("det-matching-ntt")
    assert (family.functionality, family.approach, family.produces) == (
        "segmentation",
        "matching",
        ("instance_masks",),
    )
    assert family.components == detection.components and family.variants == detection.variants
    assert family.needs["data"] == ["masks"] and family.needs["rasterise"] is True
    assert family.licence == detection.licence


def test_fit_learns_the_exemplars_from_the_masks_and_writes_the_masks_it_finds(tmp_path):
    targets = [picture(tmp_path / "t" / "9.png", 70, (20, 10, 44, 34))]
    validation = [picture(tmp_path / "v" / "8.png", 66, (12, 8, 36, 32))]
    spec = spec_of(tmp_path, predict=targets, validation=validation)
    result = worker.Family(spec).fit(Session("j1", io.StringIO()))
    assert result["trained"] and result["exemplars"] == 3 and result["objects"] == 3
    found = read_instances(tmp_path / "out" / "instances" / f"{targets[0]['id']}.npz", ["c001"], (64, 48))
    assert found and all(item.class_id == "c001" for item in found)
    truth = np.zeros((48, 64), dtype=bool)
    truth[10:34, 20:44] = True
    best = max(found, key=lambda item: item.score)
    assert int((best.mask & truth).sum()) / int((best.mask | truth).sum()) > 0.5
    assert (tmp_path / "out" / "validation.instances" / f"{validation[0]['id']}.npz").is_file()
    assert (tmp_path / "out" / "weights" / "references.json").is_file()
    assert not (tmp_path / "out" / "boxes.jsonl").exists()


def test_fit_writes_the_masks_of_each_support_image_scored_without_itself(tmp_path):
    spec = spec_of(tmp_path, predict=[])
    worker.Family(spec).fit(Session("j1", io.StringIO()))
    folder = tmp_path / "out" / worker.SUPPORT
    lines = [
        json.loads(line) for line in (tmp_path / "dataset.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert sorted(path.stem for path in folder.iterdir()) == sorted(line["image_id"] for line in lines)
    overlaps = []
    for number, line in enumerate(lines):
        truth = np.zeros((48, 64), dtype=bool)
        truth[8:32, 8 + number : 32 + number] = True
        found = read_instances(folder / f"{line['image_id']}.npz", ["c001"], (64, 48))
        overlaps.append(
            max(
                (int((item.mask & truth).sum()) / int((item.mask | truth).sum()) for item in found), default=0
            )
        )
    assert max(overlaps) > 0.5  # the exemplars of the other images find the object of each one


def test_a_class_of_one_support_image_finds_nothing_of_its_own_on_it(tmp_path):
    spec = spec_of(tmp_path, predict=[])
    alone = picture(tmp_path / "s" / "7.png", 30, (36, 12, 60, 40))
    line = {
        "image_id": alone["id"],
        "path": alone["path"],
        "w": 64,
        "h": 48,
        "objects": [
            {"kind": "mask", "class": "c002", "png": mask_png(tmp_path / "m7.png", (36, 12, 60, 40))}
        ],
        "absent": [],
        "complete": True,
    }
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(dataset.read_text(encoding="utf-8") + "\n" + json.dumps(line), encoding="utf-8")
    spec["inputs"]["classes"] = ["c001", "c002"]
    worker.Family(spec).fit(Session("j1", io.StringIO()))
    found = read_instances(
        tmp_path / "out" / worker.SUPPORT / f"{alone['id']}.npz", ["c001", "c002"], (64, 48)
    )
    # scored with its own exemplar the square would be found as c002; left out, no reference of c002 remains
    assert all(item.class_id != "c002" for item in found)


def test_the_masks_kept_have_a_class_a_score_and_a_pixel_best_first_and_capped(monkeypatch):
    bank = SimpleNamespace(classes=["c001", "c002"], threshold=0.5)
    masks = np.ones((4, 3, 3), dtype=bool)
    masks[2] = False
    best = np.array([0, 1, 0, -1])
    scores = np.array([0.4, 0.9, 0.95, 0.99])
    boxes = np.array([[0.0, 0.0, 0.5, 0.5]] * 4)
    kept = worker.kept_masks(bank, best, scores, masks, boxes)
    assert [(name, score) for name, _, score in kept] == [("c002", 0.9), ("c001", 0.4)]
    monkeypatch.setattr(worker, "MAX_WRITTEN", 1)
    assert len(worker.kept_masks(bank, best, scores, masks, boxes)) == 1


def test_a_mask_inside_a_larger_one_of_its_class_is_not_written():
    bank = SimpleNamespace(classes=["c001"], threshold=0.5)
    masks = np.zeros((2, 10, 10), dtype=bool)
    masks[0, 2:8, 2:8] = True
    masks[1, 3:5, 3:5] = True
    boxes = np.array([[0.2, 0.2, 0.6, 0.6], [0.3, 0.3, 0.2, 0.2]])
    kept = worker.kept_masks(bank, np.array([0, 0]), np.array([0.7, 0.9]), masks, boxes)
    assert [score for _, _, score in kept] == [0.7]


def test_the_regions_are_never_cached_because_they_keep_masks(tmp_path):
    targets = [picture(tmp_path / "t" / "9.png", 70, (20, 10, 44, 34))]
    spec = spec_of(tmp_path, predict=targets, cache=str(tmp_path / "cache"))
    worker.Family(spec).fit(Session("j1", io.StringIO()))
    assert not (tmp_path / "cache").exists()


def test_predict_gives_the_same_masks_from_the_references(tmp_path):
    targets = [picture(tmp_path / "t" / "9.png", 70, (20, 10, 44, 34))]
    spec = spec_of(tmp_path, predict=targets)
    worker.Family(spec).fit(Session("j1", io.StringIO()))
    again = {**spec, "out_dir": str(tmp_path / "again")}
    again["inputs"] = {
        "classes": ["c001"],
        "weights": str(tmp_path / "out" / "weights" / "references.json"),
        "predict": targets,
    }
    worker.Family(again).predict(Session("j2", io.StringIO()))
    name = f"{targets[0]['id']}.npz"
    first = read_instances(tmp_path / "out" / "instances" / name, ["c001"], (64, 48))
    second = read_instances(tmp_path / "again" / "instances" / name, ["c001"], (64, 48))
    assert [(a.score, a.mask.tobytes()) for a in first] == [(b.score, b.mask.tobytes()) for b in second]


def test_a_polygon_that_reaches_the_worker_is_painted_with_its_holes():
    ring = [[0.25, 0.25], [0.75, 0.25], [0.75, 0.75], [0.25, 0.75]]
    hole = [[0.4, 0.4], [0.6, 0.4], [0.6, 0.6], [0.4, 0.6]]
    full = worker.polygon_mask({"points": ring, "holes": []}, 40, 40)
    holed = worker.polygon_mask({"points": ring, "holes": [hole]}, 40, 40)
    assert full[20, 20] and not holed[20, 20] and holed[12, 12] and not full[2, 2]


def test_an_unreadable_or_wrong_sized_mask_is_left_out(tmp_path):
    assert worker.read_mask(str(tmp_path / "missing.png"), 48, 64) is None
    other = tmp_path / "small.png"
    Image.fromarray(np.ones((4, 4), dtype=bool)).save(other, format="PNG")
    assert worker.read_mask(str(other), 48, 64) is None
