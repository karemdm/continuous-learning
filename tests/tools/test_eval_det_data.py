"""The data of the offline detection evaluations (tools/eval_det_data.py), with the fake networks."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
for name in ("eval_data", "eval_det_data"):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
eval_det_data = sys.modules["eval_det_data"]


def coco_folder(root: Path) -> Path:
    (root / "images").mkdir(parents=True)
    images, notes = [], []
    for number in range(1, 5):
        pixels = np.full((64, 80, 3), 30, dtype=np.uint8)
        pixels[10:40, 10 + number : 50, :] = (200, 40 * number, 20)
        Image.fromarray(pixels).save(root / "images" / f"{number}.png")
        images.append({"id": number, "file_name": f"{number}.png", "width": 80, "height": 64})
        notes.append(
            {"id": number, "image_id": number, "bbox": [10 + number, 10, 40 - number, 30], "category_id": 2}
        )
    notes.append({"id": 9, "image_id": 1, "bbox": [0, 0, 0, 5], "category_id": 2})  # no area: left out
    categories = [{"id": 0, "name": "super"}, {"id": 2, "name": "tile"}]
    coco = {"images": images, "annotations": notes, "categories": categories}
    (root / "coco.json").write_text(json.dumps(coco), encoding="utf-8")
    return root


def test_read_coco_keeps_the_classes_with_boxes_and_makes_the_boxes_relative(tmp_path):
    classes, items = eval_det_data.read_coco(coco_folder(tmp_path / "coco"))
    assert classes == ["tile"]
    assert [item["id"] for item in items] == ["000001", "000002", "000003", "000004"]
    assert items[0]["boxes"] == [[11 / 80, 10 / 64, 39 / 80, 30 / 64]] and items[0]["labels"] == [0]


def test_precompute_keeps_regions_and_exemplars_per_image_and_goes_on_where_it_stopped(tmp_path):
    folder = coco_folder(tmp_path / "coco")
    spec = {"seed": 0, "test": {"fake": True}, "params": {"points_per_side": 8}, "inputs": {}}
    out = tmp_path / "regions" / "tiles"
    assert eval_det_data.precompute(folder, out, spec, limit=3) == 3
    assert eval_det_data.precompute(folder, out, spec, limit=3) == 0  # already there
    data = eval_det_data.load(out)
    assert data.name == "tiles" and data.classes == ["tile"] and len(data.images) == 3
    image = data.images[0]
    assert image.boxes.shape[1] == 4 and image.vectors.shape[0] == image.boxes.shape[0]
    assert image.exemplars.shape == (1, image.vectors.shape[1]) and image.labels.tolist() == [0]
    assert np.allclose(np.linalg.norm(image.exemplars, axis=1), 1.0, atol=1e-2)


def test_split_and_support_pick_until_every_class_has_its_boxes():
    reference, pool = eval_det_data.split_images(10, 0)
    assert len(reference) == 3 and sorted([*reference, *pool]) == list(range(10))
    images = [
        eval_det_data.DetImage(
            str(n), np.zeros((0, 4)), np.zeros((0, 2)), np.zeros((1, 4)), np.array([n % 2]), np.zeros((1, 2))
        )
        for n in range(6)
    ]
    data = eval_det_data.DetData("toy", ["a", "b"], images)
    picked = eval_det_data.pick_support(data, np.arange(6), 2, np.random.default_rng(0))
    labels = [int(data.images[n].labels[0]) for n in picked]
    assert labels.count(0) == 2 and labels.count(1) == 2


def test_the_session_never_cancels_and_prints_what_the_worker_says(capsys):
    session = eval_det_data.Session()
    session.progress("masks", 1, 2)
    session.warning("bad_image", "cannot read x", {})
    session.log("done")
    assert session.cancelled() is False
    assert capsys.readouterr().out.splitlines() == ["warning bad_image: cannot read x", "done"]


def test_the_worker_spec_names_the_cpu_pair():
    spec = eval_det_data.worker_spec("sam.pt", "dino.safetensors", 16, Path("cache"))
    assert spec["params"]["points_per_side"] == 16
    assert spec["component"]["sam"]["weights"] == "sam.pt" and spec["component"]["dino"]["size"] == 448
