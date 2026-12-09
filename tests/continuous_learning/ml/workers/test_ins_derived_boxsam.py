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
from continuous_learning.ml.segmentation.mask_predictions import check_files, read_instances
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


worker = load_worker("ins_derived_boxsam")
SIZE = (40, 30)
CLASSES = ["c001", "c002"]


def session(cancelled=False):
    made = Session("j1", io.StringIO())
    if cancelled:
        made.request_cancel()
    return made


def images(folder, count):
    folder.mkdir(parents=True, exist_ok=True)
    items = []
    for number in range(count):
        pixels = np.full((SIZE[1], SIZE[0], 3), 30, dtype=np.uint8)
        pixels[8:20, 10:30] = 200
        path = folder / f"{number}.png"
        Image.fromarray(pixels).save(path)
        items.append({"id": f"{number:016x}", "path": str(path)})
    return items


def spec(folder, op, **inputs):
    return {
        "op": op,
        "params": {},
        "out_dir": str(folder / "out"),
        "test": {"fake": True},
        "inputs": {"classes": CLASSES, **inputs},
    }


def boxes_file(folder, items, boxes):
    path = folder / "boxes.json"
    path.write_text(json.dumps({item["id"]: boxes for item in items}), encoding="utf-8")
    return str(path)


BOX = {"class": "c001", "bbox": [0.2, 0.2, 0.6, 0.5], "score": 0.9}


def test_the_manifest_declares_a_derived_family_that_reads_a_detection_version():
    family = Families().get("ins-derived-boxsam")
    assert (family.functionality, family.approach, family.artefact) == ("segmentation", "derived", "none")
    assert family.produces == ("instance_masks",) and family.needs["source"] == "detection"
    assert family.licence["research_only"] is False and family.components == ("sam21",)


def test_a_pixel_box_stays_inside_the_image_with_at_least_one_pixel():
    box = worker.pixel_box([0.5, 0.5, 0.0, 0.0], 30, 40)
    assert box.tolist() == [20.0, 15.0, 21.0, 16.0]
    far = worker.pixel_box([1.0, 1.0, 0.5, 0.5], 30, 40)
    assert far.tolist() == [39.0, 29.0, 40.0, 30.0]


def test_a_mask_that_stays_in_its_box_is_kept_and_one_that_spills_out_falls_back_to_the_box():
    box = np.asarray([10.0, 8.0, 30.0, 20.0], dtype=np.float32)
    inside = np.zeros((1, 30, 40), dtype=bool)
    inside[0, 9:19, 11:29] = True
    mask, factor, fallback = worker.choose_mask(inside, np.asarray([0.8]), box, (30, 40))
    assert fallback is False and factor == 0.8 and bool((mask == inside[0]).all())
    spill = np.ones((1, 30, 40), dtype=bool)
    mask, factor, fallback = worker.choose_mask(spill, np.asarray([0.9]), box, (30, 40))
    assert fallback is True and factor == worker.FALLBACK_SCORE
    assert int(mask.sum()) == 12 * 20 and bool(mask[8:20, 10:30].all())


def test_the_best_consistent_mask_wins_over_a_better_scored_one_that_spills():
    box = np.asarray([10.0, 8.0, 30.0, 20.0], dtype=np.float32)
    masks = np.zeros((2, 30, 40), dtype=bool)
    masks[0] = True
    masks[1, 10:18, 12:28] = True
    mask, factor, fallback = worker.choose_mask(masks, np.asarray([0.95, 0.6]), box, (30, 40))
    assert fallback is False and factor == 0.6 and int(mask.sum()) == 8 * 16


def test_fit_writes_masks_for_validation_and_targets_that_the_core_reads(tmp_path):
    validation, targets = images(tmp_path / "v", 2), images(tmp_path / "t", 3)
    boxes = boxes_file(tmp_path, validation + targets, [BOX])
    result = worker.Family(spec(tmp_path, "fit", boxes=boxes, validation=validation, predict=targets)).fit(
        session()
    )
    assert result["trained"] is True and result["predicted"] == 5 and result["skipped"] == []
    for name, items in (("validation.instances", validation), ("instances", targets)):
        folder = tmp_path / "out" / name
        assert check_files(folder, {item["id"] for item in items}) == {item["id"] for item in items}
        found = read_instances(folder / f"{items[0]['id']}.npz", CLASSES, SIZE)
        assert [item.class_id for item in found] == ["c001"] and 0.0 < found[0].score <= 0.9
    assert not (tmp_path / "out" / "weights").exists()


def test_an_image_with_no_box_gets_an_empty_file_and_one_without_an_entry_none(tmp_path):
    items = images(tmp_path / "t", 2)
    path = tmp_path / "boxes.json"
    path.write_text(json.dumps({items[0]["id"]: []}), encoding="utf-8")
    result = worker.Family(spec(tmp_path, "predict", boxes=str(path), predict=items)).predict(session())
    assert result["predicted"] == 1
    folder = tmp_path / "out" / "instances"
    assert read_instances(folder / f"{items[0]['id']}.npz", CLASSES, SIZE) == []
    assert not (folder / f"{items[1]['id']}.npz").exists()


def test_a_box_too_small_for_min_area_gives_no_mask(tmp_path):
    items = images(tmp_path / "t", 1)
    boxes = boxes_file(tmp_path, items, [{"class": "c001", "bbox": [0.5, 0.5, 0.02, 0.02], "score": 0.9}])
    made = {**spec(tmp_path, "predict", boxes=boxes, predict=items), "params": {"min_area": 0.1}}
    worker.Family(made).predict(session())
    assert read_instances(tmp_path / "out" / "instances" / f"{items[0]['id']}.npz", CLASSES, SIZE) == []


def test_two_runs_give_the_same_masks(tmp_path):
    items = images(tmp_path / "t", 2)
    outputs = []
    for run in ("one", "two"):
        folder = tmp_path / run
        folder.mkdir()
        boxes = boxes_file(folder, items, [BOX])
        worker.Family(spec(folder, "predict", boxes=boxes, predict=items)).predict(session())
        outputs.append([(folder / "out" / "instances" / f"{item['id']}.npz").read_bytes() for item in items])
    assert outputs[0] == outputs[1]


def test_a_cancel_stops_before_the_first_image_and_a_bad_image_is_warned_and_skipped(tmp_path):
    items = images(tmp_path / "t", 2)
    boxes = boxes_file(tmp_path, items, [BOX])
    stopped = worker.Family(spec(tmp_path, "fit", boxes=boxes, predict=items)).fit(session(cancelled=True))
    assert stopped["trained"] is False and stopped["predicted"] == 0
    Path(items[0]["path"]).write_bytes(b"not an image")
    lines = io.StringIO()
    result = worker.Family(spec(tmp_path / "again", "predict", boxes=boxes, predict=items)).predict(
        Session("j", lines)
    )
    assert result["skipped"] == [items[0]["id"]] and result["predicted"] == 1
    assert '"bad_image"' in lines.getvalue()


def test_self_check_passes(tmp_path):
    assert worker.Family(spec(tmp_path, "self_check")).self_check(session())["ok"] is True


@pytest.mark.ml
def test_the_real_network_with_random_weights_keeps_the_contract(tmp_path):
    for name in ("torch", "sam2"):
        pytest.importorskip(name)
    made = {**spec(tmp_path, "self_check"), "test": {"random_weights": True}}
    made["component"] = {"sam": {"model": "configs/sam2.1/sam2.1_hiera_t.yaml"}}
    assert worker.Family(made).self_check(session())["ok"] is True
