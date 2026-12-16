"""The worker of ``ins-finetune-maskrcnn`` with the NumPy engine and the real Mask R-CNN (marked ``ml``):
random weights on a few small images, and the COCO weights when their file is in the cache."""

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
from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.segmentation.mask_predictions import read_instances
from continuous_learning.ml.workers._protocol import Session

WORKERS = Path(RUN_SCRIPT).parent
FAKE = {"test": {"fake": True}}
FAST = {"epochs": 3, "batch_size": 2, "patience": 0}
CLASSES = ["c001", "c002"]
SIZE = (48, 32)


def load_worker():
    """Import the worker the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location("ins_finetune_under_test", WORKERS / "ins_finetune.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


worker = load_worker()


def picture(path: Path, shade: int) -> dict:
    """A grey picture with a bright block on the left and a dark one on the right, as ``{id, path}``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.full((SIZE[1], SIZE[0], 3), 100, dtype=np.uint8)
    pixels[8:24, 4:20] = shade
    pixels[8:24, 28:44] = 20
    Image.fromarray(pixels).save(path)
    return {"id": path.stem.rjust(16, "0"), "path": str(path)}


def view(path: Path, items: list[dict]) -> Path:
    """A dataset view: a polygon of c001 on the bright block and a polygon of c002 on the dark one."""
    left = [[4 / 48, 8 / 32], [20 / 48, 8 / 32], [20 / 48, 24 / 32], [4 / 48, 24 / 32]]
    right = [[28 / 48, 8 / 32], [44 / 48, 8 / 32], [44 / 48, 24 / 32], [28 / 48, 24 / 32]]
    objects = [
        {"kind": "polygon", "class": "c001", "points": left, "holes": []},
        {"kind": "polygon", "class": "c002", "points": right, "holes": []},
    ]
    lines = [
        {"image_id": item["id"], "path": item["path"], "w": 48, "h": 32, "objects": objects, "absent": []}
        for item in items
    ]
    path.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    return path


def spec_of(folder: Path, **params) -> dict:
    train = [picture(folder / "t" / f"{n}.png", 200 + n) for n in range(4)]
    check = [picture(folder / "v" / f"{n + 10}.png", 210 + n) for n in range(2)]
    targets = [picture(folder / "p" / f"{n + 20}.png", 205 + n) for n in range(2)]
    return {
        **FAKE,
        "seed": 3,
        "params": {**FAST, **params},
        "out_dir": str(folder / "out"),
        "inputs": {
            "classes": CLASSES,
            "dataset": str(view(folder / "dataset.jsonl", train)),
            "validation_dataset": str(view(folder / "validation.jsonl", check)),
            "validation": check,
            "predict": targets,
        },
    }


def session() -> tuple[Session, io.StringIO]:
    out = io.StringIO()
    return Session("j1", out), out


def test_ins_finetune_passes_the_segmentation_contract(mask_contract, tmp_path, monkeypatch):
    mask_contract.check_family("ins-finetune-maskrcnn", tmp_path, monkeypatch, extra=FAKE, params=FAST)


def test_the_manifest_declares_a_finetune_instance_family_on_the_torchvision_component():
    family = Families().get("ins-finetune-maskrcnn")
    assert (family.functionality, family.approach, family.artefact) == ("segmentation", "finetune", "weights")
    assert family.produces == ("instance_masks",) and family.extra == "maskrcnn"
    assert family.licence["kind"] == "custom" and family.licence["verified"] is False
    component = Components().get("maskrcnn")
    assert component.kind == "detector" and component.variant("r50fpn").weights.direct.startswith(
        "https://download.pytorch.org/models/"
    )


def test_fit_reports_every_epoch_and_writes_a_mask_for_each_object(tmp_path):
    spec = spec_of(tmp_path)
    live, out = session()
    result = worker.Family(spec).fit(live)
    assert result["trained"] is True and result["epochs_run"] == 3 and result["objects"] == 8
    epochs = [json.loads(line) for line in out.getvalue().splitlines() if '"epoch"' in line]
    assert [item["epoch"] for item in epochs] == [1, 2, 3]
    assert all({"val_ap50", "loss"} <= set(item["metrics"]) for item in epochs)
    assert result["validation"]["ap50"] > 0.9 and result["validation"]["n"] == 2
    target = spec["inputs"]["predict"][0]["id"]
    found = read_instances(tmp_path / "out" / "instances" / f"{target}.npz", CLASSES, SIZE)
    assert sorted(item.class_id for item in found) == CLASSES
    by_class = {item.class_id: item.mask for item in found}
    assert by_class["c001"][16, 10] and not by_class["c001"][16, 36]
    assert by_class["c002"][16, 36] and not by_class["c002"][16, 10]


def test_without_validation_objects_the_last_epoch_is_kept(finetune_checks):
    finetune_checks(worker, spec_of, session).without_validation_keeps_the_last_epoch()


def test_patience_stops_when_the_validation_does_not_improve(finetune_checks):
    finetune_checks(worker, spec_of, session).patience_stops_without_improvement()


def test_an_unreadable_training_image_is_warned_and_skipped(finetune_checks):
    finetune_checks(worker, spec_of, session).unreadable_image_is_warned_and_skipped()


def test_the_ranked_detections_give_the_area_under_the_precision_recall_curve():
    assert worker.average_precision([], 3) == 0.0 and worker.average_precision([(0.9, True)], 0) == 0.0
    assert worker.average_precision([(0.9, True), (0.8, True)], 2) == pytest.approx(1.0)
    assert worker.average_precision([(0.9, False), (0.8, True)], 1) == pytest.approx(0.5)


def test_a_duplicate_detection_of_one_object_is_a_false_positive():
    mask = np.zeros((1, 8, 8), bool)
    mask[0, 2:6, 2:6] = True
    truth = {"a": (np.zeros((1, 4), np.float32), np.array([1]), mask)}
    twice = {"a": (np.array([1, 1]), np.array([0.9, 0.8]), np.concatenate([mask, mask]))}
    once = {"a": (np.array([1]), np.array([0.9]), mask)}
    assert worker.ap50(truth, once, 1) == pytest.approx(1.0)
    assert worker.ap50(truth, twice, 1) == pytest.approx(1.0)  # the extra one ranks after the true one
    assert worker.ap50(truth, {}, 1) == 0.0 and worker.ap50({}, once, 1) == 0.0
    misplaced = np.roll(mask, 3, axis=2)
    assert worker.ap50(truth, {"a": (np.array([1]), np.array([0.9]), misplaced)}, 1) == 0.0


def test_the_mask_iou_is_the_overlap_over_the_union():
    one = np.zeros((1, 4, 4), bool)
    one[0, :2] = True
    two = np.zeros((2, 4, 4), bool)
    two[0, :2] = True
    two[1, 1:3] = True
    assert worker.mask_iou(one, two).tolist() == [[1.0, pytest.approx(1 / 3)]]


def test_a_warm_start_begins_from_an_earlier_version_with_the_same_classes(finetune_checks):
    finetune_checks(worker, spec_of, session).warm_start_is_skipped_for_other_classes_or_lost_weights()


def test_predict_uses_the_version_the_fit_wrote(tmp_path):
    spec = spec_of(tmp_path)
    worker.Family(spec).fit(session()[0])
    again = {**spec, "out_dir": str(tmp_path / "again")}
    again["inputs"] = {**spec["inputs"], "weights": str(tmp_path / "out" / "weights" / "model.npz")}
    result = worker.Family(again).predict(session()[0])
    assert result["predicted"] == 2 and result["skipped"] == []


def real_spec(folder: Path, weights: str | None = None, **params) -> dict:
    """A spec for the real network, with random weights or the COCO weights file."""
    spec = spec_of(folder, **params)
    spec["test"] = {"min_steps": 1} if weights else {"random_weights": True, "min_steps": 1}
    spec["component"] = {"detector": {"weights": weights, "size": 128}}
    spec["params"]["resolution"] = 128
    return spec


@pytest.mark.ml
def test_the_real_network_with_random_weights_keeps_the_contract():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    family = worker.Family({"test": {"random_weights": True}, "params": {}})
    assert family.self_check(session()[0]) == {"ok": True, "checks": ["loss", "range", "determinism"]}


@pytest.mark.ml
@pytest.mark.slow
def test_the_real_mask_rcnn_fits_and_predicts_with_random_weights(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("safetensors")
    spec = real_spec(tmp_path, epochs=1)
    result = worker.Family(spec).fit(session()[0])
    assert result["trained"] is True and result["epochs_run"] == 1
    assert (tmp_path / "out" / "weights" / "model.safetensors").is_file()
    again = {**spec, "out_dir": str(tmp_path / "again")}
    again["inputs"] = {**spec["inputs"], "weights": str(tmp_path / "out" / "weights" / "model.safetensors")}
    assert worker.Family(again).predict(session()[0])["predicted"] == 2


@pytest.mark.ml
@pytest.mark.slow
def test_the_coco_mask_rcnn_learns_two_blocks_on_a_few_epochs(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("safetensors")
    weights = os.environ.get("CL_TEST_MASKRCNN")
    if not weights or not Path(weights).is_file():
        pytest.skip("the Mask R-CNN weights file is not in the cache")
    spec = real_spec(tmp_path, weights, epochs=6)
    result = worker.Family(spec).fit(session()[0])
    assert result["validation"]["ap50"] > 0.5


def test_export_writes_a_stand_in_and_skips_the_check_with_the_numpy_engine(tmp_path):
    worker.Family(spec_of(tmp_path / "a")).fit(session()[0])
    spec = {
        **FAKE,
        "out_dir": str(tmp_path / "x"),
        "inputs": {"weights": str(tmp_path / "a" / "out" / "weights" / "model.npz")},
    }
    result = worker.Family(spec).export(session()[0])
    assert (result["file"], result["layout"], result["check"]) == ("model.onnx", "objects", "skipped")
    assert (tmp_path / "x" / "model.onnx").is_file() and result["check_reason"] == "fake engine"


@pytest.mark.ml
def test_the_real_mask_rcnn_exports_objects_that_onnx_runtime_reproduces_at_any_size(tmp_path):
    for name in ("torch", "torchvision", "safetensors", "onnx", "onnxruntime"):
        pytest.importorskip(name)
    made = worker.Family({"test": {"random_weights": True}, "out_dir": str(tmp_path / "v"), "params": {}})
    made.classes = list(CLASSES)
    made.engine.size = 128
    made.engine.build(made.classes, pretrained=False)
    made.write_model()
    spec = {
        "out_dir": str(tmp_path / "x"),
        "inputs": {"weights": str(tmp_path / "v" / "weights" / "model.json")},
    }
    result = worker.Family(spec).export(session()[0])
    assert result["check"] == "passed", result
    assert (result["layout"], result["size"], result["opset"]) == ("objects", 128, 17)
    onnxruntime = pytest.importorskip("onnxruntime")
    runtime = onnxruntime.InferenceSession(
        str(tmp_path / "x" / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    image = np.random.default_rng(1).random((3, 96, 160)).astype(np.float32)
    scores, labels, boxes, masks = runtime.run(None, {"image": image})
    assert [item.name for item in runtime.get_outputs()] == ["scores", "labels", "boxes", "masks"]
    assert masks.shape[1:] == (96, 160) and len(scores) == len(labels) == len(boxes) == len(masks)
