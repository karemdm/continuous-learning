"""The worker of ``ins-finetune-rfdetr`` with the NumPy engine and the real network with random weights
(marked ``ml``)."""

import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.segmentation.mask_predictions import read_instances
from continuous_learning.ml.workers._common import read_lines
from continuous_learning.ml.workers._protocol import Session

WORKERS = Path(RUN_SCRIPT).parent
FAKE = {"test": {"fake": True}}
FAST = {"epochs": 3, "batch_size": 2, "patience": 0}
WIDTH, HEIGHT = 32, 24


def load_worker():
    """Import the worker the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location(
            "ins_finetune_rfdetr_under_test", WORKERS / "ins_finetune_rfdetr.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


worker = load_worker()


def picture(path: Path, shade: int) -> dict:
    """A flat picture of one shade, as ``{id, path}``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((HEIGHT, WIDTH, 3), shade, dtype=np.uint8)).save(path)
    return {"id": path.stem.rjust(16, "0"), "path": str(path)}


def mask_file(path: Path, box: tuple[int, int, int, int]) -> str:
    """A mask PNG with the box (left, top, right, bottom) in white."""
    pixels = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
    pixels[box[1] : box[3], box[0] : box[2]] = 255
    Image.fromarray(pixels).save(path)
    return str(path)


def view(path: Path, items: list[dict], shades: list[int]) -> Path:
    """Write a dataset view: dark images have a mask of c001 on the left, bright ones of c002 on the right."""
    lines = []
    for item, shade in zip(items, shades, strict=True):
        name, box = ("c001", (2, 4, 14, 16)) if shade < 128 else ("c002", (18, 4, 30, 16))
        png = mask_file(path.parent / f"{item['id']}.mask.png", box)
        lines.append(
            {
                "image_id": item["id"],
                "path": item["path"],
                "w": WIDTH,
                "h": HEIGHT,
                "objects": [{"kind": "mask", "class": name, "png": png}],
                "absent": [],
                "complete": True,
            }
        )
    path.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    return path


def spec_of(folder: Path, **params) -> dict:
    shades = [20, 40, 220, 240]
    train = [picture(folder / "t" / f"{n}.png", shade) for n, shade in enumerate(shades)]
    check = [picture(folder / "v" / f"{n + 10}.png", shade) for n, shade in enumerate([30, 230])]
    targets = [picture(folder / "p" / f"{n + 20}.png", shade) for n, shade in enumerate([25, 235])]
    return {
        **FAKE,
        "seed": 3,
        "params": {**FAST, **params},
        "out_dir": str(folder / "out"),
        "inputs": {
            "classes": ["c001", "c002"],
            "dataset": str(view(folder / "dataset.jsonl", train, shades)),
            "validation_dataset": str(view(folder / "validation.jsonl", check, [30, 230])),
            "validation": check,
            "predict": targets,
        },
    }


def session() -> tuple[Session, io.StringIO]:
    out = io.StringIO()
    return Session("j1", out), out


def test_ins_finetune_passes_the_segmentation_contract(mask_contract, tmp_path, monkeypatch):
    mask_contract.check_family("ins-finetune-rfdetr", tmp_path, monkeypatch, extra=FAKE, params=FAST)


def test_the_manifest_declares_experimental_instances_on_the_segmentation_checkpoints():
    family = Families().get("ins-finetune-rfdetr")
    assert (family.functionality, family.approach, family.artefact) == ("segmentation", "finetune", "weights")
    assert family.produces == ("instance_masks",) and family.maturity == "experimental"
    assert family.needs["data"] == ["masks"] and family.needs["rasterise"] is True
    assert family.components == ("rfdetr-seg",) and family.extra == "rfdetr"
    assert family.licence["research_only"] is False and family.licence["gated"] is False
    component = Components().get("rfdetr-seg")
    assert {variant.id for variant in component.variants} == {variant["id"] for variant in family.variants}
    for variant in component.variants:  # only the Apache-2.0 checkpoints: no XL, no 2XL
        assert variant.weights.licence == "Apache-2.0" and variant.weights.repo.startswith(
            "Roboflow/rf-detr-seg-"
        )
        assert not variant.weights.repo.endswith(("xlarge", "xxlarge"))


def test_fit_reports_every_epoch_keeps_the_best_and_writes_the_instances_of_each_class(tmp_path):
    spec = spec_of(tmp_path)
    live, out = session()
    result = worker.Family(spec).fit(live)
    assert result["trained"] is True and result["epochs_run"] == 3
    epochs = [json.loads(line) for line in out.getvalue().splitlines() if '"epoch"' in line]
    assert [item["epoch"] for item in epochs] == [1, 2, 3]
    assert 1 <= result["best_epoch"] <= 3 and result["validation"]["map50"] == pytest.approx(1.0)
    assert result["objects"] == 4
    dark, bright = (
        tmp_path / "out" / "instances" / f"{item['id']}.npz" for item in spec["inputs"]["predict"]
    )
    first = read_instances(dark, ["c001", "c002"], (WIDTH, HEIGHT))
    second = read_instances(bright, ["c001", "c002"], (WIDTH, HEIGHT))
    assert first[0].class_id == "c001" and second[0].class_id == "c002"
    assert first[0].mask.shape == (HEIGHT, WIDTH)
    assert len(list((tmp_path / "out" / "validation.instances").glob("*.npz"))) == 2
    description = json.loads((tmp_path / "out" / "weights" / "model.json").read_text(encoding="utf-8"))
    assert description["classes"] == ["c001", "c002"] and description["file"] == "model.npz"


def test_without_validation_masks_the_last_epoch_is_kept(finetune_checks):
    finetune_checks(worker, spec_of, session).without_validation_keeps_the_last_epoch()


def test_an_unreadable_training_image_is_warned_and_skipped(finetune_checks):
    finetune_checks(worker, spec_of, session).unreadable_image_is_warned_and_skipped(delete_files=True)


def test_a_mask_that_cannot_be_read_skips_its_image_and_a_batch_of_none_trains_nothing(tmp_path):
    spec = spec_of(tmp_path)
    first = json.loads(Path(spec["inputs"]["dataset"]).read_text(encoding="utf-8").splitlines()[0])
    Path(first["objects"][0]["png"]).unlink()
    live, out = session()
    assert worker.Family(spec).fit(live)["trained"] is True
    assert '"bad_image"' in out.getvalue()


def test_the_truth_is_painted_on_the_grid_and_moved_with_the_view_of_the_image(tmp_path):
    family = worker.Family(spec_of(tmp_path))
    line = read_lines(Path(family.inputs["dataset"]))[0]
    masks, labels = family.truth_of(line)
    assert masks.shape == (
        1,
        worker._rfdetr_seg_fake.FAKE_GRID,
        worker._rfdetr_seg_fake.FAKE_GRID,
    ) and labels.tolist() == [0]
    flipped, _ = family.truth_of(line, worker._det_augment.View(mirror=True))
    assert np.array_equal(flipped[0], masks[0][:, ::-1]) and not np.array_equal(flipped, masks)
    turned, _ = family.truth_of(line, worker._det_augment.View(turns=1))
    assert np.array_equal(turned[0], np.rot90(masks[0]))
    polygon = {**line, "objects": [{"kind": "polygon", "class": "c002", "points": [[0, 0], [1, 0], [1, 1]]}]}
    assert family.truth_of(polygon)[1].tolist() == [1]
    other = {**line, "objects": [{"kind": "mask", "class": "other", "png": "none"}, {"kind": "box"}]}
    assert family.truth_of(other)[0].shape[0] == 0


def test_the_box_around_a_mask_is_relative_to_the_grid():
    masks = np.zeros((1, 8, 8), bool)
    masks[0, 2:6, 1:5] = True
    assert np.allclose(worker.surround(masks), [[3 / 8, 4 / 8, 4 / 8, 4 / 8]])


def test_mask_map50_counts_a_duplicate_as_a_false_positive():
    truth_mask = np.zeros((1, 8, 8), bool)
    truth_mask[0, 2:6, 2:6] = True
    truth = {"a": (truth_mask, np.array([0]))}
    logits = np.where(np.concatenate([truth_mask, truth_mask]), 4.0, -4.0).astype(np.float32)
    found = {"a": (np.array([0, 0]), np.array([0.9, 0.8], np.float32), logits)}
    assert worker.mask_map50(truth, found, 2) == pytest.approx(1.0)
    assert worker.mask_map50(truth, {}, 2) == 0.0
    assert worker.mask_map50({}, found, 2) == 0.0
    far = np.where(np.roll(truth_mask, 3, axis=2), 4.0, -4.0).astype(np.float32)
    assert worker.mask_map50(truth, {"a": (np.array([0]), np.array([0.9], np.float32), far)}, 1) == 0.0


def test_predict_writes_the_instances_of_a_saved_version(tmp_path):
    first = spec_of(tmp_path / "a")
    worker.Family(first).fit(session()[0])
    spec = spec_of(tmp_path / "b")
    spec["inputs"]["weights"] = str(tmp_path / "a" / "out" / "weights" / "model.npz")
    result = worker.Family(spec).predict(session()[0])
    assert result["predicted"] == 2 and result["skipped"] == []
    assert len(list((tmp_path / "b" / "out" / "instances").glob("*.npz"))) == 2


def test_a_warm_start_begins_from_an_earlier_version_with_the_same_classes(finetune_checks):
    finetune_checks(worker, spec_of, session).warm_start_begins_from_the_earlier_version("masks")


def test_the_self_check_passes_on_the_stand_in():
    result = worker.Family({**FAKE, "params": FAST}).self_check(session()[0])
    assert result == {"ok": True, "checks": ["loss", "range", "determinism"]}


def test_the_row_examples_are_the_first_readable_training_images(tmp_path):
    family = worker.Family(spec_of(tmp_path))
    samples = family.samples(read_lines(Path(family.inputs["dataset"])))
    Path(samples[0][0]["path"]).unlink()
    empty = ({"w": WIDTH, "h": HEIGHT, "path": "none.png", "objects": []}, [])
    examples = family.row_examples([*samples, empty] * 5)
    assert len(examples) == worker.det_finetune.ROW_EXAMPLES and examples[0][1][1].tolist() in ([0], [1])


@pytest.mark.ml
def test_the_real_network_with_random_weights_keeps_the_contract():
    for name in ("torch", "transformers", "scipy"):
        pytest.importorskip(name)
    component = Components().get("rfdetr-seg")
    config = component.variant_config(component.variant("seg_nano"))
    config.pop("resolution")
    spec = {
        "test": {"random_weights": True},
        "seed": 0,
        "params": {"batch_size": 2},
        "component": {"detector": {"config": config, "size": 312}},
    }
    assert worker.Family(spec).self_check(session()[0])["ok"] is True


def test_export_writes_a_stand_in_and_skips_the_check_with_the_numpy_engine(tmp_path):
    worker.Family(spec_of(tmp_path / "a")).fit(session()[0])
    spec = {
        **FAKE,
        "out_dir": str(tmp_path / "x"),
        "inputs": {"weights": str(tmp_path / "a" / "out" / "weights" / "model.npz")},
    }
    result = worker.Family(spec).export(session()[0])
    assert (result["file"], result["layout"], result["check"]) == ("model.onnx", "queries", "skipped")
    assert result["grid"] == worker._rfdetr_seg_fake.FAKE_GRID and (tmp_path / "x" / "model.onnx").is_file()


@pytest.mark.ml
def test_the_real_network_exports_scores_boxes_and_masks_that_onnx_runtime_reproduces(tmp_path):
    for name in ("torch", "transformers", "scipy", "safetensors", "onnx", "onnxruntime"):
        pytest.importorskip(name)
    component = Components().get("rfdetr-seg")
    config = component.variant_config(component.variant("seg_nano"))
    config.pop("resolution")
    made = worker.Family(
        {
            "test": {"random_weights": True},
            "out_dir": str(tmp_path / "v"),
            "inputs": {"classes": ["a", "b"]},
            "component": {"detector": {"config": config, "size": 312}},
        }
    )
    made.engine.size = made.engine.check_size()
    made.engine.build(made.classes, pretrained=False)
    made.write_model()
    spec = {
        "out_dir": str(tmp_path / "x"),
        "inputs": {"weights": str(tmp_path / "v" / "weights" / "model.safetensors")},
        "component": {"detector": {"config": config, "size": 312}},
    }
    result = worker.Family(spec).export(session()[0])
    assert result["check"] == "passed", result
    assert (result["layout"], result["grid"]) == ("queries", result["size"] // 4)
    onnxruntime = pytest.importorskip("onnxruntime")
    runtime = onnxruntime.InferenceSession(
        str(tmp_path / "x" / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    assert [item.name for item in runtime.get_outputs()] == ["scores", "boxes", "masks"]
