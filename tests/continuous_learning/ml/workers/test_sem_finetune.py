"""The worker of ``sem-finetune-unet`` and ``sem-finetune-segformer`` with the NumPy engine and the real U-Net
(marked ``ml``): random weights on a few small images, and the pretrained encoder when its weights file is in
the cache."""

import importlib.util
import io
import json
import os
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.segmentation.mask_predictions import read_regions
from continuous_learning.ml.workers._protocol import Session

WORKERS = Path(RUN_SCRIPT).parent
FAKE = {"test": {"fake": True}}
FAST = {"epochs": 3, "batch_size": 2, "patience": 0, "resolution": 32}
CLASSES = ["c001", "c002"]


def load_worker():
    """Import the worker the way run.py does: its neighbours are on the path."""
    sys.path.insert(0, str(WORKERS))
    try:
        spec = importlib.util.spec_from_file_location("sem_finetune_under_test", WORKERS / "sem_finetune.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(WORKERS))
    return module


worker = load_worker()


def picture(path: Path, shade: int) -> dict:
    """A picture whose left half is ``shade`` and right half is grey, as ``{id, path}``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.full((24, 32, 3), 100, dtype=np.uint8)
    pixels[:, :16] = shade
    Image.fromarray(pixels).save(path)
    return {"id": path.stem.rjust(16, "0"), "path": str(path)}


def view(path: Path, items: list[dict]) -> Path:
    """A dataset view where the bright left half is a polygon of c001 and the right half one of c002."""
    left = {"kind": "polygon", "class": "c001", "points": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]], "holes": []}
    right = {"kind": "polygon", "class": "c002", "points": [[0.5, 0], [1, 0], [1, 1], [0.5, 1]], "holes": []}
    lines = [
        {
            "image_id": item["id"],
            "path": item["path"],
            "w": 32,
            "h": 24,
            "objects": [left, right],
            "absent": [],
        }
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


def test_sem_finetune_passes_the_segmentation_contract(mask_contract, tmp_path, monkeypatch):
    mask_contract.check_family("sem-finetune-unet", tmp_path, monkeypatch, extra=FAKE, params=FAST)


def test_the_manifest_declares_a_finetune_segmenter_on_two_timm_components():
    family = Families().get("sem-finetune-unet")
    assert (family.functionality, family.approach, family.artefact) == ("segmentation", "finetune", "weights")
    assert family.produces == ("region_probs",) and family.extra == "segtrain"
    assert family.components == ("resnet", "efficientnet")
    for variant in family.variants:
        for pair in variant["component_variants"]:
            name, part = pair.split(":")
            assert Components().get(name).variant(part).weights is not None


def test_the_segformer_sibling_passes_the_contract(mask_contract, tmp_path, monkeypatch):
    mask_contract.check_family("sem-finetune-segformer", tmp_path, monkeypatch, extra=FAKE, params=FAST)


def test_the_segformer_manifest_names_its_component_its_extra_and_its_licence():
    family = Families().get("sem-finetune-segformer")
    assert (family.approach, family.artefact, family.extra) == ("finetune", "weights", "segformer")
    assert family.components == ("segformer",) and family.licence["research_only"] is True
    component = Components().get("segformer")
    for variant in family.variants:
        part = component.variant(variant["component_variants"][0].split(":")[1])
        assert part.weights is not None and set(component.variant_config(part)) >= {"hidden_sizes", "depths"}


def test_fit_reports_every_epoch_keeps_the_best_and_writes_the_regions(tmp_path):
    spec = spec_of(tmp_path)
    live, out = session()
    result = worker.Family(spec).fit(live)
    assert result["trained"] is True and result["epochs_run"] == 3
    epochs = [json.loads(line) for line in out.getvalue().splitlines() if '"epoch"' in line]
    assert [item["epoch"] for item in epochs] == [1, 2, 3]
    assert all({"val_miou", "val_dice", "loss"} <= set(item["metrics"]) for item in epochs)
    assert result["validation"]["miou"] > 0.9 and result["validation"]["n"] == 2
    target = spec["inputs"]["predict"][0]["id"]
    region = read_regions(tmp_path / "out" / "regions" / f"{target}.npz", CLASSES)
    assert region.probs.shape == (2, 32, 32)
    assert region.probs[0][:, :8].mean() > 0.5 > region.probs[0][:, 24:].mean()
    description = json.loads((tmp_path / "out" / "weights" / "model.json").read_text(encoding="utf-8"))
    assert description["classes"] == CLASSES and description["file"] == "model.npz"


def test_the_tile_mode_keeps_the_scale_of_the_image(tmp_path):
    spec = spec_of(tmp_path, tile_size=32)
    result = worker.Family(spec).fit(session()[0])
    assert result["trained"] is True
    target = spec["inputs"]["predict"][0]["id"]
    region = read_regions(tmp_path / "out" / "regions" / f"{target}.npz", CLASSES)
    assert region.probs.shape == (2, 24, 32)


def test_without_validation_masks_the_last_epoch_is_kept(tmp_path):
    spec = spec_of(tmp_path)
    del spec["inputs"]["validation_dataset"]
    result = worker.Family(spec).fit(session()[0])
    assert result["trained"] is True and result["best_epoch"] == 3


def test_patience_stops_when_the_validation_does_not_improve(tmp_path):
    spec = spec_of(tmp_path, epochs=10, patience=1)
    result = worker.Family(spec).fit(session()[0])
    assert result["epochs_run"] < 10


class OutOfMemoryError(RuntimeError):
    """Stands for ``torch.OutOfMemoryError``, what a CUDA step that does not fit raises."""


class OneImageAtATime:
    """A train step that runs out of memory above one image, as on a device with little memory."""

    def __init__(self, step) -> None:
        self.step = step
        self.sizes: list[int] = []

    def __call__(self, pixels: np.ndarray, masks: np.ndarray) -> float:
        self.sizes.append(len(pixels))
        if len(pixels) > 1:
            raise OutOfMemoryError("CUDA out of memory. Tried to allocate 64.00 MiB")
        return self.step(pixels, masks)


def test_a_batch_that_does_not_fit_the_memory_is_halved_and_the_training_goes_on(tmp_path):
    family = worker.Family(spec_of(tmp_path))
    family.engine.train_step = OneImageAtATime(family.engine.train_step)
    live, out = session()
    result = family.fit(live)
    assert result["trained"] is True and result["epochs_run"] == 3
    assert family.engine.train_step.sizes[:3] == [2, 1, 1] and set(family.engine.train_step.sizes[3:]) == {1}
    lines = [json.loads(line) for line in out.getvalue().splitlines()]
    warnings = [line for line in lines if line.get("code") == "batch_reduced"]
    assert len(warnings) == 1 and warnings[0]["params"] == {"batch_size": 1, "asked": 2}
    progress = [line for line in lines if line.get("phase") == "train"]
    assert progress[-1]["done"] == progress[-1]["total"] == 6  # 3 epochs of 2 batches of the asked size


def test_an_unreadable_training_image_is_warned_and_skipped(tmp_path):
    spec = spec_of(tmp_path)
    path = Path(spec["inputs"]["dataset"])
    lines = [json.loads(text) for text in path.read_text(encoding="utf-8").splitlines()]
    lines[0]["path"] = str(tmp_path / "gone.png")
    path.write_text("\n".join(json.dumps(line) for line in lines), encoding="utf-8")
    live, out = session()
    assert worker.Family(spec).fit(live)["trained"] is True
    assert '"bad_image"' in out.getvalue()


def test_the_scores_are_the_pixels_in_both_over_the_pixels_in_either():
    truth = np.array([[1, 1], [2, 0]])
    found = np.array([[1, 0], [2, 2]])
    inter, in_truth, in_found = worker.overlap_scores(truth, found, 3)
    assert inter.tolist() == [0, 1, 1] and in_truth.tolist() == [1, 2, 1] and in_found.tolist() == [1, 1, 2]
    miou, dice = worker.miou_dice(inter, in_truth, in_found)
    assert miou == pytest.approx((0.5 + 0.5) / 2) and dice == pytest.approx((2 / 3 + 2 / 3) / 2)
    zero = np.zeros(3, np.int64)
    assert worker.miou_dice(zero, zero, zero) == (0.0, 0.0)


def test_a_training_runs_more_epochs_than_asked_to_make_the_minimum_of_steps():
    assert worker.planned_epochs(5, 8, 2, 60) == (15, 15)
    assert worker.planned_epochs(50, 8, 2, 60) == (50, 15)


def test_a_warm_start_begins_from_an_earlier_version_with_the_same_classes(tmp_path):
    worker.Family(spec_of(tmp_path / "one")).fit(session()[0])
    second = spec_of(tmp_path / "two")
    second["inputs"]["start_weights"] = str(tmp_path / "one" / "out" / "weights" / "model.npz")
    live, out = session()
    assert worker.Family(second).fit(live)["trained"] is True
    assert "warm_start_skipped" not in out.getvalue()
    second["inputs"]["classes"] = ["c001"]
    live, out = session()
    worker.Family(second).fit(live)
    assert "warm_start_skipped" in out.getvalue()
    second["inputs"]["start_weights"] = str(tmp_path / "nowhere" / "model.npz")
    live, out = session()
    worker.Family(second).fit(live)
    assert "unreadable" in out.getvalue()


def test_predict_and_export_use_the_version_the_fit_wrote(tmp_path):
    spec = spec_of(tmp_path)
    worker.Family(spec).fit(session()[0])
    again = {**spec, "out_dir": str(tmp_path / "again")}
    again["inputs"] = {**spec["inputs"], "weights": str(tmp_path / "out" / "weights" / "model.npz")}
    result = worker.Family(again).predict(session()[0])
    assert result["predicted"] == 2 and result["skipped"] == []
    exported = worker.Family(again).export(session()[0])
    assert exported["check"] == "skipped" and (tmp_path / "again" / "model.onnx").is_file()
    assert exported["size"] == 32 and exported["tiles"] is None


def test_the_export_of_a_version_that_reads_tiles_says_how_its_windows_slide(tmp_path):
    spec = spec_of(tmp_path, tile_size=32)
    worker.Family(spec).fit(session()[0])
    again = {**spec, "out_dir": str(tmp_path / "again")}
    again["inputs"] = {**spec["inputs"], "weights": str(tmp_path / "out" / "weights" / "model.json")}
    exported = worker.Family(again).export(session()[0])
    assert exported["size"] == 32
    assert exported["tiles"] == {"step": 32 - 32 // worker.OVERLAP, "max_side": worker.MAX_SIDE}


def real_spec(folder: Path, weights: str | None = None, **params) -> dict:
    """A spec for the real network, with random weights or the weights file of the encoder."""
    spec = spec_of(folder, **params)
    spec["test"] = {"min_steps": 1} if weights else {"random_weights": True, "min_steps": 1}
    spec["component"] = {"dino": {"model": "resnet18.a1_in1k", "weights": weights}}
    return spec


@pytest.mark.ml
def test_the_real_network_with_random_weights_keeps_the_contract():
    pytest.importorskip("torch")
    pytest.importorskip("segmentation_models_pytorch")
    family = worker.Family({"test": {"random_weights": True}, "params": {}})
    assert family.self_check(session()[0]) == {"ok": True, "checks": ["loss", "range", "determinism"]}


@pytest.mark.ml
def test_the_real_unet_fits_exports_and_predicts_with_random_weights(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("segmentation_models_pytorch")
    spec = real_spec(tmp_path, epochs=2)
    result = worker.Family(spec).fit(session()[0])
    assert result["trained"] is True and result["epochs_run"] == 2
    assert (tmp_path / "out" / "weights" / "model.safetensors").is_file()
    again = {**spec, "out_dir": str(tmp_path / "again")}
    again["inputs"] = {**spec["inputs"], "weights": str(tmp_path / "out" / "weights" / "model.safetensors")}
    assert worker.Family(again).predict(session()[0])["predicted"] == 2
    pytest.importorskip("onnx")
    exported = worker.Family(again).export(session()[0])
    assert exported["check"] in {"passed", "skipped"}


@pytest.mark.ml
def test_the_onnx_file_of_a_random_unet_answers_as_torch(tmp_path):
    """Issue #1106: the file the app now exports gives the probabilities of the network, background first."""
    pytest.importorskip("torch")
    pytest.importorskip("segmentation_models_pytorch")
    pytest.importorskip("onnx")
    onnxruntime = pytest.importorskip("onnxruntime")
    spec = real_spec(tmp_path, resolution=64)
    made = worker.Family(spec)
    made.engine.build(CLASSES, pretrained=False)  # random weights, no download
    made.write_model()
    again = {**spec, "out_dir": str(tmp_path / "again")}
    again["inputs"] = {**spec["inputs"], "weights": str(tmp_path / "out" / "weights" / "model.json")}
    exporter = worker.Family(again)
    exported = exporter.export(session()[0])
    assert exported["check"] == "passed" and exported["max_difference"] <= worker.ONNX_TOLERANCE
    assert (exported["size"], exported["tiles"], exported["opset"]) == (64, None, 17)
    runtime = onnxruntime.InferenceSession(
        str(tmp_path / "again" / "model.onnx"), providers=["CPUExecutionProvider"]
    )
    assert [item.name for item in runtime.get_inputs()] == ["image"]
    assert [item.name for item in runtime.get_outputs()] == ["probs"]
    pixels = np.random.default_rng(7).standard_normal((1, 3, 64, 64)).astype(np.float32)  # another batch size
    probs = runtime.run(["probs"], {"image": pixels})[0]
    assert probs.shape == (1, len(CLASSES) + 1, 64, 64)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)
    assert np.max(np.abs(probs - exporter.engine.predict(pixels))) <= worker.ONNX_TOLERANCE


@pytest.mark.ml
def test_the_pretrained_resnet_learns_two_halves_on_a_few_epochs(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("segmentation_models_pytorch")
    weights = os.environ.get("CL_TEST_RESNET18")
    if not weights or not Path(weights).is_file():
        pytest.skip("the resnet18 weights file is not in the cache")
    spec = real_spec(tmp_path, weights, epochs=12, learning_rate=0.003)
    result = worker.Family(spec).fit(session()[0])
    assert result["validation"]["miou"] > 0.8


def stop_after_first_epoch(live, epoch, epochs, metrics):
    """Report the epoch, then ask the training to stop (as the app does when it closes)."""
    Session.epoch(live, epoch, epochs, metrics)
    live.request_cancel()


@pytest.mark.ml
def test_a_fine_tuning_stopped_after_its_first_epoch_resumes_at_the_second_and_ends_as_in_one_go(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("segmentation_models_pytorch")
    one_go = worker.Family(real_spec(tmp_path / "one", epochs=3)).fit(session()[0])
    spec = real_spec(tmp_path / "two", epochs=3)
    stopped, _ = session()
    stopped.epoch = partial(stop_after_first_epoch, stopped)
    assert worker.Family(spec).fit(stopped)["trained"] is False
    assert (tmp_path / "two" / "out" / "checkpoint" / "last.pt").is_file()  # the run folder keeps it
    live, out = session()
    result = worker.Family(spec).fit(live)  # the job made again
    epochs = [json.loads(line) for line in out.getvalue().splitlines() if '"epoch"' in line]
    assert [item["epoch"] for item in epochs] == [2, 3] and "resumed after epoch 1" in out.getvalue()
    assert result["trained"] is True and result["epochs_run"] == one_go["epochs_run"] == 3
    assert [row["epoch"] for row in result["history"]] == [1, 2, 3]
    assert [row["loss"] for row in result["history"]] == pytest.approx(
        [row["loss"] for row in one_go["history"]]
    )
    assert not (tmp_path / "two" / "out" / "checkpoint").exists()  # removed once the weights are written
