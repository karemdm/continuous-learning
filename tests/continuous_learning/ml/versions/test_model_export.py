import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from continuous_learning.core.errors_data import ExportFolderInsideWorkspace, ExportFolderNotEmpty
from continuous_learning.core.errors_install import ExportNotInstalled
from continuous_learning.core.errors_ml import (
    AnomalyNotExportable,
    MlPythonUnavailable,
    ModelNotExportable,
    WeightsConsentRequired,
)
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.runner import Limits
from continuous_learning.ml.detection import finetune as ft
from continuous_learning.ml.embeddings.head_fit import fit
from continuous_learning.ml.embeddings.heads import head_arrays
from continuous_learning.ml.versions import model_export as me
from continuous_learning.ml.versions.models import HEAD_FILE, version_dir, write_card, write_head

WAIT = 60
FAST = Limits(heartbeat=20.0, cancel_grace=5.0, exit_grace=5.0, poll=0.02)


class ProbeWith:
    """A device probe whose answer lists the export modules (or failed)."""

    def __init__(self, devices, modules, ok=True):
        self.python = devices.python
        self.probe = replace(devices.get(), modules=modules, ok=ok)

    def get(self, refresh=False):
        return self.probe


def trained(kit):
    kit.populate(per_class=8, teach=6, references=0)
    job = ft.submit_train(
        kit.scheduler,
        kit.images,
        kit.labels,
        kit.families,
        kit.components,
        kit.devices,
        kit.pid,
        device="cpu",
        params={"epochs": 1},
        limits=FAST,
    )
    assert kit.scheduler.wait(job.id, WAIT).state == "done"


def export(kit, folder, devices, number=1):
    return me.submit_model_export(
        kit.scheduler,
        kit.images,
        kit.families,
        kit.components,
        devices,
        kit.pid,
        "classification",
        number,
        str(folder),
        limits=FAST,
    )


def test_a_fine_tuned_version_is_exported_with_its_description(train_kit, tmp_path):
    trained(train_kit)
    devices = ProbeWith(train_kit.devices, {"onnx": "1.17"})
    job = export(train_kit, tmp_path / "model", devices)
    assert (job.kind, job.lane) == (me.EXPORT, "cpu")
    done = train_kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert done.result["files"] == ["model.onnx", "model.json"] and done.result["check"] == "skipped"
    described = json.loads((tmp_path / "model" / "model.json").read_text(encoding="utf-8"))
    assert [item["name"] for item in described["classes"]] == ["Red", "Green", "Blue"]
    assert described["input"]["shape"] == ["N", 3, 56, 56] and described["card"]["number"] == 1
    assert described["check"]["status"] == "skipped"
    with pytest.raises(ExportFolderNotEmpty):
        export(train_kit, tmp_path / "model", devices)


def test_refusals_before_queueing(train_kit, tmp_path):
    trained(train_kit)
    with pytest.raises(ExportNotInstalled):
        export(train_kit, tmp_path / "new", ProbeWith(train_kit.devices, {}))
    with pytest.raises(MlPythonUnavailable):
        export(train_kit, tmp_path / "new", ProbeWith(train_kit.devices, {}, ok=False))
    with pytest.raises(ExportFolderInsideWorkspace):
        export(
            train_kit, train_kit.scheduler.workspace.root / "x", ProbeWith(train_kit.devices, {"onnx": "1"})
        )
    write_card(train_kit.images.projects.path_of(train_kit.pid), 2, {"type": "classification", "family": "x"})
    with pytest.raises(ModelNotExportable):  # a memory version learned before the head was kept
        export(train_kit, tmp_path / "m", train_kit.devices, number=2)
    project_dir = train_kit.images.projects.path_of(train_kit.pid)
    detector = {"type": "classification", "approach": "finetune", "variant": "mean"}
    write_card(project_dir, 3, {**detector, "family": "fake-detect", "artefact": {"files": ["w/a.npz"]}})
    with pytest.raises(ModelNotExportable):  # a detector whose family does not export
        export(train_kit, tmp_path / "m", train_kit.devices, number=3)
    write_card(project_dir, 4, {**detector, "family": "det-finetune-rfdetr", "variant": "nano"})
    with pytest.raises(ModelNotExportable):  # a detector without weights
        export(train_kit, tmp_path / "m", train_kit.devices, number=4)


def test_an_anomaly_version_says_the_type_has_no_export_instead_of_asking_to_learn_again(train_kit, tmp_path):
    """Issue #803: a bank has no head, so learning again never made it exportable."""
    train_kit.images.projects.add_type(train_kit.pid, "anomaly")
    project_dir = train_kit.images.projects.path_of(train_kit.pid)
    artefact = {"kind": "bank", "files": ["bank.npz"]}
    write_card(project_dir, 1, {"type": "anomaly", "family": "ano-anomalydino", "artefact": artefact})
    with pytest.raises(AnomalyNotExportable) as raised:
        me.submit_model_export(
            train_kit.scheduler,
            train_kit.images,
            train_kit.families,
            train_kit.components,
            train_kit.devices,
            train_kit.pid,
            "anomaly",
            1,
            str(tmp_path / "out"),
            limits=FAST,
        )
    assert raised.value.code == "anomaly_not_exportable"
    assert "ONNX" in raised.value.translate("en") and "learn again" not in raised.value.translate("en")


def test_a_detector_that_exports_is_queued_once_its_weights_are_cached(train_kit, tmp_path):
    project_dir = train_kit.images.projects.path_of(train_kit.pid)
    card = {"type": "classification", "approach": "finetune", "family": "det-finetune-rfdetr", "params": {}}
    write_card(project_dir, 1, {**card, "variant": "nano", "artefact": {"files": ["weights/model.json"]}})
    devices = ProbeWith(train_kit.devices, {"onnx": "1.17"})
    with pytest.raises(WeightsConsentRequired):  # the architecture comes with the component
        me.submit_model_export(
            train_kit.scheduler,
            train_kit.images,
            train_kit.families,
            Components(),
            devices,
            train_kit.pid,
            "classification",
            1,
            str(tmp_path / "d"),
        )


def detector_card():
    return {
        "number": 2,
        "classes": ["c1", "c2"],
        "family": "det-finetune-rfdetr",
        "variant": "nano",
        "params": {"score_threshold": 0.4, "nms_iou": 0.6},
        "levels": {"likely_from": 0.8},
        "artefact": {"files": ["weights/model.safetensors", "weights/model.json"]},
    }


def test_the_choice_of_a_detector_comes_back_from_its_card():
    choice = me.detector_choice(Families(), Components(), detector_card())
    assert (choice.family.id, choice.variant["id"], choice.device) == ("det-finetune-rfdetr", "nano", "cpu")
    assert [(component.id, variant.id) for component, variant in choice.parts] == [("rfdetr", "nano")]
    with pytest.raises(ModelNotExportable):  # a family that finds by example
        me.detector_choice(Families(), Components(), {**detector_card(), "family": "det-matching-ntt"})


class Context:
    """The job context the export reads: its id."""

    job_id = "j1"


seen_exports: list[dict] = []


def finish_spy(python, spec, root, context, limits, folder, typed, number, describe):
    """Stand in for ``finish_export``: keep the spec and describe what a worker would answer."""
    seen_exports.append({"spec": spec, "number": number})
    return describe({"size": 320, "opset": 17, "check": "skipped", "check_reason": "why"})


def test_the_detector_export_runs_the_worker_and_describes_scores_and_boxes(train_kit, tmp_path, monkeypatch):
    component = {"detector": {"size": 384, "mean": [0.5] * 3, "std": [0.2] * 3, "interpolation": "bilinear"}}
    monkeypatch.setattr(me, "component_specs", lambda *_: component)
    monkeypatch.setattr(me, "finish_export", finish_spy)
    seen_exports.clear()
    card = detector_card()
    choice = me.detector_choice(Families(), Components(), card)
    described = me.run_detector_export(
        train_kit.images,
        Path("py"),
        train_kit.pid,
        choice,
        card,
        {"c1": "Cat"},
        tmp_path,
        "x",
        None,
        Context(),
    )
    seen = seen_exports[0]
    assert seen["spec"]["op"] == "export" and seen["number"] == 2
    assert seen["spec"]["inputs"]["weights"].endswith("model.safetensors")
    assert described["input"]["shape"] == ["N", 3, 320, 320]
    assert [item["name"] for item in described["outputs"]] == ["scores", "boxes"]
    assert described["outputs"][0]["shape"] == ["N", "queries", 2]
    assert [item["name"] for item in described["classes"]] == ["Cat", "c2"]
    assert described["postprocessing"]["score_threshold"] == 0.4
    assert described["postprocessing"]["likely_from"] == 0.8


def test_a_folder_filled_while_the_job_ran_is_never_overwritten(train_kit, tmp_path):
    trained(train_kit)
    target = tmp_path / "late"
    target.mkdir()
    job = export(train_kit, target, ProbeWith(train_kit.devices, {"onnx": "1"}))
    (target / "someone.txt").write_text("mine")
    done = train_kit.scheduler.wait(job.id, WAIT)
    assert done.state == "failed" and done.error_code == "export_folder_not_empty"
    assert sorted(item.name for item in target.iterdir()) == ["someone.txt"]


def memory_version(kit, number=1):
    """Write a memory version of the fake backbone: its card and the head the learning keeps."""
    project_dir = kit.images.projects.path_of(kit.pid)
    rng = np.random.default_rng(0)
    vectors = rng.normal(size=(12, 48)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    model = fit(vectors, [kit.class_ids[index % 3] for index in range(12)], "knn")
    write_head(project_dir, number, head_arrays(model))
    size = kit.components.get("fakenet").size_of(None)
    extractor = {"component": "fakenet", "variant": "tiny", "size": size, "views": 1}
    card = {"type": "classification", "family": "fake-memory", "approach": "memory", "extractor": extractor}
    write_card(project_dir, number, {**card, "head": model.describe()})
    return model


def test_a_memory_version_is_exported_with_its_head_and_levels(train_kit, tmp_path):
    model = memory_version(train_kit)
    assert (version_dir(train_kit.images.projects.path_of(train_kit.pid), 1) / HEAD_FILE).is_file()
    job = export(train_kit, tmp_path / "memory", ProbeWith(train_kit.devices, {"onnx": "1.17"}))
    done = train_kit.scheduler.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert done.result["files"] == ["model.onnx", "model.json"]
    described = json.loads((tmp_path / "memory" / "model.json").read_text(encoding="utf-8"))
    assert [item["name"] for item in described["classes"]] == ["Red", "Green", "Blue"]
    assert [item["name"] for item in described["outputs"]] == ["scores", "distance"]
    assert described["head"] == "knn" and described["preprocessing"]["views"] == 1
    assert described["levels"]["margin_threshold"] == model.describe()["margin_threshold"]
    assert described["card"]["approach"] == "memory" and described["check"]["status"] == "skipped"


def region_card(number=1, **changes):
    """The card of a version of ``sem-memory-dense``: its dense head is the artefact."""
    card = {
        "number": number,
        "type": "segmentation",
        "family": "sem-memory-dense",
        "approach": "memory",
        "variant": "vitb14",
        "classes": ["c1", "c2"],
        "params": {"resolution": 448, "head": "logistic"},
        "artefact": {"kind": "head", "files": ["weights/head.npz"]},
    }
    return {**card, **changes}


def export_regions(kit, folder, devices, number=1):
    return me.submit_model_export(
        kit.scheduler,
        kit.images,
        kit.families,
        Components(),
        devices,
        kit.pid,
        "segmentation",
        number,
        str(folder),
        limits=FAST,
    )


queued_regions: list[dict] = []


def region_spy(scheduler, images, devices, project_id, choice, card, names, target, typed, limits, params):
    """Stand in for ``submit_region_export``: keep what the export of regions was given."""
    queued_regions.append({"choice": choice, "card": card, "params": params})
    return "queued"


def test_the_choice_of_a_version_of_regions_comes_back_from_its_card():
    card = region_card()
    choice = me.region_choice(Families(), Components(), card)
    assert (choice.family.id, choice.variant["id"], choice.device) == ("sem-memory-dense", "vitb14", "cpu")
    assert [(component.id, variant.id) for component, variant in choice.parts] == [("dinov2", "vitb14")]
    assert choice.params == card["params"] and choice.params is not card["params"]


@pytest.mark.parametrize(
    "changes",
    [
        {"family": "sem-matching-patchknn", "variant": "vits14", "artefact": {}},
        {"family": "sem-finetune-unet", "approach": "finetune", "artefact": {"files": ["weights/model.pt"]}},
        {"artefact": {"kind": "head", "files": []}},
        {"family": "sem-matching-retired", "approach": "matching", "artefact": {}},
    ],
    ids=["matching", "fine-tuned", "without-head", "family-gone"],
)
def test_a_version_of_regions_without_a_dense_head_is_not_exportable(changes):
    with pytest.raises(ModelNotExportable):
        me.region_choice(Families(), Components(), region_card(**changes))


def test_a_version_of_regions_is_never_read_as_a_memory_version(train_kit, tmp_path, monkeypatch):
    train_kit.images.projects.add_type(train_kit.pid, "segmentation")
    project_dir = train_kit.images.projects.path_of(train_kit.pid)
    write_card(project_dir, 1, region_card())
    (version_dir(project_dir, 1) / HEAD_FILE).write_bytes(b"not the head of a memory version")
    devices = ProbeWith(train_kit.devices, {"onnx": "1.17"})
    with pytest.raises(WeightsConsentRequired):  # the backbone of the regions, not the memory head
        export_regions(train_kit, tmp_path / "r", devices)
    monkeypatch.setattr(me, "submit_region_export", region_spy)
    queued_regions.clear()
    assert export_regions(train_kit, tmp_path / "r", devices) == "queued"
    queued = queued_regions[0]
    assert queued["choice"].family.id == "sem-memory-dense" and queued["card"]["number"] == 1
    assert queued["params"] == {"type": "segmentation", "model": 1, "folder": str(tmp_path / "r")}
    write_card(project_dir, 2, region_card(2, family="sem-matching-patchknn", variant="vits14", artefact={}))
    with pytest.raises(ModelNotExportable):
        export_regions(train_kit, tmp_path / "r", devices, number=2)


def test_the_region_export_runs_the_worker_and_describes_the_planes(train_kit, tmp_path, monkeypatch):
    dino = {
        "size": 448,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "interpolation": "bicubic",
    }
    monkeypatch.setattr(me, "component_specs", lambda *_: {"dino": dino})
    monkeypatch.setattr(me, "finish_export", finish_spy)
    seen_exports.clear()
    card = region_card(3)
    choice = me.region_choice(Families(), Components(), card)
    described = me.run_region_export(
        train_kit.images,
        Path("py"),
        train_kit.pid,
        choice,
        card,
        {"c1": "Rust"},
        tmp_path,
        "x",
        None,
        Context(),
    )
    seen = seen_exports[0]
    assert seen["spec"]["op"] == "export" and seen["number"] == 3
    assert seen["spec"]["inputs"]["weights"].endswith("head.npz")
    assert seen["spec"]["inputs"]["classes"] == ["c1", "c2"]
    assert described["input"]["shape"] == ["N", 3, 320, 320]
    assert described["output"]["name"] == "probs" and described["output"]["shape"][:2] == ["N", 2]
    assert [item["name"] for item in described["classes"]] == ["Rust", "c2"]
    assert "bicubic" in described["preprocessing"]["resize"]
    assert described["check"] == {"status": "skipped", "reason": "why", "max_difference": None}
