import json
from dataclasses import replace

import pytest

from continuous_learning.core.errors import (
    ExportFolderInsideWorkspace,
    ExportFolderNotEmpty,
    ExportNotInstalled,
    MlPythonUnavailable,
    ModelNotPredictable,
)
from continuous_learning.ml import finetune as ft
from continuous_learning.ml import model_export as me
from continuous_learning.ml.models import write_card
from continuous_learning.ml.runner import Limits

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
    with pytest.raises(ModelNotPredictable):
        export(train_kit, tmp_path / "m", train_kit.devices, number=2)


def test_a_folder_filled_while_the_job_ran_is_never_overwritten(train_kit, tmp_path):
    trained(train_kit)
    target = tmp_path / "late"
    target.mkdir()
    job = export(train_kit, target, ProbeWith(train_kit.devices, {"onnx": "1"}))
    (target / "someone.txt").write_text("mine")
    done = train_kit.scheduler.wait(job.id, WAIT)
    assert done.state == "failed" and done.error_code == "export_folder_not_empty"
    assert sorted(item.name for item in target.iterdir()) == ["someone.txt"]
