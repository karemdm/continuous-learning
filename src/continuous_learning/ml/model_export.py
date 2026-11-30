"""Export a fine-tuned model version to ONNX, in a folder the person types (the ``ml_export_model`` job).

The folder follows the rules of the dataset export (``data/dataset_export.py``): new or empty, outside the
workspace, never overwritten; it is checked before queueing and again before anything is written. The job
runs on the ``cpu`` lane: the worker writes ``model.onnx`` in the run folder (and runs it once with ONNX
Runtime when the ML Python has it, comparing with PyTorch; otherwise the check is ``skipped`` with the
reason), then the server copies it and writes ``model.json`` next to it::

    <folder>/model.onnx     input "image" float32 (N, 3, size, size), output "logits" (N, classes)
    <folder>/model.json     classes (id and name, in the order of the outputs), preprocessing, the check
                            and the model card

The export needs the ``onnx`` package in the ML Python (extra ``onnx``); without it the request is refused
with ``export_not_installed`` before anything is queued.
"""

import shutil
from functools import partial
from pathlib import Path

from continuous_learning.core.errors import (
    ExportFolderNotEmpty,
    ExportNotInstalled,
    MlPythonUnavailable,
    ModelNotPredictable,
)
from continuous_learning.core.scheduler import Job, JobContext, Scheduler
from continuous_learning.core.storage import JsonObject, write_json
from continuous_learning.data.dataset_export import check_export_folder
from continuous_learning.data.images import Images
from continuous_learning.ml.components import Components
from continuous_learning.ml.devices import CPU, DeviceProbe
from continuous_learning.ml.families import Families, Family
from continuous_learning.ml.finetune import (
    FINETUNE,
    WEIGHTS_FILE,
    Choice,
    component_spec,
    version_card,
    worker_spec,
)
from continuous_learning.ml.models import version_dir
from continuous_learning.ml.runner import Limits, run_worker
from continuous_learning.ml.self_check import run_dir
from continuous_learning.projects.projects import require_type

EXPORT = "ml_export_model"
EXTRA = "onnx"
REQUIRED: tuple[str, ...] = ("onnx",)
OPTIONAL: tuple[str, ...] = ("onnxruntime",)  # only for the check
MODULES: tuple[str, ...] = REQUIRED + OPTIONAL  # what the device probe looks for
FORMAT_VERSION = 1


def model_description(
    card: JsonObject, names: dict[str, str], component: JsonObject, check: JsonObject
) -> JsonObject:
    """Write what a program needs to use the exported file.

    Args:
        card: the card of the version.
        names: class id to class name.
        component: the network (``component_spec``).
        check: the result of the worker (``check``, ``check_reason``, ``max_difference``, ``opset``).

    Returns:
        The content of ``model.json``.
    """
    return {
        "format_version": FORMAT_VERSION,
        "file": "model.onnx",
        "opset": check.get("opset"),
        "input": {
            "name": "image",
            "shape": ["N", 3, component["size"], component["size"]],
            "dtype": "float32",
        },
        "output": {"name": "logits", "shape": ["N", len(card["classes"])], "then": "softmax"},
        "classes": [{"id": class_id, "name": names.get(class_id, class_id)} for class_id in card["classes"]],
        "preprocessing": {
            "decode": "8-bit RGB after the EXIF orientation",
            "resize": "the whole image to size x size (squash), bicubic",
            "size": component["size"],
            "scale": "pixel / 255",
            "mean": component["mean"],
            "std": component["std"],
            "layout": "NCHW",
        },
        "check": {
            "status": check.get("check"),
            "reason": check.get("check_reason", ""),
            "max_difference": check.get("max_difference"),
        },
        "card": card,
    }


def run_model_export(
    images: Images,
    python: Path,
    project_id: str,
    family: Family,
    card: JsonObject,
    component: JsonObject,
    names: dict[str, str],
    folder: Path,
    typed: str,
    limits: Limits | None,
    context: JobContext,
) -> JsonObject:
    """Run the export (the function the scheduler calls).

    Args:
        images: the image store.
        python: the ML Python.
        project_id: the project.
        family: the family of the version.
        card: its card.
        component: the network (``component_spec``).
        names: class id to class name.
        folder: the target folder (checked).
        typed: the folder as typed, for the errors.
        limits: the watchdog times.
        context: the job context.

    Returns:
        ``{cancelled, model, folder, files, bytes, check, check_reason}``.

    Raises:
        ExportFolderNotEmpty: if something was written in the folder meanwhile.
    """
    number = int(card["number"])
    project_dir = images.projects.path_of(project_id)
    inputs: JsonObject = {
        "classes": list(card["classes"]),
        "weights": str(version_dir(project_dir, number) / WEIGHTS_FILE),
    }
    spec = worker_spec(
        context.job_id, family, str(card["variant"]), CPU, "export", dict(card["params"]), component, inputs
    )
    work = run_dir(images.projects.workspace.root, context.job_id)
    outcome = run_worker(python, spec, work, context, limits)
    if outcome.cancelled:
        shutil.rmtree(work, ignore_errors=True)
        return {"cancelled": True, "model": number}
    check = outcome.result
    if folder.exists() and any(folder.iterdir()):
        shutil.rmtree(work, ignore_errors=True)
        raise ExportFolderNotEmpty(typed)
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(work / "out" / "model.onnx", folder / "model.onnx")
    write_json(folder / "model.json", model_description(card, names, component, check))
    shutil.rmtree(work, ignore_errors=True)
    return {
        "cancelled": False,
        "model": number,
        "folder": str(folder),
        "files": ["model.onnx", "model.json"],
        "bytes": (folder / "model.onnx").stat().st_size,
        "check": check.get("check"),
        "check_reason": check.get("check_reason", ""),
    }


def submit_model_export(
    scheduler: Scheduler,
    images: Images,
    families: Families,
    components: Components,
    devices: DeviceProbe,
    project_id: str,
    annotation_type: str,
    number: int,
    folder: str,
    limits: Limits | None = None,
) -> Job:
    """Queue the ONNX export of a fine-tuned version on the ``cpu`` lane.

    Args:
        scheduler: the job queue.
        images: the image store.
        families: the family catalogue.
        components: the component catalogue.
        devices: the device probe.
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.
        folder: the target folder as typed (new or empty, outside the workspace).
        limits: the watchdog times.

    Returns:
        The queued ``ml_export_model`` job.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        ModelNotFound: if the version does not exist.
        ModelNotPredictable: if the version is of the memory family (no network of its own to export).
        ExportFolderInsideWorkspace: if the folder is in the workspace.
        ExportFolderNotEmpty: if the folder has something in it.
        ExportParentNotFound: if the folder above it does not exist.
        MlPythonUnavailable: if the ML Python does not answer.
        ExportNotInstalled: if the ML Python lacks ``onnx``.
    """
    project = images.projects.get(project_id)
    require_type(project, annotation_type)
    project_dir = images.projects.path_of(project_id)
    card = version_card(project_dir, annotation_type, number)
    if card.get("approach") != FINETUNE:
        raise ModelNotPredictable(number)
    target = check_export_folder(folder, scheduler.workspace.root)
    family = families.get(str(card["family"]))
    probe = devices.get()
    if not probe.ok:
        raise MlPythonUnavailable(probe.python, str(probe.error_params.get("reason", "")))
    missing = probe.missing(REQUIRED)
    if missing:
        raise ExportNotInstalled(EXTRA, missing, str(probe.python))
    component, variant = components.find(f"{card['component']['id']}:{card['component']['variant']}")
    assert variant is not None
    choice = Choice(family, {"id": card["variant"]}, component, variant, CPU, dict(card["params"]))
    names = {item.id: item.name for item in project.classes_of(annotation_type)}
    run = partial(
        run_model_export,
        images,
        devices.python,
        project_id,
        family,
        card,
        component_spec(choice, None),
        names,
        target,
        folder,
        limits,
    )
    params = {"type": annotation_type, "model": number, "folder": str(target)}
    return scheduler.submit(EXPORT, run, project_id, params, lane=CPU)
