"""Export a model version to ONNX, in a folder the person types (the ``ml_export_model`` job).

The folder follows the rules of the dataset export (``data/export/dataset_export.py``): new or empty,
outside the workspace, never overwritten; it is checked before queueing and again before anything is
written. The job runs on the ``cpu`` lane: the worker writes ``model.onnx`` in the run folder (and runs it
once with ONNX Runtime when the ML Python has it, comparing with PyTorch; otherwise the check is ``skipped``
with the reason), then the server copies it and writes ``model.json`` next to it, with the SHA-256 of the file
and the version of the app. A file whose answers differ from the model (check ``failed``) is never delivered:
the job fails with ``export_check_failed`` and nothing is written in the folder::

    <folder>/model.onnx     input "image" float32 (N, 3, size, size), output "logits" (N, classes)
    <folder>/model.json     classes (id and name, in the order of the outputs), preprocessing, the check
                            and the model card

A **memory** version (``cls-memory-*``) has no network of its own: the export fuses the backbone of its
embeddings (the same component, variant, size and rotation averaging) with the head the learning kept
(``models/m<N>/head.npz``), so the file answers like the app without the project::

    <folder>/model.onnx     input "image" float32 (N, 3, size, size); outputs "scores" (N, classes), the
                            scores of the head, and "distance" (N,), the mean cosine distance to the 3 nearest
                            examples (the "Don't know" of the app)
    <folder>/model.json     as above, with the head and the thresholds of the levels

A **detector** (``det-finetune-*``) gives every query of the network, before the threshold::

    <folder>/model.onnx     input "image" float32 (N, 3, size, size); outputs "scores" (N, queries, classes),
                            one probability per class, and "boxes" (N, queries, 4), relative (cx, cy, w, h)
    <folder>/model.json     classes, preprocessing, the score threshold, the IoU of the suppression and the
                            score from which a box is likely, the check and the model card

A version of **regions** with a dense head (``sem-memory-dense``) fuses the DINOv2 backbone of its variant
with the head the learning kept (``models/m<N>/weights/head.npz``: the standardisation, the layers and the
threshold of each class), so the file gives the probabilities the app stretches to the image::

    <folder>/model.onnx     input "image" float32 (N, 3, size, size); output "probs" (N, classes, h, w), the
                            probability of each class on the patch grid (background left out), each
                            threshold moved to 0.5
    <folder>/model.json     classes, preprocessing, the head, how the app stretches and thresholds the planes,
                            the check and the model card

A **fine-tuned** version of regions (``sem-finetune-*``) runs the ``export`` of its worker on the weights
of the version (``models/m<N>/weights/``): the network as it predicts, with the softmax::

    <folder>/model.onnx     input "image" float32 (N, 3, size, size); output "probs" (N, classes + 1, size,
                            size), plane 0 the background, on the pixels of the input
    <folder>/model.json     classes, preprocessing, the windows of the tile mode, how the app stretches and
                            thresholds the planes of the classes, the check and the model card

A **fine-tuned** version of separate objects (``ins-finetune-*``) runs the ``export`` of its worker the same
way; what its file gives is in ``instance_export.py``.

A version of polygons and masks is never read as a memory version of classes: only a family of regions with a
dense head or with a fine-tuned network whose worker exports, or a fine-tuned family of separate objects whose
worker exports, does; any other version of polygons and masks (a family that finds by example, a matching
family with no head) is refused with ``family_not_exportable``.

A memory version learned before the head was kept, and a detector that cannot be exported (a family that
finds by example), are refused with ``model_not_exportable``. What ``model.json`` says is written by
``export_description.py``.

The export needs the ``onnx`` package in the ML Python (extra ``onnx``); without it the request is refused
with ``export_not_installed`` before anything is queued.
"""

import shutil
from collections.abc import Callable
from functools import partial
from pathlib import Path

from continuous_learning.core.errors_data import ExportFolderNotEmpty
from continuous_learning.core.errors_install import ExportNotInstalled
from continuous_learning.core.errors_ml import (
    AnomalyNotExportable,
    ComponentNotFound,
    ExportCheckFailed,
    FamilyNotExportable,
    FamilyNotFound,
    MlPythonUnavailable,
    ModelFilesMissing,
    ModelNotExportable,
    MultiLabelNotExportable,
)
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject, write_json
from continuous_learning.data.export.files import check_export_folder
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.constants import SHAPE_TYPES
from continuous_learning.ml.catalog.components import Components, variant_parts
from continuous_learning.ml.catalog.families import Families, Family
from continuous_learning.ml.catalog.weights import require_consent, weights_path
from continuous_learning.ml.core.finetune_choice import (
    FINETUNE,
    WEIGHTS_FILE,
    Choice,
    component_spec,
    worker_spec,
)
from continuous_learning.ml.core.operation import operation_spec
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.core.runner import Limits, run_worker
from continuous_learning.ml.detection.choice import (
    DETECTOR_ROLE,
    DINO_ROLE,
    DetectChoice,
    component_specs,
    is_detector,
    require_consent_to_run,
)
from continuous_learning.ml.embeddings.embed import Extractor, build_spec, choose_extractor
from continuous_learning.ml.envs.devices import CPU, DeviceProbe
from continuous_learning.ml.segmentation.state import is_segmenter, output_of
from continuous_learning.ml.versions.export_description import (
    detector_description,
    finetuned_region_description,
    memory_description,
    model_description,
    region_description,
    stamped,
)
from continuous_learning.ml.versions.instance_export import (
    instance_choice,
    instance_describer,
    is_instance_card,
)
from continuous_learning.ml.versions.models import HEAD_FILE, require_model_files, version_card, version_dir
from continuous_learning.projects.project_models import ANOMALY, require_type

EXPORT = "ml_export_model"
RESUME_EXPORT = "versions.export_model"  # how ``submit_model_export`` is named in the ``Resume`` of its job
EXTRA = "onnx"
REQUIRED: tuple[str, ...] = ("onnx",)
OPTIONAL: tuple[str, ...] = ("onnxruntime",)  # only for the check
MODULES: tuple[str, ...] = REQUIRED + OPTIONAL  # what the device probe looks for
MEMORY = "memory"  # the approach of a family that fits a head on a frozen network
REGION_OUTPUT = "region_probs"  # a version of regions: the probability of each class on a grid
HEAD_ARTEFACT = "head"  # what a version of a dense head keeps: ``weights/head.npz``
WEIGHTS_ARTEFACT = "weights"  # what a fine-tuned version keeps: its network in ``weights/``
REGION_ARTEFACTS = {MEMORY: HEAD_ARTEFACT, FINETUNE: WEIGHTS_ARTEFACT}  # approaches of regions that export
WORKER = "worker"  # where the export of a family of regions runs


def finish_export(
    python: Path,
    spec: JsonObject,
    root: Path,
    context: JobContext,
    limits: Limits | None,
    folder: Path,
    typed: str,
    number: int,
    describe: Callable[[JsonObject], JsonObject],
) -> JsonObject:
    """Run an export worker, then copy ``model.onnx`` into the folder and write ``model.json`` next to it.

    Args:
        python: the ML Python.
        spec: the worker spec (``op`` ``export``).
        root: the workspace.
        context: the job context.
        limits: the watchdog times.
        folder: the target folder (checked).
        typed: the folder as typed, for the errors.
        number: the version.
        describe: the result of the worker -> the content of ``model.json``.

    Returns:
        ``{cancelled, model, folder, files, bytes, sha256, check, check_reason}``.

    Raises:
        ExportCheckFailed: if the exported file does not give the answers of the model.
        ExportFolderNotEmpty: if something was written in the folder meanwhile.
    """
    work = run_dir(root, context.job_id)
    outcome = run_worker(python, spec, work, context, limits)
    if outcome.cancelled:
        shutil.rmtree(work, ignore_errors=True)
        return {"cancelled": True, "model": number}
    check = outcome.result
    if check.get("check") == "failed":
        shutil.rmtree(work, ignore_errors=True)
        raise ExportCheckFailed(number, check.get("max_difference"))
    if folder.exists() and any(folder.iterdir()):
        shutil.rmtree(work, ignore_errors=True)
        raise ExportFolderNotEmpty(typed)
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(work / "out" / "model.onnx", folder / "model.onnx")
    description = stamped(describe(check), folder / "model.onnx")
    write_json(folder / "model.json", description)
    shutil.rmtree(work, ignore_errors=True)
    return {
        "cancelled": False,
        "model": number,
        "folder": str(folder),
        "files": ["model.onnx", "model.json"],
        "bytes": description["bytes"],
        "sha256": description["sha256"],
        "check": check.get("check"),
        "check_reason": check.get("check_reason", ""),
    }


def run_memory_export(
    images: Images,
    python: Path,
    project_id: str,
    card: JsonObject,
    extractor: Extractor,
    names: dict[str, str],
    folder: Path,
    typed: str,
    limits: Limits | None,
    context: JobContext,
) -> JsonObject:
    """Run the export of a memory version (the function the scheduler calls).

    Args:
        images: the image store.
        python: the ML Python.
        project_id: the project.
        card: its card.
        extractor: the backbone of its embeddings.
        names: class id to class name.
        folder: the target folder (checked).
        typed: the folder as typed, for the errors.
        limits: the watchdog times.
        context: the job context.

    Returns:
        ``{cancelled, model, folder, files, bytes, check, check_reason}``.
    """
    number = int(card["number"])
    root = images.projects.workspace.root
    spec = build_spec(
        context.job_id, extractor, CPU, weights_path(root, extractor.component, extractor.variant), []
    )
    head = version_dir(images.projects.path_of(project_id), number) / HEAD_FILE
    spec.update(op="export", inputs={"head": str(head)})
    describe = partial(memory_description, card, names, extractor)
    return finish_export(python, spec, root, context, limits, folder, typed, number, describe)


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
    """Run the export of a fine-tuned version (the function the scheduler calls).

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
    describe = partial(model_description, card, names, component)
    root = images.projects.workspace.root
    return finish_export(python, spec, root, context, limits, folder, typed, number, describe)


def run_detector_export(
    images: Images,
    python: Path,
    project_id: str,
    choice: DetectChoice,
    card: JsonObject,
    names: dict[str, str],
    folder: Path,
    typed: str,
    limits: Limits | None,
    context: JobContext,
) -> JsonObject:
    """Run the export of a detector version (the function the scheduler calls).

    Args:
        images: the image store.
        python: the ML Python.
        project_id: the project.
        choice: the family, variant and parameters of the version (device ``cpu``).
        card: its card.
        names: class id to class name.
        folder: the target folder (checked).
        typed: the folder as typed, for the errors.
        limits: the watchdog times.
        context: the job context.

    Returns:
        ``{cancelled, model, folder, files, bytes, check, check_reason}``.
    """
    number = int(card["number"])
    root = images.projects.workspace.root
    weights = version_dir(images.projects.path_of(project_id), number) / str(card["artefact"]["files"][0])
    inputs: JsonObject = {"classes": list(card["classes"]), "weights": str(weights)}
    component = component_specs(root, choice, False, context, True)
    spec = operation_spec(context.job_id, choice, CPU, "export", component, inputs)
    describe = partial(detector_description, card, names, choice, component.get(DETECTOR_ROLE) or {})
    return finish_export(python, spec, root, context, limits, folder, typed, number, describe)


def detector_choice(families: Families, components: Components, card: JsonObject) -> DetectChoice:
    """Rebuild the choice of a detector version, for its export.

    Args:
        families: the family catalogue.
        components: the component catalogue.
        card: the card of the version.

    Returns:
        The family, variant, ``cpu`` and the parameters of the version.

    Raises:
        FamilyNotExportable: if the family does not export (a family that finds by example).
        ModelNotExportable: if the version has no weights.
    """
    family = families.get(str(card["family"]))
    if not is_detector(family) or "export" not in family.operations:
        raise FamilyNotExportable(int(card["number"]), family.id)
    if not card.get("artefact", {}).get("files"):
        raise ModelNotExportable(int(card["number"]))
    variant = next(
        (item for item in family.variants if item["id"] == card["variant"]), {"id": card["variant"]}
    )
    parts = variant_parts(components, variant) if family.components else ()
    return DetectChoice(family, variant, CPU, dict(card["params"]), parts, dict(card.get("tuned") or {}))


def exports_regions(family: Family) -> bool:
    """Tell whether the versions of a family of regions export: a dense head or a fine-tuned network.

    Args:
        family: the family.

    Returns:
        True for a segmentation family of regions whose version keeps a dense head fitted on frozen patches
        (``memory``) or the weights of a fine-tuned network (``finetune``), and whose manifest declares an
        ``export`` that runs in its worker.
    """
    export = family.operations.get("export") or {}
    return (
        is_segmenter(family)
        and output_of(family) == REGION_OUTPUT
        and family.artefact == REGION_ARTEFACTS.get(family.approach)
        and export.get("where") == WORKER
    )


def region_choice(families: Families, components: Components, card: JsonObject) -> DetectChoice:
    """Rebuild the choice of a version of polygons and masks, for its export.

    Args:
        families: the family catalogue.
        components: the component catalogue.
        card: the card of the version.

    Returns:
        The family, variant (with its backbone, encoder or network), ``cpu`` and the parameters of the
        version; a fine-tuned version of separate objects is read by ``instance_choice``.

    Raises:
        FamilyNotExportable: if the family keeps nothing to export (by example, matching, derived; read from
            the card first, so a version whose family left the catalogue gets this answer too) or has no
            export.
        ModelNotExportable: if the version keeps neither the dense head nor the fine-tuned weights its family
            exports (learned before they were kept).
    """
    if is_instance_card(card):
        return instance_choice(families, components, card)
    artefact = card.get("artefact") or {}
    kept = REGION_ARTEFACTS.get(str(card.get("approach")))
    if kept is None:
        raise FamilyNotExportable(int(card["number"]), str(card.get("family", "")))
    if artefact.get("kind") != kept or not artefact.get("files"):
        raise ModelNotExportable(int(card["number"]))
    family = families.get(str(card["family"]))
    if family.approach != card.get("approach") or not exports_regions(family):
        raise FamilyNotExportable(int(card["number"]), family.id)
    variant = next(
        (item for item in family.variants if item["id"] == card["variant"]), {"id": card["variant"]}
    )
    parts = variant_parts(components, variant) if family.components else ()
    return DetectChoice(family, variant, CPU, dict(card["params"]), parts)


def run_region_export(
    images: Images,
    python: Path,
    project_id: str,
    choice: DetectChoice,
    card: JsonObject,
    names: dict[str, str],
    folder: Path,
    typed: str,
    limits: Limits | None,
    context: JobContext,
) -> JsonObject:
    """Run the export of a version of polygons and masks, regions or separate objects (for the scheduler).

    Args:
        images: the image store.
        python: the ML Python.
        project_id: the project.
        choice: the family, variant and parameters of the version (device ``cpu``).
        card: its card.
        names: class id to class name.
        folder: the target folder (checked).
        typed: the folder as typed, for the errors.
        limits: the watchdog times.
        context: the job context.

    Returns:
        ``{cancelled, model, folder, files, bytes, check, check_reason}``.
    """
    number = int(card["number"])
    root = images.projects.workspace.root
    kept = version_dir(images.projects.path_of(project_id), number) / str(card["artefact"]["files"][0])
    inputs: JsonObject = {"classes": list(card["classes"]), "weights": str(kept)}
    component = component_specs(root, choice, False, context, True)
    spec = operation_spec(context.job_id, choice, CPU, "export", component, inputs)
    finetuned = card.get("approach") == FINETUNE
    describe_with = finetuned_region_description if finetuned else region_description
    describe = instance_describer(card, names, component) or partial(
        describe_with, card, names, component.get(DINO_ROLE) or {}
    )
    return finish_export(python, spec, root, context, limits, folder, typed, number, describe)


def submit_region_export(
    scheduler: Scheduler,
    images: Images,
    devices: DeviceProbe,
    project_id: str,
    choice: DetectChoice,
    card: JsonObject,
    names: dict[str, str],
    target: Path,
    typed: str,
    limits: Limits | None,
    params: JsonObject,
    resume: Resume | None = None,
) -> Job:
    """Queue the export of a version of regions once the weights of its backbone or encoder are cached.

    Args:
        scheduler: the job queue.
        images: the image store.
        devices: the device probe (its ML Python runs the worker).
        project_id: the project.
        choice: the family, variant and parameters of the version (``region_choice``).
        card: its card.
        names: class id to class name.
        target: the target folder (checked).
        typed: the folder as typed, for the errors.
        limits: the watchdog times.
        params: the parameters of the job.
        resume: how to queue it again when it is still waiting at a restart, or None.

    Returns:
        The queued ``ml_export_model`` job.

    Raises:
        WeightsConsentRequired: if the weights of the backbone (the encoder of a U-Net) are no longer cached.
    """
    require_consent_to_run(scheduler.workspace.root, choice.family, choice.parts)
    python = devices.python
    run = partial(run_region_export, images, python, project_id, choice, card, names, target, typed, limits)
    return scheduler.submit(EXPORT, run, project_id, params, lane=CPU, resume=resume)


def require_onnx(devices: DeviceProbe) -> None:
    """Check that the ML Python answers and has the ``onnx`` package.

    Args:
        devices: the device probe.

    Raises:
        MlPythonUnavailable: if the ML Python does not answer.
        ExportNotInstalled: if the ML Python lacks ``onnx``.
    """
    probe = devices.get()
    if not probe.ok:
        raise MlPythonUnavailable(probe.python, str(probe.error_params.get("reason", "")))
    missing = probe.missing(REQUIRED)
    if missing:
        raise ExportNotInstalled(EXTRA, missing)


def memory_extractor(components: Components, card: JsonObject) -> Extractor:
    """Find the backbone a memory version embedded with, as its card records it.

    Args:
        components: the component catalogue.
        card: the card (``extractor``: component, variant, size, views).

    Returns:
        The extractor (its fingerprint is the one of the version).
    """
    recorded: JsonObject = dict(card["extractor"])
    component = components.get(str(recorded["component"]))
    return choose_extractor(
        component, str(recorded["variant"]), CPU, int(recorded["size"]), int(recorded.get("views", 1))
    )


def _require_memory_head(project_dir: Path, number: int, card: JsonObject) -> None:
    """Check that a version that is neither fine-tuned nor of regions is a memory one with its head kept.

    Args:
        project_dir: the project folder.
        number: the version number.
        card: the card of the version.

    Raises:
        FamilyNotExportable: if the version is not a memory one.
        ModelNotExportable: if the memory version was learned before its head was kept.
    """
    if card.get("approach", MEMORY) != MEMORY:
        raise FamilyNotExportable(number, str(card.get("family", "")))
    if not (version_dir(project_dir, number) / HEAD_FILE).is_file():
        raise ModelNotExportable(number)


def _detector_run(
    images: Images,
    devices: DeviceProbe,
    project_id: str,
    detector: DetectChoice,
    card: JsonObject,
    names: dict[str, str],
    target: Path,
    folder: str,
    limits: Limits | None,
) -> Callable[[JobContext], JsonObject]:
    """The export job of a detector version.

    Args:
        images: the image store.
        devices: the detected devices (the ML Python).
        project_id: the project.
        detector: the detector of the version.
        card: the card of the version.
        names: class id to class name.
        target: the export folder, checked.
        folder: the export folder as asked.
        limits: the limits of the ML worker.

    Returns:
        The function the scheduler calls.
    """
    return partial(
        run_detector_export,
        images,
        devices.python,
        project_id,
        detector,
        card,
        names,
        target,
        folder,
        limits,
    )


def _finetuned_run(
    images: Images,
    devices: DeviceProbe,
    families: Families,
    components: Components,
    project_id: str,
    card: JsonObject,
    names: dict[str, str],
    target: Path,
    folder: str,
    limits: Limits | None,
) -> Callable[[JobContext], JsonObject]:
    """The export job of a fine-tuned version, with the component and family of its card.

    Args:
        images: the image store.
        devices: the detected devices (the ML Python).
        families: the family catalogue.
        components: the component catalogue.
        project_id: the project.
        card: the card of the version.
        names: class id to class name.
        target: the export folder, checked.
        folder: the export folder as asked.
        limits: the limits of the ML worker.

    Returns:
        The function the scheduler calls.
    """
    family = families.get(str(card["family"]))
    component, variant = components.find(f"{card['component']['id']}:{card['component']['variant']}")
    assert variant is not None
    choice = Choice(family, {"id": card["variant"]}, component, variant, CPU, dict(card["params"]))
    return partial(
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


def export_choices(
    families: Families, components: Components, project_dir: Path, annotation_type: str, card: JsonObject
) -> tuple[DetectChoice | None, DetectChoice | None]:
    """Check that a version can be exported to ONNX and rebuild what its export runs.

    Args:
        families: the family catalogue.
        components: the component catalogue.
        project_dir: the project folder.
        annotation_type: the annotation type.
        card: the card of the version.

    Returns:
        The choice of a version of polygons and masks (or None) and the choice of a detector version (or
        None); both None for a fine-tuned classifier or a memory version with its head.

    Raises:
        AnomalyNotExportable: if the type is anomaly.
        MultiLabelNotExportable: if the version gives several classes per image.
        FamilyNotExportable: if the family has no network of its own to export or does not export.
        ModelNotExportable: if the version did not keep what its family exports.
        ModelFilesMissing: if the version misses a file of its model (an archive imported without them).
        FamilyNotFound: if the family of a detector or of a version of regions left the catalogue.
    """
    number = int(card["number"])
    if annotation_type == ANOMALY:
        raise AnomalyNotExportable(number)
    if card.get("multi_label"):
        raise MultiLabelNotExportable(number)
    regions = region_choice(families, components, card) if annotation_type in SHAPE_TYPES else None
    finetuned = card.get("approach") == FINETUNE
    detector_version = regions is None and finetuned and "component" not in card
    detector = detector_choice(families, components, card) if detector_version else None
    require_model_files(project_dir, card)  # after the kinds of version that never export
    if regions is None and not finetuned:
        _require_memory_head(project_dir, number, card)
    return regions, detector


def is_exportable(
    families: Families, components: Components, project_dir: Path, annotation_type: str, card: JsonObject
) -> bool:
    """Tell whether a version can be exported to ONNX (the Export button of its card), as ``export_choices``.

    Args:
        families: the family catalogue.
        components: the component catalogue.
        project_dir: the project folder.
        annotation_type: the annotation type.
        card: the card of the version.

    Returns:
        True when the export would be queued, the folder, the consent and the ``onnx`` package aside.
    """
    try:
        export_choices(families, components, project_dir, annotation_type, card)
    except (
        AnomalyNotExportable,
        MultiLabelNotExportable,
        FamilyNotExportable,
        ModelNotExportable,
        ModelFilesMissing,
        FamilyNotFound,
        ComponentNotFound,
    ):
        return False
    return True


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
    """Queue the ONNX export of a version (fine-tuned, memory with its head, or regions) on the ``cpu`` lane.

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
        AnomalyNotExportable: if the type is anomaly (a bank of Normal patches has no ONNX export).
        MultiLabelNotExportable: if the version gives several classes per image (a head of one sigmoid per
            class has no ONNX export).
        FamilyNotExportable: if the family of the version has no network of its own to export (a detector
            or segmenter by example, matching or derived) or does not export.
        ModelNotExportable: if the version is a memory one learned before its head was kept, or a version
            of regions learned before its dense head or fine-tuned network was kept.
        FamilyNotFound: if the family of a detector or of a version of regions is no longer in the catalogue.
        WeightsConsentRequired: if the weights of the backbone of a memory version or of a version of regions
            (the encoder of a fine-tuned one) are no longer cached.
        PathInsideWorkspace: if the folder is in the workspace.
        ExportFolderNotEmpty: if the folder has something in it.
        ExportParentNotFound: if the folder above it does not exist.
        MlPythonUnavailable: if the ML Python does not answer.
        ExportNotInstalled: if the ML Python lacks ``onnx``.
    """
    project = images.projects.get(project_id)
    require_type(project, annotation_type)
    project_dir = images.projects.path_of(project_id)
    card = version_card(project_dir, annotation_type, number)
    regions, detector = export_choices(families, components, project_dir, annotation_type, card)
    target = check_export_folder(folder, scheduler.workspace.root)
    require_onnx(devices)
    params = {"type": annotation_type, "model": number, "folder": str(target)}
    asked = {"project_id": project_id, "annotation_type": annotation_type, "number": number, "folder": folder}
    resume = Resume(RESUME_EXPORT, asked)  # a stopped export left its folder empty
    names = {item.id: item.name for item in project.classes_of(annotation_type)}
    if regions is not None:
        found = (regions, card, names, target, folder, limits)
        return submit_region_export(scheduler, images, devices, project_id, *found, params, resume)
    if detector is not None:
        require_consent_to_run(scheduler.workspace.root, detector.family, detector.parts)
        run_detector = _detector_run(
            images, devices, project_id, detector, card, names, target, folder, limits
        )
        return scheduler.submit(EXPORT, run_detector, project_id, params, lane=CPU, resume=resume)
    if card.get("approach") != FINETUNE:
        extractor = memory_extractor(components, card)
        require_consent(scheduler.workspace.root, extractor.component, extractor.variant, False)
        run_memory = partial(
            run_memory_export,
            images,
            devices.python,
            project_id,
            card,
            extractor,
            names,
            target,
            folder,
            limits,
        )
        return scheduler.submit(EXPORT, run_memory, project_id, params, lane=CPU, resume=resume)
    run = _finetuned_run(
        images, devices, families, components, project_id, card, names, target, folder, limits
    )
    return scheduler.submit(EXPORT, run, project_id, params, lane=CPU, resume=resume)
