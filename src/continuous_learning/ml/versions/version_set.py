"""Export the data of a version: the images it learned from and the images it was measured on.

A version keeps, next to its card, the ids of the images it learned from (``support.json``) and of the images
kept to measure when it was made (``check.json``, ``ml/versions/models.py``). This export writes them the way
a training set is written (``training_set.py``), with the labels they have now:

- ``train``: the images it learned from that still have a label in the type;
- ``val``: empty (the version chose its own validation, if any, inside what it learned from);
- ``test``: the images it was measured on, with their reference (or the label a person gave since).

A version made before ``check.json`` was kept takes the images kept to measure now, and the manifest says so
(``check_from``: ``now`` instead of ``version``). An image deleted or left without a label since is counted in
``missing`` and not written. A version without ``support.json`` cannot be exported (``VersionDataMissing``).
"""

from pathlib import Path

from continuous_learning.core.errors_data import VersionDataMissing
from continuous_learning.core.errors_projects import TypeNotAvailable
from continuous_learning.core.job import Job
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.export.split import TEST, TRAIN, VAL, Split, SplitImage, SplitOptions
from continuous_learning.data.export.split_preview import collect_images
from continuous_learning.data.export.training_set import (
    TRAINING_TYPES,
    TrainingPlan,
    plan_parts,
    queue_training_plan,
    training_options,
)
from continuous_learning.data.formats import shapes as shape_formats
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.versions.models import read_check, read_support, version_card
from continuous_learning.projects.project_models import require_type

CHECK_FROM_VERSION = "version"  # the ids kept with the version
CHECK_FROM_NOW = "now"  # a version made before they were kept: the images kept to measure now


def version_parts(
    found: list[SplitImage], support: list[str], check: list[str] | None
) -> tuple[Split, JsonObject]:
    """Put the images of a version in the parts of a training set.

    Args:
        found: the images of the type that can go in (labelled, or kept to measure), with their classes.
        support: the ids of the images the version learned from.
        check: the ids of the images it was measured on, or None when the version did not keep them.

    Returns:
        The split (``train`` the images it learned from, ``test`` the images it was measured on, ``val``
        empty) and the ``source`` of the manifest without the version number: ``teaching`` and ``check`` (the
        images written in each), ``check_from`` and ``missing`` (images of the version not written: deleted,
        or without a label now).
    """
    present = {item.image_id: item for item in found}
    if check is None:
        tested = sorted(item.image_id for item in found if item.measure)
        source = CHECK_FROM_NOW
    else:
        tested = sorted(image_id for image_id in check if image_id in present)
        source = CHECK_FROM_VERSION
    held = set(tested)
    taught = sorted(image_id for image_id in set(support) if image_id in present and image_id not in held)
    wanted = set(support) | set(check or ())
    missing = len(wanted - set(taught) - held)
    split = Split({TRAIN: tuple(taught), VAL: (), TEST: tuple(tested)}, len(taught) + len(tested))
    return split, {"teaching": len(taught), "check": len(tested), "check_from": source, "missing": missing}


def plan_version_set(
    images: Images,
    labels: Labels,
    project_id: str,
    annotation_type: str,
    number: int,
    export_format: str = "",
    output: str = shape_formats.SEMANTIC,
) -> TrainingPlan:
    """Plan the export of the data of a version, without writing anything.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project id.
        annotation_type: the annotation type of the version.
        number: the version.
        export_format: for a type of boxes, ``coco`` (when empty) or ``yolo``; ignored for class folders.
        output: for polygons and masks, ``semantic`` or ``instance``.

    Returns:
        The plan; its ``source`` (the ``split`` of the manifest) has ``version``, ``teaching``, ``check``,
        ``check_from`` and ``missing``.

    Raises:
        ProjectNotFound: if there is no such project.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the type is not one a training set can be exported for.
        ModelNotFound: if the type has no such version.
        VersionDataMissing: if the version did not keep the ids of the images it learned from.
        TrainingSetFormat: if a type of boxes or of masks is asked in a format it is not written in.
        ExportOutputFormat: if polygons and masks are asked with another output.
        NothingToExport: if none of its images is left.
    """
    project = images.projects.get(project_id)
    require_type(project, annotation_type)
    if annotation_type not in TRAINING_TYPES:
        raise TypeNotAvailable(annotation_type, ", ".join(TRAINING_TYPES))
    project_dir = images.projects.path_of(project_id)
    version_card(project_dir, annotation_type, number)
    support = read_support(project_dir, number)
    if support is None:
        raise VersionDataMissing(number)
    export_options = training_options(annotation_type, export_format, output, True)
    found = collect_images(labels, project_id, annotation_type)
    split, source = version_parts(found, support, read_check(project_dir, number))
    options = SplitOptions(stratify=False, group=False, measure=True)
    source = {"version": number, **source}
    return plan_parts(images, labels, project, export_options, found, split, options, source)


def submit_version_export(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    project_id: str,
    folder: Path,
    annotation_type: str,
    number: int,
    export_format: str = "",
    output: str = shape_formats.SEMANTIC,
) -> Job:
    """Plan the export of the data of a version and queue it.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        project_id: the project id.
        folder: the export folder, as returned by ``check_export_folder``.
        annotation_type: the annotation type of the version.
        number: the version.
        export_format: for a type of boxes, ``coco`` (when empty) or ``yolo``.
        output: for polygons and masks, ``semantic`` or ``instance``.

    Returns:
        The queued ``export_dataset`` job (``layout`` ``training_set``, with the ``version``).

    Raises:
        The errors of ``plan_version_set``.
    """
    plan = plan_version_set(images, labels, project_id, annotation_type, number, export_format, output)
    return queue_training_plan(scheduler, images, plan, folder)
