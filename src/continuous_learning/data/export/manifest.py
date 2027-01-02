"""The manifest an export writes next to the dataset: what was exported, with counts per class."""

from collections import Counter
from collections.abc import Sequence

from continuous_learning import __version__
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.data.export.held_back import LEFT_OUT_KEY
from continuous_learning.data.export.plan import (
    BOX_FILES,
    CSV_FILE,
    FORMAT_VERSION,
    IMAGES_FOLDER,
    MASKS_FOLDER,
    SHAPE_FILES,
    UNCONFIRMED_KEY,
    ExportItem,
    ExportPlan,
)
from continuous_learning.data.formats.export_marks import (
    IN_PROGRESS_LIST,
    MEASURE_LIST,
    UNLABELED_LIST,
)
from continuous_learning.labeling.classes.constants import SHAPE_TYPES
from continuous_learning.projects.project_models import ProjectClass

IN_PROGRESS_KEY = "in_progress"


def build_manifest(
    plan: ExportPlan, written: Sequence[ExportItem], masks: int, losses: JsonObject | None = None
) -> JsonObject:
    """Build ``manifest.json``.

    An export of objects also lists the images with no label and those in progress, which its format cannot
    tell from images with no object (``export_marks.py``).

    Args:
        plan: the plan.
        written: the items that were copied.
        masks: the masks copied.
        losses: what the format of polygons and masks could not keep (see ``write_shapes``).

    Returns:
        The JSON object (no path is in it).
    """
    per_class: dict[str, int] = {}
    box_counts: dict[str, int] = {}
    classes = plan.project.classes_of(plan.options.annotation_type)
    for item in written:
        if item.class_id is not None:
            per_class[item.class_id] = per_class.get(item.class_id, 0) + 1
        for class_number in item.class_numbers:
            class_id = classes[class_number].id
            box_counts[class_id] = box_counts.get(class_id, 0) + 1
        for class_id in {classes[class_number].id for class_number in item.class_numbers}:
            per_class[class_id] = per_class.get(class_id, 0) + 1
    # objects: an image in progress is labeled only once complete, as the dialog of the export counts it
    labeled = (
        sum(1 for item in written if item.labeled and item.complete)
        if plan.options.format
        else sum(per_class.values())
    )
    in_task = Counter(item.task for item in written)
    project = plan.project
    return {
        "format_version": FORMAT_VERSION,
        "project": {"id": project.id, "name": project.name, "description": project.description},
        "type": plan.options.annotation_type,
        "classes": [_manifest_class(item, per_class, box_counts, plan) for item in classes],
        "counts": _manifest_counts(plan, written, labeled, masks, box_counts, losses),
        "scope": plan.options.scope,
        "layout": plan.options.format or plan.options.layout,
        **({"format": plan.options.format} if plan.options.format else {}),
        **({"output": plan.options.output} if plan.options.annotation_type in SHAPE_TYPES else {}),
        "tasks": [
            {"id": task.id, "name": task.name, "job_size": task.job_size, "images": in_task[task.id]}
            for task in plan.tasks
        ],
        "app_version": __version__,
        "exported": utc_now(),
        "files": {
            "images": IMAGES_FOLDER,
            "masks": MASKS_FOLDER if plan.options.include_masks else None,
            "labels": _label_file(plan),
        },
        **(_states(written) if plan.options.format else {}),
    }


def _states(written: Sequence[ExportItem]) -> JsonObject:
    """List the images of an export of objects whose state or role the format cannot say.

    Args:
        written: the items that were copied.

    Returns:
        ``unlabeled_images`` (no label), ``in_progress_images`` (objects, not marked complete) and
        ``kept_to_measure_images`` (the objects are the ones kept to measure): the paths of the images in the
        export folder, so an import of it leaves them so and keeps which images teach.
    """
    return {
        UNLABELED_LIST: [str(item.image.target) for item in written if not item.labeled],
        IN_PROGRESS_LIST: [str(item.image.target) for item in written if item.labeled and not item.complete],
        MEASURE_LIST: [str(item.image.target) for item in written if item.measure],
    }


def objects_key(annotation_type: str) -> str:
    """Name what an export of objects counts.

    Args:
        annotation_type: the annotation type.

    Returns:
        ``shapes`` for polygons and masks, ``boxes`` for boxes.
    """
    return "shapes" if annotation_type in SHAPE_TYPES else "boxes"


def _label_file(plan: ExportPlan) -> str:
    """Name the annotation file (or folder) of an export.

    Args:
        plan: the plan.

    Returns:
        The file of the format (``annotations.json``, ``labels``...), ``labels.csv`` for classes.
    """
    files = SHAPE_FILES if plan.options.annotation_type in SHAPE_TYPES else BOX_FILES
    return files.get(plan.options.format, CSV_FILE)


def _manifest_class(
    item: ProjectClass, per_class: dict[str, int], box_counts: dict[str, int], plan: ExportPlan
) -> JsonObject:
    """Build the entry of a class in ``manifest.json``.

    Args:
        item: the class.
        per_class: the images of each class (with a box or shape of it, for objects).
        box_counts: the boxes or shapes of each class (objects only).
        plan: the plan.

    Returns:
        ``id``, ``name``, ``color``, ``images`` and, for an export of objects, ``boxes`` or ``shapes``.
    """
    data: JsonObject = {
        "id": item.id,
        "name": item.name,
        "color": item.color,
        "images": per_class.get(item.id, 0),
    }
    if plan.options.format:
        data[objects_key(plan.options.annotation_type)] = box_counts.get(item.id, 0)
    return data


def _manifest_counts(
    plan: ExportPlan,
    written: Sequence[ExportItem],
    labeled: int,
    masks: int,
    box_counts: dict[str, int],
    losses: JsonObject | None = None,
) -> JsonObject:
    """Build the ``counts`` of ``manifest.json``.

    Args:
        plan: the plan.
        written: the items that were copied.
        labeled: the images with a label (a complete one, for objects).
        masks: the masks copied.
        box_counts: the boxes of each class (boxes only).
        losses: what the format of polygons and masks cannot keep (see ``write_shapes``).

    Returns:
        ``images``, ``labeled``, ``unlabeled``, ``masks`` and, for an export of objects, ``boxes`` or
        ``shapes`` and ``in_progress`` (images with objects not marked complete) when there are some, then
        ``kept_to_measure_left_out`` when the export left images kept to measure out
        (``held_back.py``), ``not_confirmed_left_out`` when objects of a track nobody confirmed were left out
        (``plan.confirmed``), then ``overlapping`` or ``multipart`` when the format lost something.
    """
    counts: JsonObject = {
        "images": len(written),
        "labeled": labeled,
        "unlabeled": len(written) - labeled,
        "masks": masks,
    }
    if plan.options.format:
        counts[objects_key(plan.options.annotation_type)] = sum(box_counts.values())
        in_progress = sum(1 for item in written if item.labeled and not item.complete)
        if in_progress:
            counts[IN_PROGRESS_KEY] = in_progress
            counts["unlabeled"] = len(written) - labeled - in_progress
    if plan.held_back:
        counts[LEFT_OUT_KEY] = plan.held_back
    if plan.unconfirmed:
        counts[UNCONFIRMED_KEY] = plan.unconfirmed
    counts.update(losses or {})
    return counts
