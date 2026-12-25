"""Turning the masks that came paired with the images (``images.json`` ``masks``) into polygons and masks.

An import keeps the mask file found next to an image (see ``data.masks``) but labels nothing. Once the project
has a segmentation type, the person maps each pixel value of those files to a class (``values_found`` lists
the values and the number of images that have each) and chooses, as for an import with boxes, which images
teach and which are kept to measure (``reference_split``). The job then reads the file of each image:

one object per part of each class (pixels joined by a side), largest first: a file that gives only the
class of each pixel cannot tell two touching objects of a class apart, so they become one object.

A value without a class is background. Every image with a mask file is marked complete (the file gives a
class to every pixel), so an image where no mapped value shows is No object. The images that teach get
``human`` objects with ``via: import``; the others a reference that Label never shows and that never
teaches.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.phases import LABELS
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.formats.shape_scan import mask_values
from continuous_learning.data.groups import load_groups
from continuous_learning.data.importing.jobs import submit_import
from continuous_learning.data.importing.reference_split import (
    DEFAULT_PER_CLASS,
    KEEP_TO_MEASURE,
    MEASURE_ALL,
    PURPOSES,
    TEACH_ALL,
    Labelled,
    choose_taught,
    group_of,
)
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.constants import KEPT, REPLACED, SAME, SET
from continuous_learning.labeling.classes.constants import MEASURE_ALL as REFERENCE_ALL
from continuous_learning.labeling.classes.constants import MEASURE_SOME as REFERENCE_SOME
from continuous_learning.labeling.classes.filters import ensure_shape_type
from continuous_learning.labeling.classes.reserve import default_seed
from continuous_learning.labeling.classes.store import BULK_CHUNK
from continuous_learning.labeling.classes.summaries import ObjectImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.geometry import Mask, mask_to_polygons, rasterize
from continuous_learning.labeling.shapes.shapes import MASK, ShapeInput
from continuous_learning.projects.classes import find
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.project_models import require_type

BACKGROUND = "background"  # stratum of an image where no mapped value shows


UNIT = "labels"  # unit of the progress while the images are labelled


@dataclass(frozen=True)
class MaskPlan:
    """What the job does with the paired masks of a project.

    Attributes:
        annotation_type: the segmentation type of the project.
        classes: the class id of each pixel value; the other values are background.
        purpose: ``teach_some``, ``measure_all`` or ``teach_all``.
        per_class: images per class that teach, for ``teach_some``.
        seed: the seed of the draw.
        replace_existing: True to replace a different label an image already has, False to keep it.
    """

    annotation_type: str
    classes: Mapping[int, str]
    purpose: str
    per_class: int
    seed: int
    replace_existing: bool


def mask_file(images: Images, record: ImageRecord) -> Path | None:
    """Give the stored mask file of an image (the first one when it has several).

    Args:
        images: the image store.
        record: the image.

    Returns:
        The path, or None when the image has no mask.
    """
    if not record.masks:
        return None
    first = record.masks[0]
    return images.mask_path(first.id, first.ext)


def values_found(images: Images, project_id: str) -> dict[int, int]:
    """Count the images whose mask has each pixel value.

    Args:
        images: the image store.
        project_id: the project id.

    Returns:
        The number of images by pixel value, smallest value first; a file that cannot be read is left out.
    """
    counts: Counter[int] = Counter()
    for record in images.load(project_id).values():
        path = mask_file(images, record)
        if path is None:
            continue
        try:
            counts.update(int(value) for value in np.unique(mask_values(path)))
        except (OSError, ValueError, SyntaxError):
            continue
    return dict(sorted(counts.items()))


def parts(mask: Mask) -> list[Mask]:
    """Split a mask into its parts: pixels joined by a side, largest first.

    Args:
        mask: ``(height, width)`` booleans.

    Returns:
        One mask per part (holes stay holes).
    """
    height, width = mask.shape
    found: list[Mask] = []
    for polygon in mask_to_polygons(mask, 0.0, relative=False):
        part = rasterize([polygon.points, *polygon.holes], width, height) & mask
        if part.any():
            found.append(part)
    return found


def shapes_of(values: np.ndarray, classes: Mapping[int, str]) -> list[ShapeInput]:
    """Turn the pixel values of a mask file into the objects of a label.

    Args:
        values: the pixel values (``mask_values``).
        classes: the class id of each value; the other values are background.

    Returns:
        One mask per part of each class, in the order of the classes first met in ``classes``.
    """
    by_class: dict[str, list[int]] = {}
    for value, class_id in classes.items():
        by_class.setdefault(class_id, []).append(value)
    shapes: list[ShapeInput] = []
    for class_id, wanted in by_class.items():
        mask = np.isin(values, wanted)
        if not mask.any():
            continue
        shapes.extend(ShapeInput(None, class_id, MASK, mask=piece) for piece in parts(mask))
    return shapes


def _stratum(shapes: Sequence[ShapeInput]) -> str:
    """Give the class an image is drawn with: the one with the most pixels.

    Args:
        shapes: the objects of the image.

    Returns:
        The class id, or ``BACKGROUND`` for an image without objects.
    """
    area: Counter[str] = Counter()
    for item in shapes:
        if item.mask is not None:
            area[item.class_id] += int(item.mask.sum())
    return area.most_common(1)[0][0] if area else BACKGROUND


def _label_batch(
    labels: Labels,
    project_id: str,
    plan: MaskPlan,
    batch: Sequence[tuple[str, list[ShapeInput]]],
    taught: set[str],
    via: str,
    outcomes: Counter[str],
) -> None:
    """Write the objects of a batch of images, as examples or as reference, and count what was done.

    Args:
        labels: the label store.
        project_id: the project id.
        plan: the plan.
        batch: the objects of each image, by image id.
        taught: the ids of the images that teach.
        via: how the reference is kept, ``measure_some`` or ``measure_all``.
        outcomes: the counts of ``run_label_masks``; an image that cannot be written counts ``unreadable``.
    """
    wanted = [ObjectImport(image_id, tuple(shapes), True) for image_id, shapes in batch]
    answers = labels.import_shape_batch(
        project_id,
        [entry for entry in wanted if entry.image_id in taught],
        plan.replace_existing,
        annotation_type=plan.annotation_type,
    )
    answers.update(
        labels.import_shape_reference_batch(
            project_id,
            [entry for entry in wanted if entry.image_id not in taught],
            via,
            annotation_type=plan.annotation_type,
        )
    )
    for image_id, shapes in batch:
        answer = answers[image_id]
        if isinstance(answer, AppError):
            outcomes["unreadable"] += 1
            continue
        if image_id in taught:
            outcomes["taught"] += 1
            outcomes["objects"] += len(shapes) if answer.outcome != KEPT else 0
        else:
            outcomes["reference"] += 1
            outcomes["reference_objects"] += len(shapes)
        outcomes[answer.outcome] += 1


def run_label_masks(
    images: Images, labels: Labels, project_id: str, plan: MaskPlan, context: JobContext
) -> JsonObject:
    """Label the images of a project from their paired masks.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project id.
        plan: the classes of the values and the choice of what teaches.
        context: the context of the job.

    Returns:
        The result of the job: ``labels`` with the counts (``set``, ``replaced``, ``kept``, ``same``,
        ``taught``, ``reference``, ``objects``, ``reference_objects``, ``unreadable``), ``purpose``,
        ``per_class``, ``seed`` and ``cancelled``.
    """
    records = images.load(project_id)
    near = load_groups(images.projects.path_of(project_id))
    by_image = near.by_image if near is not None else None
    items: list[tuple[str, list[ShapeInput]]] = []
    outcomes: Counter[str] = Counter()
    for image_id, record in records.items():
        path = mask_file(images, record)
        if path is None:
            continue
        try:
            values = mask_values(path)
        except (OSError, ValueError, SyntaxError):
            outcomes["unreadable"] += 1
            continue
        if values.shape != (record.height, record.width):
            outcomes["unreadable"] += 1
            continue
        items.append((image_id, shapes_of(values, plan.classes)))
    taught = choose_taught(
        [
            Labelled(image_id, _stratum(shapes), group_of(image_id, records[image_id].group, by_image))
            for image_id, shapes in items
        ],
        plan.purpose,
        plan.per_class,
        plan.seed,
        KEEP_TO_MEASURE,
    )
    via = REFERENCE_SOME if plan.purpose != MEASURE_ALL else REFERENCE_ALL
    cancelled = False
    for start in range(0, len(items), BULK_CHUNK):
        if context.cancelled():
            cancelled = True
            break
        context.progress(start, len(items), UNIT, LABELS)
        _label_batch(labels, project_id, plan, items[start : start + BULK_CHUNK], taught, via, outcomes)
    if not cancelled:
        context.progress(len(items), len(items), UNIT, LABELS)
    counted = (SET, REPLACED, KEPT, SAME, "taught", "reference", "objects", "reference_objects", "unreadable")
    return {
        "labels": {key: outcomes[key] for key in counted},
        "purpose": plan.purpose,
        "per_class": plan.per_class,
        "seed": plan.seed,
        "cancelled": cancelled,
    }


def submit_label_masks(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    project_id: str,
    annotation_type: str,
    classes: Mapping[int, str],
    purpose: str = TEACH_ALL,
    per_class: int = DEFAULT_PER_CLASS,
    seed: int | None = None,
    replace_existing: bool = False,
) -> Job:
    """Check the choices and queue the job that labels the images from their paired masks.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        project_id: the project id.
        annotation_type: the segmentation type of the project.
        classes: the class id of each pixel value (at least one).
        purpose: ``teach_some``, ``measure_all`` or ``teach_all`` (the default).
        per_class: images per class that teach, for ``teach_some``.
        seed: the seed of the draw; None takes the one of the project.
        replace_existing: True to replace a different label an image already has.

    Returns:
        The queued ``import_images`` job.

    Raises:
        ProjectNotFound: if there is no such project.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
        ClassNotFound: if a value names a class the annotation type does not have.
        InvalidRequest: if there is no value, ``purpose`` is unknown or ``per_class`` is less than 1.
        ImportInProgress: if the project already has an import queued or running.
    """
    project = images.projects.get(project_id)
    require_type(project, annotation_type)
    ensure_shape_type(annotation_type)
    if not classes:
        raise InvalidRequest("values")
    if purpose not in PURPOSES or per_class < 1:
        raise InvalidRequest("purpose" if purpose not in PURPOSES else "per_class")
    for class_id in dict.fromkeys(classes.values()):
        find(project, class_id, annotation_type)
    drawn = default_seed(project_id) if seed is None else seed
    plan = MaskPlan(annotation_type, dict(classes), purpose, per_class, drawn, replace_existing)
    params: dict[str, str | int] = {
        "source": "masks",
        "labeled": 1,
        "type": annotation_type,
        "purpose": purpose,
        "per_class": per_class,
        "seed": drawn,
    }
    return submit_import(
        scheduler, images, project_id, partial(run_label_masks, images, labels, project_id, plan), params
    )
