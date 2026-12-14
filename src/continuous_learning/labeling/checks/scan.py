"""Run the geometry checks on the labels of a project: the issues of every labelled image of a type.

Reading only: no check writes a label, and a mask that cannot be read is skipped, never an error (the check
says nothing about a file it cannot see).
"""

from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.checks.box_checks import box_issues
from continuous_learning.labeling.checks.issues import Issue, Limits
from continuous_learning.labeling.checks.shape_checks import mask_issues, polygon_issues
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.geometry import Mask
from continuous_learning.labeling.shapes.mask_files import resolve
from continuous_learning.labeling.shapes.mask_pixels import decode_png
from continuous_learning.labeling.shapes.shapes import MASK

MaskReader = Callable[[JsonObject], Mask | None]


def read_mask(folder: Path, image_id: str, width: int, height: int, item: JsonObject) -> Mask | None:
    """Read the pixels of a stored mask.

    Args:
        folder: the folder of the project.
        image_id: the image id.
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        item: the stored object of kind ``mask``.

    Returns:
        ``(height, width)`` booleans, or None when the file is missing, outside the image folder or damaged.
    """
    path = resolve(folder, image_id, str(item.get("png", "")))
    if path is None:
        return None
    try:
        return decode_png(path.read_bytes(), width, height)
    except (OSError, AppError):
        return None


def image_issues(
    objects: Sequence[JsonObject], width: int, height: int, limits: Limits, masks: MaskReader
) -> list[Issue]:
    """Run every check on the objects of one label.

    Args:
        objects: the ``objects`` of the label.
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        limits: the thresholds.
        masks: reads the pixels of a stored mask (None when it cannot).

    Returns:
        The issues of the boxes, then of the polygons, then of the masks, in the order of the label.
    """
    found = [*box_issues(objects, width, height, limits), *polygon_issues(objects, width, height, limits)]
    for item in objects:
        if item.get("kind") != MASK:
            continue
        pixels = masks(item)
        if pixels is not None:
            found.extend(mask_issues(str(item.get("id")), pixels, limits))
    return found


def project_issues(
    labels: Labels, project_id: str, annotation_type: str, limits: Limits
) -> dict[str, list[Issue]]:
    """Find the issues of every labelled image of an annotation type.

    Args:
        labels: the label store.
        project_id: the project id.
        annotation_type: the annotation type.
        limits: the thresholds.

    Returns:
        The issues by image id, for the images that have any, in import order.

    Raises:
        ProjectNotFound: if there is no such project.
        TypeNotFound: if the project does not have the annotation type.
        DamagedFile: if ``images.json`` or a label file cannot be read.
    """
    labelled = labels.revisions(project_id, annotation_type)
    records = labels.images.load(project_id)
    folder = labels.projects.path_of(project_id)
    found: dict[str, list[Issue]] = {}
    for image_id, record in records.items():
        if image_id not in labelled:
            continue
        objects = labels.get(project_id, image_id, annotation_type=annotation_type).objects
        reader = partial(read_mask, folder, image_id, record.width, record.height)
        issues = image_issues(objects, record.width, record.height, limits, reader)
        if issues:
            found[image_id] = issues
    return found
