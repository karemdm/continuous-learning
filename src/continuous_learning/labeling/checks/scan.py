"""Run the geometry checks on the labels of a project: the issues of every labelled image of a type.

Reading only: no check writes a label, and a mask that cannot be read is skipped, never an error (the check
says nothing about a file it cannot see). The connected parts of a mask file are kept in memory by its path
and stamp (the name carries a hash of its pixels), so a scan after a save splits only the masks that changed.
The findings about the boxes and polygons of a label are kept by the label itself: the store gives the same
label object while its file is unchanged, so a scan after a save checks only the labels that changed.
"""

import threading
from collections import Counter
from collections.abc import Callable, Collection, Sequence
from functools import lru_cache, partial
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.checks.box_checks import box_issues
from continuous_learning.labeling.checks.issues import Issue, Limits
from continuous_learning.labeling.checks.settings import CheckSettings
from continuous_learning.labeling.checks.shape_checks import parts_issues, polygon_issues
from continuous_learning.labeling.classes.records import LabelRecord
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.mask_files import resolve
from continuous_learning.labeling.shapes.mask_parts import part_sizes
from continuous_learning.labeling.shapes.mask_pixels import decode_png
from continuous_learning.labeling.shapes.shapes import MASK

PartsReader = Callable[[JsonObject], tuple[int, ...] | None]

PARTS_CACHE = 4096  # mask files whose connected parts stay in memory
SHAPES_CACHE = 200_000  # labels whose findings about boxes and polygons stay in memory

ShapesKey = tuple[int, int, int, Limits]  # the label object (its id), the image size and the thresholds
_shapes_lock = threading.Lock()
_shapes_found: dict[ShapesKey, tuple[LabelRecord, tuple[Issue, ...]]] = {}


def read_parts(
    folder: Path, image_id: str, width: int, height: int, item: JsonObject
) -> tuple[int, ...] | None:
    """Give the connected parts of a stored mask, split once per file and stamp.

    Args:
        folder: the folder of the project.
        image_id: the image id.
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        item: the stored object of kind ``mask``.

    Returns:
        The pixels of each connected part, the largest first; None when the file is missing, outside the image
        folder or damaged.
    """
    path = resolve(folder, image_id, str(item.get("png", "")))
    if path is None:
        return None
    try:
        stamp = path.stat()
    except OSError:
        return None
    return _file_parts(str(path), width, height, stamp.st_mtime_ns, stamp.st_size)


@lru_cache(maxsize=PARTS_CACHE)
def _file_parts(path: str, width: int, height: int, modified: int, size: int) -> tuple[int, ...] | None:
    """Split a mask file into its connected parts (kept by path, image size and stamp).

    Args:
        path: the mask file.
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        modified: the modification time of the file, in nanoseconds (part of the key only).
        size: the size of the file in bytes (part of the key only).

    Returns:
        The pixels of each connected part, the largest first; None when the file cannot be read as a mask
        of that size.
    """
    try:
        pixels = decode_png(Path(path).read_bytes(), width, height)
    except (OSError, AppError):
        return None
    return tuple(part_sizes(pixels))


def shape_issues(label: LabelRecord, width: int, height: int, limits: Limits) -> tuple[Issue, ...]:
    """Run the checks of the boxes and polygons of a label, once per label object, size and thresholds.

    The label object is kept with its findings, so its id cannot be taken by another label while the entry
    lives; the entries are all dropped when there are more than ``SHAPES_CACHE``.

    Args:
        label: the label, as the store gives it (the same object while its file is unchanged).
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        limits: the thresholds.

    Returns:
        The issues of the boxes, then of the polygons, in the order of the label.
    """
    key = (id(label), width, height, limits)
    with _shapes_lock:
        kept = _shapes_found.get(key)
    if kept is not None and kept[0] is label:
        return kept[1]
    objects = label.objects
    found = (*box_issues(objects, width, height, limits), *polygon_issues(objects, width, height, limits))
    with _shapes_lock:
        if len(_shapes_found) >= SHAPES_CACHE:
            _shapes_found.clear()
        _shapes_found[key] = (label, found)
    return found


def mask_issues(
    objects: Sequence[JsonObject], width: int, height: int, limits: Limits, masks: PartsReader
) -> list[Issue]:
    """Run the checks of the masks of a label (their parts are kept by mask file, see ``read_parts``).

    Args:
        objects: the ``objects`` of the label.
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        limits: the thresholds.
        masks: gives the connected parts of a stored mask (None when it cannot be read).

    Returns:
        The issues of the masks, in the order of the label.
    """
    found: list[Issue] = []
    for item in objects:
        if item.get("kind") != MASK:
            continue
        sizes = masks(item)
        if sizes is not None:
            found.extend(parts_issues(str(item.get("id")), sizes, width * height, limits))
    return found


def image_issues(
    objects: Sequence[JsonObject], width: int, height: int, limits: Limits, masks: PartsReader
) -> list[Issue]:
    """Run every check on the objects of one label.

    Args:
        objects: the ``objects`` of the label.
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        limits: the thresholds.
        masks: gives the connected parts of a stored mask (None when it cannot be read).

    Returns:
        The issues of the boxes, then of the polygons, then of the masks, in the order of the label.
    """
    shapes = [*box_issues(objects, width, height, limits), *polygon_issues(objects, width, height, limits)]
    return [*shapes, *mask_issues(objects, width, height, limits, masks)]


def project_issues(
    labels: Labels,
    project_id: str,
    annotation_type: str,
    limits: Limits,
    only: Collection[str] | None = None,
) -> dict[str, list[Issue]]:
    """Find the issues of every image of an annotation type with work in it, finished or in progress.

    Args:
        labels: the label store.
        project_id: the project id.
        annotation_type: the annotation type.
        limits: the thresholds.
        only: the images to look at (None for every image).

    Returns:
        The issues by image id, for the images that have any, in import order.

    Raises:
        ProjectNotFound: if there is no such project.
        TypeNotFound: if the project does not have the annotation type.
        DamagedFile: if ``images.json`` or a label file cannot be read.
    """
    labelled = labels.revisions(project_id, annotation_type, started=True)
    records = labels.images.load(project_id)
    folder = labels.projects.path_of(project_id)
    found: dict[str, list[Issue]] = {}
    wanted = [key for key in records if key in labelled and (only is None or key in only)]
    for image_id, label in labels.stamped_records(project_id, annotation_type, wanted, started=True):
        record = records[image_id]
        reader = partial(read_parts, folder, image_id, record.width, record.height)
        shapes = shape_issues(label, record.width, record.height, limits)
        issues = [*shapes, *mask_issues(label.objects, record.width, record.height, limits, reader)]
        if issues:
            found[image_id] = issues
    return found


def issue_counts(labels: Labels, project_id: str, annotation_type: str, only: Collection[str]) -> JsonObject:
    """Count the issues of some images with the thresholds of the project Settings, for an import report.

    Args:
        labels: the label store.
        project_id: the project id.
        annotation_type: the annotation type.
        only: the images to look at (the images of the import).

    Returns:
        ``{"images": n, "issues": n, "kinds": {kind: n}}``: the images with issues, the issues and the issues
        by kind.
    """
    limits = CheckSettings(labels.projects).limits(project_id)
    found = project_issues(labels, project_id, annotation_type, limits, frozenset(only))
    kinds = Counter(item.kind for issues in found.values() for item in issues)
    return {"images": len(found), "issues": sum(kinds.values()), "kinds": dict(kinds)}
