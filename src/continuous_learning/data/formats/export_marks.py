"""The states an export of this app keeps in ``manifest.json`` that a format of objects cannot say.

No format of objects tells an image nobody labelled from one with no object: YOLO reads an image with no
label file as a background image, and COCO, CVAT XML, Pascal VOC and LabelMe leave out an image they do not
list. The same goes for an image in progress (some objects drawn, not marked complete), except in COCO, which
says ``"complete": false``. So the export lists both in its ``manifest.json``::

    unlabeled_images     ["images/<file>", ...]   images with no label
    in_progress_images   ["images/<file>", ...]   images with objects, not marked complete

and an import of the export folder (or of a file in it) reads them back: an unlabeled image is imported with
no label, also when the annotation file does not list it, and an image in progress is not marked complete.

The manifest also says which images teach and which are kept to measure, because no format has a place for
it::

    kept_to_measure_images   ["images/<file>", ...]   images whose objects are kept to measure

The key is there in every export of objects (empty when none was exported), so an import tells an export that
knows the roles from a file of another tool. Every image of such an export that is not listed teaches, so the
split survives the round trip; an import that asks for ``measure_all`` still keeps everything to measure
(``reference_split.choose_taught_sets``). A ``manifest.json`` that cannot be read, or a path that leaves
the folder, is ignored: the files are read as they are.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

from continuous_learning.data.formats.box_scan import BoxScan, ImageBoxes, Size, image_size
from continuous_learning.data.formats.shape_scan import ImageShapes, ShapeScan
from continuous_learning.projects.image_records import EXTENSIONS, Candidate

MANIFEST_FILE = "manifest.json"
UNLABELED_LIST = "unlabeled_images"
IN_PROGRESS_LIST = "in_progress_images"
MEASURE_LIST = "kept_to_measure_images"
TEACH = "teach"
MEASURE = "measure"
MANIFEST_MAX = 64 * 1024 * 1024  # a manifest larger than this is not read
INNER_FOLDERS = ("annotations", "labels")  # a folder of an export that may be chosen instead of the export


@dataclass(frozen=True)
class ExportMarks:
    """The images an export lists as unlabeled or in progress.

    Attributes:
        unlabeled: the image files with no label, resolved.
        in_progress: the image files in progress, resolved.
        measure: the image files whose objects are kept to measure, resolved.
        roles: True when the manifest lists the images kept to measure (an empty list too), so it knows which
            images teach.
    """

    unlabeled: frozenset[Path] = frozenset()
    in_progress: frozenset[Path] = frozenset()
    measure: frozenset[Path] = frozenset()
    roles: bool = False


def read_marks(source: Path) -> ExportMarks:
    """Read the ``manifest.json`` of the export a source belongs to.

    Args:
        source: the file or folder chosen for the import; the manifest is looked for in that folder (the
            folder of the file), then in the one above when it is ``annotations`` or ``labels``.

    Returns:
        The images it lists; none when there is no manifest of this app or it cannot be read.
    """
    folder = source if source.is_dir() else source.parent
    for root in (folder, folder.parent) if folder.name in INNER_FOLDERS else (folder,):
        data = _load(root / MANIFEST_FILE)
        if data is not None:
            return ExportMarks(
                _paths(root, data.get(UNLABELED_LIST)),
                _paths(root, data.get(IN_PROGRESS_LIST)),
                _paths(root, data.get(MEASURE_LIST)),
                isinstance(data.get(MEASURE_LIST), list),
            )
    return ExportMarks()


def mark_boxes(scan: BoxScan, source: Path) -> BoxScan:
    """Apply the manifest of an export to what a reader of boxes found (see ``mark_shapes``).

    Args:
        scan: what the reader found.
        source: the file or folder read.

    Returns:
        The scan as ``mark_shapes`` says.
    """
    marks = read_marks(source)
    if not marks.unlabeled and not marks.in_progress and not marks.roles:
        return scan
    unlabeled = _mark(scan.images, marks)
    added = [
        ImageBoxes(Candidate(path, path.name, str(path.parent)), in_progress=True)
        for path, _ in _not_listed(scan.images, marks)
    ]
    return replace(
        scan,
        images=[*scan.images, *added],
        unlisted=max(0, scan.unlisted - len(added)),
        background=max(0, scan.background - unlabeled),
        unlabeled=unlabeled + len(added),
    )


def mark_shapes(scan: ShapeScan, source: Path) -> ShapeScan:
    """Apply the manifest of an export to what a reader of polygons and masks found.

    Args:
        scan: what the reader found.
        source: the file or folder read.

    Returns:
        The scan with every image the manifest lists marked in progress, so the import marks none complete and
        leaves one with no object with no label; the unlabeled images the file does not list are added (no
        longer ``unlisted``), those of a YOLO folder are no longer ``background`` and ``unlabeled`` counts
        them all. The scan as it was when there is no manifest of this app.
    """
    marks = read_marks(source)
    if not marks.unlabeled and not marks.in_progress and not marks.roles:
        return scan
    unlabeled = _mark(scan.images, marks)
    added = [
        ImageShapes(Candidate(path, path.name, str(path.parent)), size, in_progress=True)
        for path, size in _not_listed(scan.images, marks)
    ]
    return replace(
        scan,
        images=[*scan.images, *added],
        unlisted=max(0, scan.unlisted - len(added)),
        background=max(0, scan.background - unlabeled),
        unlabeled=unlabeled + len(added),
    )


def _mark(entries: Sequence[ImageBoxes | ImageShapes], marks: ExportMarks) -> int:
    """Mark in progress the images a manifest lists, so none is marked complete, and give each its role.

    Args:
        entries: the images found (changed in place: ``in_progress`` and, when the manifest knows the roles,
            ``role``).
        marks: what the manifest lists.

    Returns:
        How many of them it lists as unlabeled.
    """
    unlabeled = 0
    for entry in entries:
        path = entry.candidate.path.resolve()
        unlabeled += path in marks.unlabeled
        entry.in_progress = entry.in_progress or path in marks.unlabeled or path in marks.in_progress
        if marks.roles:
            entry.role = MEASURE if path in marks.measure else TEACH
    return unlabeled


def _not_listed(entries: Sequence[ImageBoxes | ImageShapes], marks: ExportMarks) -> list[tuple[Path, Size]]:
    """Find the unlabeled images of a manifest that the annotation file does not list.

    Args:
        entries: the images found.
        marks: what the manifest lists.

    Returns:
        Each file that is an image, with its size, in the order of the paths.
    """
    seen = {entry.candidate.path.resolve() for entry in entries}
    found: list[tuple[Path, Size]] = []
    for path in sorted(marks.unlabeled - seen):
        size = image_size(path) if path.is_file() and path.suffix.lower() in EXTENSIONS else None
        if size is not None:
            found.append((path, size))
    return found


def _load(file: Path) -> dict[str, Any] | None:
    """Read a manifest of this app.

    Args:
        file: the ``manifest.json``.

    Returns:
        Its object, or None when it is missing, too large, not JSON or not a manifest of this app.
    """
    try:
        if not file.is_file() or file.stat().st_size > MANIFEST_MAX:
            return None
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return None
    return data if isinstance(data, dict) and "format_version" in data else None


def _paths(root: Path, listed: object) -> frozenset[Path]:
    """Resolve the images a manifest lists.

    Args:
        root: the export folder.
        listed: the value of the key: a list of paths relative to the folder, with ``/``.

    Returns:
        The files, resolved; a path that is absolute or leaves the folder is left out.
    """
    if not isinstance(listed, list):
        return frozenset()
    found: set[Path] = set()
    for item in listed:
        if not isinstance(item, str) or "\\" in item:
            continue
        relative = PurePosixPath(item)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            continue
        found.add((root / relative).resolve())
    return frozenset(found)
