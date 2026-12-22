r"""The ``manifest.json`` of a training set export, readable without this app.

It is plain JSON that says how the set was made and lets anyone check that a copy of it is whole::

    format_version, kind ("training_set"), project (id, name), type (the annotation type), layout
    ("folders", "csv" for several classes per image, "coco", "yolo" or "masks"), format (objects only),
    output (masks: "semantic" or "instance"),
    split (seed, shares, stratify, group, measure; for the data of a version: version, teaching, check,
           check_from ("version": the images it was measured on, or "now": the images kept to measure now,
           for a version made before they were kept) and missing),
    classes   [{id, name, images: {train, val, test}, folder | boxes | shapes}] in the order of the classes of
              the type (for boxes, the YOLO class number is the position, the COCO category id the position
              + 1; in a semantic mask the value of a class is its position + 1, 0 being the background;
              no folder with several classes per image),
    parts     {train|val|test: {folder, images, unlabeled, files, sha256}} (and none_of_these, the images
              labelled with none of the classes, with several classes per image),
    file_list_hash (how ``sha256`` is computed), app_version

``sha256`` is the hex SHA-256 of the paths of the files of the part, from the export folder with ``/``, sorted
by code point, each followed by a newline, in UTF-8. In Python::

    paths = sorted(p.relative_to(root).as_posix() for p in (root / "train").rglob("*") if p.is_file())
    hashlib.sha256("".join(f"{path}\n" for path in paths).encode()).hexdigest()

The manifest has no time and no absolute path, so the same seed and labels give the same bytes.
"""

import hashlib
from collections.abc import Iterable, Sequence

from continuous_learning import __version__
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.export.plan import CSV, FORMAT_VERSION, ExportItem, ExportOptions
from continuous_learning.data.export.split import PARTS, SplitOptions
from continuous_learning.labeling.classes.constants import SHAPE_TYPES
from continuous_learning.projects.project_models import CLASSIFICATION, Project, ProjectClass

KIND = "training_set"
LAYOUT = "folders"
FILE_LIST_HASH = (
    "sha256 of the paths of the files of the part (from the export folder, with /), sorted by code point, "
    "each followed by a newline, in UTF-8"
)


def file_list_hash(paths: Iterable[str]) -> str:
    """Hash the file list of a part.

    Args:
        paths: the paths of its files, from the export folder, with ``/`` (in any order).

    Returns:
        The hex SHA-256 of the sorted paths, each followed by a newline, in UTF-8.
    """
    return hashlib.sha256("".join(f"{path}\n" for path in sorted(paths)).encode()).hexdigest()


def part_of(item: ExportItem) -> str:
    """Give the part an item was written to.

    Args:
        item: the item (its target starts with the folder of its part).

    Returns:
        ``train``, ``val`` or ``test``.
    """
    return item.image.target.parts[0]


def build_training_manifest(
    project: Project,
    export: ExportOptions,
    options: SplitOptions,
    copied: Sequence[ExportItem],
    files: Sequence[str],
    source: JsonObject | None = None,
) -> JsonObject:
    """Build the ``manifest.json`` of a training set.

    Args:
        project: the project.
        export: the type and the format (``coco`` or ``yolo`` for boxes, ``masks`` with its ``output`` for
            polygons and masks, empty for class folders).
        options: the split options.
        copied: the items that were copied (an image that could not be copied is not counted).
        files: every file written so far, from the export folder, with ``/``.
        source: for the data of a version, the ``split`` of the manifest (the version and where its check
            images come from) instead of the split options.

    Returns:
        The JSON object (see the module).
    """
    annotation_type, export_format = export.annotation_type, export.format
    classes = project.classes_of(annotation_type)
    counted = "" if not export_format else objects_key(annotation_type)
    sets = project.multi_label and annotation_type == CLASSIFICATION
    return {
        "format_version": FORMAT_VERSION,
        "kind": KIND,
        "project": {"id": project.id, "name": project.name},
        "type": annotation_type,
        "layout": export_format or (CSV if sets else LAYOUT),
        **({"format": export_format} if export_format else {}),
        **({"output": export.output} if annotation_type in SHAPE_TYPES else {}),
        "split": dict(source)
        if source is not None
        else {
            "seed": options.seed,
            "shares": dict(zip(PARTS, options.shares, strict=True)),
            "stratify": options.stratify,
            "group": options.group,
            "measure": options.measure,
        },
        "classes": manifest_classes(classes, copied, counted, sets),
        "parts": {part: manifest_part(part, copied, classes, files, sets) for part in PARTS},
        "file_list_hash": FILE_LIST_HASH,
        "app_version": __version__,
    }


def classes_shown(item: ExportItem, classes: Sequence[ProjectClass]) -> set[str]:
    """Give the classes an image of the export shows.

    Args:
        item: the image.
        classes: the classes of the type, in order (the class numbers of its objects point into them).

    Returns:
        Its classes (every one, with several per image), or the classes of its objects (empty for an image
        with neither).
    """
    if item.classes:
        return set(item.classes)
    if item.class_id is not None:
        return {item.class_id}
    return {classes[number].id for number in item.class_numbers}


def objects_key(annotation_type: str) -> str:
    """Name what a class counts in a training set of objects.

    Args:
        annotation_type: the annotation type.

    Returns:
        ``shapes`` for polygons and masks, ``boxes`` for boxes.
    """
    return "shapes" if annotation_type in SHAPE_TYPES else "boxes"


def manifest_classes(
    classes: Sequence[ProjectClass], copied: Sequence[ExportItem], counted: str, sets: bool = False
) -> list[JsonObject]:
    """List the classes of the type with their images in each part.

    Args:
        classes: the classes of the type, in order (for boxes, the YOLO class number is the position and the
            COCO category id the position plus one).
        copied: the items that were copied.
        counted: ``boxes`` or ``shapes`` for an export of objects (each class counts them, and has no
            folder); empty for class folders.
        sets: True when the classes of each image are in a CSV (several per image): no class has a folder.

    Returns:
        ``id``, ``name`` and ``images`` (by part: the images that show the class) for each class of the type,
        in its order; then ``folder`` (the class folder inside each part, empty when no image of the class was
        exported) for class folders (not with ``sets``), or ``boxes`` or ``shapes`` (by part) for objects.
    """
    folders = {item.class_id: item.image.target.parts[1] for item in copied if not counted}
    found: list[JsonObject] = []
    for number, entry in enumerate(classes):
        images = {part: 0 for part in PARTS}
        boxes = {part: 0 for part in PARTS}
        for item in copied:
            if entry.id in classes_shown(item, classes):
                images[part_of(item)] += 1
            boxes[part_of(item)] += item.class_numbers.count(number)
        data: JsonObject = {"id": entry.id, "name": entry.name, "images": images}
        if counted:
            data[counted] = boxes
        elif not sets:
            data["folder"] = folders.get(entry.id, "")
        found.append(data)
    return found


def manifest_part(
    part: str,
    copied: Sequence[ExportItem],
    classes: Sequence[ProjectClass],
    files: Sequence[str],
    sets: bool = False,
) -> JsonObject:
    """Describe one part of a training set.

    Args:
        part: the part.
        copied: the items that were copied.
        classes: the classes of the type, in order.
        files: every file written, from the export folder, with ``/``.
        sets: True when the classes of each image are in a CSV (several per image).

    Returns:
        ``folder``, ``images``, ``unlabeled`` (images without a class or an object; with ``sets``,
        ``none_of_these`` counts the images labelled with none of the classes apart), ``files`` (the files in
        the folder of the part: images and, for boxes, their label files) and ``sha256`` (of that file list,
        ``FILE_LIST_HASH``).
    """
    inside = [item for item in copied if part_of(item) == part]
    paths = [path for path in files if path.split("/", 1)[0] == part]
    none = sum(1 for item in inside if item.none_of_these)
    return {
        "folder": part,
        "images": len(inside),
        "unlabeled": sum(1 for item in inside if not classes_shown(item, classes)) - none,
        **({"none_of_these": none} if sets else {}),
        "files": len(paths),
        "sha256": file_list_hash(paths),
    }
