r"""The ``manifest.json`` of a training set export, readable without this app.

It is plain JSON that says how the set was made and lets anyone check that a copy of it is whole::

    format_version, kind ("training_set"), project (id, name), type (the annotation type), layout,
    split (seed, shares, stratify, group, measure),
    classes   [{id, name, folder, images: {train, val, test}}] in the order of the classes of the type,
    parts     {train|val|test: {folder, images, unlabeled, files, sha256}},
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
from continuous_learning.data.export.plan import FORMAT_VERSION, ExportItem
from continuous_learning.data.export.split import PARTS, SplitOptions
from continuous_learning.projects.project_models import Project, ProjectClass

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
    project: Project, annotation_type: str, options: SplitOptions, copied: Sequence[ExportItem]
) -> JsonObject:
    """Build the ``manifest.json`` of a training set.

    Args:
        project: the project.
        annotation_type: the annotation type exported.
        options: the split options.
        copied: the items that were copied (an image that could not be copied is not counted).

    Returns:
        The JSON object (see the module).
    """
    return {
        "format_version": FORMAT_VERSION,
        "kind": KIND,
        "project": {"id": project.id, "name": project.name},
        "type": annotation_type,
        "layout": LAYOUT,
        "split": {
            "seed": options.seed,
            "shares": dict(zip(PARTS, options.shares, strict=True)),
            "stratify": options.stratify,
            "group": options.group,
            "measure": options.measure,
        },
        "classes": manifest_classes(project.classes_of(annotation_type), copied),
        "parts": {part: manifest_part(part, copied) for part in PARTS},
        "file_list_hash": FILE_LIST_HASH,
        "app_version": __version__,
    }


def manifest_classes(classes: Sequence[ProjectClass], copied: Sequence[ExportItem]) -> list[JsonObject]:
    """List the classes of the type with their folder and their images in each part.

    Args:
        classes: the classes of the type, in order.
        copied: the items that were copied.

    Returns:
        ``id``, ``name``, ``folder`` (the class folder inside each part; empty when no image of the class was
        exported) and ``images`` (by part) for each class of the type, in its order.
    """
    folders = {item.class_id: item.image.target.parts[1] for item in copied}
    found: list[JsonObject] = []
    for entry in classes:
        images = {part: 0 for part in PARTS}
        for item in copied:
            if item.class_id == entry.id:
                images[part_of(item)] += 1
        found.append(
            {"id": entry.id, "name": entry.name, "folder": folders.get(entry.id, ""), "images": images}
        )
    return found


def manifest_part(part: str, copied: Sequence[ExportItem]) -> JsonObject:
    """Describe one part of a training set.

    Args:
        part: the part.
        copied: the items that were copied.

    Returns:
        ``folder``, ``images``, ``unlabeled`` (images without a class), ``files`` (files in the folder) and
        ``sha256`` (of its file list, ``FILE_LIST_HASH``).
    """
    inside = [item for item in copied if part_of(item) == part]
    paths = [
        path.as_posix() for item in inside for path in (item.image.target, *(m.target for m in item.masks))
    ]
    return {
        "folder": part,
        "images": len(inside),
        "unlabeled": sum(1 for item in inside if item.class_id is None),
        "files": len(paths),
        "sha256": file_list_hash(paths),
    }
