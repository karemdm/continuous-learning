"""Bring a project of the two old segmentation types to the one ``segmentation`` type, once, when it is read.

Up to v0.4.1 a project could have ``instance_segmentation`` and ``semantic_segmentation``. Both are now one
annotation type, ``segmentation``: the label is always one object per polygon or mask, and instance or
semantic is the output of the model. Reading a ``project.json`` that still names an old type migrates the
project on disk:

- each label file with a block of an old type gets one ``segmentation`` block (``merged_label``);
- the saved label indexes of the old types are removed (the index of ``segmentation`` is built again);
- ``project.json`` is written last, with ``segmentation`` where the first old type was and the classes moved.

When a project has only one of the old types its block, classes and objects move as they are. When it has
both, the classes are joined by name (ignoring case): a class of the semantic type with the name of a class
of the instance type becomes that class, the others keep their id. The objects of both blocks are kept (an
object of the semantic block whose id is taken gets the next free one) and the merge is written to
``project.log``.

Every step can run again: a label file already migrated has no old block, so a migration stopped in the middle
ends on the next read. This module works on the JSON of the files only, so it needs neither the project store
nor the label store.
"""

import logging
import re
import unicodedata
from collections.abc import Mapping, Sequence
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import JsonObject, Migration, read_json, write_json
from continuous_learning.core.workspace import now_iso

LOGGER = logging.getLogger(__name__)

SEGMENTATION = "segmentation"
INSTANCE_SEGMENTATION = "instance_segmentation"
SEMANTIC_SEGMENTATION = "semantic_segmentation"
# The old segmentation types, in the order their objects are kept
OLD_TYPES: tuple[str, ...] = (INSTANCE_SEGMENTATION, SEMANTIC_SEGMENTATION)
# The names the label store uses (``labels.py``), repeated here so this module does not need it
LABELS_FOLDER = "labels"
LABEL_SUFFIX = ".json"
LABEL_FORMAT_VERSION = 2
LABEL_NAME = re.compile(r"^[0-9a-f]+\.json$")  # ``<image id>.json``; the other files are not labels
TYPES_KEY = "types"
LOG_FILE = "project.log"
ID_PREFIX = "o"
LABELED = "labeled"
UNLABELED = "unlabeled"


def needs_merge(data: JsonObject) -> bool:
    """Tell whether the content of a ``project.json`` still names an old segmentation type.

    Args:
        data: the content of the file, at the current format version.

    Returns:
        True when its ``types`` has ``instance_segmentation`` or ``semantic_segmentation``.
    """
    types = data.get("types", [])
    return isinstance(types, list) and any(item in OLD_TYPES for item in types)


def name_key(text: str) -> str:
    """Give the key two class names are compared with: NFC and case folded.

    Args:
        text: the class name.

    Returns:
        The key.
    """
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).casefold())


def same_shape(data: JsonObject) -> JsonObject:
    """Bring a label file of format 1 to format 2: format 2 only adds the optional ``types``.

    Args:
        data: the content of format 1.

    Returns:
        The same content.
    """
    return data


LABEL_MIGRATIONS: dict[int, Migration] = {1: same_shape}


def class_map(classes: Sequence[JsonObject]) -> dict[str, str]:
    """Give the class id each class of an old segmentation type becomes.

    Args:
        classes: every class of the ``project.json``.

    Returns:
        For each class of an old type, the id it keeps or, for a semantic class with the name of an instance
        class, the id of that class.
    """
    by_name = {
        name_key(str(item["name"])): str(item["id"]) for item in classes if item.get("type") == OLD_TYPES[0]
    }
    mapping: dict[str, str] = {}
    for item in classes:
        if item.get("type") in OLD_TYPES:
            class_id = str(item["id"])
            mapping[class_id] = by_name.get(name_key(str(item["name"])), class_id)
    return mapping


def merged_project(data: JsonObject) -> JsonObject:
    """Give the content of a ``project.json`` with the old segmentation types made one.

    Args:
        data: the content, with at least one old type.

    Returns:
        A new content: ``segmentation`` where the first old type was in ``types``, the classes of the old
        types moved to it (the semantic classes joined to an instance class of the same name dropped).
    """
    mapping = class_map(data.get("classes", []))
    types: list[str] = []
    for item in data["types"]:
        name = SEGMENTATION if item in OLD_TYPES else str(item)
        if name not in types:
            types.append(name)
    classes: list[JsonObject] = []
    for item in data.get("classes", []):
        if item.get("type") not in OLD_TYPES:
            classes.append(item)
        elif mapping[str(item["id"])] == str(item["id"]):
            classes.append({**item, "type": SEGMENTATION})
    return {**data, "types": types, "classes": classes}


def joined_classes(data: JsonObject) -> list[tuple[str, str]]:
    """List the semantic classes that become an instance class of the same name.

    Args:
        data: the content of the ``project.json`` before the merge.

    Returns:
        ``(name, kept id)`` of each joined class, in the order of the file.
    """
    mapping = class_map(data.get("classes", []))
    return [
        (str(item["name"]), mapping[str(item["id"])])
        for item in data.get("classes", [])
        if item.get("type") == SEMANTIC_SEGMENTATION and mapping[str(item["id"])] != str(item["id"])
    ]


def mapped(item: JsonObject, mapping: Mapping[str, str]) -> JsonObject:
    """Give an object or a suggestion with its class moved by the class map.

    Args:
        item: the stored object (or suggestion), with a ``class``.
        mapping: the class map of the merge.

    Returns:
        A copy with the new class id (the same item when it has no class to move).
    """
    class_id = item.get("class")
    if not isinstance(class_id, str) or class_id not in mapping:
        return item
    return {**item, "class": mapping[class_id]}


def next_free(taken: set[str]) -> str:
    """Give the next free object id.

    Args:
        taken: the ids already used in the block.

    Returns:
        ``o<n>`` with ``n`` one more than the largest number taken.
    """
    numbers = [int(item[1:]) for item in taken if item.startswith(ID_PREFIX) and item[1:].isdigit()]
    return f"{ID_PREFIX}{max(numbers, default=0) + 1}"


def joined_objects(first: Sequence[JsonObject], second: Sequence[JsonObject]) -> list[JsonObject]:
    """Put the objects of two blocks in one list, giving an object of the second a free id when needed.

    Args:
        first: the objects of the first block (kept as they are).
        second: the objects of the second block.

    Returns:
        The objects of both, the first ones first.
    """
    taken = {str(item.get("id")) for item in first}
    objects = list(first)
    for item in second:
        object_id = str(item.get("id"))
        if object_id in taken:
            object_id = next_free(taken)
            item = {**item, "id": object_id}
        taken.add(object_id)
        objects.append(item)
    return objects


def moved_block(block: JsonObject, mapping: Mapping[str, str]) -> JsonObject:
    """Give a block of an old type with every class id moved by the class map.

    Args:
        block: the block of the label file.
        mapping: the class map of the merge.

    Returns:
        A copy of the block.
    """
    moved = dict(block)
    for key in ("objects", "suggestions", "rejected_suggestions"):
        moved[key] = [mapped(item, mapping) for item in block.get(key, [])]
    if "absent" in block:
        moved["absent"] = list(dict.fromkeys(mapping.get(str(item), str(item)) for item in block["absent"]))
    reference = block.get("reference")
    if isinstance(reference, dict) and "objects" in reference:
        moved["reference"] = {
            **reference,
            "objects": [mapped(item, mapping) for item in reference["objects"]],
        }
    return moved


def later(first: object, second: object) -> object:
    """Give the ``updated`` of two blocks that is the latest.

    Args:
        first: the ``updated`` of the first block, or None.
        second: the ``updated`` of the second block, or None.

    Returns:
        The one with the latest ``at`` (the one that exists when only one does).
    """
    if not isinstance(first, dict):
        return second
    if not isinstance(second, dict):
        return first
    return second if str(second.get("at", "")) > str(first.get("at", "")) else first


def joined_blocks(first: JsonObject, second: JsonObject) -> JsonObject:
    """Make one block of the blocks of both old types (already moved by the class map).

    The objects of both are kept; ``rev`` grows past both, so a write that saw either is a conflict;
    ``complete`` holds only when both blocks were complete; ``absent`` keeps the classes marked in either that
    have no object; the reference and the history of the first block win, the second's are used when the first
    has none.

    Args:
        first: the block of ``instance_segmentation``.
        second: the block of ``semantic_segmentation``.

    Returns:
        The block of ``segmentation``.
    """
    objects = joined_objects(first.get("objects", []), second.get("objects", []))
    block: JsonObject = {
        "rev": max(int(first.get("rev", 0)), int(second.get("rev", 0))) + 1,
        "state": LABELED
        if objects or first.get("image_classes") or second.get("image_classes")
        else UNLABELED,
        "image_classes": [*first.get("image_classes", []), *second.get("image_classes", [])],
        "objects": objects,
        "suggestions": [*first.get("suggestions", []), *second.get("suggestions", [])],
        "rejected_suggestions": [
            *first.get("rejected_suggestions", []),
            *second.get("rejected_suggestions", []),
        ],
    }
    updated = later(first.get("updated"), second.get("updated"))
    if updated is not None:
        block["updated"] = updated
    for key in ("reference", "history"):
        value = first.get(key, second.get(key))
        if value:
            block[key] = value
    if first.get("complete") and second.get("complete"):
        block["complete"] = True
    drawn = {str(item.get("class")) for item in objects}
    marked = dict.fromkeys([*first.get("absent", []), *second.get("absent", [])])
    absent = [item for item in marked if item not in drawn]
    if absent:
        block["absent"] = absent
    return block


def merged_label(data: JsonObject, mapping: Mapping[str, str]) -> JsonObject | None:
    """Give the content of a label file with the blocks of the old types made one ``segmentation`` block.

    Args:
        data: the content of the label file.
        mapping: the class map of the merge.

    Returns:
        The new content, or None when the file has no block of an old type.
    """
    blocks = data.get(TYPES_KEY)
    if not isinstance(blocks, dict) or not any(name in blocks for name in OLD_TYPES):
        return None
    found = [moved_block(blocks[name], mapping) for name in OLD_TYPES if name in blocks]
    block = found[0] if len(found) == 1 else joined_blocks(found[0], found[1])
    others = {name: value for name, value in blocks.items() if name not in OLD_TYPES}
    others[SEGMENTATION] = block
    return {**data, TYPES_KEY: others}


def append_log(project_dir: Path, lines: Sequence[str]) -> None:
    """Add lines to the log of a project, each with the time.

    Args:
        project_dir: the folder of the project.
        lines: the lines to add.
    """
    stamp = now_iso()
    with (project_dir / LOG_FILE).open("a", encoding="utf-8", newline="\n") as handle:
        handle.writelines(f"{stamp} {line}\n" for line in lines)


def log_lines(data: JsonObject, merged: int) -> list[str]:
    """Write what the migration did, for the log of the project.

    Args:
        data: the content of the ``project.json`` before the merge.
        merged: the number of label files that had both old blocks.

    Returns:
        The lines of the log.
    """
    old = [item for item in data["types"] if item in OLD_TYPES]
    lines = [f"segmentation: the annotation types {', '.join(old)} are now one type, segmentation"]
    if len(old) > 1:
        joined = joined_classes(data)
        names = ", ".join(f"{name} ({class_id})" for name, class_id in joined) or "none"
        lines.append(f"segmentation: classes joined by name: {names}")
        lines.append(f"segmentation: images with objects of both types kept together: {merged}")
    return lines


def migrate(project_dir: Path, data: JsonObject) -> JsonObject:
    """Migrate a project on disk to the one segmentation type and give its new ``project.json``.

    The caller holds the lock of the project and writes the returned content to ``project.json``, which must
    be the last step.

    Args:
        project_dir: the folder of the project.
        data: the content of its ``project.json``, with at least one old type.

    Returns:
        The new content of ``project.json``.
    """
    mapping = class_map(data.get("classes", []))
    labels_dir = project_dir / LABELS_FOLDER
    both = 0
    paths = sorted(labels_dir.glob(f"*{LABEL_SUFFIX}")) if labels_dir.is_dir() else []
    for path in paths:
        if not LABEL_NAME.match(path.name):
            continue
        try:
            content = read_json(path, LABEL_FORMAT_VERSION, LABEL_MIGRATIONS)
        except AppError as error:  # a damaged label stays as it is; the label store reports it
            LOGGER.warning("label %s not migrated: %s", path, error.code)
            continue
        new = merged_label(content, mapping)
        if new is None:
            continue
        blocks = content[TYPES_KEY]
        both += 1 if all(name in blocks for name in OLD_TYPES) else 0
        write_json(path, new)
    for name in (*OLD_TYPES, SEGMENTATION):
        (project_dir / f"labels.{name}.index.json").unlink(missing_ok=True)
    lines = log_lines(data, both)
    append_log(project_dir, lines)
    for line in lines:
        LOGGER.info("project %s: %s", project_dir.name, line)
    return merged_project(data)
