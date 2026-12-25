"""Writing the files of an export: copying, rollback and the label files of each format."""

import csv
import errno
import shutil
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from continuous_learning.core.errors_data import (
    ExportFolderNotEmpty,
    ExportFolderNotWritable,
    ExportParentNotFound,
    FolderNotFound,
)
from continuous_learning.core.errors_projects import DamagedFile, DiskFull, WriteFailed
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.core.system_folders import absolute_path, ensure_outside_workspace
from continuous_learning.data.export.plan import (
    CSV_COLUMNS,
    MASKS_FOLDER,
    REFERENCE_COLUMNS,
    SHARING_VIOLATION,
    TAGS_COLUMN,
    TAGS_SEPARATOR,
    ExportItem,
    ExportPlan,
    Namer,
    safe_name,
)
from continuous_learning.data.export.upright import upright_bytes
from continuous_learning.data.formats import boxes as box_formats
from continuous_learning.data.formats import coco, cvat, labelme, masks, voc, yolo
from continuous_learning.data.formats import shapes as shape_formats
from continuous_learning.data.importing.classification.labeled_names import NONE_NAME
from continuous_learning.labeling.classes.label_index import LIST_SEPARATOR
from continuous_learning.projects.image_records import CHUNK


@dataclass
class Written:
    """What the job created, so that a cancel or a failure can remove exactly that.

    Attributes:
        root: the export folder.
        root_is_new: True when the job created ``root`` (it is removed again on a rollback).
        files: the files written, in order.
        folders: the folders created, in order.
    """

    root: Path
    root_is_new: bool
    files: list[Path] = field(default_factory=list)
    folders: list[Path] = field(default_factory=list)


def check_export_folder(path: str, workspace_root: Path) -> Path:
    """Validate the folder chosen for an export: new or empty, outside the workspace.

    Args:
        path: the folder as typed (``~`` is expanded), a full path.
        workspace_root: the folder of the workspace.

    Returns:
        The absolute folder.

    Raises:
        FolderNotAbsolute: if it is not a full path.
        ExportFolderInsideWorkspace: if it is the workspace or inside it.
        FolderNotFound: if it is a file.
        ExportParentNotFound: if it does not exist and the folder above it does not either.
        ExportFolderNotEmpty: if it exists and has anything in it.
        ExportFolderNotWritable: if this program is not allowed to create it (or to write in it).
    """
    folder = absolute_path(path).resolve()
    ensure_outside_workspace(folder, workspace_root, path)
    if folder.exists():
        if not folder.is_dir():
            raise FolderNotFound(path)
        if any(folder.iterdir()):
            raise ExportFolderNotEmpty(path)
    elif not folder.parent.is_dir():
        raise ExportParentNotFound(path, str(folder.parent))
    _probe_writable(folder, path)
    return folder


def _probe_writable(folder: Path, typed: str) -> None:
    """Check that the folder can be created (or written in) now, so a refusal is told before the job.

    Args:
        folder: the resolved export folder (new or empty).
        typed: the folder as the person typed it, for the error.

    Raises:
        ExportFolderNotWritable: if the system answers with a permission error.
    """
    try:
        if folder.exists():
            with tempfile.TemporaryFile(dir=folder):
                pass
        else:
            folder.mkdir()
            folder.rmdir()
    except PermissionError as error:
        raise ExportFolderNotWritable(typed) from error
    except OSError:
        return  # another cause (no space, a lock): the job reports it with its own code


def write_error(target: Path, error: OSError) -> DiskFull | ExportFolderNotWritable | WriteFailed:
    """Choose the error for a failed write.

    Args:
        target: the file or folder being written.
        error: what the system raised.

    Returns:
        ``DiskFull`` for a full disk, ``ExportFolderNotWritable`` for a permission error (access denied), and
        ``WriteFailed`` for anything else, including a file another program has open (sharing violation).
    """
    if error.errno == errno.ENOSPC:
        return DiskFull(target)
    if isinstance(error, PermissionError) and getattr(error, "winerror", None) != SHARING_VIOLATION:
        return ExportFolderNotWritable(str(target))
    return WriteFailed(target)


def _make_folder(written: Written, folder: Path) -> None:
    """Create a folder inside the export (and the missing ones above it) and remember what was created.

    Args:
        written: what the job has created.
        folder: the folder to make.
    """
    chain: list[Path] = []
    current = folder
    while current != written.root and not current.exists():
        chain.append(current)
        current = current.parent
    for item in reversed(chain):
        item.mkdir()
        written.folders.append(item)


def _copy_file(written: Written, source: Path, target: Path, upright: bool = False) -> None:
    """Copy a file into the export, never over an existing file.

    Args:
        written: what the job has created.
        source: the file to read.
        target: the file to create.
        upright: True for a picture: one with an EXIF turn is written turned upright, without the tag, so its
            pixels match the annotations (which are in the orientation shown).

    Raises:
        DamagedFile: if the source is missing from the store.
        DiskFull: if the disk has no space left.
        ExportFolderNotWritable: if this program may not write there (permissions).
        WriteFailed: if the target cannot be written.
    """
    if not source.is_file():
        raise DamagedFile(source)
    turned = upright_bytes(source) if upright else None
    if turned is not None:
        write_bytes(written, target, turned)
        return
    try:
        _make_folder(written, target.parent)
        with source.open("rb") as reader, target.open("xb") as writer:
            written.files.append(target)
            shutil.copyfileobj(reader, writer, CHUNK)
    except OSError as error:
        raise write_error(target, error) from error


def roll_back(written: Written) -> None:
    """Remove what the job created: its files, its folders (deepest first) and the export folder if new.

    Args:
        written: what the job has created.
    """
    for file in reversed(written.files):
        file.unlink(missing_ok=True)
    for folder in reversed(written.folders):
        try:
            folder.rmdir()
        except OSError:
            continue  # something else put a file there: leave it
    if written.root_is_new:
        try:
            written.root.rmdir()
        except OSError:
            return


def write_csv(
    path: Path, rows: Sequence[Sequence[str]], with_reference: bool = False, with_tags: bool = False
) -> None:
    """Write ``labels.csv`` (UTF-8 with a BOM) without overwriting.

    Args:
        path: the file to create.
        rows: the data rows (the header is written first).
        with_reference: True to add the columns of the class kept to measure (id and name).
        with_tags: True to add the column of the tags (after the reference columns, when there are).
    """
    header = [
        *CSV_COLUMNS,
        *(REFERENCE_COLUMNS if with_reference else ()),
        *([TAGS_COLUMN] if with_tags else []),
    ]
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def copy_all(
    plan: ExportPlan, written: Written, context: JobContext
) -> tuple[list[ExportItem], int, list[JsonObject], bool]:
    """Copy the images and masks of the plan.

    Args:
        plan: the plan.
        written: what the job has created.
        context: the context of the job.

    Returns:
        The items that were copied, the masks copied, the images that could not be copied (name and code) and
        True when the job was cancelled.
    """
    copied: list[ExportItem] = []
    failed: list[JsonObject] = []
    masks = 0
    total = len(plan.items)
    context.progress(0, total)
    for done, item in enumerate(plan.items, 1):
        if context.cancelled():
            return copied, masks, failed, True
        start = len(written.files)
        try:
            _copy_file(written, item.image.source, written.root / item.image.target, upright=True)
            for part in item.masks:
                _copy_file(written, part.source, written.root / part.target)
        except DamagedFile as error:  # a file of the store is gone: leave this image out, whole
            for partial_file in written.files[start:]:
                partial_file.unlink(missing_ok=True)
            del written.files[start:]
            failed.append({"name": item.record.name, "code": error.code, "params": error.public_params})
        else:
            copied.append(item)
            masks += len(item.masks)
        context.progress(done, total)
    return copied, masks, failed, False


def write_text(written: Written, target: Path, content: str) -> None:
    """Write a text file of the export (UTF-8, never over an existing file) and remember it.

    Args:
        written: what the job has created.
        target: the file to create.
        content: its text.

    Raises:
        DiskFull: if the disk has no space left.
        ExportFolderNotWritable: if this program may not write there (permissions).
        WriteFailed: if the target cannot be written.
    """
    try:
        _make_folder(written, target.parent)
        with target.open("x", encoding="utf-8", newline="\n") as handle:
            written.files.append(target)
            handle.write(content)
    except OSError as error:
        raise write_error(target, error) from error


def write_bytes(written: Written, target: Path, content: bytes) -> None:
    """Write a binary file of the export (never over an existing file) and remember it.

    Args:
        written: what the job has created.
        target: the file to create.
        content: its bytes.

    Raises:
        DiskFull: if the disk has no space left.
        ExportFolderNotWritable: if this program may not write there (permissions).
        WriteFailed: if the target cannot be written.
    """
    try:
        _make_folder(written, target.parent)
        with target.open("xb") as handle:
            written.files.append(target)
            handle.write(content)
    except OSError as error:
        raise write_error(target, error) from error


def write_boxes(plan: ExportPlan, copied: Sequence[ExportItem], written: Written) -> None:
    """Write the annotation files of an export of boxes.

    Args:
        plan: the plan (its options say the format).
        copied: the items that were copied (the images left out are not listed).
        written: what the job has created.

    Raises:
        DiskFull: if the disk has no space left.
        ExportFolderNotWritable: if this program may not write there (permissions).
        WriteFailed: if a file cannot be written.
    """
    classes = plan.project.classes_of(plan.options.annotation_type)
    root = written.root
    if plan.options.format == box_formats.CVAT:
        pictures = box_images(copied)
        text = cvat.cvat_boxes_text(pictures, classes, plan.project.name, utc_now())
        write_text(written, root / box_formats.CVAT_FILE, text)
        return
    if plan.options.format == box_formats.VOC:
        for picture in box_images(copied):
            document = voc.voc_text(picture, classes)
            if document is not None:
                write_text(written, root / voc.voc_path(picture), document)
        return
    if plan.options.format == box_formats.LABELME:
        for picture in box_images(copied):
            document = labelme.labelme_boxes_text(picture, classes)
            if document is not None:
                write_text(written, root / labelme.labelme_path(picture), document)
        return
    write_box_labels(plan, copied, written, root)
    if plan.options.format == box_formats.YOLO:
        write_text(written, root / box_formats.YOLO_CLASSES, yolo.yolo_classes(classes))
        write_text(written, root / box_formats.YOLO_YAML, yolo.yolo_yaml(classes))


def box_images(copied: Sequence[ExportItem]) -> list[box_formats.BoxImage]:
    """Describe the copied images of an export of boxes for the format files.

    Args:
        copied: the items that were copied.

    Returns:
        One ``BoxImage`` per item, named by the file name of its image.
    """
    return [
        box_formats.BoxImage(
            item.image.target.name,
            item.record.width,
            item.record.height,
            item.boxes,
            item.labeled,
            item.complete,
            item.box_flags,
        )
        for item in copied
    ]


def write_box_labels(plan: ExportPlan, copied: Sequence[ExportItem], written: Written, root: Path) -> None:
    """Write the labels of the images of an export of boxes in COCO or YOLO, in one folder.

    Args:
        plan: the plan (its options say the format, ``coco`` or ``yolo``).
        copied: the items that were copied (the images left out are not listed).
        written: what the job has created.
        root: the folder their ``images/`` is in; ``annotations.json`` (COCO) or ``labels/`` (YOLO) goes
            there.

    Raises:
        DiskFull: if the disk has no space left.
        ExportFolderNotWritable: if this program may not write there (permissions).
        WriteFailed: if a file cannot be written.
    """
    classes = plan.project.classes_of(plan.options.annotation_type)
    pictures = box_images(copied)
    if plan.options.format == box_formats.COCO:
        text = coco.coco_boxes_text(pictures, classes, plan.project.name)
        write_text(written, root / box_formats.COCO_FILE, text)
        return
    for picture in pictures:
        label = yolo.yolo_boxes_label(picture)
        if label is not None:
            write_text(written, root / box_formats.label_path(picture), label)


def write_shapes(plan: ExportPlan, copied: Sequence[ExportItem], written: Written) -> JsonObject:
    """Write the annotation files of an export of polygons and masks.

    Args:
        plan: the plan (its options say the format).
        copied: the items that were copied (the images left out are not listed).
        written: what the job has created.

    Returns:
        What the format could not keep, only when above 0: ``overlapping`` (objects that lose pixels under a
        later one in the PNG of object ids) or ``multipart`` (masks that YOLO-seg writes as several lines).

    Raises:
        DamagedFile: if the file of a mask cannot be read.
        DiskFull: if the disk has no space left.
        ExportFolderNotWritable: if this program may not write there (permissions).
        WriteFailed: if a file cannot be written.
    """
    classes = plan.project.classes_of(plan.options.annotation_type)
    pictures = shape_images(copied)
    root = written.root
    if plan.options.format == shape_formats.COCO:
        text = coco.coco_shapes_text(pictures, classes, plan.project.name)
        write_text(written, root / shape_formats.COCO_FILE, text)
        return {}
    if plan.options.format == shape_formats.CVAT:
        text = cvat.cvat_shapes_text(pictures, classes, plan.project.name, utc_now())
        write_text(written, root / shape_formats.CVAT_FILE, text)
        return {}
    if plan.options.format == shape_formats.LABELME:
        for picture in pictures:
            document = labelme.labelme_shapes_text(picture, classes)
            if document is not None:
                write_text(written, root / labelme.labelme_path(picture), document)
        multipart = sum(shape_formats.multipart_count(picture) for picture in pictures)
        return {"multipart": multipart} if multipart else {}
    if plan.options.format in (shape_formats.MASKS, shape_formats.MASK_CLASSES):
        write_mask_pngs(plan, pictures, written, root)
        if plan.options.format == shape_formats.MASKS and plan.options.output == shape_formats.INSTANCE:
            overlapping = sum(shape_formats.overlap_count(picture) for picture in pictures)
            return {"overlapping": overlapping} if overlapping else {}
        return {}
    for picture in pictures:
        label = yolo.yolo_shapes_label(picture)
        if label is not None:
            write_text(written, root / box_formats.label_path(picture), label)
    write_text(written, root / box_formats.YOLO_CLASSES, yolo.yolo_classes(classes))
    write_text(written, root / box_formats.YOLO_YAML, yolo.yolo_yaml(classes))
    multipart = sum(shape_formats.multipart_count(picture) for picture in pictures)
    return {"multipart": multipart} if multipart else {}


def shape_images(copied: Sequence[ExportItem]) -> list[shape_formats.ShapeImage]:
    """Describe the copied images of an export of polygons and masks for the format files.

    Args:
        copied: the items that were copied.

    Returns:
        One ``ShapeImage`` per item, named by the file name of its image.
    """
    return [
        shape_formats.ShapeImage(
            item.image.target.name,
            item.record.width,
            item.record.height,
            item.shapes,
            item.labeled,
            item.complete,
        )
        for item in copied
    ]


def write_mask_pngs(
    plan: ExportPlan, pictures: Sequence[shape_formats.ShapeImage], written: Written, root: Path
) -> None:
    """Write the mask PNG files of an export of polygons and masks, and the files that explain them.

    Args:
        plan: the plan (its options say the format and the type).
        pictures: the images that were copied, with their shapes.
        written: what the job has created.
        root: the folder ``masks/``, ``classes.txt`` and ``instances.json`` go in.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
        DiskFull: if the disk has no space left.
        ExportFolderNotWritable: if this program may not write there (permissions).
        WriteFailed: if a file cannot be written.
    """
    classes = plan.project.classes_of(plan.options.annotation_type)
    namer = Namer()
    folders = [namer.unique(MASKS_FOLDER, safe_name(item.name, item.id)) for item in classes]
    instances: dict[str, list[str]] = {}
    for picture in pictures:
        if plan.options.format == shape_formats.MASK_CLASSES:
            for path, data in masks.binary_pngs(picture, folders):
                write_bytes(written, root / path, data)
        elif plan.options.output == shape_formats.SEMANTIC:
            found = masks.class_png(picture)
            if found is not None:
                write_bytes(written, root / found[0], found[1])
        else:
            made = masks.instance_png(picture)
            if made is not None:
                write_bytes(written, root / made[0], made[1])
                instances[made[0].as_posix()] = [classes[number].name for number in made[2]]
    write_text(written, root / shape_formats.CLASSES_FILE, masks.classes_text(classes))
    if instances:
        write_text(written, root / shape_formats.INSTANCES_FILE, masks.instances_text(instances))


def label_cells(
    plan: ExportPlan, item: ExportItem, with_reference: bool = False, with_tags: bool = False
) -> list[str]:
    """Give the class and provenance cells of a row of ``labels.csv``.

    Args:
        plan: the plan.
        item: the image.
        with_reference: True when the file has the columns of the class kept to measure.
        with_tags: True when the file has the column of the tags.

    Returns:
        ``class_id``, ``class_name`` and ``source`` (empty texts for an image without a class; the classes
        joined by ``;`` for an image with several; ``NONE_NAME`` for an image labelled with none), then the
        id and the name of the reference class (or classes, joined the same way; ``NONE_NAME`` for none of
        them; empty for an image without one) when the file has those columns, then the tags joined by ``;``
        (empty for an image without a tag) when the file has that column.
    """
    names = {entry.id: entry.name for entry in plan.project.classes}
    chosen = item.classes or (() if item.class_id is None else (item.class_id,))
    cells = (
        ["", "", ""]
        if not chosen
        else [
            LIST_SEPARATOR.join(chosen),
            LIST_SEPARATOR.join(names.get(class_id, "") for class_id in chosen),
            item.source or "",
        ]
    )
    if item.none_of_these:
        cells[:2] = [NONE_NAME, NONE_NAME]
    if with_reference:
        kept = item.reference_classes or (() if item.reference is None else (item.reference,))
        ids = LIST_SEPARATOR.join(kept)
        shown = LIST_SEPARATOR.join(names.get(class_id, "") for class_id in kept)
        cells.extend([NONE_NAME, NONE_NAME] if item.reference_none else [ids, shown])
    if with_tags:
        cells.append(TAGS_SEPARATOR.join(item.tags))
    return cells
