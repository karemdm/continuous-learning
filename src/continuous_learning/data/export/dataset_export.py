"""Export a project as a labelled dataset: class folders (ImageFolder) or a flat folder with a CSV.

The export is a job that copies the originals of the store to a folder the person names. The folder must be
new or empty and is never written into otherwise: nothing is overwritten, ever, and a cancel or a failure
removes everything the job created (a partial dataset would look like a complete one).

Layouts (``folders`` and ``csv``); both write ``labels.csv`` and ``manifest.json`` at the top::

    <out>/images/<class name>/<file>      folders: one folder per class, ``_unlabeled`` for images with none
    <out>/images/<file>                   csv: every image in one folder
    <out>/masks/<class name>/<file>       the masks, when asked: the same tree as the images, the name of the
                                          image with the extension of the mask (so a re-import pairs them)
    <out>/labels.csv                      image_id,file,class_id,class_name,source (UTF-8 with a BOM, which
                                          Excel needs for accents; this app reads it with or without), and
                                          reference_class (the class kept to measure) when an image has one
    <out>/manifest.json                   format_version, project, type (the annotation type), classes
                                          with colours, counts, scope, tasks (name, images per job and the
                                          number of exported images of each), app version and export time

Files keep the name they were imported with (a name that cannot be a file name on Windows is made safe, and a
name whose extension does not match the real format gets the real one); two files with the same name in a
folder get ``_2``, ``_3``... The ``file`` column is the path of the image from the folder, with ``/``. The
images exported are fixed when the export is queued (what the person saw when pressing Export). The classes
and labels are those of one annotation type of the project (``classification`` by default), which must label
the class of the whole image. An export can be limited to one task of the project (``ExportOptions.task``).

**Boxes.** An annotation type of boxes (``detection``) is exported as COCO, YOLO or CVAT XML
(``ExportOptions.format``, ``box_formats.py`` writes the files). The images go flat in ``images/`` (for YOLO
their stems are unique, because the label file is named after the stem), the annotation files replace
``labels.csv`` and ``manifest.json`` is written as always, with the format and the boxes per class::

    <out>/images/<file>
    <out>/annotations.json                coco
    <out>/labels/<stem>.txt, classes.txt, data.yaml     yolo (an empty label file is an image marked complete)
    <out>/annotations.xml                 cvat

Only the boxes of the label are exported, never the reference boxes kept to measure, unless
``ExportOptions.include_reference`` asks for them: the images kept to measure then leave with the boxes the
import gave them, so a dataset can leave the app whole (#692). The formats read back by the import give the
same boxes (tested for the three).

**Polygons and masks** (``segmentation``) go the same way with the formats of ``shape_formats.py``, for the
output chosen: ``instance`` (each object) writes COCO, YOLO-seg, CVAT XML or mask PNG (``masks``:
``masks/<stem>.png`` with the id of the object of each pixel, ``classes.txt`` and ``instances.json``);
``semantic`` (the class of each pixel, the later object winning where two overlap) writes mask PNG
(``masks/<stem>.png`` with the class of each pixel and ``classes.txt``) or ``mask_classes``
(``masks/<class>/<stem>.png``, one binary PNG per class).
"""

import csv
import errno
import re
import shutil
import tempfile
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path, PurePosixPath, PureWindowsPath

from continuous_learning import __version__
from continuous_learning.core.errors import (
    BoxFormatUnknown,
    DamagedFile,
    DiskFull,
    ExportFolderInsideWorkspace,
    ExportFolderNotEmpty,
    ExportFolderNotWritable,
    ExportOutputFormat,
    ExportParentNotFound,
    FolderNotFound,
    NothingToExport,
    WriteFailed,
)
from continuous_learning.core.scheduler import Job, JobContext, Scheduler
from continuous_learning.core.storage import JsonObject, write_json
from continuous_learning.core.workspace import now_iso
from continuous_learning.data.formats import box_formats, shape_formats
from continuous_learning.data.importing.labeled_import import UNLABELED_NAME
from continuous_learning.data.media.images import CHUNK, EXTENSIONS, ImageRecord, Images
from continuous_learning.labeling.classes.constants import BOX_TYPES, SHAPE_TYPES, LabelState
from continuous_learning.labeling.classes.filters import (
    ensure_box_type,
    ensure_image_class_type,
    ensure_shape_type,
)
from continuous_learning.labeling.classes.label_index import BOX_REFERENCE
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.mask_files import resolve
from continuous_learning.labeling.shapes.shapes import MASK, POLYGON, polygon_of
from continuous_learning.projects.projects import (
    CLASSIFICATION,
    Project,
    ProjectClass,
    require_type,
)
from continuous_learning.projects.tasks import Tasks

EXPORT_DATASET = "export_dataset"
FORMAT_VERSION = 1
FOLDERS = "folders"
CSV = "csv"
LAYOUTS: tuple[str, ...] = (FOLDERS, CSV)
ALL = "all"
LABELED = "labeled"
SELECTED = "selected"
SCOPES: tuple[str, ...] = (ALL, LABELED, SELECTED)
IMAGES_FOLDER = "images"
MASKS_FOLDER = "masks"
UNLABELED_FOLDER = UNLABELED_NAME
CSV_FILE = "labels.csv"
MANIFEST_FILE = "manifest.json"
BOX_FILES: dict[str, str] = {
    box_formats.COCO: box_formats.COCO_FILE,
    box_formats.YOLO: box_formats.YOLO_LABELS,
    box_formats.CVAT: box_formats.CVAT_FILE,
}
SHAPE_FILES: dict[str, str] = {
    shape_formats.COCO: shape_formats.COCO_FILE,
    shape_formats.YOLO: box_formats.YOLO_LABELS,
    shape_formats.CVAT: shape_formats.CVAT_FILE,
    shape_formats.MASKS: shape_formats.MASKS_FOLDER,
    shape_formats.MASK_CLASSES: shape_formats.MASKS_FOLDER,
}
CSV_COLUMNS: tuple[str, ...] = ("image_id", "file", "class_id", "class_name", "source")
REFERENCE_COLUMN = "reference_class"  # added to the CSV when an image has a class kept to measure
FAILED_KEPT = 200  # images that could not be copied listed in the result; the count covers all
NAME_LIMIT = 120  # characters of a class folder or of a file stem
BUSY_REASON = "export"
SHARING_VIOLATION = 32  # the Windows error of a file another program has open
INVALID_CHARACTERS = re.compile(
    r'[<>:"/\\|?*\x00-\x1f\x7f-\x9f\u00ad\u200b-\u200f\u2028-\u202e\u2060-\u2069\ufeff]'
)  # forbidden by Windows, control, text-direction and zero-width characters
RESERVED_NAMES = frozenset(
    {"con", "prn", "aux", "nul", *(f"com{n}" for n in range(1, 10)), *(f"lpt{n}" for n in range(1, 10))}
)
SAME_FORMAT: dict[str, frozenset[str]] = {
    ".jpg": frozenset({".jpg", ".jpeg"}),
    ".tiff": frozenset({".tif", ".tiff"}),
}


@dataclass(frozen=True)
class ExportOptions:
    """What to export and how.

    Attributes:
        scope: ``all`` images, only the ``labeled`` ones or the ``selected`` ids.
        layout: ``folders`` (a folder per class) or ``csv`` (one folder of images).
        include_masks: also copy the segmentation masks kept with the images.
        ids: the image ids of ``selected`` (ignored for the other scopes; ids the project lacks are skipped).
        annotation_type: the annotation type whose classes and labels are exported.
        task: when given, only the images of this task (the scope applies inside it).
        format: for a type of boxes, ``coco``, ``yolo`` or ``cvat`` (``box_formats.py``); empty for classes.
        output: for polygons and masks, what the files describe: ``instance`` (each object) or ``semantic``
            (the class of each pixel).
        include_reference: also export the boxes an import kept to measure (the reference of a type of
            boxes), so a dataset leaves the app whole; an image whose label has boxes keeps them.
    """

    scope: str = ALL
    layout: str = FOLDERS
    include_masks: bool = False
    ids: tuple[str, ...] = ()
    annotation_type: str = CLASSIFICATION
    task: int | None = None
    format: str = ""
    output: str = shape_formats.INSTANCE
    include_reference: bool = False


@dataclass(frozen=True)
class ExportTask:
    """A task the exported images come from, for the manifest.

    Attributes:
        id: the task id.
        name: the task name.
        job_size: images per job of the task, or None for one job.
    """

    id: int
    name: str
    job_size: int | None


@dataclass(frozen=True)
class ExportFile:
    """One file to copy.

    Attributes:
        source: the file in the store.
        target: the path inside the export folder, with ``/``.
    """

    source: Path
    target: PurePosixPath


@dataclass(frozen=True)
class ExportItem:
    """One image of the export with its label and its masks.

    Attributes:
        record: the image.
        class_id: its class id, or None.
        source: the provenance of its label, or None.
        reference: the id of the class kept to measure for it (a reference label), or None.
        image: where its original goes.
        masks: where its masks go.
        task: the id of its task, or None.
        boxes: its boxes as ``(class number, bbox)`` (annotation types of boxes only).
        labeled: True when an image of a type of boxes or shapes has a label (an object, ``complete`` or
            ``absent``).
        complete: True when every object of the image is drawn (boxes and shapes only).
        shapes: its polygons and masks (annotation types of segmentation only).
    """

    record: ImageRecord
    class_id: str | None
    source: str | None
    image: ExportFile
    masks: tuple[ExportFile, ...] = ()
    task: int | None = None
    boxes: tuple[box_formats.Box, ...] = ()
    labeled: bool = False
    complete: bool = False
    shapes: tuple[shape_formats.ShapeItem, ...] = ()
    reference: str | None = None

    @property
    def class_numbers(self) -> list[int]:
        """Give the class number of each box or shape of the image.

        Returns:
            The numbers (positions among the classes of the type), one per object, in order.
        """
        return [number for number, _ in self.boxes] + [shape.class_number for shape in self.shapes]


@dataclass(frozen=True)
class ExportPlan:
    """Everything an export will do, decided before anything is written.

    Attributes:
        project: the project (its classes go to the manifest).
        options: what was asked.
        items: the images, in import order.
        tasks: the tasks the images come from, in creation order (empty when the plan knew no tasks).
    """

    project: Project
    options: ExportOptions
    items: list[ExportItem]
    tasks: tuple[ExportTask, ...] = ()


@dataclass
class _Written:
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


def safe_name(text: str, fallback: str, limit: int = NAME_LIMIT) -> str:
    """Make a name that is a valid file or folder name on Windows, Linux and macOS.

    Args:
        text: the name as it is.
        fallback: the name to use when nothing usable is left.
        limit: the most characters kept.

    Returns:
        The name in NFC with the characters Windows forbids (control, text-direction and zero-width ones too)
        replaced by ``_`` (so ``..`` and path separators never reach the disk), no space or
        dot at the end and not a reserved Windows name (``CON``, ``NUL``, ``COM1``...).
    """
    cleaned = (
        INVALID_CHARACTERS.sub("_", unicodedata.normalize("NFC", text))
        .strip()
        .rstrip(". ")[:limit]
        .rstrip(". ")
    )
    if not cleaned:
        return fallback
    if cleaned.split(".")[0].lower() in RESERVED_NAMES:
        return f"_{cleaned}"
    return cleaned


def image_file_name(record: ImageRecord) -> str:
    """Give the file name an image is exported with: the one it was imported with, with the real extension.

    Args:
        record: the image.

    Returns:
        The imported name made safe; a missing or wrong image extension is replaced by the real one.
    """
    last = PureWindowsPath(record.name).name
    path = PurePosixPath(last)
    suffix = path.suffix.lower()
    stem = safe_name(path.stem if suffix in EXTENSIONS else last, record.id)
    keep = suffix in SAME_FORMAT.get(record.extension, frozenset({record.extension}))
    return f"{stem}{path.suffix if keep else record.extension}"


class Namer:
    """Hands out names that are unique in a folder, ignoring case (Windows and macOS ignore it too)."""

    def __init__(self) -> None:
        self._used: dict[str, set[str]] = {}

    def unique(self, folder: str, name: str) -> str:
        """Reserve a name in a folder.

        Args:
            folder: the folder, as any text that identifies it.
            name: the wanted file or folder name.

        Returns:
            The name, or ``stem_2.ext``, ``stem_3.ext``... when it is already taken in that folder.
        """
        used = self._used.setdefault(folder, set())
        candidate = name
        path = PurePosixPath(name)
        number = 1
        while candidate.casefold() in used:
            number += 1
            candidate = f"{path.stem}_{number}{path.suffix}"
        used.add(candidate.casefold())
        return candidate


def _folder_of(class_id: str | None, project: Project, namer: Namer, cache: dict[str | None, str]) -> str:
    """Give the folder name of a class.

    Args:
        class_id: the class id, or None for the images without a class.
        project: the project.
        namer: reserves the folder names (two classes can sanitize to the same one).
        cache: the names given so far.

    Returns:
        The folder name, the same every time for the same class.
    """
    if class_id not in cache:
        names = {item.id: item.name for item in project.classes}
        wanted = UNLABELED_FOLDER if class_id is None else safe_name(names.get(class_id, class_id), class_id)
        cache[class_id] = namer.unique("", wanted)
    return cache[class_id]


def _select(
    images: Images, labels: Labels, project_id: str, options: ExportOptions, only: Sequence[str] | None = None
) -> list[tuple[ImageRecord, str | None, str | None, str | None]]:
    """Pick the images to export with their label.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project id.
        options: what was asked.
        only: when given, the ids of the task to export (the images of nothing else are picked).

    Returns:
        ``(image, class id, provenance, reference class id)`` in import order; the reference is None for an
        image without one (and for the reference of boxes, which has no class).
    """
    state: LabelState = "labeled" if options.scope == LABELED else "all"
    total = max(1, len(images.load(project_id)))
    _, page = labels.list_images(
        project_id, state, 0, total, annotation_type=options.annotation_type, only=only
    )
    wanted = set(options.ids)
    return [
        (
            record,
            None if entry is None else entry.class_id,
            None if entry is None else entry.source,
            None if entry is None or entry.reference in (None, BOX_REFERENCE) else entry.reference,
        )
        for record, entry in page
        if options.scope != SELECTED or record.id in wanted
    ]


def plan_export(
    images: Images,
    labels: Labels,
    project_id: str,
    options: ExportOptions,
    tasks: Tasks | None = None,
) -> ExportPlan:
    """Decide which files go where, without writing anything.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project id.
        options: what to export.
        tasks: the task store; with it the manifest records the tasks, and ``options.task`` can limit the
            export to one task.

    Returns:
        The plan.

    Raises:
        ProjectNotFound: if there is no such project.
        TaskNotFound: if ``options.task`` is not a task of the project.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not the class of the whole image (or, for a
            ``format``, is not a set of boxes, polygons and masks).
        BoxFormatUnknown: if an annotation type of boxes (or of polygons and masks) is exported with a format
            that is not one of ``box_formats.FORMATS`` (``shape_formats.FORMATS``).
        ExportOutputFormat: if polygons and masks are exported with a format that does not write the output
            (``shape_formats.OUTPUT_FORMATS``).
        NothingToExport: if no image matches.
    """
    project = images.projects.get(project_id)
    require_type(project, options.annotation_type)
    boxes = options.annotation_type in BOX_TYPES
    shapes = options.annotation_type in SHAPE_TYPES
    if boxes:
        ensure_box_type(options.annotation_type)
        if options.format not in box_formats.FORMATS:
            raise BoxFormatUnknown(options.format)
    elif shapes:
        ensure_shape_type(options.annotation_type)
        if options.format not in shape_formats.FORMATS:
            raise BoxFormatUnknown(options.format)
        if options.format not in shape_formats.OUTPUT_FORMATS.get(options.output, ()):
            raise ExportOutputFormat(options.format, options.output)
    else:
        ensure_image_class_type(options.annotation_type)
    only = None if tasks is None or options.task is None else tasks.image_ids(project_id, options.task)
    chosen = _select(images, labels, project_id, options, only)
    if not chosen:
        raise NothingToExport
    if boxes or shapes:
        return _plan_objects(images, labels, project, options, chosen, tasks)
    member = {} if tasks is None else tasks.membership(project_id)
    namer = Namer()
    folders: dict[str | None, str] = {}
    items: list[ExportItem] = []
    for record, class_id, source, reference in chosen:
        sub = _folder_of(class_id, project, namer, folders) if options.layout == FOLDERS else ""
        name = namer.unique(f"{IMAGES_FOLDER}/{sub}", image_file_name(record))
        image = ExportFile(
            images.original_path(record.id, record.extension), PurePosixPath(IMAGES_FOLDER, sub, name)
        )
        masks: list[ExportFile] = []
        for number, mask in enumerate(record.masks if options.include_masks else (), 1):
            stem = PurePosixPath(name).stem
            wanted = f"{stem}{mask.ext}" if number == 1 else f"{stem}_mask{number}{mask.ext}"
            target = namer.unique(f"{MASKS_FOLDER}/{sub}", wanted)
            masks.append(
                ExportFile(images.mask_path(mask.id, mask.ext), PurePosixPath(MASKS_FOLDER, sub, target))
            )
        items.append(
            ExportItem(
                record, class_id, source, image, tuple(masks), member.get(record.id), reference=reference
            )
        )
    used = {item.task for item in items}
    listed = () if tasks is None else tuple(t for t in tasks.load(project_id) if t.id in used)
    return ExportPlan(project, options, items, tuple(ExportTask(t.id, t.name, t.job_size) for t in listed))


def _shape_item(item: JsonObject, number: int, folder: Path, image_id: str) -> shape_formats.ShapeItem:
    """Read a polygon or mask of a label as an item of the export.

    Args:
        item: the stored object.
        number: the position of its class among the classes of the type.
        folder: the folder of the project (the mask files are inside).
        image_id: the id of the image.

    Returns:
        The item; a mask carries the path of its file (None when the stored path is not a valid one).
    """
    if item.get("kind") == MASK:
        return shape_formats.ShapeItem(number, MASK, png=resolve(folder, image_id, str(item.get("png", ""))))
    polygon = polygon_of(item)
    return shape_formats.ShapeItem(number, POLYGON, polygon.points, polygon.holes)


def _plan_objects(
    images: Images,
    labels: Labels,
    project: Project,
    options: ExportOptions,
    chosen: Sequence[tuple[ImageRecord, str | None, str | None, str | None]],
    tasks: Tasks | None,
) -> ExportPlan:
    """Decide which files go where for an export of boxes or shapes, reading the objects of each image.

    Args:
        images: the image store.
        labels: the label store.
        project: the project.
        options: what to export (``annotation_type`` is a type of boxes or of shapes, ``format`` a known one).
        chosen: the images picked, in import order.
        tasks: the task store, or None.

    Returns:
        The plan: the images are flat in ``images/`` (their stems are unique for YOLO) and carry their boxes
        or shapes.
    """
    numbers = {item.id: position for position, item in enumerate(project.classes_of(options.annotation_type))}
    member = {} if tasks is None else tasks.membership(project.id)
    namer = Namer()
    items: list[ExportItem] = []
    for record, _, _, _ in chosen:
        label = labels.get(project.id, record.id, annotation_type=options.annotation_type)
        found: tuple[box_formats.Box, ...] = ()
        drawn: tuple[shape_formats.ShapeItem, ...] = ()
        label_boxes = label.objects
        complete = label.complete
        if options.include_reference and not label_boxes and label.reference is not None:
            # Kept to measure: exported only when asked, otherwise the image leaves with no box at all.
            label_boxes = label.reference.objects
            complete = complete or label.reference.complete
        if options.annotation_type in SHAPE_TYPES:
            folder = images.projects.path_of(project.id)
            drawn = tuple(
                _shape_item(item, numbers[str(item["class"])], folder, record.id)
                for item in label.objects
                if item.get("kind") in (POLYGON, MASK) and str(item.get("class")) in numbers
            )
        else:
            found = tuple(
                (numbers[str(box["class"])], (box["bbox"][0], box["bbox"][1], box["bbox"][2], box["bbox"][3]))
                for box in label_boxes
                if box.get("kind") == "box" and str(box.get("class")) in numbers
            )
        name = image_file_name(record)
        if options.format in (box_formats.YOLO, *shape_formats.STEM_FORMATS):  # named after the stem
            path = PurePosixPath(name)
            name = f"{namer.unique(IMAGES_FOLDER, path.stem)}{path.suffix}"
        else:
            name = namer.unique(IMAGES_FOLDER, name)
        image = ExportFile(
            images.original_path(record.id, record.extension), PurePosixPath(IMAGES_FOLDER, name)
        )
        labeled = bool(found or drawn) or complete or bool(label.absent)
        items.append(
            ExportItem(record, None, None, image, (), member.get(record.id), found, labeled, complete, drawn)
        )
    used = {item.task for item in items}
    listed = () if tasks is None else tuple(t for t in tasks.load(project.id) if t.id in used)
    return ExportPlan(project, options, items, tuple(ExportTask(t.id, t.name, t.job_size) for t in listed))


def check_export_folder(path: str, workspace_root: Path) -> Path:
    """Validate the folder chosen for an export: new or empty, outside the workspace.

    Args:
        path: the folder as typed (``~`` is expanded; a relative path is relative to where the app runs).
        workspace_root: the folder of the workspace.

    Returns:
        The absolute folder.

    Raises:
        ExportFolderInsideWorkspace: if it is the workspace or inside it.
        FolderNotFound: if it is a file.
        ExportParentNotFound: if it does not exist and the folder above it does not either.
        ExportFolderNotEmpty: if it exists and has anything in it.
        ExportFolderNotWritable: if this program is not allowed to create it (or to write in it).
    """
    folder = Path(path).expanduser().resolve()
    root = workspace_root.resolve()
    if folder == root or root in folder.parents:
        raise ExportFolderInsideWorkspace(path)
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


def _write_error(target: Path, error: OSError) -> DiskFull | ExportFolderNotWritable | WriteFailed:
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


def _make_folder(written: _Written, folder: Path) -> None:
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


def _copy_file(written: _Written, source: Path, target: Path) -> None:
    """Copy a file into the export, never over an existing file.

    Args:
        written: what the job has created.
        source: the file to read.
        target: the file to create.

    Raises:
        DamagedFile: if the source is missing from the store.
        DiskFull: if the disk has no space left.
        ExportFolderNotWritable: if this program may not write there (permissions).
        WriteFailed: if the target cannot be written.
    """
    if not source.is_file():
        raise DamagedFile(source)
    try:
        _make_folder(written, target.parent)
        with source.open("rb") as reader, target.open("xb") as writer:
            written.files.append(target)
            shutil.copyfileobj(reader, writer, CHUNK)
    except OSError as error:
        raise _write_error(target, error) from error


def _rollback(written: _Written) -> None:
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


def _write_csv(path: Path, rows: Sequence[Sequence[str]], with_reference: bool = False) -> None:
    """Write ``labels.csv`` (UTF-8 with a BOM) without overwriting.

    Args:
        path: the file to create.
        rows: the data rows (the header is written first).
        with_reference: True to add the column of the class kept to measure.
    """
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow((*CSV_COLUMNS, REFERENCE_COLUMN) if with_reference else CSV_COLUMNS)
        writer.writerows(rows)


def _manifest(
    plan: ExportPlan, written: Sequence[ExportItem], masks: int, losses: JsonObject | None = None
) -> JsonObject:
    """Build ``manifest.json``.

    Args:
        plan: the plan.
        written: the items that were copied.
        masks: the masks copied.
        losses: what the format of polygons and masks could not keep (see ``_write_shapes``).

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
    labeled = sum(1 for item in written if item.labeled) if plan.options.format else sum(per_class.values())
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
        "exported": now_iso(),
        "files": {
            "images": IMAGES_FOLDER,
            "masks": MASKS_FOLDER if plan.options.include_masks else None,
            "labels": _label_file(plan),
        },
    }


def _objects_key(plan: ExportPlan) -> str:
    """Name what an export of objects counts.

    Args:
        plan: the plan.

    Returns:
        ``shapes`` for polygons and masks, ``boxes`` for boxes.
    """
    return "shapes" if plan.options.annotation_type in SHAPE_TYPES else "boxes"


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
        data[_objects_key(plan)] = box_counts.get(item.id, 0)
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
        labeled: the images with a label.
        masks: the masks copied.
        box_counts: the boxes of each class (boxes only).
        losses: what the format of polygons and masks cannot keep (see ``_write_shapes``).

    Returns:
        ``images``, ``labeled``, ``unlabeled``, ``masks`` and, for an export of objects, ``boxes`` or
        ``shapes``, then ``overlapping`` or ``multipart`` when the format lost something.
    """
    counts: JsonObject = {
        "images": len(written),
        "labeled": labeled,
        "unlabeled": len(written) - labeled,
        "masks": masks,
    }
    if plan.options.format:
        counts[_objects_key(plan)] = sum(box_counts.values())
    counts.update(losses or {})
    return counts


def _copy_all(
    plan: ExportPlan, written: _Written, context: JobContext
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
            for part in (item.image, *item.masks):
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


def run_export(images: Images, plan: ExportPlan, folder: Path, context: JobContext) -> JsonObject:
    """Copy the images of a plan to a folder and write ``labels.csv`` and ``manifest.json``.

    The project is marked busy meanwhile (images cannot be removed from it). A cancel, a full disk or a failed
    write removes everything the job created.

    Args:
        images: the image store (it marks the project busy).
        plan: what to export.
        folder: the export folder, as returned by ``check_export_folder``.
        context: the context of the job.

    Returns:
        The result: ``folder``, ``layout``, ``counts`` (images, labeled, unlabeled, masks, classes, failed),
        ``failed`` (up to 200 images that could not be copied, with the code of the reason),
        ``failed_omitted`` and ``cancelled`` (then nothing was left in the folder).

    Raises:
        ExportFolderNotEmpty: if the folder got files after it was checked.
        DiskFull: if the disk has no space left.
        ExportFolderNotWritable: if this program may not write in the folder.
        WriteFailed: if a file cannot be written.
    """
    projects = images.projects
    projects.mark_busy(plan.project.id, BUSY_REASON)
    try:
        return _export(plan, folder, context)
    finally:
        projects.clear_busy(plan.project.id, BUSY_REASON)


def _export(plan: ExportPlan, folder: Path, context: JobContext) -> JsonObject:
    """Do the export of ``run_export``: create the folder, copy, write the two index files.

    Args:
        plan: what to export.
        folder: the export folder.
        context: the context of the job.

    Returns:
        The result of the job.

    Raises:
        ExportFolderNotEmpty: if the folder got files after it was checked.
        DiskFull: if the disk has no space left.
        ExportFolderNotWritable: if this program may not write in the folder.
        WriteFailed: if a file or the folder cannot be written.
    """
    if folder.exists() and any(folder.iterdir()):
        raise ExportFolderNotEmpty(str(folder))
    written = _Written(folder, not folder.exists())
    try:
        if written.root_is_new:
            try:
                folder.mkdir()
            except OSError as error:
                raise _write_error(folder, error) from error
        copied, masks, failed, stopped = _copy_all(plan, written, context)
        if stopped:
            _rollback(written)
            return _result(plan, folder, [], 0, failed, True)
        losses: JsonObject = {}
        if plan.options.annotation_type in SHAPE_TYPES:
            losses = _write_shapes(plan, copied, written)
        elif plan.options.format:
            _write_boxes(plan, copied, written)
        else:
            with_reference = any(item.reference is not None for item in copied)
            rows = [
                [item.record.id, item.image.target.as_posix(), *_label_cells(plan, item, with_reference)]
                for item in copied
            ]
            _write_csv(folder / CSV_FILE, rows, with_reference)
            written.files.append(folder / CSV_FILE)
        write_json(folder / MANIFEST_FILE, _manifest(plan, copied, masks, losses))
    except BaseException:
        _rollback(written)
        raise
    return _result(plan, folder, copied, masks, failed, False, losses)


def _write_text(written: _Written, target: Path, content: str) -> None:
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
        raise _write_error(target, error) from error


def _write_bytes(written: _Written, target: Path, content: bytes) -> None:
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
        raise _write_error(target, error) from error


def _write_boxes(plan: ExportPlan, copied: Sequence[ExportItem], written: _Written) -> None:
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
    pictures = [
        box_formats.BoxImage(
            item.image.target.name,
            item.record.width,
            item.record.height,
            item.boxes,
            item.labeled,
            item.complete,
        )
        for item in copied
    ]
    root = written.root
    if plan.options.format == box_formats.COCO:
        _write_text(
            written, root / box_formats.COCO_FILE, box_formats.coco_text(pictures, classes, plan.project.name)
        )
    elif plan.options.format == box_formats.CVAT:
        text = box_formats.cvat_text(pictures, classes, plan.project.name, now_iso())
        _write_text(written, root / box_formats.CVAT_FILE, text)
    else:
        for picture in pictures:
            label = box_formats.yolo_label(picture)
            if label is not None:
                _write_text(written, root / box_formats.label_path(picture), label)
        _write_text(written, root / box_formats.YOLO_CLASSES, box_formats.yolo_classes(classes))
        _write_text(written, root / box_formats.YOLO_YAML, box_formats.yolo_yaml(classes))


def _write_shapes(plan: ExportPlan, copied: Sequence[ExportItem], written: _Written) -> JsonObject:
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
    pictures = [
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
    root = written.root
    if plan.options.format == shape_formats.COCO:
        text = shape_formats.coco_text(pictures, classes, plan.project.name)
        _write_text(written, root / shape_formats.COCO_FILE, text)
        return {}
    if plan.options.format == shape_formats.CVAT:
        text = shape_formats.cvat_text(pictures, classes, plan.project.name, now_iso())
        _write_text(written, root / shape_formats.CVAT_FILE, text)
        return {}
    if plan.options.format in (shape_formats.MASKS, shape_formats.MASK_CLASSES):
        _write_mask_pngs(plan, pictures, written)
        if plan.options.format == shape_formats.MASKS and plan.options.output == shape_formats.INSTANCE:
            overlapping = sum(shape_formats.overlap_count(picture) for picture in pictures)
            return {"overlapping": overlapping} if overlapping else {}
        return {}
    for picture in pictures:
        label = shape_formats.yolo_label(picture)
        if label is not None:
            _write_text(written, root / shape_formats.label_path(picture), label)
    _write_text(written, root / box_formats.YOLO_CLASSES, box_formats.yolo_classes(classes))
    _write_text(written, root / box_formats.YOLO_YAML, box_formats.yolo_yaml(classes))
    multipart = sum(shape_formats.multipart_count(picture) for picture in pictures)
    return {"multipart": multipart} if multipart else {}


def _write_mask_pngs(
    plan: ExportPlan, pictures: Sequence[shape_formats.ShapeImage], written: _Written
) -> None:
    """Write the mask PNG files of an export of polygons and masks, and the files that explain them.

    Args:
        plan: the plan (its options say the format and the type).
        pictures: the images that were copied, with their shapes.
        written: what the job has created.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
        DiskFull: if the disk has no space left.
        ExportFolderNotWritable: if this program may not write there (permissions).
        WriteFailed: if a file cannot be written.
    """
    classes = plan.project.classes_of(plan.options.annotation_type)
    root = written.root
    namer = Namer()
    folders = [namer.unique(MASKS_FOLDER, safe_name(item.name, item.id)) for item in classes]
    instances: dict[str, list[str]] = {}
    for picture in pictures:
        if plan.options.format == shape_formats.MASK_CLASSES:
            for path, data in shape_formats.binary_pngs(picture, folders):
                _write_bytes(written, root / path, data)
        elif plan.options.output == shape_formats.SEMANTIC:
            found = shape_formats.class_png(picture)
            if found is not None:
                _write_bytes(written, root / found[0], found[1])
        else:
            made = shape_formats.instance_png(picture)
            if made is not None:
                _write_bytes(written, root / made[0], made[1])
                instances[made[0].as_posix()] = [classes[number].name for number in made[2]]
    _write_text(written, root / shape_formats.CLASSES_FILE, shape_formats.classes_text(classes))
    if instances:
        _write_text(written, root / shape_formats.INSTANCES_FILE, shape_formats.instances_text(instances))


def _label_cells(plan: ExportPlan, item: ExportItem, with_reference: bool = False) -> list[str]:
    """Give the class and provenance cells of a row of ``labels.csv``.

    Args:
        plan: the plan.
        item: the image.
        with_reference: True when the file has the column of the class kept to measure.

    Returns:
        ``class_id``, ``class_name`` and ``source`` (empty texts for an image without a class), then the name
        of the reference class (empty for an image without one) when the file has that column.
    """
    names = {entry.id: entry.name for entry in plan.project.classes}
    cells = (
        ["", "", ""]
        if item.class_id is None
        else [item.class_id, names.get(item.class_id, ""), item.source or ""]
    )
    if with_reference:
        cells.append("" if item.reference is None else names.get(item.reference, ""))
    return cells


def _result(
    plan: ExportPlan,
    folder: Path,
    copied: Sequence[ExportItem],
    masks: int,
    failed: Sequence[JsonObject],
    cancelled: bool,
    losses: JsonObject | None = None,
) -> JsonObject:
    """Build the result of the job.

    Args:
        plan: the plan.
        folder: the export folder.
        copied: the items copied (none after a cancel).
        masks: the masks copied.
        failed: the images that could not be copied.
        cancelled: True when the job was cancelled.
        losses: what the format of polygons and masks could not keep (see ``_write_shapes``).

    Returns:
        The JSON result (see ``run_export``).
    """
    boxes = bool(plan.options.format)
    labeled = [item for item in copied if (item.labeled if boxes else item.class_id is not None)]
    counts: JsonObject = {
        "images": len(copied),
        "labeled": len(labeled),
        "unlabeled": len(copied) - len(labeled),
        "masks": masks,
        "classes": len({class_number for item in copied for class_number in item.class_numbers})
        if boxes
        else len({item.class_id for item in labeled}),
        "failed": len(failed),
    }
    if boxes:
        counts[_objects_key(plan)] = sum(len(item.class_numbers) for item in copied)
    counts.update(losses or {})
    return {
        "folder": str(folder),
        "layout": plan.options.format or plan.options.layout,
        "counts": counts,
        "failed": list(failed[:FAILED_KEPT]),
        "failed_omitted": max(0, len(failed) - FAILED_KEPT),
        "cancelled": cancelled,
    }


def submit_export(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    project_id: str,
    folder: Path,
    options: ExportOptions,
    tasks: Tasks | None = None,
) -> Job:
    """Plan an export and queue it.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        project_id: the project id.
        folder: the export folder, as returned by ``check_export_folder``.
        options: what to export.
        tasks: the task store (see ``plan_export``).

    Returns:
        The queued ``export_dataset`` job.

    Raises:
        ProjectNotFound: if there is no such project.
        TaskNotFound: if ``options.task`` is not a task of the project.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not the class of the whole image.
        NothingToExport: if no image matches.
    """
    plan = plan_export(images, labels, project_id, options, tasks)
    run = partial(run_export, images, plan, folder)
    params: dict[str, str | int] = {
        "folder": str(folder),
        "scope": options.scope,
        "layout": options.layout,
        "masks": int(options.include_masks),
        "type": options.annotation_type,
        "images": len(plan.items),
    }
    if options.format:
        params["format"] = options.format
    if options.annotation_type in SHAPE_TYPES:
        params["output"] = options.output
    if options.task is not None:
        params["task"] = options.task
    return scheduler.submit(EXPORT_DATASET, run, project_id, params)
