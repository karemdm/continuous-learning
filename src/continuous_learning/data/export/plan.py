"""Planning an export: the options, the items to write and the names they get in the folder."""

import re
import unicodedata
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_data import (
    ExportFormatType,
    ExportNoVideo,
    ExportOutputFormat,
    ExportVideoNeeded,
    ExportVideoUnknown,
    NothingToExport,
)
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.export.held_back import (
    REFERENCE_FOLDER,
    REFERENCE_MASKS,
    goes_apart,
    is_measure_only,
    labeled_rows,
    without_held_back,
)
from continuous_learning.data.formats import boxes as box_formats
from continuous_learning.data.formats import shapes as shape_formats
from continuous_learning.data.formats import track_files
from continuous_learning.data.formats.cvat_video import CVAT_VIDEO_IMAGES, cvat_frame_name
from continuous_learning.data.formats.mot import MOT_GT, MOT_IMAGES, mot_frame_name
from continuous_learning.data.importing.classification.labeled_names import UNLABELED_NAME
from continuous_learning.data.importing.video_ingest import read_video
from continuous_learning.data.media.images import Images
from continuous_learning.data.media.tags import Tags
from continuous_learning.labeling.boxes.boxes import BOX, flags_of, is_example, is_interpolated, track_of
from continuous_learning.labeling.classes.constants import BOX_TYPES, SHAPE_TYPES, LabelState
from continuous_learning.labeling.classes.filters import (
    ensure_box_type,
    ensure_image_class_type,
    ensure_shape_type,
)
from continuous_learning.labeling.classes.label_index import BOX_REFERENCE, LabelEntry
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.mask_files import resolve
from continuous_learning.labeling.shapes.shapes import MASK, POLYGON, polygon_of
from continuous_learning.projects.image_records import EXTENSIONS, ImageRecord, frames_of
from continuous_learning.projects.project_models import CLASSIFICATION, Project, require_type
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
    box_formats.VOC: box_formats.VOC_FOLDER,
    box_formats.LABELME: box_formats.LABELME_FOLDER,
    track_files.MOT: MOT_GT,
    track_files.CVAT_VIDEO: box_formats.CVAT_FILE,
}

SHAPE_FILES: dict[str, str] = {
    box_formats.COCO: box_formats.COCO_FILE,
    box_formats.YOLO: box_formats.YOLO_LABELS,
    box_formats.CVAT: box_formats.CVAT_FILE,
    box_formats.LABELME: box_formats.LABELME_FOLDER,
    shape_formats.MASKS: shape_formats.MASKS_FOLDER,
    shape_formats.MASK_CLASSES: shape_formats.MASKS_FOLDER,
}

CSV_COLUMNS: tuple[str, ...] = ("image_id", "file", "class_id", "class_name", "source")

# Added to the CSV when an image has a class kept to measure, as ``class_id`` and ``class_name`` for its label
REFERENCE_COLUMNS: tuple[str, ...] = ("reference_class_id", "reference_class_name")
# The column of the name of the class kept to measure that the import reads: ``reference_class`` is the name
# an older export gave it
REFERENCE_NAME_COLUMNS: tuple[str, ...] = ("reference_class_name", "reference_class")

TAGS_COLUMN = (
    "tags"  # added to the CSV when an image has a tag; the tags of an image joined by TAGS_SEPARATOR
)

TAGS_SEPARATOR = ";"

UNCONFIRMED_KEY = "not_confirmed_left_out"  # in the counts: the objects of a track nobody confirmed, left out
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
        format: for a type of boxes, ``coco``, ``yolo``, ``cvat``, ``voc`` or ``labelme``
            (``box_formats.py``), or ``mot`` or ``cvat_video`` for the frames of one video with their tracks
            (``track_files.py``); empty for classes.
        output: for polygons and masks, what the files describe: ``instance`` (each object) or ``semantic``
            (the class of each pixel).
        include_reference: also export the boxes, polygons and masks an import kept to measure (the reference
            of a type of objects), so a dataset leaves the app whole; an image whose label has objects keeps
            them.
        exact_outlines: for YOLO-seg and LabelMe, trace masks along every edge of their pixels instead of the
            simplified outline.
        video: for ``mot`` and ``cvat_video``, the id of the video whose frames are exported (all of them, in
            the order of the video: the scope, the ids and the task do not apply).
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
    exact_outlines: bool = False
    video: str = ""


def export_args(project_id: str, folder: Path, options: Any) -> JsonObject:
    """Give the arguments an export is queued again with after a restart (its ``Resume``).

    Args:
        project_id: the project id.
        folder: the export folder, already checked.
        options: the options of the export (a dataclass of JSON values and tuples of them).

    Returns:
        ``{project_id, folder, options}``.
    """
    return {"project_id": project_id, "folder": str(folder), "options": asdict(options)}


def options_of[OptionsT](kind: type[OptionsT], data: JsonObject) -> OptionsT:
    """Read back the options ``export_args`` gave (its lists become tuples again).

    Args:
        kind: the dataclass of the options.
        data: ``options`` of ``export_args``.

    Returns:
        The options.
    """
    return kind(**{key: tuple(value) if isinstance(value, list) else value for key, value in data.items()})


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
        tags: its tags, sorted without regard to case (only ``labels.csv`` writes them).
        box_flags: the flags that are on for each box of ``boxes``, in the same order.
        classes: every class of the image in a project with several classes per image (``class_id`` is the
            first one), else empty.
        reference_classes: every class kept to measure for the image in a project with several classes per
            image, else empty.
        none_of_these: True when the image is labelled with none of the classes (several classes per image).
        reference_none: True when the image is kept to measure with none of the classes (the same).
        box_tracks: the track of each box of ``boxes`` (None without one) and whether it is held (interpolated
            and not confirmed), in the same order.
        measure: True when the objects of the image (boxes or shapes) are the ones kept to measure, exported
            because the export asked for them.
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
    tags: tuple[str, ...] = ()
    box_flags: tuple[frozenset[str], ...] = ()
    classes: tuple[str, ...] = ()
    reference_classes: tuple[str, ...] = ()
    none_of_these: bool = False
    reference_none: bool = False
    measure: bool = False
    box_tracks: tuple[tuple[int | None, bool], ...] = ()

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
        held_back: the images kept to measure an export of classes left out (``held_back.py``).
        video: for an export of tracks, the name the video was imported with (its id when what was kept of it
            cannot be read) and its frame rate (0 when unknown).
        unconfirmed: the objects an export of images left out because nobody confirmed them (a track filled
            or followed them, ``confirmed``).
    """

    project: Project
    options: ExportOptions
    items: list[ExportItem]
    tasks: tuple[ExportTask, ...] = ()
    held_back: int = 0
    video: tuple[str, float] = ("", 0.0)
    unconfirmed: int = 0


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


def class_folder(class_id: str | None, project: Project, namer: Namer, cache: dict[str | None, str]) -> str:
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


def _class_sets(entry: LabelEntry) -> dict[str, Any]:
    """Give the classes of an image in a project with several classes per image, as fields of ``ExportItem``.

    Args:
        entry: the label index entry of the image.

    Returns:
        ``classes`` and ``reference_classes``; ``none_of_these`` when it is labelled with none of the classes
        and ``reference_none`` when it is kept to measure with none of them (its reference holds a set of
        classes, ``BOX_REFERENCE`` in the index, and the set is empty).
    """
    return {
        "classes": entry.class_ids,
        "reference_classes": entry.reference_classes,
        "none_of_these": entry.complete and not entry.class_ids,
        "reference_none": entry.reference == BOX_REFERENCE and not entry.reference_classes,
    }


@dataclass(frozen=True)
class ExportPick:
    """The images an export picked when it was asked for, before their boxes or shapes are read.

    Attributes:
        project: the project.
        chosen: the images with their label index entry (None without a label file), in import order.
        held_back: the images kept to measure that were left out (see ``held_back.labeled_rows``).
    """

    project: Project
    chosen: list[tuple[ImageRecord, LabelEntry | None]]
    held_back: int


def _select(
    images: Images, labels: Labels, project_id: str, options: ExportOptions, only: Sequence[str] | None = None
) -> tuple[list[tuple[ImageRecord, LabelEntry | None]], int]:
    """Pick the images to export with their label.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project id.
        options: what was asked.
        only: when given, the ids of the task to export (the images of nothing else are picked).

    Returns:
        ``(image, label index entry)`` in import order (the entry is None for an image without a label file),
        and the images kept to measure an export of classes left out (``held_back.labeled_rows``,
        ``held_back.without_held_back``).
    """
    classes = options.annotation_type not in BOX_TYPES | SHAPE_TYPES
    state: LabelState = "labeled" if options.scope == LABELED and not classes else "all"
    total = max(1, len(images.load(project_id)))
    _, page = labels.list_images(
        project_id, state, 0, total, annotation_type=options.annotation_type, only=only
    )
    left_out = 0
    if classes and options.scope == LABELED:
        page, left_out = labeled_rows(page, options.include_reference)
    elif classes:
        page, left_out = without_held_back(page, options.include_reference)
    wanted = set(options.ids)
    chosen = [(record, entry) for record, entry in page if options.scope != SELECTED or record.id in wanted]
    return chosen, left_out


def video_frames(
    images: Images, labels: Labels, project_id: str, options: ExportOptions
) -> list[tuple[ImageRecord, LabelEntry | None]]:
    """Pick the frames of the video of an export of tracks, in the order of the video.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project id.
        options: what was asked (``video`` names the video).

    Returns:
        ``(image, label index entry)`` of each active frame of the video, in its order; empty when the video
        has no frame in the project.
    """
    order = frames_of(images.active(project_id), options.video) if options.video else []
    if not order:
        return []
    _, page = labels.list_images(
        project_id, "all", 0, len(order), annotation_type=options.annotation_type, only=order
    )
    found = {record.id: (record, entry) for record, entry in page}
    return [found[image_id] for image_id in order if image_id in found]


def no_video_frames(images: Images, project_id: str, video: str) -> AppError:
    """Choose the error of an export of tracks whose video has no frame.

    Args:
        images: the image store.
        project_id: the project id.
        video: the id asked for, empty when none was.

    Returns:
        ``ExportNoVideo`` for a project with no video, ``ExportVideoNeeded`` when no id was given and
        ``ExportVideoUnknown`` for an id no video has; the last two list the ids with the names.
    """
    found = sorted({r.video.video for r in images.active(project_id).values() if r.video is not None})
    if not found:
        return ExportNoVideo()
    folder = images.projects.path_of(project_id)
    listed = ", ".join(f"{key} ({(read_video(folder, key) or {}).get('name') or key})" for key in found)
    return ExportVideoUnknown(video, listed) if video else ExportVideoNeeded(listed)


def pick_export(
    images: Images, labels: Labels, project_id: str, options: ExportOptions, tasks: Tasks | None = None
) -> ExportPick:
    """Check what an export asks for and fix its images, without reading their boxes or shapes.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project id.
        options: what to export.
        tasks: the task store; with it ``options.task`` can limit the export to one task.

    Returns:
        The project, the images picked with their label index entry, in import order, and the images kept to
        measure that were left out.

    Raises:
        ProjectNotFound: if there is no such project.
        TaskNotFound: if ``options.task`` is not a task of the project.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not the class of the whole image (or, for a
            ``format``, is not a set of boxes, polygons and masks).
        ExportFormatType: if an annotation type of boxes (or of polygons and masks) is exported with a format
            that is not one of ``box_formats.FORMATS`` (``shape_formats.FORMATS``).
        ExportOutputFormat: if polygons and masks are exported with a format that does not write the output
            (``shape_formats.OUTPUT_FORMATS``).
        NothingToExport: if no image matches.
        ExportNoVideo: if ``mot`` or ``cvat_video`` is asked of a project with no video.
        ExportVideoNeeded: if ``mot`` or ``cvat_video`` is asked with no video.
        ExportVideoUnknown: if ``mot`` or ``cvat_video`` is asked with a video the project does not have.
    """
    project = images.projects.get(project_id)
    require_type(project, options.annotation_type)
    boxes = options.annotation_type in BOX_TYPES
    shapes = options.annotation_type in SHAPE_TYPES
    if boxes:
        ensure_box_type(options.annotation_type)
        if options.format not in (*box_formats.FORMATS, *track_files.TRACK_FORMATS):
            raise ExportFormatType(options.format)
    elif shapes:
        ensure_shape_type(options.annotation_type)
        if options.format not in shape_formats.FORMATS:
            raise ExportFormatType(options.format)
        if options.format not in shape_formats.OUTPUT_FORMATS.get(options.output, ()):
            raise ExportOutputFormat(options.format, options.output)
    else:
        ensure_image_class_type(options.annotation_type)
    if options.format in track_files.TRACK_FORMATS:
        chosen, held_back = video_frames(images, labels, project_id, options), 0
        if not chosen:
            raise no_video_frames(images, project_id, options.video)
    else:
        only = None if tasks is None or options.task is None else tasks.image_ids(project_id, options.task)
        chosen, held_back = _select(images, labels, project_id, options, only)
    if not chosen:
        raise NothingToExport
    return ExportPick(project, chosen, held_back)


def plan_picked(
    images: Images,
    labels: Labels,
    picked: ExportPick,
    options: ExportOptions,
    tasks: Tasks | None = None,
    tags: Tags | None = None,
) -> ExportPlan:
    """Decide which files go where for the images an export picked, without writing anything.

    Args:
        images: the image store.
        labels: the label store (the boxes and shapes of each image are read here).
        picked: what ``pick_export`` gave.
        options: what to export.
        tasks: the task store; with it the manifest records the tasks.
        tags: the tag store; with it the CSV of ``labels.csv`` gets a column of the tags of each image (COCO,
            YOLO and CVAT ignore tags).

    Returns:
        The plan.

    Raises:
        NothingToExport: if every image of an export of boxes or shapes is kept to measure and they were not
            asked for.
    """
    project, chosen, held_back = picked.project, picked.chosen, picked.held_back
    if options.annotation_type in BOX_TYPES | SHAPE_TYPES:
        planned = plan_objects(images, labels, project, options, chosen, tasks)
        if not planned.items:  # every image picked is kept to measure, and they were not asked for
            raise NothingToExport
        return planned
    member = {} if tasks is None else tasks.membership(project.id)
    tagged = {} if tags is None else tags.of_images(project.id)
    namer = Namer()
    folders: dict[str | None, str] = {}
    items: list[ExportItem] = []
    for record, entry in chosen:
        class_id = None if entry is None else entry.class_id
        source = None if entry is None else entry.source
        reference = None if entry is None or entry.reference in (None, BOX_REFERENCE) else entry.reference
        several = project.multi_label and entry is not None
        apart = options.layout == FOLDERS and goes_apart(class_id, reference, options.include_reference)
        shown = reference if apart else class_id
        sub = class_folder(shown, project, namer, folders) if options.layout == FOLDERS else ""
        top, mask_top = (REFERENCE_FOLDER, REFERENCE_MASKS) if apart else (IMAGES_FOLDER, MASKS_FOLDER)
        name = namer.unique(f"{top}/{sub}", image_file_name(record))
        image = ExportFile(images.original_path(record.id, record.extension), PurePosixPath(top, sub, name))
        masks: list[ExportFile] = []
        for number, mask in enumerate(record.masks if options.include_masks else (), 1):
            stem = PurePosixPath(name).stem
            wanted = f"{stem}{mask.ext}" if number == 1 else f"{stem}_mask{number}{mask.ext}"
            target = namer.unique(f"{mask_top}/{sub}", wanted)
            masks.append(
                ExportFile(images.mask_path(mask.id, mask.ext), PurePosixPath(mask_top, sub, target))
            )
        items.append(
            ExportItem(
                record,
                class_id,
                source,
                image,
                tuple(masks),
                member.get(record.id),
                reference=reference,
                tags=tuple(tagged.get(record.id, ())),
                **(_class_sets(entry) if several and entry is not None else {}),
            )
        )
    used = {item.task for item in items}
    listed = () if tasks is None else tuple(t for t in tasks.load(project.id) if t.id in used)
    listed_tasks = tuple(ExportTask(t.id, t.name, t.job_size) for t in listed)
    return ExportPlan(project, options, items, listed_tasks, held_back)


def _shape_item(
    item: JsonObject, number: int, folder: Path, image_id: str, exact: bool
) -> shape_formats.ShapeItem:
    """Read a polygon or mask of a label as an item of the export.

    Args:
        item: the stored object.
        number: the position of its class among the classes of the type.
        folder: the folder of the project (the mask files are inside).
        image_id: the id of the image.
        exact: True to write the outline of a mask along every edge of its pixels.

    Returns:
        The item; a mask carries the path of its file (None when the stored path is not a valid one).
    """
    if item.get("kind") == MASK:
        png = resolve(folder, image_id, str(item.get("png", "")))
        return shape_formats.ShapeItem(number, MASK, png=png, exact=exact)
    polygon = polygon_of(item)
    return shape_formats.ShapeItem(number, POLYGON, polygon.points, polygon.holes, flags=flags_of(item))


def examples(objects: Sequence[JsonObject], complete: bool) -> tuple[list[JsonObject], bool]:
    """Keep the objects of a label that learning learns from, as the dataset views do (``dataset_item``).

    Args:
        objects: the objects of the label.
        complete: its ``complete`` mark.

    Returns:
        Every polygon and mask and the boxes that are examples (``is_example``: not a bulk-accepted box nobody
        chose as one), and ``complete`` only when no box was left out (its object would become background).
    """
    kept = [item for item in objects if item.get("kind") != BOX or is_example(item)]
    return kept, complete and len(kept) == len(objects)


def confirmed(objects: Sequence[JsonObject], complete: bool) -> tuple[list[JsonObject], bool, int]:
    """Leave out of a label the objects a track filled or followed and nobody confirmed (held).

    A format of images has no way to mark such an object, and it is not a label yet (it never teaches and its
    frame stays to label), so it does not go as one; the formats of tracks keep it, marked.

    Args:
        objects: the objects of the label.
        complete: its ``complete`` mark.

    Returns:
        The objects kept, ``complete`` only when none was left out (the frame would read as fully drawn)
        and the number left out.
    """
    kept = [item for item in objects if not is_interpolated(item)]
    left = len(objects) - len(kept)
    return kept, complete and left == 0, left


def object_name(options: ExportOptions, namer: Namer, record: ImageRecord, position: int) -> PurePosixPath:
    """Give where the image of an export of boxes or shapes goes.

    Args:
        options: what is exported (the format decides the name).
        namer: reserves the names already given.
        record: the image.
        position: its place among the images of the export (the place of a frame in its video for tracks).

    Returns:
        ``img1/000001.jpg`` for MOT and ``images/frame_000000.jpg`` for CVAT for video (the place in the
        video), else ``images/<name>``: a unique stem for YOLO and the formats named after the stem, a unique
        name for the others.
    """
    if options.format == track_files.MOT:
        return PurePosixPath(MOT_IMAGES, mot_frame_name(position, record.extension))
    if options.format == track_files.CVAT_VIDEO:
        return PurePosixPath(CVAT_VIDEO_IMAGES, cvat_frame_name(position, record.extension))
    name = image_file_name(record)
    if options.format in (box_formats.YOLO, *shape_formats.STEM_FORMATS):  # named after the stem
        path = PurePosixPath(name)
        return PurePosixPath(IMAGES_FOLDER, f"{namer.unique(IMAGES_FOLDER, path.stem)}{path.suffix}")
    return PurePosixPath(IMAGES_FOLDER, namer.unique(IMAGES_FOLDER, name))


def box_fields(objects: Sequence[JsonObject], numbers: dict[str, int]) -> dict[str, Any]:
    """Read the boxes of a label as fields of ``ExportItem``.

    Args:
        objects: the objects of the label (or of its reference).
        numbers: the position of each class among the classes of the type, by class id.

    Returns:
        ``boxes``, ``box_flags`` and ``box_tracks`` of the boxes of a class of the type, in order.
    """
    kept = [box for box in objects if box.get("kind") == BOX and str(box.get("class")) in numbers]
    return {
        "boxes": tuple(
            (numbers[str(box["class"])], (box["bbox"][0], box["bbox"][1], box["bbox"][2], box["bbox"][3]))
            for box in kept
        ),
        "box_flags": tuple(flags_of(box) for box in kept),
        "box_tracks": tuple((track_of(box), is_interpolated(box)) for box in kept),
    }


def plan_objects(
    images: Images,
    labels: Labels,
    project: Project,
    options: ExportOptions,
    chosen: Sequence[tuple[ImageRecord, LabelEntry | None]],
    tasks: Tasks | None,
    examples_only: bool = False,
) -> ExportPlan:
    """Decide which files go where for an export of boxes or shapes, reading the objects of each image.

    Args:
        images: the image store.
        labels: the label store.
        project: the project.
        options: what to export (``annotation_type`` is a type of boxes or of shapes, ``format`` a known one).
        chosen: the images picked, in import order (in the order of the video for ``mot`` and ``cvat_video``).
        tasks: the task store, or None.
        examples_only: keep only the objects learning learns from (``examples``), as a training set does.

    Returns:
        The plan: the images are flat in ``images/`` (their stems are unique for YOLO; ``object_name``) and
        carry their boxes or shapes. An image kept to measure with no label of its own goes in only with
        ``options.include_reference`` (then with the objects of its reference); otherwise it is left out and
        counted in ``held_back``, never written as an image with no object. A frame of an export of tracks is
        never left out (the frame count is what an import checks): it goes with no box and is counted. An
        export of images leaves the objects nobody confirmed out and counts them in ``unconfirmed``
        (``confirmed``).
    """
    numbers = {item.id: position for position, item in enumerate(project.classes_of(options.annotation_type))}
    member = {} if tasks is None else tasks.membership(project.id)
    video = options.format in track_files.TRACK_FORMATS
    namer = Namer()
    items: list[ExportItem] = []
    held_back = unconfirmed = 0
    for record, _ in chosen:
        label = labels.get(project.id, record.id, annotation_type=options.annotation_type)
        left_out = is_measure_only(label) and not options.include_reference
        if left_out:
            held_back += 1  # its objects are the reference: without them it would read as an empty image
            if not video:
                continue
        label_boxes, complete = (
            examples(label.objects, label.complete)
            if examples_only
            else (
                label.objects,
                label.complete,
            )
        )
        if not video:
            label_boxes, complete, left = confirmed(label_boxes, complete)
            unconfirmed += left
        measure = options.include_reference and not label_boxes and label.reference is not None
        if measure and label.reference is not None:
            # Kept to measure: exported only when asked, with the objects of its reference.
            label_boxes = label.reference.objects
            complete = complete or label.reference.complete
        drawn: tuple[shape_formats.ShapeItem, ...] = ()
        fields: dict[str, Any] = {}
        if options.annotation_type in SHAPE_TYPES:
            folder = images.projects.path_of(project.id)
            drawn = tuple(
                _shape_item(item, numbers[str(item["class"])], folder, record.id, options.exact_outlines)
                for item in label_boxes
                if item.get("kind") in (POLYGON, MASK) and str(item.get("class")) in numbers
            )
        elif not left_out:
            fields = box_fields(label_boxes, numbers)
        target = object_name(options, namer, record, len(items))
        image = ExportFile(images.original_path(record.id, record.extension), target)
        labeled = not left_out and (bool(fields.get("boxes") or drawn) or complete or bool(label.absent))
        items.append(
            ExportItem(
                record,
                None,
                None,
                image,
                (),
                member.get(record.id),
                labeled=labeled,
                complete=complete and not left_out,
                shapes=drawn,
                measure=bool(measure),
                **fields,
            )
        )
    used = {item.task for item in items}
    listed = () if tasks is None else tuple(t for t in tasks.load(project.id) if t.id in used)
    listed_tasks = tuple(ExportTask(t.id, t.name, t.job_size) for t in listed)
    if not video:
        return ExportPlan(project, options, items, listed_tasks, held_back, unconfirmed=unconfirmed)
    kept = read_video(images.projects.path_of(project.id), options.video) or {}
    named = (str(kept.get("name") or options.video), float(kept.get("fps") or 0.0))
    return ExportPlan(project, options, items, listed_tasks, held_back, named)
