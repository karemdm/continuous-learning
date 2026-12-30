"""Planning the import of a box dataset: what the files hold, a preview of it and the plan to apply."""

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from continuous_learning.core.errors_data import BoxFormatUnknown, FileNotFound, FileNotReadable
from continuous_learning.core.folder_walk import walk_folder
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.system_folders import absolute_path
from continuous_learning.data.formats.box_scan import UNLISTED_IMAGE, BoxScan, ImageBoxes
from continuous_learning.data.formats.boxes import (
    COCO,
    COCO_FILE,
    CVAT,
    CVAT_FILE,
    FORMATS,
    LABELME,
    VOC,
    YOLO,
)
from continuous_learning.data.formats.coco import scan_coco
from continuous_learning.data.formats.cvat import scan_cvat
from continuous_learning.data.formats.export_marks import mark_boxes
from continuous_learning.data.formats.labelme import scan_labelme
from continuous_learning.data.formats.voc import scan_voc
from continuous_learning.data.formats.yolo import is_label_name, scan_yolo
from continuous_learning.data.importing.classification.labeled_names import (
    Suggestion,
    normalize_name,
    numbered_first,
    shared_prefix,
    strip_prefix,
    suggest_class,
)
from continuous_learning.data.importing.classification.labeled_plan import MISSING_KEPT
from continuous_learning.data.importing.reference_split import (
    DEFAULT_PER_CLASS,
    TEACH_ALL,
    NameSet,
    name_sets,
)
from continuous_learning.data.media.image_collect import check_folder
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.project_models import DETECTION, ProjectClass

BOX_VALUES = 4  # numbers of a box: x, y, width, height

REFUSED_KEPT = 200  # refused boxes listed with their image in the result; the counts always cover all

BOX_DEGENERATE = "box_degenerate"  # the reason code of a box with no area

BOX_OUTSIDE = "box_outside"  # the reason code of a box with nothing inside the image

SUFFIX_FORMATS: dict[str, str] = {".json": COCO, ".xml": CVAT}
EXPORT_FILES: dict[str, str] = {COCO_FILE: COCO, CVAT_FILE: CVAT}
"""The file of a COCO or CVAT export, by name: choosing the folder of the export reads it."""


@dataclass(frozen=True)
class BoxGroup:
    """One class name found, with what it holds.

    Attributes:
        name: the name as first found.
        label: the name without the common prefix when the person asked to strip it, else the name.
        boxes: boxes with this name.
        images: images that have at least one.
        example: the file name of the first such image, to recognise the group.
        suggestion: the proposed mapping.
    """

    name: str
    label: str
    boxes: int
    images: int
    example: str
    suggestion: Suggestion


@dataclass(frozen=True)
class BoxPreview:
    """The dry run of an import with boxes.

    Attributes:
        format: ``coco``, ``yolo``, ``cvat``, ``voc`` or ``labelme``.
        groups: the names found, in the order of first appearance.
        images: images the source lists that were found.
        with_boxes: of those, the ones with at least one box inside the image.
        without_boxes: the ones with none.
        complete: of those, the ones that would be marked complete when the files list every object (a
            refused shape, a box with no area or a box entirely outside the image leaves an image out; none
            when the option "the files list every object" is off).
        boxes: boxes in all groups.
        refused: boxes that cannot be used, by reason: what the reader refused and the boxes entirely outside
            the image (``box_outside``) or with a side of zero (``box_degenerate``), neither counted in the
            groups; a box under one pixel is checked on apply, which knows the size.
        prefix: the prefix shared by every name, or None; only a suggestion.
        strip_prefix: True when the suggestions were made with the prefix removed.
        missing: the images listed that were not found, up to ``MISSING_KEPT``.
        missing_count: how many were not found.
        unlisted: images of a folder chosen as YOLO that has no label file at all, or in the folders of a COCO
            file that the file does not list (not imported).
        names: the class names the source declares.
        names_file: the file a YOLO folder took its names from, or None.
        clipped: boxes that start or end outside the image and would be cut to it when applied.
        ambiguous: the images listed whose name matches more than one file, up to ``MISSING_KEPT``.
        ambiguous_count: how many.
        orphans: label files of a YOLO folder with no image next to them.
        polygons: lines of a YOLO folder that are polygons (0 when it has none or for another format).
        unreadable: the label files of a YOLO folder that are not text, up to ``MISSING_KEPT``.
        unreadable_count: how many.
        unlisted_boxes: COCO annotations of an image the file does not list; they are in ``refused`` too, as
            ``box_image_unlisted``.
        sets: the images by the set of names they show (the empty set: the images of No object), for the count
            of what teaches (``reference_split.plan_sets``, which the apply uses).
        flags: the boxes the source marks with each flag (``occluded``, ``truncated``, ``difficult``).
        background: images of a YOLO folder with no label file, imported with no box (counted in ``images``).
        unlabeled: images an export of this app lists with no label, imported with none (in ``images``).
    """

    format: str
    groups: list[BoxGroup]
    images: int
    with_boxes: int
    without_boxes: int
    complete: int
    boxes: int
    refused: dict[str, int]
    prefix: str | None
    strip_prefix: bool
    missing: list[str]
    missing_count: int
    unlisted: int
    names: list[str]
    names_file: str | None
    clipped: int = 0
    ambiguous: list[str] = field(default_factory=list)
    ambiguous_count: int = 0
    orphans: int = 0
    polygons: int = 0
    unreadable: list[str] = field(default_factory=list)
    unreadable_count: int = 0
    unlisted_boxes: int = 0
    sets: list[NameSet] = field(default_factory=list)
    flags: dict[str, int] = field(default_factory=dict)
    background: int = 0
    unlabeled: int = 0


@dataclass(frozen=True)
class PlannedImage:
    """One image to import with the boxes of the names that were not ignored.

    Attributes:
        candidate: the image file.
        boxes: ``(class id, bbox, flags)`` of each box kept, ``bbox`` relative and not yet clamped.
        complete: True when the image is marked complete (Complete, or No object with no box).
        refused: the reasons the reader refused boxes of the image.
        role: ``teach`` or ``measure`` when the export it comes from says it, else None.
    """

    candidate: Candidate
    boxes: list[tuple[str, tuple[float, float, float, float], frozenset[str]]]
    complete: bool
    refused: list[str]
    role: str | None = None


@dataclass(frozen=True)
class BoxPlan:
    """The images to import and their boxes, ready for the job.

    Attributes:
        images: the images, in the order of the scan.
        skipped: boxes whose name is ignored (or has no choice).
        missing: images the source listed that were not found.
        unlisted: images with no label file (YOLO) or that a COCO file does not list.
        replace_existing: True to replace a different label an image already has.
        created: names of the classes created for this import.
        format: the format read.
        purpose: ``teach_some``, ``measure_all`` or ``teach_all``.
        per_class: images per class that teach, for ``teach_some``.
        seed: the seed of the draw.
        annotation_type: the annotation type the classes and labels belong to.
        all_listed: True when the files list every object of each image (the images are marked complete).
        unlisted_boxes: COCO annotations of an image the file does not list (refused, ``box_image_unlisted``).
        flags: the boxes the source marks with each flag (see ``BoxPreview``).
    """

    images: list[PlannedImage]
    skipped: int
    missing: list[str]
    unlisted: int
    replace_existing: bool
    created: tuple[str, ...]
    format: str
    purpose: str = TEACH_ALL
    per_class: int = DEFAULT_PER_CLASS
    seed: int = 0
    annotation_type: str = DETECTION
    all_listed: bool = True
    unlisted_boxes: int = 0
    flags: dict[str, int] = field(default_factory=dict)


@dataclass
class BoxItem:
    """An image whose boxes passed the geometry check, waiting for the draw.

    Attributes:
        image_id: the image id.
        boxes: the boxes kept, clamped.
        complete: the mark to set.
        group: the group the draw spreads over.
        role: ``teach``, ``measure`` or None (see ``PlannedImage``).
    """

    image_id: str
    boxes: list[BoxInput]
    complete: bool
    group: str
    role: str | None = None


@dataclass
class BoxTally:
    """What the apply counted.

    Attributes:
        outcomes: images by outcome and role.
        boxes: boxes written as examples.
        reference_boxes: boxes kept as reference.
        complete: images marked complete.
        refused: boxes refused, by reason.
        items: the first refused boxes with their image.
        conflicts: the images that had another label.
        merged: the listings of an image already listed under another name, with their box counts.
    """

    outcomes: Counter[str] = field(default_factory=Counter)
    boxes: int = 0
    reference_boxes: int = 0
    complete: int = 0
    refused: Counter[str] = field(default_factory=Counter)
    items: list[JsonObject] = field(default_factory=list)
    conflicts: list[JsonObject] = field(default_factory=list)
    merged: list[JsonObject] = field(default_factory=list)


def check_source(path: str, requested: str | None = None) -> Path:
    """Validate the file or folder given for an import with boxes or shapes.

    Args:
        path: as typed (``~`` is expanded), a full path: a COCO JSON, a CVAT XML, a VOC XML or a folder (YOLO,
            VOC, LabelMe, mask files, or the folder of a COCO or CVAT export).
        requested: the format the person chose, or None to tell it from the path.

    Returns:
        The absolute path; for a folder that holds the ``annotations.json`` (COCO) or ``annotations.xml``
        (CVAT) of an export, that file, unless another format was asked for.

    Raises:
        FolderNotAbsolute: if it is not a full path.
        FolderNotReadable: if a folder cannot be listed.
        FileNotFound: if it does not exist.
        FileNotReadable: if a file cannot be opened.
    """
    found = absolute_path(path)
    if found.is_dir():
        folder = check_folder(path)
        exported = [folder / name for name, kind in EXPORT_FILES.items() if requested in (None, kind)]
        return next((file for file in exported if file.is_file()), folder)
    if not found.is_file():
        raise FileNotFound(path)
    try:
        with found.open("rb"):
            pass
    except OSError as error:
        raise FileNotReadable(path) from error
    return found.resolve()


def _folder_format(folder: Path) -> str:
    """Tell the format of a folder: YOLO when it has label files, else VOC (XML), LabelMe (JSON) or YOLO.

    Args:
        folder: the folder.

    Returns:
        ``yolo`` as soon as a label ``.txt`` file is under it (a README or LICENSE is not one); else ``voc``
        when an ``.xml`` file is, else ``labelme`` when a ``.json`` file is, else ``yolo``.
    """
    kinds: set[str] = set()
    for _, subfolders, files in walk_folder(folder):
        subfolders[:] = [name for name in subfolders if not name.startswith(".")]
        if any(is_label_name(name) for name in files):
            return YOLO
        kinds.update(Path(name).suffix.lower() for name in files)
    if ".xml" in kinds:
        return VOC
    return LABELME if ".json" in kinds else YOLO


def detect_format(path: Path, requested: str | None = None) -> str:
    """Tell the format of a source of boxes.

    Args:
        path: the file or folder.
        requested: the format the person chose, or None to tell it from the path.

    Returns:
        ``coco`` (a ``.json`` file), ``cvat`` (a ``.xml`` file), a folder as ``_folder_format`` says (``voc``,
        ``labelme`` or ``yolo``) or ``requested`` (a LabelMe file must be asked for: a ``.json`` file is
        COCO).

    Raises:
        BoxFormatUnknown: if it cannot be told.
    """
    if requested is not None:
        return requested
    if path.is_dir():
        return _folder_format(path)
    found = SUFFIX_FORMATS.get(path.suffix.lower())
    if found is None:
        raise BoxFormatUnknown(str(path))
    return found


def scan_boxes(
    path: Path,
    annotation_format: str,
    images_folder: Path | None = None,
    polygons_as_boxes: bool = False,
) -> BoxScan:
    """Read a source of boxes with the reader of its format.

    Args:
        path: the COCO JSON or CVAT XML file, the YOLO folder, or the VOC folder (or one VOC XML file).
        annotation_format: ``coco``, ``yolo``, ``cvat``, ``voc`` or ``labelme``.
        images_folder: the folder of the images when they are not next to the file (for YOLO: the labels are
            in ``path``).
        polygons_as_boxes: read a YOLO-seg polygon as the box around it; COCO and CVAT ignore it.

    Returns:
        The scan, with the images the ``manifest.json`` of an export of this app lists as unlabeled or in
        progress left so (``export_marks.py``).

    Raises:
        BoxFormatUnknown: if the format is not one of ``FORMATS`` or does not fit the path (a file for YOLO, a
            folder for COCO or CVAT).
        BoxFileNotReadable: if the source is not in the format.
        BoxFileUnsafe: if a CVAT or VOC XML declares a DOCTYPE or an entity.
        BoxFileUnsupported: if the XML is not CVAT for images.
    """
    folder = path.is_dir()
    if annotation_format not in FORMATS or (
        annotation_format not in (VOC, LABELME) and folder != (annotation_format == YOLO)
    ):
        raise BoxFormatUnknown(str(path))
    if annotation_format == YOLO:
        scan = scan_yolo(path, polygons_as_boxes, images_folder)
    elif annotation_format == VOC:
        scan = scan_voc(path, images_folder)
    elif annotation_format == LABELME:
        scan = scan_labelme(path, images_folder)
    elif annotation_format == COCO:
        scan = scan_coco(path, images_folder)
    else:
        scan = scan_cvat(path, images_folder)
    return mark_boxes(scan, path)


def is_clipped(bbox: Sequence[float]) -> bool:
    """Tell whether a box lies partly outside the image (so it would be cut to it) but not entirely.

    Args:
        bbox: ``x, y, width, height`` relative to the image, not clamped.

    Returns:
        True when the box has an area inside the image and also a part outside; False for a box inside, a box
        with no area, one entirely outside or one that is not four finite numbers.
    """
    if len(bbox) != BOX_VALUES or not all(math.isfinite(value) for value in bbox):
        return False
    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        return False
    inside = max(0.0, x) < min(1.0, x + w) and max(0.0, y) < min(1.0, y + h)
    return inside and (x < 0 or y < 0 or x + w > 1 or y + h > 1)


def has_no_area(bbox: Sequence[float]) -> bool:
    """Tell whether a box is four finite numbers with a zero or negative width or height.

    Args:
        bbox: ``x, y, width, height`` relative to the image.

    Returns:
        True when the apply refuses it as ``box_degenerate`` whatever the size of the image (a box under one
        pixel is checked on apply, which knows the size).
    """
    if len(bbox) != BOX_VALUES or not all(math.isfinite(value) for value in bbox):
        return False
    return bbox[2] <= 0 or bbox[3] <= 0


def is_outside(bbox: Sequence[float]) -> bool:
    """Tell whether a box has an area but none of it is inside the image (the apply refuses it).

    Args:
        bbox: ``x, y, width, height`` relative to the image, not clamped.

    Returns:
        True when the box is four finite numbers with a positive area and no part of it inside the image.
    """
    if len(bbox) != BOX_VALUES or not all(math.isfinite(value) for value in bbox):
        return False
    x, y, w, h = bbox
    if w <= 0 or h <= 0:
        return False
    return max(0.0, x) >= min(1.0, x + w) or max(0.0, y) >= min(1.0, y + h)


def _lists_all(entry: ImageBoxes, has_kept: bool) -> bool:
    """Tell whether an image can be marked complete when the files list every object.

    Args:
        entry: the image as the reader found it.
        has_kept: True when at least one of its boxes is kept (not ignored, not entirely outside the image).

    Returns:
        True when the source does not say the image is in progress, the reader refused no shape of it and it
        either has no box (No object) or keeps one.
    """
    return not entry.in_progress and not entry.refused and (has_kept or not entry.boxes)


def build_box_preview(
    scan: BoxScan, classes: Sequence[ProjectClass], use_prefix: bool = False, all_listed: bool = True
) -> BoxPreview:
    """Make the dry run of an import with boxes: nothing is copied or hashed.

    Args:
        scan: what the reader found.
        classes: the classes of the annotation type of the project.
        use_prefix: make the suggestions with the shared prefix removed from the names.
        all_listed: True when the files list every object of each image; false marks no image complete, as the
            apply does.

    Returns:
        The preview.
    """
    names: dict[str, list[str | int]] = {}
    first: dict[str, str] = {}
    refused: Counter[str] = Counter()
    if scan.unlisted_boxes:
        refused[UNLISTED_IMAGE] = scan.unlisted_boxes
    with_boxes = complete = clipped = empty = 0
    keys_by_image: list[list[str]] = []
    for entry in scan.images:
        refused.update(entry.refused)
        usable = [box for box in entry.boxes if not is_outside(box.bbox) and not has_no_area(box.bbox)]
        for reason, test in ((BOX_OUTSIDE, is_outside), (BOX_DEGENERATE, has_no_area)):
            count = sum(1 for box in entry.boxes if test(box.bbox))
            if count:
                refused[reason] += count
        clipped += sum(1 for box in usable if is_clipped(box.bbox))
        with_boxes += 1 if usable else 0
        complete += 1 if all_listed and _lists_all(entry, bool(usable)) else 0
        empty += 1 if all_listed and not usable and _lists_all(entry, False) else 0
        seen: set[str] = set()
        for box in usable:
            key = normalize_name(box.name)
            if key not in names:
                names[key] = [box.name, 0, 0]
                first[key] = entry.candidate.name
            names[key][1] = int(names[key][1]) + 1
            if key not in seen:
                seen.add(key)
                names[key][2] = int(names[key][2]) + 1
        if seen:
            keys_by_image.append([str(names[key][0]) for key in seen])
    prefix = shared_prefix([str(item[0]) for item in names.values()])
    groups = []
    for key, (name, boxes, images) in numbered_first(names).items():
        label = strip_prefix(str(name), prefix) if use_prefix else str(name)
        groups.append(
            BoxGroup(
                str(name),
                label,
                int(boxes),
                int(images),
                first[key],
                suggest_class(classes, str(name), label),
            )
        )
    return BoxPreview(
        format=scan.format,
        groups=groups,
        images=len(scan.images),
        with_boxes=with_boxes,
        without_boxes=len(scan.images) - with_boxes,
        complete=complete,
        boxes=sum(group.boxes for group in groups),
        refused=dict(refused),
        prefix=prefix,
        strip_prefix=use_prefix and prefix is not None,
        missing=scan.missing[:MISSING_KEPT],
        missing_count=len(scan.missing),
        unlisted=scan.unlisted,
        names=scan.names,
        names_file=scan.names_file,
        clipped=clipped,
        ambiguous=scan.ambiguous[:MISSING_KEPT],
        ambiguous_count=len(scan.ambiguous),
        orphans=scan.orphans,
        polygons=scan.polygons,
        unreadable=scan.unreadable[:MISSING_KEPT],
        unreadable_count=len(scan.unreadable),
        unlisted_boxes=scan.unlisted_boxes,
        sets=name_sets(keys_by_image, [str(item[0]) for item in names.values()], empty),
        flags=scan.flags,
        background=scan.background,
        unlabeled=scan.unlabeled,
    )


def build_box_plan(
    scan: BoxScan,
    by_name: dict[str, str | None],
    created: tuple[str, ...],
    replace_existing: bool,
    purpose: str = TEACH_ALL,
    per_class: int = DEFAULT_PER_CLASS,
    seed: int = 0,
    all_listed: bool = True,
    unlabeled: Sequence[Candidate] = (),
) -> BoxPlan:
    """Keep the boxes whose name maps to a class.

    Args:
        scan: what the reader found.
        by_name: the class id of each normalized name; None or empty for a name that is ignored.
        created: names of the classes created for this import.
        replace_existing: True to replace a different label an image already has.
        purpose: ``teach_some``, ``measure_all`` or ``teach_all``.
        per_class: images per class that teach, for ``teach_some``.
        seed: the seed of the draw.
        all_listed: True when the files list every object of each image, so the images are marked complete.
        unlabeled: more images to import with no box and no mark (to label), after the images of the scan.

    Returns:
        The plan: every image of the scan, with the boxes of the names that were not ignored, then the
        ``unlabeled`` images; boxes of an ignored name are counted as skipped.
    """
    skipped = 0
    planned: list[PlannedImage] = []
    for entry in scan.images:
        kept: list[tuple[str, tuple[float, float, float, float], frozenset[str]]] = []
        for box in entry.boxes:
            class_id = by_name.get(normalize_name(box.name))
            if class_id:
                kept.append((class_id, box.bbox, box.flags))
            else:
                skipped += 1
        complete = all_listed and _lists_all(entry, bool(kept))
        planned.append(PlannedImage(entry.candidate, kept, complete, entry.refused, entry.role))
    planned.extend(PlannedImage(candidate, [], False, []) for candidate in unlabeled)
    return BoxPlan(
        planned,
        skipped,
        [*scan.missing, *scan.ambiguous],  # a name that matches several files is not found either
        scan.unlisted,
        replace_existing,
        created,
        scan.format,
        purpose,
        per_class,
        seed,
        all_listed=all_listed,
        unlisted_boxes=scan.unlisted_boxes,
        flags=scan.flags,
    )
