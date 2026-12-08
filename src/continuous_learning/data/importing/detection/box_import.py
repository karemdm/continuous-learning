"""Import images together with their boxes: the preview, the mapping of names to classes and the apply.

An annotation file (COCO, YOLO, CVAT XML) lists images and, for each, boxes with the *name* of a class. The
readers (``box_coco.py``, ``box_yolo.py``, ``box_cvat.py``) turn them into a ``BoxScan``; the rest is shared,
and follows the import with classes (``labeled_import.py``):

1. **Preview** (``build_box_preview``, a dry run: no file is copied or hashed): the names found with their box
   and image counts, the images with boxes, without and marked complete, the boxes the reader refused with
   the reason, the images listed that were not found, and for each name what to do with it (an existing class
   by name ignoring case and accents, a new class, or ignore it).
2. **Choices** (``ClassChoice``): map each name to an existing class, a new class (created when the import is
   applied) or ignore it (its boxes are not imported). A name without a choice is ignored.
3. **Apply** (``submit_import_boxes``): classes are created, then a job imports the images as any import does
   and sets the boxes of each image: ``human`` with ``via: import`` as examples (a person chose the mapping),
   or kept as a reference label to measure (``labels.py``).

**What the labels are for** is the same choice as for classes: ``teach_some`` (``per_class`` images per class
teach, the rest is kept as hidden reference), ``measure_all`` (all kept to measure) or ``teach_all``. The draw
is ``reference_split.choose_taught`` with one class per image, the rarest of the ones it has in this import
(so the rare classes get their examples); an image with no box is drawn apart. It is reproducible from the
seed.

**Geometry.** Each box is checked with the size the project stored for the image (``boxes.clean_import``): it
is clamped to the image, and one with no area (a side of zero or under one pixel) or entirely outside is
refused. A refused box is never an error of the import: it is counted with its reason (``box_shape``,
``box_crowd``, ``box_invalid``, ``box_degenerate``, ``box_outside``) and the first ones are listed with their
image.

**complete.** An annotation file of these formats lists every object of an image it mentions, so by default
(``all_listed``) every image with boxes is marked ``complete`` (every object is drawn, the rest is background)
and an image the file lists with no box (an empty YOLO label file, a COCO image with no annotation, a CVAT
image with no shape) is marked ``complete`` with no object (No object). An image stays unmarked (In progress
when it has boxes, to label when it has none) when the person says the files do not list every object, and
also when the reader refused a shape of it, or when it had boxes and every one was ignored or left out:
objects of it are missing. Only the images marked ``complete`` teach detection (``Labels.box_dataset``).

The result of the job is the one of ``import_images`` plus ``labels``: ``set``, ``replaced``, ``kept``,
``same``, ``unlabeled`` (images with no box), ``in_import`` (the same bytes listed twice with other boxes),
``taught`` and ``reference`` (images), ``boxes`` and ``reference_boxes``, ``complete``, ``refused`` (a count
per reason), ``refused_items`` (up to 200, each ``{image, reason}``) and ``refused_omitted``, ``skipped``
(boxes of an ignored name), ``classes_created``, ``conflicts`` (up to 200, each ``{image, from, to, kept}``
with box counts), ``missing``, ``missing_count``, ``unlisted`` and the split: ``purpose``, ``per_class``,
``seed``.
"""

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path

from continuous_learning.core.errors import BoxFormatUnknown, FileNotFound, FileNotReadable, InvalidRequest
from continuous_learning.core.scheduler import Job, JobContext, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.importing.classification.labeled_import import (
    CONFLICTS_KEPT,
    KEEP,
    MISSING_KEPT,
    REPLACE,
    ClassChoice,
    Suggestion,
    normalize_name,
    resolve_choices,
    shared_prefix,
    strip_prefix,
    suggest_class,
)
from continuous_learning.data.importing.detection.box_coco import scan_coco
from continuous_learning.data.importing.detection.box_cvat import scan_cvat
from continuous_learning.data.importing.detection.box_scan import (
    COCO,
    CVAT,
    FORMATS,
    YOLO,
    BoxScan,
    ImageBoxes,
)
from continuous_learning.data.importing.detection.box_yolo import scan_yolo
from continuous_learning.data.importing.jobs import (
    ensure_no_import,
    place_in_task,
    report_result,
    submit_import,
    target_params,
)
from continuous_learning.data.importing.reference_split import (
    DEFAULT_PER_CLASS,
    MEASURE_ALL,
    PURPOSES,
    TEACH_ALL,
    Labelled,
    choose_taught,
    default_seed,
    group_of,
)
from continuous_learning.data.media.image_collect import check_folder
from continuous_learning.data.media.image_records import Candidate
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.boxes import BoxInput, clean_import
from continuous_learning.labeling.classes.constants import IMPORT, KEPT, REPLACED, SAME, SET
from continuous_learning.labeling.classes.constants import MEASURE_ALL as REFERENCE_ALL
from continuous_learning.labeling.classes.constants import MEASURE_SOME as REFERENCE_SOME
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.groups import load_groups
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import DETECTION, ProjectClass
from continuous_learning.projects.tasks import ImportTarget

BOX_VALUES = 4  # numbers of a box: x, y, width, height
REFUSED_KEPT = 200  # refused boxes listed with their image in the result; the counts always cover all
BOX_DEGENERATE = "box_degenerate"  # the reason code of a box with no area
BOX_OUTSIDE = "box_outside"  # the reason code of a box with nothing inside the image
NO_BOX = ""  # the class of the draw for an image with no box
SUFFIX_FORMATS: dict[str, str] = {".json": COCO, ".xml": CVAT}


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
        drawn: images the draw of what teaches counts for this name: the ones where it is the rarest name
            (each image is in one group, as in the apply), so the groups add up to the images with boxes.
    """

    name: str
    label: str
    boxes: int
    images: int
    example: str
    suggestion: Suggestion
    drawn: int = 0


@dataclass(frozen=True)
class BoxPreview:
    """The dry run of an import with boxes.

    Attributes:
        format: ``coco``, ``yolo`` or ``cvat``.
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
        unlisted: images of a YOLO folder with no label file (not imported).
        names: the class names the source declares.
        names_file: the file a YOLO folder took its names from, or None.
        clipped: boxes that start or end outside the image and would be cut to it when applied.
        ambiguous: the images listed whose name matches more than one file, up to ``MISSING_KEPT``.
        ambiguous_count: how many.
        orphans: label files of a YOLO folder with no image next to them.
        polygons: lines of a YOLO folder that are polygons (0 when it has none or for another format).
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


@dataclass(frozen=True)
class PlannedImage:
    """One image to import with the boxes of the names that were not ignored.

    Attributes:
        candidate: the image file.
        boxes: ``(class id, bbox)`` of each box kept, ``bbox`` relative and not yet clamped.
        complete: True when the image is marked complete (Complete, or No object with no box).
        refused: the reasons the reader refused boxes of the image.
    """

    candidate: Candidate
    boxes: list[tuple[str, tuple[float, float, float, float]]]
    complete: bool
    refused: list[str]


@dataclass(frozen=True)
class BoxPlan:
    """The images to import and their boxes, ready for the job.

    Attributes:
        images: the images, in the order of the scan.
        skipped: boxes whose name is ignored (or has no choice).
        missing: images the source listed that were not found.
        unlisted: images with no label file (YOLO).
        replace_existing: True to replace a different label an image already has.
        created: names of the classes created for this import.
        format: the format read.
        purpose: ``teach_some``, ``measure_all`` or ``teach_all``.
        per_class: images per class that teach, for ``teach_some``.
        seed: the seed of the draw.
        annotation_type: the annotation type the classes and labels belong to.
        all_listed: True when the files list every object of each image (the images are marked complete).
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


@dataclass
class _Item:
    """An image whose boxes passed the geometry check, waiting for the draw.

    Attributes:
        image_id: the image id.
        boxes: the boxes kept, clamped.
        complete: the mark to set.
        group: the group the draw spreads over.
        stratum: the class the draw counts it for.
    """

    image_id: str
    boxes: list[BoxInput]
    complete: bool
    group: str
    stratum: str = NO_BOX


@dataclass
class _Tally:
    """What the apply counted.

    Attributes:
        outcomes: images by outcome and role.
        boxes: boxes written as examples.
        reference_boxes: boxes kept as reference.
        complete: images marked complete.
        refused: boxes refused, by reason.
        items: the first refused boxes with their image.
        conflicts: the images that had another label.
    """

    outcomes: Counter[str] = field(default_factory=Counter)
    boxes: int = 0
    reference_boxes: int = 0
    complete: int = 0
    refused: Counter[str] = field(default_factory=Counter)
    items: list[JsonObject] = field(default_factory=list)
    conflicts: list[JsonObject] = field(default_factory=list)


def check_source(path: str) -> Path:
    """Validate the file or folder given for an import with boxes.

    Args:
        path: as typed (``~`` is expanded): a COCO JSON, a CVAT XML or a YOLO folder.

    Returns:
        The absolute path.

    Raises:
        FolderNotReadable: if a folder cannot be listed.
        FileNotFound: if it does not exist.
        FileNotReadable: if a file cannot be opened.
    """
    found = Path(path).expanduser()
    if found.is_dir():
        return check_folder(path)
    if not found.is_file():
        raise FileNotFound(path)
    try:
        with found.open("rb"):
            pass
    except OSError as error:
        raise FileNotReadable(path) from error
    return found.resolve()


def detect_format(path: Path, requested: str | None = None) -> str:
    """Tell the format of a source of boxes.

    Args:
        path: the file or folder.
        requested: the format the person chose, or None to tell it from the path.

    Returns:
        ``coco`` (a ``.json`` file), ``cvat`` (a ``.xml`` file), ``yolo`` (a folder) or ``requested``.

    Raises:
        BoxFormatUnknown: if it cannot be told.
    """
    if requested is not None:
        return requested
    if path.is_dir():
        return YOLO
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
        path: the COCO JSON or CVAT XML file, or the YOLO folder.
        annotation_format: ``coco``, ``yolo`` or ``cvat``.
        images_folder: the folder of the images when they are not next to the file (COCO and CVAT).
        polygons_as_boxes: read a YOLO-seg polygon as the box around it; COCO and CVAT ignore it.

    Returns:
        The scan.

    Raises:
        BoxFormatUnknown: if the format is not one of ``FORMATS`` or does not fit the path (a file for YOLO, a
            folder for COCO or CVAT).
        BoxFileNotReadable: if the source is not in the format.
        BoxFileUnsafe: if a CVAT XML declares a DOCTYPE or an entity.
        BoxFileUnsupported: if the XML is not CVAT for images.
    """
    folder = path.is_dir()
    if annotation_format not in FORMATS or folder != (annotation_format == YOLO):
        raise BoxFormatUnknown(str(path))
    if annotation_format == YOLO:
        return scan_yolo(path, polygons_as_boxes)
    if annotation_format == COCO:
        return scan_coco(path, images_folder)
    return scan_cvat(path, images_folder)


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
        True when the reader refused no shape of the image and it either has no box (No object) or keeps one.
    """
    return not entry.refused and (has_kept or not entry.boxes)


def _drawn_per_name(keys_by_image: Sequence[set[str]]) -> Counter[str]:
    """Count, per name, the images the draw of what teaches counts for it: where it is the rarest name.

    This is the rule of the apply (``_rarest``), so the preview can say how many images teach and how many
    are kept to measure as the apply will.

    Args:
        keys_by_image: the names (normalised) of the usable boxes of each image with boxes.

    Returns:
        The images per name; the counts add up to the number of images.
    """
    count: Counter[str] = Counter()
    for keys in keys_by_image:
        count.update(keys)
    return Counter(min(keys, key=lambda name: (count[name], name)) for keys in keys_by_image)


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
    with_boxes = complete = clipped = 0
    keys_by_image: list[set[str]] = []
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
            keys_by_image.append(seen)
    drawn = _drawn_per_name(keys_by_image)
    prefix = shared_prefix([str(item[0]) for item in names.values()])
    groups = []
    for key, (name, boxes, images) in names.items():
        label = strip_prefix(str(name), prefix) if use_prefix else str(name)
        groups.append(
            BoxGroup(
                str(name),
                label,
                int(boxes),
                int(images),
                first[key],
                suggest_class(classes, str(name), label),
                drawn[key],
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

    Returns:
        The plan: every image of the scan, with the boxes of the names that were not ignored; boxes of an
        ignored name are counted as skipped.
    """
    skipped = 0
    planned: list[PlannedImage] = []
    for entry in scan.images:
        kept: list[tuple[str, tuple[float, float, float, float]]] = []
        for box in entry.boxes:
            class_id = by_name.get(normalize_name(box.name))
            if class_id:
                kept.append((class_id, box.bbox))
            else:
                skipped += 1
        complete = all_listed and _lists_all(entry, bool(kept))
        planned.append(PlannedImage(entry.candidate, kept, complete, entry.refused))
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
    )


def _rarest(items: Sequence[_Item]) -> None:
    """Give each image the class it is drawn for: the rarest of the ones it has in this import.

    Args:
        items: the images with boxes (the ones with none keep ``NO_BOX``); changed in place.
    """
    count: Counter[str] = Counter()
    for item in items:
        count.update({box.class_id for box in item.boxes})
    for item in items:
        if item.boxes:
            item.stratum = min({box.class_id for box in item.boxes}, key=lambda name: (count[name], name))


def _items(
    images: Images, plan: BoxPlan, project_id: str, resolved: dict[int, str], tally: _Tally
) -> list[_Item]:
    """Check the boxes of every image that was imported and keep the ones that can be labels.

    The first listing of an image wins when the same bytes were listed twice with other boxes.

    Args:
        images: the image store (for the size of each image and its name).
        plan: the plan.
        project_id: the project id.
        resolved: image id by position, from the report of the import.
        tally: what is counted; ``refused``, ``items`` and the outcomes ``unlabeled`` and ``in_import``.

    Returns:
        The images with boxes or marked complete, in the order of the files.
    """
    records = images.load(project_id)
    near = load_groups(images.projects.path_of(project_id))
    by_image = near.by_image if near is not None else None
    chosen: dict[str, _Item] = {}
    for position in sorted(resolved):
        image_id, planned = resolved[position], plan.images[position]
        record = records[image_id]
        for reason in planned.refused:
            tally.refused[reason] += 1
            if len(tally.items) < REFUSED_KEPT:
                tally.items.append({"image": record.name, "reason": reason})
        found = [BoxInput(None, name, bbox, via=IMPORT) for name, bbox in planned.boxes]
        kept, refused = clean_import(found, record.width, record.height)
        for _, reason in refused:
            tally.refused[reason] += 1
            if len(tally.items) < REFUSED_KEPT:
                tally.items.append({"image": record.name, "reason": reason})
        if not kept and not (planned.complete and not planned.boxes):
            tally.outcomes["unlabeled"] += 1
            continue
        if image_id in chosen:
            tally.outcomes["in_import"] += 1
            continue
        group = group_of(image_id, planned.candidate.group, by_image)
        chosen[image_id] = _Item(image_id, kept, planned.complete, group)
    items = list(chosen.values())
    _rarest(items)
    return items


def _conflict(name: str, before: int, after: int, kept: bool) -> JsonObject:
    """Describe a conflict for the result of the job.

    Args:
        name: the file name of the image.
        before: how many boxes it had.
        after: how many boxes the import brought.
        kept: True when the label it had stays.

    Returns:
        The JSON object of the conflict.
    """
    return {"image": name, "from": before, "to": after, "kept": kept}


def _label_all(
    images: Images,
    labels: Labels,
    project_id: str,
    plan: BoxPlan,
    resolved: dict[int, str],
    context: JobContext,
) -> tuple[_Tally, bool]:
    """Set the boxes of every image the import resolved: the ones that teach as labels, the rest as reference.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project id.
        plan: the plan.
        resolved: image id by candidate position, from the report of the import.
        context: the context of the job.

    Returns:
        What was counted and True when the job was cancelled before every image was labelled.
    """
    tally = _Tally()
    items = _items(images, plan, project_id, resolved, tally)
    taught = choose_taught(
        [Labelled(item.image_id, item.stratum, item.group) for item in items],
        plan.purpose,
        plan.per_class,
        plan.seed,
    )
    via = REFERENCE_SOME if plan.purpose != MEASURE_ALL else REFERENCE_ALL
    records = images.load(project_id)
    for done, item in enumerate(items):
        if context.cancelled():
            return tally, True
        context.progress(done, len(items), "labels")
        if item.image_id not in taught:
            tally.outcomes["reference"] += 1
            tally.reference_boxes += len(item.boxes)
            tally.complete += 1 if item.complete else 0
            labels.import_box_reference(
                project_id,
                item.image_id,
                item.boxes,
                item.complete,
                via,
                annotation_type=plan.annotation_type,
            )
            continue
        tally.outcomes["taught"] += 1
        result = labels.import_boxes(
            project_id,
            item.image_id,
            item.boxes,
            item.complete,
            plan.replace_existing,
            annotation_type=plan.annotation_type,
        )
        tally.outcomes[result.outcome] += 1
        if result.outcome != KEPT:
            tally.boxes += len(item.boxes)
            tally.complete += 1 if item.complete else 0
        if result.outcome in (KEPT, REPLACED):
            name = records[item.image_id].name
            tally.conflicts.append(_conflict(name, result.previous, result.boxes, result.outcome == KEPT))
    context.progress(len(items), len(items), "labels")
    return tally, False


def run_import_boxes(
    images: Images,
    labels: Labels,
    project_id: str,
    plan: BoxPlan,
    context: JobContext,
    target: ImportTarget | None = None,
) -> JsonObject:
    """Import the images of a plan and set their boxes.

    The progress counts the images of the import, then the images labelled (unit ``labels``). A cancel stops
    either step; what was imported and labelled before it is kept.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project to import into.
        plan: what to import and the boxes of each image.
        context: the context of the job.
        target: the task that gets the new images (the duplicates keep their task).

    Returns:
        The result of the job: ``report_result`` of the import plus ``task`` and ``labels`` (see the module
        text).

    Raises:
        ProjectNotFound: if the project is gone by now.
        DiskFull: if the disk has no space left.
    """
    report = images.ingest(
        project_id,
        [item.candidate for item in plan.images],
        context.progress,
        context.cancelled,
        0,
        False,
        partial(place_in_task, project_id, target),
    )
    tally, stopped = _label_all(images, labels, project_id, plan, report.resolved, context)
    report.cancelled = report.cancelled or stopped
    result = report_result(report)
    shown = tally.items
    outcomes = tally.outcomes
    result["labels"] = {
        "format": plan.format,
        "set": outcomes[SET],
        "replaced": outcomes[REPLACED],
        "kept": outcomes[KEPT],
        "same": outcomes[SAME],
        "unlabeled": outcomes["unlabeled"],
        "in_import": outcomes["in_import"],
        "purpose": plan.purpose,
        "per_class": plan.per_class,
        "seed": plan.seed,
        "taught": outcomes["taught"],
        "reference": outcomes["reference"],
        "boxes": tally.boxes,
        "reference_boxes": tally.reference_boxes,
        "complete": tally.complete,
        "all_listed": plan.all_listed,
        "refused": dict(tally.refused),
        "refused_items": shown,
        "refused_omitted": max(0, sum(tally.refused.values()) - len(shown)),
        "skipped": plan.skipped,
        "classes_created": list(plan.created),
        "replace": plan.replace_existing,
        "conflicts": tally.conflicts[:CONFLICTS_KEPT],
        "conflicts_omitted": max(0, len(tally.conflicts) - CONFLICTS_KEPT),
        "missing": plan.missing[:MISSING_KEPT],
        "missing_omitted": max(0, len(plan.missing) - MISSING_KEPT),
        "missing_count": len(plan.missing),
        "unlisted": plan.unlisted,
    }
    return result


def submit_import_boxes(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    classes: Classes,
    project_id: str,
    scan: BoxScan,
    choices: Sequence[ClassChoice],
    replace_existing: bool,
    params: dict[str, str | int],
    annotation_type: str = DETECTION,
    target: ImportTarget | None = None,
    purpose: str = TEACH_ALL,
    per_class: int = DEFAULT_PER_CLASS,
    seed: int | None = None,
    all_listed: bool = True,
) -> Job:
    """Create the new classes and queue the import of a scan with its boxes.

    Every choice is validated before any class is created, so a bad request changes nothing.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        classes: the classes of the workspace.
        project_id: the project to import into.
        scan: what the reader found.
        choices: what to do with each name found (``unlabeled`` counts as ignore).
        replace_existing: True to replace a different label an image already has, False to keep it.
        params: what the interface shows about the job (``source``, ``path``...); ``labeled`` and ``type`` are
            added.
        annotation_type: the annotation type whose classes are created and whose labels are set.
        target: the task that gets the new images, as checked by ``Tasks.target``.
        purpose: ``teach_some`` (``per_class`` images per class teach, the rest is kept to measure),
            ``measure_all`` or ``teach_all`` (the default of this function).
        per_class: images per class that teach, for ``teach_some``.
        seed: the seed of the draw; None takes the one of the project.
        all_listed: True (the default) when the files list every object of each image: the images are marked
            complete (No object when an image has no box). False leaves them In progress.

    Returns:
        The queued ``import_images`` job.

    Raises:
        ProjectNotFound: if there is no such project.
        ImportInProgress: if the project already has an import queued or running (nothing is created).
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not a set of boxes.
        ClassNotFound: if an ``existing`` choice names a class the annotation type does not have.
        NameEmpty: if a new class has an empty name.
        NameTooLong: if a new class has a name that is too long.
        InvalidRequest: if ``purpose`` is not one of ``PURPOSES`` or ``per_class`` is less than 1.
    """
    if purpose not in PURPOSES or per_class < 1:
        raise InvalidRequest("purpose" if purpose not in PURPOSES else "per_class")
    ensure_no_import(scheduler, images, project_id)
    found = {normalize_name(box.name) for entry in scan.images for box in entry.boxes}
    resolved = resolve_choices(classes, project_id, choices, found, annotation_type, boxes=True)
    drawn = default_seed(project_id) if seed is None else seed
    plan = build_box_plan(
        scan, resolved.by_name, resolved.created, replace_existing, purpose, per_class, drawn, all_listed
    )
    run = partial(run_import_boxes, images, labels, project_id, plan, target=target)
    shown: dict[str, str | int] = {
        **params,
        **target_params(target),
        "labeled": 1,
        "format": scan.format,
        "type": annotation_type,
        "conflicts": REPLACE if replace_existing else KEEP,
        "purpose": purpose,
        "per_class": per_class,
        "seed": drawn,
        "all_listed": int(all_listed),
    }
    return submit_import(scheduler, images, project_id, run, shown)
