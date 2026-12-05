"""Import images together with their polygons and masks: the preview, the mapping of names and the apply.

The readers (``shape_coco.py``, ``shape_yolo.py``, ``shape_cvat.py``, ``shape_masks.py``) turn a source into
a ``ShapeScan``; the rest follows the import with boxes (``box_import.py``): the same preview of names with
the proposed classes, the same choices (an existing class, a new class or ignore), the same choice of what
the labels are for (``teach_some``, ``measure_all``, ``teach_all``, drawn by the rarest class of each image)
and the same ``import_images`` job, with progress and cancel.

**What is stored.** A type of instances keeps each object: a polygon of one ring stays a polygon (its vertices
relative to the image, clamped to it); a polygon in several parts, a run-length and the regions of a mask file
become masks, and in a mask file each part of a value (pixels joined by a side) is one object. A COCO
``iscrowd`` region is many objects, not one, and is refused (``shape_crowd``). A semantic type keeps one mask
per class: the shapes of the image are painted in the order of the source (CVAT z-order then document order,
COCO annotation id, YOLO-seg line order), the later one winning where two overlap, so each pixel has one
class; inside one polygon the even-odd rule cuts the holes. Overlaps between different classes are reported:
the preview counts the images that have some ("the later one is kept") and the result lists those images with
the overlapped pixels for each pair of classes. Overlapping instances are kept as they are.

**Refused shapes.** A shape the reader could not use is counted with its reason (``shape_scan``); a shape with
no pixel inside the image is refused when the import is applied (``shape_empty``), as is one whose geometry
does not fit the image (``shape_invalid``). An image keeps being imported with the shapes that remain.

**complete.** As for boxes, the formats list every object of an image, so by default (``all_listed``) an image
is marked complete, and one with no shape is No object; a refused shape or an image whose every shape was
ignored leaves it unmarked. Only an image marked complete teaches.

The result of the job is the one of ``import_images`` plus ``labels``: the counts of the import with boxes
(``set``, ``replaced``, ``kept``, ``same``, ``unlabeled``, ``in_import``, ``taught``, ``reference``,
``complete``, ``refused``, ``refused_items``, ``skipped``, ``classes_created``, ``conflicts``, ``missing``...)
with ``objects`` and ``reference_objects`` for the shapes written, ``shapes: true``, and ``overlaps`` (up to
200 images, each ``{image, pairs: [{under, over, pixels}]}`` with class names), ``overlaps_omitted`` and
``overlap_images``.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import cast

import numpy as np

from continuous_learning.core.errors import (
    AppError,
    BoxFormatUnknown,
    InvalidRequest,
    ShapeDegenerate,
    ShapeInvalid,
)
from continuous_learning.core.scheduler import Job, JobContext, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.images import Candidate, Images
from continuous_learning.data.importing.box_scan import COCO, YOLO
from continuous_learning.data.importing.jobs import (
    ensure_no_import,
    place_in_task,
    report_result,
    submit_import,
    target_params,
)
from continuous_learning.data.importing.labeled_import import (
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
from continuous_learning.data.importing.mask_import import parts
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
from continuous_learning.data.importing.shape_coco import scan_coco_shapes
from continuous_learning.data.importing.shape_cvat import scan_cvat_shapes
from continuous_learning.data.importing.shape_masks import scan_mask_folder
from continuous_learning.data.importing.shape_scan import (
    MASKS,
    RINGS,
    SHAPE_CROWD,
    SHAPE_EMPTY,
    SHAPE_FORMATS,
    SHAPE_INVALID,
    VALUES,
    RawShape,
    Rings,
    ShapeScan,
    shape_mask,
)
from continuous_learning.data.importing.shape_yolo import scan_yolo_shapes
from continuous_learning.labeling.labels import KEPT, REPLACED, SAME, SET, Labels
from continuous_learning.labeling.labels import MEASURE_ALL as REFERENCE_ALL
from continuous_learning.labeling.labels import MEASURE_SOME as REFERENCE_SOME
from continuous_learning.labeling.shapes import (
    IMPORT,
    MASK,
    POLYGON,
    Mask,
    ShapeInput,
    clean_ring,
)
from continuous_learning.ml.groups import load_groups
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.projects import INSTANCE_SEGMENTATION, ProjectClass
from continuous_learning.projects.tasks import ImportTarget

REFUSED_KEPT = 200  # refused shapes and overlapped images listed in the result; the counts cover all
NO_SHAPE = ""  # the class of the draw for an image with no shape
MASKS_STORED = "masks"  # what a semantic type stores
AS_FOUND = "as_found"  # what a type of instances stores: polygons stay polygons, masks stay masks


@dataclass(frozen=True)
class ShapeGroup:
    """One class name found, with what it holds.

    Attributes:
        name: the name as first found.
        label: the name without the common prefix when the person asked to strip it, else the name.
        shapes: shapes with this name.
        images: images that have at least one.
        example: the file name of the first such image.
        suggestion: the proposed mapping.
        known: False when the source declares class names and this one is not among them (a value or a class
            number with no name).
    """

    name: str
    label: str
    shapes: int
    images: int
    example: str
    suggestion: Suggestion
    known: bool = True


@dataclass(frozen=True)
class ShapePreview:
    """The dry run of an import with polygons and masks.

    Attributes:
        format: ``coco``, ``yolo``, ``cvat`` or ``masks``.
        groups: the names found, in the order of first appearance.
        images: images the source lists that were found.
        with_shapes: of those, the ones with at least one shape.
        without_shapes: the ones with none.
        complete: the ones that would be marked complete when the files list every object.
        shapes: shapes in all groups.
        polygons: of those, the polygons of one ring (a polygon in several parts counts as a mask).
        masks: the others: run-lengths, CVAT masks, regions of mask files and polygons in several parts.
        refused: shapes that cannot be used, by reason.
        stored_as: ``masks`` (a semantic type: one mask per class) or ``as_found``.
        overlaps: images where shapes of different names overlap (semantic types only).
        overlap_images: their file names, up to ``MISSING_KEPT``.
        prefix: the prefix shared by every name, or None.
        strip_prefix: True when the suggestions were made with the prefix removed.
        missing: the images listed that were not found, up to ``MISSING_KEPT``.
        missing_count: how many were not found.
        unlisted: images of a folder with no label or mask file (not imported).
        names: the class names the source declares.
        names_file: the file the names of a folder came from, or None.
        ambiguous: the images listed whose name matches more than one file, up to ``MISSING_KEPT``.
        ambiguous_count: how many.
        orphans: label files with no image (YOLO-seg) or masks that matched several images (mask folder).
    """

    format: str
    groups: list[ShapeGroup]
    images: int
    with_shapes: int
    without_shapes: int
    complete: int
    shapes: int
    polygons: int
    masks: int
    refused: dict[str, int]
    stored_as: str
    overlaps: int
    overlap_images: list[str]
    prefix: str | None
    strip_prefix: bool
    missing: list[str]
    missing_count: int
    unlisted: int
    names: list[str]
    names_file: str | None
    ambiguous: list[str] = field(default_factory=list)
    ambiguous_count: int = 0
    orphans: int = 0


@dataclass(frozen=True)
class PlannedShapes:
    """One image to import with the shapes of the names that were not ignored.

    Attributes:
        candidate: the image file.
        shapes: ``(class id, shape)`` of each shape kept, in the order of the source.
        complete: True when the image is marked complete.
        refused: the reasons the reader refused shapes of the image.
    """

    candidate: Candidate
    shapes: list[tuple[str, RawShape]]
    complete: bool
    refused: list[str]


@dataclass(frozen=True)
class ShapePlan:
    """The images to import and their shapes, ready for the job.

    Attributes:
        images: the images, in the order of the scan.
        skipped: shapes whose name is ignored.
        missing: images the source listed that were not found.
        unlisted: images with no label or mask file.
        replace_existing: True to replace a different label an image already has.
        created: names of the classes created for this import.
        format: the format read.
        annotation_type: the segmentation type the labels go to.
        purpose: ``teach_some``, ``measure_all`` or ``teach_all``.
        per_class: images per class that teach, for ``teach_some``.
        seed: the seed of the draw.
        all_listed: True when the files list every object of each image.
    """

    images: list[PlannedShapes]
    skipped: int
    missing: list[str]
    unlisted: int
    replace_existing: bool
    created: tuple[str, ...]
    format: str
    annotation_type: str
    purpose: str = TEACH_ALL
    per_class: int = DEFAULT_PER_CLASS
    seed: int = 0
    all_listed: bool = True


@dataclass(frozen=True)
class Objects:
    """The objects of one image, ready for the label store.

    Attributes:
        shapes: the polygons and masks.
        refused: the reason of each shape that could not be used.
        overlaps: overlapped pixels by ``(class under, class over)`` (semantic types).
    """

    shapes: list[ShapeInput]
    refused: list[str]
    overlaps: Counter[tuple[str, str]]


@dataclass
class _Item:
    """An image waiting for the draw.

    Attributes:
        image_id: the image id.
        planned: the image as planned.
        group: the group the draw spreads over.
        stratum: the class the draw counts it for.
    """

    image_id: str
    planned: PlannedShapes
    group: str
    stratum: str = NO_SHAPE


@dataclass
class _Tally:
    """What the apply counted.

    Attributes:
        outcomes: images by outcome and role.
        objects: objects written as examples.
        reference_objects: objects kept as reference.
        complete: images marked complete.
        refused: shapes refused, by reason.
        items: the first refused shapes with their image.
        conflicts: the images that had another label.
        overlaps: the first images with overlapping classes and their pixels.
        overlap_images: how many images had overlapping classes.
    """

    outcomes: Counter[str] = field(default_factory=Counter)
    objects: int = 0
    reference_objects: int = 0
    complete: int = 0
    refused: Counter[str] = field(default_factory=Counter)
    items: list[JsonObject] = field(default_factory=list)
    conflicts: list[JsonObject] = field(default_factory=list)
    overlaps: list[JsonObject] = field(default_factory=list)
    overlap_images: int = 0

    def refuse(self, image: str, reason: str) -> None:
        """Count a refused shape and keep the first ones with their image.

        Args:
            image: the file name of the image.
            reason: the reason code.
        """
        self.refused[reason] += 1
        if len(self.items) < REFUSED_KEPT:
            self.items.append({"image": image, "reason": reason})


def scan_shapes(path: Path, annotation_format: str, images_folder: Path | None = None) -> ShapeScan:
    """Read a source of polygons and masks with the reader of its format.

    Args:
        path: the COCO JSON or CVAT XML file, or the YOLO-seg or mask folder.
        annotation_format: ``coco``, ``yolo``, ``cvat`` or ``masks``.
        images_folder: the folder of the images when they are not next to the file (COCO and CVAT).

    Returns:
        The scan.

    Raises:
        BoxFormatUnknown: if the format is not one of ``SHAPE_FORMATS`` or does not fit the path (a folder
            for YOLO-seg and mask files, a file for COCO and CVAT).
        BoxFileNotReadable: if the source is not in the format.
        BoxFileUnsafe: if a CVAT XML declares a DOCTYPE or an entity.
        BoxFileUnsupported: if the XML is not CVAT for images.
    """
    folder = path.is_dir()
    if annotation_format not in SHAPE_FORMATS or folder != (annotation_format in (YOLO, MASKS)):
        raise BoxFormatUnknown(str(path))
    if annotation_format == YOLO:
        return scan_yolo_shapes(path)
    if annotation_format == MASKS:
        return scan_mask_folder(path)
    if annotation_format == COCO:
        return scan_coco_shapes(path, images_folder)
    return scan_cvat_shapes(path, images_folder)


def is_polygon(shape: RawShape) -> bool:
    """Tell whether a shape is stored as a polygon by a type of instances.

    Args:
        shape: the shape.

    Returns:
        True for a polygon of one ring.
    """
    return shape.kind == RINGS and len(shape.data) == 1


def paint(
    layers: Sequence[tuple[str, Mask]], width: int, height: int
) -> tuple[dict[str, Mask], Counter[tuple[str, str]]]:
    """Paint shapes in order into one class per pixel, the later one winning, and count the overlaps.

    Args:
        layers: ``(class, pixels)`` of each shape, in the order of the source.
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        The pixels of each class that kept some, in the order the classes were first met, and the pixels
        painted over by ``(class under, class over)``; a class painted over itself is not an overlap.
    """
    numbers: dict[str, int] = {}
    painted = np.zeros((height, width), dtype=np.int32)
    overlaps: Counter[tuple[str, str]] = Counter()
    for key, mask in layers:
        number = numbers.setdefault(key, len(numbers) + 1)
        under = painted[mask]
        covered = under[(under != 0) & (under != number)]
        if covered.size:
            names = {value: name for name, value in numbers.items()}
            values, counts = np.unique(covered, return_counts=True)
            for value, count in zip(values.tolist(), counts.tolist(), strict=True):
                overlaps[(names[value], key)] += count
        painted[mask] = number
    kept = {key: painted == number for key, number in numbers.items()}
    return {key: mask for key, mask in kept.items() if mask.any()}, overlaps


def _instance(
    class_id: str, shape: RawShape, width: int, height: int, files: dict[Path, np.ndarray]
) -> list[ShapeInput] | str:
    """Turn one shape into the objects of a type of instances.

    Args:
        class_id: the class.
        shape: the shape.
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        files: the mask files already read.

    Returns:
        The objects (one, or one per part of the value of a mask file), or the reason it was refused.

    Raises:
        ValueError: if the geometry does not fit the image.
        OSError: if a mask file cannot be read.
    """
    if shape.crowd:
        return SHAPE_CROWD
    if is_polygon(shape):
        ring = cast(Rings, shape.data)[0]
        try:
            clean_ring(ring, 0, width, height)
        except ShapeDegenerate:
            return SHAPE_EMPTY
        except ShapeInvalid:
            pass  # more vertices than a polygon keeps: stored as a mask
        else:
            return [ShapeInput(None, class_id, POLYGON, points=[list(point) for point in ring], via=IMPORT)]
    mask = shape_mask(shape, width, height, files)
    if not mask.any():
        return SHAPE_EMPTY
    pieces = parts(mask) if shape.kind == VALUES else [mask]
    return [ShapeInput(None, class_id, MASK, mask=piece, via=IMPORT) for piece in pieces]


def build_objects(
    shapes: Sequence[tuple[str, RawShape]], annotation_type: str, width: int, height: int
) -> Objects:
    """Turn the shapes of an image into the objects of its label.

    Args:
        shapes: ``(class id, shape)`` in the order of the source.
        annotation_type: ``instance_segmentation`` (each object kept) or ``semantic_segmentation`` (one mask
            per class, the later shape winning).
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        The objects, the reasons of the shapes refused and, for a semantic type, the overlaps.
    """
    files: dict[Path, np.ndarray] = {}
    refused: list[str] = []
    found: list[ShapeInput] = []
    layers: list[tuple[str, Mask]] = []
    for class_id, shape in shapes:
        try:
            if annotation_type == INSTANCE_SEGMENTATION:
                made = _instance(class_id, shape, width, height, files)
                if isinstance(made, str):
                    refused.append(made)
                else:
                    found.extend(made)
                continue
            mask = shape_mask(shape, width, height, files)
        except (ValueError, OSError, SyntaxError):
            refused.append(SHAPE_INVALID)
            continue
        if mask.any():
            layers.append((class_id, mask))
        else:
            refused.append(SHAPE_EMPTY)
    if annotation_type == INSTANCE_SEGMENTATION:
        return Objects(found, refused, Counter())
    painted, overlaps = paint(layers, width, height)
    regions = [ShapeInput(None, class_id, MASK, mask=mask, via=IMPORT) for class_id, mask in painted.items()]
    return Objects(regions, refused, overlaps)


def _lists_all(refused: Sequence[str], has_kept: bool, had_shapes: bool) -> bool:
    """Tell whether an image can be marked complete when the files list every object.

    Args:
        refused: the reasons the reader refused shapes of the image.
        has_kept: True when at least one of its shapes is kept.
        had_shapes: True when the source gave it shapes.

    Returns:
        True when no shape was refused and it either has no shape (No object) or keeps one.
    """
    return not refused and (has_kept or not had_shapes)


def _overlaps_of(entry_shapes: Sequence[RawShape], width: int, height: int) -> bool:
    """Tell whether shapes of different names of an image overlap.

    Args:
        entry_shapes: the shapes of the image.
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        True when a shape paints over pixels of another name; a shape that cannot be read is left out.
    """
    if len({normalize_name(shape.name) for shape in entry_shapes}) < 2:
        return False
    files: dict[Path, np.ndarray] = {}
    layers: list[tuple[str, Mask]] = []
    for shape in entry_shapes:
        try:
            layers.append((normalize_name(shape.name), shape_mask(shape, width, height, files)))
        except (ValueError, OSError, SyntaxError):
            continue
    return bool(paint(layers, width, height)[1])


def build_shape_preview(
    scan: ShapeScan,
    classes: Sequence[ProjectClass],
    annotation_type: str,
    use_prefix: bool = False,
    all_listed: bool = True,
) -> ShapePreview:
    """Make the dry run of an import with polygons and masks: nothing is copied or hashed.

    Args:
        scan: what the reader found.
        classes: the classes of the annotation type of the project.
        annotation_type: the segmentation type (a semantic one counts the images with overlaps).
        use_prefix: make the suggestions with the shared prefix removed from the names.
        all_listed: True when the files list every object of each image.

    Returns:
        The preview.
    """
    instances = annotation_type == INSTANCE_SEGMENTATION
    names: dict[str, list[str | int]] = {}
    first: dict[str, str] = {}
    refused: Counter[str] = Counter()
    with_shapes = complete = polygons = 0
    overlapped: list[str] = []
    for entry in scan.images:
        refused.update(entry.refused)
        usable = [shape for shape in entry.shapes if not (instances and shape.crowd)]
        refused[SHAPE_CROWD] += len(entry.shapes) - len(usable)
        polygons += sum(1 for shape in usable if is_polygon(shape))
        with_shapes += 1 if usable else 0
        complete += 1 if all_listed and _lists_all(entry.refused, bool(usable), bool(entry.shapes)) else 0
        if not instances and _overlaps_of(usable, *entry.size):
            overlapped.append(entry.candidate.name)
        seen: set[str] = set()
        for shape in usable:
            key = normalize_name(shape.name)
            if key not in names:
                names[key] = [shape.name, 0, 0]
                first[key] = entry.candidate.name
            names[key][1] = int(names[key][1]) + 1
            if key not in seen:
                seen.add(key)
                names[key][2] = int(names[key][2]) + 1
    declared = {normalize_name(name) for name in scan.names}
    prefix = shared_prefix([str(item[0]) for item in names.values()])
    groups = []
    for key, (name, count, images) in names.items():
        label = strip_prefix(str(name), prefix) if use_prefix else str(name)
        suggestion = suggest_class(classes, str(name), label)
        known = not declared or key in declared
        groups.append(ShapeGroup(str(name), label, int(count), int(images), first[key], suggestion, known))
    total = sum(group.shapes for group in groups)
    return ShapePreview(
        format=scan.format,
        groups=groups,
        images=len(scan.images),
        with_shapes=with_shapes,
        without_shapes=len(scan.images) - with_shapes,
        complete=complete,
        shapes=total,
        polygons=polygons,
        masks=total - polygons,
        refused={reason: count for reason, count in refused.items() if count},
        stored_as=AS_FOUND if instances else MASKS_STORED,
        overlaps=len(overlapped),
        overlap_images=overlapped[:MISSING_KEPT],
        prefix=prefix,
        strip_prefix=use_prefix and prefix is not None,
        missing=scan.missing[:MISSING_KEPT],
        missing_count=len(scan.missing),
        unlisted=scan.unlisted,
        names=scan.names,
        names_file=scan.names_file,
        ambiguous=scan.ambiguous[:MISSING_KEPT],
        ambiguous_count=len(scan.ambiguous),
        orphans=scan.orphans,
    )


def build_shape_plan(
    scan: ShapeScan,
    by_name: dict[str, str | None],
    created: tuple[str, ...],
    replace_existing: bool,
    annotation_type: str,
    purpose: str = TEACH_ALL,
    per_class: int = DEFAULT_PER_CLASS,
    seed: int = 0,
    all_listed: bool = True,
) -> ShapePlan:
    """Keep the shapes whose name maps to a class.

    Args:
        scan: what the reader found.
        by_name: the class id of each normalized name; None or empty for a name that is ignored.
        created: names of the classes created for this import.
        replace_existing: True to replace a different label an image already has.
        annotation_type: the segmentation type the labels go to.
        purpose: ``teach_some``, ``measure_all`` or ``teach_all``.
        per_class: images per class that teach, for ``teach_some``.
        seed: the seed of the draw.
        all_listed: True when the files list every object of each image.

    Returns:
        The plan: every image of the scan with the shapes of the names that were not ignored; a crowd region
        of a type of instances is refused, and the shapes of an ignored name are counted as skipped.
    """
    instances = annotation_type == INSTANCE_SEGMENTATION
    skipped = 0
    planned: list[PlannedShapes] = []
    for entry in scan.images:
        kept: list[tuple[str, RawShape]] = []
        refused = list(entry.refused)
        for shape in entry.shapes:
            class_id = by_name.get(normalize_name(shape.name))
            if not class_id:
                skipped += 1
            elif instances and shape.crowd:
                refused.append(SHAPE_CROWD)
            else:
                kept.append((class_id, shape))
        complete = all_listed and _lists_all(refused, bool(kept), bool(entry.shapes))
        planned.append(PlannedShapes(entry.candidate, kept, complete, refused))
    return ShapePlan(
        planned,
        skipped,
        [*scan.missing, *scan.ambiguous],
        scan.unlisted,
        replace_existing,
        created,
        scan.format,
        annotation_type,
        purpose,
        per_class,
        seed,
        all_listed,
    )


def _items(
    images: Images, plan: ShapePlan, project_id: str, resolved: dict[int, str], tally: _Tally
) -> list[_Item]:
    """Keep the images that were imported and can get a label, and give each the class it is drawn for.

    The first listing of an image wins when the same bytes were listed twice.

    Args:
        images: the image store.
        plan: the plan.
        project_id: the project id.
        resolved: image id by position, from the report of the import.
        tally: what is counted: the refused shapes of the reader and the outcomes ``unlabeled`` and
            ``in_import``.

    Returns:
        The images with shapes or marked complete, in the order of the files.
    """
    records = images.load(project_id)
    near = load_groups(images.projects.path_of(project_id))
    by_image = near.by_image if near is not None else None
    chosen: dict[str, _Item] = {}
    for position in sorted(resolved):
        image_id, planned = resolved[position], plan.images[position]
        for reason in planned.refused:
            tally.refuse(records[image_id].name, reason)
        if not planned.shapes and not planned.complete:
            tally.outcomes["unlabeled"] += 1
            continue
        if image_id in chosen:
            tally.outcomes["in_import"] += 1
            continue
        chosen[image_id] = _Item(image_id, planned, group_of(image_id, planned.candidate.group, by_image))
    items = list(chosen.values())
    count: Counter[str] = Counter()
    for item in items:
        count.update({class_id for class_id, _ in item.planned.shapes})
    for item in items:
        if item.planned.shapes:
            present = {class_id for class_id, _ in item.planned.shapes}
            item.stratum = min(present, key=lambda name: (count[name], name))
    return items


def _overlap_entry(image: str, overlaps: Counter[tuple[str, str]], names: dict[str, str]) -> JsonObject:
    """Describe the overlaps of an image for the result of the job.

    Args:
        image: the file name of the image.
        overlaps: the pixels by ``(class under, class over)``.
        names: the name of each class id.

    Returns:
        ``{image, pairs: [{under, over, pixels}]}``, most pixels first.
    """
    pairs = [
        {"under": names.get(under, under), "over": names.get(over, over), "pixels": pixels}
        for (under, over), pixels in overlaps.most_common()
    ]
    return {"image": image, "pairs": pairs}


def _label_one(
    labels: Labels,
    project_id: str,
    plan: ShapePlan,
    item: _Item,
    objects: Objects,
    taught: bool,
    tally: _Tally,
) -> None:
    """Write the objects of one image as an example or as reference, and count what was done.

    Args:
        labels: the label store.
        project_id: the project id.
        plan: the plan.
        item: the image.
        objects: its objects.
        taught: True when the image teaches.
        tally: what is counted.
    """
    complete = item.planned.complete
    if not taught:
        via = REFERENCE_SOME if plan.purpose != MEASURE_ALL else REFERENCE_ALL
        labels.import_shape_reference(
            project_id, item.image_id, objects.shapes, complete, via, annotation_type=plan.annotation_type
        )
        tally.outcomes["reference"] += 1
        tally.reference_objects += len(objects.shapes)
        tally.complete += 1 if complete else 0
        return
    result = labels.import_shapes(
        project_id,
        item.image_id,
        objects.shapes,
        complete,
        plan.replace_existing,
        annotation_type=plan.annotation_type,
    )
    tally.outcomes["taught"] += 1
    tally.outcomes[result.outcome] += 1
    if result.outcome != KEPT:
        tally.objects += len(objects.shapes)
        tally.complete += 1 if complete else 0
    if result.outcome in (KEPT, REPLACED):
        name = item.planned.candidate.name
        kept = result.outcome == KEPT
        tally.conflicts.append({"image": name, "from": result.previous, "to": result.boxes, "kept": kept})


def _label_all(
    images: Images,
    labels: Labels,
    project_id: str,
    plan: ShapePlan,
    resolved: dict[int, str],
    context: JobContext,
) -> tuple[_Tally, bool]:
    """Label every image the import resolved: the ones that teach as examples, the rest as reference.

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
    records = images.load(project_id)
    project = images.projects.get(project_id)
    names = {item.id: item.name for item in project.classes_of(plan.annotation_type)}
    for done, item in enumerate(items):
        if context.cancelled():
            return tally, True
        context.progress(done, len(items), "labels")
        record = records[item.image_id]
        objects = build_objects(item.planned.shapes, plan.annotation_type, record.width, record.height)
        for reason in objects.refused:
            tally.refuse(record.name, reason)
        if objects.overlaps:
            tally.overlap_images += 1
            if len(tally.overlaps) < REFUSED_KEPT:
                tally.overlaps.append(_overlap_entry(record.name, objects.overlaps, names))
        if not objects.shapes and not item.planned.complete:
            tally.outcomes["unlabeled"] += 1
            continue
        try:
            _label_one(labels, project_id, plan, item, objects, item.image_id in taught, tally)
        except AppError:
            tally.refuse(record.name, SHAPE_INVALID)
    context.progress(len(items), len(items), "labels")
    return tally, False


def run_import_shapes(
    images: Images,
    labels: Labels,
    project_id: str,
    plan: ShapePlan,
    context: JobContext,
    target: ImportTarget | None = None,
) -> JsonObject:
    """Import the images of a plan and set their polygons and masks.

    The progress counts the images of the import, then the images labelled (unit ``labels``). A cancel stops
    either step; what was imported and labelled before it is kept.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project to import into.
        plan: what to import and the shapes of each image.
        context: the context of the job.
        target: the task that gets the new images.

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
    outcomes = tally.outcomes
    result["labels"] = {
        "format": plan.format,
        "shapes": True,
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
        "objects": tally.objects,
        "reference_objects": tally.reference_objects,
        "complete": tally.complete,
        "all_listed": plan.all_listed,
        "refused": dict(tally.refused),
        "refused_items": tally.items,
        "refused_omitted": max(0, sum(tally.refused.values()) - len(tally.items)),
        "skipped": plan.skipped,
        "classes_created": list(plan.created),
        "replace": plan.replace_existing,
        "conflicts": tally.conflicts[:CONFLICTS_KEPT],
        "conflicts_omitted": max(0, len(tally.conflicts) - CONFLICTS_KEPT),
        "missing": plan.missing[:MISSING_KEPT],
        "missing_omitted": max(0, len(plan.missing) - MISSING_KEPT),
        "missing_count": len(plan.missing),
        "unlisted": plan.unlisted,
        "overlaps": tally.overlaps,
        "overlaps_omitted": max(0, tally.overlap_images - len(tally.overlaps)),
        "overlap_images": tally.overlap_images,
    }
    return result


def submit_import_shapes(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    classes: Classes,
    project_id: str,
    scan: ShapeScan,
    choices: Sequence[ClassChoice],
    replace_existing: bool,
    params: dict[str, str | int],
    annotation_type: str,
    target: ImportTarget | None = None,
    purpose: str = TEACH_ALL,
    per_class: int = DEFAULT_PER_CLASS,
    seed: int | None = None,
    all_listed: bool = True,
) -> Job:
    """Create the new classes and queue the import of a scan with its polygons and masks.

    Every choice is validated before any class is created, so a bad request changes nothing.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        classes: the classes of the workspace.
        project_id: the project to import into.
        scan: what the reader found.
        choices: what to do with each name found.
        replace_existing: True to replace a different label an image already has, False to keep it.
        params: what the interface shows about the job (``source``, ``path``...).
        annotation_type: the segmentation type whose classes are created and whose labels are set.
        target: the task that gets the new images, as checked by ``Tasks.target``.
        purpose: ``teach_some``, ``measure_all`` or ``teach_all`` (the default of this function).
        per_class: images per class that teach, for ``teach_some``.
        seed: the seed of the draw; None takes the one of the project.
        all_listed: True (the default) when the files list every object of each image.

    Returns:
        The queued ``import_images`` job.

    Raises:
        ProjectNotFound: if there is no such project.
        ImportInProgress: if the project already has an import queued or running (nothing is created).
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
        ClassNotFound: if an ``existing`` choice names a class the annotation type does not have.
        NameEmpty: if a new class has an empty name.
        NameTooLong: if a new class has a name that is too long.
        InvalidRequest: if ``purpose`` is not one of ``PURPOSES`` or ``per_class`` is less than 1.
    """
    if purpose not in PURPOSES or per_class < 1:
        raise InvalidRequest("purpose" if purpose not in PURPOSES else "per_class")
    ensure_no_import(scheduler, images, project_id)
    found = {normalize_name(shape.name) for entry in scan.images for shape in entry.shapes}
    resolved = resolve_choices(classes, project_id, choices, found, annotation_type, shapes=True)
    drawn = default_seed(project_id) if seed is None else seed
    plan = build_shape_plan(
        scan,
        resolved.by_name,
        resolved.created,
        replace_existing,
        annotation_type,
        purpose,
        per_class,
        drawn,
        all_listed,
    )
    run = partial(run_import_shapes, images, labels, project_id, plan, target=target)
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
