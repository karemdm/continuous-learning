"""Planning the import of a polygon or mask dataset: what the files hold, a preview and the plan."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import numpy as np

from continuous_learning.core.errors_data import (
    BoxFormatUnknown,
    ShapeNeedsFile,
    ShapeNeedsFolder,
    ShapesNotFound,
)
from continuous_learning.core.errors_labels import ShapeDegenerate, ShapeInvalid
from continuous_learning.core.folder_walk import walk_folder
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.formats.boxes import COCO, CVAT, LABELME, YOLO
from continuous_learning.data.formats.coco import scan_coco_shapes
from continuous_learning.data.formats.cvat import scan_cvat_shapes
from continuous_learning.data.formats.export_marks import MANIFEST_FILE, mark_shapes
from continuous_learning.data.formats.labelme import scan_labelme_shapes
from continuous_learning.data.formats.masks import scan_mask_folder
from continuous_learning.data.formats.shape_scan import (
    MASKS,
    RINGS,
    SHAPE_CROWD,
    SHAPE_EMPTY,
    SHAPE_FORMATS,
    SHAPE_INVALID,
    VALUES,
    ImageShapes,
    RawShape,
    Rings,
    ShapeScan,
    scanned_shape_mask,
)
from continuous_learning.data.formats.yolo import NAMES_FILES, is_label_name, scan_yolo_shapes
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
from continuous_learning.data.importing.segmentation.mask_import import parts
from continuous_learning.labeling.classes.constants import IMPORT
from continuous_learning.labeling.shapes.geometry import Mask, clean_ring
from continuous_learning.labeling.shapes.mask_parts import SPECK_SHARE
from continuous_learning.labeling.shapes.shapes import MASK, POLYGON, ShapeInput
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.project_models import ProjectClass

OUTSIDE_EPSILON = 1e-6  # stored coordinates are rounded to 1e-6
REFUSED_KEPT = 200  # refused shapes listed in the result; the counts cover all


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
        shapes: objects in all groups, as the apply stores them: each part of a value of a mask file is one.
        polygons: of those, the polygons of one ring (a polygon in several parts counts as a mask).
        masks: the others: run-lengths, CVAT masks, regions of mask files and polygons in several parts.
        refused: shapes that cannot be used, by reason.
        prefix: the prefix shared by every name, or None.
        strip_prefix: True when the suggestions were made with the prefix removed.
        missing: the images listed that were not found, up to ``MISSING_KEPT``.
        missing_count: how many were not found.
        unlisted: images of a folder with no label or mask file, or that a COCO file does not list (not
            imported).
        names: the class names the source declares.
        names_file: the file the names of a folder came from, or None.
        ambiguous: the images listed whose name matches more than one file, up to ``MISSING_KEPT``.
        ambiguous_count: how many.
        orphans: label files with no image (YOLO-seg) or masks that matched several images (mask folder).
        unreadable: the LabelMe or YOLO label files that cannot be read, up to ``MISSING_KEPT``.
        unreadable_count: how many.
        clipped: polygons that reach outside the image and are clipped to it when applied.
        specks: tiny pieces of the values of mask files that are left out (``without_specks``).
        sets: the images by the set of names they show (the empty set: the images of No object), for the count
            of what teaches (``reference_split.plan_sets``, which the apply uses).
        background: images of a YOLO folder with no label file, imported with no shape (in ``images``).
        unlabeled: images an export of this app lists with no label, imported with none (in ``images``).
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
    sets: list[NameSet] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)
    unreadable_count: int = 0
    clipped: int = 0
    specks: int = 0
    background: int = 0
    unlabeled: int = 0


@dataclass(frozen=True)
class PlannedShapes:
    """One image to import with the shapes of the names that were not ignored.

    Attributes:
        candidate: the image file.
        shapes: ``(class id, shape)`` of each shape kept, in the order of the source.
        complete: True when the image is marked complete.
        refused: the reasons the reader refused shapes of the image.
        role: ``teach`` or ``measure`` when the export it comes from says it, else None.
    """

    candidate: Candidate
    shapes: list[tuple[str, RawShape]]
    complete: bool
    refused: list[str]
    role: str | None = None


@dataclass(frozen=True)
class ShapePlan:
    """The images to import and their shapes, ready for the job.

    Attributes:
        images: the images, in the order of the scan.
        skipped: shapes whose name is ignored.
        missing: images the source listed that were not found.
        unlisted: images with no label or mask file, or that a COCO file does not list.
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
    """

    shapes: list[ShapeInput]
    refused: list[str]


@dataclass
class ShapeItem:
    """An image waiting for the draw.

    Attributes:
        image_id: the image id.
        planned: the image as planned.
        group: the group the draw spreads over.
    """

    image_id: str
    planned: PlannedShapes
    group: str


@dataclass
class ShapeTally:
    """What the apply counted.

    Attributes:
        outcomes: images by outcome and role.
        objects: objects written as examples.
        reference_objects: objects kept as reference.
        complete: images marked complete.
        refused: shapes refused, by reason.
        items: the first refused shapes with their image.
        conflicts: the images that had another label.
    """

    outcomes: Counter[str] = field(default_factory=Counter)
    objects: int = 0
    reference_objects: int = 0
    complete: int = 0
    refused: Counter[str] = field(default_factory=Counter)
    items: list[JsonObject] = field(default_factory=list)
    conflicts: list[JsonObject] = field(default_factory=list)

    def refuse(self, image: str, reason: str) -> None:
        """Count a refused shape and keep the first ones with their image.

        Args:
            image: the file name of the image.
            reason: the reason code.
        """
        self.refused[reason] += 1
        if len(self.items) < REFUSED_KEPT:
            self.items.append({"image": image, "reason": reason})


def detect_shape_format(path: Path, requested: str | None = None) -> str:
    """Tell the format of a source of polygons and masks.

    Args:
        path: the file or folder (the file of a COCO or CVAT export, when the folder was chosen).
        requested: the format the person chose, or None to tell it from the path.

    Returns:
        ``requested`` when given; else ``coco`` (a ``.json`` file) or ``cvat`` (a ``.xml`` file); for a
        folder the one format its files show: ``yolo`` (label ``.txt`` files, not the class names file),
        ``labelme`` (``.json`` files) or ``masks`` (``.png`` files or an ``instances.json``); the
        ``manifest.json`` at the top of an export of this app shows none.

    Raises:
        BoxFormatUnknown: if it cannot be told: the file is neither JSON nor XML, or the folder shows two
            formats (label files of YOLO and of LabelMe) or none.
    """
    if requested is not None:
        return requested
    if not path.is_dir():
        found = {".json": COCO, ".xml": CVAT}.get(path.suffix.lower())
        if found is None:
            raise BoxFormatUnknown(str(path))
        return found
    shown: set[str] = set()
    for parent, subfolders, files in walk_folder(path):
        subfolders[:] = [name for name in subfolders if not name.startswith(".")]
        for name in files:
            lower = name.lower()
            if lower == MANIFEST_FILE and Path(parent) == path:
                continue
            if is_label_name(lower) and lower not in NAMES_FILES:
                shown.add(YOLO)
            elif lower == "instances.json" or lower.endswith(".png"):
                shown.add(MASKS)
            elif lower.endswith(".json"):
                shown.add(LABELME)
    labels = shown & {YOLO, LABELME}
    if len(labels) > 1 or not shown:
        raise BoxFormatUnknown(str(path))
    return next(iter(labels), MASKS)


def scan_shapes(path: Path, annotation_format: str, images_folder: Path | None = None) -> ShapeScan:
    """Read a source of polygons and masks with the reader of its format.

    Args:
        path: the COCO JSON or CVAT XML file, the YOLO-seg or mask folder, or the LabelMe folder or file.
        annotation_format: ``coco``, ``yolo``, ``cvat``, ``masks`` or ``labelme``.
        images_folder: the folder of the images when they are not next to the file (COCO and CVAT) or not
            under the YOLO-seg folder (which is then the folder of the labels).

    Returns:
        The scan, with the images the ``manifest.json`` of an export of this app lists as unlabeled or in
        progress left so (``export_marks.py``).

    Raises:
        BoxFormatUnknown: if the format is not one of ``SHAPE_FORMATS``.
        ShapeNeedsFile: if the path is a folder and the format is COCO or CVAT.
        ShapeNeedsFolder: if the path is a file and the format is YOLO-seg or mask files.
        BoxFileNotReadable: if the source is not in the format.
        BoxFileUnsafe: if a CVAT XML declares a DOCTYPE or an entity.
        BoxFileUnsupported: if the XML is not CVAT for images.
        ShapesNotFound: if a YOLO-seg folder has no image with a label file.
    """
    folder = path.is_dir()
    if annotation_format not in SHAPE_FORMATS:
        raise BoxFormatUnknown(str(path))
    if annotation_format != LABELME and folder != (annotation_format in (YOLO, MASKS)):
        raise ShapeNeedsFile() if folder else ShapeNeedsFolder()
    if annotation_format == YOLO:
        scan = scan_yolo_shapes(path, images_folder)
        if not scan.images:
            raise ShapesNotFound(str(path))
    elif annotation_format == MASKS:
        scan = scan_mask_folder(path)
    elif annotation_format == LABELME:
        scan = scan_labelme_shapes(path, images_folder)
    elif annotation_format == COCO:
        scan = scan_coco_shapes(path, images_folder)
    else:
        scan = scan_cvat_shapes(path, images_folder)
    return mark_shapes(scan, path)


def is_polygon(shape: RawShape) -> bool:
    """Tell whether a shape is stored as a polygon.

    Args:
        shape: the shape.

    Returns:
        True for a polygon of one ring.
    """
    return shape.kind == RINGS and len(shape.data) == 1


def without_specks(pieces: Sequence[Mask], area: int) -> tuple[list[Mask], int]:
    """Leave out the specks of the parts of a mask value, as the suggestions do.

    A part under ``SPECK_SHARE`` of the image is an artefact of rasterising (antialiased or overlapping
    edges), not an object; the largest part is always kept, so the value never loses every object.

    Args:
        pieces: the parts of the value.
        area: the pixels of the image.

    Returns:
        The parts kept, in their order, and how many were left out.
    """
    if len(pieces) < 2:
        return list(pieces), 0
    sizes = [int(piece.sum()) for piece in pieces]
    largest = sizes.index(max(sizes))
    kept = [
        piece
        for number, piece in enumerate(pieces)
        if number == largest or sizes[number] >= SPECK_SHARE * area
    ]
    return kept, len(pieces) - len(kept)


def _instance(
    class_id: str, shape: RawShape, width: int, height: int, files: dict[Path, np.ndarray]
) -> tuple[list[ShapeInput], int] | str:
    """Turn one shape into its objects.

    Args:
        class_id: the class.
        shape: the shape.
        width: the width of the image in pixels.
        height: the height of the image in pixels.
        files: the mask files already read.

    Returns:
        The objects (one, or one per part of the value of a mask file) with the number of specks left out
        (``without_specks``), or the reason it was refused.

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
            polygon = ShapeInput(
                None, class_id, POLYGON, points=[list(point) for point in ring], via=IMPORT, flags=shape.flags
            )
            return [polygon], 0
    mask = scanned_shape_mask(shape, width, height, files)
    if not mask.any():
        return SHAPE_EMPTY
    pieces, specks = without_specks(parts(mask), width * height) if shape.kind == VALUES else ([mask], 0)
    return [ShapeInput(None, class_id, MASK, mask=piece, via=IMPORT) for piece in pieces], specks


def reaches_outside(shape: RawShape) -> bool:
    """Tell whether a polygon has a vertex outside the image, so the import clips it to the image.

    Args:
        shape: a shape as the reader found it.

    Returns:
        True for rings with a vertex beyond the image (past the rounding of stored coordinates); False for the
        other kinds, whose pixels are read inside the image.
    """
    if shape.kind != RINGS:
        return False
    rings = cast(Rings, shape.data)
    low, high = -OUTSIDE_EPSILON, 1 + OUTSIDE_EPSILON
    return any(not (low <= value <= high) for ring in rings for point in ring for value in point)


def _usable(entry: ImageShapes) -> tuple[list[tuple[RawShape, list[ShapeInput]]], list[str], int]:
    """Find what the import would keep of the shapes of one image, as the apply decides it.

    Args:
        entry: the image with its shapes, as the reader found them.

    Returns:
        ``(shape, objects)`` of each shape kept, and the reasons of every shape refused (the reader's, a crowd
        region, and the ones the geometry makes unusable: outside the image, too thin, a run-length that does
        not fit), and how many specks of mask values are left out.
    """
    files: dict[Path, np.ndarray] = {}
    refused = list(entry.refused)
    kept: list[tuple[RawShape, list[ShapeInput]]] = []
    specks = 0
    for shape in entry.shapes:
        try:
            made = _instance("", shape, entry.size[0], entry.size[1], files)
        except (ValueError, OSError, SyntaxError):
            made = SHAPE_INVALID
        if isinstance(made, str):
            refused.append(made)
        else:
            kept.append((shape, made[0]))
            specks += made[1]
    return kept, refused, specks


def build_objects(shapes: Sequence[tuple[str, RawShape]], width: int, height: int) -> Objects:
    """Turn the shapes of an image into the objects of its label.

    Args:
        shapes: ``(class id, shape)`` in the order of the source.
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        The objects and the reasons of the shapes refused.
    """
    files: dict[Path, np.ndarray] = {}
    refused: list[str] = []
    found: list[ShapeInput] = []
    for class_id, shape in shapes:
        try:
            made = _instance(class_id, shape, width, height, files)
        except (ValueError, OSError, SyntaxError):
            refused.append(SHAPE_INVALID)
            continue
        if isinstance(made, str):
            refused.append(made)
        else:
            found.extend(made[0])
    return Objects(found, refused)


def _lists_all(refused: Sequence[str], has_kept: bool, entry: ImageShapes) -> bool:
    """Tell whether an image can be marked complete when the files list every object.

    Args:
        refused: the reasons the reader refused shapes of the image.
        has_kept: True when at least one of its shapes is kept.
        entry: the image as the reader found it.

    Returns:
        True when the source does not say the image is in progress, no shape was refused and it either has no
        shape (No object) or keeps one.
    """
    return not entry.in_progress and not refused and (has_kept or not entry.shapes)


def build_shape_preview(
    scan: ShapeScan,
    classes: Sequence[ProjectClass],
    use_prefix: bool = False,
    all_listed: bool = True,
) -> ShapePreview:
    """Make the dry run of an import with polygons and masks: nothing is copied or hashed.

    Args:
        scan: what the reader found.
        classes: the classes of the annotation type of the project.
        use_prefix: make the suggestions with the shared prefix removed from the names.
        all_listed: True when the files list every object of each image.

    Returns:
        The preview.
    """
    names: dict[str, list[str | int]] = {}
    first: dict[str, str] = {}
    refused: Counter[str] = Counter()
    with_shapes = complete = polygons = empty = clipped = specks = 0
    keys_by_image: list[list[str]] = []
    for entry in scan.images:
        usable, reasons, left_out = _usable(entry)
        specks += left_out
        refused.update(reasons)
        objects = [made for _, found in usable for made in found]
        polygons += sum(1 for made in objects if made.kind == POLYGON)
        clipped += sum(1 for shape, _ in usable if reaches_outside(shape))
        with_shapes += 1 if usable else 0
        complete += 1 if all_listed and _lists_all(reasons, bool(usable), entry) else 0
        no_object = not usable and _lists_all(reasons, False, entry)
        empty += 1 if all_listed and no_object else 0
        seen: set[str] = set()
        for shape, found in usable:
            key = normalize_name(shape.name)
            if key not in names:
                names[key] = [shape.name, 0, 0]
                first[key] = entry.candidate.name
            names[key][1] = int(names[key][1]) + len(found)
            if key not in seen:
                seen.add(key)
                names[key][2] = int(names[key][2]) + 1
        if seen:
            keys_by_image.append([str(names[key][0]) for key in seen])
    declared = {normalize_name(name) for name in scan.names}
    prefix = shared_prefix([str(item[0]) for item in names.values()])
    groups = []
    for key, (name, count, images) in numbered_first(names).items():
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
        unreadable=scan.unreadable[:MISSING_KEPT],
        unreadable_count=len(scan.unreadable),
        clipped=clipped,
        specks=specks,
        sets=name_sets(keys_by_image, [str(item[0]) for item in names.values()], empty),
        background=scan.background,
        unlabeled=scan.unlabeled,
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
        is refused, and the shapes of an ignored name are counted as skipped.
    """
    skipped = 0
    planned: list[PlannedShapes] = []
    for entry in scan.images:
        kept: list[tuple[str, RawShape]] = []
        refused = list(entry.refused)
        for shape in entry.shapes:
            class_id = by_name.get(normalize_name(shape.name))
            if not class_id:
                skipped += 1
            elif shape.crowd:
                refused.append(SHAPE_CROWD)
            else:
                kept.append((class_id, shape))
        complete = all_listed and _lists_all(refused, bool(kept), entry)
        planned.append(PlannedShapes(entry.candidate, kept, complete, refused, entry.role))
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
