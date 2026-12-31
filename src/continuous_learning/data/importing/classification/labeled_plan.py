"""Planning the import of a labelled dataset: what was scanned, the preview, the choices and the plan."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

from continuous_learning.core.errors_data import ImageRefused
from continuous_learning.data.formats.boxes import YOLO
from continuous_learning.data.importing.classification.labeled_names import (
    EXISTING,
    NEW,
    NO_CLASS,
    NONE_NAME,
    UNLABELED,
    Suggestion,
    normalize_name,
    shared_prefix,
    strip_prefix,
    suggest_class,
)
from continuous_learning.data.importing.reference_split import (
    DEFAULT_PER_CLASS,
    TEACH_ALL,
    NameSet,
    name_sets,
)
from continuous_learning.data.media.masks import Pairs, confirm_pairs, find_pairs
from continuous_learning.data.media.thumbnails import read_image
from continuous_learning.labeling.classes.filters import (
    ensure_box_type,
    ensure_image_class_type,
    ensure_shape_type,
)
from continuous_learning.projects.classes import Classes, find
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.project_models import (
    CLASSIFICATION,
    ProjectClass,
    clean_name,
    name_key,
    require_type,
)

KEEP = "keep"

REPLACE = "replace"

CONFLICTS_KEPT = 200  # conflicts (and missing files) listed in the result; the counts always cover all

MISSING_KEPT = 200
CHECK_LIMIT = 20_000  # images whose file the preview opens to tell whether it can be read (only the header)


@dataclass(frozen=True)
class Scan:
    """What a reader found: the files to import and the class name of each.

    Attributes:
        candidates: the files, in a stable order (masks next to photos are among them; the import pairs them).
        keys: for each candidate, the class name found for it (a folder name or a CSV cell), or None when
            there is none (a file too near the root, an empty cell).
        ignored: files left out by the reader because they are not images (counted only).
        missing: names of the files a CSV listed that were not found (empty for a folder).
        measure: the positions of the candidates an export of this app kept to measure (``reference/<class>/``
            or ``reference_class_name`` in its ``labels.csv``): they are imported as kept to measure, whatever
            the labels of the rest are for.
        tags: the tags of the candidates, by position, that an export of this app wrote in its ``labels.csv``.
        sets: in a project with several classes per image, the class names of the candidates whose cell
            holds several (joined by ``;``; ``keys`` has the first) or ``NONE_NAME`` (an empty set: "none of
            these"; ``keys`` has None), by position.
        ignored_names: the names of the first files left out (``Collected.ignored_names``).
        unreadable: the subfolders the reader could not list (``Collected.unreadable``).
        data_folders: the data folders of the app the reader left out (``Collected.data_folders``).
    """

    candidates: list[Candidate]
    keys: list[str | None]
    ignored: int = 0
    missing: list[str] = field(default_factory=list)
    measure: frozenset[int] = frozenset()
    tags: dict[int, tuple[str, ...]] = field(default_factory=dict)
    sets: dict[int, tuple[str, ...]] = field(default_factory=dict)
    ignored_names: tuple[str, ...] = ()
    unreadable: tuple[str, ...] = ()
    data_folders: tuple[str, ...] = ()


@dataclass(frozen=True)
class PreviewGroup:
    """One name found, with what it holds.

    Attributes:
        name: the name as first found (a folder or a CSV cell).
        label: the name without the common prefix when the person asked to strip it, else the name.
        images: images with this name (masks kept with a photo are not counted).
        masks: masks that go with them.
        example: the file name of the first image, to recognise the group.
        suggestion: the proposed mapping.
        kept_to_measure: the images of the name an export of this app kept to measure (``Scan.measure``).
    """

    name: str
    label: str
    images: int
    masks: int
    example: str
    suggestion: Suggestion
    kept_to_measure: int = 0


@dataclass(frozen=True)
class Preview:
    """The dry run of an import with classes.

    Attributes:
        groups: the names found, in the order of first appearance.
        unclassified: files with no class name (they would not be imported).
        total_images: the images with a class name, each counted once (an image with several classes is in
            the group of each, not twice here).
        total_masks: masks in all groups.
        prefix: the prefix shared by every name (``MT_``), or None; only a suggestion.
        strip_prefix: True when the suggestions were made with the prefix removed.
        ignored: files left out by the reader because they are not images.
        missing: the CSV files not found, up to ``MISSING_KEPT``.
        missing_count: how many were not found.
        masks_unsure: files named like the mask of a photo that the import will not keep as masks (not a mask
            by content, another size, several possible photos): they count as images, as in the result.
        kept_to_measure: the images with a class an export of this app kept to measure (``Scan.measure``).
        none_of_these: the images labelled with none of the classes (``NONE_NAME``), in a project with
            several classes per image; an image with several classes counts in the group of each.
        sets: the images that show exactly each set of names, for a summary that counts an image once.
        unreadable: the images with a class whose file cannot be read as a picture (the import refuses them);
            only the first ``CHECK_LIMIT`` images are checked, so a bigger folder may have more.
    """

    groups: list[PreviewGroup]
    unclassified: int
    total_images: int
    total_masks: int
    prefix: str | None
    strip_prefix: bool
    ignored: int
    missing: list[str]
    missing_count: int
    masks_unsure: int = 0
    kept_to_measure: int = 0
    none_of_these: int = 0
    sets: list[NameSet] = field(default_factory=list)
    unreadable: int = 0


@dataclass(frozen=True)
class ClassChoice:
    """What to do with one name found.

    Attributes:
        name: the name as found (matched ignoring case and accents).
        action: ``existing``, ``new``, ``ignore`` or ``unlabeled`` (import the images with no label).
        class_id: the class, for ``existing``.
        new_name: the name of the class to create, for ``new`` (default: ``name``).
    """

    name: str
    action: str
    class_id: str | None = None
    new_name: str | None = None


@dataclass(frozen=True)
class Resolved:
    """The choices turned into classes (the new ones created).

    Attributes:
        by_name: normalized name found -> class id, ``NO_CLASS`` to import without a label, or None when it
            is ignored.
        created: the names of the classes created.
        annotation_type: the annotation type the classes belong to.
        created_ids: the ids of the classes created, in the order of ``created``.
    """

    by_name: dict[str, str | None]
    created: tuple[str, ...]
    annotation_type: str = CLASSIFICATION
    created_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class LabeledPlan:
    """The files to import and the class of each, ready for the job.

    Attributes:
        candidates: the files of the names that were not ignored.
        class_ids: the class id of each candidate (``NO_CLASS`` to import it with no label).
        ignored: non-image files the reader left out.
        skipped: files not imported because they have no class name or their name is ignored.
        missing: CSV files not found.
        replace_existing: True to replace a different class an image already has.
        detect_masks: keep masks with their photos.
        created: names of the classes created for this import.
        annotation_type: the annotation type the classes and labels belong to.
        purpose: what the labels are for: ``teach_some``, ``measure_all`` or ``teach_all``.
        per_class: images per class that teach, for ``teach_some``.
        seed: the seed of the draw of the images that teach.
        created_ids: the ids of those classes, in the same order (the import drops the ones no image got).
        measure: the positions of the candidates kept to measure by the export they come from.
        tags: the tags of the candidates, by position, from the export they come from.
        sets: in a project with several classes per image, every class of the candidates the CSV gave
            several or none ("none of these": an empty set, ``class_ids`` then has ``NONE_NAME``), by
            position.
        ignored_names: the names of the first non-image files left out.
        unreadable: the subfolders the reader could not list.
        data_folders: the data folders of the app the reader left out.
    """

    candidates: list[Candidate]
    class_ids: list[str]
    ignored: int
    skipped: int
    missing: list[str]
    replace_existing: bool
    detect_masks: bool
    created: tuple[str, ...]
    annotation_type: str = CLASSIFICATION
    purpose: str = TEACH_ALL
    per_class: int = DEFAULT_PER_CLASS
    seed: int = 0
    created_ids: tuple[str, ...] = ()
    measure: frozenset[int] = frozenset()
    tags: dict[int, tuple[str, ...]] = field(default_factory=dict)
    sets: dict[int, tuple[str, ...]] = field(default_factory=dict)
    ignored_names: tuple[str, ...] = ()
    unreadable: tuple[str, ...] = ()
    data_folders: tuple[str, ...] = ()


@dataclass
class _Tally:
    """A name being counted.

    Attributes:
        name: the name as first found.
        images: images counted.
        masks: masks counted.
        example: file name of the first image.
        kept: images kept to measure by the export they come from.
    """

    name: str
    images: int = 0
    masks: int = 0
    example: str = ""
    kept: int = 0


def _unreadable(scan: Scan, pairs: Pairs) -> frozenset[int]:
    """Find the images of the scan whose file cannot be read as a picture (only the header is read).

    Args:
        scan: what the reader found.
        pairs: the masks paired with photos (a mask is not checked: it is imported with its photo).

    Returns:
        The positions of the unreadable files among the first ``CHECK_LIMIT`` images with a class name.
    """
    bad: set[int] = set()
    checked = 0
    for position, key in enumerate(scan.keys):
        if position in pairs.masks or (key is None and position not in scan.sets):
            continue
        if checked == CHECK_LIMIT:
            break
        checked += 1
        try:
            read_image(scan.candidates[position].path)
        except (ImageRefused, OSError):
            bad.add(position)
    return frozenset(bad)


def _tally(
    scan: Scan, pairs: Pairs, bad: frozenset[int] = frozenset()
) -> tuple[dict[str, _Tally], int, int, list[list[str]]]:
    """Count the images and masks of each name.

    Args:
        scan: what the reader found.
        pairs: the masks paired with photos.
        bad: the positions of the files that cannot be read (none is shown as the example of a name).

    Returns:
        The tallies by normalized name (in order of first appearance; an image with several names counts in
        each), the files with no name that are not masks of a photo, the images with "none of these" and the
        names of each image that has at least one.
    """
    tallies: dict[str, _Tally] = {}
    found: list[list[str]] = []
    unclassified = none_of_these = 0
    for position, key in enumerate(scan.keys):
        is_mask = position in pairs.masks
        if is_mask:
            # a mask counts with its image, whatever folder it is in (the ground_truth tree of MVTec AD)
            key = scan.keys[pairs.masks[position]] or key
        if position in scan.sets and not scan.sets[position]:
            none_of_these += 1
            continue
        if key is None:
            unclassified += 0 if is_mask else 1
            continue
        names: list[str] = []
        for name in scan.sets.get(position, (key,)):
            entry = tallies.setdefault(normalize_name(name), _Tally(name))
            if is_mask:
                entry.masks += 1
                continue
            names.append(entry.name)
            entry.images += 1
            entry.kept += position in scan.measure
            if position not in bad:
                entry.example = entry.example or scan.candidates[position].name
        if names:
            found.append(names)
    return tallies, unclassified, none_of_these, found


def build_preview(
    scan: Scan, classes: Sequence[ProjectClass], detect_masks: bool, use_prefix: bool = False
) -> Preview:
    """Make the dry run of an import with classes: nothing is copied or hashed.

    The masks are paired by name and then checked by content, as the import does (``confirm_pairs``), so the
    counts of the preview are the ones of the result. The check reads each mask once (cached).

    Args:
        scan: what the reader found.
        classes: the classes of the project.
        detect_masks: count masks that go with a photo apart from the images.
        use_prefix: make the suggestions with the shared prefix removed from the names.

    Returns:
        The preview.
    """
    pairs, unsure = Pairs(), 0
    if detect_masks:
        found = find_pairs([(item.group, item.name) for item in scan.candidates])
        pairs, unsure = confirm_pairs(found, [item.path for item in scan.candidates])
        unsure += len(found.ambiguous)
    bad = _unreadable(scan, pairs)
    tallies, unclassified, none_of_these, shown = _tally(scan, pairs, bad)
    prefix = shared_prefix([entry.name for entry in tallies.values()])
    groups = []
    for entry in tallies.values():
        label = strip_prefix(entry.name, prefix) if use_prefix else entry.name
        groups.append(
            PreviewGroup(
                entry.name,
                label,
                entry.images,
                entry.masks,
                entry.example,
                suggest_class(classes, entry.name, label),
                entry.kept,
            )
        )
    return Preview(
        groups=groups,
        unclassified=unclassified,
        total_images=len(shown),
        total_masks=sum(item.masks for item in groups),
        prefix=prefix,
        strip_prefix=use_prefix and prefix is not None,
        ignored=scan.ignored,
        missing=scan.missing[:MISSING_KEPT],
        missing_count=len(scan.missing),
        masks_unsure=unsure,
        kept_to_measure=sum(item.kept_to_measure for item in groups),
        none_of_these=none_of_these,
        sets=name_sets(shown, [entry.name for entry in tallies.values()]),
        unreadable=len(bad),
    )


def resolve_choices(
    classes: Classes,
    project_id: str,
    choices: Sequence[ClassChoice],
    found: Collection[str] | None = None,
    annotation_type: str = CLASSIFICATION,
    boxes: bool = False,
    shapes: bool = False,
) -> Resolved:
    """Turn the choices into classes: validate all of them, then create the new classes.

    A new class whose name an existing class already has (ignoring case) uses that class; two choices that
    create the same name create it once. Nothing is created when any choice is not valid.

    Args:
        classes: the classes of the workspace.
        project_id: the project id.
        choices: the choices, one per name found.
        found: the normalized names the scan found; a choice for any other name is left out (its class is not
            created), None to keep every choice.
        annotation_type: the annotation type whose classes are matched and created.
        boxes: True when the annotation type is one of boxes (``detection``), whose classes name the boxes
            instead of the whole image.
        shapes: True when the annotation type is one of polygons and masks (a segmentation type).

    Returns:
        The class of each name (None for an ignored one) and the names of the classes created.

    Raises:
        ProjectNotFound: if there is no such project.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not the class of the whole image (or, with
            ``boxes``, is not a set of boxes; with ``shapes``, a set of polygons and masks).
        ClassNotFound: if an ``existing`` choice names a class the annotation type does not have (or names
            none).
        NameEmpty: if a new class has an empty name.
        NameTooLong: if a new class has a name that is too long.
    """
    project = classes.projects.get(project_id)
    require_type(project, annotation_type)
    if shapes:
        ensure_shape_type(annotation_type)
    elif boxes:
        ensure_box_type(annotation_type)
    else:
        ensure_image_class_type(annotation_type)
    wanted: dict[str, str] = {}
    for choice in choices:
        if choice.action == EXISTING:
            find(project, choice.class_id or "", annotation_type)
        elif choice.action == NEW:
            clean = clean_name(choice.new_name if choice.new_name is not None else choice.name)
            if found is None or normalize_name(choice.name) in found:
                wanted.setdefault(name_key(clean), clean)
    known = {name_key(item.name): item.id for item in project.classes_of(annotation_type)}
    created: list[str] = []
    created_ids: list[str] = []
    for folded, name in wanted.items():
        if folded not in known:
            known[folded] = classes.add(project_id, name, annotation_type=annotation_type).id
            created.append(name)
            created_ids.append(known[folded])
    by_name: dict[str, str | None] = {}
    for choice in choices:
        if choice.action == NEW and found is not None and normalize_name(choice.name) not in found:
            continue
        if choice.action == EXISTING:
            by_name[normalize_name(choice.name)] = choice.class_id
        elif choice.action == NEW:
            clean = clean_name(choice.new_name if choice.new_name is not None else choice.name)
            by_name[normalize_name(choice.name)] = known[name_key(clean)]
        elif choice.action == UNLABELED:
            by_name[normalize_name(choice.name)] = NO_CLASS
        else:
            by_name[normalize_name(choice.name)] = None
    return Resolved(by_name, tuple(created), annotation_type, tuple(created_ids))


def keep_source_numbers(
    classes: Classes, project_id: str, source: tuple[str, str | None, Sequence[str]], resolved: Resolved
) -> None:
    """Record the number each class has in the YOLO dataset of an import, so a YOLO export keeps it.

    Only a YOLO folder with a names file (``classes.txt``, ``data.yaml``...) has numbers to keep; a class gets
    the first number whose name the import gave to it.

    Args:
        classes: the classes of the workspace.
        project_id: the project of the import.
        source: the format of the scan, the file its names came from (or None) and the names by number.
        resolved: the class of each name found.

    Raises:
        ProjectNotFound: if there is no such project.
        TypeNotFound: if the project does not have the annotation type.
    """
    found_format, names_file, names = source
    if found_format != YOLO or names_file is None:
        return
    numbers: dict[str, int] = {}
    for number, name in enumerate(names):
        class_id = resolved.by_name.get(normalize_name(name))
        if class_id is not None and class_id != NO_CLASS:
            numbers.setdefault(class_id, number)
    classes.keep_source(project_id, names, numbers, resolved.annotation_type)


def build_plan(
    scan: Scan,
    resolved: Resolved,
    replace_existing: bool,
    detect_masks: bool,
    import_unclassified: bool = False,
    purpose: str = TEACH_ALL,
    per_class: int = DEFAULT_PER_CLASS,
    seed: int = 0,
) -> LabeledPlan:
    """Keep the files whose name maps to a class (or to no label).

    Args:
        scan: what the reader found.
        resolved: the classes of the names.
        replace_existing: True to replace a different class an image already has.
        detect_masks: keep masks with their photos.
        import_unclassified: True to import the files that have no class name, without a label.
        purpose: what the labels are for: ``teach_some``, ``measure_all`` or ``teach_all``.
        per_class: images per class that teach, for ``teach_some``.
        seed: the seed of the draw of the images that teach.

    Returns:
        The plan: files with an ignored name or with no choice are counted as skipped, and so are the files
        without a name unless ``import_unclassified``.
    """
    candidates: list[Candidate] = []
    class_ids: list[str] = []
    measure: set[int] = set()
    tags: dict[int, tuple[str, ...]] = {}
    sets: dict[int, tuple[str, ...]] = {}
    skipped = 0
    keys = list(scan.keys)
    if detect_masks:
        # a mask goes with its image whatever its folder name says (the ground_truth tree of MVTec AD)
        found = find_pairs([(item.group, item.name) for item in scan.candidates])
        for mask, image in found.masks.items():
            keys[mask] = keys[image] if keys[image] is not None else keys[mask]
    for position, (candidate, key) in enumerate(zip(scan.candidates, keys, strict=True)):
        class_id = NO_CLASS if key is None and import_unclassified else None
        if key is not None:
            class_id = resolved.by_name.get(normalize_name(key))
        if position in scan.sets:
            chosen = _set_of(scan.sets[position], resolved)
            class_id = None if chosen is None else (chosen[0] if chosen else NONE_NAME)
            if chosen is not None:
                sets[len(candidates)] = chosen
        if class_id is None:
            skipped += 1
            continue
        if position in scan.measure:
            measure.add(len(candidates))
        if position in scan.tags:
            tags[len(candidates)] = scan.tags[position]
        candidates.append(candidate)
        class_ids.append(class_id)
    return LabeledPlan(
        candidates,
        class_ids,
        scan.ignored,
        skipped,
        scan.missing,
        replace_existing,
        detect_masks,
        resolved.created,
        resolved.annotation_type,
        purpose,
        per_class,
        seed,
        resolved.created_ids,
        frozenset(measure),
        tags,
        sets,
        scan.ignored_names,
        scan.unreadable,
        scan.data_folders,
    )


def _set_of(names: Sequence[str], resolved: Resolved) -> tuple[str, ...] | None:
    """Give the classes of the names of one image with several (or none) in a CSV.

    Args:
        names: the names of its cell; empty for "none of these".
        resolved: the classes of the names.

    Returns:
        The classes, each once (names ignored or imported with no label are left out); empty for "none of
        these"; None when the image had names and every one of them is left out (it is skipped).
    """
    chosen = [resolved.by_name.get(normalize_name(name)) for name in names]
    found = tuple(dict.fromkeys(class_id for class_id in chosen if class_id))
    return None if names and not found else found
