"""Import images together with their classes: the preview, the mapping of names to classes and the apply.

A labelled dataset names the class of each image outside the image: by the folder it sits in (ImageFolder) or
in a column of a CSV. Both readers (``labeled_folder.py``, ``labeled_csv.py``) turn their source into a
``Scan``: the files to import and, for each, the *name* found for its class (or None). The rest is shared:

1. **Preview** (``build_preview``, a dry run: no file is copied or hashed): the names found, the number of
   images (and masks) of each, and for each name what to do with it. A name is auto-matched to an existing
   class ignoring case and accents; a prefix common to every name (``MT_`` in ``MT_Crack``, ``MT_Free``) is
   only *suggested* and is used for the suggestions only when asked (``strip_prefix``), never silently.
2. **Choices** (``ClassChoice``): for each name, map it to an existing class, to a new class (created when the
   import is applied) or ignore it (its files are not imported). A name without a choice is ignored.
3. **Apply** (``submit_import_labeled``): classes are created, then a job imports the files as any import does
   (masks included) and sets each image's class as ``human`` with ``via: import`` (D5 has no "imported"
   provenance: a person chose the mapping, so the label is a person's; ``via`` records where it came from).
   An image that already has a different class keeps it unless the person chose to replace it; every such
   conflict is listed in the report, and so is an image that the import itself puts in two classes (the first
   wins, the same bytes found in two class folders).

**What the labels are for.** The apply also says what the labels of the dataset are for (``purpose``):
``teach_some`` (the default: ``per_class`` images of each class, drawn at random and spread over the groups
(near-duplicate groups by embedding when the project has them, import folders otherwise), become examples
and every other labelled image is kept as a *reference label* to measure),
``measure_all`` (every label is kept to measure) or ``teach_all`` (every label is an example). In an anomaly
project ``teach_some`` draws from the Normal images only: the model learns what Normal looks like, so every
image of a defect class is kept to measure. The draw is
``reference_split.choose_taught``: reproducible from a seed (the one of the project unless the request
gives one), which the result records, and independent of the order of the files, so importing the same
dataset again keeps the choice. An image taught by the import has no reference.

A name can also be imported with no label (``unlabeled``): an export names the folder of its images without a
class ``_unlabeled`` and the preview suggests that, as for ``Unlabeled``, ``Unknown`` or ``no label`` in any
case (unless the project has a class of that name). Files with no name at all (too near the root, an empty CSV
cell) are skipped unless the apply asks to import them without a label.

The classes and labels are those of one annotation type of the project, ``classification`` by default; only an
annotation type whose label is the class of the whole image takes an import with classes
(``type_not_available`` otherwise).

The result of the job is the one of ``import_images`` plus ``labels``: ``set``, ``replaced``, ``kept``,
``same``, ``in_import``, ``unlabeled``, ``classes_created``, ``skipped`` (files with no class or in an
ignored name), ``conflicts`` (up to 200, each ``{image, from, to, kept}``), ``conflicts_omitted``,
``missing``, ``missing_omitted`` and ``missing_count`` (CSV rows whose file was not found), and the split:
``purpose``, ``per_class``, ``seed``, ``taught`` (images that teach) and ``reference`` (kept to measure).
"""

import unicodedata
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from functools import partial

from continuous_learning.core.errors import InvalidRequest
from continuous_learning.core.scheduler import Job, JobContext, Scheduler
from continuous_learning.core.storage import JsonObject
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
    TEACH_SOME,
    Labelled,
    choose_taught,
    default_seed,
    group_of,
)
from continuous_learning.data.media.image_records import Candidate
from continuous_learning.data.media.images import Images
from continuous_learning.data.media.masks import Pairs, confirm_pairs, find_pairs
from continuous_learning.labeling.classes.constants import KEPT, REPLACED, SAME, SET
from continuous_learning.labeling.classes.constants import MEASURE_ALL as REFERENCE_ALL
from continuous_learning.labeling.classes.constants import MEASURE_SOME as REFERENCE_SOME
from continuous_learning.labeling.classes.filters import (
    ensure_box_type,
    ensure_image_class_type,
    ensure_shape_type,
)
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.groups import load_groups
from continuous_learning.projects.classes import Classes, find
from continuous_learning.projects.projects import (
    ANOMALY,
    CLASSIFICATION,
    ProjectClass,
    clean_name,
    name_key,
    require_type,
)
from continuous_learning.projects.tasks import ImportTarget

EXISTING = "existing"
NEW = "new"
IGNORE = "ignore"
UNLABELED = "unlabeled"
ACTIONS: tuple[str, ...] = (EXISTING, NEW, IGNORE, UNLABELED)
UNLABELED_NAME = "_unlabeled"  # the folder (and the class name) an export gives to images with no class
NO_CLASS = ""  # in a plan: import the file with no label
KEEP = "keep"
REPLACE = "replace"
SEPARATORS = "_- ."  # a prefix of names ends at one of these (``MT_``, ``class-``, ``img.``)
CONFLICTS_KEPT = 200  # conflicts (and missing files) listed in the result; the counts always cover all
MISSING_KEPT = 200
# Words that name the images with no defect (``MT_Free``, ``good``, ``OK``): in an anomaly project a name with
# one of them is proposed for Normal and every other name for a defect class.
NORMAL_WORDS = frozenset({"normal", "good", "free", "ok", "nodefect", "defectfree", "healthy", "bom", "boa"})
# Names (whole; case, accents and the separators ``_``, ``-`` and ``.`` do not matter) of a folder of
# images with no label: the folder of an export (``_unlabeled``) and the names people give to such a folder.
UNLABELED_WORDS = frozenset(
    {
        "unlabeled",
        "unlabelled",
        "no label",
        "no labels",
        "not labeled",
        "not labelled",
        "unknown",
        "unclassified",
        "no class",
        "sem rotulo",
        "sem rotulos",
        "nao rotulado",
        "nao rotulados",
        "sem classe",
        "desconhecido",
        "desconhecida",
    }
)


@dataclass(frozen=True)
class Scan:
    """What a reader found: the files to import and the class name of each.

    Attributes:
        candidates: the files, in a stable order (masks next to photos are among them; the import pairs them).
        keys: for each candidate, the class name found for it (a folder name or a CSV cell), or None when
            there is none (a file too near the root, an empty cell).
        ignored: files left out by the reader because they are not images (counted only).
        missing: names of the files a CSV listed that were not found (empty for a folder).
    """

    candidates: list[Candidate]
    keys: list[str | None]
    ignored: int = 0
    missing: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Suggestion:
    """What the preview proposes for a name.

    Attributes:
        action: ``existing`` (it matches a class), ``new`` or ``unlabeled`` (the name an export gives to the
            images that had no class: they are imported without a label).
        class_id: the class matched, for ``existing``.
        name: the name of the new class, for ``new``.
    """

    action: str
    class_id: str | None = None
    name: str | None = None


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
    """

    name: str
    label: str
    images: int
    masks: int
    example: str
    suggestion: Suggestion


@dataclass(frozen=True)
class Preview:
    """The dry run of an import with classes.

    Attributes:
        groups: the names found, in the order of first appearance.
        unclassified: files with no class name (they would not be imported).
        total_images: images in all groups.
        total_masks: masks in all groups.
        prefix: the prefix shared by every name (``MT_``), or None; only a suggestion.
        strip_prefix: True when the suggestions were made with the prefix removed.
        ignored: files left out by the reader because they are not images.
        missing: the CSV files not found, up to ``MISSING_KEPT``.
        missing_count: how many were not found.
        masks_unsure: files named like the mask of a photo that the import will not keep as masks (not a mask
            by content, another size, several possible photos): they count as images, as in the result.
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
    """

    by_name: dict[str, str | None]
    created: tuple[str, ...]
    annotation_type: str = CLASSIFICATION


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


@dataclass
class _Tally:
    """A name being counted.

    Attributes:
        name: the name as first found.
        images: images counted.
        masks: masks counted.
        example: file name of the first image.
    """

    name: str
    images: int = 0
    masks: int = 0
    example: str = ""


def normalize_name(text: str) -> str:
    """Make a name comparable: no accents, no case, single spaces.

    Args:
        text: any name.

    Returns:
        For example ``Sem  Defeito`` and ``sem defeitô`` both give ``sem defeito``.
    """
    plain = "".join(char for char in unicodedata.normalize("NFD", text) if not unicodedata.combining(char))
    return " ".join(plain.casefold().split())


def shared_prefix(names: Sequence[str]) -> str | None:
    """Find the prefix every name starts with, ending at a separator (``MT_`` for ``MT_Crack``, ``MT_Free``).

    Args:
        names: the distinct names; at least two.

    Returns:
        The prefix as written in the first name, or None when there is none, when fewer than two names are
        given or when a name would be left empty.
    """
    if len(names) < 2:
        return None
    folded = [name.lower() for name in names]
    common = folded[0]
    for other in folded[1:]:
        length = 0
        while length < min(len(common), len(other)) and common[length] == other[length]:
            length += 1
        common = common[:length]
    cut = max(common.rfind(separator) for separator in SEPARATORS)
    if cut < 1 or any(len(name) <= cut + 1 for name in names):
        return None
    return names[0][: cut + 1]


def strip_prefix(name: str, prefix: str | None) -> str:
    """Remove the shared prefix from a name when it starts with it (ignoring case).

    Args:
        name: the name.
        prefix: the prefix, or None.

    Returns:
        The name without the prefix, or the name as it is.
    """
    if prefix and name.lower().startswith(prefix.lower()) and len(name) > len(prefix):
        return name[len(prefix) :]
    return name


def match_class(classes: Sequence[ProjectClass], *names: str) -> ProjectClass | None:
    """Find the class that has one of the names, ignoring case and accents.

    Args:
        classes: the classes of the project.
        names: names to try, in order of preference.

    Returns:
        The first class found, or None.
    """
    by_name = {normalize_name(item.name): item for item in classes}
    for name in names:
        found = by_name.get(normalize_name(name))
        if found is not None:
            return found
    return None


def _is_normal_name(*names: str) -> bool:
    """Tell whether a name says the images have no defect (``Free``, ``good``, ``MT_Free``, ``OK``).

    Args:
        names: the names to look at (the name found and the one without the shared prefix).

    Returns:
        True when a name, or one of its words (split at ``_``, ``-``, ``.`` and spaces), is in
        ``NORMAL_WORDS``.
    """
    for name in names:
        text = normalize_name(name)
        words = [word for word in text.translate(str.maketrans(SEPARATORS, "    ")).split() if word]
        if text in NORMAL_WORDS or any(word in NORMAL_WORDS for word in words):
            return True
    return False


def _is_unlabeled_name(*names: str) -> bool:
    """Tell whether a name says the images of the folder have no label (``_unlabeled``, ``Unknown``).

    Args:
        names: the names to look at (the name found and the one without the shared prefix).

    Returns:
        True when a name, whole, is in ``UNLABELED_WORDS`` (case, accents and separators do not matter).
    """
    for name in names:
        text = normalize_name(name).translate(str.maketrans(SEPARATORS, "    "))
        if " ".join(text.split()) in UNLABELED_WORDS:
            return True
    return False


def _suggest_anomaly(classes: Sequence[ProjectClass], name: str, label: str) -> Suggestion | None:
    """Propose the mapping of one name in an anomaly project: Normal or a defect class, never a new class.

    Args:
        classes: the classes of the anomaly type (Normal first).
        name: the name as found.
        label: the name without the shared prefix when it is stripped, else the name.

    Returns:
        ``existing`` with Normal for a name that says the images have no defect, with the class of that name
        when there is one, else with the first defect class; None when the project has no class for it
        (no defect class left).
    """
    if _is_normal_name(name, label):
        normal = next((item for item in classes if item.reserved), None)
        return None if normal is None else Suggestion(EXISTING, class_id=normal.id)
    found = match_class(classes, label, name)
    if found is not None:
        return Suggestion(EXISTING, class_id=found.id)
    defect = next((item for item in classes if not item.reserved), None)
    return None if defect is None else Suggestion(EXISTING, class_id=defect.id)


def suggest_class(classes: Sequence[ProjectClass], name: str, label: str) -> Suggestion:
    """Propose the mapping of one name.

    Args:
        classes: the classes of the project.
        name: the name as found.
        label: the name that would be used for a new class.

    Returns:
        ``unlabeled`` for the name an export gives to images with no class and the like (``Unlabeled``,
        ``Unknown``, ``no label``) unless a class has that name; in an anomaly project ``existing``
        with Normal (a name like ``Free``, ``Good`` or ``OK``) or with a defect class (any other name); in the
        other types ``existing`` when the label (or the whole name) matches a class, else ``new`` with the
        label.
    """
    if normalize_name(name) == normalize_name(UNLABELED_NAME):
        return Suggestion(UNLABELED)
    if _is_unlabeled_name(name, label) and match_class(classes, label, name) is None:
        return Suggestion(UNLABELED)
    if classes and all(item.annotation_type == ANOMALY for item in classes):
        suggestion = _suggest_anomaly(classes, name, label)
        if suggestion is not None:
            return suggestion
    found = match_class(classes, label, name)
    if found is not None:
        return Suggestion(EXISTING, class_id=found.id)
    return Suggestion(NEW, name=label)


def _tally(scan: Scan, pairs: Pairs) -> tuple[dict[str, _Tally], int]:
    """Count the images and masks of each name.

    Args:
        scan: what the reader found.
        pairs: the masks paired with photos.

    Returns:
        The tallies by normalized name (in order of first appearance) and the files with no name that are not
        masks of a photo.
    """
    tallies: dict[str, _Tally] = {}
    unclassified = 0
    for position, key in enumerate(scan.keys):
        is_mask = position in pairs.masks
        if key is None:
            unclassified += 0 if is_mask else 1
            continue
        entry = tallies.setdefault(normalize_name(key), _Tally(key))
        if is_mask:
            entry.masks += 1
            continue
        entry.images += 1
        entry.example = entry.example or scan.candidates[position].name
    return tallies, unclassified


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
    tallies, unclassified = _tally(scan, pairs)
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
            )
        )
    return Preview(
        groups=groups,
        unclassified=unclassified,
        total_images=sum(item.images for item in groups),
        total_masks=sum(item.masks for item in groups),
        prefix=prefix,
        strip_prefix=use_prefix and prefix is not None,
        ignored=scan.ignored,
        missing=scan.missing[:MISSING_KEPT],
        missing_count=len(scan.missing),
        masks_unsure=unsure,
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
    for folded, name in wanted.items():
        if folded not in known:
            known[folded] = classes.add(project_id, name, annotation_type=annotation_type).id
            created.append(name)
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
    return Resolved(by_name, tuple(created), annotation_type)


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
    skipped = 0
    for candidate, key in zip(scan.candidates, scan.keys, strict=True):
        class_id = NO_CLASS if key is None and import_unclassified else None
        if key is not None:
            class_id = resolved.by_name.get(normalize_name(key))
        if class_id is None:
            skipped += 1
            continue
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
    )


def _conflict(image: str, before: str, after: str, kept: bool) -> JsonObject:
    """Describe a conflict for the result of the job.

    Args:
        image: the file name of the image.
        before: the class name it had.
        after: the class name the import wanted.
        kept: True when the class it had stays.

    Returns:
        The JSON object of the conflict.
    """
    return {"image": image, "from": before, "to": after, "kept": kept}


def _first_classes(
    images: Images, plan: LabeledPlan, project_id: str, resolved: dict[int, str], tally: Counter[str]
) -> tuple[dict[str, Labelled], list[JsonObject]]:
    """Find the class of each image of the import (the first class wins when the same bytes came twice).

    Args:
        images: the image store (for the names listed in the conflicts).
        plan: the plan.
        project_id: the project id.
        resolved: image id by candidate position, from the report of the import.
        tally: the counts by outcome; ``unlabeled`` and ``in_import`` are counted here.

    Returns:
        The labelled images by id, in the order of the files, and the conflicts between two classes.
    """
    names = {item.id: item.name for item in images.projects.get(project_id).classes_of(plan.annotation_type)}
    records = images.load(project_id)
    near = load_groups(images.projects.path_of(project_id))
    by_image = near.by_image if near is not None else None
    chosen: dict[str, Labelled] = {}
    conflicts: list[JsonObject] = []
    for position in sorted(resolved):
        image_id, class_id = resolved[position], plan.class_ids[position]
        if class_id == NO_CLASS:
            tally["unlabeled"] += 1
        elif image_id not in chosen:
            group = group_of(image_id, plan.candidates[position].group, by_image)
            chosen[image_id] = Labelled(image_id, class_id, group)
        elif chosen[image_id].class_id != class_id:
            tally["in_import"] += 1
            record = records.get(image_id)
            label = record.name if record is not None else image_id
            before, after = names.get(chosen[image_id].class_id, ""), names.get(class_id, "")
            conflicts.append(_conflict(label, before, after, True))
    return chosen, conflicts


def _label_all(
    images: Images,
    labels: Labels,
    project_id: str,
    plan: LabeledPlan,
    resolved: dict[int, str],
    context: JobContext,
) -> tuple[Counter[str], list[JsonObject], bool]:
    """Set the class of every image the import resolved: the ones that teach as labels, the rest as reference.

    Args:
        images: the image store (for the names listed in the conflicts).
        labels: the label store.
        project_id: the project id.
        plan: the plan.
        resolved: image id by candidate position, from the report of the import.
        context: the context of the job.

    Returns:
        The counts by outcome (``set``, ``replaced``, ``kept``, ``same`` for the images that teach;
        ``in_import`` and ``unlabeled``, the images imported with no label; ``taught`` and ``reference``,
        the split), the conflicts (all of them) and True when the job was cancelled before every image was
        labelled.
    """
    tally: Counter[str] = Counter()
    chosen, conflicts = _first_classes(images, plan, project_id, resolved, tally)
    classes = images.projects.get(project_id).classes_of(plan.annotation_type)
    teachable = list(chosen.values())
    if plan.annotation_type == ANOMALY and plan.purpose == TEACH_SOME:
        # the anomaly type learns from Normal images only: every image of a defect class is kept to measure
        normal = {item.id for item in classes if item.reserved}
        teachable = [item for item in teachable if item.class_id in normal]
    taught = choose_taught(teachable, plan.purpose, plan.per_class, plan.seed)
    via = REFERENCE_SOME if plan.purpose != MEASURE_ALL else REFERENCE_ALL
    names = {item.id: item.name for item in classes}
    records = images.load(project_id)
    for done, (image_id, item) in enumerate(chosen.items()):
        if context.cancelled():
            return tally, conflicts, True
        context.progress(done, len(chosen), "labels")
        if image_id not in taught:
            tally["reference"] += 1
            labels.import_reference(
                project_id, image_id, item.class_id, via, annotation_type=plan.annotation_type
            )
            continue
        tally["taught"] += 1
        result = labels.import_class(
            project_id, image_id, item.class_id, plan.replace_existing, annotation_type=plan.annotation_type
        )
        tally[result.outcome] += 1
        if result.outcome in (KEPT, REPLACED) and result.previous is not None:
            record = records.get(image_id)
            label = record.name if record is not None else image_id
            before, after = names.get(result.previous, ""), names.get(item.class_id, "")
            conflicts.append(_conflict(label, before, after, result.outcome == KEPT))
    context.progress(len(chosen), len(chosen), "labels")
    return tally, conflicts, False


def run_import_labeled(
    images: Images,
    labels: Labels,
    project_id: str,
    plan: LabeledPlan,
    context: JobContext,
    target: ImportTarget | None = None,
) -> JsonObject:
    """Import the files of a plan and set their classes.

    The progress counts the images of the import, then the classes set on them (unit ``labels``, one per
    image). A cancel stops either step; what was imported and labelled before it is kept.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project to import into.
        plan: what to import and which class each file gets.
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
        plan.candidates,
        context.progress,
        context.cancelled,
        plan.ignored,
        plan.detect_masks,
        partial(place_in_task, project_id, target),
    )
    tally, conflicts, stopped = _label_all(images, labels, project_id, plan, report.resolved, context)
    report.cancelled = report.cancelled or stopped
    result = report_result(report)
    result["labels"] = {
        "set": tally[SET],
        "replaced": tally[REPLACED],
        "kept": tally[KEPT],
        "same": tally[SAME],
        "unlabeled": tally["unlabeled"],
        "in_import": tally["in_import"],
        "purpose": plan.purpose,
        "per_class": plan.per_class,
        "seed": plan.seed,
        "taught": tally["taught"],
        "reference": tally["reference"],
        "classes_created": list(plan.created),
        "skipped": plan.skipped,
        "replace": plan.replace_existing,
        "conflicts": conflicts[:CONFLICTS_KEPT],
        "conflicts_omitted": max(0, len(conflicts) - CONFLICTS_KEPT),
        "missing": plan.missing[:MISSING_KEPT],
        "missing_omitted": max(0, len(plan.missing) - MISSING_KEPT),
        "missing_count": len(plan.missing),
    }
    return result


def submit_import_labeled(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    classes: Classes,
    project_id: str,
    scan: Scan,
    choices: Sequence[ClassChoice],
    replace_existing: bool,
    detect_masks: bool,
    params: dict[str, str | int],
    import_unclassified: bool = False,
    annotation_type: str = CLASSIFICATION,
    target: ImportTarget | None = None,
    purpose: str = TEACH_ALL,
    per_class: int = DEFAULT_PER_CLASS,
    seed: int | None = None,
) -> Job:
    """Create the new classes and queue the import of a scan with its classes.

    Every choice is validated before any class is created, so a bad request changes nothing.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        classes: the classes of the workspace.
        project_id: the project to import into.
        scan: what the reader found.
        choices: what to do with each name found.
        replace_existing: True to replace a different class an image already has, False to keep it.
        detect_masks: keep masks with their photos.
        params: what the interface shows about the job (``source``, ``path``...); ``labeled`` and ``type`` are
            added.
        import_unclassified: True to import the files that have no class name, without a label.
        annotation_type: the annotation type whose classes are created and whose labels are set.
        target: the task that gets the new images, as checked by ``Tasks.target``.
        purpose: what the labels are for: ``teach_some`` (``per_class`` of each class teach, the rest is
            kept to measure), ``measure_all`` or ``teach_all`` (the default of this function).
        per_class: images per class that teach, for ``teach_some``.
        seed: the seed of the draw; None takes the one of the project.

    Returns:
        The queued ``import_images`` job.

    Raises:
        ProjectNotFound: if there is no such project.
        ImportInProgress: if the project already has an import queued or running (nothing is created).
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not the class of the whole image.
        ClassNotFound: if an ``existing`` choice names a class the annotation type does not have.
        NameEmpty: if a new class has an empty name.
        NameTooLong: if a new class has a name that is too long.
        InvalidRequest: if ``purpose`` is not one of ``PURPOSES`` or ``per_class`` is less than 1.
    """
    if purpose not in PURPOSES or per_class < 1:
        raise InvalidRequest("purpose" if purpose not in PURPOSES else "per_class")
    ensure_no_import(scheduler, images, project_id)
    names = {normalize_name(key) for key in scan.keys if key is not None}
    resolved = resolve_choices(classes, project_id, choices, names, annotation_type)
    drawn = default_seed(project_id) if seed is None else seed
    plan = build_plan(
        scan, resolved, replace_existing, detect_masks, import_unclassified, purpose, per_class, drawn
    )
    run = partial(run_import_labeled, images, labels, project_id, plan, target=target)
    shown: dict[str, str | int] = {
        **params,
        **target_params(target),
        "labeled": 1,
        "type": annotation_type,
        "detect_masks": detect_masks,
        "conflicts": REPLACE if replace_existing else KEEP,
        "purpose": purpose,
        "per_class": per_class,
        "seed": drawn,
    }
    return submit_import(scheduler, images, project_id, run, shown)
