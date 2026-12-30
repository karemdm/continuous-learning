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
   wins, the same bytes found in two class folders). The tags an export of this app wrote come back on the
   images (``LabeledPlan.tags``). In a project with several classes per image a CSV row may give several
   classes (or "none of these"): the image gets the whole set (``LabeledPlan.sets``).

**What the labels are for.** The apply also says what the labels of the dataset are for (``purpose``):
``teach_some`` (the default: ``per_class`` images of each class, drawn at random and spread over the groups
(near-duplicate groups by embedding when the project has them, import folders otherwise), become examples,
fewer when that keeps ``KEEP_TO_MEASURE`` of the class to measure (``reference_split.examples_of``), and every
other labelled image is kept as a *reference label* to measure),
``measure_all`` (every label is kept to measure) or ``teach_all`` (every label is an example). In an anomaly
project ``teach_some`` draws from the Normal images only: the model learns what Normal looks like, so every
image of a defect class is kept to measure. The draw is
``reference_split.choose_taught``: reproducible from a seed (the one of the project unless the request
gives one), which the result records, and independent of the order of the files, so importing the same
dataset again keeps the choice. An image taught by the import has no reference. The images an export of this
app kept to measure (``LabeledPlan.measure``) are kept to measure whatever the purpose, and never drawn to
teach, so a project rebuilt from its own export does not learn from the images that measured it.

A name can also be imported with no label (``unlabeled``): an export names the folder of its images without a
class ``_unlabeled`` and the preview suggests that, as for ``Unlabeled``, ``Unknown`` or ``no label`` in any
case (unless the project has a class of that name). Files with no name at all (too near the root, an empty CSV
cell) are skipped unless the apply asks to import them without a label.

The classes and labels are those of one annotation type of the project, ``classification`` by default; only an
annotation type whose label is the class of the whole image takes an import with classes
(``type_not_available`` otherwise).

The result of the job is the one of ``import_images`` plus ``labels``: ``set``, ``replaced``, ``kept``,
``same``, ``in_import``, ``unlabeled``, ``to_label`` (images that get a class from the dataset) and
``pending`` (how many of them a cancel left without it; importing the same dataset again finishes
them), ``classes_created``, ``classes_empty`` (new classes not kept because no image got them: every file
of the class kept another class or was listed twice), ``skipped`` (files with no class or in an ignored
name), ``conflicts`` (up to 200, each ``{image, from, to, kept}``), ``conflicts_omitted``, ``missing``,
``missing_omitted`` and ``missing_count`` (CSV rows whose file was not found), and the split:
``purpose``, ``per_class``, ``seed``, ``taught`` (images that teach) and ``reference`` (kept to measure),
of which ``kept_by_export`` were kept to measure by the export they come from.
"""

from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path

from continuous_learning.core.errors_data import TagNameEmpty, TagNameSeparator, TagNameTooLong
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.phases import IMAGES, LABELS, stage_progress
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.groups import load_groups
from continuous_learning.data.importing.classification.labeled_names import NO_CLASS, normalize_name
from continuous_learning.data.importing.classification.labeled_plan import (
    ClassChoice,
    LabeledPlan,
    Scan,
    build_plan,
    resolve_choices,
)
from continuous_learning.data.importing.jobs import (
    ensure_no_import,
    place_in_task,
    report_result,
    submit_import,
)
from continuous_learning.data.importing.labeled_jobs import (
    check_purpose,
    kept_lists,
    labeled_params,
    outcome_counts,
)
from continuous_learning.data.importing.reference_split import (
    DEFAULT_PER_CLASS,
    KEEP_TO_MEASURE,
    MEASURE_ALL,
    TEACH_ALL,
    TEACH_SOME,
    Labelled,
    choose_taught,
    group_of,
)
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.constants import KEPT, REPLACED, SAME
from continuous_learning.labeling.classes.constants import MEASURE_ALL as REFERENCE_ALL
from continuous_learning.labeling.classes.constants import MEASURE_SOME as REFERENCE_SOME
from continuous_learning.labeling.classes.reserve import default_seed
from continuous_learning.labeling.classes.store import BULK_CHUNK
from continuous_learning.labeling.classes.summaries import ClassImport
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import ImportReport
from continuous_learning.projects.project_models import ANOMALY, CLASSIFICATION
from continuous_learning.projects.tasks import ImportTarget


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
) -> tuple[dict[str, Labelled], list[JsonObject], set[str], dict[str, tuple[str, ...]]]:
    """Find the class of each image of the import (the first class wins when the same bytes came twice).

    Args:
        images: the image store (for the names listed in the conflicts).
        plan: the plan.
        project_id: the project id.
        resolved: image id by candidate position, from the report of the import.
        tally: the counts by outcome; ``unlabeled`` and ``in_import`` are counted here.

    Returns:
        The labelled images by id, in the order of the files, the conflicts between two classes, the ids of
        the images the export kept to measure and every class of the images the CSV gave several or none
        (``LabeledPlan.sets``), by id.
    """
    names = {item.id: item.name for item in images.projects.get(project_id).classes_of(plan.annotation_type)}
    records = images.load(project_id)
    near = load_groups(images.projects.path_of(project_id))
    by_image = near.by_image if near is not None else None
    chosen: dict[str, Labelled] = {}
    conflicts: list[JsonObject] = []
    measured: set[str] = set()
    sets: dict[str, tuple[str, ...]] = {}
    for position in sorted(resolved):
        image_id, class_id = resolved[position], plan.class_ids[position]
        if class_id == NO_CLASS:
            tally["unlabeled"] += 1
        elif image_id not in chosen:
            group = group_of(image_id, plan.candidates[position].group, by_image)
            chosen[image_id] = Labelled(image_id, class_id, group)
            if position in plan.measure:
                measured.add(image_id)
            if position in plan.sets:
                sets[image_id] = plan.sets[position]
        elif chosen[image_id].class_id != class_id:
            tally["in_import"] += 1
            record = records.get(image_id)
            label = record.name if record is not None else image_id
            before, after = names.get(chosen[image_id].class_id, ""), names.get(class_id, "")
            conflicts.append(_conflict(label, before, after, True))
    return chosen, conflicts, measured, sets


def _unlist_repeats(report: ImportReport, plan: LabeledPlan) -> None:
    """Take out of the duplicates a file the import lists twice with two classes (it is a conflict instead).

    Two files with the same bytes stay a duplicate: only the same file listed twice is taken out.

    Args:
        report: what the import did; its ``duplicates`` lose the repeated rows.
        plan: the plan (the class of each candidate).
    """
    first: dict[str, tuple[str, Path]] = {}
    for position in sorted(report.resolved):
        image_id, class_id = report.resolved[position], plan.class_ids[position]
        candidate = plan.candidates[position]
        if class_id == NO_CLASS:
            continue
        if image_id not in first:
            first[image_id] = (class_id, candidate.path)
        elif first[image_id][0] != class_id and first[image_id][1] == candidate.path:
            name = candidate.name
            repeat = next(
                (item for item in report.duplicates if (item.id, item.name) == (image_id, name)), None
            )
            if repeat is not None:
                report.duplicates.remove(repeat)


def _wanted(item: Labelled, sets: dict[str, tuple[str, ...]], several_per_image: bool) -> ClassImport:
    """Give the class an import sets on one image.

    Args:
        item: the image and its class.
        sets: every class of the images the CSV gave several or none, by id.
        several_per_image: True in a project with several classes per image, where even one class is a set.

    Returns:
        The class to import; with every class of the image when they are set as a whole.
    """
    several = sets.get(item.image_id)
    if several is None and several_per_image:
        several = (item.class_id,)  # there even one class is a set, or the measure would skip it
    return ClassImport(item.image_id, item.class_id, several)


def _label_all(
    images: Images,
    labels: Labels,
    project_id: str,
    plan: LabeledPlan,
    resolved: dict[int, str],
    context: JobContext,
) -> tuple[Counter[str], list[JsonObject], bool, set[str]]:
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
        ``in_import`` and ``unlabeled``, the images imported with no label; ``taught`` (the images whose
        label is now the imported class) and ``reference``, the split; ``to_label`` and ``pending``, the
        images that get a class and the ones a cancel left without it), the conflicts (all of them), True
        when the job was cancelled before every image was labelled and the ids of the classes that got an
        image.
    """
    tally: Counter[str] = Counter()
    chosen, conflicts, measured, sets = _first_classes(images, plan, project_id, resolved, tally)
    tally["to_label"] = len(chosen)
    project = images.projects.get(project_id)
    classes = project.classes_of(plan.annotation_type)
    several_per_image = project.multi_label and plan.annotation_type == CLASSIFICATION
    teachable = [item for item in chosen.values() if item.image_id not in measured]
    if plan.annotation_type == ANOMALY and plan.purpose == TEACH_SOME:
        # the anomaly type learns from Normal images only: every image of a defect class is kept to measure
        normal = {item.id for item in classes if item.reserved}
        teachable = [item for item in teachable if item.class_id in normal]
    taught = choose_taught(teachable, plan.purpose, plan.per_class, plan.seed, KEEP_TO_MEASURE)
    via = REFERENCE_SOME if plan.purpose != MEASURE_ALL else REFERENCE_ALL
    names = {item.id: item.name for item in classes}
    records = images.load(project_id)
    used: set[str] = set()
    order = list(chosen.values())
    for start in range(0, len(order), BULK_CHUNK):
        if context.cancelled():
            tally["pending"] = len(order) - start
            return tally, conflicts, True, used
        context.progress(start, len(order), "labels", LABELS)
        wanted = [_wanted(item, sets, several_per_image) for item in order[start : start + BULK_CHUNK]]
        kept = labels.import_references(
            project_id,
            [item for item in wanted if item.image_id not in taught],
            via,
            annotation_type=plan.annotation_type,
        )
        given = labels.import_classes(
            project_id,
            [item for item in wanted if item.image_id in taught],
            plan.replace_existing,
            annotation_type=plan.annotation_type,
        )
        for item in wanted:
            given_classes = (item.class_id,) if item.classes is None else item.classes
            if item.image_id in kept:
                tally["reference"] += kept[item.image_id].outcome != SAME  # kept the same way: not new
                tally["kept_by_export"] += item.image_id in measured
                used.update(given_classes)
                continue
            result = given[item.image_id]
            tally[result.outcome] += 1
            tally["taught"] += result.outcome != KEPT  # an image that kept its own label teaches nothing new
            if result.outcome != KEPT:
                used.update(given_classes)
            if result.outcome in (KEPT, REPLACED) and result.previous is not None:
                record = records.get(item.image_id)
                label = record.name if record is not None else item.image_id
                before, after = names.get(result.previous, ""), names.get(item.class_id, "")
                conflicts.append(_conflict(label, before, after, result.outcome == KEPT))
    context.progress(len(chosen), len(chosen), "labels", LABELS)
    return tally, conflicts, False, used


def _drop_empty_classes(images: Images, project_id: str, plan: LabeledPlan, used: set[str]) -> list[str]:
    """Remove the classes this import created that no image got (every file kept another class).

    Args:
        images: the image store (for the projects).
        project_id: the project id.
        plan: the plan.
        used: the ids of the classes that got an image.

    Returns:
        The names of the classes removed.
    """
    empty = {
        class_id: name
        for name, class_id in zip(plan.created, plan.created_ids, strict=False)
        if class_id not in used
    }
    if empty:
        images.projects.update(
            project_id,
            lambda project: replace(
                project, classes=tuple(item for item in project.classes if item.id not in empty)
            ),
        )
    return list(empty.values())


def _put_tags(images: Images, project_id: str, plan: LabeledPlan, resolved: dict[int, str]) -> None:
    """Put back on the imported images the tags their export wrote; a tag that is not a valid name is dropped.

    Args:
        images: the image store (for the projects).
        project_id: the project id.
        plan: the plan, with the tags by candidate position.
        resolved: image id by candidate position, from the report of the import.
    """
    by_tag: dict[str, list[str]] = {}
    for position, names in plan.tags.items():
        if (image_id := resolved.get(position)) is not None:
            for name in names:
                by_tag.setdefault(name, []).append(image_id)
    store = images.tags
    for name, image_ids in by_tag.items():
        try:
            store.add(project_id, image_ids, name)
        except (TagNameEmpty, TagNameTooLong, TagNameSeparator):
            continue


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
        stage_progress(context, IMAGES),
        context.cancelled,
        plan.ignored,
        plan.detect_masks,
        partial(place_in_task, project_id, target),
    )
    report.ignored_names = plan.ignored_names
    report.unreadable = plan.unreadable
    report.data_folders = plan.data_folders
    _unlist_repeats(report, plan)
    tally, conflicts, stopped, used = _label_all(images, labels, project_id, plan, report.resolved, context)
    _put_tags(images, project_id, plan, report.resolved)
    report.cancelled = report.cancelled or stopped
    empty = [] if report.cancelled else _drop_empty_classes(images, project_id, plan, used)
    result = report_result(report)
    result["labels"] = {
        **outcome_counts(tally),
        "to_label": tally["to_label"],
        "pending": tally["pending"],
        "purpose": plan.purpose,
        "per_class": plan.per_class,
        "seed": plan.seed,
        "kept_by_export": tally["kept_by_export"],
        "classes_created": [name for name in plan.created if name not in empty],
        "classes_empty": empty,
        "skipped": plan.skipped,
        "replace": plan.replace_existing,
        **kept_lists(conflicts, plan.missing),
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
    check_purpose(purpose, per_class)
    ensure_no_import(scheduler, images, project_id)
    names = {normalize_name(key) for key in scan.keys if key is not None}
    names.update(normalize_name(name) for found in scan.sets.values() for name in found)
    resolved = resolve_choices(classes, project_id, choices, names, annotation_type)
    drawn = default_seed(project_id) if seed is None else seed
    plan = build_plan(
        scan, resolved, replace_existing, detect_masks, import_unclassified, purpose, per_class, drawn
    )
    run = partial(run_import_labeled, images, labels, project_id, plan, target=target)
    shown = labeled_params(params, target, annotation_type, replace_existing, purpose, per_class, drawn)
    shown["detect_masks"] = detect_masks
    return submit_import(scheduler, images, project_id, run, shown)
