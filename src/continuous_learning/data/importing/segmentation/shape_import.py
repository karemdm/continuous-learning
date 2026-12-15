"""Import images together with their polygons and masks: the preview, the mapping of names and the apply.

The readers (``shape_coco.py``, ``shape_yolo.py``, ``shape_cvat.py``, ``shape_masks.py``) turn a source into
a ``ShapeScan``; the rest follows the import with boxes (``box_import.py``): the same preview of names with
the proposed classes, the same choices (an existing class, a new class or ignore), the same choice of what
the labels are for (``teach_some``, ``measure_all``, ``teach_all``, drawn so that every class gets its
examples: ``reference_split.choose_taught_sets``) and the same ``import_images`` job, with progress and
cancel.

**What is stored.** Each object is kept: a polygon of one ring stays a polygon (its vertices
relative to the image, clamped to it); a polygon in several parts, a run-length and the regions of a mask file
become masks, and in a mask file each part of a value (pixels joined by a side) is one object. A COCO
``iscrowd`` region is many objects, not one, and is refused (``shape_crowd``). Overlapping objects are kept
as they are; the export chooses whether the files describe each object or the class of each pixel.

**Refused shapes.** A shape the reader could not use is counted with its reason (``shape_scan``); a shape with
no pixel inside the image is refused when the import is applied (``shape_empty``), as is one whose geometry
does not fit the image (``shape_invalid``). An image keeps being imported with the shapes that remain.

**complete.** As for boxes, the formats list every object of an image, so by default (``all_listed``) an image
is marked complete, and one with no shape is No object; a refused shape or an image whose every shape was
ignored leaves it unmarked. Only an image marked complete teaches.

The result of the job is the one of ``import_images`` plus ``labels``: the counts of the import with boxes
(``set``, ``replaced``, ``kept``, ``same``, ``unlabeled``, ``in_import``, ``taught``, ``reference``,
``complete``, ``refused``, ``refused_items``, ``skipped``, ``classes_created``, ``conflicts``, ``missing``...)
with ``objects`` and ``reference_objects`` for the shapes written, ``geometry`` (the geometry issues of the
labels of the import) and ``shapes: true``.
"""

from collections.abc import Sequence
from dataclasses import replace
from functools import partial

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.scheduler import Job, JobContext, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.importing.classification.labeled_names import (
    normalize_name,
)
from continuous_learning.data.importing.classification.labeled_plan import (
    CONFLICTS_KEPT,
    KEEP,
    MISSING_KEPT,
    REPLACE,
    ClassChoice,
    resolve_choices,
)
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
    Tagged,
    choose_taught_sets,
    default_seed,
    group_of,
)
from continuous_learning.data.importing.segmentation.shape_plan import (
    Objects,
    ShapeItem,
    ShapePlan,
    ShapeTally,
    build_objects,
    build_shape_plan,
)
from continuous_learning.data.importing.segmentation.shape_scan import (
    SHAPE_INVALID,
    ShapeScan,
)
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.checks.scan import issue_counts
from continuous_learning.labeling.classes.constants import KEPT, REPLACED, SAME, SET
from continuous_learning.labeling.classes.constants import MEASURE_ALL as REFERENCE_ALL
from continuous_learning.labeling.classes.constants import MEASURE_SOME as REFERENCE_SOME
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.core.groups import load_groups
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.tasks import ImportTarget


def _items(
    images: Images, plan: ShapePlan, project_id: str, resolved: dict[int, str], tally: ShapeTally
) -> list[ShapeItem]:
    """Keep the images that were imported and can get a label.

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
    chosen: dict[str, ShapeItem] = {}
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
        chosen[image_id] = ShapeItem(image_id, planned, group_of(image_id, planned.candidate.group, by_image))
    return list(chosen.values())


def _label_one(
    labels: Labels,
    project_id: str,
    plan: ShapePlan,
    item: ShapeItem,
    objects: Objects,
    taught: bool,
    tally: ShapeTally,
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
) -> tuple[ShapeTally, bool]:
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
    tally = ShapeTally()
    items = _items(images, plan, project_id, resolved, tally)
    names = {item.id: item.name for item in images.projects.get(project_id).classes_of(plan.annotation_type)}
    taught = choose_taught_sets(
        [
            Tagged(item.image_id, frozenset(class_id for class_id, _ in item.planned.shapes), item.group)
            for item in items
        ],
        plan.purpose,
        plan.per_class,
        plan.seed,
        names,
    )
    records = images.load(project_id)
    for done, item in enumerate(items):
        if context.cancelled():
            return tally, True
        context.progress(done, len(items), "labels")
        record = records[item.image_id]
        objects = build_objects(item.planned.shapes, plan.annotation_type, record.width, record.height)
        for reason in objects.refused:
            tally.refuse(record.name, reason)
        if objects.refused and item.planned.complete:
            # A listed shape is refused here: the image no longer holds every object (the preview says so).
            item.planned = replace(item.planned, complete=False)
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
        "geometry": issue_counts(labels, project_id, plan.annotation_type, report.resolved.values()),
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
