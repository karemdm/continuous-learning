"""Import images together with their boxes: the preview, the mapping of names to classes and the apply.

An annotation file (COCO, YOLO, CVAT XML, Pascal VOC XML) lists images and, for each, boxes with the *name* of
a class. The readers (``box_coco.py``, ``box_yolo.py``, ``box_cvat.py``, ``box_voc.py``) turn them into a
``BoxScan``; the rest is shared, and follows the import with classes (``labeled_import.py``):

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
is ``reference_split.choose_taught_sets``: an image counts for every class it has boxes of, the classes are
served from the rarest, and each gets ``per_class`` images when the import has them; an image with no box is
drawn apart. It is reproducible from the seed, and the preview counts it the same way (``BoxPreview.sets``).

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
``same``, ``unlabeled`` (images with no box), ``in_import`` (the same bytes listed twice: the boxes of both
are joined) with ``merged`` (up to 200, each ``{image, listing, boxes, added}``: the first name, the other
name, its box count and the boxes it added),
``taught`` and ``reference`` (images), ``boxes`` and ``reference_boxes``, ``complete``, ``refused`` (a count
per reason), ``refused_items`` (up to 200, each ``{image, reason}``) and ``refused_omitted``, ``skipped``
(boxes of an ignored name), ``classes_created``, ``conflicts`` (up to 200, each ``{image, from, to, kept}``
with box counts), ``missing``, ``missing_count``, ``unlisted``, ``ignored`` (what the source says about boxes
that the app does not keep, by name, with the boxes each concerns: the VOC ``difficult`` and ``truncated``),
``geometry`` (the geometry issues of the labels of the import, ``labeling/checks/scan.issue_counts``) and the
split: ``purpose``, ``per_class``,
``seed``.
"""

from collections.abc import Sequence
from functools import partial

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.scheduler import Job, JobContext, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.importing.classification.labeled_names import normalize_name
from continuous_learning.data.importing.classification.labeled_plan import (
    CONFLICTS_KEPT,
    KEEP,
    MISSING_KEPT,
    REPLACE,
    ClassChoice,
    resolve_choices,
)
from continuous_learning.data.importing.detection.box_plan import (
    REFUSED_KEPT,
    BoxItem,
    BoxPlan,
    BoxTally,
    build_box_plan,
)
from continuous_learning.data.importing.detection.box_scan import (
    UNLISTED_IMAGE,
    BoxScan,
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
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.boxes import BoxInput, clean_import
from continuous_learning.labeling.checks.scan import issue_counts
from continuous_learning.labeling.classes.constants import IMPORT, KEPT, REPLACED, SAME, SET
from continuous_learning.labeling.classes.constants import MEASURE_ALL as REFERENCE_ALL
from continuous_learning.labeling.classes.constants import MEASURE_SOME as REFERENCE_SOME
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.core.groups import load_groups
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.project_models import DETECTION
from continuous_learning.projects.tasks import ImportTarget


def _items(
    images: Images, plan: BoxPlan, project_id: str, resolved: dict[int, str], tally: BoxTally
) -> list[BoxItem]:
    """Check the boxes of every image that was imported and keep the ones that can be labels.

    When the same bytes are listed twice (two names, as a copy someone made), the boxes of both listings are
    joined (a box with the same class and place in both is kept once), the image is complete only when both
    listings say so, and each extra listing is named in ``tally.merged`` with its box count. A refused box is
    listed under the name the file gave it, so the person finds it in their file.

    Args:
        images: the image store (for the size of each image and its name).
        plan: the plan.
        project_id: the project id.
        resolved: image id by position, from the report of the import.
        tally: what is counted (refused boxes, ``merged``, the outcomes).

    Returns:
        The images with boxes or marked complete, in the order of the files.
    """
    records = images.load(project_id)
    near = load_groups(images.projects.path_of(project_id))
    by_image = near.by_image if near is not None else None
    chosen: dict[str, BoxItem] = {}
    first_name: dict[str, str] = {}
    for _ in range(plan.unlisted_boxes):  # no image to name: the file lists none for these annotations
        tally.refused[UNLISTED_IMAGE] += 1
        if len(tally.items) < REFUSED_KEPT:
            tally.items.append({"image": "", "reason": UNLISTED_IMAGE})
    for position in sorted(resolved):
        image_id, planned = resolved[position], plan.images[position]
        record = records[image_id]
        for reason in planned.refused:
            tally.refused[reason] += 1
            if len(tally.items) < REFUSED_KEPT:
                tally.items.append({"image": planned.candidate.name, "reason": reason})
        found = [BoxInput(None, name, bbox, via=IMPORT) for name, bbox in planned.boxes]
        kept, refused = clean_import(found, record.width, record.height)
        for _, reason in refused:
            tally.refused[reason] += 1
            if len(tally.items) < REFUSED_KEPT:
                tally.items.append({"image": planned.candidate.name, "reason": reason})
        if not kept and not (planned.complete and not planned.boxes):
            tally.outcomes["unlabeled"] += 1
            continue
        if image_id in chosen:
            tally.outcomes["in_import"] += 1
            item = chosen[image_id]
            known = {(box.class_id, tuple(box.bbox)) for box in item.boxes}
            added = [box for box in kept if (box.class_id, tuple(box.bbox)) not in known]
            item.boxes.extend(added)
            item.complete = item.complete and planned.complete
            if len(tally.merged) < REFUSED_KEPT:
                tally.merged.append(
                    {
                        "image": first_name[image_id],
                        "listing": planned.candidate.name,
                        "boxes": len(kept),
                        "added": len(added),
                    }
                )
            continue
        group = group_of(image_id, planned.candidate.group, by_image)
        chosen[image_id] = BoxItem(image_id, kept, planned.complete, group)
        first_name[image_id] = planned.candidate.name
    return list(chosen.values())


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
) -> tuple[BoxTally, bool]:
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
    tally = BoxTally()
    items = _items(images, plan, project_id, resolved, tally)
    names = {item.id: item.name for item in images.projects.get(project_id).classes_of(plan.annotation_type)}
    taught = choose_taught_sets(
        [Tagged(item.image_id, frozenset(box.class_id for box in item.boxes), item.group) for item in items],
        plan.purpose,
        plan.per_class,
        plan.seed,
        names,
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
        "merged": tally.merged,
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
        "ignored": dict(plan.ignored),
        "geometry": issue_counts(labels, project_id, plan.annotation_type, report.resolved.values()),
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
