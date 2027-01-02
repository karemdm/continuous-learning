"""Routes of the labels of an annotation type: read, set, clear, bulk label, count, reserve and promote.

The routes are ``/api/projects/{id}/types/{annotation_type}/labels...``.

Every write of one image says the ``rev`` the client saw; another revision answers 409 ``label_conflict`` with
the current label in ``params.current``, so the interface can show it. A bulk label has no ``rev``: the person
chose the class for the whole selection. Labels stay editable while an import runs; only a project that is
being deleted refuses them.

The boxes of an annotation type of boxes (``detection``) are saved together:
``PUT .../labels/{image_id}/boxes`` sends every box of the image (an id for a box it already has, none for a
new one), ``complete`` and ``absent`` with the ``rev``; coordinates are relative ``[x, y, width, height]``,
clamped to the image, and a degenerate or outside box answers 422 (``box_degenerate``, ``box_outside``,
``box_invalid``). A box may carry ``track`` (its object across the frames of a video, 0 for none) and
``interpolated: false`` (a person confirms a box interpolation filled); see ``tracks_api`` for the tracks.

In a project with several classes per image, ``PUT .../labels/{image_id}/classes`` sends every class of the
image with the ``rev`` (an empty list marks it "none of these"); a single class sent to ``PUT
.../labels/{image_id}`` or to the bulk route is added to the ones the image has.

A reference label (what an imported dataset says, kept to measure) is never part of the label of an image
here: ``has_reference`` only says that there is one, so the screen where a person labels stays blind. The
count of references is in the summary and the class of each one in the list of images (see ``images_api``).
"""

from typing import Annotated, Literal

from fastapi import APIRouter, Query

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.data.groups import measure_groups
from continuous_learning.data.video_segments import same_video_count
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.constants import CONFIRMED, CORRECTED, OBJECT_TYPES
from continuous_learning.labeling.classes.drop import made_by_version
from continuous_learning.labeling.classes.reserve import SHARE_MAX, SHARE_MIN
from continuous_learning.labeling.classes.summaries import BulkReport
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.curation.roles import record_role_change
from continuous_learning.ml.measure.measure import FLOOR_PER_CLASS
from continuous_learning.ml.versions.models import has_version
from continuous_learning.ml.versions.versions import suggesting_version
from continuous_learning.projects.project_models import CLASSIFICATION
from continuous_learning.web.api.deps import LabelsDep, MarksDep, TasksDep
from continuous_learning.web.api.labels.labels_schemas import (
    BoxesSet,
    BulkOut,
    BulkSet,
    ClassesSet,
    LabelOut,
    LabelSet,
    MoveOut,
    MoveSet,
    PromoteOut,
    PromoteSet,
    ReservePreviewOut,
    ReserveSet,
    SummaryOut,
)
from continuous_learning.web.api.labels.labels_views import bulk_out, label_out, summary_out
from continuous_learning.web.api.labels.own_checks import check_own_label
from continuous_learning.web.api.models.auto_learn_state import AfterLabelWrite
from continuous_learning.web.api.schemas import TYPE_PATH

router = APIRouter(prefix="/api")


@router.get(TYPE_PATH + "/labels/summary")
def type_labels_summary(
    project_id: str,
    annotation_type: str,
    labels: LabelsDep,
    tasks: TasksDep,
    task: Annotated[int | None, Query(ge=1)] = None,
    job: Annotated[int | None, Query(ge=1)] = None,
    include_reference: bool = False,
    class_id: Annotated[list[str] | None, Query()] = None,
) -> SummaryOut:
    """Count the images of a project in an annotation type: total, labelled, unlabelled and per class.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        labels: the label store.
        tasks: the task store.
        task: count ``suggestions`` in this task only (404 ``task_not_found``).
        job: count ``suggestions`` in this job of the task only, from 1 (404 ``task_job_not_found``); it needs
            ``task`` (422 ``invalid_request``).
        include_reference: True to count the images held back by the reference rule as to review.
        class_id: repeatable; ``suggestions`` then counts only the images labelled with one of these
            classes or shown with a suggestion of one of them (the same scope as the list with ``class_id``);
            the rest of the summary is of the whole project, so a class filter changes no count of Overview
            or support; 422 ``invalid_request`` above 50 ids.

    Returns:
        The counts; ``scope`` (with ``task`` only) has the images of the task or the job, labelled, per
        class and kept to measure; ``status`` (types of boxes only) has the images of the scope in To label,
        In progress, Complete and No object; ``damaged`` lists the images whose label file cannot be read;
        ``suggestions`` has the three buckets of the scope (to label, to review, labelled), the suggestions
        per level and ``model``, the version the suggestions on the images come from (the current one, else
        the newest), and ``orphaned``, True when images wait for review with a suggestion of a version that
        no longer exists (suggestions found from a text have no version: they are never orphaned);
        ``reference.same_video`` counts the images kept to measure in a segment of a video cut into segments
        (``data/video_segments.py``).

    Raises:
        InvalidRequest: if ``job`` is given without ``task``.
    """
    if job is not None and task is None:
        raise InvalidRequest("job")
    only = None if task is None else tasks.image_ids(project_id, task, job)
    review = labels.review_summary(
        project_id,
        annotation_type=annotation_type,
        only=only,
        include_reference=include_reference,
        class_id=class_id,
    )
    states = (
        labels.status_summary(
            project_id,
            annotation_type=annotation_type,
            only=only,
            include_reference=include_reference,
            class_id=class_id,
        )
        if annotation_type in OBJECT_TYPES
        else None
    )
    folder = labels.projects.path_of(project_id)
    model = suggesting_version(folder, annotation_type)
    orphaned = (
        review.to_review > 0
        and not has_version(folder, annotation_type, model)
        and labels.has_suggestion_of(project_id, annotation_type, made_by_version)
    )
    scope = None if only is None else labels.summary(project_id, annotation_type=annotation_type, only=only)
    out = summary_out(
        labels.summary(project_id, annotation_type=annotation_type), review, states, model, orphaned, scope
    )
    if out.reference.total:
        kept = labels.reference_ids(project_id, annotation_type)
        same = same_video_count(kept, measure_groups(folder))
        out.reference = out.reference.model_copy(update={"same_video": same})
    return out


@router.post(TYPE_PATH + "/labels/bulk", dependencies=[AfterLabelWrite])
def type_bulk_labels(project_id: str, annotation_type: str, body: BulkSet, labels: LabelsDep) -> BulkOut:
    """Label a selection of images with one class of an annotation type, as a person.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        body: the image ids and the class.
        labels: the label store.

    Returns:
        The ids that were labelled and the ones that failed with their error code (404 only for a project,
        annotation type or class that does not exist).
    """
    return bulk_out(
        labels.bulk_set(project_id, body.image_ids, body.class_id, annotation_type=annotation_type)
    )


@router.post(TYPE_PATH + "/labels/move", dependencies=[AfterLabelWrite])
def type_move_objects(project_id: str, annotation_type: str, body: MoveSet, labels: LabelsDep) -> MoveOut:
    """Give the objects of one class another class on a selection of images, as a person.

    Empties a class of an annotation type of objects (boxes, polygons, masks) before it is deleted.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id (its label must be a set of objects).
        body: the images, the class to empty and the class to give.
        labels: the label store.

    Returns:
        The ids that changed, the ones that failed with their error code and the number of objects moved;
        404 for a project, annotation type or class that does not exist, 422 ``type_not_available`` or
        ``invalid_request`` when both classes are the same.
    """
    report = labels.move_objects(
        project_id, body.image_ids, body.from_class_id, body.class_id, annotation_type=annotation_type
    )
    return MoveOut(**bulk_out(report).model_dump(), objects=report.boxes)


def _role_change_out(labels: Labels, project_id: str, annotation_type: str, report: BulkReport) -> PromoteOut:
    """Flag the measure of older versions when images changed role, and write the answer of the change.

    Args:
        labels: the label store.
        project_id: the project id.
        annotation_type: the annotation type whose images changed role.
        report: what moved between examples and references.

    Returns:
        The ids that moved, the ones that failed with the reason and the number of boxes that moved.
    """
    if report.updated:
        folder = labels.projects.path_of(project_id)
        record_role_change(folder, annotation_type, labels.reference_ids(project_id, annotation_type))
    return PromoteOut(**bulk_out(report).model_dump(), boxes=report.boxes)


@router.post(TYPE_PATH + "/labels/promote", dependencies=[AfterLabelWrite])
def type_promote_references(
    project_id: str, annotation_type: str, body: PromoteSet, labels: LabelsDep
) -> PromoteOut:
    """Turn the reference labels of some images into examples (``human``, ``via: import``), on request.

    The reference moves into the label of the image, which then leaves the evaluation. For boxes the
    reference boxes (and ``complete``) become the boxes of the label. Nothing else is changed:
    an image without a reference, or that a person already labelled, is listed in
    ``failed`` with ``no_reference``.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        body: the images.
        labels: the label store.

    Returns:
        The ids that were promoted, the ones that failed with the reason and the number of boxes promoted.
    """
    report = labels.promote_reference(project_id, body.image_ids, annotation_type=annotation_type)
    return _role_change_out(labels, project_id, annotation_type, report)


def _near_groups(labels: Labels, project_id: str) -> dict[str, str] | None:
    """Read the groups a share kept to measure is drawn by (whole groups): near-duplicates and videos.

    Args:
        labels: the label store.
        project_id: the project id.

    Returns:
        The group of each image (``data/groups.measure_groups``), or None when the project has neither.
    """
    return measure_groups(labels.projects.path_of(project_id)) or None


@router.post(TYPE_PATH + "/labels/reserve", dependencies=[AfterLabelWrite])
def type_reserve_labels(
    project_id: str, annotation_type: str, body: ReserveSet, labels: LabelsDep
) -> PromoteOut:
    """Keep labelled images to measure the models: their labels move into references (undone by ``promote``).

    Give ``image_ids`` to keep those images, or ``percent`` to keep that share of each class, drawn at random
    among the labelled images that are not kept yet. An image without a label, or that already has a
    reference, is listed in ``failed`` with ``not_reservable``; one whose keeping would leave a class with no
    image to teach stays an example, listed with ``last_example`` and that ``class``.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        body: the images, or the share.
        labels: the label store.

    Returns:
        The ids that were kept, the ones that failed with the reason and the number of boxes kept.

    Raises:
        InvalidRequest: if the body has both ``image_ids`` and ``percent``, or neither.
    """
    if (body.image_ids is None) == (body.percent is None):
        raise InvalidRequest("image_ids,percent")
    if body.percent is not None:
        groups = _near_groups(labels, project_id)
        report = labels.reserve_share(
            project_id, body.percent, annotation_type=annotation_type, groups=groups
        )
    else:
        report = labels.reserve(project_id, body.image_ids or [], annotation_type=annotation_type)
    return _role_change_out(labels, project_id, annotation_type, report)


@router.get(TYPE_PATH + "/labels/reserve/preview")
def type_reserve_preview(
    project_id: str,
    annotation_type: str,
    labels: LabelsDep,
    percent: Annotated[int, Query(ge=SHARE_MIN, le=SHARE_MAX)],
) -> ReservePreviewOut:
    """Tell what keeping ``percent`` of each class to measure would do, without keeping anything.

    The draw is the one ``POST .../labels/reserve`` makes with the same share, so the numbers are the ones
    the person gets. The dialog shows them while the share is chosen, with a warning when a class would stay
    below the floor of its measure.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        labels: the label store.
        percent: the share of each class.

    Returns:
        The images kept per class, the images each class would then have kept to measure and the floor of a
        class (only for a classification type).
    """
    groups = _near_groups(labels, project_id)
    drawn = labels.reserve_share_preview(project_id, percent, annotation_type=annotation_type, groups=groups)
    already = labels.summary(project_id, annotation_type=annotation_type).reference.per_class
    kept = {class_id: count + drawn.get(class_id, 0) for class_id, count in already.items()}
    return ReservePreviewOut(
        percent=percent,
        images=sum(drawn.values()),
        per_class=drawn,
        kept=kept,
        floor=FLOOR_PER_CLASS if annotation_type == CLASSIFICATION else None,
    )


@router.get(TYPE_PATH + "/labels/{image_id}")
def get_type_label(project_id: str, annotation_type: str, image_id: str, labels: LabelsDep) -> LabelOut:
    """Read the label of an image in an annotation type.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        image_id: the image id.
        labels: the label store.

    Returns:
        The label; an image never labelled in the annotation type has ``rev`` 0 and no class.
    """
    return label_out(labels.get(project_id, image_id, annotation_type=annotation_type))


@router.put(TYPE_PATH + "/labels/{image_id}", dependencies=[AfterLabelWrite])
def put_type_label(
    project_id: str, annotation_type: str, image_id: str, body: LabelSet, labels: LabelsDep, marks: MarksDep
) -> LabelOut:
    """Set the class of an image in an annotation type as a person.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        image_id: the image id.
        body: the class, the ``rev`` the client saw and the provenance (``corrected`` only for an image that
            has a suggestion of a model; ``corrected`` with the class the model guessed is stored as
            ``confirmed``).
        labels: the label store.
        marks: the mark store (a class the person picked on the Label screen counts as checked).

    Returns:
        The label with its new ``rev``; 409 ``label_conflict`` carries the current label when ``rev`` is old;
        422 ``invalid_request`` for ``corrected`` on an image without a suggestion.

    Raises:
        InvalidRequest: if the provenance is ``corrected`` and the image has no suggestion.
    """
    source: str = body.source
    if source == CORRECTED:
        suggestions = labels.get(project_id, image_id, annotation_type=annotation_type).suggestions
        if not suggestions:
            raise InvalidRequest("source")
        if suggestions[0].get("class") == body.class_id:  # the guessed class: accepted
            source = CONFIRMED
    record = labels.set_class(
        project_id,
        image_id,
        body.class_id,
        body.rev,
        source,
        annotation_type=annotation_type,
        how=body.via,
    )
    if body.via is not None and source != CONFIRMED:  # picked on the Label screen, not accepted from a guess
        check_own_label(marks, labels, project_id, annotation_type, image_id)
    return label_out(record)


@router.put(TYPE_PATH + "/labels/{image_id}/classes", dependencies=[AfterLabelWrite])
def put_type_classes(
    project_id: str, annotation_type: str, image_id: str, body: ClassesSet, labels: LabelsDep
) -> LabelOut:
    """Set every class of an image in a project with several classes per image (none: "none of these").

    Args:
        project_id: the project id.
        annotation_type: the annotation type id (classification).
        image_id: the image id.
        body: the classes, the ``rev`` the client saw and how the person picked them.
        labels: the label store.

    Returns:
        The label with its new ``rev`` (the same when nothing changed); 409 ``label_conflict`` carries the
        current label when ``rev`` is old; 422 ``invalid_request`` for a type with one class per image; 404
        ``class_not_found``.
    """
    return label_out(
        labels.set_classes(
            project_id, image_id, body.classes, body.rev, annotation_type=annotation_type, how=body.via
        )
    )


@router.put(TYPE_PATH + "/labels/{image_id}/boxes", dependencies=[AfterLabelWrite])
def put_type_boxes(
    project_id: str,
    annotation_type: str,
    image_id: str,
    body: BoxesSet,
    labels: LabelsDep,
    marks: MarksDep,
) -> LabelOut:
    """Save every box of an image in an annotation type of boxes, with ``complete`` and ``absent``.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id (its label must be a set of boxes).
        image_id: the image id.
        body: the boxes after the edit, ``complete``, ``absent`` and the ``rev`` the client saw.
        labels: the label store.
        marks: the mark store (marking the image complete counts as checking its label).

    Returns:
        The label with its new ``rev`` (the same when nothing changed); 409 ``label_conflict`` carries the
        current label of the annotation type when ``rev`` is old; 422 ``box_invalid``, ``box_degenerate``,
        ``box_outside``, ``absent_has_boxes`` or ``type_not_available``.
    """
    boxes = [
        BoxInput(
            item.id,
            item.class_id,
            item.bbox,
            item.source,
            flags=item.flag_names(),
            track=item.track,
            interpolated=item.interpolated,
        )
        for item in body.boxes
    ]
    was_complete = labels.get(project_id, image_id, annotation_type=annotation_type).complete
    record = labels.set_boxes(
        project_id,
        image_id,
        boxes,
        body.rev,
        complete=body.complete,
        absent=body.absent,
        annotation_type=annotation_type,
    )
    if body.complete and not was_complete:
        check_own_label(marks, labels, project_id, annotation_type, image_id)
    return label_out(record)


@router.delete(TYPE_PATH + "/labels/{image_id}", dependencies=[AfterLabelWrite])
def delete_type_label(
    project_id: str,
    annotation_type: str,
    image_id: str,
    labels: LabelsDep,
    rev: Annotated[int, Query(ge=0)],
    via: Literal["click", "key"] | None = None,
) -> LabelOut:
    """Remove the label of an image in an annotation type (for boxes: every box, ``complete`` and ``absent``).

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        image_id: the image id.
        labels: the label store.
        rev: the revision the client saw.
        via: how the person cleared it on the Label screen (``click`` or ``key``), kept in ``updated.via``.

    Returns:
        The label, now unlabelled, with its new ``rev``; 409 ``label_conflict`` when ``rev`` is old.
    """
    return label_out(labels.clear(project_id, image_id, rev, annotation_type=annotation_type, how=via))
