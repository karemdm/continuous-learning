"""The suggestions of a project: summaries and samples, the answers of a person and the batch actions."""

from functools import partial
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query
from fastapi.responses import FileResponse

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_ml import NoLikelySuggestion, SampleChanged, SuggestionsNotOrphaned
from continuous_learning.core.errors_projects import TypeNotAvailable
from continuous_learning.core.scheduler import LIGHT
from continuous_learning.labeling.boxes.accept import (
    count_above,
    has_likely,
    job_kind,
    pending_pool,
    run_accept_likely,
    undo_accepted,
)
from continuous_learning.labeling.boxes.batch import (
    SAMPLE_DEFAULT,
    SAMPLE_MAX,
    error_bound,
    level_runs,
    sample,
    summarize,
    unchecked_bound,
)
from continuous_learning.labeling.classes.constants import (
    BOX_TYPES,
    SHAPE_TYPES,
    SUGGESTION_ID,
)
from continuous_learning.labeling.classes.drop import made_by_version
from continuous_learning.labeling.classes.review import ACCEPT, CORRECT, LIKELY, ReviewOp
from continuous_learning.ml.versions.models import has_version
from continuous_learning.ml.versions.versions import suggesting_version
from continuous_learning.projects.project_models import require_type
from continuous_learning.web.api.deps import (
    ImagesDep,
    LabelsDep,
    MarksDep,
    ProjectsDep,
    SchedulerDep,
    TasksDep,
)
from continuous_learning.web.api.job_schemas import JobOut, job_out
from continuous_learning.web.api.labels.labels_schemas import LabelOut
from continuous_learning.web.api.labels.labels_views import label_out
from continuous_learning.web.api.labels.mask_suggestions import (
    decoded_pixels,
    suggestion_png,
    version_gives_scores,
)
from continuous_learning.web.api.labels.own_checks import check_own_label
from continuous_learning.web.api.labels.suggestion_schemas import (
    AcceptIn,
    AcceptLikelyIn,
    BoxAboveOut,
    BoxBoundOut,
    BoxLikelyOut,
    BoxSampleItem,
    BoxSampleOut,
    BoxSummaryOut,
    ClearOut,
    ForgetIn,
    MaskSampleItem,
    MaskSampleOut,
    ReviewSet,
    SuggestionOut,
    UndoIn,
    UndoLikelyIn,
    UndoLikelyOut,
)
from continuous_learning.web.api.labels.suggestion_views import (
    anomaly_of,
    box_suggestion_out,
    edited_size,
    likely_from_of,
    likely_of,
    mask_suggestion_out,
    require_scope_type,
    scope_pool,
    suggestion_out,
)
from continuous_learning.web.api.models.auto_learn_state import AfterLabelWrite
from continuous_learning.web.api.schemas import TYPE_PATH

router = APIRouter(prefix="/api")

# The types whose suggestions carry a score of the model a cutoff can be typed for: boxes, masks and regions
SCORED_TYPES = BOX_TYPES | SHAPE_TYPES
FROM_TEXT = "from_text"  # the ``likely`` status of a scope whose suggestions were all found from a text


@router.get(TYPE_PATH + "/suggestions/summary")
def get_box_summary(
    project_id: str,
    annotation_type: str,
    labels: LabelsDep,
    tasks: TasksDep,
    task: Annotated[int | None, Query(ge=1)] = None,
    job: Annotated[int | None, Query(ge=1)] = None,
    above: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
) -> BoxSummaryOut:
    """Count the suggestions of a scope per level and place the steps of the slider.

    Args:
        project_id: the project.
        annotation_type: the annotation type (of boxes, of polygons and masks, or of a class of the image).
        labels: the label store.
        tasks: the task store.
        task: count only this task (404 ``task_not_found``).
        job: count only this job of the task, from 1; it needs ``task``.
        above: also count the suggestions with a score of at least it (what "Accept all above" accepts).

    Returns:
        Boxes and images per level, the thresholds, the version the suggestions come from and the score from
        which it calls a suggestion Likely; when every suggestion was found from a text, no version and
        ``likely`` ``from_text``. An image kept to measure is never counted. 422
        ``type_not_available`` for an unknown type.
    """
    pool = scope_pool(labels, tasks, project_id, annotation_type, task, job)
    found = summarize(pool)
    folder = labels.projects.path_of(project_id)
    only_text = found.from_text > 0 and found.from_text == sum(found.boxes.values())
    model = None if only_text else suggesting_version(folder, annotation_type)
    counted = None if above is None else count_above(pool, above)
    return BoxSummaryOut(
        model=model,
        boxes=found.boxes,
        images=found.images,
        thresholds=list(found.thresholds),
        likely=BoxLikelyOut(status=FROM_TEXT) if only_text else likely_of(folder, model),
        provides_scores=version_gives_scores(folder, model) if annotation_type in SHAPE_TYPES else None,
        likely_from=likely_from_of(folder, model) if annotation_type in SCORED_TYPES else None,
        above=None if counted is None else BoxAboveOut(boxes=counted[0], images=counted[1]),
    )


@router.get(TYPE_PATH + "/suggestions/sample")
def get_box_sample(
    project_id: str,
    annotation_type: str,
    labels: LabelsDep,
    tasks: TasksDep,
    level: Literal["likely", "uncertain"] = "likely",
    n: Annotated[int, Query(ge=1, le=SAMPLE_MAX)] = SAMPLE_DEFAULT,
    seed: Annotated[int, Query(ge=0)] = 0,
    task: Annotated[int | None, Query(ge=1)] = None,
    job: Annotated[int | None, Query(ge=1)] = None,
) -> BoxSampleOut | MaskSampleOut:
    """Draw a seeded simple random sample of the suggestions of a level.

    Args:
        project_id: the project.
        annotation_type: the annotation type (of boxes, of polygons and masks, or of a class of the image).
        labels: the label store.
        tasks: the task store.
        level: ``likely`` (default) or ``uncertain``.
        n: how many boxes at most (default 30).
        seed: the seed; the same seed gives the same sample.
        task: draw only from this task.
        job: draw only from this job of the task; it needs ``task``.

    Returns:
        The boxes (``boxes``) or the masks and regions (``masks``) drawn at random, in random order, each
        with the ``run`` that made it; fewer than ``n`` when the scope has fewer. ``runs`` names the runs of
        the level in the whole scope, what the batch accept sends back.
    """
    pool = scope_pool(labels, tasks, project_id, annotation_type, task, job)
    runs = level_runs(pool, level)
    if annotation_type in SHAPE_TYPES:
        return MaskSampleOut(
            level=level,
            seed=seed,
            masks=[MaskSampleItem(**item) for item in sample(pool, level, n, seed)],
            runs=runs,
        )
    return BoxSampleOut(
        level=level,
        seed=seed,
        boxes=[BoxSampleItem(**item) for item in sample(pool, level, n, seed)],
        runs=runs,
    )


@router.get(TYPE_PATH + "/suggestions/bound")
def get_box_bound(
    project_id: str,
    annotation_type: str,
    projects: ProjectsDep,
    checked: Annotated[int, Query(ge=1, le=SAMPLE_MAX)],
    wrong: Annotated[int, Query(ge=0, le=SAMPLE_MAX)] = 0,
    total: Annotated[int | None, Query(ge=1)] = None,
) -> BoxBoundOut:
    """Say how rare the wrong boxes or masks of a batch may still be after a sample was checked.

    Args:
        project_id: the project.
        annotation_type: the annotation type (of boxes, of polygons and masks, or of a class of the image).
        projects: the project store.
        checked: how many of the sample the person checked.
        wrong: how many of them were wrong (at most ``checked``).
        total: how many suggestions the batch has, when known.

    Returns:
        Without ``total``, ``k`` for "up to about 1 in k may still be wrong": the exact one-sided 95% upper
        bound (Clopper-Pearson) of the share of wrong ones. With ``total``, ``unchecked`` (the suggestions
        accepted without a check) and ``most`` (how many of them may still be wrong: the exact bound of a draw
        without replacement), and ``k`` the share ``most`` of ``unchecked`` as "1 in k" (null when nothing is
        unchecked). 422 ``type_not_available`` for an unknown type, ``invalid_request`` for ``wrong`` above
        ``checked``; 404 ``project_not_found`` or ``type_not_found``.
    """
    require_scope_type(annotation_type)
    require_type(projects.get(project_id), annotation_type)
    if wrong > checked:
        raise InvalidRequest("wrong")
    if total is None:
        return BoxBoundOut(checked=checked, wrong=wrong, k=error_bound(checked, wrong) or 1)
    unchecked, most = unchecked_bound(total, checked, wrong)
    k = unchecked // most if most else None
    return BoxBoundOut(checked=checked, wrong=wrong, k=k, total=total, unchecked=unchecked, most=most)


@router.post(TYPE_PATH + "/suggestions/clear")
def clear_orphaned(project_id: str, annotation_type: str, labels: LabelsDep) -> ClearOut:
    """Remove the pending suggestions of a type whose version no longer exists; labels never change.

    Suggestions found from a text have no version: they stay, to be accepted or rejected.

    The way out for suggestions left on the images by a version that was deleted (``suggestions.orphaned`` of
    ``GET .../labels/summary``). While the version the suggestions come from exists, nothing is removed.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        labels: the label store.

    Returns:
        ``cleared``: the images that lost a suggestion. 409 ``suggestions_not_orphaned`` while the version the
        suggestions come from exists.

    Raises:
        SuggestionsNotOrphaned: if the version the suggestions come from exists.
    """
    require_type(labels.projects.get(project_id), annotation_type)
    folder = labels.projects.path_of(project_id)
    model = suggesting_version(folder, annotation_type)
    if has_version(folder, annotation_type, model) or not labels.has_suggestion_of(
        project_id, annotation_type, made_by_version
    ):
        raise SuggestionsNotOrphaned(model)
    return ClearOut(cleared=labels.drop_suggestions(project_id, annotation_type, made_by_version))


@router.post(TYPE_PATH + "/suggestions/accept-likely", status_code=202)
def accept_likely(
    project_id: str,
    annotation_type: str,
    body: AcceptLikelyIn,
    labels: LabelsDep,
    tasks: TasksDep,
    scheduler: SchedulerDep,
) -> JobOut:
    """Queue the light job that accepts every Likely suggestion of a scope as it is (never one click each).

    Args:
        project_id: the project.
        annotation_type: the annotation type (of boxes, of polygons and masks, or of a class of the image).
        body: the scope (task and job), ``use_as_example``, the explicit opt-in that the boxes also teach
            (boxes only: masks, regions and classes of the image never teach this way), and ``leave_out``, the
            images a person marked wrong in the sample: they stay pending review, and ``checked``, the
            suggestions marked right in it: they are written ``confirmed`` and teach while the stored
            suggestion still comes from the run sent with it. ``runs``, the runs of the sample, binds the
            accept to the suggestions that were sampled. ``min_score`` (boxes, masks and regions) accepts
            every suggestion with a score of at least it instead, Uncertain ones too, all ``accepted_batch``.
        labels: the label store.
        tasks: the task store.
        scheduler: the job queue.

    Returns:
        The queued ``box_accept_likely`` (``mask_accept_likely``, ``class_accept_likely``) job; its result has
        ``accepted``, ``images``, ``written`` (each image with the revision the batch left, what
        ``undo-likely`` takes back) and ``skipped`` (images that could not be written, with the reason). 404
        ``project_not_found``, ``type_not_found`` or ``task_not_found``, 409 ``no_likely_suggestion`` (no
        image of the scope has one) and 409 ``sample_changed`` (the Likely suggestions now come from other
        runs than the sample: a newer version replaced them) before anything is queued, 422
        ``invalid_request`` for a ``job`` without a ``task``, ``use_as_example`` for a type that is not of
        boxes, or ``min_score`` for a class of the image or with a sample (``checked``, ``runs``,
        ``use_as_example``).
    """
    require_scope_type(annotation_type)
    require_type(labels.projects.get(project_id), annotation_type)
    if body.job is not None and body.task is None:
        raise InvalidRequest("job")
    if annotation_type not in BOX_TYPES and body.use_as_example:
        raise InvalidRequest("use_as_example")
    if body.min_score is not None and (
        annotation_type not in SCORED_TYPES or body.checked or body.runs is not None or body.use_as_example
    ):
        raise InvalidRequest("min_score")
    only = None if body.task is None else tasks.image_ids(project_id, body.task, body.job)
    leave_out = frozenset(body.leave_out)
    pool = pending_pool(labels, project_id, annotation_type, only)
    if not has_likely(pool, leave_out, body.min_score):
        raise NoLikelySuggestion()
    runs = None if body.runs is None else frozenset(body.runs)
    if runs is not None and frozenset(level_runs(pool, LIKELY)) != runs:
        raise SampleChanged()
    checked = frozenset((item.image_id, item.id, item.run) for item in body.checked)
    run = partial(
        run_accept_likely,
        labels,
        project_id,
        annotation_type,
        only,
        body.use_as_example,
        leave_out=leave_out,
        checked=checked,
        runs=runs,
        min_score=body.min_score,
    )
    params: dict[str, Any] = {"type": annotation_type, "use_as_example": body.use_as_example}
    if body.min_score is not None:
        params["min_score"] = str(body.min_score)  # the params of a job are texts and whole numbers
    if body.task is not None:
        params["task"] = body.task
    if body.job is not None:
        params["job"] = body.job
    if leave_out:
        params["leave_out"] = len(leave_out)
    if checked:
        params["checked"] = len(checked)
    return job_out(scheduler.submit(job_kind(annotation_type), run, project_id, params, lane=LIGHT))


@router.post(TYPE_PATH + "/suggestions/undo-likely", dependencies=[AfterLabelWrite])
def undo_likely(
    project_id: str, annotation_type: str, body: UndoLikelyIn, labels: LabelsDep
) -> UndoLikelyOut:
    """Take back a batch accept: every image it wrote is pending review again, unless it changed since.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        body: the images the batch wrote (``written`` of the job result), each with the revision it left.
        labels: the label store.

    Returns:
        ``undone`` and ``skipped``: an image changed since keeps its label and is listed with the reason
        (``label_conflict``, ``nothing_to_undo``, ``image_not_found``).
    """
    require_scope_type(annotation_type)
    written = [(item.image_id, item.rev) for item in body.images]
    return UndoLikelyOut.model_validate(undo_accepted(labels, project_id, annotation_type, written))


@router.get(TYPE_PATH + "/suggestions/{image_id}")
def get_suggestion(
    project_id: str,
    annotation_type: str,
    image_id: str,
    images: ImagesDep,
    labels: LabelsDep,
    include_reference: bool = False,
) -> SuggestionOut:
    """Give the suggestion of an image: its best classes with the level and the examples it looks like.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        image_id: the image.
        images: the image store.
        labels: the label store.
        include_reference: True to give the suggestion of an image whose reference no person has seen (by
            default it is held back, so the measure stays blind).

    Returns:
        The suggestion; ``has_suggestion`` is false when there is none, a person already labelled the image
        or it is held back. The scores of an image kept to measure are null.
    """
    record = labels.get(project_id, image_id, annotation_type=annotation_type)
    if annotation_type in BOX_TYPES:
        return box_suggestion_out(record, include_reference)
    if annotation_type in SHAPE_TYPES:
        return mask_suggestion_out(record, labels.projects.path_of(project_id), include_reference)
    return suggestion_out(
        record,
        images,
        project_id,
        include_reference,
        anomaly_of(labels, project_id, annotation_type, record),
    )


@router.get(TYPE_PATH + "/suggestions/{image_id}/masks/{suggestion_id}.png")
def get_suggestion_mask(
    project_id: str,
    annotation_type: str,
    image_id: str,
    suggestion_id: str,
    labels: LabelsDep,
    include_reference: bool = False,
) -> FileResponse:
    """Send the 1-bit PNG of a suggested mask or region of an image (the size of the image).

    Args:
        project_id: the project.
        annotation_type: the annotation type (of polygons and masks).
        image_id: the image.
        suggestion_id: the suggestion.
        labels: the label store.
        include_reference: True to send the pixels of an image kept to measure that nobody has seen (by
            default they are held back, so the measure stays blind).

    Returns:
        The PNG; 409 ``no_suggestion`` when the image has no such suggestion, a person answered it or it is
        held back; 422 ``type_not_available`` for a type without masks.
    """
    if annotation_type not in SHAPE_TYPES:
        raise TypeNotAvailable(annotation_type, "segmentation")
    record = labels.get(project_id, image_id, annotation_type=annotation_type)
    path = suggestion_png(labels.projects.path_of(project_id), record, suggestion_id, include_reference)
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-cache"})


@router.post(TYPE_PATH + "/suggestions/{image_id}/review", dependencies=[AfterLabelWrite])
def review_suggestion(
    project_id: str, annotation_type: str, image_id: str, body: ReviewSet, labels: LabelsDep, marks: MarksDep
) -> LabelOut:
    """Answer the suggestion of an image: accept it, correct it with another class, or reject it.

    The server copies the class, model, run and level of the stored suggestion into the label (``from``), so a
    client cannot forge a ``confirmed`` label: accept is ``confirmed`` (``accepted_batch`` with ``batch``),
    correct is ``corrected``, reject moves the guess to ``rejected_suggestions`` (never a negative example);
    with several classes per image, a reject with ``class_id`` rejects only that class of the suggested set.
    The class of an image corrected by the person is their own label, so it counts as checked by them.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        image_id: the image.
        body: the revision the client saw, the answers (one for the class of an image), ``batch`` and the
            ``run`` of the suggestion shown.
        labels: the label store.
        marks: the mark store (a correction counts as checked).

    Returns:
        The label with its new ``rev``; 409 ``no_suggestion`` when there is no such suggestion, or it is a
        "Don't know" that is accepted, corrected or rejected (a class chosen there is a plain label), 409
        ``suggestion_changed`` (nothing written; ``params`` has the new ``model``, ``run`` and ``suggestion``)
        when a newer version replaced the suggestion shown, 409 ``label_conflict`` when ``rev`` is old, 422
        ``invalid_request`` for a correction to the suggested class or without a class, ``batch`` with
        anything but accept, or a reject of a class outside the suggested set of a multi-label type, and 422
        ``box_degenerate`` or ``box_outside`` for a moved box under one pixel or outside the image.
    """
    size = edited_size(labels, project_id, image_id, annotation_type, body)
    ops = [
        ReviewOp(
            item.id,
            item.action,
            item.class_id,
            None if item.bbox is None else (item.bbox[0], item.bbox[1], item.bbox[2], item.bbox[3]),
            None if item.png is None or size is None else decoded_pixels(item.png, *size),
            run=item.run,
        )
        for item in body.ops
    ]
    record = labels.review(
        project_id,
        image_id,
        body.rev,
        ops,
        batch=body.batch,
        annotation_type=annotation_type,
        run=body.run,
        use_as_example=body.use_as_example,
    )
    if annotation_type not in SHAPE_TYPES and all(op.action == CORRECT for op in ops):
        check_own_label(marks, labels, project_id, annotation_type, image_id)
    return label_out(record)


@router.post(TYPE_PATH + "/suggestions/{image_id}/undo", dependencies=[AfterLabelWrite])
def undo_review(
    project_id: str, annotation_type: str, image_id: str, body: UndoIn, labels: LabelsDep
) -> LabelOut:
    """Take back the last review of an image: the label it made is removed, or the rejected guess comes back.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        image_id: the image.
        body: the revision the client saw and, for a class of the whole image, the answer it takes back
            (without it, the last write of the image must be that review).
        labels: the label store.

    Returns:
        The label with its new ``rev`` (the image is pending review again); 409 ``nothing_to_undo`` when the
        last write of the image is not a review, 409 ``label_conflict`` when ``rev`` is old.
    """
    undone = labels.undo_review(
        project_id, image_id, body.rev, annotation_type=annotation_type, answer=body.answer
    )
    return label_out(undone)


@router.post(TYPE_PATH + "/suggestions/{image_id}/forget")
def forget_rejection(
    project_id: str, annotation_type: str, image_id: str, body: ForgetIn, labels: LabelsDep
) -> LabelOut:
    """Forget the rejections of a class on an image (the next suggestion may offer it again), or undo that.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        image_id: the image.
        body: the revision the client saw, the class and ``restore`` (the Undo of the toast).
        labels: the label store.

    Returns:
        The label with its new ``rev``; the rejections stay in ``rejected_suggestions`` with ``forgotten_at``;
        409 ``nothing_to_undo`` when there is no such rejection, 409 ``label_conflict`` when ``rev`` is old.
    """
    return label_out(
        labels.forget_rejection(
            project_id,
            image_id,
            body.rev,
            body.class_id,
            restore=body.restore,
            annotation_type=annotation_type,
        )
    )


@router.post(TYPE_PATH + "/suggestions/{image_id}/accept", dependencies=[AfterLabelWrite])
def accept_suggestion(
    project_id: str, annotation_type: str, image_id: str, body: AcceptIn, labels: LabelsDep
) -> LabelOut:
    """Accept the suggestion of an image as ``confirmed`` (an alias of ``review`` with one ``accept``).

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        image_id: the image.
        body: the revision the client saw and the ``run`` of the suggestion shown.
        labels: the label store.

    Returns:
        The label with its new ``rev``; 409 ``no_suggestion`` when the image has no suggestion, the model said
        "Don't know" or a person already labelled it, 409 ``suggestion_changed`` when a newer version replaced
        the suggestion shown, 409 ``label_conflict`` when ``rev`` is old.
    """
    ops = [ReviewOp(SUGGESTION_ID, ACCEPT)]
    return label_out(
        labels.review(project_id, image_id, body.rev, ops, annotation_type=annotation_type, run=body.run)
    )
