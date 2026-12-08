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
``box_invalid``).

A reference label (what an imported dataset says, kept to measure) is never part of the label of an image
here: ``has_reference`` only says that there is one, so the screen where a person labels stays blind. The
count of references is in the summary and the class of each one in the list of images (see ``images_api``).
"""

import base64
import binascii
from dataclasses import asdict
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import InvalidRequest, MaskInvalid, ShapeInvalid
from continuous_learning.labeling.boxes.box_status import StatusCounts
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.labeling.classes.constants import CONFIRMED, CORRECTED, OBJECT_TYPES
from continuous_learning.labeling.classes.records import ClassLabel, LabelRecord
from continuous_learning.labeling.classes.reserve import SHARE_MAX, SHARE_MIN
from continuous_learning.labeling.classes.review import ReviewCounts
from continuous_learning.labeling.classes.summaries import BulkReport, LabelSummary, ReferenceSummary
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.geometry import MASK_TO_POLYGON_TOLERANCE, POINTS_MAX, Mask
from continuous_learning.labeling.shapes.mask_pixels import MASK_BYTES_MAX, decode_png, rle_decode
from continuous_learning.labeling.shapes.shapes import HOLES_MAX, POLYGON, TOLERANCE_MAX, ShapeInput
from continuous_learning.ml.versions import suggesting_version
from continuous_learning.web.api.auto_learn_state import AfterLabelWrite
from continuous_learning.web.api.projects_api import TYPE_PATH, Strict, TasksDep

router = APIRouter(prefix="/api")

BULK_MAX = 10_000
BOXES_MAX = 2_000  # boxes of one image in one request
SHAPES_MAX = 2_000  # polygons and masks of one image in one request
PNG_TEXT_MAX = (MASK_BYTES_MAX * 4) // 3 + 4  # base64 of the largest PNG of a mask
Coordinate = Annotated[float, Field(allow_inf_nan=False)]
SHAPED_KINDS = ("box", "mask", "region")  # the rejected suggestions that have a box around them


class ClassLabelOut(BaseModel):
    """The class of a whole image, with its provenance.

    ``from`` (only for a label made from a suggestion) is the suggestion the person saw: model, run, level and
    class.
    """

    class_id: str
    source: str
    at: str
    via: str | None
    origin: dict[str, Any] | None = Field(default=None, serialization_alias="from")


class RejectionOut(BaseModel):
    """A class a person rejected as the suggestion of an image (``forgotten_at`` once they took it back).

    In a type of boxes each rejected box is one item, with its relative ``bbox``; in segmentation each
    rejected mask or region is one item (``kind`` ``mask`` or ``region``) with the ``bbox`` around its pixels.
    """

    class_id: str
    kind: str = "class"
    model: int | None = None
    at: str | None = None
    forgotten_at: str | None = None
    bbox: list[float] | None = None


class LabelOut(BaseModel):
    """The label of one image in an annotation type; ``rev`` (of that type) goes with the next write.

    ``rejected`` lists the classes a person rejected as its suggestion, oldest first (a forgotten one has
    ``forgotten_at``); the next suggestion skips the others. In a type of boxes it lists the rejected boxes.
    """

    image_id: str
    type: str
    rev: int
    state: str
    class_id: str | None
    source: str | None
    image_classes: list[ClassLabelOut]
    objects: list[dict[str, Any]]
    suggestions: list[dict[str, Any]]
    updated: dict[str, Any] | None
    has_reference: bool = False
    complete: bool = False
    absent: list[str] = []
    history: list[dict[str, Any]] = []
    rejected: list[RejectionOut] = []


class LabelSet(Strict):
    """Body of ``PUT /api/projects/{id}/types/{annotation_type}/labels/{image_id}``.

    ``source`` is ``human`` (default) or ``corrected``: the person changed the class a model suggested.
    ``via`` says how the person picked it on the Label screen (``click`` or ``key``); it is kept in
    ``updated.via`` so a change can be traced.
    """

    class_id: str
    rev: int = Field(ge=0)
    source: Literal["human", "corrected"] = "human"
    via: Literal["click", "key"] | None = None


class BoxIn(Strict):
    """A box of ``PUT .../labels/{image_id}/boxes``: no ``id`` for a new box."""

    id: str | None = Field(default=None, min_length=1, max_length=32)
    class_id: str
    bbox: list[Annotated[float, Field(allow_inf_nan=False)]] = Field(min_length=4, max_length=4)
    source: Literal["human", "corrected", "confirmed", "accepted_batch"] = "human"


class BoxesSet(Strict):
    """Body of ``PUT /api/projects/{id}/types/{annotation_type}/labels/{image_id}/boxes``."""

    rev: int = Field(ge=0)
    boxes: list[BoxIn] = Field(max_length=BOXES_MAX)
    complete: bool = False
    absent: list[str] = Field(default_factory=list, max_length=BOXES_MAX)


class ShapeIn(Strict):
    """A polygon or mask of ``PUT .../labels/{image_id}/shapes``: no ``id`` for a new one.

    A polygon has ``points`` (and ``holes``), relative to the image. A mask has its pixels as ``rle`` (the
    uncompressed run-length of COCO, ``{"size": [height, width], "counts": [...]}``) or ``png`` (a PNG of the
    size of the image in base64); a mask with an ``id`` and neither keeps its stored pixels.
    """

    id: str | None = Field(default=None, min_length=1, max_length=32)
    class_id: str
    kind: Literal["polygon", "mask"]
    points: list[list[Coordinate]] | None = Field(default=None, max_length=POINTS_MAX)
    holes: list[list[list[Coordinate]]] = Field(default_factory=list, max_length=HOLES_MAX)
    rle: dict[str, Any] | None = None
    png: str | None = Field(default=None, max_length=PNG_TEXT_MAX)
    source: Literal["human", "corrected", "confirmed", "accepted_batch"] = "human"


class ShapesSet(Strict):
    """Body of ``PUT /api/projects/{id}/types/{annotation_type}/labels/{image_id}/shapes``."""

    rev: int = Field(ge=0)
    shapes: list[ShapeIn] = Field(max_length=SHAPES_MAX)
    complete: bool = False
    absent: list[str] = Field(default_factory=list, max_length=SHAPES_MAX)


class ShapeConvert(Strict):
    """Body of ``POST .../labels/{image_id}/shapes/{object_id}/convert``."""

    rev: int = Field(ge=0)
    to: Literal["polygon", "mask"]
    tolerance: float = Field(default=MASK_TO_POLYGON_TOLERANCE, ge=0, le=TOLERANCE_MAX)


class RegionsOut(BaseModel):
    """The regions of an image: for each class with a pixel, the share of the image it covers (0 to 1)."""

    image_id: str
    regions: dict[str, float]


class BulkSet(Strict):
    """Body of ``POST /api/projects/{id}/types/{annotation_type}/labels/bulk``."""

    image_ids: list[str] = Field(max_length=BULK_MAX)
    class_id: str


class BulkFailureOut(BaseModel):
    """An image of a bulk label that could not be written."""

    image_id: str
    code: str
    params: dict[str, Any]


class BulkOut(BaseModel):
    """Answer of the bulk label: what was written and what failed."""

    updated: list[str]
    failed: list[BulkFailureOut]


class PromoteOut(BulkOut):
    """Answer of the promotion of references: what moved, what failed and how many boxes became examples."""

    boxes: int


class PromoteSet(Strict):
    """Body of ``POST /api/projects/{id}/types/{annotation_type}/labels/promote``."""

    image_ids: list[str] = Field(max_length=BULK_MAX)


class ReserveSet(Strict):
    """Body of ``POST /api/projects/{id}/types/{annotation_type}/labels/reserve``: the images, or a share."""

    image_ids: list[str] | None = Field(default=None, max_length=BULK_MAX)
    percent: int | None = Field(default=None, ge=SHARE_MIN, le=SHARE_MAX)


class ReferenceOut(BaseModel):
    """The reference labels of a project: the evaluation set, what left it and how a person agrees with it."""

    total: int
    per_class: dict[str, int]
    seen: int
    paired: int
    agree: int


class ReviewOut(BaseModel):
    """The images of a scope to label, to review and labelled (they add up to ``total``), per level.

    Counts are of images; a suggestion is never counted as a label. ``held_back`` is the number of images with
    a suggestion that the reference rule keeps out of the review (always counted, so the screen can offer to
    include them); ``batch_accepted`` the labelled images accepted in a batch (they do not teach); ``check``
    the images to review that a person marked as having no object (a part of ``to_review``).
    ``model`` is the version the suggestions on the images come from (the current one, else the newest), or
    None before the first: a screen that sees it change offers to show the new suggestions.
    """

    total: int
    to_label: int
    to_review: int
    labeled: int
    likely: int
    uncertain: int
    dont_know: int
    held_back: int
    batch_accepted: int = 0
    kept: int = 0
    check: int = 0
    model: int | None = None


class StatusOut(BaseModel):
    """The images of the scope in the states of boxes.

    With ``suggestions.to_review`` the four counts add up to the images of the scope.
    """

    to_label: int
    in_progress: int
    complete: int
    no_object: int
    kept: int = 0


class SummaryOut(BaseModel):
    """Answer of ``GET /api/projects/{id}/types/{annotation_type}/labels/summary``.

    ``suggestions`` is counted in the scope of the request (the project, a task or a job); the other counts
    are of the whole project.
    """

    type: str
    total_images: int
    labeled: int
    unlabeled: int
    per_class: dict[str, int]
    reference: ReferenceOut
    damaged: list[str]
    boxes_per_class: dict[str, int] = {}
    complete: int = 0
    suggestions: ReviewOut | None = None
    status: StatusOut | None = None


def get_labels(request: Request) -> Labels:
    """Give the labels of the open workspace.

    Args:
        request: the request.

    Returns:
        The ``Labels`` kept in the application state.
    """
    labels: Labels = request.app.state.labels
    return labels


LabelsDep = Annotated[Labels, Depends(get_labels)]


def class_label_out(item: ClassLabel) -> ClassLabelOut:
    """Turn the class of an image into its JSON shape.

    Args:
        item: the class label.

    Returns:
        The response model.
    """
    return ClassLabelOut(
        class_id=item.class_id, source=item.source, at=item.at, via=item.via, origin=item.origin
    )


def label_out(record: LabelRecord) -> LabelOut:
    """Turn a label of the domain into its JSON shape.

    Args:
        record: the label.

    Returns:
        The response model; ``suggestions`` is empty while the image is kept to measure (it has a reference no
        person has seen), so this route never gives the guess before "Show suggestion"
        (``GET .../suggestions/{image_id}?include_reference=true``).
    """
    item = record.class_label
    held = record.reference is not None and record.reference.seen_at is None
    return LabelOut(
        image_id=record.image_id,
        type=record.annotation_type,
        rev=record.rev,
        state=record.state,
        class_id=None if item is None else item.class_id,
        source=None if item is None else item.source,
        image_classes=[class_label_out(entry) for entry in record.image_classes],
        objects=list(record.objects),
        suggestions=[] if held else list(record.suggestions),
        updated=record.updated,
        has_reference=record.reference is not None,
        complete=record.complete,
        absent=list(record.absent),
        history=list(record.history),
        rejected=[
            RejectionOut(
                class_id=str(item["class"]),
                model=item.get("model"),
                at=item.get("rejected_at"),
                forgotten_at=item.get("forgotten_at"),
                kind=str(item.get("kind", "class")),
                bbox=[float(value) for value in item["bbox"]] if item.get("kind") in SHAPED_KINDS else None,
            )
            for item in record.rejected_suggestions
            if item.get("kind", "class") in ("class", "box", *SHAPED_KINDS)
            and isinstance(item.get("class"), str)
        ],
    )


def bulk_out(report: BulkReport) -> BulkOut:
    """Turn a bulk report into its JSON shape.

    Args:
        report: the report.

    Returns:
        The response model.
    """
    return BulkOut(
        updated=list(report.updated),
        failed=[BulkFailureOut(image_id=f.image_id, code=f.code, params=f.params) for f in report.failed],
    )


def reference_out(summary: ReferenceSummary) -> ReferenceOut:
    """Turn the counts of the references into their JSON shape.

    Args:
        summary: the counts.

    Returns:
        The response model.
    """
    return ReferenceOut(
        total=summary.total,
        per_class=summary.per_class,
        seen=summary.seen,
        paired=summary.paired,
        agree=summary.agree,
    )


def review_out(counts: ReviewCounts, model: int | None = None) -> ReviewOut:
    """Turn the counts of the review into their JSON shape.

    Args:
        counts: the counts.
        model: the version the suggestions come from, or None.

    Returns:
        The response model.
    """
    return ReviewOut(
        total=counts.total,
        to_label=counts.to_label,
        to_review=counts.to_review,
        labeled=counts.labeled,
        likely=counts.likely,
        uncertain=counts.uncertain,
        dont_know=counts.dont_know,
        held_back=counts.held_back,
        batch_accepted=counts.batch_accepted,
        kept=counts.kept,
        check=counts.check,
        model=model,
    )


def summary_out(
    summary: LabelSummary,
    review: ReviewCounts | None = None,
    status: StatusCounts | None = None,
    model: int | None = None,
) -> SummaryOut:
    """Turn the counts into their JSON shape.

    Args:
        summary: the counts.
        review: the counts of the review in the scope asked, or None.
        status: the counts of the states of boxes in the same scope, or None for a type that is not of boxes.
        model: the version the suggestions come from (``suggestions.model``), or None.

    Returns:
        The response model.
    """
    return SummaryOut(
        type=summary.annotation_type,
        total_images=summary.total_images,
        labeled=summary.labeled,
        unlabeled=summary.unlabeled,
        per_class=summary.per_class,
        reference=reference_out(summary.reference),
        damaged=list(summary.damaged),
        boxes_per_class=summary.boxes_per_class,
        complete=summary.complete,
        suggestions=None if review is None else review_out(review, model),
        status=None if status is None else StatusOut(**asdict(status)),
    )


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
        The counts; ``status`` (types of boxes only) has the images of the scope in To label, In progress,
        Complete and No object; ``damaged`` lists the images whose label file cannot be read; ``suggestions``
        has the three buckets of the scope (to label, to review, labelled), the suggestions per level and
        ``model``, the version the suggestions on the images come from (the current one, else the newest).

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
    model = suggesting_version(labels.projects.path_of(project_id), annotation_type)
    return summary_out(labels.summary(project_id, annotation_type=annotation_type), review, states, model)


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


@router.post(TYPE_PATH + "/labels/promote")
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
    return PromoteOut(**bulk_out(report).model_dump(), boxes=report.boxes)


@router.post(TYPE_PATH + "/labels/reserve")
def type_reserve_labels(
    project_id: str, annotation_type: str, body: ReserveSet, labels: LabelsDep
) -> PromoteOut:
    """Keep labelled images to measure the models: their labels move into references (undone by ``promote``).

    Give ``image_ids`` to keep those images, or ``percent`` to keep that share of each class, drawn at random
    among the labelled images that are not kept yet. An image without a label, or that already has a
    reference, is listed in ``failed`` with ``not_reservable``.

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
        report = labels.reserve_share(project_id, body.percent, annotation_type=annotation_type)
    else:
        report = labels.reserve(project_id, body.image_ids or [], annotation_type=annotation_type)
    return PromoteOut(**bulk_out(report).model_dump(), boxes=report.boxes)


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
    project_id: str, annotation_type: str, image_id: str, body: LabelSet, labels: LabelsDep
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
    return label_out(
        labels.set_class(
            project_id,
            image_id,
            body.class_id,
            body.rev,
            source,
            annotation_type=annotation_type,
            how=body.via,
        )
    )


@router.put(TYPE_PATH + "/labels/{image_id}/boxes", dependencies=[AfterLabelWrite])
def put_type_boxes(
    project_id: str, annotation_type: str, image_id: str, body: BoxesSet, labels: LabelsDep
) -> LabelOut:
    """Save every box of an image in an annotation type of boxes, with ``complete`` and ``absent``.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id (its label must be a set of boxes).
        image_id: the image id.
        body: the boxes after the edit, ``complete``, ``absent`` and the ``rev`` the client saw.
        labels: the label store.

    Returns:
        The label with its new ``rev`` (the same when nothing changed); 409 ``label_conflict`` carries the
        current label of the annotation type when ``rev`` is old; 422 ``box_invalid``, ``box_degenerate``,
        ``box_outside``, ``absent_has_boxes`` or ``type_not_available``.
    """
    boxes = [BoxInput(item.id, item.class_id, item.bbox, item.source) for item in body.boxes]
    return label_out(
        labels.set_boxes(
            project_id,
            image_id,
            boxes,
            body.rev,
            complete=body.complete,
            absent=body.absent,
            annotation_type=annotation_type,
        )
    )


def shape_pixels(item: ShapeIn, index: int, width: int, height: int) -> Mask | None:
    """Read the pixels a client sent for a mask.

    Args:
        item: the shape as sent.
        index: its position in the request.
        width: the width of the image in pixels.
        height: the height of the image in pixels.

    Returns:
        The pixels, or None for a polygon or a mask that keeps its stored file.

    Raises:
        ShapeInvalid: if a polygon carries pixels or a mask carries vertices or both ``rle`` and ``png``.
        MaskInvalid: if the pixels cannot be read or are not of the size of the image.
        MaskTooLarge: if the PNG is too large.
    """
    if item.kind == POLYGON:
        if item.rle is not None or item.png is not None or item.points is None:
            raise ShapeInvalid(index)
        return None
    if item.points is not None or item.holes or (item.rle is not None and item.png is not None):
        raise ShapeInvalid(index)
    if item.rle is not None:
        return rle_decode(item.rle, width, height, index)
    if item.png is None:
        return None
    try:
        data = base64.b64decode(item.png, validate=True)
    except (binascii.Error, ValueError) as error:
        raise MaskInvalid(index) from error
    return decode_png(data, width, height, index)


@router.put(TYPE_PATH + "/labels/{image_id}/shapes", dependencies=[AfterLabelWrite])
def put_type_shapes(
    project_id: str, annotation_type: str, image_id: str, body: ShapesSet, labels: LabelsDep
) -> LabelOut:
    """Save every polygon and mask of an image in a segmentation type, with ``complete`` and ``absent``.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id (its label must be a set of polygons and masks).
        image_id: the image id.
        body: the shapes after the edit (paint order), ``complete``, ``absent`` and the ``rev`` seen.
        labels: the label store.

    Returns:
        The label with its new ``rev`` (the same when nothing changed); 409 ``label_conflict`` carries the
        current label of the annotation type when ``rev`` is old; 422 ``shape_invalid``, ``shape_degenerate``,
        ``mask_invalid``, ``absent_has_shapes`` or ``type_not_available``; 413 ``mask_too_large``.

    Raises:
        ImageNotFound: if the project does not list the image.
    """
    record = labels.images.load(project_id).get(image_id)
    if record is None:
        labels.get(project_id, image_id, annotation_type=annotation_type)  # names the project or type first
        raise ImageNotFound(image_id)
    shapes = [
        ShapeInput(
            item.id,
            item.class_id,
            item.kind,
            points=item.points,
            holes=item.holes,
            mask=shape_pixels(item, index, record.width, record.height),
            source=item.source,
        )
        for index, item in enumerate(body.shapes)
    ]
    return label_out(
        labels.set_shapes(
            project_id,
            image_id,
            shapes,
            body.rev,
            annotation_type=annotation_type,
            complete=body.complete,
            absent=body.absent,
        )
    )


@router.post(TYPE_PATH + "/labels/{image_id}/shapes/{object_id}/convert", dependencies=[AfterLabelWrite])
def convert_type_shape(
    project_id: str,
    annotation_type: str,
    image_id: str,
    object_id: str,
    body: ShapeConvert,
    labels: LabelsDep,
) -> LabelOut:
    """Turn a polygon into a mask or a mask into polygons (one per part, with the tolerance in pixels).

    Args:
        project_id: the project id.
        annotation_type: the annotation type id (its label must be a set of polygons and masks).
        image_id: the image id.
        object_id: the id of the polygon or mask.
        body: the kind to turn it into, the tolerance and the ``rev`` the client saw.
        labels: the label store.

    Returns:
        The label with its new ``rev``; 409 ``label_conflict`` when ``rev`` is old; 422 ``invalid_request``
        when the image has no such object.
    """
    return label_out(
        labels.convert_shape(
            project_id,
            image_id,
            object_id,
            body.rev,
            body.to,
            annotation_type=annotation_type,
            tolerance=body.tolerance,
        )
    )


@router.get(TYPE_PATH + "/labels/{image_id}/masks/{object_id}.png")
def get_type_mask(
    project_id: str, annotation_type: str, image_id: str, object_id: str, labels: LabelsDep
) -> FileResponse:
    """Send the 1-bit PNG of a mask of the label of an image (a reference mask is never sent).

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        image_id: the image id.
        object_id: the id of the mask.
        labels: the label store.

    Returns:
        The PNG, the size of the image; 422 ``invalid_request`` when the label has no such mask.
    """
    path = labels.mask_file(project_id, image_id, object_id, annotation_type=annotation_type)
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-cache"})


@router.get(TYPE_PATH + "/labels/{image_id}/regions")
def get_type_regions(project_id: str, annotation_type: str, image_id: str, labels: LabelsDep) -> RegionsOut:
    """Read the regions of an image: the union of the polygons and masks of each class (a later one wins).

    Args:
        project_id: the project id.
        annotation_type: the annotation type id (its label must be a set of polygons and masks).
        image_id: the image id.
        labels: the label store.

    Returns:
        The share of the image each class covers.
    """
    return RegionsOut(
        image_id=image_id, regions=labels.regions(project_id, image_id, annotation_type=annotation_type)
    )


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
