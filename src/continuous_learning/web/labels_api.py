"""Routes of the labels of an annotation type: read, set and clear the class of an image, bulk label, count.

The routes are ``/api/projects/{id}/types/{annotation_type}/labels...``; the routes without the annotation
type (``/api/projects/{id}/labels...``) are deprecated aliases of the ``classification`` annotation type, kept
while the interface moves to the annotation type routes.

Every write of one image says the ``rev`` the client saw; another revision answers 409 ``label_conflict`` with
the current label in ``params.current``, so the interface can show it. A bulk label has no ``rev``: the person
chose the class for the whole selection. Labels stay editable while an import runs; only a project that is
being deleted refuses them.
"""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, Field

from continuous_learning.labels import BulkReport, ClassLabel, LabelRecord, Labels, LabelSummary
from continuous_learning.projects import CLASSIFICATION
from continuous_learning.web.projects_api import TYPE_PATH, Strict

router = APIRouter(prefix="/api")

BULK_MAX = 10_000


class ClassLabelOut(BaseModel):
    """The class of a whole image, with its provenance."""

    class_id: str
    source: str
    at: str
    via: str | None


class LabelOut(BaseModel):
    """The label of one image in an annotation type; ``rev`` (of that type) goes with the next write."""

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


class LabelSet(Strict):
    """Body of ``PUT /api/projects/{id}/types/{annotation_type}/labels/{image_id}``."""

    class_id: str
    rev: int = Field(ge=0)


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


class SummaryOut(BaseModel):
    """Answer of ``GET /api/projects/{id}/types/{annotation_type}/labels/summary``."""

    type: str
    total_images: int
    labeled: int
    unlabeled: int
    per_class: dict[str, int]
    damaged: list[str]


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
    return ClassLabelOut(class_id=item.class_id, source=item.source, at=item.at, via=item.via)


def label_out(record: LabelRecord) -> LabelOut:
    """Turn a label of the domain into its JSON shape.

    Args:
        record: the label.

    Returns:
        The response model.
    """
    item = record.class_label
    return LabelOut(
        image_id=record.image_id,
        type=record.annotation_type,
        rev=record.rev,
        state=record.state,
        class_id=None if item is None else item.class_id,
        source=None if item is None else item.source,
        image_classes=[class_label_out(entry) for entry in record.image_classes],
        objects=list(record.objects),
        suggestions=list(record.suggestions),
        updated=record.updated,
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


def summary_out(summary: LabelSummary) -> SummaryOut:
    """Turn the counts into their JSON shape.

    Args:
        summary: the counts.

    Returns:
        The response model.
    """
    return SummaryOut(
        type=summary.annotation_type,
        total_images=summary.total_images,
        labeled=summary.labeled,
        unlabeled=summary.unlabeled,
        per_class=summary.per_class,
        damaged=list(summary.damaged),
    )


@router.get(TYPE_PATH + "/labels/summary")
def type_labels_summary(project_id: str, annotation_type: str, labels: LabelsDep) -> SummaryOut:
    """Count the images of a project in an annotation type: total, labelled, unlabelled and per class.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        labels: the label store.

    Returns:
        The counts; ``damaged`` lists the images whose label file cannot be read.
    """
    return summary_out(labels.summary(project_id, annotation_type=annotation_type))


@router.post(TYPE_PATH + "/labels/bulk")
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


@router.put(TYPE_PATH + "/labels/{image_id}")
def put_type_label(
    project_id: str, annotation_type: str, image_id: str, body: LabelSet, labels: LabelsDep
) -> LabelOut:
    """Set the class of an image in an annotation type as a person.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        image_id: the image id.
        body: the class and the ``rev`` the client saw.
        labels: the label store.

    Returns:
        The label with its new ``rev``; 409 ``label_conflict`` carries the current label when ``rev`` is old.
    """
    return label_out(
        labels.set_class(project_id, image_id, body.class_id, body.rev, annotation_type=annotation_type)
    )


@router.delete(TYPE_PATH + "/labels/{image_id}")
def delete_type_label(
    project_id: str, annotation_type: str, image_id: str, labels: LabelsDep, rev: Annotated[int, Query(ge=0)]
) -> LabelOut:
    """Remove the class of an image in an annotation type.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        image_id: the image id.
        labels: the label store.
        rev: the revision the client saw.

    Returns:
        The label, now unlabelled, with its new ``rev``; 409 ``label_conflict`` when ``rev`` is old.
    """
    return label_out(labels.clear(project_id, image_id, rev, annotation_type=annotation_type))


@router.get("/projects/{project_id}/labels/summary", deprecated=True)
def labels_summary(project_id: str, labels: LabelsDep) -> SummaryOut:
    """Count the images of the classification type (deprecated alias of the type route).

    Args:
        project_id: the project id.
        labels: the label store.

    Returns:
        The counts.
    """
    return type_labels_summary(project_id, CLASSIFICATION, labels)


@router.post("/projects/{project_id}/labels/bulk", deprecated=True)
def bulk_labels(project_id: str, body: BulkSet, labels: LabelsDep) -> BulkOut:
    """Label a selection in the classification type (deprecated alias).

    Args:
        project_id: the project id.
        body: the image ids and the class.
        labels: the label store.

    Returns:
        The ids that were labelled and the ones that failed.
    """
    return type_bulk_labels(project_id, CLASSIFICATION, body, labels)


@router.get("/projects/{project_id}/labels/{image_id}", deprecated=True)
def get_label(project_id: str, image_id: str, labels: LabelsDep) -> LabelOut:
    """Read the label of an image in the classification type (deprecated alias).

    Args:
        project_id: the project id.
        image_id: the image id.
        labels: the label store.

    Returns:
        The label.
    """
    return get_type_label(project_id, CLASSIFICATION, image_id, labels)


@router.put("/projects/{project_id}/labels/{image_id}", deprecated=True)
def put_label(project_id: str, image_id: str, body: LabelSet, labels: LabelsDep) -> LabelOut:
    """Set the class of an image in the classification type (deprecated alias).

    Args:
        project_id: the project id.
        image_id: the image id.
        body: the class and the ``rev`` the client saw.
        labels: the label store.

    Returns:
        The label with its new ``rev``.
    """
    return put_type_label(project_id, CLASSIFICATION, image_id, body, labels)


@router.delete("/projects/{project_id}/labels/{image_id}", deprecated=True)
def delete_label(
    project_id: str, image_id: str, labels: LabelsDep, rev: Annotated[int, Query(ge=0)]
) -> LabelOut:
    """Remove the class of an image in the classification type (deprecated alias).

    Args:
        project_id: the project id.
        image_id: the image id.
        labels: the label store.
        rev: the revision the client saw.

    Returns:
        The label, now unlabelled, with its new ``rev``.
    """
    return delete_type_label(project_id, CLASSIFICATION, image_id, labels, rev)
