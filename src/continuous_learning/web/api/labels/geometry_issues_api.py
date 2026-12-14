"""Routes of the geometry checks: list the issues per image, ignore an object's issues or take it back.

The checks read the geometry of the labels and nothing else; they never change a label and never block saving.
"Ignore this" is remembered per object (``data/media/geometry_ignores.py``). Neither route writes a label, so
both are allowed while a job uses the project. See ``labeling/checks``.
"""

from typing import Annotated

from fastapi import APIRouter, Query
from pydantic import BaseModel, ConfigDict

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.labeling.checks.issues import (
    DUPLICATE_IOU,
    EDGE_MARGIN_PX,
    ISLAND_COUNT,
    ISLAND_PIXELS,
    MIN_AREA_SHARE,
    Limits,
)
from continuous_learning.labeling.checks.scan import project_issues
from continuous_learning.web.api.deps import GeometryIgnoresDep, LabelsDep
from continuous_learning.web.api.projects.projects_api import TYPE_PATH

router = APIRouter(prefix="/api")

PIXELS_MAX = 100_000_000  # the most pixels a tiny island may have; larger is no island


class IssueOut(BaseModel):
    """One finding about one object."""

    object_id: str
    kind: str
    values: dict[str, float | int | str]
    ignored: bool


class ImageIssuesOut(BaseModel):
    """The findings about the objects of one image."""

    image_id: str
    issues: list[IssueOut]


class LimitsOut(BaseModel):
    """The thresholds the answer used."""

    min_area: float
    duplicate_iou: float
    edge_margin_px: float
    island_pixels: int
    island_count: int


class GeometryIssuesOut(BaseModel):
    """The images of a type with geometry issues, the thresholds used and the counts."""

    limits: LimitsOut
    images: list[ImageIssuesOut]
    image_count: int
    issue_count: int


class IgnoreIn(BaseModel):
    """Body of ``POST .../geometry-issues/ignore`` and ``.../unignore``: the object."""

    model_config = ConfigDict(extra="forbid")

    image_id: str
    object_id: str


class ChangedOut(BaseModel):
    """Whether the ignore of the object changed."""

    changed: bool


@router.get(TYPE_PATH + "/geometry-issues")
def list_geometry_issues(
    project_id: str,
    annotation_type: str,
    labels: LabelsDep,
    ignores: GeometryIgnoresDep,
    min_area: Annotated[float, Query(ge=0, le=1)] = MIN_AREA_SHARE,
    duplicate_iou: Annotated[float, Query(ge=0, le=1)] = DUPLICATE_IOU,
    edge_margin_px: Annotated[float, Query(ge=0, le=1000)] = EDGE_MARGIN_PX,
    island_pixels: Annotated[int, Query(ge=1, le=PIXELS_MAX)] = ISLAND_PIXELS,
    island_count: Annotated[int, Query(ge=1, le=100_000)] = ISLAND_COUNT,
    include_ignored: bool = False,
) -> GeometryIssuesOut:
    """List the geometry issues of the labelled images of an annotation type.

    Args:
        project_id: the project id.
        annotation_type: the annotation type.
        labels: the label store.
        ignores: the ignored issues.
        min_area: the share of the image (0 to 1) under which a box, polygon or mask is tiny.
        duplicate_iou: the IoU above which two boxes of one class are duplicates.
        edge_margin_px: how many pixels from an edge a box still touches it.
        island_pixels: a part of a mask with fewer pixels is a tiny island.
        island_count: how many tiny islands flag a mask.
        include_ignored: True to list the ignored issues too (each carries ``ignored``).

    Returns:
        The images with issues, in import order, with the thresholds used and the counts; 404
        ``project_not_found`` or ``type_not_found``; 422 for a threshold out of range.
    """
    limits = Limits(min_area, duplicate_iou, edge_margin_px, island_pixels, island_count)
    skipped = ignores.ignored(project_id, annotation_type)
    images: list[ImageIssuesOut] = []
    for image_id, issues in project_issues(labels, project_id, annotation_type, limits).items():
        quiet = skipped.get(image_id, frozenset())
        shown = [
            IssueOut(
                object_id=item.object_id,
                kind=item.kind,
                values=dict(item.values),
                ignored=item.object_id in quiet,
            )
            for item in issues
            if include_ignored or item.object_id not in quiet
        ]
        if shown:
            images.append(ImageIssuesOut(image_id=image_id, issues=shown))
    return GeometryIssuesOut(
        limits=LimitsOut(
            min_area=min_area,
            duplicate_iou=duplicate_iou,
            edge_margin_px=edge_margin_px,
            island_pixels=island_pixels,
            island_count=island_count,
        ),
        images=images,
        image_count=len(images),
        issue_count=sum(len(item.issues) for item in images),
    )


@router.post(TYPE_PATH + "/geometry-issues/ignore")
def ignore_geometry_issues(
    project_id: str, annotation_type: str, body: IgnoreIn, labels: LabelsDep, ignores: GeometryIgnoresDep
) -> ChangedOut:
    """Ignore the geometry issues of an object; the label does not change.

    Args:
        project_id: the project id.
        annotation_type: the annotation type.
        body: the image and the object.
        labels: the label store (it says the project, the type and the image exist).
        ignores: the ignored issues.

    Returns:
        Whether the object was not ignored before; 404 ``project_not_found``, ``type_not_found`` or
        ``image_not_found``; 422 ``invalid_request`` when the label has no object with that id.
    """
    current = labels.get(project_id, body.image_id, annotation_type=annotation_type)
    if not any(item.get("id") == body.object_id for item in current.objects):
        raise InvalidRequest("object_id")
    return ChangedOut(changed=ignores.ignore(project_id, annotation_type, body.image_id, body.object_id))


@router.post(TYPE_PATH + "/geometry-issues/unignore")
def unignore_geometry_issues(
    project_id: str, annotation_type: str, body: IgnoreIn, labels: LabelsDep, ignores: GeometryIgnoresDep
) -> ChangedOut:
    """Take the ignore off an object, so its issues show again.

    Args:
        project_id: the project id.
        annotation_type: the annotation type.
        body: the image and the object.
        labels: the label store (it says the project, the type and the image exist).
        ignores: the ignored issues.

    Returns:
        Whether the object was ignored; 404 ``project_not_found``, ``type_not_found`` or ``image_not_found``.
    """
    labels.get(project_id, body.image_id, annotation_type=annotation_type)
    return ChangedOut(changed=ignores.unignore(project_id, annotation_type, body.image_id, body.object_id))
