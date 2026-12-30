"""Routes of the geometry checks: list the issues per image, ignore an object's issues or take it back.

The checks read the geometry of the labels and nothing else; they never change a label and never block saving.
"Ignore this" is remembered per object (``data/media/geometry_ignores.py``). The thresholds are the ones
saved in the project Settings (``labeling/checks/settings.py``) unless a query gives its own. Neither route
writes a label, so both are allowed while a job uses the project. See ``labeling/checks``.
"""

from dataclasses import asdict, replace
from typing import Annotated, Any

from fastapi import APIRouter, Query
from pydantic import BaseModel

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.data.media.geometry_shown import ShownIssue, shown_issues
from continuous_learning.labeling.checks.issues import Limits
from continuous_learning.web.api.deps import (
    CheckSettingsDep,
    GeometryIgnoresDep,
    LabelsDep,
    OffsetQuery,
    TasksDep,
)
from continuous_learning.web.api.projects.projects_api import TYPE_PATH, Strict

router = APIRouter(prefix="/api")

PIXELS_MAX = 100_000_000  # the most pixels a tiny island may have; larger is no island
ISLAND_COUNT_MAX = 100_000  # the highest number of tiny islands a project may set as the flag of a mask
PAGE_MAX = 500  # the most images of one page of issues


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
    island_pixels: int
    island_count: int


class GeometryIssuesOut(BaseModel):
    """A page of the images of a type with geometry issues, the thresholds used and the counts of all."""

    limits: LimitsOut
    images: list[ImageIssuesOut]
    image_count: int
    issue_count: int
    offset: int
    limit: int


class IgnoreIn(Strict):
    """Body of ``POST .../geometry-issues/ignore`` and ``.../unignore``: the object."""

    image_id: str
    object_id: str


class ChangedOut(BaseModel):
    """Whether the ignore of the object changed."""

    changed: bool


def chosen_limits(saved: Limits, asked: dict[str, float | int | None]) -> Limits:
    """Give the thresholds of a request: each one asked for, else the one saved in Settings.

    Args:
        saved: the thresholds of the project.
        asked: the thresholds of the query, None for the ones not given.

    Returns:
        The thresholds to use.
    """
    chosen: dict[str, Any] = {name: value for name, value in asked.items() if value is not None}
    return replace(saved, **chosen)


def issues_out(item: ShownIssue) -> IssueOut:
    """Write one finding for the answer.

    Args:
        item: the finding as a screen shows it.

    Returns:
        The finding.
    """
    issue = item.issue
    return IssueOut(
        object_id=issue.object_id, kind=issue.kind, values=dict(issue.values), ignored=item.ignored
    )


@router.get(TYPE_PATH + "/geometry-issues")
def list_geometry_issues(
    project_id: str,
    annotation_type: str,
    labels: LabelsDep,
    ignores: GeometryIgnoresDep,
    settings: CheckSettingsDep,
    tasks: TasksDep,
    min_area: Annotated[float | None, Query(ge=0, le=1)] = None,
    duplicate_iou: Annotated[float | None, Query(ge=0, le=1)] = None,
    island_pixels: Annotated[int | None, Query(ge=1, le=PIXELS_MAX)] = None,
    island_count: Annotated[int | None, Query(ge=1, le=ISLAND_COUNT_MAX)] = None,
    include_ignored: bool = False,
    task: Annotated[int | None, Query(ge=1)] = None,
    job: Annotated[int | None, Query(ge=1)] = None,
    offset: OffsetQuery = 0,
    limit: Annotated[int, Query(ge=0, le=PAGE_MAX)] = 100,
) -> GeometryIssuesOut:
    """List the geometry issues of the labelled images of an annotation type.

    Args:
        project_id: the project id.
        annotation_type: the annotation type.
        labels: the label store.
        ignores: the ignored issues.
        settings: the thresholds saved in the project Settings (the ones a query leaves out).
        tasks: the task store (``task`` and ``job`` take their images).
        min_area: the share of the image (0 to 1) under which a box, polygon or mask is tiny.
        duplicate_iou: the IoU above which two boxes of one class are duplicates.
        island_pixels: a part of a mask with fewer pixels is a tiny island.
        island_count: how many tiny islands flag a mask.
        include_ignored: True to list the ignored issues too (each carries ``ignored``).
        task: only the images of this task (404 ``task_not_found``).
        job: only the images of this job of the task, from 1 (404 ``task_job_not_found``); it needs ``task``.
        offset: how many images with issues to skip.
        limit: the most images in the page (0 for the counts alone).

    Returns:
        A page of the images with issues, in import order, with the thresholds used and the counts of every
        image with issues (``image_count``, ``issue_count``); 404
        ``project_not_found`` or ``type_not_found``; 422 for a threshold out of range.

    Raises:
        InvalidRequest: if ``job`` is given without ``task``.
    """
    if job is not None and task is None:
        raise InvalidRequest("job")
    asked = {
        "min_area": min_area,
        "duplicate_iou": duplicate_iou,
        "island_pixels": island_pixels,
        "island_count": island_count,
    }
    limits = chosen_limits(settings.limits(project_id), asked)
    only = None if task is None else set(tasks.image_ids(project_id, task, job))
    found = shown_issues(labels, ignores, (project_id, annotation_type), limits, include_ignored, only)
    page = list(found.items())[offset : offset + limit]
    shown = [ImageIssuesOut(image_id=key, issues=[issues_out(item) for item in items]) for key, items in page]
    return GeometryIssuesOut(
        limits=LimitsOut(**asdict(limits)),
        images=shown,
        image_count=len(found),
        issue_count=sum(len(items) for items in found.values()),
        offset=offset,
        limit=limit,
    )


@router.get(TYPE_PATH + "/geometry-issues/{image_id}")
def image_geometry_issues(
    project_id: str,
    annotation_type: str,
    image_id: str,
    labels: LabelsDep,
    ignores: GeometryIgnoresDep,
    settings: CheckSettingsDep,
) -> ImageIssuesOut:
    """List the geometry issues of one image (the strip of the Label screen), the ignored ones marked.

    Args:
        project_id: the project id.
        annotation_type: the annotation type.
        image_id: the image id.
        labels: the label store.
        ignores: the ignored issues.
        settings: the thresholds saved in the project Settings.

    Returns:
        The issues of the image with the thresholds of the project, in the order of the label; 404
        ``project_not_found``, ``type_not_found`` or ``image_not_found``.
    """
    labels.get(project_id, image_id, annotation_type=annotation_type)
    limits = settings.limits(project_id)
    found = shown_issues(labels, ignores, (project_id, annotation_type), limits, True, {image_id})
    return ImageIssuesOut(image_id=image_id, issues=[issues_out(item) for item in found.get(image_id, [])])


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
