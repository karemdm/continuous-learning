"""The measure of a version split by group: tag, import batch or object size."""

from typing import Annotated, Literal

from fastapi import APIRouter, Query

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.data.groups import load_groups
from continuous_learning.ml.measure.by_group_compare import compare_groups
from continuous_learning.ml.measure.by_group_read import group_metrics
from continuous_learning.projects.project_models import require_type
from continuous_learning.web.api.deps import ImagesDep, LabelsDep, TagsDep, VersionNumber
from continuous_learning.web.api.models.model_group_schemas import CompareGroupsOut, GroupsOut
from continuous_learning.web.api.projects.projects_api import TYPE_PATH

router = APIRouter(prefix="/api")


@router.get(TYPE_PATH + "/models/compare/groups", response_model_exclude_unset=True)
def model_compare_groups(
    project_id: str,
    annotation_type: str,
    images: ImagesDep,
    labels: LabelsDep,
    tags: TagsDep,
    a: Annotated[int, Query(ge=1)],
    b: Annotated[int, Query(ge=1)],
    by: Annotated[Literal["tag", "batch", "size"], Query()],
) -> CompareGroupsOut:
    """Compare two versions by group on the images kept to measure both answered (no model runs).

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        images: the image store.
        labels: the label store.
        tags: the tags of the images.
        a: the version compared against.
        b: the version judged.
        by: ``tag``, ``batch`` (the folder of the import) or ``size`` (of the objects, boxes and masks only).

    Returns:
        ``ml/measure/by_group_compare.compare_groups``: per group ``n``, ``images``, ``status`` and, when both
        versions have a number, ``a`` and ``b`` (the metric with its interval), ``difference`` (the paired
        difference B - A) and ``change`` (``better``, ``worse`` or ``no_clear_difference``, from
        ``difference``); 404 ``model_not_found``; 409 ``groups_not_available``; 422 ``invalid_request`` when
        ``b`` is ``a``.
    """
    if a == b:
        raise InvalidRequest("b")
    require_type(images.projects.get(project_id), annotation_type)
    found = load_groups(images.projects.path_of(project_id))
    return CompareGroupsOut.model_validate(
        compare_groups(
            labels,
            images.load(project_id),
            tags.of_images(project_id),
            project_id,
            annotation_type,
            (a, b),
            by,
            {} if found is None else found.by_image,
        )
    )


@router.get(TYPE_PATH + "/models/{number}/groups", response_model_exclude_unset=True)
def model_groups(
    project_id: str,
    annotation_type: str,
    number: VersionNumber,
    images: ImagesDep,
    labels: LabelsDep,
    tags: TagsDep,
    by: Annotated[Literal["tag", "batch", "size"], Query()],
) -> GroupsOut:
    """Split the measure of a version by group, from what it kept (no model runs, nothing is written).

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.
        images: the image store.
        labels: the label store.
        tags: the tags of the images.
        by: ``tag``, ``batch`` (the folder of the import) or ``size`` (of the objects, boxes and masks only).

    Returns:
        ``ml/measure/by_group_read.group_metrics``: per group ``n``, ``images``, ``status``, the metric with
        its interval when measured and ``much_worse`` (then ``rest`` and the ids of its images with an error,
        ``errors`` and ``error_ids``), with ``measured`` (the images the version was measured on) and, by
        size, the cut-offs; 404 ``model_not_found``; 409 ``groups_not_available`` (``reason``:
        ``answers_not_kept``, ``output`` for regions, ``size`` for a type without objects).
    """
    require_type(images.projects.get(project_id), annotation_type)
    found = load_groups(images.projects.path_of(project_id))
    return GroupsOut.model_validate(
        group_metrics(
            labels,
            images.load(project_id),
            tags.of_images(project_id),
            project_id,
            annotation_type,
            number,
            by,
            {} if found is None else found.by_image,
        )
    )
