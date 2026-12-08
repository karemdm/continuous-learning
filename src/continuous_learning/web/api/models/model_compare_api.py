"""Comparing two versions of a project, or a version with the reference."""

from functools import partial
from typing import Annotated, Any

from fastapi import APIRouter, Query, Response, status

from continuous_learning.core.errors import AppError
from continuous_learning.core.scheduler import DONE, FAILED, LIGHT, Scheduler
from continuous_learning.labeling.classes.constants import BOX_TYPES, SHAPE_TYPES
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.anomaly.anomaly_learn import normal_class
from continuous_learning.ml.anomaly.anomaly_parts import part_groups, parts_were_used
from continuous_learning.ml.anomaly.compare_anomaly import compare_anomaly
from continuous_learning.ml.detection.finetune import (
    open_entries,
)
from continuous_learning.ml.groups import load_groups
from continuous_learning.ml.measure.compare import compare_versions
from continuous_learning.ml.measure.compare_boxes_cache import (
    BUDGET_SECONDS,
    COMPARE_JOB,
    box_sides,
    compare_key,
    read_cached,
    run_compare,
)
from continuous_learning.ml.measure.compare_segment import compare_segment
from continuous_learning.projects.project_models import ANOMALY, require_type
from continuous_learning.web.api.images.images_api import ImagesDep
from continuous_learning.web.api.labels.labels_api import LabelsDep
from continuous_learning.web.api.projects.projects_api import TYPE_PATH
from continuous_learning.web.api.system.jobs_api import SchedulerDep, job_out

router = APIRouter(prefix="/api")


@router.get(TYPE_PATH + "/models/compare")
def compare(
    project_id: str,
    annotation_type: str,
    images: ImagesDep,
    labels: LabelsDep,
    scheduler: SchedulerDep,
    response: Response,
    a: Annotated[int, Query(ge=1)],
    b: Annotated[int, Query(ge=1)],
) -> dict[str, Any]:
    """Compare two versions on the reference images both answered: is B better than A?

    Classification, the anomaly type and segmentation are answered at once. Boxes are answered from the cache
    of the pair when it is still valid, else by the light job ``ml_compare`` when it ends within
    ``BUDGET_SECONDS``; otherwise the answer is 202 with the job, and the client asks again once it is done.
    Nothing but that cache is written.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        images: the image store.
        labels: the label store.
        scheduler: the job queue.
        response: the response (its status becomes 202 while the job runs).
        a: the version compared against.
        b: the version judged.

    Returns:
        Both versions, ``primary`` (``macro_f1`` for classification, ``map50`` for boxes, ``auroc`` for the
        anomaly type, ``ml/anomaly/compare_anomaly.py``, ``mask_map50`` or ``miou`` for segmentation,
        ``ml/measure/compare_segment.py``), the difference of
        the primary metric (B - A) with its paired group-bootstrap interval, the ``verdict`` (``better``,
        ``no_clear_difference``, ``worse`` or ``not_enough_data``), ``n`` and ``groups``
        (``ml/measure/compare.py``, ``ml/measure/compare_boxes.py``); 202 ``{job}`` while a comparison of
        boxes runs; 404 ``model_not_found``; 409 ``models_not_comparable``.
    """
    require_type(images.projects.get(project_id), annotation_type)
    project_dir = images.projects.path_of(project_id)
    found = load_groups(project_dir)
    groups = {} if found is None else found.by_image
    if annotation_type in BOX_TYPES:
        answer = compare_boxes_answer(labels, scheduler, project_id, annotation_type, a, b, groups)
        if "job" in answer:
            response.status_code = status.HTTP_202_ACCEPTED
        return answer
    entries = open_entries(labels, project_id, annotation_type)
    if annotation_type in SHAPE_TYPES:
        return compare_segment(
            labels,
            images.load(project_id),
            project_id,
            annotation_type,
            a,
            b,
            entries,
            groups,
            found is not None,
        )
    if annotation_type == ANOMALY:
        normal = normal_class(images.projects.get(project_id), annotation_type)
        ids = [image_id for image_id, entry in entries.items() if entry is not None and entry.in_evaluation]
        folders = {image_id: record.group for image_id, record in images.load(project_id).items()}
        by_part = parts_were_used(project_dir, annotation_type, [a, b])
        parts = part_groups(ids, folders, groups, by_part)
        return compare_anomaly(project_dir, annotation_type, a, b, entries, parts, normal)
    return compare_versions(project_dir, annotation_type, a, b, entries, groups)


def compare_boxes_answer(
    labels: Labels,
    scheduler: Scheduler,
    project_id: str,
    annotation_type: str,
    a: int,
    b: int,
    groups: dict[str, str],
) -> dict[str, Any]:
    """Answer a comparison of boxes from the cache, from a short job, or with the job still running.

    Args:
        labels: the label store.
        scheduler: the job queue.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        a: the version compared against.
        b: the version judged.
        groups: image id to near-duplicate group.

    Returns:
        The comparison, or ``{job}`` while it runs (or after it was cancelled).

    Raises:
        AppError: the error the job ended with (``models_not_comparable`` and others).
    """
    project_dir = labels.projects.path_of(project_id)
    box_sides(project_dir, annotation_type, a, b)
    key = compare_key(
        project_dir, annotation_type, a, b, labels.evaluation_stamps(project_id, annotation_type)
    )
    cached = read_cached(project_dir, a, b, key)
    if cached is not None:
        return cached
    params: dict[str, Any] = {"type": annotation_type, "a": a, "b": b, "key": key}
    job = scheduler.find_active(COMPARE_JOB, project_id, params)
    if job is None:
        run = partial(run_compare, labels, project_id, annotation_type, a, b, key, groups)
        job = scheduler.submit(COMPARE_JOB, run, project_id, params, lane=LIGHT)
    job = scheduler.wait(job.id, BUDGET_SECONDS)
    if job.state == FAILED:
        raise AppError(job.error_code or "unknown", job.error_params)
    if job.state == DONE and job.result is not None and "cancelled" not in job.result:
        return job.result
    return {"job": job_out(job).model_dump()}
