"""Comparing two versions of a project, or a version with the reference."""

from typing import Annotated, Any

from fastapi import APIRouter, Query, Response, status
from pydantic import BaseModel, ConfigDict

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.job import Job
from continuous_learning.data.groups import GROUPS_FILE, measure_groups
from continuous_learning.labeling.classes.constants import BOX_TYPES, SHAPE_TYPES
from continuous_learning.ml.anomaly.compare_anomaly import compare_anomaly
from continuous_learning.ml.anomaly.learn_state import normal_class
from continuous_learning.ml.anomaly.parts import measured_parts
from continuous_learning.ml.core.finetune_data import open_entries
from continuous_learning.ml.measure.compare import compare_versions
from continuous_learning.ml.measure.compare_boxes_cache import compare_boxes_answer
from continuous_learning.ml.measure.compare_multi import compare_multi, is_multi_pair
from continuous_learning.ml.measure.compare_segment import compare_segment
from continuous_learning.projects.project_models import ANOMALY, require_type
from continuous_learning.web.api.deps import ImagesDep, LabelsDep, SchedulerDep
from continuous_learning.web.api.job_schemas import JobOut, job_out
from continuous_learning.web.api.schemas import TYPE_PATH

router = APIRouter(prefix="/api")


class CompareOut(BaseModel):
    """Answer of ``GET .../models/compare``: two versions compared on the reference images both answered.

    ``n`` counts the images, or for boxes ``{images, instances}``. The keys besides these depend on the type
    (``ml/measure/compare.py`` and the modules next to it).
    """

    model_config = ConfigDict(extra="allow")

    a: dict[str, Any]
    b: dict[str, Any]
    primary: str
    n: int | dict[str, int]
    verdict: str


class CompareJobOut(BaseModel):
    """Answer of ``GET .../models/compare`` (202) while the comparison of boxes runs."""

    job: JobOut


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
) -> CompareOut | CompareJobOut:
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
        anomaly type, ``ml/anomaly/compare_anomaly.py``; ``multi_label`` true with plain scores for two
        multi-label versions, ``ml/measure/compare_multi.py``; ``mask_map50`` or ``miou`` for segmentation,
        ``ml/measure/compare_segment.py``), the difference of
        the primary metric (B - A) with its paired group-bootstrap interval, the ``verdict`` (``better``,
        ``no_clear_difference``, ``worse`` or ``not_enough_data``), ``n`` and ``groups``
        (``ml/measure/compare.py``, ``ml/measure/compare_boxes.py``); 202 ``{job}`` while a comparison of
        boxes runs; 404 ``model_not_found``; 409 ``models_not_comparable`` (``different_labels`` when only one
        of them is multi-label); 422 ``invalid_request`` when ``b`` is ``a``.
    """
    if a == b:
        raise InvalidRequest("b")
    require_type(images.projects.get(project_id), annotation_type)
    project_dir = images.projects.path_of(project_id)
    groups = measure_groups(project_dir)
    if annotation_type in BOX_TYPES:
        answer = compare_boxes_answer(labels, scheduler, project_id, annotation_type, a, b, groups)
        if isinstance(answer, Job):
            response.status_code = status.HTTP_202_ACCEPTED
            return CompareJobOut(job=job_out(answer))
        return CompareOut.model_validate(answer)
    entries = open_entries(labels, project_id, annotation_type)
    if annotation_type in SHAPE_TYPES:
        known = images.load(project_id)
        answer = compare_segment(
            labels,
            known,
            project_id,
            annotation_type,
            a,
            b,
            entries,
            groups,
            (project_dir / GROUPS_FILE).exists(),
        )
        return CompareOut.model_validate(answer)
    if annotation_type == ANOMALY:
        normal = normal_class(images.projects.get(project_id), annotation_type)
        parts = measured_parts(project_dir, annotation_type, [a, b], entries, images.load(project_id), groups)
        return CompareOut.model_validate(
            compare_anomaly(project_dir, annotation_type, a, b, entries, parts, normal, groups)
        )
    if is_multi_pair(project_dir, annotation_type, a, b):
        return CompareOut.model_validate(compare_multi(project_dir, annotation_type, a, b, entries, groups))
    return CompareOut.model_validate(compare_versions(project_dir, annotation_type, a, b, entries, groups))
