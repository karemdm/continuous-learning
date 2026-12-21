"""The threshold of an anomaly version chosen by what it should catch, and the goal kept for the next version.

The preview reads the image scores the version kept on its images kept to measure (``threshold_choice.py``).
"""

from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from continuous_learning.core.errors_ml import CoverageNotAvailable
from continuous_learning.data.groups import load_groups
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.anomaly.anomaly import FLOOR_PER_SIDE
from continuous_learning.ml.anomaly.learn_state import normal_class
from continuous_learning.ml.anomaly.threshold_choice import (
    at,
    clear_choice,
    enough,
    make_choice,
    preview,
    version_sides,
    write_choice,
)
from continuous_learning.ml.core.finetune_data import open_entries
from continuous_learning.ml.versions.models import version_card
from continuous_learning.projects.project_models import ANOMALY, require_type
from continuous_learning.web.api.deps import ImagesDep, LabelsDep, VersionNumber
from continuous_learning.web.api.projects.projects_api import TYPE_PATH

router = APIRouter(prefix="/api")

Goal = Literal["defects", "false_alarms"]


class ThresholdIn(BaseModel):
    """The goal a threshold is chosen by."""

    goal: Goal = Field(
        description="defects: catch at least the target; false_alarms: flag at most the target"
    )
    target: float = Field(ge=0, le=1, description="the share of the defect images or of the Normal images")


def threshold_of(
    images: Images,
    labels: Labels,
    ids: tuple[str, str, int],
    goal: str | None,
    target: float | None,
) -> dict[str, Any]:
    """Read what the threshold of a version catches and, with a goal, preview it.

    Args:
        images: the image store.
        labels: the label store.
        ids: the project, the annotation type and the version.
        goal: ``defects`` or ``false_alarms``, or None.
        target: the share of the goal, or None.

    Returns:
        ``{model, status, n, normal, abnormal, floor, similar_to_example}``; when ``measured``, ``current``
        (the threshold of the version with ``at``) and, with a goal, ``preview``
        (``threshold_choice.preview``).

    Raises:
        CoverageNotAvailable: ``type`` for a type other than anomaly, ``answers_not_kept`` without scores.
    """
    project_id, annotation_type, number = ids
    project = images.projects.get(project_id)
    require_type(project, annotation_type)
    project_dir = images.projects.path_of(project_id)
    card = version_card(project_dir, annotation_type, number)
    if annotation_type != ANOMALY:
        raise CoverageNotAvailable(number, "type")
    found = load_groups(project_dir)
    entries = open_entries(labels, project_id, annotation_type)
    normal = normal_class(project, annotation_type)
    sides, left_out = version_sides(
        project_dir, number, entries, {} if found is None else found.by_image, normal
    )
    abnormal = int(sides[1].sum())
    answer: dict[str, Any] = {
        "model": number,
        "status": "measured" if enough(sides) else "not_enough_data",
        "n": int(sides[1].size),
        "normal": int(sides[1].size) - abnormal,
        "abnormal": abnormal,
        "floor": FLOOR_PER_SIDE,
        "similar_to_example": left_out,
    }
    if answer["status"] != "measured":
        return answer
    levels = card.get("levels")
    own = levels.get("threshold") if isinstance(levels, dict) else None
    answer["current"] = None if own is None else {"threshold": own, **at(sides, float(own))}
    if goal is not None and target is not None:
        answer["preview"] = preview(sides, goal, target)
    return answer


@router.get(TYPE_PATH + "/models/{number}/threshold")
def model_threshold(
    project_id: str,
    annotation_type: str,
    number: VersionNumber,
    images: ImagesDep,
    labels: LabelsDep,
    goal: Goal | None = None,
    target: Annotated[float | None, Query(ge=0, le=1)] = None,
) -> dict[str, Any]:
    """Say what the threshold of an anomaly version catches and preview a goal (nothing runs or is written).

    Args:
        project_id: the project.
        annotation_type: ``anomaly``.
        number: the version.
        images: the image store.
        labels: the label store.
        goal: ``defects`` (catch at least ``target`` of the defect images) or ``false_alarms`` (flag at most
            ``target`` of the Normal images), or none.
        target: the share, from 0 to 1, or none.

    Returns:
        ``threshold_of``; 404 ``model_not_found``; 409 ``coverage_not_available``.
    """
    return threshold_of(images, labels, (project_id, annotation_type, number), goal, target)


@router.put(TYPE_PATH + "/models/{number}/threshold")
def choose_threshold_goal(
    project_id: str,
    annotation_type: str,
    number: VersionNumber,
    body: ThresholdIn,
    images: ImagesDep,
    labels: LabelsDep,
) -> dict[str, Any]:
    """Keep a goal with the version: the next anomaly version turns it into its own threshold.

    It creates nothing by itself: no job, no version, no suggestion, and no version becomes current.

    Args:
        project_id: the project.
        annotation_type: ``anomaly``.
        number: the version.
        body: the goal and its target.
        images: the image store.
        labels: the label store.

    Returns:
        ``{model, threshold_choice}`` (``threshold_choice.make_choice``); 404 ``model_not_found``; 409
        ``coverage_not_available`` (``reason`` ``not_enough_data`` below the floor of the measure).
    """
    found = threshold_of(images, labels, (project_id, annotation_type, number), body.goal, body.target)
    if found["status"] != "measured" or found["preview"]["threshold"] is None:
        raise CoverageNotAvailable(number, "not_enough_data")
    choice = make_choice(found["preview"], found["n"])
    write_choice(images.projects.path_of(project_id), number, choice)
    return {"model": number, "threshold_choice": choice}


@router.delete(TYPE_PATH + "/models/{number}/threshold")
def forget_threshold_goal(
    project_id: str, annotation_type: str, number: VersionNumber, images: ImagesDep
) -> dict[str, Any]:
    """Forget the goal kept with a version.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.
        images: the image store.

    Returns:
        ``{model, cleared}``; 404 ``model_not_found``.
    """
    require_type(images.projects.get(project_id), annotation_type)
    project_dir = images.projects.path_of(project_id)
    version_card(project_dir, annotation_type, number)
    return {"model": number, "cleared": clear_choice(project_dir, number)}
