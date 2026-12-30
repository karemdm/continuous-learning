"""The coverage of the Likely level of a version, and the level a person chose on it for the next round.

The coverage says how many answers are Likely and how many of them are right at each level.
"""

from typing import Annotated, Any

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from continuous_learning.data.groups import load_groups
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.anomaly.learn_state import normal_class
from continuous_learning.ml.anomaly.parts import measured_parts
from continuous_learning.ml.core.finetune_data import open_entries
from continuous_learning.ml.measure.coverage_read import version_coverage
from continuous_learning.ml.measure.likely_choice import choice_row, clear_choice, make_choice, write_choice
from continuous_learning.ml.measure.likely_target import crossfit_likely
from continuous_learning.ml.versions.measured_set import as_measured
from continuous_learning.ml.versions.models import version_card
from continuous_learning.projects.project_models import ANOMALY, require_type
from continuous_learning.web.api.deps import ImagesDep, LabelsDep, VersionNumber
from continuous_learning.web.api.projects.projects_api import TYPE_PATH, Strict

router = APIRouter(prefix="/api")


class LikelyIn(Strict):
    """The Likely level chosen on the coverage curve."""

    level: float = Field(description="a level of the curve with enough answers")
    target: float | None = Field(default=None, gt=0, le=1, description="the share of right answers asked for")


class CoverageOut(BaseModel):
    """Answer of ``GET .../models/{n}/coverage``: the coverage curve of the Likely level of a version.

    ``curve``, ``current``, ``resamples`` and ``seed`` come only with a measured curve, ``target`` only when
    a target was asked for.
    """

    model: int
    type: str
    source: str
    status: str
    n: int
    min_answers: int
    floor: int
    similar_to_example: int
    curve: list[dict[str, Any]] | None = None
    current: dict[str, Any] | None = None
    resamples: int | None = None
    seed: int | None = None
    target: dict[str, Any] | None = None


class LikelyChoiceOut(BaseModel):
    """Answer of ``PUT .../models/{n}/likely-level``: the version and the level kept for it."""

    model: int
    likely_choice: dict[str, Any]


class LikelyClearedOut(BaseModel):
    """Answer of ``DELETE .../models/{n}/likely-level``: the version and whether a level was forgotten."""

    model: int
    cleared: bool


def coverage_of(
    images: Images, labels: Labels, project_id: str, annotation_type: str, number: int, target: float | None
) -> dict[str, Any]:
    """Draw the coverage of a version from what it kept.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project.
        annotation_type: ``classification`` or ``anomaly``.
        number: the version.
        target: the share of right answers wanted, or None.

    Returns:
        ``coverage_read.version_coverage``, the target counted apart too.
    """
    project = images.projects.get(project_id)
    require_type(project, annotation_type)
    project_dir = images.projects.path_of(project_id)
    found = load_groups(project_dir)
    entries, near = as_measured(
        project_dir,
        number,
        open_entries(labels, project_id, annotation_type),
        {} if found is None else found.by_image,
    )
    parts: dict[str, str] = {}
    normal = ""
    if annotation_type == ANOMALY:
        normal = normal_class(project, annotation_type)
        parts = measured_parts(project_dir, annotation_type, [number], entries, images.load(project_id), near)
    return version_coverage(
        project_dir, annotation_type, number, entries, near, parts, normal, target, apart=crossfit_likely
    )


@router.get(TYPE_PATH + "/models/{number}/coverage", response_model_exclude_unset=True)
def model_coverage(
    project_id: str,
    annotation_type: str,
    number: VersionNumber,
    images: ImagesDep,
    labels: LabelsDep,
    target: Annotated[float | None, Query(gt=0, le=1)] = None,
) -> CoverageOut:
    """Draw the coverage of the Likely level of a version from what it kept (no model runs, nothing written).

    Args:
        project_id: the project.
        annotation_type: ``classification`` or ``anomaly``.
        number: the version.
        images: the image store.
        labels: the label store.
        target: the share of right answers wanted, in (0, 1] (0.95: "I want 95% right"), or none.

    Returns:
        ``ml/measure/coverage_read.version_coverage``: ``status`` (``measured``, ``not_enough_data`` without a
        curve, or ``none``), the ``curve`` (per candidate level: ``level``, ``n``, ``coverage``, the
        ``accuracy`` with its interval when ``enough``), the ``current`` level and, with ``target``, the
        lowest level that surely reaches it (``reachable`` false when none does, or when its Likely answers
        counted apart, ``target.apart``, are fewer than a version needs: ``reason`` ``unreachable_apart``);
        404 ``model_not_found``;
        409 ``coverage_not_available``.
    """
    found = coverage_of(images, labels, project_id, annotation_type, number, target)
    return CoverageOut.model_validate(found)


@router.put(TYPE_PATH + "/models/{number}/likely-level")
def choose_likely_level(
    project_id: str,
    annotation_type: str,
    number: VersionNumber,
    body: LikelyIn,
    images: ImagesDep,
    labels: LabelsDep,
) -> LikelyChoiceOut:
    """Keep a level of the coverage curve as the Likely level of the version for the next round.

    It creates nothing by itself: no job, no version, no suggestion, and no version becomes current.

    Args:
        project_id: the project.
        annotation_type: ``classification`` or ``anomaly``.
        number: the version.
        body: the level and the target it answered.
        images: the image store.
        labels: the label store.

    Returns:
        ``{model, likely_choice}`` (``likely_choice.make_choice``); 404 ``model_not_found``; 409
        ``coverage_not_available`` (``reason`` ``not_enough_data``); 422 ``likely_level_not_on_curve`` when
        it is not a level of the curve with enough answers (with the lowest and highest of them).
    """
    found = coverage_of(images, labels, project_id, annotation_type, number, body.target)
    choice = make_choice(found, choice_row(found, body.level, number), body.target)
    write_choice(images.projects.path_of(project_id), number, choice)
    return LikelyChoiceOut(model=number, likely_choice=choice)


@router.delete(TYPE_PATH + "/models/{number}/likely-level")
def forget_likely_level(
    project_id: str, annotation_type: str, number: VersionNumber, images: ImagesDep
) -> LikelyClearedOut:
    """Forget the chosen Likely level: the version goes back to its own level.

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
    return LikelyClearedOut(model=number, cleared=clear_choice(project_dir, number))
