"""Routes of the thresholds of the geometry checks in the project Settings: read with the defaults, save.

The thresholds only say what the checks show (the Label strip, the Data chip, the import reports); saving them
never changes a label, so it is allowed while a job uses the project. See ``labeling/checks/settings.py``.
"""

from dataclasses import asdict
from typing import Annotated

from fastapi import APIRouter, Body
from pydantic import BaseModel, Field

from continuous_learning.labeling.checks.issues import Limits
from continuous_learning.web.api.deps import CheckSettingsDep, ProjectsDep
from continuous_learning.web.api.labels.geometry_issues_api import ISLAND_COUNT_MAX, PIXELS_MAX, LimitsOut
from continuous_learning.web.api.projects.projects_api import Strict

router = APIRouter(prefix="/api")

SETTINGS_PATH = "/projects/{project_id}/geometry-checks"


class LimitsIn(Strict):
    """Body of ``PUT .../geometry-checks``: every threshold, in range."""

    min_area: Annotated[float, Field(ge=0, le=1)]
    duplicate_iou: Annotated[float, Field(ge=0, le=1)]
    island_pixels: Annotated[int, Field(ge=1, le=PIXELS_MAX)]
    island_count: Annotated[int, Field(ge=1, le=ISLAND_COUNT_MAX)]


class CheckSettingsOut(BaseModel):
    """The thresholds of a project and the defaults written next to them."""

    limits: LimitsOut
    defaults: LimitsOut


def settings_out(limits: Limits) -> CheckSettingsOut:
    """Write the thresholds and the defaults.

    Args:
        limits: the thresholds of the project.

    Returns:
        The answer.
    """
    return CheckSettingsOut(limits=LimitsOut(**asdict(limits)), defaults=LimitsOut(**asdict(Limits())))


@router.get(SETTINGS_PATH)
def get_check_settings(
    project_id: str, projects: ProjectsDep, settings: CheckSettingsDep
) -> CheckSettingsOut:
    """Read the thresholds of the geometry checks of a project.

    Args:
        project_id: the project id.
        projects: the project store (it says the project exists).
        settings: the thresholds of the projects.

    Returns:
        The thresholds and the defaults; 404 ``project_not_found``.
    """
    projects.get(project_id)
    return settings_out(settings.limits(project_id))


@router.put(SETTINGS_PATH)
def put_check_settings(
    project_id: str, body: Annotated[LimitsIn, Body()], projects: ProjectsDep, settings: CheckSettingsDep
) -> CheckSettingsOut:
    """Save the thresholds of the geometry checks of a project (the defaults remove the saved ones).

    Args:
        project_id: the project id.
        body: the thresholds.
        projects: the project store (it says the project exists).
        settings: the thresholds of the projects.

    Returns:
        The thresholds kept and the defaults; 404 ``project_not_found``; 422 for a threshold out of range.
    """
    projects.get(project_id)
    return settings_out(settings.save(project_id, Limits(**body.model_dump())))
