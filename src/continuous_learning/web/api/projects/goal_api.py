"""Routes of the labeling goal of a type: how many labeled images each class should have (#1327).

The routes are ``GET`` and ``PUT /api/projects/{id}/types/{annotation_type}/goal``. A goal is a plan:
saving it never touches a label and nothing waits for it.
"""

from fastapi import APIRouter
from pydantic import BaseModel, Field, StrictInt

from continuous_learning.projects.goals import MAX_PER_CLASS, MIN_PER_CLASS, read_goal, write_goal
from continuous_learning.web.api.deps import CheckedTypeDep, ImagesDep
from continuous_learning.web.api.projects.projects_api import TYPE_PATH, Strict

router = APIRouter(prefix="/api")


class GoalIn(Strict):
    """Body of ``PUT .../goal``: the labeled images wanted per class (1 to 10000), a strict whole number."""

    per_class: StrictInt = Field(ge=MIN_PER_CLASS, le=MAX_PER_CLASS)


class GoalOut(BaseModel):
    """The goal of a type: ``per_class``, the labeled images wanted for each class."""

    per_class: int


@router.get(TYPE_PATH + "/goal")
def get_goal(project_id: str, annotation_type: CheckedTypeDep, images: ImagesDep) -> GoalOut:
    """Give the labeling goal of a type.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        images: the image store.

    Returns:
        The goal: 10 per class while nobody changed it. 404 ``project_not_found`` or ``type_not_found``.
    """
    return GoalOut(per_class=read_goal(images.projects.path_of(project_id), annotation_type))


@router.put(TYPE_PATH + "/goal")
def put_goal(project_id: str, annotation_type: CheckedTypeDep, body: GoalIn, images: ImagesDep) -> GoalOut:
    """Save the labeling goal of a type.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        body: ``per_class`` (1 to 10000, else 422 ``invalid_request``).
        images: the image store.

    Returns:
        The saved goal. 404 ``project_not_found`` or ``type_not_found``.
    """
    with images.projects.lock(project_id):
        write_goal(images.projects.path_of(project_id), annotation_type, body.per_class)
    return GoalOut(per_class=body.per_class)
