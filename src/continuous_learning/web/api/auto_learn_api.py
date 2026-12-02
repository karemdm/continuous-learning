"""Routes of the setting that makes a type learn again on its own (#444).

The routes are ``GET`` and ``PUT /api/projects/{id}/types/{annotation_type}/auto-learn``. Saving the setting
never starts a job and never touches a label.
"""

from fastapi import APIRouter
from pydantic import BaseModel, Field, StrictBool, StrictInt

from continuous_learning.labeling.labels import ensure_image_class_type
from continuous_learning.ml.auto_learn import (
    DEFAULT_EVERY,
    MAX_EVERY,
    MIN_EVERY,
    AutoLearnSetting,
    read_auto_learn,
    write_auto_learn,
)
from continuous_learning.projects.projects import require_type
from continuous_learning.web.api.images_api import ImagesDep
from continuous_learning.web.api.projects_api import TYPE_PATH, Strict

router = APIRouter(prefix="/api")


class AutoLearnIn(Strict):
    """Body of ``PUT .../auto-learn``: learn again on its own, after ``every`` new examples (5 to 1000).

    Both fields are strict: a string such as ``"yes"`` or ``"20"`` is refused, not turned into a value.
    """

    enabled: StrictBool
    every: StrictInt = Field(default=DEFAULT_EVERY, ge=MIN_EVERY, le=MAX_EVERY)


class AutoLearnOut(BaseModel):
    """The setting of a type: ``enabled`` (off by default) and ``every``, the new examples that start it."""

    enabled: bool
    every: int


@router.get(TYPE_PATH + "/auto-learn")
def get_auto_learn(project_id: str, annotation_type: str, images: ImagesDep) -> AutoLearnOut:
    """Give the setting that makes a type learn again on its own.

    Args:
        project_id: the project.
        annotation_type: the annotation type (its label must be the class of the whole image).
        images: the image store.

    Returns:
        The setting: off with every 20 examples while nobody changed it.
        404 ``project_not_found`` or ``type_not_found``; 422 ``type_not_available``.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_image_class_type(annotation_type)
    setting = read_auto_learn(images.projects.path_of(project_id), annotation_type)
    return AutoLearnOut(enabled=setting.enabled, every=setting.every)


@router.put(TYPE_PATH + "/auto-learn")
def put_auto_learn(
    project_id: str, annotation_type: str, body: AutoLearnIn, images: ImagesDep
) -> AutoLearnOut:
    """Save the setting that makes a type learn again on its own; it never starts a job by itself here.

    Args:
        project_id: the project.
        annotation_type: the annotation type (its label must be the class of the whole image).
        body: ``enabled`` and ``every`` (5 to 1000, else 422 ``invalid_request``).
        images: the image store.

    Returns:
        The saved setting.
        404 ``project_not_found`` or ``type_not_found``; 422 ``type_not_available``.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_image_class_type(annotation_type)
    with images.projects.lock(project_id):
        write_auto_learn(
            images.projects.path_of(project_id), annotation_type, AutoLearnSetting(body.enabled, body.every)
        )
    return AutoLearnOut(enabled=body.enabled, every=body.every)
