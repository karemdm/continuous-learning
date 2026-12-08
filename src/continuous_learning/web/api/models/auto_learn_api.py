"""Routes of the setting that makes a type learn again on its own (#444).

The routes are ``GET`` and ``PUT /api/projects/{id}/types/{annotation_type}/auto-learn``. Saving the setting
never touches a label. When the new setting is on and the examples since the newest version already reach its
number, the learning is queued right away (the same check that runs after a label), so it does not wait for
one more label.
"""

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field, StrictBool, StrictInt

from continuous_learning.core.errors import AppError
from continuous_learning.labeling.classes.constants import OBJECT_TYPES
from continuous_learning.labeling.classes.filters import ensure_image_class_type
from continuous_learning.ml.learning.auto_learn import (
    DEFAULT_EVERY,
    MAX_EVERY,
    MIN_EVERY,
    AutoLearnSetting,
    read_auto_learn,
    write_auto_learn,
)
from continuous_learning.projects.project_models import require_type
from continuous_learning.web.api.images.images_api import ImagesDep
from continuous_learning.web.api.models.auto_learn_state import auto_learn_of
from continuous_learning.web.api.projects.projects_api import TYPE_PATH, Strict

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


def ensure_learning_type(annotation_type: str) -> None:
    """Check that an annotation type can learn again on its own: images, boxes, polygons or masks.

    Args:
        annotation_type: the annotation type id.

    Raises:
        TypeNotAvailable: if the label of the annotation type is none of them.
    """
    if annotation_type not in OBJECT_TYPES:
        ensure_image_class_type(annotation_type)


@router.get(TYPE_PATH + "/auto-learn")
def get_auto_learn(project_id: str, annotation_type: str, images: ImagesDep) -> AutoLearnOut:
    """Give the setting that makes a type learn again on its own.

    Args:
        project_id: the project.
        annotation_type: the annotation type (its label must be the class of the whole image or boxes).
        images: the image store.

    Returns:
        The setting: off with every 20 examples while nobody changed it.
        404 ``project_not_found`` or ``type_not_found``; 422 ``type_not_available``.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_learning_type(annotation_type)
    setting = read_auto_learn(images.projects.path_of(project_id), annotation_type)
    return AutoLearnOut(enabled=setting.enabled, every=setting.every)


@router.put(TYPE_PATH + "/auto-learn")
def put_auto_learn(
    request: Request, project_id: str, annotation_type: str, body: AutoLearnIn, images: ImagesDep
) -> AutoLearnOut:
    """Save the setting that makes a type learn again on its own.

    When it is on and the new examples already reach ``every``, the learning is queued now, so the count
    never sits at "5 of 5" waiting for another label. A failure of that check never fails the save.

    Args:
        request: the request.
        project_id: the project.
        annotation_type: the annotation type (its label must be the class of the whole image or boxes).
        body: ``enabled`` and ``every`` (5 to 1000, else 422 ``invalid_request``).
        images: the image store.

    Returns:
        The saved setting.
        404 ``project_not_found`` or ``type_not_found``; 422 ``type_not_available``.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_learning_type(annotation_type)
    with images.projects.lock(project_id):
        write_auto_learn(
            images.projects.path_of(project_id), annotation_type, AutoLearnSetting(body.enabled, body.every)
        )
    if body.enabled:
        try:
            auto_learn_of(request).check(project_id, annotation_type)
        except (AppError, OSError, ValueError):
            pass
    return AutoLearnOut(enabled=body.enabled, every=body.every)
