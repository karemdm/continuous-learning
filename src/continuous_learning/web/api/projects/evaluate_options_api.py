"""Routes of the options of Evaluate, kept per project and type (#1328).

The routes are ``GET`` and ``PUT /api/projects/{id}/types/{annotation_type}/evaluate-options``. Saving an
option never touches a label or a stored measure: a version is measured with it the next time it is measured,
and the comparison and the by-group views read it as they are asked.
"""

from fastapi import APIRouter
from pydantic import BaseModel, StrictBool

from continuous_learning.projects.evaluate_options import read_leave_out_difficult, write_leave_out_difficult
from continuous_learning.web.api.deps import CheckedTypeDep, ImagesDep
from continuous_learning.web.api.projects.projects_api import TYPE_PATH, Strict

router = APIRouter(prefix="/api")


class EvaluateOptionsIn(Strict):
    """Body of ``PUT .../evaluate-options``: ``leave_out_difficult``, a strict true or false."""

    leave_out_difficult: StrictBool


class EvaluateOptionsOut(BaseModel):
    """The options of Evaluate: ``leave_out_difficult``, whether difficult reference objects are left out."""

    leave_out_difficult: bool


@router.get(TYPE_PATH + "/evaluate-options")
def get_evaluate_options(
    project_id: str, annotation_type: CheckedTypeDep, images: ImagesDep
) -> EvaluateOptionsOut:
    """Give the options of Evaluate for a type.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        images: the image store.

    Returns:
        The options: all off while nobody changed them. 404 ``project_not_found`` or ``type_not_found``.
    """
    return EvaluateOptionsOut(
        leave_out_difficult=read_leave_out_difficult(images.projects.path_of(project_id), annotation_type)
    )


@router.put(TYPE_PATH + "/evaluate-options")
def put_evaluate_options(
    project_id: str, annotation_type: CheckedTypeDep, body: EvaluateOptionsIn, images: ImagesDep
) -> EvaluateOptionsOut:
    """Save the options of Evaluate for a type.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        body: ``leave_out_difficult`` (true or false, else 422 ``invalid_request``).
        images: the image store.

    Returns:
        The saved options. 404 ``project_not_found`` or ``type_not_found``.
    """
    with images.projects.lock(project_id):
        write_leave_out_difficult(
            images.projects.path_of(project_id), annotation_type, body.leave_out_difficult
        )
    return EvaluateOptionsOut(leave_out_difficult=body.leave_out_difficult)
