"""Forgetting the choice kept with a version: the Likely level and the anomaly goal answer the same way."""

from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel

from continuous_learning.data.media.images import Images
from continuous_learning.ml.versions.models import version_card
from continuous_learning.projects.project_models import require_type


class ClearedOut(BaseModel):
    """Answer of the ``DELETE`` of a choice kept with a version: the version and whether one was forgotten."""

    model: int
    cleared: bool


def forget_kept_choice(
    images: Images,
    project_id: str,
    annotation_type: str,
    number: int,
    clear: Callable[[Path, int], bool],
) -> ClearedOut:
    """Check the version, then forget the choice kept with it.

    Args:
        images: the image store.
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.
        clear: the function that forgets the choice of a version (project folder, number) and tells whether
            there was one.

    Returns:
        ``{model, cleared}``.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        ModelNotFound: if the version does not exist.
    """
    require_type(images.projects.get(project_id), annotation_type)
    project_dir = images.projects.path_of(project_id)
    version_card(project_dir, annotation_type, number)
    return ClearedOut(model=number, cleared=clear(project_dir, number))
