"""What learning again on its own is doing, for the screens and for the routes that write a label (#444).

``auto_out`` is the ``auto`` block of ``GET .../models``. ``after_label_write`` is the dependency of the
routes that write a label of a person: once the write succeeded, it lets ``AutoLearn`` look at the type;
it never fails the request and never touches a label.
"""

from collections.abc import Iterator

from fastapi import Depends, Request
from pydantic import BaseModel

from continuous_learning.core.errors import AppError
from continuous_learning.labeling.labels import BOX_TYPES, IMAGE_CLASS_TYPES
from continuous_learning.ml.auto_learn import AutoLearn, AutoState


class AutoOut(BaseModel):
    """What the setting is doing, in ``state`` of ``GET .../models`` (no extra polling).

    ``state`` is ``off``, ``counting``, ``below_min``, ``no_version``, ``queued``, ``running``, ``pinned``,
    ``not_embedded``, ``no_weights`` or ``error``; ``count`` the new examples since the version ``since``;
    ``support`` the examples now; ``missing`` the images without an embedding, ``current`` the pinned version,
    ``next`` the number a running learning will make and ``reason`` the code of the last failure.
    """

    enabled: bool
    every: int
    state: str
    count: int
    since: int | None = None
    support: int = 0
    missing: int = 0
    current: int | None = None
    next: int | None = None
    reason: str | None = None


def auto_learn_of(request: Request) -> AutoLearn:
    """Build the checker of the app with its current collaborators.

    Args:
        request: the request.

    Returns:
        The checker; its memory is the one of the server.
    """
    state = request.app.state
    return AutoLearn(
        state.auto_memory,
        state.scheduler,
        state.images,
        state.labels,
        state.components,
        state.devices,
        families=state.families,
    )


def auto_out(request: Request, project_id: str, annotation_type: str) -> AutoOut | None:
    """Give the state of the setting of a type.

    Args:
        request: the request.
        project_id: the project.
        annotation_type: the annotation type.

    Returns:
        The state, or None for a type that cannot learn on its own (neither classes of images nor boxes).
    """
    if annotation_type not in BOX_TYPES and annotation_type not in IMAGE_CLASS_TYPES:
        return None
    found: AutoState = auto_learn_of(request).state(project_id, annotation_type)
    return AutoOut(**vars(found))


def after_label_write(request: Request, project_id: str, annotation_type: str) -> Iterator[None]:
    """Let the type look at itself after a label of a person was written (a dependency with ``yield``).

    Nothing runs when the route failed. A failure of the check never fails the write.

    Args:
        request: the request.
        project_id: the project.
        annotation_type: the annotation type.

    Yields:
        Nothing: the route runs here.
    """
    yield
    if annotation_type not in BOX_TYPES and annotation_type not in IMAGE_CLASS_TYPES:
        return
    try:
        auto_learn_of(request).check(project_id, annotation_type)
    except (AppError, OSError, ValueError):
        return


AfterLabelWrite = Depends(after_label_write)
