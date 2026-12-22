"""The tag filter of an image list read from a request, and the tags each listed image carries.

The query parameters are ``tag`` (repeat it for several tags, up to ``TAGS_MAX``) and ``tag_mode`` (``any``:
the images with at least one of them, the default; ``all``: the images with every one). The filter composes
(AND) with every other filter of the list and keeps its order (``data/media/image_filters.py``).
"""

from collections.abc import Iterable
from typing import Annotated, Literal

from fastapi import Depends, Query, Request

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.data.media.image_filters import TagFilter
from continuous_learning.web.api.images.images_schemas import ImageOut

TAGS_MAX = 20
TAG_TEXT_MAX = 200


def fill_tags(tags: TagFilter, project_id: str, items: Iterable[ImageOut]) -> None:
    """Give each listed image its tags.

    Args:
        tags: the tag filter of the list (its store answers).
        project_id: the project id.
        items: the items of the page.
    """
    by_image = tags.store.of_images(project_id)
    for item in items:
        item.tags = by_image.get(item.id, [])


def tag_filter(
    request: Request,
    tag: Annotated[list[str] | None, Query()] = None,
    tag_mode: Literal["any", "all"] = "any",
) -> TagFilter:
    """Read the tag filter of a request.

    Args:
        request: the request (the application keeps the tag and image stores).
        tag: the tags; repeat it for several.
        tag_mode: ``any`` or ``all``.

    Returns:
        The filter.

    Raises:
        InvalidRequest: with more than ``TAGS_MAX`` tags or a tag longer than ``TAG_TEXT_MAX`` characters.
    """
    names = tuple(tag or ())
    if len(names) > TAGS_MAX or any(len(name) > TAG_TEXT_MAX for name in names):
        raise InvalidRequest("tag")
    state = request.app.state
    return TagFilter(state.tags, state.images, names, tag_mode == "all")


TagFilterDep = Annotated[TagFilter, Depends(tag_filter)]
