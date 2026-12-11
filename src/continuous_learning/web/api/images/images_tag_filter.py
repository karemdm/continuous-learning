"""The tag filter of an image list, and the tags each listed image carries (``data/media/tags.py``).

The query parameters are ``tag`` (repeat it for several tags, up to ``TAGS_MAX``) and ``tag_mode`` (``any``:
the images with at least one of them, the default; ``all``: the images with every one). The filter composes
(AND) with every other filter of the list and keeps its order.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Annotated, Literal

from fastapi import Depends, Query, Request

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.data.media.images import Images
from continuous_learning.data.media.tags import Tags
from continuous_learning.web.api.images.images_schemas import ImageOut

TAGS_MAX = 20
TAG_TEXT_MAX = 200


@dataclass(frozen=True)
class TagFilter:
    """The tags a list asks for, and the store that answers.

    Attributes:
        store: the tag store.
        images: the image store (the import order of a list without other limits).
        names: the tags asked for (none: no filter).
        every: True when an image must have all of them.
    """

    store: Tags
    images: Images
    names: tuple[str, ...]
    every: bool

    def narrow(self, project_id: str, only: tuple[str, ...] | None) -> tuple[str, ...] | None:
        """Keep, of the images a list is limited to, those with the tags.

        Args:
            project_id: the project id.
            only: the images the list is limited to, in order (None for every image, in import order).

        Returns:
            The images to list in order, or ``only`` itself when no tag is asked for.
        """
        if not self.names:
            return only
        tagged = self.store.matching(project_id, self.names, self.every)
        return tuple(
            image for image in (self.images.load(project_id) if only is None else only) if image in tagged
        )

    def fill(self, project_id: str, items: Iterable[ImageOut]) -> None:
        """Give each listed image its tags.

        Args:
            project_id: the project id.
            items: the items of the page.
        """
        by_image = self.store.of_images(project_id)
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
