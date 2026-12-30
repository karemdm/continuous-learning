"""The page of an image list: where it starts and how many images it holds, or the page around one image."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Query

from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.web.api.deps import OffsetQuery
from continuous_learning.web.api.images.images_schemas import PAGE_DEFAULT, PAGE_MAX

EVERYTHING = 10**9
"""A limit above any list, to find the place of an image among every match."""

ID_MAX = 64
"""The longest image id the list accepts in ``around``."""

ListRead = Callable[[int, int], tuple[int, list[tuple[ImageRecord, LabelEntry | None]]]]
"""Read a list of images from an offset, at most a limit: the total and the page."""


@dataclass(frozen=True)
class PageQuery:
    """The paging parameters of a list of images."""

    offset: int
    limit: int
    around: str | None


def page_query(
    offset: OffsetQuery = 0,
    limit: Annotated[int, Query(ge=1, le=PAGE_MAX)] = PAGE_DEFAULT,
    around: Annotated[str | None, Query(min_length=1, max_length=ID_MAX)] = None,
) -> PageQuery:
    """Read the paging parameters of a list of images.

    Args:
        offset: how many images to skip; with ``around``, how many images the page shows before that one.
        limit: the most images to return (up to 500).
        around: an image id: the page holds this image, ``offset`` images after the start of the page (fewer
            near the start of the list), so a screen opens a far image without reading the pages before it.
            When the image does not match the filter, the page is the first one. The answer's ``offset`` says
            where the page starts.

    Returns:
        The parameters.
    """
    return PageQuery(offset, limit, around)


PageQueryDep = Annotated[PageQuery, Depends(page_query)]


def start_of(read: ListRead, paging: PageQuery) -> int:
    """Give where the page starts: the offset asked, or the place of the image of ``around`` minus the offset.

    Args:
        read: reads the list with its filters from an offset, at most a limit.
        paging: the paging parameters.

    Returns:
        The position of the first image of the page among the matches.
    """
    if paging.around is None:
        return paging.offset
    _, everything = read(0, EVERYTHING)
    at = next((place for place, (record, _) in enumerate(everything) if record.id == paging.around), None)
    return 0 if at is None else max(0, at - paging.offset)
