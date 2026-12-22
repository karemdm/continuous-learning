"""The order a person chose for a list of images: what it is sorted by and in which direction."""

from typing import Annotated

from fastapi import Depends

from continuous_learning.projects.image_order import ImageOrder, OrderKey


def image_order(order_by: OrderKey | None = None, descending: bool = False) -> ImageOrder | None:
    """Read the order of a list of images.

    Args:
        order_by: ``added`` (date added), ``name`` (file name, numbers compared as numbers), ``pixels``
            (width x height) or ``bytes`` (file size); images with the same value keep the import order (by
            date added, in the direction chosen). It replaces the import, task and ids orders, but a review
            order asked with ``sort`` (``review``, ``useful``, ``different``) wins; not given, the list
            keeps its default order.
        descending: True for the latest, the largest or Z first; ignored without ``order_by``.

    Returns:
        The order, or None for the default order.
    """
    return None if order_by is None else ImageOrder(order_by, descending)


ImageOrderDep = Annotated[ImageOrder | None, Depends(image_order)]
