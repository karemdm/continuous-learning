"""The orders a list of images can be sorted by: date added, file name, image size and file size."""

import re
import threading
from collections import OrderedDict
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache, partial
from typing import Literal

from continuous_learning.projects.image_records import ImageRecord

OrderKey = Literal["added", "name", "pixels", "bytes"]
"""What a list is sorted by: the import time, the file name, width x height or the size of the file."""

ORDER_KEYS: tuple[OrderKey, ...] = ("added", "name", "pixels", "bytes")

_DIGITS = re.compile(r"\d+")
_NUMBER_WIDTH = 12


@dataclass(frozen=True)
class ImageOrder:
    """The order a person chose for a list of images.

    Attributes:
        key: what the images are sorted by (``ORDER_KEYS``).
        descending: True for the largest, the latest or Z first.
    """

    key: OrderKey
    descending: bool = False


_KEPT_ORDERS = 4
"""How many orders are kept at a time (each holds the image list it was built from)."""

_orders: OrderedDict[tuple[int, ImageOrder], tuple[Mapping[str, ImageRecord], list[str]]] = OrderedDict()
_orders_lock = threading.Lock()


def _padded(match: re.Match[str]) -> str:
    """Pad a run of digits with zeros, so numbers compare as numbers in a text.

    Args:
        match: the digits.

    Returns:
        The digits, at least ``_NUMBER_WIDTH`` long.
    """
    return match.group().zfill(_NUMBER_WIDTH)


@lru_cache(maxsize=1 << 18)  # the names of a long list are read again when its order is built
def name_key(name: str) -> str:
    """Give the sort key of a file name: ignoring case, with the numbers in it compared as numbers.

    Args:
        name: the file name.

    Returns:
        The key, so ``img2.jpg`` comes before ``img10.jpg``.
    """
    return _DIGITS.sub(_padded, name.casefold())


def sort_key(key: OrderKey, place: dict[str, int], sign: int, record: ImageRecord) -> tuple[str | int, int]:
    """Give the sort key of an image: its value, then its place in the import order.

    Args:
        key: what the list is sorted by.
        place: the place of each image id in the import order.
        sign: 1, or -1 when the list is reversed (so the ties still follow the import order).
        record: the image.

    Returns:
        Its import time (ISO 8601 UTC, sorts as text), name key, pixels or bytes, then its place.
    """
    value: str | int = record.added
    if key == "name":
        value = name_key(record.name)
    elif key == "pixels":
        value = record.width * record.height
    elif key == "bytes":
        value = record.bytes
    return value, sign * place.get(record.id, len(place))


def sort_images(
    records: Iterable[ImageRecord], order: ImageOrder, imported: Collection[str]
) -> list[ImageRecord]:
    """Sort images by the order chosen; images with the same value keep the import order.

    By date added the import order breaks the ties in the direction chosen too, so the last import comes first
    when the latest are first.

    Args:
        records: the images, in any order.
        order: the order chosen.
        imported: the image ids of the project in import order (the ties follow it; an image not in it goes
            after the others).

    Returns:
        The images, sorted.
    """
    place = {image_id: index for index, image_id in enumerate(imported)}
    sign = -1 if order.descending and order.key != "added" else 1
    return sorted(records, key=partial(sort_key, order.key, place, sign), reverse=order.descending)


def ranked_ids(loaded: Mapping[str, ImageRecord], order: ImageOrder) -> list[str]:
    """Give the image ids of a whole project in an order, kept until the image list changes.

    A page of a long list asks for the same order again and again, so it is sorted once for the list the image
    store keeps (the store gives a new list when ``images.json`` changes, and the order is built again).

    Args:
        loaded: the images of the project by id, in import order, as the image store gives them (not a copy).
        order: the order chosen.

    Returns:
        The ids, sorted (see ``sort_images``). Do not change it.
    """
    slot = (id(loaded), order)
    with _orders_lock:
        found = _orders.get(slot)
        if found is not None and found[0] is loaded:
            _orders.move_to_end(slot)
            return found[1]
    ids = [record.id for record in sort_images(loaded.values(), order, loaded)]
    with _orders_lock:
        _orders[slot] = (loaded, ids)
        while len(_orders) > _KEPT_ORDERS:
            _orders.popitem(last=False)
    return ids


def order_images(
    chosen: Collection[ImageRecord], order: ImageOrder, loaded: Mapping[str, ImageRecord]
) -> list[ImageRecord]:
    """Sort some images of a project by an order, from the order kept for the whole project.

    Args:
        chosen: the images, some of the ones in ``loaded``, without repeats.
        order: the order chosen.
        loaded: the images of the project by id, in import order, as the image store gives them (not a copy).

    Returns:
        The images of ``chosen``, sorted as ``sort_images`` does.
    """
    ids = ranked_ids(loaded, order)
    if len(chosen) == len(loaded):
        return [loaded[image_id] for image_id in ids]
    wanted = {record.id for record in chosen}
    return [loaded[image_id] for image_id in ids if image_id in wanted]
