"""The root of an item in a union-find forest, for whatever joins items into groups (image parts, masks)."""

from typing import Protocol


class Forest[K](Protocol):
    """The parent of each item: a list of indexes or a mapping of ids (a root is its own parent)."""

    def __getitem__(self, item: K, /) -> K:
        """Give the parent of an item."""

    def __setitem__(self, item: K, parent: K, /) -> None:
        """Change the parent of an item."""


def root_of[K](parent: Forest[K], item: K) -> K:
    """Find the root of an item, halving the path on the way.

    Args:
        parent: the parent of each item; changed in place (path halving).
        item: the item.

    Returns:
        Its root.
    """
    while parent[item] != item:
        parent[item] = parent[parent[item]]
        item = parent[item]
    return item
