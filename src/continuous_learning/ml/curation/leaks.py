"""Leaks: a group of near-duplicate images that holds an image taught and an image kept to measure.

The measure is the number the app sells; a copy of a taught image among the images kept to measure grades the
model on what it was shown (the leakage rule of ``ml/core/groups.py``). A leak is only a finding: moving an
image from one role to the other, or excluding one, is always the person's explicit action.
"""

from collections.abc import Iterable, Sequence, Set
from dataclasses import dataclass


@dataclass(frozen=True)
class Leak:
    """A duplicate group that crosses taught and kept-to-measure images.

    Attributes:
        group: the group id (its smallest image id).
        taught: the images of the group that are taught, sorted.
        measure: the images of the group that are kept to measure, sorted.
        members: every image of the group, sorted.
    """

    group: str
    taught: tuple[str, ...]
    measure: tuple[str, ...]
    members: tuple[str, ...]


def find_leaks(groups: Iterable[Sequence[str]], taught: Set[str], measure: Set[str]) -> list[Leak]:
    """Find the groups that hold both a taught image and an image kept to measure.

    Args:
        groups: the images of each duplicate group.
        taught: the images that teach (labelled and not kept to measure).
        measure: the images kept to measure.

    Returns:
        The leaks, by group id.
    """
    leaks = []
    for members in groups:
        ordered = tuple(sorted(members))
        teaching = tuple(item for item in ordered if item in taught)
        measuring = tuple(item for item in ordered if item in measure)
        if teaching and measuring:
            leaks.append(Leak(ordered[0], teaching, measuring, ordered))
    return sorted(leaks, key=lambda leak: leak.group)
