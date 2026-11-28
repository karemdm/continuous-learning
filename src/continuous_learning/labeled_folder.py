"""Reading a labelled dataset from class folders (ImageFolder), with the folder level that gives the class.

The class of an image is the name of one of the folders above it, and which one depends on the dataset:
``root/Crack/a.jpg`` (the parent), ``MT_Crack/Imgs/a.jpg`` (the grandparent, because ``Imgs`` only holds the
photos), ``root/train/Crack/a.jpg`` (the parent, below a split). The person chooses the level, counted in one
of two ways:

- ``root``: the folder right under the chosen folder is level 1, the next one level 2, and so on;
- ``file``: the folder that holds the image is level 1 (its parent), the one above it level 2 (the
  grandparent), and so on, never going up to the chosen folder itself.

A file too near the root for the level has no class (it is counted apart and is not imported). The scan walks
the folder once (``collect``: hidden folders and ``._`` files are skipped, other file types are only counted)
and also tells, for every level that exists, how many different names it gives and an example, so the
interface can offer the choice with what each one means; ``suggested`` is the level that looks right.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from continuous_learning.images import collect
from continuous_learning.labeled_import import Scan

ROOT = "root"
FILE = "file"
ANCHORS: tuple[str, ...] = (ROOT, FILE)
MAX_LEVEL = 6  # deepest level offered


@dataclass(frozen=True)
class Level:
    """One way to read the class from the folders.

    Attributes:
        anchor: ``root`` or ``file`` (see the module text).
        level: 1 for the nearest folder to the anchor, 2 for the next, ...
        names: how many different folder names this level gives.
        example: one of the names (the first found), or an empty text when there is none.
    """

    anchor: str
    level: int
    names: int
    example: str


@dataclass(frozen=True)
class FolderScan:
    """A folder read with one level.

    Attributes:
        scan: the files and the class name of each.
        anchor: the anchor used.
        level: the level used.
        levels: every level that gives at least one name, ``root`` ones first.
        suggested: the level that looks right (see ``suggest``).
    """

    scan: Scan
    anchor: str
    level: int
    levels: list[Level]
    suggested: Level


def class_name(parts: Sequence[str], anchor: str, level: int) -> str | None:
    """Pick the folder that names the class.

    Args:
        parts: the folders between the chosen folder and the file, outermost first.
        anchor: ``root`` or ``file``.
        level: 1 or more.

    Returns:
        The folder name, or None when the file is too near the root for this level.
    """
    if level < 1 or level > len(parts):
        return None
    return parts[level - 1] if anchor == ROOT else parts[len(parts) - level]


def describe_levels(folders: Sequence[tuple[str, ...]]) -> list[Level]:
    """Tell what each level gives for a set of folders.

    Args:
        folders: the distinct folders (as parts relative to the chosen folder) that hold images.

    Returns:
        The levels from 1 to ``MAX_LEVEL`` for both anchors that give at least one name, ``root`` ones first.
    """
    found: list[Level] = []
    for anchor in ANCHORS:
        for level in range(1, MAX_LEVEL + 1):
            names = dict.fromkeys(
                name for parts in folders if (name := class_name(parts, anchor, level)) is not None
            )
            if names:
                found.append(Level(anchor, level, len(names), next(iter(names))))
    return found


def suggest(levels: Sequence[Level]) -> Level:
    """Pick the level that most likely gives the classes: the first with two or more names.

    The order is the folder right under the chosen one, then the parent, the grandparent, and so on.

    Args:
        levels: the levels from ``describe_levels``.

    Returns:
        The first level with at least two names, else the first level, else ``root`` level 1 (which then
        gives no class at all).
    """
    ordered = sorted(
        levels, key=lambda item: (item.anchor != ROOT or item.level != 1, item.anchor == ROOT, item.level)
    )
    for item in ordered:
        if item.names >= 2:
            return item
    return ordered[0] if ordered else Level(ROOT, 1, 0, "")


def scan_folder(folder: Path, anchor: str | None = None, level: int | None = None) -> FolderScan:
    """Walk a folder and read the class of each file from the level chosen.

    Args:
        folder: the folder, as returned by ``check_folder``.
        anchor: ``root`` or ``file``; None takes the suggested level (and ``level`` is then ignored).
        level: 1 or more.

    Returns:
        The files with their class names and the levels the folder offers.

    Raises:
        ValueError: if ``anchor`` is not ``root`` or ``file``, or ``level`` is missing or below 1 (a
            programming error: the API validates both).
    """
    found = collect([folder])
    relative: dict[str, tuple[str, ...]] = {}
    for candidate in found.candidates:
        if candidate.group not in relative:
            relative[candidate.group] = Path(candidate.group).relative_to(folder).parts
    levels = describe_levels(list(dict.fromkeys(relative.values())))
    if anchor is None:
        chosen = suggest(levels)
        anchor, level = chosen.anchor, chosen.level
    elif anchor not in ANCHORS or level is None or level < 1:
        raise ValueError("the level needs an anchor of ANCHORS and a number from 1")
    keys = [class_name(relative[item.group], anchor, level or 1) for item in found.candidates]
    scan = Scan(found.candidates, keys, found.ignored)
    return FolderScan(scan, anchor, level or 1, levels, suggest(levels))
