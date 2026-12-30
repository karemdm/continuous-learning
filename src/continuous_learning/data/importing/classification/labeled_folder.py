"""Reading a labelled dataset from class folders (ImageFolder), with the folder level that gives the class.

The class of an image is the name of one of the folders above it, and which one depends on the dataset:
``root/Crack/a.jpg`` (the parent), ``MT_Crack/Imgs/a.jpg`` (the grandparent, because ``Imgs`` only holds the
photos), ``root/train/Crack/a.jpg`` (the parent, below a split: a level of split folders only, such as
``train``, ``val`` and ``test``, is never the suggested one). The person chooses the level, counted in one
of two ways:

- ``root``: the folder right under the chosen folder is level 1, the next one level 2, and so on;
- ``file``: the folder that holds the image is level 1 (its parent), the one above it level 2 (the
  grandparent), and so on, never going up to the chosen folder itself.

A file too near the root for the level has no class (it is counted apart and is not imported). The scan walks
the folder once (``collect``: hidden folders and ``._`` files are skipped, other file types are only counted)
and also tells, for every level that exists, how many different names it gives and an example, so the
interface can offer the choice with what each one means; ``suggested`` is the level that looks right.

A folder this app exported (``manifest.json``, ``labels.csv`` and ``images/``, see ``dataset_export.py``) is
recognised (``detect_export``): with class folders (``images/<class>/``, ``masks/<class>/``) the suggested
level is the class folder under ``images`` and ``masks`` (``root`` level 2), so the masks stay paired with
their images; with the flat layout there is no class folder and the classes are in ``labels.csv``, which is
then the better source. Choosing the ``images`` folder of an export is recognised too (its masks are next
to it, not in it). The images an export kept to measure (``reference/<class>/``, their masks under
``masks/reference/<class>/``, see ``held_back.py``) keep that split: the scan lists them in ``Scan.measure``
and they are imported as kept to measure, whatever the labels of the rest are for. The tags the export wrote
in its ``labels.csv`` come back too (``Scan.tags``).
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from continuous_learning.data.export.held_back import REFERENCE_FOLDER, REFERENCE_MASKS
from continuous_learning.data.export.plan import CSV, CSV_FILE, FOLDERS, IMAGES_FOLDER, MANIFEST_FILE
from continuous_learning.data.importing.classification.labeled_csv import export_sets, export_tags
from continuous_learning.data.importing.classification.labeled_plan import Scan
from continuous_learning.data.media.image_collect import collect
from continuous_learning.projects.image_records import Candidate

ROOT = "root"
FILE = "file"
ANCHORS: tuple[str, ...] = (ROOT, FILE)
MAX_LEVEL = 6  # deepest level offered
SPLIT_FOLDERS = frozenset({"train", "val", "valid", "validation", "test"})  # names of the parts of a dataset


@dataclass(frozen=True)
class Level:
    """One way to read the class from the folders.

    Attributes:
        anchor: ``root`` or ``file`` (see the module text).
        level: 1 for the nearest folder to the anchor, 2 for the next, ...
        names: how many different folder names this level gives.
        example: one of the names (the first found), or an empty text when there is none.
        split: True when every name is a split folder (``SPLIT_FOLDERS``), not a class.
    """

    anchor: str
    level: int
    names: int
    example: str
    split: bool = False


@dataclass(frozen=True)
class ExportInfo:
    """A folder recognised as an export of this app.

    Attributes:
        layout: ``folders`` (class folders) or ``csv`` (one folder of images, the classes in ``labels.csv``).
        root: the export folder (``manifest.json`` is in it).
        csv: its ``labels.csv``.
        is_root: True when the chosen folder is the export folder, False when it is its ``images`` folder.
    """

    layout: str
    root: Path
    csv: Path
    is_root: bool


@dataclass(frozen=True)
class FolderScan:
    """A folder read with one level.

    Attributes:
        scan: the files and the class name of each.
        anchor: the anchor used.
        level: the level used.
        levels: every level that gives at least one name, ``root`` ones first.
        suggested: the level that looks right (see ``suggest``).
        export: what ``detect_export`` found, or None for any other folder.
    """

    scan: Scan
    anchor: str
    level: int
    levels: list[Level]
    suggested: Level
    export: ExportInfo | None = None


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
        The levels from 1 to ``MAX_LEVEL`` for both anchors that give at least one name, ``root`` ones first;
        a level that gives every folder the same class as one listed before it is left out, so two options
        never mean the same thing.
    """
    found: list[Level] = []
    seen: set[tuple[str | None, ...]] = set()
    for anchor in ANCHORS:
        for level in range(1, MAX_LEVEL + 1):
            classes = tuple(class_name(parts, anchor, level) for parts in folders)
            names = dict.fromkeys(name for name in classes if name is not None)
            if names and classes not in seen:
                seen.add(classes)
                split = all(name.lower() in SPLIT_FOLDERS for name in names)
                found.append(Level(anchor, level, len(names), next(iter(names)), split))
    return found


def suggest(levels: Sequence[Level]) -> Level:
    """Pick the level that most likely gives the classes: the first with two or more names, not split folders.

    The order is the folder right under the chosen one, then the parent, the grandparent, and so on.

    Args:
        levels: the levels from ``describe_levels``.

    Returns:
        The first level with at least two names that are not all split folders, else the first level, else
        ``root`` level 1 (which then gives no class at all).
    """
    ordered = sorted(
        levels, key=lambda item: (item.anchor != ROOT or item.level != 1, item.anchor == ROOT, item.level)
    )
    for item in ordered:
        if item.names >= 2 and not item.split:
            return item
    return ordered[0] if ordered else Level(ROOT, 1, 0, "")


def _is_export(folder: Path) -> bool:
    """Tell whether a folder has the index files of an export.

    Args:
        folder: the folder.

    Returns:
        True when it has ``manifest.json`` (readable JSON with ``files``), ``labels.csv`` and ``images/``.
    """
    manifest = folder / MANIFEST_FILE
    if not (manifest.is_file() and (folder / CSV_FILE).is_file() and (folder / IMAGES_FOLDER).is_dir()):
        return False
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and "files" in data


def detect_export(folder: Path) -> ExportInfo | None:
    """Recognise an export of this app, or its ``images`` folder.

    Args:
        folder: the chosen folder.

    Returns:
        What was found, or None when the folder is not (in) an export.
    """
    if _is_export(folder):
        root, is_root = folder, True
    elif folder.name.lower() == IMAGES_FOLDER and _is_export(folder.parent):
        root, is_root = folder.parent, False
    else:
        return None
    images = root / IMAGES_FOLDER
    has_subfolders = any(item.is_dir() for item in images.iterdir())
    return ExportInfo(FOLDERS if has_subfolders else CSV, root, root / CSV_FILE, is_root)


def scan_folder(
    folder: Path, anchor: str | None = None, level: int | None = None, several: bool = False
) -> FolderScan:
    """Walk a folder and read the class of each file from the level chosen.

    Args:
        folder: the folder, as returned by ``check_folder``.
        anchor: ``root`` or ``file``; None takes the suggested level (and ``level`` is then ignored).
        level: 1 or more.
        several: True in a project with several classes per image: a folder this app exported then gives
            back the images with several classes or with none of them from its ``labels.csv``, which the
            class folders cannot hold.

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
    export = detect_export(folder)
    suggested = suggest(levels)
    if export is not None and export.is_root:
        suggested, levels = _export_level(levels, export)
    if anchor is None:
        anchor, level = suggested.anchor, suggested.level
    elif anchor not in ANCHORS or level is None or level < 1:
        raise ValueError("the level needs an anchor of ANCHORS and a number from 1")
    keys = [class_name(relative[item.group], anchor, level or 1) for item in found.candidates]
    measure = _kept_to_measure([relative[item.group] for item in found.candidates], export)
    tags = _tags_of(found.candidates, export)
    sets = _sets_of(found.candidates, export) if several else {}
    scan = Scan(
        found.candidates,
        keys,
        found.ignored,
        measure=measure,
        tags=tags,
        sets=sets,
        ignored_names=found.ignored_names,
        unreadable=found.unreadable,
        data_folders=found.data_folders,
    )
    return FolderScan(scan, anchor, level or 1, levels, suggested, export)


def _tags_of(candidates: Sequence[Candidate], export: ExportInfo | None) -> dict[int, tuple[str, ...]]:
    """Find the tags an export of this app wrote for its files.

    Args:
        candidates: the files found.
        export: what ``detect_export`` found, or None.

    Returns:
        The tags by position of the file; none when the folder is not an export or its CSV has no tags.
    """
    if export is None:
        return {}
    written = export_tags(export.csv)
    if not written:
        return {}
    tags: dict[int, tuple[str, ...]] = {}
    for position, item in enumerate(candidates):
        try:
            name = Path(item.path).relative_to(export.root).as_posix()
        except ValueError:
            continue
        if name in written:
            tags[position] = written[name]
    return tags


def _sets_of(candidates: Sequence[Candidate], export: ExportInfo | None) -> dict[int, tuple[str, ...]]:
    """Find the images an export of this app labelled with several classes or with none of them.

    Args:
        candidates: the files found.
        export: what ``detect_export`` found, or None.

    Returns:
        The class names by position of the file (empty for "none of these"); none when the folder is not an
        export of this app.
    """
    if export is None:
        return {}
    written = export_sets(export.csv)
    sets: dict[int, tuple[str, ...]] = {}
    for position, item in enumerate(candidates):
        try:
            name = Path(item.path).relative_to(export.root).as_posix()
        except ValueError:
            continue
        if name in written:
            sets[position] = written[name]
    return sets


def _kept_to_measure(folders: Sequence[tuple[str, ...]], export: ExportInfo | None) -> frozenset[int]:
    """Find the files an export of this app kept to measure: the ones under ``reference/`` of its root.

    Args:
        folders: the folder of each file, as parts relative to the chosen folder.
        export: what ``detect_export`` found, or None.

    Returns:
        The positions of the files under ``reference/`` or ``masks/reference/`` when the chosen folder is the
        root of an export, else none.
    """
    if export is None or not export.is_root:
        return frozenset()
    roots = {(REFERENCE_FOLDER,), tuple(REFERENCE_MASKS.split("/"))}
    return frozenset(
        position
        for position, parts in enumerate(folders)
        if any(parts[: len(root)] == root for root in roots)
    )


def _export_level(levels: list[Level], export: ExportInfo) -> tuple[Level, list[Level]]:
    """Pick the level of an export folder: the class folders under ``images`` and ``masks``.

    Args:
        levels: the levels the folder offers.
        export: the export found.

    Returns:
        The level to suggest (``root`` level 2; for the flat layout, which has no class folder, a level that
        gives no names) and the levels, with that one added when the folder does not offer it.
    """
    wanted = next((item for item in levels if item.anchor == ROOT and item.level == 2), None)
    if wanted is None or export.layout == CSV:
        wanted = Level(ROOT, 2, 0, "")
        return wanted, [*levels, wanted]
    return wanted, levels
