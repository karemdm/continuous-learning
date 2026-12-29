"""The health findings as the interface reads them: images that are unusable or odd, at movable thresholds.

The measures come from ``curation/health.json`` (the health job). Whether a file is still on disk is read now,
so a file that vanished after the job is ``missing`` at once; the folders of the store are listed once each
instead of asking for every file, and a listing is kept while the folder is unchanged (adding or removing a
file changes the modification time of its folder). The files found on disk are kept for the image index of the
project they were found for: a change of the index (an import, a removal) looks again at once, and a file
removed or put back outside the app is seen within ``RECHECK_NS``, so the visits in between ask nothing of the
disk. The paths are plain strings, which keeps a large project quick to open.
The thresholds are the person's: each answer carries the count at the thresholds asked, so a slider can show
how many images a value would flag, and nothing is applied or excluded automatically. The counts and the rows
are those of a scope (one task, or the whole project); the tiles of the screen are counted here, each image
once per tile. The rows of one tile come a page at a time, and the tiles of given images (``health_flags``,
the chips of the images shown) are asked for those images only, so a large project never sends every finding
at once.
"""

import os
import time
from collections.abc import Iterable, Mapping

from continuous_learning.core.stamp_cache import StampCache, file_stamp
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.ml.curation.health import ISSUES, Thresholds, issues_of, read_health
from continuous_learning.projects.tasks import Tasks

SHOWN = ("width", "height", "aspect", "brightness", "contrast", "sharpness")
PAGE = 100  # rows of a tile in one answer
PAGE_MAX = 500
SETTLED_NS = 2_000_000_000  # a folder changed more recently than this is listed again (one clock tick)
LISTINGS: StampCache[str, frozenset[str]] = StampCache()  # the files of each folder, while unchanged
RECHECK_NS = 60_000_000_000  # the files found on disk for an unchanged index are looked at again after this
# by project: the image index the files on disk were found for, when (monotonic ns) and the files found
FOUND: dict[str, tuple[Mapping[str, object], int, frozenset[str]]] = {}
# the tiles of the Curation screen and the issues each one gathers, in the order the chips name them
TILES: dict[str, tuple[str, ...]] = {
    "unusable": ("unreadable", "missing", "changed"),
    "odd": ("tiny", "odd_shape", "uniform"),
    "exposure": ("dark", "bright"),
    "blurry": ("blurry",),
}


def folder_files(folder: str) -> frozenset[str]:
    """List the names of the files of a folder, from memory while the folder is unchanged.

    A listing is kept only once its folder has not changed for ``SETTLED_NS``: a file added or removed within
    the same tick of the file system clock would leave the stamp of the folder as it was.

    Args:
        folder: the folder.

    Returns:
        The names of its files (not of its folders); empty when it cannot be read.
    """
    try:
        stamp = file_stamp(os.stat(folder))
    except OSError:
        return frozenset()
    kept = LISTINGS.get(folder, stamp)
    if kept is not None:
        return kept
    token = LISTINGS.token()
    try:
        with os.scandir(folder) as entries:
            files = frozenset(entry.name for entry in entries if entry.is_file())
    except OSError:
        return frozenset()
    if time.time_ns() - stamp[0] > SETTLED_NS:
        LISTINGS.put_read(folder, stamp, token, files)
    return files


def present_files(paths: Iterable[str]) -> set[str]:
    """Tell which of some files are on disk, listing each folder once.

    The paths are plain strings, split at the last separator of the system as ``original_files`` writes
    them: on a large project, hashing and comparing ``Path`` objects costs more than listing the folders.

    Args:
        paths: the files.

    Returns:
        The files of ``paths`` that exist as files (a folder that cannot be read holds none).
    """
    by_folder: dict[str, list[tuple[str, str]]] = {}
    for path in paths:
        folder, _, name = path.rpartition(os.sep)
        by_folder.setdefault(folder, []).append((name, path))
    found: set[str] = set()
    for folder, names in by_folder.items():
        files = folder_files(folder)
        found.update(path for name, path in names if name in files)
    return found


def files_on_disk(
    project_id: str, records: Mapping[str, object], originals: Mapping[str, str]
) -> frozenset[str]:
    """Tell which originals of a project are on disk, from memory while its image index is the same one.

    Args:
        project_id: the project.
        records: the image index of the project (``Images.load``), the very mapping the answer is kept for.
        originals: the originals to look for, by image id; when they are those of every image of ``records``
            the answer is kept for ``RECHECK_NS``.

    Returns:
        The originals of ``originals`` that exist as files.
    """
    now = time.monotonic_ns()
    kept = FOUND.get(project_id)
    if kept is not None and kept[0] is records and now - kept[1] < RECHECK_NS:
        return kept[2]
    found = frozenset(present_files(originals.values()))
    if len(originals) == len(records):
        FOUND[project_id] = (records, now, found)
    return found


def build_health(
    images: Images,
    tasks: Tasks,
    project_id: str,
    limits: Thresholds,
    task: int | None = None,
    page: tuple[str | None, int, int] = (None, 0, PAGE),
    with_ids: bool = False,
) -> JsonObject:
    """Find the images with a health issue at some thresholds.

    Args:
        images: the image store.
        tasks: the task store.
        project_id: the project.
        limits: the thresholds.
        task: the scope: only the images of this task are counted and listed; None for the whole project.
        page: the tile whose rows to give (None gives none), the offset and the number of rows.
        with_ids: also give the ids of every row of the tile.

    Returns:
        ``ready`` (the job ran), ``measured`` and ``total`` images of the project, the ``thresholds``, and in
        the scope ``counts`` by issue, ``tiles`` (the images of each tile, each once), ``rows`` (the page of
        the tile: ``id``, ``name``, ``task``, ``image_state``, ``measures`` and ``issue``, the first issue
        that found it) and ``rows_total``; with ``with_ids``, ``ids`` (the ids of every row of the tile, in
        order).

    Raises:
        ProjectNotFound: if there is no such project.
    """
    images.projects.get(project_id)
    measures = read_health(images.projects.path_of(project_id))
    records = images.load(project_id)
    hidden = images.exclusions.excluded_ids(project_id)
    member = tasks.membership(project_id)
    originals = images.original_files({image_id: record.extension for image_id, record in records.items()})
    on_disk = files_on_disk(project_id, records, originals)
    findings: dict[str, list[JsonObject]] = {name: [] for name in ISSUES}
    for image_id, record in records.items():
        present = originals[image_id] in on_disk
        measure = measures.get(image_id)
        if measure is None and present:
            continue
        found = issues_of(measure or {}, present, limits)
        if not found or (task is not None and member.get(image_id) != task):
            continue
        item: JsonObject = {
            "id": image_id,
            "name": record.name,
            "task": member.get(image_id),
            "image_state": "excluded" if image_id in hidden else "active",
            "measures": {} if measure is None else {key: measure[key] for key in SHOWN if key in measure},
        }
        for issue in found:
            findings[issue].append(item)
    tile, offset, limit = page
    rows = [] if tile is None else tile_rows(findings, TILES[tile])
    answer: JsonObject = {
        "ready": bool(measures),
        "measured": sum(1 for item in records if item in measures),
        "total": len(records),
        "task": task,
        "thresholds": {
            "min_side": limits.min_side,
            "max_aspect": limits.max_aspect,
            "min_contrast": limits.min_contrast,
            "dark": limits.dark,
            "bright": limits.bright,
            "min_sharpness": limits.min_sharpness,
        },
        "counts": {name: len(found) for name, found in findings.items()},
        "tiles": {tile: tile_count(findings, issues) for tile, issues in TILES.items()},
        "rows": rows[offset : offset + limit],
        "rows_total": len(rows),
    }
    if with_ids:
        answer["ids"] = [row["id"] for row in rows]
    return answer


def tile_count(findings: dict[str, list[JsonObject]], issues: Iterable[str]) -> int:
    """Count the images of a tile, each once, without building its rows.

    Args:
        findings: the images of each issue.
        issues: the issues of the tile.

    Returns:
        How many images the tile holds.
    """
    return len({item["id"] for issue in issues for item in findings[issue]})


def tile_rows(findings: dict[str, list[JsonObject]], issues: Iterable[str]) -> list[JsonObject]:
    """List the images of a tile, each once, under the first of its issues that found it.

    Args:
        findings: the images of each issue.
        issues: the issues of the tile, in order.

    Returns:
        The rows, with ``issue``.
    """
    seen: dict[str, JsonObject] = {}
    for issue in issues:
        for item in findings[issue]:
            if item["id"] not in seen:
                seen[item["id"]] = {**item, "issue": issue}
    return list(seen.values())


def health_flags(
    images: Images, project_id: str, ids: Iterable[str], limits: Thresholds
) -> dict[str, list[str]]:
    """Give the tiles that flag some images (the chips of the images a screen shows), in any task.

    Args:
        images: the image store.
        project_id: the project.
        ids: the images; an id the project does not list is left out.
        limits: the thresholds.

    Returns:
        Image id to the tiles that flag it, in the order of ``TILES``; an image nothing flags, or not measured
        yet, is left out.

    Raises:
        ProjectNotFound: if there is no such project.
    """
    images.projects.get(project_id)
    measures = read_health(images.projects.path_of(project_id))
    records = images.load(project_id)
    wanted = {image_id: records[image_id] for image_id in dict.fromkeys(ids) if image_id in records}
    originals = images.original_files({image_id: record.extension for image_id, record in wanted.items()})
    on_disk = files_on_disk(project_id, records, originals)
    flagged: dict[str, list[str]] = {}
    for image_id, path in originals.items():
        measure = measures.get(image_id)
        if measure is None and path in on_disk:
            continue
        found = set(issues_of(measure or {}, path in on_disk, limits))
        tiles = [tile for tile, issues in TILES.items() if set(issues) & found]
        if tiles:
            flagged[image_id] = tiles
    return flagged
