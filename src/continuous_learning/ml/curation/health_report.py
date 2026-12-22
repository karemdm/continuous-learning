"""The health findings as the interface reads them: images that are unusable or odd, at movable thresholds.

The measures come from ``curation/health.json`` (the health job). Whether a file is still on disk is read now,
so a file that vanished after the job is ``missing`` at once; the folders of the store are listed once each
instead of asking for every file, which keeps a large project quick to open. The thresholds are the person's:
each answer carries the count at the thresholds asked, so a slider can show how many images a value would
flag, and nothing is applied or excluded automatically. The counts and the rows are those of a scope (one
task, or the whole project); the tiles of the screen are counted here, each image once per tile, and
``flagged`` names the tiles of every flagged image of the project, so its chip follows it into any scope. The
rows of one tile come a page at a time, so a large project never sends every finding at once.
"""

import os
from collections.abc import Iterable
from pathlib import Path

from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.ml.curation.health import ISSUES, Thresholds, issues_of, read_health
from continuous_learning.projects.tasks import Tasks

SHOWN = ("width", "height", "aspect", "brightness", "contrast", "sharpness")
PAGE = 100  # rows of a tile in one answer
PAGE_MAX = 500
# the tiles of the Curation screen and the issues each one gathers, in the order the chips name them
TILES: dict[str, tuple[str, ...]] = {
    "unusable": ("unreadable", "missing", "changed"),
    "odd": ("tiny", "odd_shape", "uniform"),
    "exposure": ("dark", "bright"),
    "blurry": ("blurry",),
}


def present_files(paths: Iterable[Path]) -> set[Path]:
    """Tell which of some files are on disk, listing each folder once.

    Args:
        paths: the files.

    Returns:
        The files of ``paths`` that exist as files (a folder that cannot be read holds none).
    """
    wanted = set(paths)
    found: set[Path] = set()
    for folder in {path.parent for path in wanted}:
        try:
            with os.scandir(folder) as entries:
                found.update(folder / entry.name for entry in entries if entry.is_file())
        except OSError:
            continue
    return wanted & found


def build_health(
    images: Images,
    tasks: Tasks,
    project_id: str,
    limits: Thresholds,
    task: int | None = None,
    page: tuple[str | None, int, int] = (None, 0, PAGE),
    ids_max: int | None = None,
) -> JsonObject:
    """Find the images with a health issue at some thresholds.

    Args:
        images: the image store.
        tasks: the task store.
        project_id: the project.
        limits: the thresholds.
        task: the scope: only the images of this task are counted and listed; None for the whole project.
        page: the tile whose rows to give (None gives none), the offset and the number of rows.
        ids_max: also give the ids of every row of the tile, at most this many (None gives none).

    Returns:
        ``ready`` (the job ran), ``measured`` and ``total`` images of the project, the ``thresholds``, and in
        the scope ``counts`` by issue, ``tiles`` (the images of each tile, each once), ``rows`` (the page of
        the tile: ``id``, ``name``, ``task``, ``image_state``, ``measures`` and ``issue``, the first issue
        that found it) and ``rows_total``; ``flagged``: the tiles of each flagged image of the project; with
        ``ids_max``, ``ids`` (the ids of every row of the tile, in order, at most ``ids_max``) and
        ``ids_complete`` (false when the tile holds more).

    Raises:
        ProjectNotFound: if there is no such project.
    """
    images.projects.get(project_id)
    measures = read_health(images.projects.path_of(project_id))
    records = images.load(project_id)
    hidden = images.exclusions.excluded_ids(project_id)
    member = tasks.membership(project_id)
    originals = {
        image_id: images.original_path(image_id, record.extension) for image_id, record in records.items()
    }
    on_disk = present_files(originals.values())
    findings: dict[str, list[JsonObject]] = {name: [] for name in ISSUES}
    flagged: dict[str, list[str]] = {}
    for image_id, record in records.items():
        present = originals[image_id] in on_disk
        measure = measures.get(image_id)
        if measure is None and present:
            continue
        found = issues_of(measure or {}, present, limits)
        if found:
            flagged[image_id] = [tile for tile, issues in TILES.items() if set(issues) & set(found)]
        if task is not None and member.get(image_id) != task:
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
        "tiles": {tile: len(tile_rows(findings, issues)) for tile, issues in TILES.items()},
        "rows": rows[offset : offset + limit],
        "rows_total": len(rows),
        "flagged": flagged,
    }
    if ids_max is not None:
        answer["ids"] = [row["id"] for row in rows[:ids_max]]
        answer["ids_complete"] = len(rows) <= ids_max
    return answer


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
