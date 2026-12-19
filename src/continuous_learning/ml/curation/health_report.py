"""The health findings as the interface reads them: images that are unusable or odd, at movable thresholds.

The measures come from ``curation/health.json`` (the health job). Whether a file is still on disk is read now,
so a file that vanished after the job is ``missing`` at once; the folders of the store are listed once each
instead of asking for every file, which keeps a large project quick to open. The thresholds are the person's:
each answer carries the count at the thresholds asked, so a slider can show how many images a value would
flag, and nothing is applied or excluded automatically.
"""

import os
from collections.abc import Iterable
from pathlib import Path

from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.ml.curation.health import ISSUES, Thresholds, issues_of, read_health
from continuous_learning.projects.tasks import Tasks

SHOWN = ("width", "height", "aspect", "brightness", "contrast", "sharpness")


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


def build_health(images: Images, tasks: Tasks, project_id: str, limits: Thresholds) -> JsonObject:
    """Find the images with a health issue at some thresholds.

    Args:
        images: the image store.
        tasks: the task store.
        project_id: the project.
        limits: the thresholds.

    Returns:
        ``ready`` (the job ran), ``measured`` and ``total`` images, the ``thresholds``, ``counts`` by issue
        and ``findings``: for each issue the images (``id``, ``name``, ``task``, ``image_state``,
        ``measures``).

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
    for image_id, record in records.items():
        present = originals[image_id] in on_disk
        measure = measures.get(image_id)
        if measure is None and present:
            continue
        item: JsonObject = {
            "id": image_id,
            "name": record.name,
            "task": member.get(image_id),
            "image_state": "excluded" if image_id in hidden else "active",
            "measures": {} if measure is None else {key: measure[key] for key in SHOWN if key in measure},
        }
        for issue in issues_of(measure or {}, present, limits):
            findings[issue].append(item)
    return {
        "ready": bool(measures),
        "measured": sum(1 for item in records if item in measures),
        "total": len(records),
        "thresholds": {
            "min_side": limits.min_side,
            "max_aspect": limits.max_aspect,
            "min_contrast": limits.min_contrast,
            "dark": limits.dark,
            "bright": limits.bright,
            "min_sharpness": limits.min_sharpness,
        },
        "counts": {name: len(found) for name, found in findings.items()},
        "findings": findings,
    }
