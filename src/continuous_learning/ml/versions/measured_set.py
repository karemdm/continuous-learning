"""The images a version was measured on, as they were when it learned.

A version keeps the images kept to measure when it was made (``check.json``) and the near-duplicate groups
of those images and of its examples (``near.json``). The blocks of Evaluate that read what a version kept (By
group, the Likely curve) start from them, so a later embedding with other groups, or images reserved after
the version learned, do not change the set they measure: every block of one version reads the same images as
its card. A version made before these files were kept is read with the project's current groups and images.
The frames of a video never change their video, so the kept groups are always joined with the videos
(``data/groups.with_videos``).
"""

from collections.abc import Mapping
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import read_json
from continuous_learning.data.groups import video_groups, with_videos
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.versions.models import FORMAT_VERSION, NEAR_FILE, read_check, version_dir


def read_near(project_dir: Path, number: int) -> dict[str, str] | None:
    """Read the near-duplicate groups a version was measured with.

    Args:
        project_dir: the project folder.
        number: the version.

    Returns:
        Image id to group id (an image without one was its own group), or None when the version kept none.
    """
    path = version_dir(project_dir, number) / NEAR_FILE
    if not path.is_file():
        return None
    try:
        return {str(key): str(value) for key, value in read_json(path, FORMAT_VERSION)["groups"].items()}
    except (AppError, KeyError, TypeError, AttributeError):
        return None


def as_measured(
    project_dir: Path, number: int, entries: Mapping[str, LabelEntry | None], groups: Mapping[str, str]
) -> tuple[dict[str, LabelEntry | None], dict[str, str]]:
    """Give the entries and groups of the images a version was measured on.

    Args:
        project_dir: the project folder.
        number: the version.
        entries: image id to label index entry now.
        groups: the groups of the project now (``data/groups.measure_groups``).

    Returns:
        The entries without the images kept to measure that were not when the version was made, and the
        groups the version was measured with; each part stays as given when the version did not keep it.
    """
    check = read_check(project_dir, number)
    kept = set(check) if check is not None else None
    chosen = {
        image_id: entry
        for image_id, entry in entries.items()
        if kept is None or entry is None or not entry.in_evaluation or image_id in kept
    }
    near = read_near(project_dir, number)
    return chosen, dict(groups) if near is None else with_videos(near, video_groups(project_dir))
