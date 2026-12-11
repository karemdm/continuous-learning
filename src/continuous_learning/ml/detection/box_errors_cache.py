"""The cache of the errors view of a version of boxes.

The pages of one version differ only in the filters, the sort and the threshold; the reference boxes read from
the label files, the pairing with the answers and the matching are the same. They are kept in memory, a few
versions at a time, under a key that changes when the version, its answers or its measure, the near-duplicate
groups, or the label of an image of the evaluation, change, so a stale page is never given.
"""

import hashlib
import json
from collections import OrderedDict
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import NamedTuple

from continuous_learning.ml.core.groups import GROUPS_FILE
from continuous_learning.ml.detection.box_matching import ClassMatches, ImageBoxes, match_dataset
from continuous_learning.ml.versions.models import MEASURE_FILE, version_dir
from continuous_learning.ml.versions.versions import ANSWERS_FILE

KEPT = 8


class ErrorsView(NamedTuple):
    """What the pages of one version share.

    Attributes:
        images: the frozen subset of the evaluation with the reference and the predictions.
        levels: image id to the level of each prediction.
        matches: the matching of the predictions, class by class.
    """

    images: list[ImageBoxes]
    levels: dict[str, list[str]]
    matches: list[ClassMatches]


def fingerprint(project_dir: Path, number: int, stamps: Mapping[str, tuple[int, int]]) -> str:
    """Summarise what the errors of a version depend on.

    Args:
        project_dir: the project folder.
        number: the version.
        stamps: image id to the stamp (modified time, size) of the label file of each image of the evaluation.

    Returns:
        A hex digest that changes when the answers, the measure, the near-duplicate groups (they decide which
        images are left out as nearly the same as an example) or one of those labels change.
    """
    parts: list[object] = [sorted(stamps.items())]
    paths = [version_dir(project_dir, number) / name for name in (ANSWERS_FILE, MEASURE_FILE)]
    for path in [*paths, project_dir / GROUPS_FILE]:
        info = path.stat() if path.is_file() else None
        parts.append(None if info is None else [info.st_mtime_ns, info.st_size])
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode("utf-8")).hexdigest()


class ErrorsCache:
    """A small in-memory cache of ``ErrorsView`` by (version, fingerprint), the oldest dropped first."""

    def __init__(self, kept: int = KEPT) -> None:
        """Start empty.

        Args:
            kept: the most versions kept.
        """
        self.kept = kept
        self.views: OrderedDict[tuple[str, str, int, str], ErrorsView] = OrderedDict()

    def get(
        self,
        key: tuple[str, str, int, str],
        build: Callable[[], tuple[list[ImageBoxes], dict[str, list[str]]]],
    ) -> ErrorsView:
        """Give the view of a key, building it (once) when it is not kept.

        Args:
            key: project folder, annotation type, version and fingerprint.
            build: reads the images and levels; called only on a miss.

        Returns:
            The view.
        """
        found = self.views.get(key)
        if found is not None:
            self.views.move_to_end(key)
            return found
        images, levels = build()
        view = ErrorsView(images, levels, match_dataset(images))
        self.views[key] = view
        while len(self.views) > self.kept:
            self.views.popitem(last=False)
        return view


CACHE = ErrorsCache()
