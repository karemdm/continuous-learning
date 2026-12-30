"""The weights state of the variants of the families, kept between two reads of the catalogue.

Telling whether the weights and the model code of every variant are downloaded asks the disk once per
variant, and the screens read the whole catalogue each time Models, Evaluate or Settings open. The answer
only changes when a file comes into or leaves the weights or the code folder, so it is kept for a workspace
while three things hold: the stamps of ``cache/weights`` and ``cache/code`` are those it was read with (a file
added, removed or moved into place, or a folder deleted, changes them), no job ended since (``forget`` is a
finish listener of the queue: a download, a removal, an install or a training that fetched weights), and the
catalogues are the same objects. A folder changed within ``SETTLED_NS`` is not trusted (a change within the
same tick of the file system clock keeps its stamp), so its answer is read again until it settles.
"""

import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from continuous_learning.core.stamp_cache import file_stamp
from continuous_learning.core.storage import Stamp
from continuous_learning.ml.catalog.code import CODE_FOLDER
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Family
from continuous_learning.ml.catalog.weights import SETTLED_NS, WEIGHTS_FOLDER

type DiskKey = tuple[Stamp | None, Stamp | None]
type Variants = list[dict[str, Any]]


def disk_key(root: Path) -> DiskKey | None:
    """Give the stamps of the weights and the code folders of a workspace.

    Args:
        root: the workspace.

    Returns:
        The stamp of each folder (None for a folder that is not there), or None when one of them changed
        within ``SETTLED_NS`` and cannot be trusted yet.
    """
    stamps: list[Stamp | None] = []
    for folder in (WEIGHTS_FOLDER, CODE_FOLDER):
        try:
            info = os.stat(root / folder)
        except OSError:
            stamps.append(None)
            continue
        if time.time_ns() - info.st_mtime_ns <= SETTLED_NS:
            return None
        stamps.append(file_stamp(info))
    return stamps[0], stamps[1]


@dataclass
class Kept:
    """The variants of the families read for a workspace, and what they were read with.

    Attributes:
        key: the stamps of the weights and the code folders.
        components: the component catalogue they were read with.
        families: family id to the family and its variants, each with its weights state.
    """

    key: DiskKey
    components: Components
    families: dict[str, tuple[Family, Variants]] = field(default_factory=dict)


class WeightsStates:
    """The weights state of the variants per workspace, until a job ends or a folder changes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._kept: dict[str, Kept] = {}

    def forget(self, _job: object = None) -> None:
        """Drop every kept state (a finish listener of the queue).

        Args:
            _job: the job that ended (unused).
        """
        with self._lock:
            self._kept = {}

    def read(self, root: Path, components: Components) -> dict[str, tuple[Family, Variants]]:
        """Give the variants kept for a workspace, to read and to fill for one request.

        Args:
            root: the workspace.
            components: the component catalogue of the request.

        Returns:
            Family id to the family and its variants: the kept ones while the folders and the catalogue are
            unchanged and no job ended, else a new empty map (kept for the next request when the folders have
            settled).
        """
        key = disk_key(root)
        name = os.fspath(root)
        with self._lock:
            kept = self._kept.get(name)
            if key is not None and kept is not None and kept.key == key and kept.components is components:
                return kept.families
            fresh = Kept(key, components) if key is not None else None
            if fresh is not None:
                self._kept[name] = fresh
            else:
                self._kept.pop(name, None)
        return fresh.families if fresh is not None else {}


def family_variants(
    kept: dict[str, tuple[Family, Variants]], family: Family, describe: Callable[[Family], Variants]
) -> Variants:
    """Give the variants of a family with their weights state, from the kept map or read and kept.

    Args:
        kept: the map ``WeightsStates.read`` gave for this request.
        family: the family.
        describe: reads the variants of a family with their weights state from the disk.

    Returns:
        The variants (shared with the next requests: not to be changed).
    """
    found = kept.get(family.id)
    if found is not None and found[0] is family:
        return found[1]
    variants = describe(family)
    kept[family.id] = (family, variants)
    return variants


WEIGHTS_STATES = WeightsStates()
