"""Excluded images: they stay in the project, hidden from learning and measuring, and can be restored.

An excluded image keeps its place in its task and job, its file, labels, suggestions and embeddings, but every
reader that learns, measures, counts, queues or exports reads the project through ``ImageStore.active``, which
leaves it out; only the Excluded filter of Data (and Curation) lists it. The choice is stored in
``<project>/exclusions.json``::

    {"format_version": 1, "images": {"<id>": {"reason": "duplicate", "by": "human", "when": "<iso>",
                                              "role_before": "measure"}}}

``role_before`` is whether the image was taught or kept to measure when it was excluded (restoring never
changes a label, so the role comes back with the image). The file is written atomically and is not part of
the ``rev`` of any label file. An excluded image moved to the trash keeps its entry; deleting it for good
removes the entry (``discard``, a removal listener).
"""

import hashlib
import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.data.media.side_files import SideFile, SideFormat, read_value
from continuous_learning.projects.projects import Projects

EXCLUSIONS_FILE = "exclusions.json"
FORMAT_VERSION = 1
REASONS = ("duplicate", "blurry", "unusable", "off_topic", "other")
OTHER = "other"


@dataclass(frozen=True)
class Exclusion:
    """Why and when an image was excluded.

    Attributes:
        reason: one of ``REASONS``.
        by: who excluded it (``human``, or the check that suggested it).
        when: ISO 8601 UTC.
        role_before: ``teach`` or ``measure`` (kept to measure) when it was excluded; None when unknown.
    """

    reason: str
    by: str
    when: str
    role_before: str | None = None

    def to_json(self) -> JsonObject:
        """Turn the entry into its JSON object.

        Returns:
            The object.
        """
        return {"reason": self.reason, "by": self.by, "when": self.when, "role_before": self.role_before}


def excluded_in(project_dir: Path) -> frozenset[str]:
    """Read the excluded ids of a project from its folder (for what only has the folder).

    Args:
        project_dir: the project folder.

    Returns:
        The ids; empty when there is no file or it cannot be read.
    """
    entries: dict[str, Exclusion] = read_value(project_dir / EXCLUSIONS_FILE, EXCLUSION_FORMAT)
    return frozenset(entries)


def exclusion_fingerprint(excluded: Iterable[str]) -> str:
    """Fingerprint a set of excluded images: empty for none, so a project without exclusions stays as it was.

    Args:
        excluded: the excluded ids.

    Returns:
        The first 16 hex digits of the SHA-256 of the sorted ids, or an empty text for no ids.
    """
    ids = sorted(set(excluded))
    if not ids:
        return ""
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("utf-8")).hexdigest()[:16]


class Exclusions:
    """The excluded images of every project of a workspace; thread-safe, one small file per project."""

    def __init__(self, projects: Projects) -> None:
        self.projects = projects
        self._file = SideFile(projects, EXCLUSION_FORMAT)

    def entries(self, project_id: str) -> dict[str, Exclusion]:
        """Read the excluded images of a project.

        Args:
            project_id: the project id.

        Returns:
            The entries by image id; empty when the project has no file or it cannot be read (an unreadable
            file hides nothing, so no image is lost to learning by a damaged file).
        """
        return self._file.load(project_id)

    def excluded_ids(self, project_id: str) -> frozenset[str]:
        """Give the ids of the excluded images of a project: the one rule every reader shares.

        Args:
            project_id: the project id.

        Returns:
            The ids.
        """
        return frozenset(self.entries(project_id))

    def exclude(
        self,
        project_id: str,
        image_ids: Iterable[str],
        reason: str = OTHER,
        by: str = "human",
        roles: Mapping[str, str | None] | None = None,
    ) -> list[str]:
        """Exclude images; one already excluded keeps its first entry.

        Args:
            project_id: the project id.
            image_ids: the ids; the caller keeps to ids the project lists.
            reason: one of ``REASONS``.
            by: who excluded them.
            roles: ``teach`` or ``measure`` by image id, recorded as ``role_before``.

        Returns:
            The ids that became excluded now.
        """
        stamp = utc_now()
        with self.projects.lock(project_id):
            current = self.entries(project_id)
            added = [key for key in dict.fromkeys(image_ids) if key not in current]
            for key in added:
                current[key] = Exclusion(reason, by, stamp, (roles or {}).get(key))
            if added:
                self._file.save(project_id, current)
            return added

    def restore(self, project_id: str, image_ids: Iterable[str]) -> list[str]:
        """Take images out of the exclusions.

        Args:
            project_id: the project id.
            image_ids: the ids.

        Returns:
            The ids that were excluded and are active again.
        """
        wanted = set(image_ids)
        with self.projects.lock(project_id):
            current = self.entries(project_id)
            back = [key for key in current if key in wanted]
            for key in back:
                del current[key]
            if back:
                self._file.save(project_id, current)
            return back

    def discard(self, project_id: str, image_ids: Iterable[str]) -> None:
        """Forget images that were deleted for good (the image store calls it as a removal listener).

        Args:
            project_id: the project id.
            image_ids: the ids; ids that are not excluded are ignored.
        """
        self._file.discard(project_id, image_ids)


def _parse(data: JsonObject) -> dict[str, Exclusion]:
    """Read the entries from the content of the file.

    Args:
        data: the JSON object of the file.

    Returns:
        The entries by image id.
    """
    return {
        str(key): Exclusion(str(item["reason"]), str(item["by"]), str(item["when"]), item.get("role_before"))
        for key, item in data["images"].items()
    }


def _dump(entries: dict[str, Exclusion]) -> JsonObject | None:
    """Give the content of the file.

    Args:
        entries: the excluded images.

    Returns:
        ``images``; None when no image is excluded (the file is removed).
    """
    if not entries:
        return None
    return {"images": {key: item.to_json() for key, item in entries.items()}}


def _forget(entries: dict[str, Exclusion], gone: set[str]) -> bool:
    """Drop the entries of images deleted for good.

    Args:
        entries: the entries, changed in place.
        gone: the ids of the images.

    Returns:
        True when an image was excluded.
    """
    dropped = gone & entries.keys()
    for key in dropped:
        del entries[key]
    return bool(dropped)


EXCLUSION_FORMAT: SideFormat[dict[str, Exclusion]] = SideFormat(
    EXCLUSIONS_FILE, FORMAT_VERSION, _parse, _dump, dict, dict, _forget
)
