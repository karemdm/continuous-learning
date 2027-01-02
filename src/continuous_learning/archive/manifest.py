"""The manifest of a project archive: what the archive holds, counted and hashed.

A project archive is one ``.zip``::

    manifest.json              this file, written last
    project/project.json       the files of the project folder, at their place in it (``project/labels/...``,
    project/labels/<id>.json   ``project/models/m<N>/...``), local paths and the user name taken out
    ...

``manifest.json``::

    {"format": "continuous-learning-project", "format_version": 1, "app_version": "0.9.3",
     "created": "2026-12-14T10:00:00+00:00",
     "project": {"id": "p0003", "name": "Flowers", "description": "", "types": ["classification"]},
     "counts": {"images": 120, "classes": 3, "labels": 80, "references": 20, "tags": 2,
                "snapshots": 0, "versions": 2, "runs": 3},
     "content": {"images": false, "weights": false, "videos": false},
     "skipped": {"cache": 1, "weights": 2},
     "weights": [{"version": 2, "family": "det-...", "files": ["weights/model.pt"],
                  "licences": ["Apache-2.0"], "research_only": false}],
     "files": [{"path": "project/project.json", "sha256": "...", "bytes": 488}, ...]}

- ``format_version`` is the version of this layout; a reader refuses a newer one and changes nothing.
- ``counts`` are what the project held when it was exported; ``content`` says what the archive carries
  besides the labels (an archive without images says so, and an import reports the images as missing).
- ``files`` lists every other file of the archive with its SHA-256, so a damaged or edited archive is found
  before anything is written.
- ``skipped`` counts the files of the project folder left out, by reason (caches are rebuilt by the app).
- ``weights`` lists, for each version whose model is in the archive, its files and their licences.
- The images, when chosen, are ``images/<image id><ext>`` and their masks ``images/masks/<mask id><ext>``.
- The original videos, when chosen, are ``project/videos/<video id><ext>``, beside ``<video id>.json``.
"""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field

from continuous_learning import __version__
from continuous_learning.core.storage import JsonObject, utc_now

ARCHIVE_FORMAT = "continuous-learning-project"
ARCHIVE_FORMAT_VERSION = 1
MANIFEST_NAME = "manifest.json"
PROJECT_PREFIX = "project/"
CHUNK = 1024 * 1024  # bytes copied at a time, so a big image or weights file is never loaded whole
COUNT_KEYS = ("images", "classes", "labels", "references", "tags", "snapshots", "versions", "runs")


@dataclass(frozen=True)
class ArchiveEntry:
    """A file of the archive as the manifest lists it.

    Attributes:
        path: its name in the archive, with ``/``.
        sha256: the SHA-256 of its bytes, in hex.
        size: its size in bytes.
    """

    path: str
    sha256: str
    size: int

    @classmethod
    def of(cls, path: str, data: bytes) -> "ArchiveEntry":
        """Describe the bytes stored under a name.

        Args:
            path: the name in the archive.
            data: the bytes.

        Returns:
            The entry.
        """
        return cls(path, hashlib.sha256(data).hexdigest(), len(data))

    def to_json(self) -> JsonObject:
        """Give the entry as the manifest writes it.

        Returns:
            ``{"path", "sha256", "bytes"}``.
        """
        return {"path": self.path, "sha256": self.sha256, "bytes": self.size}


@dataclass
class Manifest:
    """What the writer gathers while it fills an archive.

    Attributes:
        project: the id, name, description and types of the project.
        counts: the numbers of ``COUNT_KEYS``.
        content: what the archive carries besides the labels (``images``, ``weights``, ``videos``).
        files: the files written so far.
        skipped: the files of the project left out, by reason.
        weights: per version whose model is in the archive, its family, files and licences.
    """

    project: JsonObject
    counts: dict[str, int] = field(default_factory=dict)
    content: dict[str, bool] = field(default_factory=dict)
    files: list[ArchiveEntry] = field(default_factory=list)
    skipped: dict[str, int] = field(default_factory=dict)
    weights: list[JsonObject] = field(default_factory=list)

    def skip(self, reason: str, count: int = 1) -> None:
        """Count files left out.

        Args:
            reason: why (``cache``, ``log``, ``unfinished``, ``embeddings``, ``weights``, ``videos``,
                ``unknown``, ``damaged`` for a JSON file that cannot be read,
                ``image_missing`` for an original or mask the image store does not hold, ``image_damaged`` for
                one whose bytes no longer give its id).
            count: how many.
        """
        if count:
            self.skipped[reason] = self.skipped.get(reason, 0) + count

    def to_json(self, created: str | None = None) -> JsonObject:
        """Give the manifest as it is written.

        Args:
            created: the time to record; now when None.

        Returns:
            The JSON object of ``manifest.json``.
        """
        return {
            "format": ARCHIVE_FORMAT,
            "format_version": ARCHIVE_FORMAT_VERSION,
            "app_version": __version__,
            "created": created or utc_now(),
            "project": dict(self.project),
            "counts": {key: int(self.counts.get(key, 0)) for key in COUNT_KEYS},
            "content": dict(self.content),
            "skipped": dict(sorted(self.skipped.items())),
            "weights": [dict(item) for item in self.weights],
            "files": [entry.to_json() for entry in self.files],
        }


def label_blocks(label: Mapping[str, object]) -> list[Mapping[str, object]]:
    """Give the blocks of a label file, one per annotation type.

    Args:
        label: the content of ``labels/<image id>.json``.

    Returns:
        The root block (classification) followed by the blocks under ``types``.
    """
    blocks: list[Mapping[str, object]] = [label]
    types = label.get("types")
    if isinstance(types, Mapping):
        blocks.extend(block for block in types.values() if isinstance(block, Mapping))
    return blocks


def has_label(label: Mapping[str, object]) -> bool:
    """Tell whether a label file holds a label in any annotation type, as the app counts one labelled.

    Args:
        label: the content of the label file.

    Returns:
        True when one block has a class of the image, an object, the ``complete`` mark ("None of these" in a
        project with several classes per image, or no object) or a class marked absent.
    """
    return any(
        block.get("image_classes") or block.get("objects") or block.get("complete") or block.get("absent")
        for block in label_blocks(label)
    )


def has_reference(label: Mapping[str, object]) -> bool:
    """Tell whether a label file holds a label kept to measure (a reference label) in any annotation type.

    Args:
        label: the content of the label file.

    Returns:
        True when one block has a ``reference``.
    """
    return any(block.get("reference") for block in label_blocks(label))


class Counter:
    """Counts what the manifest says the project holds while its files are written."""

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}

    def add(self, key: str, count: int = 1) -> None:
        """Add to a count.

        Args:
            key: one of ``COUNT_KEYS``.
            count: how much.
        """
        self.counts[key] = self.counts.get(key, 0) + count

    def see(self, relative: str, data: bytes) -> None:
        """Count what one file of the project holds.

        Args:
            relative: its path in the project folder, with ``/``.
            data: its bytes as written (JSON for the files counted).
        """
        parts = relative.split("/")
        if relative == "images.json":
            self.add("images", len(json_object(data).get("images") or {}))
        elif relative == "project.json":
            self.add("classes", len(json_object(data).get("classes") or []))
        elif relative == "tags.json":
            self.add("tags", len(json_object(data).get("names") or {}))
        elif parts[0] == "labels" and len(parts) == 2 and relative.endswith(".json"):
            label = json_object(data)
            self.add("labels", int(has_label(label)))
            self.add("references", int(has_reference(label)))
        elif parts[0] == "snapshots" and relative.endswith(".json"):
            self.add("snapshots")
        elif parts[0] == "models" and len(parts) == 3 and parts[2] == "card.json":
            self.add("versions")
        elif parts[:2] == ["models", "runs"] and len(parts) == 3:
            self.add("runs")


def json_object(data: bytes) -> JsonObject:
    """Read the bytes of a JSON object, empty when they are something else.

    Args:
        data: the bytes.

    Returns:
        The object, or ``{}``.
    """
    try:
        value = json.loads(data.decode("utf-8"))
    except (ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}
