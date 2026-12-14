"""Write a whole project into one archive (``.zip``): its files, cleaned of paths, and the manifest.

The files of the project are read under the lock of the project, so labels, tags and versions are taken at one
moment (a label written meanwhile waits for the lock). The archive is written to ``<name>.part`` and moved to
its name only when it is complete, so a stop, a cancel or a failure never leaves a half archive under the
name chosen; an existing file is never overwritten (``archive_exists``).
"""

import json
import os
import zipfile
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from continuous_learning.core.errors_archive import ArchiveExists
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.archive.contents import WEIGHTS, Plan, Planned, plan_project
from continuous_learning.data.archive.manifest import (
    MANIFEST_NAME,
    PROJECT_PREFIX,
    ArchiveEntry,
    Manifest,
    has_label,
    has_reference,
)
from continuous_learning.data.archive.scrub import Scrubber
from continuous_learning.projects.projects import Projects

PART_SUFFIX = ".part"

# (done, total) after each file
Progress = Callable[[int, int], None]

# True when the export should stop (checked before each file)
Cancelled = Callable[[], bool]


@dataclass
class ExportReport:
    """What an export wrote.

    Attributes:
        counts: the counts of the manifest.
        files: how many files the archive holds besides the manifest.
        size: the size of the archive in bytes.
        skipped: the files of the project left out, by reason.
    """

    counts: dict[str, int] = field(default_factory=dict)
    files: int = 0
    size: int = 0
    skipped: dict[str, int] = field(default_factory=dict)

    def to_json(self) -> JsonObject:
        """Give the report as a job stores it.

        Returns:
            ``{"counts", "files", "bytes", "skipped"}``.
        """
        return {"counts": dict(self.counts), "files": self.files, "bytes": self.size, "skipped": self.skipped}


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
            self.add("images", len(_object(data).get("images") or {}))
        elif relative == "project.json":
            self.add("classes", len(_object(data).get("classes") or []))
        elif relative == "tags.json":
            self.add("tags", len(_object(data).get("names") or {}))
        elif parts[0] == "labels" and len(parts) == 2 and relative.endswith(".json"):
            label = _object(data)
            self.add("labels", int(has_label(label)))
            self.add("references", int(has_reference(label)))
        elif parts[0] == "snapshots" and relative.endswith(".json"):
            self.add("snapshots")
        elif parts[0] == "models" and len(parts) == 3 and parts[2] == "card.json":
            self.add("versions")
        elif parts[:2] == ["models", "runs"] and len(parts) == 3:
            self.add("runs")


def _object(data: bytes) -> JsonObject:
    """Read the bytes of a JSON object, empty when they are something else.

    Args:
        data: the bytes.

    Returns:
        The object, or ``{}``.
    """
    try:
        value = json.loads(data.decode("utf-8"))
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def project_summary(scrubber: Scrubber, project_dir: Path) -> JsonObject:
    """Give what the manifest says about the project itself.

    Args:
        scrubber: the cleaner of the archive.
        project_dir: the project folder.

    Returns:
        ``{"id", "name", "description", "types"}``.
    """
    data = _object((project_dir / "project.json").read_bytes())
    types = data.get("types", data.get("tasks", ["classification"]))
    summary = {
        "id": data.get("id"),
        "name": data.get("name"),
        "description": data.get("description", ""),
        "types": types,
    }
    return scrubber.object(summary)


def file_bytes(scrubber: Scrubber, planned: Planned) -> bytes | None:
    """Read a file of the project as it goes into the archive.

    Args:
        scrubber: the cleaner of the archive.
        planned: the file.

    Returns:
        The bytes, JSON cleaned of paths; None when a JSON file cannot be read (it is left out).
    """
    raw = planned.path.read_bytes()
    if not planned.is_text:
        return raw
    try:
        if planned.path.suffix.lower() == ".jsonl":
            return scrubber.jsonl_bytes(raw)
        return scrubber.json_bytes(raw)
    except ValueError:
        return None


class ArchiveWriter:
    """Fills one archive: the files of the project, then the manifest.

    Attributes:
        archive: the open ``.zip``.
        manifest: what was written so far.
        scrubber: the cleaner of the JSON files.
        counter: the counts of the manifest.
    """

    def __init__(self, archive: zipfile.ZipFile, manifest: Manifest, scrubber: Scrubber) -> None:
        self.archive = archive
        self.manifest = manifest
        self.scrubber = scrubber
        self.counter = Counter()

    def put(self, name: str, data: bytes) -> None:
        """Write one file into the archive and list it in the manifest.

        Args:
            name: its name in the archive.
            data: its bytes.
        """
        self.archive.writestr(name, data)
        self.manifest.files.append(ArchiveEntry.of(name, data))

    def project_files(self, plan: Plan, progress: Progress, cancelled: Cancelled) -> bool:
        """Write the files of the project folder (the weights of the versions stay out).

        Args:
            plan: the files sorted for the archive.
            progress: called after each file.
            cancelled: checked before each file.

        Returns:
            False when the export was cancelled.
        """
        for done, planned in enumerate(plan.files, start=1):
            if cancelled():
                return False
            if planned.role == WEIGHTS:
                self.manifest.skip(WEIGHTS)
                continue
            data = file_bytes(self.scrubber, planned)
            if data is None:
                self.manifest.skip("damaged")
                continue
            self.counter.see(planned.relative, data)
            self.put(PROJECT_PREFIX + planned.relative, data)
            progress(done, len(plan.files))
        return True

    def finish(self) -> None:
        """Write the manifest, the last file of the archive."""
        self.manifest.counts = dict(self.counter.counts)
        text = json.dumps(self.manifest.to_json(), ensure_ascii=False, indent=2) + "\n"
        self.archive.writestr(MANIFEST_NAME, text.encode("utf-8"))


def no_progress(done: int, total: int) -> None:
    """Ignore the progress of an export (the default).

    Args:
        done: files done.
        total: files in all.
    """


def never_cancelled() -> bool:
    """Never ask an export to stop (the default).

    Returns:
        False.
    """
    return False


def write_archive(
    projects: Projects,
    project_id: str,
    target: Path,
    progress: Progress = no_progress,
    cancelled: Cancelled = never_cancelled,
) -> ExportReport | None:
    """Write a project into one archive.

    Args:
        projects: the projects of the workspace.
        project_id: the project to export.
        target: the ``.zip`` to write; it must not exist.
        progress: called with (done, total) after each file.
        cancelled: checked before each file; when it says True nothing is left on disk.

    Returns:
        What was written, or None when the export was cancelled.

    Raises:
        ProjectNotFound: if there is no such project.
        ArchiveExists: if the target already exists.
        OSError: if the archive cannot be written (it is then removed).
    """
    project_dir = projects.path_of(projects.get(project_id).id)
    if target.exists():
        raise ArchiveExists(str(target))
    part = target.with_name(target.name + PART_SUFFIX)
    scrubber = Scrubber()
    manifest = Manifest(project_summary(scrubber, project_dir))
    manifest.content = {"images": False, "weights": False}
    try:
        with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as archive:
            writer = ArchiveWriter(archive, manifest, scrubber)
            with projects.lock(project_id):
                plan = plan_project(project_dir)
                for reason, count in plan.skipped.items():
                    manifest.skip(reason, count)
                finished = writer.project_files(plan, progress, cancelled)
            if finished:
                writer.finish()
        if not finished:
            part.unlink(missing_ok=True)
            return None
        if target.exists():
            raise ArchiveExists(str(target))
        os.replace(part, target)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return ExportReport(manifest.counts, len(manifest.files), target.stat().st_size, dict(manifest.skipped))
