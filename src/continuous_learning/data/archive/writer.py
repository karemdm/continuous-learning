"""Write a whole project into one archive (``.zip``): its files, cleaned of paths, and the manifest.

On request the archive also carries the original images and the weights of the versions (``media.py``).

The files of the project are read under the lock of the project, so labels, tags and versions are taken at one
moment (a label written meanwhile waits for the lock). The archive is written to ``<name>.part`` and moved to
its name only when it is complete, so a stop, a cancel or a failure never leaves a half archive under the
name chosen; an existing file is never overwritten (``archive_exists``).
"""

import hashlib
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
from continuous_learning.data.archive.media import (
    IMAGE_MISSING,
    StoredFile,
    read_records,
    store_files,
    version_weights,
)
from continuous_learning.data.archive.scrub import Scrubber
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.versions.models import MODELS_FOLDER
from continuous_learning.projects.projects import Projects

PART_SUFFIX = ".part"
CHUNK = 1024 * 1024  # bytes copied at a time, so a big image or weights file is never loaded whole

# (done, total) after each file
Progress = Callable[[int, int], None]

# True when the export should stop (checked before each file)
Cancelled = Callable[[], bool]


@dataclass(frozen=True)
class ExportOptions:
    """What an archive carries besides the labels.

    Attributes:
        images: the original images and their masks (``images/``); without them the archive says they are
            missing.
        weights: the files of the model of each version, with their licences listed in the manifest.
    """

    images: bool = False
    weights: bool = False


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
    """Fills one archive: the files of the project, the images, then the manifest.

    Attributes:
        archive: the open ``.zip``.
        manifest: what was written so far.
        scrubber: the cleaner of the JSON files.
        options: what the archive carries besides the labels.
        counter: the counts of the manifest.
        weights: the files of the model written, per version folder (``m<N>``), relative to it.
    """

    def __init__(
        self, archive: zipfile.ZipFile, manifest: Manifest, scrubber: Scrubber, options: ExportOptions
    ) -> None:
        self.archive = archive
        self.manifest = manifest
        self.scrubber = scrubber
        self.options = options
        self.counter = Counter()
        self.weights: dict[str, list[str]] = {}

    def put(self, name: str, data: bytes) -> None:
        """Write one file into the archive and list it in the manifest.

        Args:
            name: its name in the archive.
            data: its bytes.
        """
        self.archive.writestr(name, data)
        self.manifest.files.append(ArchiveEntry.of(name, data))

    def put_file(self, name: str, path: Path) -> None:
        """Copy a file into the archive a piece at a time (stored as it is: images and weights hardly shrink).

        Args:
            name: its name in the archive.
            path: the file.
        """
        digest, size = hashlib.sha256(), 0
        info = zipfile.ZipInfo(name)
        info.compress_type = zipfile.ZIP_STORED
        with path.open("rb") as source, self.archive.open(info, "w", force_zip64=True) as target:
            while chunk := source.read(CHUNK):
                digest.update(chunk)
                size += len(chunk)
                target.write(chunk)
        self.manifest.files.append(ArchiveEntry(name, digest.hexdigest(), size))

    def project_file(self, planned: Planned) -> None:
        """Write one file of the project folder, or count why it stays out.

        Args:
            planned: the file.
        """
        name = PROJECT_PREFIX + planned.relative
        if planned.role == WEIGHTS:
            if not self.options.weights:
                self.manifest.skip(WEIGHTS)
                return
            self.put_file(name, planned.path)
            version, inside = planned.relative.split("/", 2)[1:]
            self.weights.setdefault(version, []).append(inside)
            return
        data = file_bytes(self.scrubber, planned)
        if data is None:
            self.manifest.skip("damaged")
            return
        self.counter.see(planned.relative, data)
        self.put(name, data)

    def project_files(self, plan: Plan, progress: Progress, cancelled: Cancelled, total: int) -> bool:
        """Write the files of the project folder.

        Args:
            plan: the files sorted for the archive.
            progress: called after each file.
            cancelled: checked before each file.
            total: the files of the whole export, for the progress.

        Returns:
            False when the export was cancelled.
        """
        for done, planned in enumerate(plan.files, start=1):
            if cancelled():
                return False
            self.project_file(planned)
            progress(done, total)
        return True

    def store_files(
        self, files: list[StoredFile], progress: Progress, cancelled: Cancelled, total: int
    ) -> bool:
        """Copy the originals and masks of the images.

        Args:
            files: the files of the store.
            progress: called after each file.
            cancelled: checked before each file.
            total: the files of the whole export, for the progress.

        Returns:
            False when the export was cancelled.
        """
        first = total - len(files)
        for done, item in enumerate(files, start=first + 1):
            if cancelled():
                return False
            try:
                self.put_file(item.name, item.path)
            except FileNotFoundError:  # removed from the store meanwhile
                self.manifest.skip(IMAGE_MISSING)
            progress(done, total)
        return True

    def finish(self, project_dir: Path, families: Families | None) -> None:
        """Write the manifest, the last file of the archive.

        Args:
            project_dir: the project folder (the cards of the versions name their licences).
            families: the catalogue, for a card without licences; the in-tree one when None.
        """
        self.manifest.counts = dict(self.counter.counts)
        if self.weights:
            catalogue = families or Families()
            self.manifest.weights = [
                version_weights(project_dir / MODELS_FOLDER / version, files, catalogue)
                for version, files in sorted(self.weights.items(), key=lambda item: int(item[0][1:]))
            ]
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


def fill(
    writer: ArchiveWriter,
    projects: Projects,
    project_id: str,
    progress: Progress,
    cancelled: Cancelled,
) -> bool:
    """Write the project files under the lock of the project, then the images.

    Args:
        writer: the writer of the open archive.
        projects: the projects of the workspace.
        project_id: the project.
        progress: called after each file.
        cancelled: checked before each file.

    Returns:
        False when the export was cancelled.
    """
    project_dir = projects.path_of(project_id)
    files: list[StoredFile] = []
    with projects.lock(project_id):
        plan = plan_project(project_dir)
        for reason, count in plan.skipped.items():
            writer.manifest.skip(reason, count)
        if writer.options.images:
            files, missing = store_files(read_records(project_dir), projects.workspace.root)
            writer.manifest.skip(IMAGE_MISSING, missing)
        total = len(plan.files) + len(files)
        if not writer.project_files(plan, progress, cancelled, total):
            return False
    return writer.store_files(files, progress, cancelled, total)


def write_archive(
    projects: Projects,
    project_id: str,
    target: Path,
    options: ExportOptions | None = None,
    progress: Progress = no_progress,
    cancelled: Cancelled = never_cancelled,
    families: Families | None = None,
) -> ExportReport | None:
    """Write a project into one archive.

    Args:
        projects: the projects of the workspace.
        project_id: the project to export.
        target: the ``.zip`` to write; it must not exist.
        options: what the archive carries besides the labels; labels only when None.
        progress: called with (done, total) after each file.
        cancelled: checked before each file; when it says True nothing is left on disk.
        families: the catalogue of families, for the licences of a version whose card lacks them.

    Returns:
        What was written, or None when the export was cancelled.

    Raises:
        ProjectNotFound: if there is no such project.
        ArchiveExists: if the target already exists.
        OSError: if the archive cannot be written (it is then removed).
    """
    chosen = options or ExportOptions()
    project_dir = projects.path_of(projects.get(project_id).id)
    if target.exists():
        raise ArchiveExists(str(target))
    part = target.with_name(target.name + PART_SUFFIX)
    scrubber = Scrubber()
    manifest = Manifest(project_summary(scrubber, project_dir))
    manifest.content = {"images": chosen.images, "weights": chosen.weights}
    try:
        with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as archive:
            writer = ArchiveWriter(archive, manifest, scrubber, chosen)
            finished = fill(writer, projects, project_id, progress, cancelled)
            if finished:
                writer.finish(project_dir, families)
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
