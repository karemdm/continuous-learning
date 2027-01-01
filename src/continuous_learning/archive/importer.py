"""Import a project archive as a NEW project; an existing project is never touched.

The import runs in this order, and a cancel or a failure at any step removes everything it wrote (the staging
folder, the new project and the images it added to the store), so a refused archive changes nothing:

1. ``reader.verify`` checks the manifest and every hash (nothing written yet).
2. The files of ``project/`` are written into a staging folder of the workspace (``tmp/import-*``, which the
   app empties at start, so an import stopped with the app leaves nothing); JSON files get the new job ids
   (``remap.py``), run logs are renamed after their new job. Version, run and snapshot numbers and the
   retired numbers are kept.
3. The images and masks of ``images/`` go into the image store when it does not hold them yet.
4. Only then is a new project created, with the next project id and the name of the archive (``Name (2)``,
   ... when the name is taken), marked busy while the staged files are moved into its folder and its
   ``project.json`` is written; the project is read back the way the app reads it and its run logs are
   brought up to date (a version of an older archive gets its run, a run left ``running`` ends). Until then
   no project is listed, so nobody can open or change a project that is still being written.

The report says what was restored (the counts of the manifest, measured again on what was written) and what
was not: the images neither in the archive nor in the store, the versions without the files of their model,
and the files the export had left out.
"""

import json
import os
import re
import shutil
import tempfile
import zipfile
from collections.abc import Generator
from dataclasses import dataclass, field
from pathlib import Path

from continuous_learning.archive.ahead import in_order
from continuous_learning.archive.contents import weight_files
from continuous_learning.archive.label_files import ProjectClassIds, check_label_file, class_ids_of
from continuous_learning.archive.manifest import CHUNK, PROJECT_PREFIX, Counter
from continuous_learning.archive.media import (
    HOLD_MAX,
    IMAGE_DAMAGED,
    IMAGES_PREFIX,
    MASKS_PREFIX,
    held,
    read_records,
    store_files,
)
from continuous_learning.archive.reader import ArchiveManifest, open_zip, safe_name, verify
from continuous_learning.archive.remap import JobRemap, job_ids, run_file_job
from continuous_learning.archive.writer import Progress
from continuous_learning.core.disk_space import require_free_space
from continuous_learning.core.errors_archive import ArchiveDamaged, ArchiveFileTooLarge
from continuous_learning.core.errors_projects import NameTaken
from continuous_learning.core.job_entry import Cancelled
from continuous_learning.core.scheduler import JOB_COUNTER
from continuous_learning.core.storage import JsonObject, utc_now, write_bytes
from continuous_learning.data.importing.video_ingest import VIDEOS_FOLDER
from continuous_learning.data.media.image_trash_file import TRASH_FILE
from continuous_learning.labeling.classes.constants import LABELS_FOLDER
from continuous_learning.ml.versions.models import CARD_FILE, FOLDER_PATTERN, MODELS_FOLDER
from continuous_learning.ml.versions.versions import settle_runs
from continuous_learning.projects.image_records import (
    IMAGES_FILE,
    MASKS_FOLDER,
    STAGING_PREFIX,
    STORE_FOLDER,
    UPLOAD_FOLDER,
    ImageRecord,
)
from continuous_learning.projects.project_models import (
    CLASSIFICATION,
    LEGACY_TYPES_KEY,
    NAME_MAX,
    PROJECT_FILE,
    clean_types,
    is_hidden,
    name_key,
)
from continuous_learning.projects.projects import Projects
from continuous_learning.projects.task_models import TASKS_FILE, state_of_json

BUSY_REASON = "import_project"
NAME_TRIES = 20  # attempts to create the project when other requests keep taking the chosen name
TEXT_SUFFIXES = (".json", ".jsonl")
# Largest JSON file of the project read whole into memory: well above the index of a project of several
# hundred thousand images (about 150 bytes each), while a small archive whose JSON inflates to
# hundreds of megabytes is refused before it is read. Parsed, a file holds about twelve times its size.
TEXT_MAX = 64 * 1024**2
# Largest integer a project file may hold: a 64-bit count, size or stamp; a longer one was written by hand.
INT_MAX = 2**63 - 1
# Largest task id: the largest integer a browser reads exactly, so a page never shows another task.
TASK_ID_MAX = 2**53 - 1


@dataclass
class ImportReport:
    """What an import restored and what it could not.

    Attributes:
        project: the id of the new project.
        name: its name.
        restored: the counts of what was written (images: the originals the store now holds).
        skipped: what was not restored, by reason.
        renamed: the name is not the one in the archive (it was taken, or had an invisible character).
    """

    project: str
    name: str
    restored: dict[str, int] = field(default_factory=dict)
    skipped: dict[str, int] = field(default_factory=dict)
    renamed: bool = False

    def to_json(self) -> JsonObject:
        """Give the report as a job stores it.

        Returns:
            ``{"project", "name", "restored", "skipped", "renamed"}``.
        """
        return {
            "project": self.project,
            "name": self.name,
            "restored": self.restored,
            "skipped": self.skipped,
            "renamed": self.renamed,
        }


@dataclass
class ImportWritten:
    """What an import wrote so far, to remove it all when it stops.

    Attributes:
        staging: the folder the files of the project are written into first.
        project_dir: the folder of the new project, once it is created.
        store_files: the files it added to the image store.
    """

    staging: Path | None = None
    project_dir: Path | None = None
    store_files: list[Path] = field(default_factory=list)

    def undo(self, keep_store: bool = False) -> None:
        """Remove what the import wrote.

        Args:
            keep_store: leave the images it added to the store, for the attempt that goes on after a restart
                (it finds them there and does not copy them again).
        """
        for path in [] if keep_store else self.store_files:
            path.unlink(missing_ok=True)
        for folder in (self.staging, self.project_dir):
            if folder is not None:
                shutil.rmtree(folder, ignore_errors=True)


def copy_member(archive: zipfile.ZipFile, name: str, path: Path) -> None:
    """Copy a file of the archive to a path, a piece at a time, through a temporary file.

    Args:
        archive: the open archive.
        name: the file in the archive.
        path: the target.
    """
    with archive.open(name) as source:
        write_bytes(path, lambda handle: shutil.copyfileobj(source, handle, CHUNK))


def free_name(projects: Projects, wanted: str) -> str:
    """Choose a project name nobody uses: the name of the archive, else ``<name> (2)``, ``(3)``, ...

    A control, text-direction or other invisible character is left out of the name, and a name left empty
    or with only dots is ``Project``.

    Args:
        projects: the projects of the workspace.
        wanted: the name in the archive.

    Returns:
        A name no project has (compared like the project store compares names: ignoring case and
        Unicode composition), at most ``NAME_MAX`` characters.
    """
    taken = {name_key(project.name) for project in projects.scan().projects}
    shown = "".join(char for char in wanted if not is_hidden(char)).strip()
    base = shown[:NAME_MAX].rstrip()
    if not base.strip("."):
        base = "Project"
    name, number = base, 1
    while name_key(name) in taken:
        number += 1
        suffix = f" ({number})"
        name = base[: NAME_MAX - len(suffix)].rstrip() + suffix
    return name


def create_project(projects: Projects, manifest: ArchiveManifest) -> tuple[str, str]:
    """Create the new project the archive goes into.

    Args:
        projects: the projects of the workspace.
        manifest: the manifest (name, description and types of the project).

    Returns:
        The id and the name of the new project.

    Raises:
        TypeUnknown: if the archive has an annotation type this version does not know.
        NameTaken: if other requests took every name chosen, ``NAME_TRIES`` times in a row.
    """
    summary = manifest.project
    types = [str(item) for item in summary.get("types") or ["classification"]]
    description = str(summary.get("description") or "")
    for _ in range(NAME_TRIES - 1):
        name = free_name(projects, str(summary.get("name") or ""))
        try:
            created = projects.create(name, description, types=types)
        except NameTaken:  # another request took the name in between
            continue
        return created.id, created.name
    created = projects.create(free_name(projects, str(summary.get("name") or "")), description, types=types)
    return created.id, created.name


def bounded_int(text: str) -> int:
    """Read an integer of a project file, refusing one no file of the app holds.

    Args:
        text: the digits, as the JSON parser found them.

    Returns:
        The integer.

    Raises:
        ValueError: if it is beyond ``INT_MAX`` either way.
    """
    value = int(text)
    if abs(value) > INT_MAX:
        raise ValueError(f"integer of {len(text)} digits")
    return value


def read_text_member(archive: zipfile.ZipFile, name: str) -> bytes:
    """Read a JSON file of the archive, never more than ``TEXT_MAX`` bytes whatever its header declares.

    Args:
        archive: the open archive.
        name: the file in the archive.

    Returns:
        Its bytes.

    Raises:
        ArchiveFileTooLarge: if it is larger than ``TEXT_MAX``.
    """
    with archive.open(name) as source:
        raw = source.read(TEXT_MAX + 1)
    if len(raw) > TEXT_MAX:
        raise ArchiveFileTooLarge(name, TEXT_MAX // 1024**2)
    return raw


def json_values(raw: bytes, relative: str, member: str) -> list[object]:
    """Read the values of a JSON file of the archive (one per line of a ``.jsonl``).

    Args:
        raw: the bytes in the archive.
        relative: its path in the project folder.
        member: its name in the archive, for the error.

    Returns:
        The values.

    Raises:
        ArchiveDamaged: if it is not UTF-8 JSON, holds an integer beyond ``INT_MAX`` or is nested too deep to
            read.
    """
    try:
        text = raw.decode("utf-8")
        if relative.endswith(".jsonl"):
            return [json.loads(line, parse_int=bounded_int) for line in text.splitlines() if line.strip()]
        return [json.loads(text, parse_int=bounded_int)]
    except (ValueError, RecursionError) as error:
        raise ArchiveDamaged(member) from error


JOB_TEXT = re.compile(rb'"(?:job|run)"|\\u')  # a key ``job`` or ``run``, or an escape that could write one


def archive_job_ids(archive: zipfile.ZipFile, manifest: ArchiveManifest) -> tuple[set[str], set[str]]:
    """Find every job id the project files of an archive name, and the JSON files that name one.

    Args:
        archive: the open archive.
        manifest: its manifest.

    Returns:
        The job ids, from the names of the run logs and the ``job`` and ``run`` values of the JSON files; and
        the members whose JSON names a job id (the others are written as they are).

    Raises:
        ArchiveDamaged: if a JSON file cannot be read (see ``json_values``).
    """
    found: set[str] = set()
    naming: set[str] = set()
    for name in manifest.files:
        if not name.startswith(PROJECT_PREFIX):
            continue
        relative = name[len(PROJECT_PREFIX) :]
        job = run_file_job(relative)
        if job is not None:
            found.add(job)
        if relative.endswith(TEXT_SUFFIXES):
            raw = read_text_member(archive, name)
            if relative.startswith(f"{LABELS_FOLDER}/") and not JOB_TEXT.search(raw):
                continue  # names no job (the import reads and checks every label file later)
            for value in json_values(raw, relative, name):
                named = job_ids_of(value, name)
                if named:
                    found |= named
                    naming.add(name)
    return found, naming


def job_ids_of(value: object, member: str) -> set[str]:
    """Find the job ids a value of a JSON file of the archive names.

    Args:
        value: the value.
        member: the file in the archive, for the error.

    Returns:
        The job ids.

    Raises:
        ArchiveDamaged: if it is nested too deep to go through.
    """
    try:
        return job_ids(value)
    except RecursionError as error:
        raise ArchiveDamaged(member) from error


def project_bytes(raw: bytes, relative: str, remap: JobRemap, member: str) -> bytes:
    """Give a JSON file of the archive its new job ids.

    Args:
        raw: the bytes in the archive.
        relative: its path in the project folder.
        remap: the new job ids.
        member: its name in the archive, for the error.

    Returns:
        The bytes to write.

    Raises:
        ArchiveDamaged: if it cannot be read (see ``json_values``) or is nested too deep to write again.
    """
    values = json_values(raw, relative, member)
    try:
        if relative.endswith(".jsonl"):
            lines = [json.dumps(remap.value(value), ensure_ascii=False) for value in values]
            return "".join(line + "\n" for line in lines).encode("utf-8")
        return (json.dumps(remap.value(values[0]), ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    except RecursionError as error:
        raise ArchiveDamaged(member) from error


def write_staged(item: tuple[Path, bytes | None]) -> None:
    """Write one prepared file of ``project/`` into the staging folder, flushed (on a thread of the pool).

    The staging folder is the import's own and is removed when the import stops, so a file is written in
    place: no temporary file and no rename per file. The project sees the files only through the moves of
    ``move_in``, once every file is on disk. Creating and flushing a file is a wait of the disk, so a few
    threads overlap it.

    Args:
        item: the file to write (its folder exists) and its bytes; nothing is written when there are none.
    """
    target, data = item
    if data is None:
        return
    with target.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def is_card(relative: str) -> bool:
    """Tell whether a file of the project folder is the card of a version.

    Args:
        relative: its path in the project folder, with ``/``.

    Returns:
        True for ``models/m<N>/card.json``.
    """
    parts = relative.split("/")
    return (
        len(parts) == 3
        and parts[0] == MODELS_FOLDER
        and bool(FOLDER_PATTERN.match(parts[1]))
        and (parts[2] == CARD_FILE)
    )


def check_file(relative: str, data: bytes, member: str, class_ids: ProjectClassIds | None = None) -> None:
    """Refuse a project file the app could not read, or whose records name files outside their folders.

    The image index and the image trash name the stored files of their images and masks by id and extension;
    a card names the files of its model relative to the version folder; what was read of a video names the
    video beside it. All of them become paths, so an
    archive made by hand could otherwise make the app read, export or delete any file. The annotation types
    of ``project.json`` and the tasks of ``tasks.json`` are read as the app reads them, so the import never
    gives a project that fails to open. The name is compared without its case, as Windows and macOS open
    ``CARD.JSON`` for ``card.json``.

    Args:
        relative: its path in the project folder, with ``/``.
        data: the bytes to write.
        member: its name in the archive, for the error.
        class_ids: the class ids by annotation type of the project, to check the label files against.

    Raises:
        ArchiveDamaged: if a file does not have the expected shape, a task id is beyond ``TASK_ID_MAX`` or a
            record, a card or a video names a file elsewhere.
        TypeRequired: if ``project.json`` has no annotation type.
        TypeUnknown: if it has an annotation type this version does not know.
    """
    relative = relative.lower()
    try:
        if relative == PROJECT_FILE:
            check_types(json.loads(data.decode("utf-8")))
        elif relative == TASKS_FILE:
            state = state_of_json(json.loads(data.decode("utf-8")))
            if not all(0 < number <= TASK_ID_MAX for number in (state.next_id, *(t.id for t in state.tasks))):
                raise ValueError(f"task id out of range: {state.next_id}")
        elif relative in (IMAGES_FILE, TRASH_FILE):
            for key, entry in json.loads(data.decode("utf-8"))["images"].items():
                ImageRecord.from_json(str(key), entry)
        elif relative.startswith(f"{LABELS_FOLDER}/"):
            check_label_file(relative, data, class_ids)
        elif is_card(relative):
            artefact = json.loads(data.decode("utf-8")).get("artefact") or {}
            names = list(artefact.get("files") or []) + ([artefact["file"]] if "file" in artefact else [])
            if not all(isinstance(name, str) and safe_name(name) for name in names):
                raise ValueError(f"model file outside its version: {names!r}")
        elif relative.startswith(f"{VIDEOS_FOLDER}/"):
            kept = json.loads(data.decode("utf-8")).get("file", "")
            if not isinstance(kept, str) or "/" in kept or (kept and not safe_name(kept)):
                raise ValueError(f"video file outside its folder: {kept!r}")
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise ArchiveDamaged(member) from error


def check_types(project: object) -> None:
    """Check the annotation types of the content of ``project.json`` as a new project's are checked.

    Args:
        project: the JSON value.

    Raises:
        TypeError: if it is not an object, or its types are not a list of texts.
        TypeRequired: if it has no annotation type.
        TypeUnknown: if it has an annotation type this version does not know.
    """
    if not isinstance(project, dict):
        raise TypeError("project.json is not an object")
    found = project["types"] if "types" in project else project.get(LEGACY_TYPES_KEY, [CLASSIFICATION])
    if not isinstance(found, list) or not all(isinstance(item, str) for item in found):
        raise TypeError("types is not a list of texts")
    clean_types(found)


class ArchiveImport:
    """One import of an archive into a new project.

    Attributes:
        projects: the projects of the workspace.
        archive: the open archive.
        manifest: its manifest, verified.
        written: what was written so far.
        counter: the counts of what was written.
        project_file: the bytes of ``project.json``, written last, once the project has its id and its name.
    """

    def __init__(self, projects: Projects, archive: zipfile.ZipFile, manifest: ArchiveManifest) -> None:
        self.projects = projects
        self.archive = archive
        self.manifest = manifest
        self.written = ImportWritten()
        self.counter = Counter()
        self.project_file = b""

    def project_files(self, staging: Path, progress: Progress, cancelled: Cancelled) -> bool:
        """Write the files of ``project/`` into the staging folder; ``project.json`` is kept for the end.

        Args:
            staging: the staging folder.
            progress: called after each file.
            cancelled: checked between files.

        Returns:
            False when the import was cancelled.
        """
        old_ids, naming = archive_job_ids(self.archive, self.manifest)
        remap = JobRemap(old_ids, lambda: self.projects.workspace.next_id(JOB_COUNTER))
        names = sorted(name for name in self.manifest.files if name.startswith(PROJECT_PREFIX))
        staged = self.staged_files(names, staging, remap, naming)
        for done, _ in enumerate(in_order(write_staged, staged), start=1):
            if cancelled():
                return False
            progress(done, len(names), "project")
        return True

    def staged_files(
        self, names: list[str], staging: Path, remap: JobRemap, naming: set[str]
    ) -> Generator[tuple[Path, bytes | None]]:
        """Prepare the files of ``project/`` one by one; the caller writes them.

        The archive is read, the new job ids are given and the counts are taken on the thread that calls this;
        a file that is not JSON is copied out at once (it can be large), and ``project.json`` is kept; the
        folder of each file is made here. A JSON
        file that names no job id is written as the archive holds it (``archive_job_ids`` read it already).

        Args:
            names: the members of ``project/``, in order.
            staging: the staging folder.
            remap: the new job ids.
            naming: the members whose JSON names a job id.

        Yields:
            The file to write and its bytes; None for a file already copied or kept.
        """
        project_member = PROJECT_PREFIX + PROJECT_FILE
        folders: set[Path] = set()
        class_ids = (
            class_ids_of(read_text_member(self.archive, project_member)) if project_member in names else None
        )
        for member in names:
            relative = member[len(PROJECT_PREFIX) :]
            target = staging / remap.relative(relative)
            if target.parent not in folders:  # each folder is made once, here, before a thread writes in it
                target.parent.mkdir(parents=True, exist_ok=True)
                folders.add(target.parent)
            if not relative.lower().endswith(TEXT_SUFFIXES):
                copy_member(self.archive, member, target)
                yield target, None
                continue
            raw = read_text_member(self.archive, member)
            data = project_bytes(raw, relative, remap, member) if member in naming else raw
            check_file(relative, data, member, class_ids)
            self.counter.see(relative, data)
            if relative == PROJECT_FILE:
                self.project_file = data
                yield target, None
            else:
                yield target, data

    def move_in(self, project_id: str, name: str) -> None:
        """Move the staged files into the folder of the new project, then write its ``project.json``.

        Args:
            project_id: the id of the new project.
            name: its name.
        """
        project_dir = self.projects.path_of(project_id)
        staging = self.written.staging
        for entry in sorted(staging.iterdir()) if staging is not None else []:
            os.replace(entry, project_dir / entry.name)
        project = json.loads(self.project_file.decode("utf-8")) if self.project_file else {}
        project.update(id=project_id, name=name)
        text = json.dumps(project, ensure_ascii=False, indent=2) + "\n"
        write_bytes(project_dir / PROJECT_FILE, text.encode("utf-8"))

    def store_files(self, progress: Progress, cancelled: Cancelled) -> bool:
        """Put the images and masks of the archive into the image store, when it does not hold them.

        Args:
            progress: called after each file.
            cancelled: checked between files.

        Returns:
            False when the import was cancelled.
        """
        store = self.projects.workspace.root / STORE_FOLDER
        names = sorted(name for name in self.manifest.files if name.startswith(IMAGES_PREFIX))
        for done, _ in enumerate(in_order(write_store_file, self.store_items(names, store)), start=1):
            if cancelled():
                return False
            progress(done, len(names), "images")
        return True

    def store_items(self, names: list[str], store: Path) -> Generator[tuple[Path, bytes | None]]:
        """Read the images and masks the store does not hold yet; the caller writes them.

        The folders of the store are listed once rather than each file looked at. A file up to ``HOLD_MAX``
        is read whole here (the archive is read on one thread) and written on a thread of the pool; a larger
        one is copied here a piece at a time. Each file is listed in ``written`` before it is written, so an
        import that stops removes it.

        Args:
            names: the members under ``images/``, in order.
            store: the image store.

        Yields:
            The file to write and its bytes; None for a file the store holds or that was copied already.
        """
        listed: dict[Path, frozenset[str]] = {}
        for member in names:
            target = store_target(store, member)
            if target.name in held(target.parent, listed):
                yield target, None
                continue
            self.written.store_files.append(target)
            if self.archive.getinfo(member).file_size > HOLD_MAX:
                copy_member(self.archive, member, target)
                yield target, None
            else:
                yield target, self.archive.read(member)


def write_store_file(item: tuple[Path, bytes | None]) -> None:
    """Write one image or mask into the store, atomically (on a thread of the pool).

    Args:
        item: the file and its bytes; nothing is written when there are none.
    """
    target, data = item
    if data is not None:
        write_bytes(target, data)


def store_target(store: Path, member: str) -> Path:
    """Give where an image or a mask of the archive goes in the image store.

    Args:
        store: the image store.
        member: its name in the archive (``images/<id><ext>`` or ``images/masks/<id><ext>``).

    Returns:
        ``<store>/<id[:2]>/<id><ext>``, or the same under ``masks/`` for a mask.
    """
    file_name = member.rsplit("/", 1)[1]
    folder = store / MASKS_FOLDER if member.startswith(MASKS_PREFIX) else store
    return folder / file_name[:2] / file_name


def check_room(path: Path, workspace_root: Path, manifest: ArchiveManifest) -> None:
    """Refuse an archive whose files would not fit, before anything is written.

    The sizes are those of the manifest, which ``verify`` compared with the archive: a small archive that
    inflates to more than the disk holds, or to a JSON file too large to read into memory, is refused at
    once instead of filling the disk or the memory halfway through.

    Args:
        path: the ``.zip``.
        workspace_root: the root of the workspace.
        manifest: the verified manifest.

    Raises:
        ArchiveFileTooLarge: if a JSON file of the project is larger than ``TEXT_MAX``.
        DiskSpaceLow: if the drive of the workspace cannot hold the files not in the store yet.
    """
    store = workspace_root / STORE_FOLDER
    needed = 0
    for name, entry in manifest.files.items():
        if name.startswith(PROJECT_PREFIX):
            if name.endswith(TEXT_SUFFIXES) and entry.size > TEXT_MAX:
                raise ArchiveFileTooLarge(name, TEXT_MAX // 1024**2)
            needed += entry.size
        elif name.startswith(IMAGES_PREFIX) and not store_target(store, name).is_file():
            needed += entry.size
    require_free_space(workspace_root, needed)


def missing_weights(project_dir: Path) -> int:
    """Count the versions whose model files are not in the project folder.

    Args:
        project_dir: the project folder.

    Returns:
        How many versions with a card lack a file their card lists.
    """
    models = project_dir / MODELS_FOLDER
    folders = (
        [path for path in models.iterdir() if FOLDER_PATTERN.match(path.name)] if models.is_dir() else []
    )
    return sum(
        1
        for folder in folders
        if (folder / CARD_FILE).is_file()
        and any(not (folder / name).is_file() for name in weight_files(folder))
    )


def missing_images(project_dir: Path, workspace_root: Path) -> tuple[int, int]:
    """Count the images of the project the store holds, and the originals and masks it does not.

    Args:
        project_dir: the project folder.
        workspace_root: the root of the workspace.

    Returns:
        The images present, and the originals and masks missing (counted as an export counts them).
    """
    files, missing = store_files(read_records(project_dir), workspace_root)
    return sum(not item.name.startswith(MASKS_PREFIX) for item in files), missing


def report_of(job: ArchiveImport, project_id: str, name: str) -> ImportReport:
    """Say what an import restored and what it could not.

    Args:
        job: the finished import.
        project_id: the new project.
        name: its name.

    Returns:
        The report.
    """
    project_dir = job.projects.path_of(project_id)
    present, missing = missing_images(project_dir, job.projects.workspace.root)
    restored = {**job.counter.counts, "images": present}
    skipped = {key: int(value) for key, value in (job.manifest.data.get("skipped") or {}).items()}
    skipped["images_missing"] = max(missing - skipped.get(IMAGE_DAMAGED, 0), 0)  # a damaged file is said so
    skipped["weights_missing"] = missing_weights(project_dir)
    renamed = name != str(job.manifest.project.get("name") or "")
    kept = {key: value for key, value in skipped.items() if value}
    return ImportReport(project_id, name, restored, kept, renamed)


def import_archive(
    projects: Projects,
    path: Path,
    progress: Progress,
    cancelled: Cancelled,
    goes_on: Cancelled | None = None,
) -> ImportReport | None:
    """Import an archive as a new project.

    Args:
        projects: the projects of the workspace.
        path: the ``.zip``.
        progress: called with (done, total, phase) after each file; phases ``check``, ``project``, ``images``.
        cancelled: checked between files; when it says True nothing is left (but the images it added to the
            store when ``goes_on`` says True).
        goes_on: tells whether a stop now is followed by another attempt (``JobContext.keeps_files``).

    Returns:
        What was restored and what was not, or None when the import was cancelled.

    Raises:
        FileNotFound: if there is no such file.
        ArchiveInvalid: if it is not a project archive.
        ArchiveFileTooLarge: if a JSON file of it is larger than ``TEXT_MAX``.
        ArchiveNewerFormat: if its format is newer than this version reads.
        ArchiveDamaged: if a file does not match the manifest, or a project file cannot be read as the app
            reads it.
        DiskSpaceLow: if the drive of the workspace cannot hold the files of the archive.
        TypeUnknown: if the project has an annotation type this version does not know.
        AppError: if the imported project cannot be read back (nothing is kept).
    """
    manifest = verify(path, lambda done, total: progress(done, total, "check"), cancelled)
    if manifest is None:
        return None
    root = projects.workspace.root
    check_room(path, root, manifest)
    (root / UPLOAD_FOLDER).mkdir(parents=True, exist_ok=True)
    with open_zip(path) as archive:
        job = ArchiveImport(projects, archive, manifest)
        job.written.staging = Path(tempfile.mkdtemp(dir=root / UPLOAD_FOLDER, prefix=STAGING_PREFIX))
        try:
            finished = job.project_files(job.written.staging, progress, cancelled) and job.store_files(
                progress, cancelled
            )
            report = finish(job) if finished else None
        except BaseException:
            job.written.undo()
            raise
    if report is None:
        job.written.undo(keep_store=goes_on is not None and goes_on())
    return report


def finish(job: ArchiveImport) -> ImportReport:
    """Create the new project from the staged files and read it back.

    Args:
        job: the import, with every file written.

    Returns:
        What was restored and what was not.
    """
    projects = job.projects
    project_id, name = create_project(projects, job.manifest)
    job.written.project_dir = projects.path_of(project_id)
    try:
        projects.mark_busy(project_id, BUSY_REASON)
        job.move_in(project_id, name)
        projects.forget(project_id)  # project.json was written over the one ``create`` wrote
        projects.get(project_id)  # read back as the app reads it
        settle_runs(job.written.project_dir, (), utc_now())  # an older archive may lack runs
        report = report_of(job, project_id, name)
    finally:
        projects.clear_busy(project_id, BUSY_REASON)
    if job.written.staging is not None:
        shutil.rmtree(job.written.staging, ignore_errors=True)  # empty once moved
    return report
