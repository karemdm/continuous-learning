"""Projects: a folder ``projects/<id>/`` with a ``project.json``, listed, edited and deleted by id.

The id (``p0001``, ``p0002``, ...) comes from a counter of the workspace, so it never changes when the project
is renamed and is never given to another project, not even after a delete. Names are unique ignoring case.
Every change of a project runs under the lock of that project; a delete is refused while the project is marked
busy (the job queue marks a project while a job uses it) and moves the folder to ``trash/``, not removing it;
``restore`` moves it back under its own id (the Trash page of the application settings).

A project is a dataset (its images are shared) with one or more **annotation types**. An annotation type id is
the name of its functionality (``classification``, ``detection``, ``segmentation``, ``anomaly``), so a
project has at most one annotation type of each kind. Classes belong to an annotation type; class ids come
from one counter of the project, so a class id names one class of one annotation type.

On disk (``project.json``) ``types`` is the list of annotation type ids and ``classes`` the list of every
class, where a class without ``type`` belongs to ``classification`` (every class written by format 1). The
first versions wrote the types as ``tasks`` (always ``["classification"]``): that key is read as ``types`` and
never written again (a *task* is now a package of images added together, ``tasks.py``). A file is written as
format 2 only when it holds something an older version would misread (any list of types other than
``classification`` alone); a project with only classification is written as format 1, which the released
versions read (they take a missing ``tasks`` as classification), so nothing is ever migrated for that.

Up to v0.4.1 segmentation was two annotation types, ``instance_segmentation`` and ``semantic_segmentation``; a
project that still names one is migrated on disk the first time it is read (``segmentation_merge.py``).
"""

import os
import stat
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager, suppress
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_projects import (
    DamagedFile,
    LastType,
    MultiLabelNeedsClassification,
    NameTaken,
    ProjectBusy,
    ProjectInList,
    ProjectNotFound,
    UnsupportedFormatVersion,
    WriteFailed,
)
from continuous_learning.core.stamp_cache import StampCache, file_stamp
from continuous_learning.core.storage import JsonObject, read_json, utc_now, write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.projects.data_changes import folder_entries, last_data_change
from continuous_learning.projects.data_file_probe import DataFileProbe
from continuous_learning.projects.project_models import (
    CLASSIFICATION,
    DEFECT_NAME,
    DESCRIPTION_MAX,
    FORMAT_VERSION,
    INSTRUCTIONS_MAX,
    MIGRATIONS,
    PROJECT_COUNTER,
    PROJECT_FILE,
    PROJECT_ID_PATTERN,
    PROJECTS_FOLDER,
    TRASH_FOLDER,
    DamagedProject,
    Project,
    ProjectClass,
    ProjectListing,
    clean_name,
    clean_text,
    clean_types,
    ensure_available,
    from_json,
    name_key,
    require_type,
    seeded,
    to_json,
    with_type,
)
from continuous_learning.projects.segmentation_merge import migrate, needs_merge

# The job kinds whose work a busy mark already names: the reason is given once, by the mark.
SAME_REASON: dict[str, str] = {"import_images": "import", "export_dataset": "export"}

# The job kinds that only read the images or their labels: they do not keep images from going to the trash
# (the trash keeps the files), but they do keep them from being deleted for good.
READING_JOBS = frozenset({"curation_health", "curation_label_check"})


class Projects:
    """The projects of an open workspace.

    Attributes:
        workspace: the workspace that owns the folders and the id counter.
    """

    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace
        self._registry = threading.RLock()  # names are unique across projects: create and rename take it
        self._locks: dict[str, threading.RLock] = {}
        self._busy: dict[str, dict[str, int]] = {}
        self._busy_sources: list[Callable[[str], Sequence[str]]] = []
        self._probe = DataFileProbe()
        self._read: StampCache[str, Project] = StampCache()

    @property
    def folder(self) -> Path:
        """The folder that holds all projects.

        Returns:
            ``<workspace>/projects``.
        """
        return self.workspace.root / PROJECTS_FOLDER

    def path_of(self, project_id: str) -> Path:
        """Give the folder of a project.

        Args:
            project_id: the project id.

        Returns:
            ``<workspace>/projects/<id>``.

        Raises:
            ProjectNotFound: if the id has not the form of a project id (``PROJECT_ID_PATTERN``), so no other
                spelling of a folder can name a project or leave the projects folder.
        """
        if not PROJECT_ID_PATTERN.fullmatch(project_id):
            raise ProjectNotFound(project_id)
        return self.folder / project_id

    def create(
        self,
        name: str,
        description: str = "",
        *,
        types: Sequence[str] = (CLASSIFICATION,),
        defect_name: str = DEFECT_NAME,
        classes: tuple[ProjectClass, ...] | None = None,
        next_class: int = 1,
        multi_label: bool = False,
    ) -> Project:
        """Create a project.

        Args:
            name: the name; unique ignoring case.
            description: free text, optional.
            types: the annotation types of the project, in display order; only ``KNOWN_TYPES``.
            defect_name: the name of the first defect class of an anomaly type.
            classes: the classes it starts with, from a template (none: only what the types start with).
            next_class: the number of the next class id when ``classes`` is given.
            multi_label: True to let an image of the classification type have several classes.

        Returns:
            The new project.

        Raises:
            TypeRequired: if ``types`` is empty.
            TypeUnknown: if the app does not know an annotation type.
            NameEmpty: if the name is empty.
            NameTooLong: if the name is too long.
            TextTooLong: if the description is too long.
            NameTaken: if another project has the name.
            MultiLabelNeedsClassification: if ``multi_label`` is asked without the classification type.
        """
        chosen = clean_types(types)
        if multi_label and CLASSIFICATION not in chosen:
            raise MultiLabelNeedsClassification()
        clean = clean_name(name)
        text = clean_text(description, DESCRIPTION_MAX)
        with self._registry:
            self._ensure_free(clean, ignore=None)
            project_id = f"p{self.workspace.next_id(PROJECT_COUNTER, self._highest_number()):04d}"
            stamp = utc_now()
            project = Project(project_id, clean, text, chosen, stamp, stamp, multi_label=multi_label)
            if classes is None:
                for each in chosen:
                    project = seeded(project, each, defect_name)
            else:
                project = replace(project, classes=classes, next_class=next_class)
            self._write(project)
        return project

    def _highest_number(self) -> int:
        """Find the highest project number named by a folder of the list or of the trash.

        Returns:
            The number, 0 when there is no folder; a new id above it never names an existing project.
        """
        numbers = [0]
        for parent in (self.folder, self.workspace.root / TRASH_FOLDER):
            for path in parent.iterdir() if parent.is_dir() else []:
                match = PROJECT_ID_PATTERN.match(path.name)
                if match is not None and path.is_dir():
                    numbers.append(int(match.group()[1:]))
        return max(numbers)

    def list_projects(self) -> list[Project]:
        """List the projects whose ``project.json`` can be read, without probing their data files.

        A folder whose ``project.json`` is missing, damaged or newer is left out (``scan`` lists it apart).

        Returns:
            The projects ordered by id (so by creation).
        """
        found: list[Project] = []
        for path in sorted(self.folder.iterdir()) if self.folder.is_dir() else []:
            if path.is_dir():
                with suppress(AppError):
                    found.append(self.get(path.name))
        return found

    def scan(self) -> ProjectListing:
        """List the projects that can be read and, apart, the folders that cannot.

        A damaged ``project.json``, a newer format version or a folder without ``project.json`` never breaks
        the listing. A project whose ``tasks.json`` or ``images.json`` is not valid JSON is listed as damaged
        too, with the name of that file, since its pages could not be read.

        Returns:
            The good projects and the damaged folders, both ordered by id.
        """
        listing = ProjectListing()
        for name, folder in sorted(folder_entries(self.folder).items()):
            if not folder.is_dir():
                continue
            path = Path(folder.path)
            entries = folder_entries(path)
            try:
                self.path_of(name)
                project = self._read_project(name, entries.get(PROJECT_FILE))
            except ProjectNotFound:
                listing.damaged.append(DamagedProject(name, DamagedFile(path).code))
                continue
            except AppError as error:
                listing.damaged.append(DamagedProject(name, error.code))
                continue
            broken = self._probe.first_damaged(path, entries)
            if broken is None:
                listing.projects.append(self._later_update(project, entries))
            else:
                listing.damaged.append(DamagedProject(name, "damaged_file", broken))
        return listing

    def with_data_changes(self, project: Project) -> Project:
        """Give a project whose ``updated`` is the later of its edit and the last write of its data.

        Importing, labeling or removing images write the data files of the folder and not
        ``project.json``; the lists show this time as "Updated". Nothing is written.

        Args:
            project: the project as ``get`` read it.

        Returns:
            The same project with the later time as ``updated``.
        """
        return self._later_update(project, folder_entries(self.path_of(project.id)))

    @staticmethod
    def _later_update(project: Project, entries: dict[str, os.DirEntry[str]]) -> Project:
        """Give the project with ``updated`` moved to the last data change, when that is later.

        Args:
            project: the project.
            entries: the entries of its folder (``folder_entries``).

        Returns:
            The project, changed or not.
        """
        changed = last_data_change(entries)
        return replace(project, updated=changed) if changed and changed > project.updated else project

    def get(self, project_id: str) -> Project:
        """Read a project; the file is parsed again only when its stamp changed since the last read or write.

        Args:
            project_id: the project id.

        Returns:
            The project.

        Raises:
            ProjectNotFound: if there is no such project.
            DamagedFile: if its ``project.json`` cannot be read or has not the expected shape.
        """
        path = self.path_of(project_id) / PROJECT_FILE
        try:
            info = path.stat()
        except OSError:
            info = None
        return self._read_project(project_id, info)

    def _read_project(self, project_id: str, info: os.stat_result | os.DirEntry[str] | None) -> Project:
        """Read a project whose ``project.json`` was already looked up; parse it only when its stamp changed.

        Args:
            project_id: the project id (already checked by ``path_of``).
            info: the ``stat`` of its ``project.json``, or its directory entry; None when it is missing.

        Returns:
            The project.

        Raises:
            ProjectNotFound: if the file is missing or not a regular file.
            DamagedFile: if it cannot be read or has not the expected shape.
        """
        try:
            info = info.stat() if isinstance(info, os.DirEntry) else info
        except OSError:
            info = None
        if info is None or not stat.S_ISREG(info.st_mode):
            raise ProjectNotFound(project_id)
        path = self.path_of(project_id) / PROJECT_FILE
        stamp = file_stamp(info)
        kept = self._read.get(project_id, stamp)
        if kept is not None:
            return kept
        token = self._read.token()
        try:
            data = read_json(path, FORMAT_VERSION, MIGRATIONS, backup=True)
            if needs_merge(data):
                data = self._merge_segmentation(project_id)
            project = from_json(data)
        except (KeyError, TypeError, ValueError) as error:
            raise DamagedFile(path) from error
        self._read.put_read(project_id, stamp, token, project)
        return project

    def _merge_segmentation(self, project_id: str) -> JsonObject:
        """Migrate a project of the old segmentation types to ``segmentation``, under its lock.

        Args:
            project_id: the project id.

        Returns:
            The content of its ``project.json``, migrated and written (or as another thread already wrote it).
        """
        path = self.path_of(project_id) / PROJECT_FILE
        with self.lock(project_id):
            data = read_json(path, FORMAT_VERSION, MIGRATIONS, backup=True)
            if not needs_merge(data):
                return data
            merged = migrate(self.path_of(project_id), data)
            write_json(path, {**merged, "format_version": FORMAT_VERSION}, backup=True)
            self.forget(project_id)
            return merged

    def edit(self, project_id: str, name: str | None = None, description: str | None = None) -> Project:
        """Change the name and/or the description of a project in one write.

        Both values are validated before anything is written, so a bad one changes nothing.

        Args:
            project_id: the project id.
            name: the new name, or None to keep it.
            description: the new description, or None to keep it.

        Returns:
            The updated project.

        Raises:
            ProjectNotFound: if there is no such project.
            NameEmpty: if the name is empty.
            NameTooLong: if the name is too long.
            TextTooLong: if the description is too long.
            NameTaken: if another project has the name.
        """
        clean = None if name is None else clean_name(name)
        text = None if description is None else clean_text(description, DESCRIPTION_MAX)
        with self._registry:
            if clean is not None:
                self._ensure_free(clean, ignore=project_id)
            return self.update(
                project_id,
                lambda project: replace(
                    project,
                    name=project.name if clean is None else clean,
                    description=project.description if text is None else text,
                ),
            )

    def instruct(self, project_id: str, instructions: str) -> Project:
        """Set the labeling instructions of a project (an empty text clears them).

        Args:
            project_id: the project id.
            instructions: the text, at most ``INSTRUCTIONS_MAX`` characters.

        Returns:
            The updated project.

        Raises:
            ProjectNotFound: if there is no such project.
            TextTooLong: if the text is too long.
        """
        text = clean_text(instructions, INSTRUCTIONS_MAX)
        return self.update(project_id, lambda project: replace(project, instructions=text))

    def update(self, project_id: str, change: Callable[[Project], Project]) -> Project:
        """Read, change and write a project under its lock.

        Args:
            project_id: the project id.
            change: receives the current project and returns the new one (it must keep the id).

        Returns:
            The project as written, with a new ``updated`` time.

        Raises:
            ProjectNotFound: if there is no such project.
            AppError: whatever ``change`` raises; nothing is written then.
        """
        with self.lock(project_id):
            project = replace(change(self.get(project_id)), updated=utc_now())
            self._write(project)
            return project

    def add_type(self, project_id: str, annotation_type: str, defect_name: str = DEFECT_NAME) -> Project:
        """Add an annotation type to a project (last in the display order).

        It has no classes, except the anomaly type, which starts with Normal and Defect.

        Args:
            project_id: the project id.
            annotation_type: the annotation type id.
            defect_name: the name of the first defect class of an anomaly type.

        Returns:
            The updated project.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeUnknown: if the app does not know the annotation type.
            TypeExists: if the project already has the annotation type.
        """
        ensure_available(annotation_type)
        return self.update(project_id, partial(with_type, annotation_type, defect_name=defect_name))

    def remove_type(self, project_id: str, annotation_type: str) -> Project:
        """Remove an annotation type and its classes from ``project.json`` (labels: the label store).

        Args:
            project_id: the project id.
            annotation_type: the annotation type id.

        Returns:
            The updated project.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            LastType: if it is the only annotation type of the project.
            ProjectBusy: if a job is using the project.
        """
        return self.update(project_id, partial(self._without_type, annotation_type))

    def delete(self, project_id: str) -> Path:
        """Delete a project by moving its folder to ``trash/``, from where ``restore`` can bring it back.

        Args:
            project_id: the project id.

        Returns:
            The folder in the trash.

        Raises:
            ProjectNotFound: if there is no such project.
            ProjectBusy: if the project is marked busy.
            WriteFailed: if another program keeps the folder open.
        """
        with self._registry, self.lock(project_id):
            try:
                name = self.get(project_id).name
            except (DamagedFile, UnsupportedFormatVersion):  # a damaged project can still go to the trash
                name = project_id
            reason = self.busy_reason(project_id)
            if reason is not None:
                raise ProjectBusy(name, reason, project_id)
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
            target = self.workspace.root / TRASH_FOLDER / f"{project_id}-{stamp}"
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.replace(self.path_of(project_id), target)
            except PermissionError as error:
                raise WriteFailed(self.path_of(project_id)) from error
            finally:
                self.forget(project_id)
            return target

    def restore(self, source: Path, project_id: str, name: str | None = None) -> str:
        """Move a project folder from the trash back to the list, under its own id.

        Args:
            source: the folder in the trash.
            project_id: the id the folder had in the list.
            name: the name to restore it under, or None for the name it had (a project whose file cannot be
                read keeps its id as name).

        Returns:
            The name of the project (its id when its file cannot be read: it is listed as damaged then).

        Raises:
            ProjectInList: if a project with the id is in the list again.
            NameEmpty: if ``name`` is empty.
            NameTooLong: if ``name`` is too long.
            NameTaken: if another project has the name (its own, or ``name``).
            WriteFailed: if another program keeps the folder open.
        """
        chosen = None if name is None else clean_name(name)
        with self._registry, self.lock(project_id):
            target = self.path_of(project_id)
            if target.exists():
                raise ProjectInList(project_id)
            try:
                stored: str | None = from_json(
                    read_json(source / PROJECT_FILE, FORMAT_VERSION, MIGRATIONS)
                ).name
            except (DamagedFile, UnsupportedFormatVersion, KeyError, TypeError, ValueError, OSError):
                stored = None
            kept = project_id if stored is None else (chosen or stored)
            if stored is not None:
                self._ensure_free(kept, ignore=None)
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.replace(source, target)
            except PermissionError as error:
                raise WriteFailed(source) from error
            finally:
                self.forget(project_id)
            if stored is not None and kept != stored:
                self.update(project_id, lambda project: replace(project, name=kept))
            return kept

    def forget(self, project_id: str) -> None:
        """Drop the copy in memory of a project file, after its folder was written, moved or removed.

        Args:
            project_id: the project id.
        """
        self._read.drop(project_id)

    @contextmanager
    def lock(self, project_id: str) -> Iterator[None]:
        """Hold the lock of one project (re-entrant, per process).

        Args:
            project_id: the project id.

        Yields:
            Nothing; the lock is held inside the ``with`` block.
        """
        with self._registry:
            guard = self._locks.setdefault(project_id, threading.RLock())
        with guard:
            yield

    def mark_busy(self, project_id: str, reason: str) -> None:
        """Mark a project as used (the job queue calls it when a job starts); deletes are refused meanwhile.

        Calls add up: the project stays busy until each mark has its ``clear_busy``.

        Args:
            project_id: the project id.
            reason: what uses it, for the message (for example ``job j12``); may repeat.
        """
        with self._registry:
            reasons = self._busy.setdefault(project_id, {})
            reasons[reason] = reasons.get(reason, 0) + 1

    @contextmanager
    def busy(self, project_id: str, reason: str) -> Iterator[None]:
        """Mark a project as used for the length of a ``with`` block (``mark_busy``, then ``clear_busy``).

        Args:
            project_id: the project id.
            reason: what uses it, for the message.

        Yields:
            Nothing; the project is busy inside the ``with`` block.
        """
        self.mark_busy(project_id, reason)
        try:
            yield
        finally:
            self.clear_busy(project_id, reason)

    def clear_busy(self, project_id: str, reason: str) -> None:
        """Undo one ``mark_busy``. Clearing a mark that is not there does nothing.

        Args:
            project_id: the project id.
            reason: the same text given to ``mark_busy``.
        """
        with self._registry:
            reasons = self._busy.get(project_id, {})
            if reason in reasons:
                reasons[reason] -= 1
                if reasons[reason] <= 0:
                    del reasons[reason]
            if not reasons:
                self._busy.pop(project_id, None)

    def add_busy_source(self, source: Callable[[str], Sequence[str]]) -> None:
        """Register a function that tells what else uses a project (the job queue: queued and running jobs).

        Args:
            source: called with the project id; returns the reasons, empty when it is free.
        """
        self._busy_sources.append(source)

    def busy_reason(self, project_id: str, reading_ok: bool = False) -> str | None:
        """Tell why a project is busy.

        Args:
            project_id: the project id.
            reading_ok: leave out the jobs that only read the images (``READING_JOBS``), when the files stay.

        Returns:
            The reasons (the marks and the registered sources) joined by a comma, each once, or None when the
            project is free; a job kind that a mark already names (``import_images`` for ``import``) is
            given by the mark's name.
        """
        with self._registry:
            found = set(self._busy.get(project_id, {}))
        for source in self._busy_sources:
            found.update(
                SAME_REASON.get(reason, reason)
                for reason in source(project_id)
                if not (reading_ok and reason in READING_JOBS)
            )
        return ", ".join(sorted(found)) if found else None

    def check_removable(self, project: Project, annotation_type: str) -> None:
        """Check that an annotation type can leave a project.

        Args:
            project: the current project.
            annotation_type: the annotation type id.

        Raises:
            TypeNotFound: if the project does not have the annotation type.
            LastType: if it is the only annotation type of the project.
            ProjectBusy: if a job is using the project.
        """
        require_type(project, annotation_type)
        if len(project.types) == 1:
            raise LastType(annotation_type)
        reason = self.busy_reason(project.id)
        if reason is not None:
            raise ProjectBusy(project.name, reason, project.id)

    def _without_type(self, annotation_type: str, project: Project) -> Project:
        """Remove an annotation type and its classes when it can go.

        Args:
            annotation_type: the annotation type id.
            project: the current project.

        Returns:
            The project without the annotation type (``multi_label`` off without the classification type).

        Raises:
            TypeNotFound: if the project does not have the annotation type.
            LastType: if it is the only annotation type of the project.
            ProjectBusy: if a job is using the project.
        """
        self.check_removable(project, annotation_type)
        return replace(
            project,
            types=tuple(item for item in project.types if item != annotation_type),
            classes=tuple(item for item in project.classes if item.annotation_type != annotation_type),
            multi_label=project.multi_label and annotation_type != CLASSIFICATION,
        )

    def _ensure_free(self, name: str, ignore: str | None) -> None:
        """Check that no other project has the name, ignoring case.

        Args:
            name: the trimmed name.
            ignore: a project id that may keep the name (the one being renamed).

        Raises:
            NameTaken: if another project has it.
        """
        wanted = name_key(name)
        for project in self.list_projects():
            if project.id != ignore and name_key(project.name) == wanted:
                raise NameTaken(name)

    def _write(self, project: Project) -> None:
        """Write the ``project.json`` of a project.

        Args:
            project: the project.
        """
        path = self.path_of(project.id) / PROJECT_FILE
        write_json(path, to_json(project), backup=True)
        self._read.put_written(project.id, file_stamp(path.stat()), project)
