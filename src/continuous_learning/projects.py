"""Projects: a folder ``projects/<id>/`` with a ``project.json``, listed, renamed and deleted by id.

The id (``p0001``, ``p0002``, ...) comes from a counter of the workspace, so it never changes when the project
is renamed and is never given to another project, not even after a delete. Names are unique ignoring case.
Every change of a project runs under the lock of that project; a delete is refused while the project is marked
busy (the job queue marks a project while a job uses it) and moves the folder to ``trash/``, not removing it.
"""

import os
import threading
import unicodedata
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

from continuous_learning.errors import (
    AppError,
    DamagedFile,
    InvalidName,
    NameEmpty,
    NameTaken,
    NameTooLong,
    ProjectBusy,
    ProjectNotFound,
    TaskNotAvailable,
    WriteFailed,
)
from continuous_learning.storage import JsonObject, read_json, write_json
from continuous_learning.workspace import Workspace, now_iso

FORMAT_VERSION = 1
PROJECTS_FOLDER = "projects"
TRASH_FOLDER = "trash"
PROJECT_FILE = "project.json"
PROJECT_COUNTER = "project"
NAME_MAX = 80
# Unicode categories a name cannot have: control (Cc), invisible format such as text direction and zero width
# (Cf), surrogates (Cs), line and paragraph separators (Zl, Zp).
FORBIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})
DESCRIPTION_MAX = 500
AVAILABLE_TASKS: tuple[str, ...] = ("classification",)


@dataclass(frozen=True)
class ProjectClass:
    """A class (label category) of a project.

    Attributes:
        id: the stable id, ``c001``, ``c002``, ...; never reused inside the project.
        name: the visible name, unique in the project ignoring case.
        color: ``#rrggbb``.
    """

    id: str
    name: str
    color: str


@dataclass(frozen=True)
class Project:
    """The content of a ``project.json``.

    Attributes:
        id: the stable id, ``p0001``, ``p0002``, ...
        name: the visible name, unique in the workspace ignoring case.
        description: free text, may be empty.
        tasks: the tasks of the project (only ``classification`` for now).
        created: creation time, ISO 8601 UTC.
        updated: time of the last change, ISO 8601 UTC.
        classes: the classes, in display order.
        next_class: the number of the next class id; only grows.
    """

    id: str
    name: str
    description: str
    tasks: tuple[str, ...]
    created: str
    updated: str
    classes: tuple[ProjectClass, ...] = ()
    next_class: int = 1


@dataclass(frozen=True)
class DamagedProject:
    """A folder under ``projects/`` that could not be read as a project.

    Attributes:
        id: the name of the folder.
        code: the error code of the reason: ``damaged_file`` (also for a folder without ``project.json``) or
            ``unsupported_format_version``.
    """

    id: str
    code: str


@dataclass(frozen=True)
class ProjectListing:
    """The result of scanning the projects folder: the good projects and, apart, the unreadable ones.

    Attributes:
        projects: the readable projects ordered by id.
        damaged: the folders that could not be read, ordered by id.
    """

    projects: list[Project] = field(default_factory=list)
    damaged: list[DamagedProject] = field(default_factory=list)


def name_key(text: str) -> str:
    """Give the key used to compare names: Unicode NFC, then case-folded.

    Args:
        text: a name.

    Returns:
        The key; two names are the same name when their keys are equal ("Ação" typed with composed or with
        combining characters, "AÇÃO", "ação").
    """
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).casefold())


def clean_name(text: str) -> str:
    """Validate a name (of a project or a class).

    Args:
        text: the name as typed.

    Returns:
        The name in Unicode NFC without spaces at the ends.

    Raises:
        NameEmpty: if nothing is left after trimming.
        NameTooLong: if it has more than ``NAME_MAX`` characters.
        InvalidName: if it has a control character, a text-direction or other invisible format character, or
            is only dots (``.`` or ``..``, which cannot be a folder name).
    """
    name = unicodedata.normalize("NFC", text).strip()
    if not name:
        raise NameEmpty
    if len(name) > NAME_MAX:
        raise NameTooLong(len(name), NAME_MAX)
    for char in name:
        if unicodedata.category(char) in FORBIDDEN_CATEGORIES:
            raise InvalidName(f"U+{ord(char):04X}")
    if not name.strip("."):
        raise InvalidName(name)
    return name


def clean_description(text: str) -> str:
    """Validate a project description.

    Args:
        text: the description as typed.

    Returns:
        The description without spaces at the ends.

    Raises:
        NameTooLong: if it has more than ``DESCRIPTION_MAX`` characters.
    """
    description = text.strip()
    if len(description) > DESCRIPTION_MAX:
        raise NameTooLong(len(description), DESCRIPTION_MAX)
    return description


def to_json(project: Project) -> JsonObject:
    """Turn a project into the content of its file.

    Args:
        project: the project.

    Returns:
        The JSON object, with ``format_version``.
    """
    return {
        "format_version": FORMAT_VERSION,
        "id": project.id,
        "name": project.name,
        "description": project.description,
        "tasks": list(project.tasks),
        "created": project.created,
        "updated": project.updated,
        "classes": [{"id": c.id, "name": c.name, "color": c.color} for c in project.classes],
        "next_class": project.next_class,
    }


def from_json(data: JsonObject) -> Project:
    """Build a project from the content of its file.

    Args:
        data: the JSON object, already at the current format version.

    Returns:
        The project.
    """
    classes = tuple(ProjectClass(c["id"], c["name"], c["color"]) for c in data.get("classes", []))
    return Project(
        id=data["id"],
        name=data["name"],
        description=data.get("description", ""),
        tasks=tuple(data.get("tasks", AVAILABLE_TASKS)),
        created=data["created"],
        updated=str(data.get("updated", data["created"])),
        classes=classes,
        next_class=int(data.get("next_class", len(classes) + 1)),
    )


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
        """
        return self.folder / project_id

    def create(self, name: str, description: str = "", task: str = "classification") -> Project:
        """Create a project.

        Args:
            name: the name; unique ignoring case.
            description: free text, optional.
            task: the task of the project; only ``classification`` is available now.

        Returns:
            The new project.

        Raises:
            TaskNotAvailable: if the task is not implemented yet.
            NameEmpty: if the name is empty.
            NameTooLong: if the name or the description is too long.
            NameTaken: if another project has the name.
        """
        if task not in AVAILABLE_TASKS:
            raise TaskNotAvailable(task, ", ".join(AVAILABLE_TASKS))
        clean = clean_name(name)
        text = clean_description(description)
        with self._registry:
            self._ensure_free(clean, ignore=None)
            project_id = f"p{self.workspace.next_id(PROJECT_COUNTER):04d}"
            stamp = now_iso()
            project = Project(project_id, clean, text, (task,), stamp, stamp)
            self._write(project)
        return project

    def list_projects(self) -> list[Project]:
        """List all projects.

        Returns:
            The projects ordered by id (so by creation).

        Raises:
            AppError: if a ``project.json`` cannot be read (use ``scan`` to list around damaged ones).
        """
        if not self.folder.is_dir():
            return []
        return [self.get(path.name) for path in sorted(self.folder.iterdir()) if path.is_dir()]

    def scan(self) -> ProjectListing:
        """List the projects that can be read and, apart, the folders that cannot.

        A damaged ``project.json``, a newer format version or a folder without ``project.json`` never breaks
        the listing.

        Returns:
            The good projects and the damaged folders, both ordered by id.
        """
        listing = ProjectListing()
        if not self.folder.is_dir():
            return listing
        for path in sorted(self.folder.iterdir()):
            if not path.is_dir():
                continue
            try:
                listing.projects.append(self.get(path.name))
            except ProjectNotFound:
                listing.damaged.append(DamagedProject(path.name, DamagedFile(path).code))
            except AppError as error:
                listing.damaged.append(DamagedProject(path.name, error.code))
        return listing

    def get(self, project_id: str) -> Project:
        """Read a project.

        Args:
            project_id: the project id.

        Returns:
            The project.

        Raises:
            ProjectNotFound: if there is no such project.
            DamagedFile: if its ``project.json`` cannot be read or has not the expected shape.
        """
        path = self.path_of(project_id) / PROJECT_FILE
        if not path.is_file():
            raise ProjectNotFound(project_id)
        try:
            return from_json(read_json(path, FORMAT_VERSION))
        except (KeyError, TypeError, ValueError) as error:
            raise DamagedFile(path) from error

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
            NameTooLong: if the name or the description is too long.
            NameTaken: if another project has the name.
        """
        clean = None if name is None else clean_name(name)
        text = None if description is None else clean_description(description)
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

    def rename(self, project_id: str, name: str) -> Project:
        """Change the name of a project; its id stays the same.

        Args:
            project_id: the project id.
            name: the new name; unique ignoring case (changing only the case of its own name is allowed).

        Returns:
            The updated project.

        Raises:
            ProjectNotFound: if there is no such project.
            NameEmpty: if the name is empty.
            NameTooLong: if the name is too long.
            NameTaken: if another project has the name.
        """
        clean = clean_name(name)
        with self._registry:
            self._ensure_free(clean, ignore=project_id)
            return self.update(project_id, lambda project: replace(project, name=clean))

    def set_description(self, project_id: str, description: str) -> Project:
        """Change the description of a project.

        Args:
            project_id: the project id.
            description: the new text; may be empty.

        Returns:
            The updated project.

        Raises:
            ProjectNotFound: if there is no such project.
            NameTooLong: if the description is too long.
        """
        text = clean_description(description)
        return self.update(project_id, lambda project: replace(project, description=text))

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
            project = replace(change(self.get(project_id)), updated=now_iso())
            self._write(project)
            return project

    def delete(self, project_id: str) -> Path:
        """Delete a project by moving its folder to ``trash/``, where it can be recovered by hand.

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
            project = self.get(project_id)
            reason = self.busy_reason(project_id)
            if reason is not None:
                raise ProjectBusy(project.name, reason, project_id)
            stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
            target = self.workspace.root / TRASH_FOLDER / f"{project_id}-{stamp}"
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.replace(self.path_of(project_id), target)
            except PermissionError as error:
                raise WriteFailed(self.path_of(project_id)) from error
            return target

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

    def busy_reason(self, project_id: str) -> str | None:
        """Tell why a project is busy.

        Args:
            project_id: the project id.

        Returns:
            The reasons joined by a comma, or None when the project is free.
        """
        with self._registry:
            reasons = self._busy.get(project_id)
            return ", ".join(sorted(reasons)) if reasons else None

    def _ensure_free(self, name: str, ignore: str | None) -> None:
        """Check that no other project has the name, ignoring case.

        Args:
            name: the trimmed name.
            ignore: a project id that may keep the name (the one being renamed).

        Raises:
            NameTaken: if another project has it.
        """
        wanted = name_key(name)
        for project in self.scan().projects:
            if project.id != ignore and name_key(project.name) == wanted:
                raise NameTaken(name)

    def _write(self, project: Project) -> None:
        """Write the ``project.json`` of a project.

        Args:
            project: the project.
        """
        write_json(self.path_of(project.id) / PROJECT_FILE, to_json(project))
