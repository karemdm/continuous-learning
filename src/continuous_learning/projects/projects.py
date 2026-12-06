"""Projects: a folder ``projects/<id>/`` with a ``project.json``, listed, renamed and deleted by id.

The id (``p0001``, ``p0002``, ...) comes from a counter of the workspace, so it never changes when the project
is renamed and is never given to another project, not even after a delete. Names are unique ignoring case.
Every change of a project runs under the lock of that project; a delete is refused while the project is marked
busy (the job queue marks a project while a job uses it) and moves the folder to ``trash/``, not removing it.

A project is a dataset (its images are shared) with one or more **annotation types**. An annotation type id is
the name of its functionality (``classification``, ``detection``, ``segmentation``, ``anomaly``), so a
project has at most one annotation type of each kind. Classes
belong to an annotation type; class ids come from one counter of the project, so a class id names one class of
one annotation type.

On disk (``project.json``) ``types`` is the list of annotation type ids and ``classes`` the list of every
class, where a class without ``type`` belongs to ``classification`` (every class written by format 1). The
first versions wrote the types as ``tasks`` (always ``["classification"]``): that key is read as ``types`` and
never written again (a *task* is a package of images added together, planned). A file is written as format 2
only when it holds something an older version would misread (any list of types other than ``classification``
alone); a project with only classification is written as format 1, which the released versions read (they
take a missing ``tasks`` as classification), so nothing is ever migrated for that.

Up to v0.4.1 segmentation was two annotation types, ``instance_segmentation`` and ``semantic_segmentation``; a
project that still names one is migrated on disk the first time it is read (``segmentation_merge.py``).
"""

import os
import threading
import unicodedata
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from continuous_learning.core.errors import (
    AppError,
    DamagedFile,
    InvalidName,
    LastType,
    NameEmpty,
    NameTaken,
    NameTooLong,
    ProjectBusy,
    ProjectNotFound,
    TypeExists,
    TypeNotAvailable,
    TypeNotFound,
    TypeRequired,
    WriteFailed,
)
from continuous_learning.core.storage import JsonObject, Migration, read_json, write_json
from continuous_learning.core.workspace import Workspace, now_iso
from continuous_learning.projects.segmentation_merge import migrate, needs_merge

FORMAT_VERSION = 2
LEGACY_VERSION = 1  # written while the project has only the classification type (readable by older versions)
# Where the first versions kept the annotation types: read, never written (a task is a package of images)
LEGACY_TYPES_KEY = "tasks"
PROJECTS_FOLDER = "projects"
TRASH_FOLDER = "trash"
PROJECT_FILE = "project.json"
PROJECT_COUNTER = "project"
NAME_MAX = 80
# Unicode categories a name cannot have: control (Cc), invisible format such as text direction and zero width
# (Cf), surrogates (Cs), line and paragraph separators (Zl, Zp).
FORBIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})
DESCRIPTION_MAX = 500
CLASSIFICATION = "classification"
DETECTION = "detection"
ANOMALY = "anomaly"
# One annotation type of polygons and masks, one object each; instance or semantic is the output of the model
# (the same id as ``segmentation_merge.SEGMENTATION``)
SEGMENTATION = "segmentation"
# The classes an anomaly type starts with: the reserved **Normal** (the images that look right; fixed name, it
# cannot be renamed or deleted and is always first) and a first defect class. Every class but Normal means
# "abnormal". Colours are two of the palette of ``classes.py``.
NORMAL_NAME = "Normal"
NORMAL_COLOR = "#00a37a"
DEFECT_NAME = "Defect"
DEFECT_COLOR = "#d9480f"
# Every annotation type kind the data model knows (the functionalities of docs/models), in display order. An
# annotation type id is its kind: a project has at most one annotation type of each.
KNOWN_TYPES: tuple[str, ...] = (
    CLASSIFICATION,
    DETECTION,
    SEGMENTATION,
    ANOMALY,
)
# The annotation types that can be added to a project now; the others give ``type_not_available``.
AVAILABLE_TYPES: tuple[str, ...] = (
    CLASSIFICATION,
    DETECTION,
    SEGMENTATION,
    ANOMALY,
)


@dataclass(frozen=True)
class ProjectClass:
    """A class (label category) of a project.

    Attributes:
        id: the stable id, ``c001``, ``c002``, ...; never reused inside the project.
        name: the visible name, unique in its annotation type ignoring case.
        color: ``#rrggbb``.
        annotation_type: the annotation type the class belongs to.
    """

    id: str
    name: str
    color: str
    annotation_type: str = CLASSIFICATION

    @property
    def reserved(self) -> bool:
        """Tell whether this is the reserved Normal class of an anomaly type (its name is fixed and unique).

        Returns:
            True for the Normal class of the anomaly type.
        """
        return self.annotation_type == ANOMALY and self.name == NORMAL_NAME


@dataclass(frozen=True)
class Project:
    """The content of a ``project.json``.

    Attributes:
        id: the stable id, ``p0001``, ``p0002``, ...
        name: the visible name, unique in the workspace ignoring case.
        description: free text, may be empty.
        types: the annotation type ids of the project, in display order (at least one).
        created: creation time, ISO 8601 UTC.
        updated: time of the last change, ISO 8601 UTC.
        classes: the classes of every annotation type; the order of the classes of one type is their display
            order.
        next_class: the number of the next class id; only grows and is shared by the annotation types.
    """

    id: str
    name: str
    description: str
    types: tuple[str, ...]
    created: str
    updated: str
    classes: tuple[ProjectClass, ...] = ()
    next_class: int = 1

    def classes_of(self, annotation_type: str) -> tuple[ProjectClass, ...]:
        """Give the classes of one annotation type.

        Args:
            annotation_type: the annotation type id.

        Returns:
            The classes of the annotation type in display order (empty for an annotation type the project does
            not have).
        """
        return tuple(item for item in self.classes if item.annotation_type == annotation_type)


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


def clean_types(types: Sequence[str]) -> tuple[str, ...]:
    """Validate the annotation types of a new project.

    Args:
        types: the annotation type ids asked for; a repeated id counts once.

    Returns:
        The annotation type ids, without repeats, in the order given.

    Raises:
        TypeRequired: if no annotation type is given.
        TypeNotAvailable: if an annotation type is not available yet (or is not an annotation type at all).
    """
    chosen = tuple(dict.fromkeys(types))
    if not chosen:
        raise TypeRequired
    for annotation_type in chosen:
        ensure_available(annotation_type)
    return chosen


def ensure_available(annotation_type: str) -> None:
    """Check that an annotation type can be added to a project now.

    Args:
        annotation_type: the annotation type id.

    Raises:
        TypeNotAvailable: if it is not in ``AVAILABLE_TYPES``.
    """
    if annotation_type not in AVAILABLE_TYPES:
        raise TypeNotAvailable(annotation_type, ", ".join(AVAILABLE_TYPES))


def require_type(project: Project, annotation_type: str) -> None:
    """Check that a project has an annotation type.

    Args:
        project: the project.
        annotation_type: the annotation type id.

    Raises:
        TypeNotFound: if the project does not have it.
    """
    if annotation_type not in project.types:
        raise TypeNotFound(annotation_type)


def default_type(project: Project) -> str:
    """Give the annotation type a request without ``type`` means.

    Args:
        project: the project.

    Returns:
        ``classification`` when the project has it, else the first annotation type of the project.
    """
    return CLASSIFICATION if CLASSIFICATION in project.types else project.types[0]


def with_type(annotation_type: str, project: Project) -> Project:
    """Add an annotation type at the end of the annotation types of a project.

    Args:
        annotation_type: the annotation type id.
        project: the current project.

    Returns:
        The project with the annotation type.

    Raises:
        TypeExists: if the project already has it.
    """
    if annotation_type in project.types:
        raise TypeExists(annotation_type)
    return seeded(replace(project, types=(*project.types, annotation_type)), annotation_type)


def seeded(project: Project, annotation_type: str) -> Project:
    """Give a new annotation type the classes it starts with (only the anomaly type has any).

    Args:
        project: the project that just got the annotation type.
        annotation_type: the annotation type id.

    Returns:
        The project with Normal and Defect added for the anomaly type, unchanged for the others.
    """
    if annotation_type != ANOMALY:
        return project
    first = project.next_class
    added = (
        ProjectClass(f"c{first:03d}", NORMAL_NAME, NORMAL_COLOR, ANOMALY),
        ProjectClass(f"c{first + 1:03d}", DEFECT_NAME, DEFECT_COLOR, ANOMALY),
    )
    return replace(project, classes=(*project.classes, *added), next_class=first + len(added))


def class_json(item: ProjectClass) -> JsonObject:
    """Turn a class into its JSON shape.

    Args:
        item: the class.

    Returns:
        ``{id, name, color}``, plus ``type`` when it is not ``classification`` (the shape of format 1).
    """
    data: JsonObject = {"id": item.id, "name": item.name, "color": item.color}
    if item.annotation_type != CLASSIFICATION:
        data["type"] = item.annotation_type
    return data


def written_version(project: Project) -> int:
    """Give the format version a project is written with.

    Args:
        project: the project.

    Returns:
        ``LEGACY_VERSION`` while the project has only the classification type (the released versions read
        it as they always did), else ``FORMAT_VERSION``, which older versions refuse instead of misreading.
    """
    return LEGACY_VERSION if project.types == (CLASSIFICATION,) else FORMAT_VERSION


def same_shape(data: JsonObject) -> JsonObject:
    """Bring a ``project.json`` of format 1 to format 2: the shape is the same, nothing changes.

    Args:
        data: the content of format 1.

    Returns:
        The same content.
    """
    return data


MIGRATIONS: dict[int, Migration] = {LEGACY_VERSION: same_shape}


def to_json(project: Project) -> JsonObject:
    """Turn a project into the content of its file.

    Args:
        project: the project.

    Returns:
        The JSON object, with ``format_version`` (see ``written_version``).
    """
    return {
        "format_version": written_version(project),
        "id": project.id,
        "name": project.name,
        "description": project.description,
        "types": list(project.types),
        "created": project.created,
        "updated": project.updated,
        "classes": [class_json(c) for c in project.classes],
        "next_class": project.next_class,
    }


def from_json(data: JsonObject) -> Project:
    """Build a project from the content of its file.

    The types are read from ``types``; a file of format 1 written before that name has them in ``tasks``
    (always ``["classification"]``), which is read the same way and never written again.

    Args:
        data: the JSON object, already at the current format version.

    Returns:
        The project.

    Raises:
        ValueError: if the list of annotation types is empty, repeats a type or has something other than
            texts.
    """
    classes = tuple(
        ProjectClass(c["id"], c["name"], c["color"], str(c.get("type", CLASSIFICATION)))
        for c in data.get("classes", [])
    )
    found = data["types"] if "types" in data else data.get(LEGACY_TYPES_KEY, [CLASSIFICATION])
    types = tuple(found)
    if (
        not types
        or len(set(types)) != len(types)
        or not all(isinstance(annotation_type, str) for annotation_type in types)
    ):
        raise ValueError("a project needs a list of distinct annotation type ids")
    return Project(
        id=data["id"],
        name=data["name"],
        description=data.get("description", ""),
        types=types,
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
        self._busy_sources: list[Callable[[str], Sequence[str]]] = []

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

    def create(
        self,
        name: str,
        description: str = "",
        annotation_type: str = CLASSIFICATION,
        *,
        types: Sequence[str] | None = None,
    ) -> Project:
        """Create a project.

        Args:
            name: the name; unique ignoring case.
            description: free text, optional.
            annotation_type: the one type of the project, used when ``types`` is None.
            types: the annotation types of the project, in display order; only ``AVAILABLE_TYPES``.

        Returns:
            The new project.

        Raises:
            TypeRequired: if ``types`` is empty.
            TypeNotAvailable: if an annotation type is not implemented yet.
            NameEmpty: if the name is empty.
            NameTooLong: if the name or the description is too long.
            NameTaken: if another project has the name.
        """
        chosen = clean_types((annotation_type,) if types is None else types)
        clean = clean_name(name)
        text = clean_description(description)
        with self._registry:
            self._ensure_free(clean, ignore=None)
            project_id = f"p{self.workspace.next_id(PROJECT_COUNTER):04d}"
            stamp = now_iso()
            project = Project(project_id, clean, text, chosen, stamp, stamp)
            for each in chosen:
                project = seeded(project, each)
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
            data = read_json(path, FORMAT_VERSION, MIGRATIONS)
            if needs_merge(data):
                data = self._merge_segmentation(project_id)
            return from_json(data)
        except (KeyError, TypeError, ValueError) as error:
            raise DamagedFile(path) from error

    def _merge_segmentation(self, project_id: str) -> JsonObject:
        """Migrate a project of the old segmentation types to ``segmentation``, under its lock.

        Args:
            project_id: the project id.

        Returns:
            The content of its ``project.json``, migrated and written (or as another thread already wrote it).
        """
        path = self.path_of(project_id) / PROJECT_FILE
        with self.lock(project_id):
            data = read_json(path, FORMAT_VERSION, MIGRATIONS)
            if not needs_merge(data):
                return data
            merged = migrate(self.path_of(project_id), data)
            write_json(path, {**merged, "format_version": FORMAT_VERSION})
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

    def add_type(self, project_id: str, annotation_type: str) -> Project:
        """Add an annotation type to a project (last in the display order).

        It has no classes, except the anomaly type, which starts with Normal and Defect.

        Args:
            project_id: the project id.
            annotation_type: the annotation type id.

        Returns:
            The updated project.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotAvailable: if the annotation type is not available yet.
            TypeExists: if the project already has the annotation type.
        """
        ensure_available(annotation_type)
        return self.update(project_id, partial(with_type, annotation_type))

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

    def add_busy_source(self, source: Callable[[str], Sequence[str]]) -> None:
        """Register a function that tells what else uses a project (the job queue: queued and running jobs).

        Args:
            source: called with the project id; returns the reasons, empty when it is free.
        """
        self._busy_sources.append(source)

    def busy_reason(self, project_id: str) -> str | None:
        """Tell why a project is busy.

        Args:
            project_id: the project id.

        Returns:
            The reasons (the marks and the registered sources) joined by a comma, or None when the project
            is free.
        """
        with self._registry:
            found = set(self._busy.get(project_id, {}))
        for source in self._busy_sources:
            found.update(source(project_id))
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
            The project without the annotation type.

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
        for project in self.scan().projects:
            if project.id != ignore and name_key(project.name) == wanted:
                raise NameTaken(name)

    def _write(self, project: Project) -> None:
        """Write the ``project.json`` of a project.

        Args:
            project: the project.
        """
        write_json(self.path_of(project.id) / PROJECT_FILE, to_json(project))
