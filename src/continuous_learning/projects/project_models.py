"""The models of a project: classes, annotation types, names and the JSON of a project file."""

import re
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_projects import (
    HiddenCharacter,
    InvalidName,
    NameEmpty,
    NameTooLong,
    TextTooLong,
    TypeExists,
    TypeNotFound,
    TypeRequired,
    TypeUnknown,
)
from continuous_learning.core.storage import JsonObject, Migration, identity_migration

FORMAT_VERSION = 2

LEGACY_VERSION = 1  # written while the project has only the classification type (readable by older versions)

# Where the first versions kept the annotation types: read, never written (a task is a package of images)
LEGACY_TYPES_KEY = "tasks"

PROJECTS_FOLDER = "projects"

TRASH_FOLDER = "trash"

PROJECT_FILE = "project.json"

PROJECT_COUNTER = "project"

# The form of a project id: ``p`` and the counter, at least four digits (``p0001``); nothing else is one.
PROJECT_ID_PATTERN = re.compile(r"p[0-9]{4,}")

NAME_MAX = 80

# Unicode categories a name cannot have: control (Cc), invisible format such as text direction and zero width
# (Cf), surrogates (Cs), line and paragraph separators (Zl, Zp).
FORBIDDEN_CATEGORIES = frozenset({"Cc", "Cf", "Cs", "Zl", "Zp"})
LINE_BREAKS = frozenset("\n\r\t")  # the control characters a free text of several lines may keep

DESCRIPTION_MAX = 500
CLASS_DESCRIPTION_MAX = 300  # the description of a class: how to label it, shown as a hint
INSTRUCTIONS_MAX = 5000  # the labeling instructions of a project

CLASSIFICATION = "classification"

DETECTION = "detection"

ANOMALY = "anomaly"

# One annotation type of polygons and masks, one object each; instance or semantic is the output of the model
SEGMENTATION = "segmentation"
OBJECT_ID_PREFIX = "o"  # the ids of the boxes, polygons and masks of a label: ``o1``, ``o2``, ...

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


@dataclass(frozen=True)
class ProjectClass:
    """A class (label category) of a project.

    Attributes:
        id: the stable id, ``c001``, ``c002``, ...; never reused inside the project.
        name: the visible name, unique in its annotation type ignoring case.
        color: ``#rrggbb``.
        annotation_type: the annotation type the class belongs to.
        description: how to label it (optional), shown where the class is picked.
        source_number: its number in the YOLO dataset it was imported from (its place in the names file), so
            a YOLO export writes the same number; None for a class that did not come from one.
    """

    id: str
    name: str
    color: str
    annotation_type: str = CLASSIFICATION
    description: str = ""
    source_number: int | None = None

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
        instructions: the labeling instructions (optional), shown from Label.
        multi_label: True when an image of the classification type can have several classes (or none of them);
            False keeps one class per image.
        source_names: pairs of an annotation type and the class names of the YOLO dataset its classes were
            imported from, by number (a YOLO export names the numbers no class has with them).
    """

    id: str
    name: str
    description: str
    types: tuple[str, ...]
    created: str
    updated: str
    classes: tuple[ProjectClass, ...] = ()
    next_class: int = 1
    instructions: str = ""
    multi_label: bool = False
    source_names: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def classes_of(self, annotation_type: str) -> tuple[ProjectClass, ...]:
        """Give the classes of one annotation type.

        Args:
            annotation_type: the annotation type id.

        Returns:
            The classes of the annotation type in display order (empty for an annotation type the project does
            not have).
        """
        return classes_of(self.classes, annotation_type)

    def source_names_of(self, annotation_type: str) -> tuple[str, ...]:
        """Give the class names of the YOLO dataset the classes of an annotation type were imported from.

        Args:
            annotation_type: the annotation type id.

        Returns:
            The names by number, empty when its classes did not come from a YOLO dataset with a names file.
        """
        return next((names for key, names in self.source_names if key == annotation_type), ())


@dataclass(frozen=True)
class DamagedProject:
    """A folder under ``projects/`` that could not be read as a project.

    Attributes:
        id: the name of the folder.
        code: the error code of the reason: ``damaged_file`` (also for a folder without ``project.json``) or
            ``unsupported_format_version``.
        file: the name of the file that cannot be read (``project.json``, ``tasks.json`` or ``images.json``).
    """

    id: str
    code: str
    file: str = PROJECT_FILE


@dataclass(frozen=True)
class ProjectListing:
    """The result of scanning the projects folder: the good projects and, apart, the unreadable ones.

    Attributes:
        projects: the readable projects ordered by id.
        damaged: the folders that could not be read, ordered by id.
    """

    projects: list[Project] = field(default_factory=list)
    damaged: list[DamagedProject] = field(default_factory=list)


class Typed(Protocol):
    """A class of a project or of a template: it belongs to one annotation type."""

    @property
    def annotation_type(self) -> str:
        """The annotation type id."""
        ...


def classes_of[C: Typed](classes: Iterable[C], annotation_type: str) -> tuple[C, ...]:
    """Give the classes of one annotation type.

    Args:
        classes: the classes of every type, each type's in display order.
        annotation_type: the annotation type id.

    Returns:
        The classes of the annotation type in display order (empty for a type none of them has).
    """
    return tuple(item for item in classes if item.annotation_type == annotation_type)


def next_object_id(taken: set[str]) -> str:
    """Give the next free id of a box, polygon or mask of a label.

    Args:
        taken: the ids already used in the label.

    Returns:
        ``o<n>`` with ``n`` one more than the largest number taken.
    """
    numbers = [int(item[1:]) for item in taken if item.startswith(OBJECT_ID_PREFIX) and item[1:].isdigit()]
    return f"{OBJECT_ID_PREFIX}{max(numbers, default=0) + 1}"


def name_key(text: str) -> str:
    """Give the key used to compare names: Unicode NFC, case-folded, then NFC again.

    Args:
        text: a name.

    Returns:
        The key; two names are the same name when their keys are equal ("Ação" typed with composed or with
        combining characters, "AÇÃO", "ação"). Case folding can undo the composition, hence the second NFC.
    """
    return unicodedata.normalize("NFC", unicodedata.normalize("NFC", text).casefold())


def is_hidden(char: str) -> bool:
    """Tell whether a character is a control, text-direction or other invisible format character.

    Args:
        char: one character.

    Returns:
        True when a name cannot have it.
    """
    return unicodedata.category(char) in FORBIDDEN_CATEGORIES


def refuse_hidden(name: str) -> None:
    """Refuse a name with a control character or a text-direction or other invisible format character.

    Such a character makes two names look the same, or shows a name in another order than it is stored.

    Args:
        name: the name of a tag, a view or a region, or a note (a project, class or task name goes through
            ``checked_name``, which also refuses dots).

    Raises:
        HiddenCharacter: naming the first such character (``U+202E``).
    """
    for char in name:
        if is_hidden(char):
            raise HiddenCharacter(f"U+{ord(char):04X}")


def checked_name(
    text: str, limit: int, empty: Callable[[], AppError], too_long: Callable[[int, int], AppError]
) -> str:
    """Validate a name with the errors of what it names.

    Args:
        text: the name as typed.
        limit: the most characters it may have.
        empty: builds the error for a name with nothing left after trimming.
        too_long: builds the error for a name longer than ``limit`` (from its length and the limit).

    Returns:
        The name in Unicode NFC without spaces at the ends.

    Raises:
        AppError: ``empty()`` or ``too_long(length, limit)``.
        InvalidName: if it has a control character, a text-direction or other invisible format character, or
            is only dots (``.`` or ``..``, which cannot be a folder name).
    """
    name = unicodedata.normalize("NFC", text).strip()
    if not name:
        raise empty()
    if len(name) > limit:
        raise too_long(len(name), limit)
    for char in name:
        if is_hidden(char):
            raise InvalidName(f"U+{ord(char):04X}")
    if not name.strip("."):
        raise InvalidName(name)
    return name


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
    return checked_name(text, NAME_MAX, NameEmpty, NameTooLong)


def clean_text(text: str, limit: int) -> str:
    """Validate a free text (the labeling instructions, the description of a class).

    Args:
        text: the text as typed.
        limit: the most characters it may have.

    Returns:
        The text without spaces at the ends.

    Raises:
        TextTooLong: if it has more than ``limit`` characters.
        HiddenCharacter: if it has a control (other than a line break or a tab), text-direction or other
            invisible character, as a name cannot.
    """
    clean = text.strip()
    if len(clean) > limit:
        raise TextTooLong(len(clean), limit)
    refuse_hidden("".join(char for char in clean if char not in LINE_BREAKS))
    return clean


def clean_types(types: Sequence[str]) -> tuple[str, ...]:
    """Validate the annotation types of a new project.

    Args:
        types: the annotation type ids asked for; a repeated id counts once.

    Returns:
        The annotation type ids, without repeats, in the order given.

    Raises:
        TypeRequired: if no annotation type is given.
        TypeUnknown: if an annotation type is none of ``KNOWN_TYPES``.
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
        TypeUnknown: if it is not in ``KNOWN_TYPES``.
    """
    if annotation_type not in KNOWN_TYPES:
        raise TypeUnknown(annotation_type, ", ".join(KNOWN_TYPES))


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


def with_type(annotation_type: str, project: Project, defect_name: str = DEFECT_NAME) -> Project:
    """Add an annotation type at the end of the annotation types of a project.

    Args:
        annotation_type: the annotation type id.
        project: the current project.
        defect_name: the name of the first defect class of the anomaly type.

    Returns:
        The project with the annotation type.

    Raises:
        TypeExists: if the project already has it.
    """
    if annotation_type in project.types:
        raise TypeExists(annotation_type)
    names = tuple(pair for pair in project.source_names if pair[0] != annotation_type)
    added = replace(project, types=(*project.types, annotation_type), source_names=names)
    return seeded(added, annotation_type, defect_name)


def seeded(project: Project, annotation_type: str, defect_name: str = DEFECT_NAME) -> Project:
    """Give a new annotation type the classes it starts with (only the anomaly type has any).

    Args:
        project: the project that just got the annotation type.
        annotation_type: the annotation type id.
        defect_name: the name of the first defect class (the app gives it in the language of the person).

    Returns:
        The project with Normal and Defect added for the anomaly type, unchanged for the others.
    """
    if annotation_type != ANOMALY:
        return project
    first = project.next_class
    added = (
        ProjectClass(f"c{first:03d}", NORMAL_NAME, NORMAL_COLOR, ANOMALY),
        ProjectClass(f"c{first + 1:03d}", defect_name, DEFECT_COLOR, ANOMALY),
    )
    return replace(project, classes=(*project.classes, *added), next_class=first + len(added))


def moved_classes(classes: Sequence[ProjectClass], annotation_type: str) -> tuple[ProjectClass, ...]:
    """Give classes to another annotation type, in the same order.

    The reserved Normal of an anomaly type is the application's, not the person's: it stays behind. A class
    named Normal (any case) that arrives in the anomaly type becomes its reserved Normal and goes first.

    Args:
        classes: the classes of the annotation type that changes.
        annotation_type: the new annotation type id.

    Returns:
        The classes with the new annotation type.
    """
    kept = [replace(item, annotation_type=annotation_type) for item in classes if not item.reserved]
    if annotation_type != ANOMALY:
        return tuple(kept)
    key = name_key(NORMAL_NAME)
    normal = [replace(item, name=NORMAL_NAME) for item in kept if name_key(item.name) == key]
    return (*normal, *(item for item in kept if name_key(item.name) != key))


def changed_type(old: str, new: str, project: Project, defect_name: str = DEFECT_NAME) -> Project:
    """Put an annotation type in the place of another one, with the same classes.

    Args:
        old: the annotation type the project has.
        new: the annotation type that takes its place (in the same position of the display order).
        project: the current project.
        defect_name: the name of the first defect class when the anomaly type arrives with no class.

    Returns:
        The project with the new annotation type. The anomaly type gets its reserved Normal first when no
        class is called Normal, and Normal and a defect class when there was no class at all. Leaving the
        classification type turns ``multi_label`` off.

    Raises:
        TypeNotFound: if the project does not have ``old``.
        TypeExists: if the project already has ``new``.
    """
    require_type(project, old)
    if new in project.types:
        raise TypeExists(new)
    if old == CLASSIFICATION:
        project = replace(project, multi_label=False)  # the setting belongs to the classification type
    moved = moved_classes(project.classes_of(old), new)
    others = tuple(item for item in project.classes if item.annotation_type != old)
    types = tuple(new if item == old else item for item in project.types)
    names = tuple((new if key == old else key, value) for key, value in project.source_names)
    project = replace(project, source_names=names)
    if new == ANOMALY and not moved:
        return seeded(replace(project, types=types, classes=others), ANOMALY, defect_name)
    first = project.next_class
    if new == ANOMALY and not moved[0].reserved:
        normal = ProjectClass(f"c{first:03d}", NORMAL_NAME, NORMAL_COLOR, ANOMALY)
        return replace(project, types=types, classes=(*others, normal, *moved), next_class=first + 1)
    return replace(project, types=types, classes=(*others, *moved))


def class_json(item: ProjectClass) -> JsonObject:
    """Turn a class into its JSON shape.

    Args:
        item: the class.

    Returns:
        ``{id, name, color}``, plus ``type`` when it is not ``classification`` (the shape of format 1),
        ``description`` when it has one and ``source_number`` when it came from a YOLO dataset.
    """
    data: JsonObject = {"id": item.id, "name": item.name, "color": item.color}
    if item.annotation_type != CLASSIFICATION:
        data["type"] = item.annotation_type
    if item.description:
        data["description"] = item.description
    if item.source_number is not None:
        data["source_number"] = item.source_number
    return data


def written_version(project: Project) -> int:
    """Give the format version a project is written with.

    Args:
        project: the project.

    Returns:
        ``LEGACY_VERSION`` while the project has only the classification type with one class per image (the
        released versions read it as they always did), else ``FORMAT_VERSION``, which older versions refuse
        instead of misreading.
    """
    legacy = project.types == (CLASSIFICATION,) and not project.multi_label
    return LEGACY_VERSION if legacy else FORMAT_VERSION


MIGRATIONS: dict[int, Migration] = {LEGACY_VERSION: identity_migration}


def to_json(project: Project) -> JsonObject:
    """Turn a project into the content of its file.

    Args:
        project: the project.

    Returns:
        The JSON object, with ``format_version`` (see ``written_version``); ``instructions`` only when the
        project has some, ``multi_label`` only when it is on, ``source_names`` only for the annotation types
        of the project that have them.
    """
    data: JsonObject = {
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
    if project.instructions:
        data["instructions"] = project.instructions
    if project.multi_label:
        data["multi_label"] = True
    names = {key: list(value) for key, value in project.source_names if key in project.types and value}
    if names:
        data["source_names"] = names
    return data


def read_source_number(value: object) -> int | None:
    """Read the ``source_number`` of a class from its JSON.

    Args:
        value: what the file has (None when the key is missing).

    Returns:
        The number when it is a whole number from 0, else None (a damaged value is dropped, not refused).
    """
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def read_source_names(value: object) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Read the ``source_names`` of a project from its JSON.

    Args:
        value: what the file has (None when the key is missing).

    Returns:
        Pairs of an annotation type and its names; a type whose value is not a list of texts is left out.
    """
    if not isinstance(value, dict):
        return ()
    return tuple(
        (str(key), tuple(names))
        for key, names in value.items()
        if isinstance(names, list) and all(isinstance(name, str) for name in names)
    )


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
        ProjectClass(
            c["id"],
            c["name"],
            c["color"],
            str(c.get("type", CLASSIFICATION)),
            str(c.get("description", "")),
            read_source_number(c.get("source_number")),
        )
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
        instructions=str(data.get("instructions", "")),
        multi_label=data.get("multi_label") is True,
        source_names=read_source_names(data.get("source_names")),
    )
