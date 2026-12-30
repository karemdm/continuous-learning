"""Project templates: the classes, the annotation types and the type settings of a project, without its work.

A template is one plain file of the home folder, ``<workspace>/templates/<id>.json``. It keeps what a
repeated inspection starts with: the annotation types, the classes of each type (name, colour, description,
order), the labeling instructions and the settings of each type. It never keeps images, labels, tasks or
versions. Where it overlaps the project file it uses the same keys (``types`` and ``instructions``, and
``name``, ``color``, ``description`` and ``type`` for a class), so a person can read one next to the other.
Class ids are not kept: a project made from a template numbers its classes again.
"""

import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_projects import (
    DamagedFile,
    NameTaken,
    TemplateNameTaken,
    TemplateNotFound,
)
from continuous_learning.core.storage import JsonObject, read_json, utc_now, write_json
from continuous_learning.core.workspace import Workspace
from continuous_learning.projects.classes import COLOR_PATTERN
from continuous_learning.projects.project_models import (
    ANOMALY,
    CLASS_DESCRIPTION_MAX,
    CLASSIFICATION,
    DESCRIPTION_MAX,
    INSTRUCTIONS_MAX,
    NORMAL_COLOR,
    NORMAL_NAME,
    Project,
    ProjectClass,
    classes_of,
    clean_name,
    clean_text,
    clean_types,
    moved_classes,
    name_key,
)

LOGGER = logging.getLogger(__name__)

TEMPLATES_FOLDER = "templates"
TEMPLATE_COUNTER = "template"
FORMAT_VERSION = 1


@dataclass(frozen=True)
class TemplateClass:
    """A class of a template.

    Attributes:
        name: the visible name.
        color: ``#rrggbb``.
        annotation_type: the annotation type it belongs to.
        description: how to label it (optional).
    """

    name: str
    color: str
    annotation_type: str = CLASSIFICATION
    description: str = ""


@dataclass(frozen=True)
class Template:
    """The content of a template file.

    Attributes:
        id: the stable id, ``t0001``, ``t0002``, ...
        name: the visible name, unique among the templates ignoring case.
        description: free text, may be empty.
        types: the annotation type ids, in display order.
        classes: the classes of every type; the order of those of one type is their display order.
        settings: the settings of each annotation type (``{type: {"auto_learn": {"enabled", "every"}}}``).
        created: creation time, ISO 8601 UTC.
        instructions: the labeling instructions of the project (optional).
    """

    id: str
    name: str
    description: str
    types: tuple[str, ...]
    classes: tuple[TemplateClass, ...]
    settings: JsonObject = field(default_factory=dict)
    created: str = ""
    instructions: str = ""


def template_classes(project: Project) -> tuple[TemplateClass, ...]:
    """Take the classes of a project as template classes (types in project order, classes in display order).

    Args:
        project: the project.

    Returns:
        One entry per class, without ids.
    """
    return tuple(
        TemplateClass(item.name, item.color, annotation_type, item.description)
        for annotation_type in project.types
        for item in project.classes_of(annotation_type)
    )


def project_classes(template: Template) -> tuple[tuple[ProjectClass, ...], int]:
    """Number the classes of a template again for a new project.

    The anomaly type always starts with its reserved Normal, as when classes move to it
    (``project_models.moved_classes``): a class named Normal in any case becomes it and goes first, and a
    template without one gets it first.

    Args:
        template: the template (or a draft taken from a project).

    Returns:
        The classes with ids ``c001``, ``c002``, ... (one counter for all types) and the next id number.
    """
    made: list[ProjectClass] = []
    for annotation_type in template.types:
        given = [
            ProjectClass("", item.name, item.color, CLASSIFICATION, item.description)
            for item in classes_of(template.classes, annotation_type)
        ]
        typed = list(moved_classes(given, annotation_type))
        if annotation_type == ANOMALY and not any(item.reserved for item in typed):
            typed.insert(0, ProjectClass("", NORMAL_NAME, NORMAL_COLOR, ANOMALY))
        for item in typed:
            made.append(replace(item, id=f"c{len(made) + 1:03d}"))
    return tuple(made), len(made) + 1


def draft_of(project: Project, settings: JsonObject | None = None) -> Template:
    """Take a project as a template that is not saved (the classes of another project, or what is saved).

    Args:
        project: the project.
        settings: the settings of its types.

    Returns:
        A template with no id and no name of its own.
    """
    return Template(
        "",
        project.name,
        "",
        project.types,
        template_classes(project),
        settings or {},
        "",
        project.instructions,
    )


def clean_classes(classes: Sequence[TemplateClass], types: Sequence[str]) -> tuple[TemplateClass, ...]:
    """Check the classes of a template.

    Args:
        classes: the classes.
        types: the annotation types of the template.

    Returns:
        The classes with clean names, in the same order.

    Raises:
        NameTaken: if two classes of a type have the same name ignoring case.
        ValueError: if a colour is not ``#rrggbb`` or a class belongs to a type the template does not have.
    """
    seen: set[tuple[str, str]] = set()
    checked = []
    for item in classes:
        name = clean_name(item.name)
        key = (item.annotation_type, name_key(name))
        if key in seen:
            raise NameTaken(name)
        if item.annotation_type not in types or not COLOR_PATTERN.fullmatch(item.color):
            raise ValueError("a class needs a type of the template and a #rrggbb colour")
        seen.add(key)
        description = clean_text(item.description, CLASS_DESCRIPTION_MAX)
        checked.append(TemplateClass(name, item.color.lower(), item.annotation_type, description))
    return tuple(checked)


def to_json(template: Template) -> JsonObject:
    """Turn a template into the content of its file.

    Args:
        template: the template.

    Returns:
        The JSON object, with ``format_version``.
    """
    classes: list[JsonObject] = []
    for item in template.classes:
        entry: JsonObject = {"name": item.name, "color": item.color}
        if item.annotation_type != CLASSIFICATION:
            entry["type"] = item.annotation_type
        if item.description:
            entry["description"] = item.description
        classes.append(entry)
    data: JsonObject = {
        "format_version": FORMAT_VERSION,
        "id": template.id,
        "name": template.name,
        "description": template.description,
        "created": template.created,
        "types": list(template.types),
        "classes": classes,
        "settings": template.settings,
    }
    if template.instructions:
        data["instructions"] = template.instructions
    return data


def from_json(data: JsonObject, path: Path) -> Template:
    """Build a template from the content of its file.

    Args:
        data: the JSON object, at the current format version.
        path: the file (named in the error only).

    Returns:
        The template.

    Raises:
        DamagedFile: if a field is missing or has the wrong kind of value.
    """
    try:
        types = tuple(data["types"])
        classes = tuple(
            TemplateClass(
                str(item["name"]),
                str(item["color"]),
                str(item.get("type", CLASSIFICATION)),
                str(item.get("description", "")),
            )
            for item in data["classes"]
        )
        settings = data.get("settings", {})
        if not types or not isinstance(settings, dict) or not all(isinstance(item, str) for item in types):
            raise ValueError("types or settings")
        return Template(
            str(data["id"]),
            clean_name(str(data["name"])),
            str(data.get("description", "")),
            clean_types(types),
            clean_classes(classes, types),
            settings,
            str(data.get("created", "")),
            clean_text(str(data.get("instructions", "")), INSTRUCTIONS_MAX),
        )
    except (KeyError, TypeError, ValueError, AppError) as error:
        raise DamagedFile(path) from error


class Templates:
    """The templates of an open workspace; thread-safe, one file each.

    Attributes:
        workspace: the workspace that owns the folder and the id counter.
    """

    def __init__(self, workspace: Workspace) -> None:
        self.workspace = workspace
        self._guard = threading.RLock()

    @property
    def folder(self) -> Path:
        """The folder that holds the templates.

        Returns:
            ``<workspace>/templates``.
        """
        return self.workspace.root / TEMPLATES_FOLDER

    def _highest_number(self) -> int:
        """Find the highest template number named by a file of the folder, readable or not.

        Returns:
            The number, 0 when there is no file; a new id above it never names an existing template.
        """
        numbers = [0]
        for path in self.folder.glob("t[0-9][0-9][0-9][0-9]*.json") if self.folder.is_dir() else []:
            if path.stem[1:].isdigit():
                numbers.append(int(path.stem[1:]))
        return max(numbers)

    def list_templates(self) -> list[Template]:
        """List the templates by name; a file that cannot be read is skipped (and logged).

        Returns:
            The readable templates, ordered by name ignoring case.
        """
        found = []
        if self.folder.is_dir():
            for path in sorted(self.folder.glob("t*.json")):
                try:
                    found.append(self._read(path))
                except AppError as error:
                    LOGGER.warning("skipped the template file %s: %s", path.name, error.code)
        return sorted(found, key=lambda item: name_key(item.name))

    def get(self, template_id: str) -> Template:
        """Read a template.

        Args:
            template_id: the template id.

        Returns:
            The template.

        Raises:
            TemplateNotFound: if there is no readable template with the id.
        """
        path = self._path_of(template_id)
        if path is None or not path.is_file():
            raise TemplateNotFound(template_id)
        try:
            return self._read(path)
        except AppError as error:
            raise TemplateNotFound(template_id) from error

    def save(self, name: str, description: str, project: Project, settings: JsonObject) -> Template:
        """Save the classes, the annotation types and the type settings of a project as a template.

        Args:
            name: the name; unique among the templates ignoring case.
            description: free text, optional.
            project: the project it is taken from.
            settings: the settings of the types of the project.

        Returns:
            The new template.

        Raises:
            NameEmpty: if the name is empty.
            NameTooLong: if the name is too long.
            TextTooLong: if the description is too long.
            TemplateNameTaken: if another template has the name.
        """
        clean = clean_name(name)
        text = clean_text(description, DESCRIPTION_MAX)
        with self._guard:
            if any(name_key(item.name) == name_key(clean) for item in self.list_templates()):
                raise TemplateNameTaken(clean)
            number = self.workspace.next_id(TEMPLATE_COUNTER, self._highest_number())
            template = Template(
                f"t{number:04d}",
                clean,
                text,
                project.types,
                template_classes(project),
                settings,
                utc_now(),
                project.instructions,
            )
            write_json(self.folder / f"{template.id}.json", to_json(template))
        return template

    def delete(self, template_id: str) -> None:
        """Delete a template file (projects made from it stay as they are).

        Args:
            template_id: the template id.

        Raises:
            TemplateNotFound: if there is no such file.
        """
        path = self._path_of(template_id)
        with self._guard:
            if path is None or not path.is_file():
                raise TemplateNotFound(template_id)
            path.unlink()

    def _path_of(self, template_id: str) -> Path | None:
        """Give the file of a template id; an id that is not of the form ``t0001`` has none (no path tricks).

        Args:
            template_id: the id.

        Returns:
            The file, or None.
        """
        valid = template_id.startswith("t") and template_id[1:].isdigit() and template_id.isascii()
        return self.folder / f"{template_id}.json" if valid else None

    @staticmethod
    def _read(path: Path) -> Template:
        """Read one file.

        Args:
            path: the file.

        Returns:
            The template.
        """
        return from_json(read_json(path, FORMAT_VERSION), path)
