"""Classes of a project: stable ids, unique names, colours from a fixed palette and a display order.

The classes live inside ``project.json`` (``classes`` is the display order), so every change goes through
``Projects.update`` and runs under the lock of the project. Class ids (``c001``, ``c002``, ...) come from the
counter ``next_class`` of the project and are never reused, so renaming, recolouring and reordering never
break
a label that points to a class.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import partial

from continuous_learning.errors import (
    ClassInUse,
    ClassNotFound,
    InvalidClassOrder,
    InvalidColor,
    NameTaken,
    ProjectBusy,
)
from continuous_learning.projects import Project, ProjectClass, Projects, clean_name, name_key

# The 12 class colours of docs/UX.md 5.4: chosen to be seen on grey industrial images and to stay apart under
# colour-vision deficiency by a wide spread of lightness (tests/rules/test_contrast.py measures both).
# Assigned
# in order and reused when all are taken; a class also has a number and a shape code, never colour alone.
# Classes created before this palette keep their stored colour; only new classes take these.
PALETTE: tuple[str, ...] = (
    "#1f5fbf",
    "#f2a900",
    "#00a37a",
    "#d9480f",
    "#e377c2",
    "#6fc3ff",
    "#f5e663",
    "#3b1f8f",
    "#8c1c4f",
    "#8fd9c8",
    "#6b7a1a",
    "#b06fe0",
)
COLOR_PATTERN = re.compile(r"^#[0-9a-fA-F]{6}$")

# Number of labels of a class: (project id, class id) -> count. The label store replaces the default.
LabelCounter = Callable[[str, str], int]


def no_labels(project_id: str, class_id: str) -> int:
    """Count the labels of a class when there is no label store yet.

    Args:
        project_id: the project id.
        class_id: the class id.

    Returns:
        Always 0.
    """
    return 0


def clean_color(value: str) -> str:
    """Validate a colour.

    Args:
        value: the colour as ``#rrggbb``.

    Returns:
        The colour in lower case.

    Raises:
        InvalidColor: if it is not ``#rrggbb``.
    """
    if not COLOR_PATTERN.match(value):
        raise InvalidColor(value)
    return value.lower()


def next_color(classes: Sequence[ProjectClass]) -> str:
    """Pick the colour of a new class: the first palette colour not used, else the palette in rotation.

    Args:
        classes: the current classes.

    Returns:
        A colour of the palette.
    """
    used = {c.color for c in classes}
    for color in PALETTE:
        if color not in used:
            return color
    return PALETTE[len(classes) % len(PALETTE)]


def find(project: Project, class_id: str) -> ProjectClass:
    """Find a class of a project.

    Args:
        project: the project.
        class_id: the class id.

    Returns:
        The class.

    Raises:
        ClassNotFound: if the project has no such class.
    """
    for item in project.classes:
        if item.id == class_id:
            return item
    raise ClassNotFound(project.id, class_id)


def ensure_unused_name(project: Project, name: str, ignore: str | None = None) -> None:
    """Check that no other class of the project has the name, ignoring case and Unicode form.

    Args:
        project: the project.
        name: the trimmed name.
        ignore: a class id that may keep the name (the one being renamed).

    Raises:
        NameTaken: if another class has it.
    """
    wanted = name_key(name)
    if any(c.id != ignore and name_key(c.name) == wanted for c in project.classes):
        raise NameTaken(name)


def swap(project: Project, new: ProjectClass) -> Project:
    """Replace the class with the same id as ``new``.

    Args:
        project: the project.
        new: the new version of one of its classes.

    Returns:
        The project with that class replaced, in the same position.
    """
    return replace(project, classes=tuple(new if c.id == new.id else c for c in project.classes))


class Classes:
    """The classes of the projects of a workspace.

    Attributes:
        projects: the project store the classes are saved through.
        count_labels: gives the number of labels of a class; a class with labels cannot be deleted.
    """

    def __init__(self, projects: Projects, count_labels: LabelCounter = no_labels) -> None:
        self.projects = projects
        self.count_labels = count_labels

    def add(self, project_id: str, name: str, color: str | None = None) -> ProjectClass:
        """Add a class at the end of the list.

        Args:
            project_id: the project id.
            name: the name; unique in the project ignoring case.
            color: ``#rrggbb``; None takes the next colour of the palette.

        Returns:
            The new class.

        Raises:
            ProjectNotFound: if there is no such project.
            NameEmpty: if the name is empty.
            NameTooLong: if the name is too long.
            NameTaken: if another class has the name.
            InvalidColor: if the colour is not ``#rrggbb``.
        """
        clean = clean_name(name)
        chosen = clean_color(color) if color is not None else None
        project = self.projects.update(project_id, partial(self._with_new, clean, chosen))
        return project.classes[-1]

    def rename(self, project_id: str, class_id: str, name: str) -> ProjectClass:
        """Rename a class; its id stays the same.

        Args:
            project_id: the project id.
            class_id: the class id.
            name: the new name; unique in the project ignoring case.

        Returns:
            The updated class.

        Raises:
            ProjectNotFound: if there is no such project.
            ClassNotFound: if there is no such class.
            NameEmpty: if the name is empty.
            NameTooLong: if the name is too long.
            NameTaken: if another class has the name.
        """
        clean = clean_name(name)
        project = self.projects.update(project_id, partial(self._renamed, class_id, clean))
        return find(project, class_id)

    def recolor(self, project_id: str, class_id: str, color: str) -> ProjectClass:
        """Change the colour of a class.

        Args:
            project_id: the project id.
            class_id: the class id.
            color: ``#rrggbb``.

        Returns:
            The updated class.

        Raises:
            ProjectNotFound: if there is no such project.
            ClassNotFound: if there is no such class.
            InvalidColor: if the colour is not ``#rrggbb``.
        """
        clean = clean_color(color)
        project = self.projects.update(project_id, partial(self._recolored, class_id, clean))
        return find(project, class_id)

    def edit(
        self, project_id: str, class_id: str, name: str | None = None, color: str | None = None
    ) -> ProjectClass:
        """Change the name and/or the colour of a class in one write.

        Both values are validated before anything is written, so a bad one changes nothing.

        Args:
            project_id: the project id.
            class_id: the class id.
            name: the new name, or None to keep it.
            color: the new ``#rrggbb`` colour, or None to keep it.

        Returns:
            The updated class.

        Raises:
            ProjectNotFound: if there is no such project.
            ClassNotFound: if there is no such class.
            NameEmpty: if the name is empty.
            NameTooLong: if the name is too long.
            NameTaken: if another class has the name.
            InvalidColor: if the colour is not ``#rrggbb``.
        """
        clean = None if name is None else clean_name(name)
        chosen = None if color is None else clean_color(color)
        project = self.projects.update(project_id, partial(self._edited, class_id, clean, chosen))
        return find(project, class_id)

    def reorder(self, project_id: str, order: Sequence[str]) -> tuple[ProjectClass, ...]:
        """Set the display order of the classes.

        Args:
            project_id: the project id.
            order: every class id of the project, exactly once, in the new order.

        Returns:
            The classes in the new order.

        Raises:
            ProjectNotFound: if there is no such project.
            InvalidClassOrder: if ``order`` is not a permutation of the class ids.
        """
        return self.projects.update(project_id, partial(self._reordered, tuple(order))).classes

    def delete(self, project_id: str, class_id: str) -> None:
        """Delete a class. Its id is not given to another class.

        Args:
            project_id: the project id.
            class_id: the class id.

        Raises:
            ProjectNotFound: if there is no such project.
            ClassNotFound: if there is no such class.
            ProjectBusy: if a job is using the project.
            ClassInUse: if the class has labels.
        """
        self.projects.update(project_id, partial(self._without, class_id))

    @staticmethod
    def _with_new(name: str, color: str | None, project: Project) -> Project:
        """Append a class.

        Args:
            name: the trimmed name.
            color: a valid colour, or None for the next palette colour.
            project: the current project.

        Returns:
            The project with the new class last.

        Raises:
            NameTaken: if another class has the name.
        """
        ensure_unused_name(project, name)
        item = ProjectClass(f"c{project.next_class:03d}", name, color or next_color(project.classes))
        return replace(project, classes=(*project.classes, item), next_class=project.next_class + 1)

    @staticmethod
    def _renamed(class_id: str, name: str, project: Project) -> Project:
        """Change the name of a class.

        Args:
            class_id: the class id.
            name: the trimmed name.
            project: the current project.

        Returns:
            The project with the class renamed.

        Raises:
            ClassNotFound: if there is no such class.
            NameTaken: if another class has the name.
        """
        item = find(project, class_id)
        ensure_unused_name(project, name, ignore=class_id)
        return swap(project, replace(item, name=name))

    @staticmethod
    def _recolored(class_id: str, color: str, project: Project) -> Project:
        """Change the colour of a class.

        Args:
            class_id: the class id.
            color: a valid colour.
            project: the current project.

        Returns:
            The project with the class recoloured.

        Raises:
            ClassNotFound: if there is no such class.
        """
        return swap(project, replace(find(project, class_id), color=color))

    @staticmethod
    def _edited(class_id: str, name: str | None, color: str | None, project: Project) -> Project:
        """Change the name and/or the colour of a class.

        Args:
            class_id: the class id.
            name: the trimmed name, or None to keep it.
            color: a valid colour, or None to keep it.
            project: the current project.

        Returns:
            The project with the class changed.

        Raises:
            ClassNotFound: if there is no such class.
            NameTaken: if another class has the name.
        """
        item = find(project, class_id)
        if name is not None:
            ensure_unused_name(project, name, ignore=class_id)
        changed = replace(
            item,
            name=item.name if name is None else name,
            color=item.color if color is None else color,
        )
        return swap(project, changed)

    @staticmethod
    def _reordered(order: tuple[str, ...], project: Project) -> Project:
        """Put the classes in a new order.

        Args:
            order: the class ids in the new order.
            project: the current project.

        Returns:
            The project with the classes reordered.

        Raises:
            InvalidClassOrder: if ``order`` is not a permutation of the class ids.
        """
        by_id = {c.id: c for c in project.classes}
        if len(order) != len(by_id) or set(order) != set(by_id):
            raise InvalidClassOrder(project.id)
        return replace(project, classes=tuple(by_id[class_id] for class_id in order))

    def _without(self, class_id: str, project: Project) -> Project:
        """Remove a class when it is free to go.

        Args:
            class_id: the class id.
            project: the current project.

        Returns:
            The project without the class.

        Raises:
            ClassNotFound: if there is no such class.
            ProjectBusy: if a job is using the project.
            ClassInUse: if the class has labels.
        """
        item = find(project, class_id)
        reason = self.projects.busy_reason(project.id)
        if reason is not None:
            raise ProjectBusy(project.name, reason, project.id)
        count = self.count_labels(project.id, class_id)
        if count:
            raise ClassInUse(item.name, count)
        return replace(project, classes=tuple(c for c in project.classes if c.id != class_id))
