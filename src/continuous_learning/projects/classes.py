"""Classes of an annotation type of a project: stable ids, unique names, colours and a display order.

Every class belongs to one annotation type of the project (``classification`` when nothing else is said). The
classes live inside ``project.json`` (the order of the classes of one annotation type is their display order),
so every change goes through ``Projects.update`` and runs under the lock of the project. Class ids (``c001``,
``c002``, ...) come from the counter ``next_class`` of the project, shared by its annotation types, and are
never reused, so renaming, recolouring and reordering never break a label that points to a class. Names are
unique inside an annotation type; two annotation types may each have a class called ``Crack``.
"""

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import partial

from continuous_learning.core.errors_labels import InvalidClassOrder, InvalidColor
from continuous_learning.core.errors_projects import (
    ClassInUse,
    ClassNotFound,
    ClassReserved,
    NameTaken,
    ProjectBusy,
)
from continuous_learning.projects.project_models import (
    CLASS_DESCRIPTION_MAX,
    CLASSIFICATION,
    NORMAL_NAME,
    Project,
    ProjectClass,
    clean_name,
    clean_text,
    name_key,
    require_type,
)
from continuous_learning.projects.projects import Projects

# The 24 class colours of docs/UX.md 5.4: chosen to be seen on grey industrial images and to stay apart under
# colour-vision deficiency by a wide spread of lightness (tests/rules/test_contrast.py measures both).
# Assigned in order and reused when all are taken; a class also has a number and a shape code, never colour
# alone.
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
    "#ffbbaa",
    "#774422",
    "#66cc55",
    "#005577",
    "#ff6677",
    "#eeccff",
    "#446644",
    "#8877aa",
    "#cc8844",
    "#bbcc88",
    "#991188",
    "#00eeaa",
)
COLOR_PATTERN = re.compile(r"#[0-9a-fA-F]{6}")

# Number of labels of a class: (project id, class id, annotation type) -> count. The label store replaces the
# default.
LabelCounter = Callable[[str, str, str], int]

# Removes what points at a deleted class, its reference labels and pending suggestions:
# (project id, class id, annotation type) -> how many images changed.
ClassDropper = Callable[[str, str, str], int]


def nothing_to_drop(project_id: str, class_id: str, annotation_type: str) -> int:
    """Drop what points at a class when there is no label store yet.

    Args:
        project_id: the project id.
        class_id: the class id.
        annotation_type: the annotation type of the class.

    Returns:
        Always 0.
    """
    return 0


def no_labels(project_id: str, class_id: str, annotation_type: str) -> int:
    """Count the labels of a class when there is no label store yet.

    Args:
        project_id: the project id.
        class_id: the class id.
        annotation_type: the annotation type of the class.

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
    if not COLOR_PATTERN.fullmatch(value):  # fullmatch: "$" would let a trailing newline through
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


def find(project: Project, class_id: str, annotation_type: str | None = None) -> ProjectClass:
    """Find a class of a project.

    Args:
        project: the project.
        class_id: the class id.
        annotation_type: the annotation type the class must belong to; None accepts a class of any type.

    Returns:
        The class.

    Raises:
        TypeNotFound: if ``annotation_type`` is given and the project does not have it.
        ClassNotFound: if the project (or the annotation type) has no such class.
    """
    if annotation_type is not None:
        require_type(project, annotation_type)
    for item in project.classes:
        if item.id == class_id and (annotation_type is None or item.annotation_type == annotation_type):
            return item
    raise ClassNotFound(project.id, class_id)


def ensure_unused_name(
    project: Project, name: str, ignore: str | None = None, annotation_type: str = CLASSIFICATION
) -> None:
    """Check that no other class of the annotation type has the name, ignoring case and Unicode form.

    Args:
        project: the project.
        name: the trimmed name.
        ignore: a class id that may keep the name (the one being renamed).
        annotation_type: the annotation type whose classes are compared.

    Raises:
        NameTaken: if another class of the annotation type has it.
    """
    wanted = name_key(name)
    if any(c.id != ignore and name_key(c.name) == wanted for c in project.classes_of(annotation_type)):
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


def sourced(
    annotation_type: str, names: Sequence[str], numbers: Mapping[str, int], project: Project
) -> Project:
    """Give classes the number they had in the YOLO dataset they were imported from.

    A class that already has a number keeps it, and a number another class of the annotation type has is not
    given twice. The names are kept for the annotation type when none of its classes had a number before.

    Args:
        annotation_type: the annotation type of the classes.
        names: the class names of the dataset, by number.
        numbers: the number of each class id.
        project: the current project.

    Returns:
        The project with the numbers (and the names) recorded.

    Raises:
        TypeNotFound: if the project does not have the annotation type.
    """
    require_type(project, annotation_type)
    taken = {c.source_number for c in project.classes_of(annotation_type) if c.source_number is not None}
    fresh = not taken
    for item in project.classes_of(annotation_type):
        number = numbers.get(item.id)
        if item.source_number is None and number is not None and number not in taken:
            taken.add(number)
            project = swap(project, replace(item, source_number=number))
    if fresh and taken:
        others = tuple(pair for pair in project.source_names if pair[0] != annotation_type)
        project = replace(project, source_names=(*others, (annotation_type, tuple(names))))
    return project


class Classes:
    """The classes of the annotation types of the projects of a workspace.

    Every method takes the ``annotation_type`` the class belongs to (``classification`` by default); a project
    without that annotation type gives ``type_not_found`` and a class of another annotation type gives
    ``class_not_found``.

    Attributes:
        projects: the project store the classes are saved through.
        count_labels: gives the number of labels of a class; a class with labels cannot be deleted.
        drop_class: removes the labels kept to measure and the pending suggestions of a deleted class.
    """

    def __init__(
        self,
        projects: Projects,
        count_labels: LabelCounter = no_labels,
        drop_class: ClassDropper = nothing_to_drop,
    ) -> None:
        self.projects = projects
        self.count_labels = count_labels
        self.drop_class = drop_class

    def add(
        self, project_id: str, name: str, color: str | None = None, *, annotation_type: str = CLASSIFICATION
    ) -> ProjectClass:
        """Add a class at the end of the classes of an annotation type.

        Args:
            project_id: the project id.
            name: the name; unique in the annotation type ignoring case.
            color: ``#rrggbb``; None takes the next colour of the palette not used in the annotation type.
            annotation_type: the annotation type the class belongs to.

        Returns:
            The new class.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            NameEmpty: if the name is empty.
            NameTooLong: if the name is too long.
            NameTaken: if another class of the annotation type has the name.
            InvalidColor: if the colour is not ``#rrggbb``.
        """
        clean = clean_name(name)
        chosen = clean_color(color) if color is not None else None
        project = self.projects.update(project_id, partial(self._with_new, annotation_type, clean, chosen))
        return project.classes[-1]

    def edit(
        self,
        project_id: str,
        class_id: str,
        name: str | None = None,
        color: str | None = None,
        *,
        annotation_type: str = CLASSIFICATION,
    ) -> ProjectClass:
        """Change the name and/or the colour of a class in one write.

        Both values are validated before anything is written, so a bad one changes nothing.

        Args:
            project_id: the project id.
            class_id: the class id.
            name: the new name, or None to keep it.
            color: the new ``#rrggbb`` colour, or None to keep it.
            annotation_type: the annotation type of the class.

        Returns:
            The updated class.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            ClassNotFound: if the annotation type has no such class.
            NameEmpty: if the name is empty.
            NameTooLong: if the name is too long.
            NameTaken: if another class of the annotation type has the name.
            ClassReserved: if the class is the reserved Normal and ``name`` is a different name.
            InvalidColor: if the colour is not ``#rrggbb``.
        """
        clean = None if name is None else clean_name(name)
        chosen = None if color is None else clean_color(color)
        project = self.projects.update(
            project_id, partial(self._edited, annotation_type, class_id, clean, chosen)
        )
        return find(project, class_id, annotation_type)

    def rename_many(
        self, project_id: str, names: Mapping[str, str], *, annotation_type: str = CLASSIFICATION
    ) -> tuple[ProjectClass, ...]:
        """Rename several classes in one write, so names can be swapped or shifted between classes.

        Names are only compared with each other once all of them are applied; a bad one changes nothing.

        Args:
            project_id: the project id.
            names: the new name of each class to rename, by class id.
            annotation_type: the annotation type of the classes.

        Returns:
            The classes of the annotation type after the change.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            ClassNotFound: if the annotation type has no such class.
            NameEmpty: if a name is empty.
            NameTooLong: if a name is too long.
            NameTaken: if two classes of the annotation type would have the same name.
            ClassReserved: if a name is given to the reserved Normal class that differs from its own.
        """
        clean = {class_id: clean_name(name) for class_id, name in names.items()}
        project = self.projects.update(project_id, partial(self._renamed, annotation_type, clean))
        return project.classes_of(annotation_type)

    def describe(
        self, project_id: str, class_id: str, description: str, *, annotation_type: str = CLASSIFICATION
    ) -> ProjectClass:
        """Set how to label a class (an empty text clears it).

        Args:
            project_id: the project id.
            class_id: the class id.
            description: the description, at most ``CLASS_DESCRIPTION_MAX`` characters.
            annotation_type: the annotation type of the class.

        Returns:
            The updated class.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            ClassNotFound: if the annotation type has no such class.
            TextTooLong: if the description is too long.
        """
        text = clean_text(description, CLASS_DESCRIPTION_MAX)
        project = self.projects.update(
            project_id,
            lambda current: swap(
                current, replace(find(current, class_id, annotation_type), description=text)
            ),
        )
        return find(project, class_id, annotation_type)

    def reorder(
        self, project_id: str, order: Sequence[str], *, annotation_type: str = CLASSIFICATION
    ) -> tuple[ProjectClass, ...]:
        """Set the display order of the classes of an annotation type.

        Args:
            project_id: the project id.
            order: every class id of the annotation type, exactly once, in the new order.
            annotation_type: the annotation type whose classes are reordered.

        Returns:
            The classes of the annotation type in the new order.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            InvalidClassOrder: if ``order`` is not a permutation of the class ids of the annotation type.
            ClassReserved: if the reserved Normal class is not first.
        """
        project = self.projects.update(project_id, partial(self._reordered, annotation_type, tuple(order)))
        return project.classes_of(annotation_type)

    def keep_source(
        self, project_id: str, names: Sequence[str], numbers: Mapping[str, int], annotation_type: str
    ) -> None:
        """Record the number each class had in the YOLO dataset it was imported from (see ``sourced``).

        Args:
            project_id: the project id.
            names: the class names of the dataset, by number (its names file).
            numbers: the number of each class id.
            annotation_type: the annotation type of the classes.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
        """
        if numbers:
            self.projects.update(project_id, partial(sourced, annotation_type, tuple(names), dict(numbers)))

    def delete(self, project_id: str, class_id: str, *, annotation_type: str = CLASSIFICATION) -> None:
        """Delete a class; the images kept to measure lose that label and its pending suggestions go.

        Its id is not given to another class.

        Args:
            project_id: the project id.
            class_id: the class id.
            annotation_type: the annotation type of the class.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            ClassNotFound: if the annotation type has no such class.
            ProjectBusy: if a job is using the project.
            ClassInUse: if the class has labels.
            ClassReserved: if the class is the reserved Normal.
        """
        self.projects.update(project_id, partial(self._without, annotation_type, class_id))
        self.drop_class(project_id, class_id, annotation_type)

    @staticmethod
    def _with_new(annotation_type: str, name: str, color: str | None, project: Project) -> Project:
        """Append a class to an annotation type.

        Args:
            annotation_type: the annotation type of the class.
            name: the trimmed name.
            color: a valid colour, or None for the next palette colour.
            project: the current project.

        Returns:
            The project with the new class last.

        Raises:
            TypeNotFound: if the project does not have the annotation type.
            NameTaken: if another class of the annotation type has the name.
        """
        require_type(project, annotation_type)
        ensure_unused_name(project, name, annotation_type=annotation_type)
        pick = color or next_color(project.classes_of(annotation_type))
        item = ProjectClass(f"c{project.next_class:03d}", name, pick, annotation_type)
        return replace(project, classes=(*project.classes, item), next_class=project.next_class + 1)

    @staticmethod
    def _edited(
        annotation_type: str, class_id: str, name: str | None, color: str | None, project: Project
    ) -> Project:
        """Change the name and/or the colour of a class.

        Args:
            annotation_type: the annotation type of the class.
            class_id: the class id.
            name: the trimmed name, or None to keep it.
            color: a valid colour, or None to keep it.
            project: the current project.

        Returns:
            The project with the class changed.

        Raises:
            TypeNotFound: if the project does not have the annotation type.
            ClassNotFound: if the annotation type has no such class.
            NameTaken: if another class of the annotation type has the name.
            ClassReserved: if the class is the reserved Normal and ``name`` is a different name.
        """
        item = find(project, class_id, annotation_type)
        if name is not None and item.reserved and name != item.name:
            raise ClassReserved(item.name)
        if name is not None:
            ensure_unused_name(project, name, ignore=class_id, annotation_type=annotation_type)
        changed = replace(
            item,
            name=item.name if name is None else name,
            color=item.color if color is None else color,
        )
        return swap(project, changed)

    @staticmethod
    def _renamed(annotation_type: str, names: Mapping[str, str], project: Project) -> Project:
        """Give several classes of an annotation type new names at once.

        Args:
            annotation_type: the annotation type of the classes.
            names: the trimmed new name of each class to rename, by class id.
            project: the current project.

        Returns:
            The project with the classes renamed.

        Raises:
            TypeNotFound: if the project does not have the annotation type.
            ClassNotFound: if the annotation type has no such class.
            NameTaken: if two classes of the annotation type would have the same name.
            ClassReserved: if a name is given to the reserved Normal class that differs from its own.
        """
        for class_id, name in names.items():
            item = find(project, class_id, annotation_type)
            if item.reserved and name != item.name:
                raise ClassReserved(item.name)
            project = swap(project, replace(item, name=name))
        seen: set[str] = set()
        for item in project.classes_of(annotation_type):
            key = name_key(item.name)
            if key in seen:
                raise NameTaken(item.name)
            seen.add(key)
        return project

    @staticmethod
    def _reordered(annotation_type: str, order: tuple[str, ...], project: Project) -> Project:
        """Put the classes of an annotation type in a new order; other types keep their places.

        Args:
            annotation_type: the annotation type whose classes are reordered.
            order: the class ids of the annotation type in the new order.
            project: the current project.

        Returns:
            The project with the classes of the annotation type reordered.

        Raises:
            TypeNotFound: if the project does not have the annotation type.
            InvalidClassOrder: if ``order`` is not a permutation of the class ids of the annotation type.
            ClassReserved: if the reserved Normal class is not first.
        """
        require_type(project, annotation_type)
        by_id = {c.id: c for c in project.classes_of(annotation_type)}
        if len(order) != len(by_id) or set(order) != set(by_id):
            raise InvalidClassOrder(project.id)
        if any(by_id[class_id].reserved for class_id in order[1:]):
            raise ClassReserved(NORMAL_NAME)  # the reserved class stays first
        queue = iter(order)
        return replace(
            project,
            classes=tuple(
                by_id[next(queue)] if c.annotation_type == annotation_type else c for c in project.classes
            ),
        )

    def _without(self, annotation_type: str, class_id: str, project: Project) -> Project:
        """Remove a class when it is free to go.

        Args:
            annotation_type: the annotation type of the class.
            class_id: the class id.
            project: the current project.

        Returns:
            The project without the class.

        Raises:
            TypeNotFound: if the project does not have the annotation type.
            ClassNotFound: if the annotation type has no such class.
            ProjectBusy: if a job is using the project.
            ClassInUse: if the class has labels.
            ClassReserved: if the class is the reserved Normal.
        """
        item = find(project, class_id, annotation_type)
        if item.reserved:
            raise ClassReserved(item.name)
        reason = self.projects.busy_reason(project.id)
        if reason is not None:
            raise ProjectBusy(project.name, reason, project.id)
        count = self.count_labels(project.id, class_id, annotation_type)
        if count:
            raise ClassInUse(item.name, count)
        return replace(project, classes=tuple(c for c in project.classes if c.id != class_id))
