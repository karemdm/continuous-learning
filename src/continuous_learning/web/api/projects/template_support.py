"""What the template routes and the creation of a project share: type settings and the source of a project.

The type settings of a template are the ones a project keeps in its own folder (today: learning again on its
own, ``ml/learning/auto_learn.py``) and whether an image of the classification type can have several classes
(``multi_label``, kept in the project file). Saving reads them, creating writes them back to the new project.
"""

from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.classes.constants import OBJECT_TYPES
from continuous_learning.labeling.classes.filters import ensure_image_class_type
from continuous_learning.ml.learning.auto_learn_setting import (
    AutoLearnSetting,
    read_auto_learn,
    write_auto_learn,
)
from continuous_learning.projects.project_models import CLASSIFICATION, Project
from continuous_learning.projects.projects import Projects
from continuous_learning.projects.templates import Template, Templates, draft_of, project_classes

AUTO_LEARN = "auto_learn"
MULTI_LABEL = "multi_label"


def ensure_learning_type(annotation_type: str) -> None:
    """Check that an annotation type can learn again on its own (the rule of ``auto_learn_api``).

    Args:
        annotation_type: the annotation type id.

    Raises:
        TypeNotAvailable: if its label is none of: the class of the whole image, boxes, polygons or masks.
    """
    if annotation_type not in OBJECT_TYPES:
        ensure_image_class_type(annotation_type)


def settings_of(project_dir: Path, project: Project) -> JsonObject:
    """Read the settings of the annotation types of a project.

    Args:
        project_dir: the project folder.
        project: the project.

    Returns:
        ``{type: {"auto_learn": {"enabled", "every"}}}`` for the types that can learn again on their own, with
        ``"multi_label": true`` for a classification type with several classes per image.
    """
    found: JsonObject = {}
    for annotation_type in project.types:
        try:
            ensure_learning_type(annotation_type)
            setting = read_auto_learn(project_dir, annotation_type)
        except AppError:
            continue
        found[annotation_type] = {AUTO_LEARN: {"enabled": setting.enabled, "every": setting.every}}
    if project.multi_label and CLASSIFICATION in found:
        found[CLASSIFICATION][MULTI_LABEL] = True
    return found


def multi_label_of(source: Template) -> bool:
    """Tell whether a template gives the classification type several classes per image.

    Args:
        source: the template or the draft of a project.

    Returns:
        True when it has the classification type and its settings say ``multi_label``.
    """
    entry = source.settings.get(CLASSIFICATION)
    return CLASSIFICATION in source.types and isinstance(entry, dict) and entry.get(MULTI_LABEL) is True


def apply_settings(project_dir: Path, template: Template) -> None:
    """Write the type settings of a template into a new project (a value that is not valid is left out).

    Args:
        project_dir: the folder of the new project.
        template: the template.
    """
    for annotation_type, entry in template.settings.items():
        value = entry.get(AUTO_LEARN) if isinstance(entry, dict) else None
        if annotation_type not in template.types or not isinstance(value, dict):
            continue
        try:
            ensure_learning_type(annotation_type)
            write_auto_learn(
                project_dir, annotation_type, AutoLearnSetting(value["enabled"] is True, int(value["every"]))
            )
        except (AppError, KeyError, TypeError, ValueError):
            continue


def source_of(
    templates: Templates, projects: Projects, template_id: str | None, classes_from: str | None
) -> Template | None:
    """Find what a new project starts from.

    Args:
        templates: the saved templates.
        projects: the project store.
        template_id: a saved template, or None.
        classes_from: a project whose types and classes are copied (with ``multi_label``, no other
            setting), or None.

    Returns:
        The template (or the draft of the project), or None when the project starts empty.

    Raises:
        TemplateNotFound: if the template does not exist.
        ProjectNotFound: if the project does not exist.
    """
    if template_id:
        return templates.get(template_id)
    if classes_from:
        project = projects.get(classes_from)
        return draft_of(project, {CLASSIFICATION: {MULTI_LABEL: True}} if project.multi_label else None)
    return None


def create_from(projects: Projects, source: Template, name: str, description: str) -> Project:
    """Make a project with the types, classes and instructions of a source (and the settings of a template).

    Args:
        projects: the project store.
        source: the template or the draft of a project.
        name: the name of the new project.
        description: its description.

    Returns:
        The new project.
    """
    classes, next_class = project_classes(source)
    project = projects.create(
        name,
        description,
        types=source.types,
        classes=classes,
        next_class=next_class,
        multi_label=multi_label_of(source),
    )
    if source.instructions:
        project = projects.instruct(project.id, source.instructions)
    apply_settings(projects.path_of(project.id), source)
    return project
