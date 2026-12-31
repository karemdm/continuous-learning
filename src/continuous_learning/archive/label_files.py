"""Check the label files of an archive against the project they come with, as the app reads them.

The label store reads a label file into a ``LabelFile`` and trusts its class ids and levels, so a file made
by hand with a class the project does not have, or a level no review knows, would import and then be served
as it is. ``check_label_file`` refuses such a file before the import writes anything.
"""

import json
import math

from continuous_learning.archive.contents import image_of
from continuous_learning.labeling.classes.constants import FORMAT_VERSION
from continuous_learning.labeling.classes.records import LabelFile
from continuous_learning.labeling.classes.review import LEVELS
from continuous_learning.projects.project_models import CLASSIFICATION

ProjectClassIds = dict[str, frozenset[str]]


def class_ids_of(project_file: bytes) -> ProjectClassIds | None:
    """Read the class ids of each annotation type from the content of ``project.json``.

    Args:
        project_file: the bytes of ``project.json`` as the archive holds them.

    Returns:
        The class ids by annotation type id; None when the file cannot be read this way (its own check
        refuses it).
    """
    try:
        found: dict[str, set[str]] = {}
        for item in json.loads(project_file.decode("utf-8")).get("classes", []):
            found.setdefault(str(item.get("type", CLASSIFICATION)), set()).add(str(item["id"]))
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    return {key: frozenset(value) for key, value in found.items()}


def check_label_file(relative: str, data: bytes, class_ids: ProjectClassIds | None) -> None:
    """Refuse a label file the store could not read, or that names a class or a level the project lacks.

    Args:
        relative: the path of the file in the project folder, with ``/``.
        data: its bytes.
        class_ids: the class ids by annotation type of the project; None skips the class check.

    Raises:
        KeyError: if a required key is missing.
        TypeError: if a value has the wrong type.
        ValueError: if the file is not a label of the current format, or names an unknown class or level, or
            a score that is not a finite number.
        AttributeError: if a value is not an object where one is expected.
    """
    image_id = image_of(relative)
    if image_id is None or relative.count("/") != 1:
        return
    content = json.loads(data.decode("utf-8"))
    version = content.get("format_version")
    if type(version) is not int or not 1 <= version <= FORMAT_VERSION:
        raise ValueError("the label has no valid format version")
    stored = LabelFile.from_json(image_id, content)
    if class_ids is None:
        return
    for annotation_type, record in stored.records.items():
        known = class_ids.get(annotation_type, frozenset())
        named = [item.class_id for item in record.image_classes]
        for suggestion in record.suggestions:
            named.append(str(suggestion["class"]))
            level = suggestion.get("level")
            if level is not None and level not in LEVELS:
                raise ValueError(f"unknown level {level!r}")
            score = suggestion.get("score")
            if score is not None and not (isinstance(score, int | float) and math.isfinite(score)):
                raise ValueError("a score is not a finite number")
        if any(class_id not in known for class_id in named):
            raise ValueError(f"unknown class in the {annotation_type} label")
