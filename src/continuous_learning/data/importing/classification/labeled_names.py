"""Matching the names of folders and files to the classes of a project, and the words for normal."""

import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from continuous_learning.projects.project_models import ANOMALY, ProjectClass

EXISTING = "existing"
NEW = "new"
IGNORE = "ignore"
UNLABELED = "unlabeled"
ACTIONS: tuple[str, ...] = (EXISTING, NEW, IGNORE, UNLABELED)
UNLABELED_NAME = "_unlabeled"  # the folder (and the class name) an export gives to images with no class
NO_CLASS = ""  # in a plan: import the file with no label
# The class cell of a CSV (and the class of a plan) for an image labelled with none of the classes, in a
# project with several classes per image
NONE_NAME = "_none"
SEPARATORS = "_- ."  # a prefix of names ends at one of these (``MT_``, ``class-``, ``img.``)

# Words that name the images with no defect (``MT_Free``, ``good``, ``OK``): in an anomaly project a name with
# one of them is proposed for Normal and every other name for a defect class.
NORMAL_WORDS = frozenset({"normal", "good", "free", "ok", "nodefect", "defectfree", "healthy", "bom", "boa"})

# Names (whole; case, accents and the separators ``_``, ``-`` and ``.`` do not matter) of a folder of
# images with no label: the folder of an export (``_unlabeled``) and the names people give to such a folder.
UNLABELED_WORDS = frozenset(
    {
        "unlabeled",
        "unlabelled",
        "no label",
        "no labels",
        "not labeled",
        "not labelled",
        "unknown",
        "unclassified",
        "no class",
        "sem rotulo",
        "sem rotulos",
        "nao rotulado",
        "nao rotulados",
        "sem classe",
        "desconhecido",
        "desconhecida",
    }
)


@dataclass(frozen=True)
class Suggestion:
    """What the preview proposes for a name.

    Attributes:
        action: ``existing`` (it matches a class), ``new`` or ``unlabeled`` (the name an export gives to the
            images that had no class: they are imported without a label).
        class_id: the class matched, for ``existing``.
        name: the name of the new class, for ``new``.
    """

    action: str
    class_id: str | None = None
    name: str | None = None


def normalize_name(text: str) -> str:
    """Make a name comparable: no accents, no case, single spaces.

    Args:
        text: any name.

    Returns:
        For example ``Sem  Defeito`` and ``sem defeitô`` both give ``sem defeito``.
    """
    plain = "".join(char for char in unicodedata.normalize("NFD", text) if not unicodedata.combining(char))
    return " ".join(plain.casefold().split())


def numbered_first(found: dict[str, list[Any]]) -> dict[str, list[Any]]:
    """Put classes that are only numbers (a YOLO folder with no names file) in numeric order.

    Args:
        found: the classes by normalized name, in the order they were first seen.

    Returns:
        The same classes ordered by number when every name is a whole number, else as they came.
    """
    if not all(key.isdecimal() for key in found):
        return found
    return dict(sorted(found.items(), key=lambda item: int(item[0])))


def shared_prefix(names: Sequence[str]) -> str | None:
    """Find the prefix every name starts with, ending at a separator (``MT_`` for ``MT_Crack``, ``MT_Free``).

    Args:
        names: the distinct names; at least two.

    Returns:
        The prefix as written in the first name, or None when there is none, when fewer than two names are
        given or when a name would be left empty.
    """
    if len(names) < 2:
        return None
    folded = [name.lower() for name in names]
    common = folded[0]
    for other in folded[1:]:
        length = 0
        while length < min(len(common), len(other)) and common[length] == other[length]:
            length += 1
        common = common[:length]
    cut = max(common.rfind(separator) for separator in SEPARATORS)
    if cut < 1 or any(len(name) <= cut + 1 for name in names):
        return None
    return names[0][: cut + 1]


def strip_prefix(name: str, prefix: str | None) -> str:
    """Remove the shared prefix from a name when it starts with it (ignoring case).

    Args:
        name: the name.
        prefix: the prefix, or None.

    Returns:
        The name without the prefix, or the name as it is.
    """
    if prefix and name.lower().startswith(prefix.lower()) and len(name) > len(prefix):
        return name[len(prefix) :]
    return name


def match_class(classes: Sequence[ProjectClass], *names: str) -> ProjectClass | None:
    """Find the class that has one of the names, ignoring case and accents.

    Args:
        classes: the classes of the project.
        names: names to try, in order of preference.

    Returns:
        The first class found, or None.
    """
    by_name = {normalize_name(item.name): item for item in classes}
    for name in names:
        found = by_name.get(normalize_name(name))
        if found is not None:
            return found
    return None


def _is_normal_name(*names: str) -> bool:
    """Tell whether a name says the images have no defect (``Free``, ``good``, ``MT_Free``, ``OK``).

    Args:
        names: the names to look at (the name found and the one without the shared prefix).

    Returns:
        True when a name, or one of its words (split at ``_``, ``-``, ``.`` and spaces), is in
        ``NORMAL_WORDS``.
    """
    for name in names:
        text = normalize_name(name)
        words = [word for word in text.translate(str.maketrans(SEPARATORS, "    ")).split() if word]
        if text in NORMAL_WORDS or any(word in NORMAL_WORDS for word in words):
            return True
    return False


def _is_unlabeled_name(*names: str) -> bool:
    """Tell whether a name says the images of the folder have no label (``_unlabeled``, ``Unknown``).

    Args:
        names: the names to look at (the name found and the one without the shared prefix).

    Returns:
        True when a name, whole, is in ``UNLABELED_WORDS`` (case, accents and separators do not matter).
    """
    for name in names:
        text = normalize_name(name).translate(str.maketrans(SEPARATORS, "    "))
        if " ".join(text.split()) in UNLABELED_WORDS:
            return True
    return False


def _suggest_anomaly(classes: Sequence[ProjectClass], name: str, label: str) -> Suggestion | None:
    """Propose the mapping of one name in an anomaly project: Normal or a defect class, never a new class.

    Args:
        classes: the classes of the anomaly type (Normal first).
        name: the name as found.
        label: the name without the shared prefix when it is stripped, else the name.

    Returns:
        ``existing`` with Normal for a name that says the images have no defect, with the class of that name
        when there is one, else with the first defect class; None when the project has no class for it
        (no defect class left).
    """
    if _is_normal_name(name, label):
        normal = next((item for item in classes if item.reserved), None)
        return None if normal is None else Suggestion(EXISTING, class_id=normal.id)
    found = match_class(classes, label, name)
    if found is not None:
        return Suggestion(EXISTING, class_id=found.id)
    defect = next((item for item in classes if not item.reserved), None)
    return None if defect is None else Suggestion(EXISTING, class_id=defect.id)


def suggest_class(classes: Sequence[ProjectClass], name: str, label: str) -> Suggestion:
    """Propose the mapping of one name.

    Args:
        classes: the classes of the project.
        name: the name as found.
        label: the name that would be used for a new class.

    Returns:
        ``unlabeled`` for the name an export gives to images with no class and the like (``Unlabeled``,
        ``Unknown``, ``no label``) unless a class has that name; in an anomaly project ``existing``
        with Normal (a name like ``Free``, ``Good`` or ``OK``) or with a defect class (any other name); in the
        other types ``existing`` when the label (or the whole name) matches a class, else ``new`` with the
        label.
    """
    if normalize_name(name) == normalize_name(UNLABELED_NAME):
        return Suggestion(UNLABELED)
    if _is_unlabeled_name(name, label) and match_class(classes, label, name) is None:
        return Suggestion(UNLABELED)
    if classes and all(item.annotation_type == ANOMALY for item in classes):
        suggestion = _suggest_anomaly(classes, name, label)
        if suggestion is not None:
            return suggestion
    found = match_class(classes, label, name)
    if found is not None:
        return Suggestion(EXISTING, class_id=found.id)
    return Suggestion(NEW, name=label)
