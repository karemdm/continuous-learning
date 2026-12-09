"""The model cards of a project: one small immutable file per time the person taught the model.

On disk, inside the project folder::

    models/m<N>/card.json
    models/m<N>/answers.json      what the version answered for every image it saw
    (``ml/versions/versions.py``) models/m<N>/measure.json      the newest measure of a version of boxes,
    made by "Measure again" models/m<N>/support.json      the ids of the images it learned from
    (``{"format_version", "ids"}``) models/m<N>/head.npz          the head of a memory version, to export it
    (``heads.head_arrays``) models/m<N>/weights/          the fine-tuned weights (family
    ``cls-finetune-timm``) models/retired.json           {"format_version": 1, "highest": 3}: the largest
number a deleted one had

``N`` counts from 1 in the project; ``reserve_number`` takes the next one atomically (creating the folder),
so two jobs on different lanes never get the same number. A deleted version leaves its number behind in
``retired.json``: the numbers are never reused, so "m2" always means the same learning.
A card is written once, after the learning finished, and never changed (``measure.json`` only replaces the
``measure`` it shows, so the card of the day it was made stays on disk): a new learning (after new labels)
makes the next card, so the history of what the model was and how well it did stays as it was. The card holds
numbers only (family, head or network, examples per class, the fingerprint of the support, what was
measured), never the embeddings or the images.
"""

import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_ml import ModelNotFound
from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.storage import JsonObject, read_json, write_json

FORMAT_VERSION = 1
MODELS_FOLDER = "models"
CARD_FILE = "card.json"
SUPPORT_FILE = "support.json"
MEASURE_FILE = "measure.json"
HEAD_FILE = "head.npz"
RETIRED_FILE = "retired.json"
FOLDER_PATTERN = re.compile(r"^m(\d+)$")


def models_dir(project_dir: Path) -> Path:
    """Give the folder of the models of a project.

    Args:
        project_dir: the project folder.

    Returns:
        ``<project>/models``.
    """
    return project_dir / MODELS_FOLDER


def card_path(project_dir: Path, number: int) -> Path:
    """Give the file of the card of a model.

    Args:
        project_dir: the project folder.
        number: the model number.

    Returns:
        ``<project>/models/m<number>/card.json``.
    """
    return models_dir(project_dir) / f"m{number}" / CARD_FILE


def numbers(project_dir: Path) -> list[int]:
    """List the numbers of the models of a project.

    Args:
        project_dir: the project folder.

    Returns:
        The numbers in ascending order (empty before the first learning).
    """
    folder = models_dir(project_dir)
    if not folder.is_dir():
        return []
    found = [FOLDER_PATTERN.match(item.name) for item in folder.iterdir() if item.is_dir()]
    return sorted(int(match.group(1)) for match in found if match is not None)


def retired_highest(project_dir: Path) -> int:
    """Give the largest number a deleted version had.

    Args:
        project_dir: the project folder.

    Returns:
        The number, 0 when no version was ever deleted (or the file cannot be read).
    """
    path = models_dir(project_dir) / RETIRED_FILE
    if not path.is_file():
        return 0
    try:
        return int(read_json(path, FORMAT_VERSION)["highest"])
    except (AppError, KeyError, TypeError, ValueError):
        return 0


def retire_number(project_dir: Path, number: int) -> None:
    """Remember that a version was deleted, so its number is never given again.

    Args:
        project_dir: the project folder.
        number: the number of the version about to be deleted.
    """
    write_json(
        models_dir(project_dir) / RETIRED_FILE,
        {"format_version": FORMAT_VERSION, "highest": max(number, retired_highest(project_dir))},
    )


def next_number(project_dir: Path) -> int:
    """Give the number the next model gets.

    Args:
        project_dir: the project folder.

    Returns:
        One more than the largest number a version has or had, 1 for the first.
    """
    found = numbers(project_dir)
    return max(found[-1] if found else 0, retired_highest(project_dir)) + 1


def reserve_number(project_dir: Path) -> int:
    """Take the number of the next model by creating its folder (safe when two jobs end at once).

    Args:
        project_dir: the project folder.

    Returns:
        The number; its folder ``models/m<N>`` exists and has no card yet.
    """
    models_dir(project_dir).mkdir(parents=True, exist_ok=True)
    number = next_number(project_dir)
    while True:
        try:
            (models_dir(project_dir) / f"m{number}").mkdir()
        except FileExistsError:
            number += 1
            continue
        return number


def version_dir(project_dir: Path, number: int) -> Path:
    """Give the folder of a model.

    Args:
        project_dir: the project folder.
        number: the model number.

    Returns:
        ``<project>/models/m<number>``.
    """
    return models_dir(project_dir) / f"m{number}"


def write_head(project_dir: Path, number: int, arrays: dict[str, np.ndarray]) -> Path:
    """Keep the head of a memory version next to its card (written before the card, never replaced).

    Args:
        project_dir: the project folder.
        number: the model number (its folder was reserved).
        arrays: what ``heads.head_arrays`` gives.

    Returns:
        The file, ``<project>/models/m<number>/head.npz``.
    """
    path = version_dir(project_dir, number) / HEAD_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(HEAD_FILE + ".tmp")
    with temp.open("wb") as handle:
        np.savez(handle, allow_pickle=False, **arrays)
    temp.replace(path)
    return path


def write_card(
    project_dir: Path, number: int, card: JsonObject, support_ids: Sequence[str] | None = None
) -> None:
    """Write the card of a model, and the ids of the images it learned from. A card is never replaced.

    Args:
        project_dir: the project folder.
        number: the model number (its folder may have been reserved already).
        card: the card (``number`` and ``format_version`` are filled in).
        support_ids: the ids of the images the model learned from, kept next to the card so that it can say
            later how many of them no longer exist; None writes no list.

    Raises:
        FileExistsError: if the model already has a card.
    """
    path = card_path(project_dir, number)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    write_json(path, {"format_version": FORMAT_VERSION, "number": number, **card})
    if support_ids is not None:
        write_json(
            path.with_name(SUPPORT_FILE), {"format_version": FORMAT_VERSION, "ids": sorted(support_ids)}
        )


def read_support(project_dir: Path, number: int) -> list[str] | None:
    """Read the ids of the images a model learned from.

    Args:
        project_dir: the project folder.
        number: the model number.

    Returns:
        The ids, or None when the model has no list (made before it was kept) or the file cannot be read.
    """
    path = version_dir(project_dir, number) / SUPPORT_FILE
    if not path.is_file():
        return None
    try:
        return [str(item) for item in read_json(path, FORMAT_VERSION)["ids"]]
    except (AppError, KeyError, TypeError):
        return None


def read_card(project_dir: Path, number: int) -> JsonObject:
    """Read the card of a model.

    Args:
        project_dir: the project folder.
        number: the model number.

    Returns:
        The card.

    Raises:
        DamagedFile: if the file is missing, cannot be read or has no ``number``.
        UnsupportedFormatVersion: if it is newer than this version understands.
    """
    path = card_path(project_dir, number)
    if not path.is_file():
        raise DamagedFile(path)
    card = read_json(path, FORMAT_VERSION)
    if card.get("number") != number:
        raise DamagedFile(path)
    again = path.with_name(MEASURE_FILE)
    if again.is_file():
        newest = read_json(again, FORMAT_VERSION)
        card = {**card, "measure": newest["measure"], "measured_again": newest["measured_at"]}
    return card


def write_measure(project_dir: Path, number: int, measure: JsonObject, measured_at: str) -> None:
    """Keep the newest measure of a version; ``read_card`` shows it in place of the one of the card.

    Args:
        project_dir: the project folder.
        number: the version (its folder exists).
        measure: the measure (its ``summary``).
        measured_at: when it was made (ISO 8601 UTC).
    """
    write_json(
        version_dir(project_dir, number) / MEASURE_FILE,
        {"format_version": FORMAT_VERSION, "measure": measure, "measured_at": measured_at},
    )


def list_cards(project_dir: Path, annotation_type: str | None = None) -> list[JsonObject]:
    """Read the cards of a project, oldest first; a damaged card is left out.

    Args:
        project_dir: the project folder.
        annotation_type: when given, only the models of this annotation type.

    Returns:
        The cards.
    """
    cards: list[JsonObject] = []
    for number in numbers(project_dir):
        try:
            card = read_card(project_dir, number)
        except DamagedFile:
            continue
        if annotation_type is None or card.get("type") == annotation_type:
            cards.append(card)
    return cards


def version_card(project_dir: Path, annotation_type: str, number: int) -> JsonObject:
    """Read the card of a version of an annotation type.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        number: the version.

    Returns:
        The card.

    Raises:
        ModelNotFound: if the type has no such version (or its card is damaged).
    """
    try:
        card = read_card(project_dir, number)
    except DamagedFile as error:
        raise ModelNotFound(number) from error
    if card.get("type") != annotation_type:
        raise ModelNotFound(number)
    return card
