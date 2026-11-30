"""The model cards of a project: one small immutable file per time the person taught the model.

On disk, inside the project folder::

    models/m<N>/card.json

``N`` counts from 1 in the project. A card is written once, after the learning finished, and never changed:
a new learning (after new labels) makes the next card, so the history of what the model was and how well it
did stays as it was. The card holds numbers only (family, head, how many examples per class, the fingerprint
of the support, what was measured), never the embeddings or the images: the head is fitted again from the
labels and the embedding cache in milliseconds.
"""

import re
from pathlib import Path

from continuous_learning.core.errors import DamagedFile
from continuous_learning.core.storage import JsonObject, read_json, write_json

FORMAT_VERSION = 1
MODELS_FOLDER = "models"
CARD_FILE = "card.json"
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


def next_number(project_dir: Path) -> int:
    """Give the number the next model gets.

    Args:
        project_dir: the project folder.

    Returns:
        One more than the largest number, 1 for the first.
    """
    found = numbers(project_dir)
    return found[-1] + 1 if found else 1


def write_card(project_dir: Path, number: int, card: JsonObject) -> None:
    """Write the card of a model. A card is never replaced.

    Args:
        project_dir: the project folder.
        number: the model number.
        card: the card (``number`` and ``format_version`` are filled in).

    Raises:
        FileExistsError: if the model already has a card.
    """
    path = card_path(project_dir, number)
    path.parent.mkdir(parents=True, exist_ok=False)
    write_json(path, {"format_version": FORMAT_VERSION, "number": number, **card})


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
    return card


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
