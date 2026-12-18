"""Tell a learning that would only copy a version: nothing changed since the last one of the same settings.

A learning from examples is the same as a version when that version is the newest one of the type made
with the same family and head, and its support fingerprint (the extractor, the examples with their classes
and the excluded images) is the one of the labels now, and no image was kept to measure since it was made (a
version is measured when it learns, so new images kept to measure make the new version worth having). Learning
then would add a copy of it, so a person's learning is refused with ``nothing_new`` unless they ask to learn
again on purpose.
"""

from collections.abc import Collection, Iterable, Mapping
from pathlib import Path

from continuous_learning.core.errors_ml import NothingNew
from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.versions.models import list_cards, read_check
from continuous_learning.ml.versions.versions import list_runs

HEAD_AUTO = "auto"


def asked_heads(project_dir: Path, annotation_type: str) -> dict[int, str]:
    """Give the head a person asked for, by the version its learning made.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.

    Returns:
        Version number to the asked head (``auto``, ``prototype``, ``ridge`` or ``knn``).
    """
    heads: dict[int, str] = {}
    for run in list_runs(project_dir, annotation_type):
        model, params = run.get("model"), run.get("params")
        if isinstance(model, int) and isinstance(params, dict) and isinstance(params.get("head"), str):
            heads.setdefault(model, params["head"])
    return heads


def head_of(card: JsonObject, asked: Mapping[int, str]) -> str:
    """Give the head a version was asked to learn with.

    Args:
        card: the card of the version.
        asked: version number to the asked head (``asked_heads``).

    Returns:
        The asked head, else ``auto`` when its learning compared the heads, else the head it used.
    """
    if int(card["number"]) in asked:
        return asked[int(card["number"])]
    head = card.get("head")
    if not isinstance(head, dict):
        return HEAD_AUTO
    return HEAD_AUTO if len(head.get("candidates") or {}) > 1 else str(head.get("head", HEAD_AUTO))


def same_version(
    cards: Iterable[JsonObject], asked: Mapping[int, str], family: str, head: str, support_fp: str
) -> int | None:
    """Find the version a learning would copy.

    Args:
        cards: the cards of the type, oldest first.
        asked: version number to the asked head.
        family: the family of the learning.
        head: the head asked for.
        support_fp: the support fingerprint of the labels now.

    Returns:
        The newest version of that family and head when its support is the same, else None.
    """
    for card in reversed(list(cards)):
        if card.get("family") != family or head_of(card, asked) != head:
            continue
        support = card.get("support")
        return (
            int(card["number"])
            if isinstance(support, dict) and support.get("fingerprint") == support_fp
            else None
        )
    return None


def kept_since(project_dir: Path, number: int, kept: Collection[str]) -> bool:
    """Tell whether an image is kept to measure now that a version was not measured on.

    Args:
        project_dir: the project folder.
        number: the version.
        kept: the images kept to measure now.

    Returns:
        True when one of ``kept`` is not among the images the version kept to measure (False for a version
        made before it kept them).
    """
    check = read_check(project_dir, number)
    return check is not None and not set(kept) <= set(check)


def refuse_copy(
    project_dir: Path,
    annotation_type: str,
    family: str,
    head: str,
    support_fp: str,
    kept: Collection[str] = (),
) -> None:
    """Refuse a learning that would only add a copy of a version.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        family: the family of the learning.
        head: the head asked for.
        support_fp: the support fingerprint of the labels now.
        kept: the images kept to measure now.

    Raises:
        NothingNew: if the newest version of that family and head learned from the same support.
    """
    cards = list_cards(project_dir, annotation_type)
    if not cards:
        return
    found = same_version(cards, asked_heads(project_dir, annotation_type), family, head, support_fp)
    if found is not None and not kept_since(project_dir, found, kept):
        raise NothingNew(found)
