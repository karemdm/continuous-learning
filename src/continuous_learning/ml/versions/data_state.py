"""Tell whether the labels of a type changed since a version learned from them.

A version keeps ``data.fingerprint`` on its card: a hash of the labels of its annotation type when its
learning read them. Each label file counts its changes (``rev``, see ``labels.py``), so the hash covers
every class, box, polygon, mask, ``complete`` mark and absent class of the type at once, whatever the family
learned from them. The images kept to measure and the excluded images are part of it too: moving an image
between teaching and measuring, excluding it, restoring it or removing it from the project changes the hash.
A suggestion never changes ``rev``, so the suggestions a learning writes do not make its own version look out
of date.

The hash says that something changed, not that the change matters to the family: an edit that is undone
still counts as a change.
"""

import hashlib
import json
from collections.abc import Iterable, Mapping

from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.classes.label_index import LabelEntry

FP_LENGTH = 16  # hex digits kept of the SHA-256


def labels_fingerprint(entries: Mapping[str, LabelEntry | None], excluded: Iterable[str] = ()) -> str:
    """Fingerprint the labels of a type: equal text means no label of the type changed in between.

    Args:
        entries: image id to its label index entry (None for an image without a label file).
        excluded: the ids of the excluded images.

    Returns:
        The first 16 hex digits of a SHA-256.
    """
    rows = sorted(
        (image_id, entry.rev, entry.in_evaluation)
        for image_id, entry in entries.items()
        if entry is not None and (entry.rev > 0 or entry.in_evaluation)
    )
    text = json.dumps([rows, sorted(set(excluded))], separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:FP_LENGTH]


def data_block(entries: Mapping[str, LabelEntry | None], excluded: Iterable[str] = ()) -> JsonObject:
    """Give the ``data`` block a card keeps.

    Args:
        entries: image id to its label index entry, as the learning read them.
        excluded: the ids of the excluded images.

    Returns:
        ``{"fingerprint": ...}``.
    """
    return {"fingerprint": labels_fingerprint(entries, excluded)}


def data_changed(card: JsonObject, now: str) -> bool | None:
    """Tell whether the labels changed since a version learned.

    Args:
        card: the card of the version.
        now: the fingerprint of the labels now (``labels_fingerprint``).

    Returns:
        True when they changed, False when they are the same, None when the card kept no fingerprint (a
        version made before it was kept).
    """
    data = card.get("data")
    recorded = data.get("fingerprint") if isinstance(data, dict) else None
    if not isinstance(recorded, str):
        return None
    return recorded != now
