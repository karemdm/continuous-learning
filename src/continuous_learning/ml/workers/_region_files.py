"""The files of the region workers that paint one image at a time (NumPy and Pillow only).

``open_image`` decodes an image of the job with a ``bad_image`` warning when it cannot be read;
``predict_folder`` writes one ``<id>.npz`` per image, skipping the files an earlier attempt finished, so a
stopped job resumes where it was.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import _common
import _embedding
import numpy as np
from PIL import Image


def open_image(item: dict[str, Any], session: Any, warn: bool = True) -> Image.Image | None:
    """Decode one image, with a ``bad_image`` warning when it cannot be read.

    Args:
        item: ``{id, path}`` or a line of the dataset view (``image_id``, ``path``).
        session: the protocol session.
        warn: give the warning (False for an image that was already reported).

    Returns:
        The RGB image, or None.
    """
    image_id = str(item.get("id") or item.get("image_id"))
    try:
        image: Image.Image = _embedding.decode(str(item["path"]))
        return image
    except _embedding.UNREADABLE as error:
        if warn:
            _common.warn_unreadable(session, image_id, error)
        return None


def predict_folder(
    target: Path,
    classes: list[str],
    items: list[dict[str, Any]],
    session: Any,
    probs_of: Callable[[dict[str, Any], Image.Image], np.ndarray],
    stamp: str,
) -> dict[str, Any]:
    """Predict images into one folder, one ``<id>.npz`` per image that could be read.

    Args:
        target: the folder.
        classes: the class ids of the version, in the order of the planes.
        items: ``[{id, path}]``.
        session: the protocol session.
        probs_of: the class probabilities of an item and its decoded image.
        stamp: the stamp of the inputs (``_common.inputs_stamp``): files of other inputs are not kept.

    Returns:
        ``{predicted, skipped}``: how many images got a file (those an earlier attempt finished
        included), and the ids of the unreadable ones.
    """
    kept = _common.kept_outputs(target, [str(item["id"]) for item in items], stamp)
    skipped: list[str] = []
    predicted = 0
    for number, item in enumerate(items):
        if session.cancelled():
            break
        if str(item["id"]) not in kept:
            image = open_image(item, session)
            if image is None:
                skipped.append(str(item["id"]))
                continue
            _common.save_npz(
                target / f"{item['id']}.npz",
                classes=np.array(classes, dtype="U32"),
                probs=probs_of(item, image),
            )
        predicted += 1
        session.progress("predict", number + 1, len(items))
    return {"predicted": predicted, "skipped": skipped}
