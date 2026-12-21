"""The artefact of the matching workers: the references they write and read, and the boxes of the support.

The references are ``references.json`` (readable: classes, exemplar counts, negatives, tuned values and
settings) and ``references.npz`` beside it (the exemplar vectors, their class ids and the negatives).
"""

import json
from pathlib import Path
from typing import Any

import _matching
import _matching_nested
import numpy as np


def box_lines(bank: _matching.Bank, item: _matching.SupportImage, least: float) -> list[dict[str, Any]]:
    """Give the boxes of one scored support image in the format of ``boxes.jsonl``.

    Args:
        bank: the references (their class ids).
        item: the support image, scored without itself.
        least: the lowest score written.

    Returns:
        ``[{bbox, class, score}]`` of the regions with a class, a score of at least ``least`` and a width,
        without the parts of a larger region at the threshold of the bank (``_matching_nested``).
    """
    parts = _matching_nested.left_out(item.boxes, item.labels, item.scores, bank.threshold)
    return [
        {
            "bbox": [round(float(value), 6) for value in item.boxes[row]],
            "class": bank.classes[int(item.labels[row])],
            "score": round(float(item.scores[row]), 6),
        }
        for row in range(len(item.labels))
        if item.labels[row] >= 0 and item.scores[row] >= least and item.boxes[row][2] > 0 and row not in parts
    ]


def write_support(
    target: Path, bank: _matching.Bank, support: list[_matching.SupportImage], least: float
) -> None:
    """Write the boxes of the support images, each scored without itself, one image per line.

    Args:
        target: the ``.jsonl`` file.
        bank: the references (their class ids).
        support: the support images, scored leaving each one out.
        least: the lowest score written.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as out:
        for item in support:
            out.write(json.dumps({"image_id": item.image_id, "boxes": box_lines(bank, item, least)}) + "\n")


def write_references(
    target: Path, bank: _matching.Bank, tuned: dict[str, float], settings: dict[str, int]
) -> None:
    """Write ``references.json`` and the ``references.npz`` beside it.

    Args:
        target: the ``references.json`` file.
        bank: the exemplars and negatives.
        tuned: the tuned threshold and NMS IoU.
        settings: the settings recorded besides the tuned values.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target.with_suffix(".npz"), vectors=bank.vectors, labels=bank.labels, negatives=bank.negatives)
    counts = {name: int((bank.labels == number).sum()) for number, name in enumerate(bank.classes)}
    description = {
        "classes": bank.classes,
        "exemplars": counts,
        "negatives": int(bank.negatives.shape[0]),
        "tuned": tuned,
        **settings,
    }
    target.write_text(json.dumps(description, indent=2), encoding="utf-8")


def read_bank(weights: Path) -> _matching.Bank:
    """Read the references written by ``write_references``.

    Args:
        weights: either file of the artefact (``.json`` or ``.npz``).

    Returns:
        The exemplars, their class ids and the negatives.
    """
    description = json.loads(weights.with_suffix(".json").read_text(encoding="utf-8"))
    with np.load(weights.with_suffix(".npz"), allow_pickle=False) as stored:
        return _matching.Bank(
            [str(name) for name in description["classes"]],
            stored["vectors"].astype(np.float32),
            stored["labels"].astype(np.int64),
            negatives=stored["negatives"].astype(np.float32),
            threshold=float(description.get("tuned", {}).get("score_threshold", _matching.DEFAULT_THRESHOLD)),
        )
