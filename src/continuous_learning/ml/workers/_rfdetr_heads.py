"""The class heads of RF-DETR: the rows of the pretrained heads each class of a job starts from.

The class heads of the network have one row per class of the job, so their shape differs from the pretrained
ones. ``keep_class_rows`` copies, for each class, a row of the pretrained head: the pretrained class that
scores its boxes highest on a few training images (``pick_rows``), else the first rows, as the authors do.
``checkpoint_name`` finds a parameter of the model in the layout of the published checkpoint. NumPy only at
import; ``torch`` is passed in by the engine (``_rfdetr.RfDetrEngine``).
"""

from typing import Any

import numpy as np

ROW_IOU = 0.5  # the IoU a pretrained query needs with a true box to vote for the row of its class


def checkpoint_name(name: str, checkpoint: dict[str, Any]) -> str | None:
    """Find the tensor of a checkpoint that a parameter of the network was loaded from.

    The layout of the authors names the parameters of the model with another first part
    (``transformer.enc_out_class_embed.0.weight`` for ``model.enc_out_class_embed.0.weight``).

    Args:
        name: the name of the parameter in the network.
        checkpoint: the tensors of the checkpoint, by name.

    Returns:
        The name in the checkpoint, or None when there is not exactly one.
    """
    if name in checkpoint:
        return name
    tail = name.split(".", 1)[-1]
    found = [key for key in checkpoint if "." in name and key.split(".", 1)[-1] == tail]
    return found[0] if len(found) == 1 else None


def head_rows(checkpoint: dict[str, Any], mismatched: list[str]) -> int:
    """Give the number of classes of the pretrained class heads.

    Args:
        checkpoint: the tensors of the checkpoint, by name.
        mismatched: the names of the parameters whose shape differs from the checkpoint.

    Returns:
        The rows of the first mismatched tensor found in the checkpoint, or 0 when there is none.
    """
    for name in mismatched:
        source = checkpoint_name(name, checkpoint)
        if source is not None:
            return int(checkpoint[source].shape[0])
    return 0


def centre_iou(boxes: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Give the IoU of every box with every true box, both as relative ``(cx, cy, w, h)``.

    Args:
        boxes: ``(n, 4)``.
        truth: ``(m, 4)``.

    Returns:
        ``(n, m)``.
    """
    low = np.maximum(boxes[:, None, :2] - boxes[:, None, 2:] / 2, truth[None, :, :2] - truth[None, :, 2:] / 2)
    high = np.minimum(
        boxes[:, None, :2] + boxes[:, None, 2:] / 2, truth[None, :, :2] + truth[None, :, 2:] / 2
    )
    inter = np.prod(np.clip(high - low, 0.0, None), axis=2)
    union = np.prod(boxes[:, None, 2:], axis=2) + np.prod(truth[None, :, 2:], axis=2) - inter
    result: np.ndarray = inter / np.maximum(union, 1e-12)
    return result


def pick_rows(
    found: list[tuple[np.ndarray, np.ndarray]],
    targets: list[tuple[np.ndarray, np.ndarray]],
    classes: int,
    sources: int,
) -> list[int]:
    """Pick, for each class of the job, the pretrained class that scores its boxes highest.

    Each true box takes the query of the pretrained network that covers it best (IoU at least ``ROW_IOU``);
    a class sums the pretrained scores of its queries and starts from the row with the largest sum. A class
    with no such box starts from row ``class % sources``, the first rows, as the authors do.

    Args:
        found: per image, the pretrained scores ``(queries, sources)`` and boxes ``(queries, 4)``.
        targets: per image, the relative ``(cx, cy, w, h)`` true boxes ``(n, 4)`` and class numbers ``(n,)``.
        classes: the classes of the job.
        sources: the classes of the pretrained heads.

    Returns:
        The pretrained row of each class.
    """
    totals = np.zeros((classes, sources), np.float64)
    seen = np.zeros(classes, bool)
    for (scores, boxes), (truth, labels) in zip(found, targets, strict=True):
        if not len(truth):
            continue
        overlap = centre_iou(boxes, truth)
        for column, label in enumerate(labels.tolist()):
            best = int(np.argmax(overlap[:, column]))
            if overlap[best, column] >= ROW_IOU and 0 <= label < classes:
                totals[label] += scores[best]
                seen[label] = True
    return [int(np.argmax(totals[number])) if seen[number] else number % sources for number in range(classes)]


def keep_class_rows(
    torch: Any, model: Any, checkpoint: dict[str, Any], mismatched: list[str], rows: list[int]
) -> None:
    """Start the class heads of another size from rows of the pretrained ones.

    A class head started anew scores every query about 0.01, so the first stage keeps proposals picked by
    chance and the decoder starts from them; a pretrained row of a class like the job's already scores its
    objects high.

    Args:
        torch: the ``torch`` module.
        model: the network, loaded with the class heads started anew.
        checkpoint: the tensors of the checkpoint, by name.
        mismatched: the names of the parameters whose shape differs from the checkpoint.
        rows: the pretrained row of each class of the job.
    """
    parameters = dict(model.named_parameters())
    with torch.no_grad():
        for name in mismatched:
            source = checkpoint_name(name, checkpoint)
            target = parameters.get(name)
            if source is None or target is None or not rows:
                continue
            tensor = checkpoint[source]
            if tensor.dim() != target.dim() or tuple(tensor.shape[1:]) != tuple(target.shape[1:]):
                continue
            if len(rows) != target.shape[0] or max(rows) >= tensor.shape[0]:
                continue
            target.copy_(tensor[torch.as_tensor(rows, dtype=torch.long)].to(target.dtype))
