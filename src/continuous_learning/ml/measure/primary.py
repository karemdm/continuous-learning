"""The main metric of a measure, named the way the comparisons name theirs (``primary``).

Every measure summary says which of its values is the main one: the macro-F1 of a classification, the mAP50 of
boxes or of separate masks, the mIoU of the class of each pixel and the image AUROC of the anomaly type. A
measure written before it carried the key gets it from the card of its version (``with_primary``).
"""

from continuous_learning.core.storage import JsonObject

MACRO_F1 = "macro_f1"
MAP50 = "map50"
MIOU = "miou"
AUROC = "auroc"
REGION_OUTPUT = "region_probs"  # the output of a segmentation version that answers a class per pixel


def primary_of_card(card: JsonObject) -> str:
    """Name the main metric of the measure of a version by its annotation type and its output.

    Args:
        card: the version card (``type``, and ``output`` for a segmentation version).

    Returns:
        The key of the main value in its measure.
    """
    kind = card.get("type")
    if kind == "anomaly":
        return AUROC
    if kind == "detection":
        return MAP50
    if kind == "segmentation":
        output = (card.get("measure") or {}).get("output") or card.get("output")
        return MIOU if output == REGION_OUTPUT else MAP50
    return MACRO_F1


def with_primary(card: JsonObject) -> JsonObject:
    """Give a card whose measure names its main metric (a measure written before ``primary`` existed).

    Args:
        card: the version card.

    Returns:
        The card as it is when its measure already says it or has none, else a copy whose measure has
        ``primary``.
    """
    measure = card.get("measure")
    if not isinstance(measure, dict) or "primary" in measure:
        return card
    return {**card, "measure": {**measure, "primary": primary_of_card(card)}}
