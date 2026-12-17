"""What every comparison of segmentation shares: the classes of a version, the images and one side."""

from collections.abc import Mapping

from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.measure.measure import number
from continuous_learning.ml.segmentation.measure import INSTANCES, REGIONS

METHOD = 2  # changes when the numbers of a comparison change; 2: near examples left out
PRIMARY = {INSTANCES: "mask_map50", REGIONS: "miou"}


def class_names(card: JsonObject) -> list[str]:
    """Give the classes a version knows, in the order of its card.

    Args:
        card: the card of the version.

    Returns:
        The class ids.
    """
    return [str(name) for name in card.get("classes") or []]


def side_summary(
    card: JsonObject, key: str, value: float | None, extra: JsonObject | None = None
) -> JsonObject:
    """Describe one side of a comparison of segmentation.

    Args:
        card: the card of the version.
        key: the name of its figure (``map50`` or ``miou``).
        value: the figure on the common images (None when it is not given).
        extra: more figures of the side.

    Returns:
        ``{model, family, variant, licence, <key>, ...}``.
    """
    return {
        "model": card["number"],
        "family": card.get("family"),
        "variant": card.get("variant"),
        "licence": card.get("licence") or card.get("artefact", {}).get("licence"),
        key: None if value is None else number(value),
        **(extra or {}),
    }


def eligible(entries: Mapping[str, LabelEntry | None]) -> list[str]:
    """List the images still kept to measure.

    Args:
        entries: image id to label index entry.

    Returns:
        Their ids, sorted.
    """
    return sorted(
        image_id
        for image_id, entry in entries.items()
        if entry is not None and entry.in_evaluation and entry.reference is not None
    )
