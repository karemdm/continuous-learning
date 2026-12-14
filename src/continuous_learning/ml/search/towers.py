"""The text towers of the image-text backbones: what the image search by text downloads and runs.

The image embeddings of SigLIP 2, Perception Encoder Core and TIPS share a space with the text of the same
network. The app stores only the image side (``ml/embeddings``); ``text_towers.json`` (next to this module)
names, for each variant of those components, the checkpoint that holds its text tower and, when the network
does not use the CLIP tokenizer OpenCLIP ships, the tokenizer file. Every file is pinned like the weights of a
component (repository and commit, or an official address, SHA-256, size and licence;
``catalog/components.py``) and is downloaded only with the person's consent through ``catalog/weights.py``:
each file becomes a ``(component, variant)`` pair whose variant id says what it is (``<variant>-text``,
``text-tokenizer``), so the cache, the checks and the consent answer are those of every other weight.
"""

import json
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

from continuous_learning.core.errors_ml import ComponentNotFound
from continuous_learning.ml.catalog.components import Component, Components, Variant, Weights, _weights

TOWERS_FILE = Path(__file__).with_name("text_towers.json")
TEXT_SUFFIX = "-text"
TOKENIZER_ID = "text-tokenizer"  # one cached tokenizer per component and file, shared by its variants


@dataclass(frozen=True)
class TextTower:
    """The text side of one variant of an image-text component.

    Attributes:
        component: the component id (``siglip2``).
        variant: the variant id (``vitb16``).
        loader: ``open_clip`` or ``tips`` (the code the text worker runs).
        model: the OpenCLIP architecture name, or the size letter of TIPS.
        context: the tokens per text.
        requires: the import names the ML Python needs.
        extra: the extra that installs them.
        weights: the checkpoint of the text tower.
        tokenizer: the tokenizer file, or None for the CLIP tokenizer of OpenCLIP.
    """

    component: str
    variant: str
    loader: str
    model: str
    context: int
    requires: tuple[str, ...]
    extra: str
    weights: Weights
    tokenizer: Weights | None


def read_towers(path: Path = TOWERS_FILE) -> tuple[TextTower, ...]:
    """Read and check the text towers.

    Args:
        path: the JSON file.

    Returns:
        The towers, in file order.

    Raises:
        ComponentError: if a pinned file is not valid.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    towers: list[TextTower] = []
    for number, item in enumerate(data["towers"]):
        where = f"towers.{number}."
        weights = _weights(item["weights"], where + "weights")
        if weights is None:
            continue
        towers.append(
            TextTower(
                component=str(item["component"]),
                variant=str(item["variant"]),
                loader=str(item["loader"]),
                model=str(item["model"]),
                context=int(item["context"]),
                requires=tuple(str(name) for name in item["requires"]),
                extra=str(item["extra"]),
                weights=weights,
                tokenizer=_weights(item.get("tokenizer"), where + "tokenizer"),
            )
        )
    return tuple(towers)


def find_tower(towers: tuple[TextTower, ...], component: str, variant: str) -> TextTower:
    """Find the text tower of a variant.

    Args:
        towers: what ``read_towers`` gave.
        component: the component id.
        variant: the variant id.

    Returns:
        The tower.

    Raises:
        ComponentNotFound: if the variant has no text tower (it cannot search by text).
    """
    for tower in towers:
        if tower.component == component and tower.variant == variant:
            return tower
    raise ComponentNotFound(f"{component}:{variant}{TEXT_SUFFIX}")


def text_parts(components: Components, tower: TextTower) -> tuple[tuple[Component, Variant], ...]:
    """Turn the files of a text tower into ``(component, variant)`` pairs for ``catalog/weights.py``.

    Args:
        components: the catalogue.
        tower: the tower.

    Returns:
        The checkpoint, then the tokenizer when there is one.
    """
    component = components.get(tower.component)
    variant = component.variant(tower.variant)
    parts = [(component, replace(variant, id=variant.id + TEXT_SUFFIX, weights=tower.weights))]
    if tower.tokenizer is not None:
        parts.append((component, replace(variant, id=TOKENIZER_ID, weights=tower.tokenizer)))
    return tuple(parts)


def searchable_components(towers: tuple[TextTower, ...]) -> list[str]:
    """List the components that can search by text, in file order.

    Args:
        towers: what ``read_towers`` gave.

    Returns:
        The component ids, without repeats.
    """
    return list(dict.fromkeys(tower.component for tower in towers))


@cache
def default_towers() -> tuple[TextTower, ...]:
    """Read the text towers of the application once.

    Returns:
        What ``read_towers`` gives for ``text_towers.json``.
    """
    return read_towers()
