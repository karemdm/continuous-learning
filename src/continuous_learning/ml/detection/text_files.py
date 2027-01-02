"""The files of the suggestions by text: the OWLv2 weights and the two files of its tokenizer.

The text tower of OWLv2 is part of the ``model.safetensors`` of the component (``ml/components/owlv2.json``),
so a variant needs no second checkpoint; only the CLIP tokenizer of OWLv2 (``vocab.json`` and ``merges.txt``)
is not there. ``owl_text.json`` (next to this module) pins those two files like the weights of a component
(repository and commit, SHA-256, size and licence; ``catalog/components.py``). Each becomes a
``(component, variant)`` pair whose variant id says what it is (``text-vocab``, ``text-merges``), so the
cache, the checks and the consent answer are those of every other weight (``catalog/weights.py``), and the
two files are shared by the variants.
"""

import json
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

from continuous_learning.ml.catalog.component_types import Component, Variant, Weights
from continuous_learning.ml.catalog.components import Components, _weights
from continuous_learning.ml.envs.devices import device_kind

TEXT_FILE = Path(__file__).with_name("owl_text.json")
VOCAB_ID = "text-vocab"
MERGES_ID = "text-merges"
TOKENIZER_LABEL = "text tokenizer"  # what the person reads for the two files, in the consent


@dataclass(frozen=True)
class OwlText:
    """The pinned tokenizer of OWLv2.

    Attributes:
        component: the component id (``owlv2``).
        vocab: ``vocab.json``.
        merges: ``merges.txt``.
    """

    component: str
    vocab: Weights
    merges: Weights


def read_owl_text(path: Path = TEXT_FILE) -> OwlText:
    """Read and check the pinned files.

    Args:
        path: the JSON file.

    Returns:
        The tokenizer files.

    Raises:
        ComponentError: if a pinned file is not valid.
        ValueError: if a file is missing.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    vocab = _weights(data["files"]["vocab"], "files.vocab")
    merges = _weights(data["files"]["merges"], "files.merges")
    if vocab is None or merges is None:
        raise ValueError("owl_text.json must pin vocab and merges")
    return OwlText(component=str(data["component"]), vocab=vocab, merges=merges)


@cache
def default_owl_text() -> OwlText:
    """Read the pinned files of the application once.

    Returns:
        What ``read_owl_text`` gives for ``owl_text.json``.
    """
    return read_owl_text()


def text_parts(
    components: Components, pinned: OwlText, variant_id: str | None, device: str
) -> tuple[tuple[Component, Variant], ...]:
    """Give the weights of the variant and the two tokenizer files as ``(component, variant)`` pairs.

    Args:
        components: the catalogue.
        pinned: the tokenizer files.
        variant_id: the OWLv2 variant, or None for the default of the device.
        device: the device id.

    Returns:
        The weights of the variant, then ``vocab.json`` and ``merges.txt``.

    Raises:
        ComponentNotFound: if the component or the variant does not exist.
    """
    component = components.get(pinned.component)
    variant = component.variant(variant_id) if variant_id else component.default_variant(device_kind(device))
    return (
        (component, variant),
        (component, replace(variant, id=VOCAB_ID, label=TOKENIZER_LABEL, weights=pinned.vocab)),
        (component, replace(variant, id=MERGES_ID, label=TOKENIZER_LABEL, weights=pinned.merges)),
    )
