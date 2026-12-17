"""The parts of a shared network (component): its weights, its variants and the component itself.

``components.py`` reads and validates the files and keeps the catalogue; this module holds what a valid file
becomes, so the workers and the registry share one shape without importing the reader.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from continuous_learning.core.errors_ml import ComponentNotFound
from continuous_learning.ml.catalog.code import Code


class ComponentError(Exception):
    """A component file breaks the contract.

    Args:
        field: the field at fault.
        reason: what is wrong, in English.
    """

    def __init__(self, field: str, reason: str) -> None:
        super().__init__(f"{field}: {reason}")
        self.field = field
        self.reason = reason


@dataclass(frozen=True)
class Weights:
    """One pinned weights file of a variant.

    Attributes:
        file: the file name in the repository (``model.safetensors``).
        repo: the repository on the Hugging Face hub.
        revision: the pinned commit (40 hex digits).
        sha256: the SHA-256 of the file.
        bytes: its size.
        licence: its licence.
        direct: the full address of a file the official project hosts itself (torchvision), or empty for a
            file of the hub; the SHA-256 is checked either way.
    """

    file: str
    repo: str
    revision: str
    sha256: str
    bytes: int
    licence: str
    direct: str = ""

    def url(self, base: str) -> str:
        """Give the download address of the pinned file.

        Args:
            base: the hub address (``https://huggingface.co``).

        Returns:
            ``direct`` when the variant has one, else ``<base>/<repo>/resolve/<revision>/<file>``.
        """
        if self.direct:
            return self.direct
        return f"{base.rstrip('/')}/{self.repo}/resolve/{self.revision}/{self.file}"


@dataclass(frozen=True)
class Variant:
    """A size or weight set of a component.

    Attributes:
        id: the variant id (``vits14``).
        alias: a short name for the command line (``dinov2-s``).
        label: what the interface shows (``ViT-S/14``).
        model: the model name the worker builds (a timm name).
        dim: the length of an embedding.
        params_m: millions of parameters.
        default_for: the device kinds it is the default for.
        batch: images per batch for each device kind.
        weights: the pinned weights, or None for a network without a download (test components).
        config: what the worker needs to build the network of this variant (a detector: its architecture and
            input resolution, over the ``config`` of the component); empty for the others.
    """

    id: str
    alias: str
    label: str
    model: str
    dim: int
    params_m: float
    default_for: tuple[str, ...]
    batch: dict[str, int]
    weights: Weights | None
    config: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Component:
    """A validated component.

    Attributes:
        id: the stable id (``dinov2``).
        version: ``component_version``; bumped when what it computes changes for the same choices.
        kind: ``backbone`` or ``segmenter``.
        name: its name per language.
        extra: the pip extra that installs its dependencies.
        requires: import names the ML Python must have.
        worker: the worker module that runs it.
        licence: code and weights licences and the source.
        preprocessing: decode mode, resize, interpolation, sizes, mean and std.
        output: token, normalisation and dtype of the embedding.
        variants: its variants.
        near_duplicates: whether the embed job groups the near-duplicates of a project from its embeddings.
            The threshold of the groups (``ml/core/groups.py``) was chosen on DINOv2 embeddings; a component
            whose embeddings are much closer to each other (SigLIP 2) sets ``"near_duplicates": false`` in
            its file, and its embed job leaves the groups of the project as they are.
        config: what every variant shares to build the network (a detector); empty for the others.
        code: the model code downloaded on demand (``ml/catalog/code.py``), or None when the packages of the
            extra hold all of it.
    """

    id: str
    version: int
    kind: str
    name: dict[str, str]
    extra: str
    requires: tuple[str, ...]
    worker: Path
    licence: dict[str, Any]
    preprocessing: dict[str, Any]
    output: dict[str, str]
    variants: tuple[Variant, ...] = field(default_factory=tuple)
    near_duplicates: bool = True
    config: dict[str, Any] = field(default_factory=dict)
    code: Code | None = None

    def variant_config(self, variant: Variant) -> dict[str, Any]:
        """Give the configuration of a variant: the one of the component with the variant's over it.

        A nested object (``backbone_config``) is merged one level deep.

        Args:
            variant: a variant of this component.

        Returns:
            A new dictionary; empty when neither names a configuration.
        """
        merged: dict[str, Any] = {key: value for key, value in self.config.items()}
        for key, value in variant.config.items():
            base = merged.get(key)
            merged[key] = {**base, **value} if isinstance(base, dict) and isinstance(value, dict) else value
        return merged

    def variant(self, variant_id: str) -> Variant:
        """Find a variant.

        Args:
            variant_id: its id.

        Returns:
            The variant.

        Raises:
            ComponentNotFound: if the component has no such variant.
        """
        for variant in self.variants:
            if variant.id == variant_id:
                return variant
        raise ComponentNotFound(f"{self.id}:{variant_id}")

    def default_variant(self, kind: str) -> Variant:
        """Choose the variant of a device kind.

        Args:
            kind: ``cpu``, ``mps`` or ``cuda``.

        Returns:
            The first variant whose ``default_for`` names the kind, else the first variant.
        """
        return next((item for item in self.variants if kind in item.default_for), self.variants[0])

    def size_of(self, size: int | None, variant: Variant | None = None) -> int:
        """Check an input size.

        A variant whose checkpoint is fixed at one resolution says it in its ``config`` (``{"size": 384}``);
        that size is then the default and the only one allowed for it.

        Args:
            size: the size asked for, or None for the default.
            variant: the variant the size is for, or None for any of the component.

        Returns:
            The size.

        Raises:
            ValueError: if it is not one of ``preprocessing.sizes`` (the fixed size of the variant, if any).
        """
        fixed = variant.config.get("size") if variant is not None else None
        allowed = [int(fixed)] if fixed is not None else self.preprocessing["sizes"]
        default = int(fixed) if fixed is not None else int(self.preprocessing["size"])
        chosen = default if size is None else size
        if chosen not in allowed:
            raise ValueError(f"size {chosen} is not one of {allowed}")
        return chosen
