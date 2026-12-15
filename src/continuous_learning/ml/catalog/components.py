"""Shared networks (components): read their files, choose a variant and fingerprint the embeddings they give.

A **component** is a network several families share (DINOv2 as the backbone of a classifier, of an anomaly
family and of a dense head; SigLIP 2 as the backbone of another classifier). Its file
``ml/components/<id>.json`` is static JSON the core reads without torch: the preprocessing, the output, the
worker module that runs it and, per variant, the model name and the **weights catalogue** (repository, pinned
revision, SHA-256, size, licence). The weights allow-list is the union of these catalogues: nothing else is
ever downloaded.

The **extractor fingerprint** (``extractor_fp``) names what produced an embedding: the component, its
version, the variant, the model, the SHA-256 of the weights, the input size and every preprocessing and output
choice (decode mode, resize policy, interpolation, mean, std, token, normalisation, dtype). Changing any of
them gives another fingerprint, so the embedding cache (``ml/embeddings/embeddings.py``) never mixes vectors
of two extractors.
"""

import hashlib
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from continuous_learning.core.errors import LANGUAGES
from continuous_learning.core.errors_ml import ComponentNotFound, ComponentNotInstalled, MlPythonUnavailable
from continuous_learning.ml.catalog.code import Code, CodeError, parse_code
from continuous_learning.ml.envs.devices import DEVICE_KINDS, Probe
from continuous_learning.paths import COMPONENTS_DIR, ML_DIR

LOGGER = logging.getLogger(__name__)

COMPONENT_VERSION = 1
# a backbone gives one vector per image; a segmenter (SAM 2.1) gives an image embedding that a decoder turns
# into masks from prompts; a detector is a whole pretrained detection network a family fine-tunes (RF-DETR) or
# matches by example (OWLv2)
KINDS = frozenset({"backbone", "segmenter", "detector", "dataset"})  # a dataset: images a family needs
DECODE_MODES = frozenset(
    {"rgb8_exif"}
)  # 8-bit RGB after the EXIF orientation (grey images repeat the channel)
# ``squash``: the whole image to size x size; ``pad``: padded at the bottom and right to a square first
# (OWLv2), so the shape is kept; nothing is cropped away by either
RESIZES = frozenset({"squash", "pad"})
INTERPOLATIONS = frozenset({"bicubic", "bilinear"})
# the class token of a ViT; the attention pooling head of a SigLIP tower; the global average pool of a CNN
# ``features``: the image embedding and the high-resolution features of a segmenter encoder, as they are
# ``boxes``: the boxes and class scores of a detector
TOKENS = frozenset({"cls", "map", "avg", "features", "boxes"})
NORMALISATIONS = frozenset({"l2", "none"})
DTYPES = frozenset({"float32"})
HEX40 = 40
DIRECT_HOSTS = (  # the only hosts, besides the hub, a file comes from
    "https://download.pytorch.org/models/",
    "https://github.com/ClaudiaCuttano/SANSA/releases/download/",
    "https://github.com/open-edge-platform/anomalib/releases/download/",
    "https://s3.amazonaws.com/fast-ai-imageclas/",
    "https://storage.googleapis.com/tips_data/",
)
HEX64 = 64
FP_LENGTH = 16  # hex digits of the extractor fingerprint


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


def _require(data: dict[str, Any], key: str, kind: type | tuple[type, ...], prefix: str = "") -> Any:
    """Read a required field of a given JSON type.

    Args:
        data: the JSON object.
        key: the field.
        kind: the accepted Python types.
        prefix: the path of ``data`` in the file, for the error.

    Returns:
        The value.

    Raises:
        ComponentError: if the field is missing or of another type.
    """
    value = data.get(key)
    if value is None or not isinstance(value, kind) or (isinstance(value, bool) and kind is int):
        raise ComponentError(prefix + key, "missing or of the wrong type")
    return value


def _one_of(value: Any, allowed: frozenset[str], name: str) -> str:
    """Check a value against the allowed strings.

    Args:
        value: the value.
        allowed: what is allowed.
        name: the field, for the error.

    Returns:
        The value.

    Raises:
        ComponentError: if it is not allowed.
    """
    if value not in allowed:
        raise ComponentError(name, f"{value!r} is not one of {sorted(allowed)}")
    return str(value)


def _is_hex(text: str, length: int) -> bool:
    """Tell whether a text is lower-case hex of a length.

    Args:
        text: the text.
        length: the length.

    Returns:
        True when it matches.
    """
    return len(text) == length and all(char in "0123456789abcdef" for char in text)


def _config(data: dict[str, Any], where: str = "") -> dict[str, Any]:
    """Check the optional ``config`` object of a component or a variant.

    Args:
        data: the component file or one of its variants.
        where: the prefix of the field in an error.

    Returns:
        A copy of the object; empty when there is none.

    Raises:
        ComponentError: if it is not an object.
    """
    value = data.get("config", {})
    if not isinstance(value, dict):
        raise ComponentError(where + "config", "must be an object")
    return dict(value)


def _weights(data: Any, where: str) -> Weights | None:
    """Check the weights of a variant.

    Args:
        data: the ``weights`` block, or None.
        where: the path of the block, for the error.

    Returns:
        The weights, or None when the variant downloads nothing.

    Raises:
        ComponentError: on a missing field, a revision that is not a pinned commit or a bad SHA-256.
    """
    if data is None:
        return None
    if not isinstance(data, dict):
        raise ComponentError(where, "is not an object")
    prefix = where + "."
    direct = data.get("direct", "")
    if direct and (not isinstance(direct, str) or not direct.startswith(DIRECT_HOSTS)):
        raise ComponentError(prefix + "direct", f"must be an address under {DIRECT_HOSTS[0]}")
    revision = data.get("revision", "") if direct else _require(data, "revision", str, prefix)
    sha256 = _require(data, "sha256", str, prefix)
    if not direct and not _is_hex(revision, HEX40):
        raise ComponentError(prefix + "revision", "must be a pinned commit (40 hex digits)")
    if not _is_hex(sha256, HEX64):
        raise ComponentError(prefix + "sha256", "must be 64 hex digits")
    size = _require(data, "bytes", int, prefix)
    if size < 1:
        raise ComponentError(prefix + "bytes", "must be positive")
    name = _require(data, "file", str, prefix)
    if "/" in name or "\\" in name or name.startswith("."):
        raise ComponentError(prefix + "file", "must be a plain file name")
    return Weights(
        file=name,
        repo=data.get("repo", "") if direct else _require(data, "repo", str, prefix),
        revision=revision,
        sha256=sha256,
        bytes=size,
        licence=_require(data, "licence", str, prefix),
        direct=direct,
    )


def _variants(data: dict[str, Any]) -> tuple[Variant, ...]:
    """Check the variants.

    Args:
        data: the component file.

    Returns:
        The variants.

    Raises:
        ComponentError: if there is none, an id or alias repeats, or a field is wrong.
    """
    items = _require(data, "variants", list)
    if not items:
        raise ComponentError("variants", "needs at least one variant")
    variants: list[Variant] = []
    for number, item in enumerate(items):
        where = f"variants.{number}."
        if not isinstance(item, dict):
            raise ComponentError(where.rstrip("."), "is not an object")
        default_for = tuple(_require(item, "default_for", list, where))
        for kind in default_for:
            _one_of(kind, frozenset(DEVICE_KINDS), where + "default_for")
        batch = _require(item, "batch", dict, where)
        if set(batch) != set(DEVICE_KINDS) or not all(
            isinstance(value, int) and not isinstance(value, bool) and value > 0 for value in batch.values()
        ):
            raise ComponentError(where + "batch", f"needs a positive size for each of {list(DEVICE_KINDS)}")
        dim = _require(item, "dim", int, where)
        if dim < 1:
            raise ComponentError(where + "dim", "must be positive")
        variants.append(
            Variant(
                id=_require(item, "id", str, where),
                alias=_require(item, "alias", str, where),
                label=_require(item, "label", str, where),
                model=_require(item, "model", str, where),
                dim=dim,
                params_m=float(_require(item, "params_m", (int, float), where)),
                default_for=default_for,
                batch=dict(batch),
                weights=_weights(item.get("weights"), where + "weights"),
                config=_config(item, where),
            )
        )
    for attribute in ("id", "alias"):
        values = [getattr(variant, attribute) for variant in variants]
        if len(set(values)) != len(values):
            raise ComponentError(f"variants.{attribute}", "repeats")
    return tuple(variants)


def _preprocessing(data: dict[str, Any]) -> dict[str, Any]:
    """Check the preprocessing block.

    Args:
        data: the component file.

    Returns:
        The block.

    Raises:
        ComponentError: on an unknown policy, a size that is not a multiple of ``multiple_of``, or a mean or
            std that is not three numbers.
    """
    block = _require(data, "preprocessing", dict)
    _one_of(block.get("decode_mode"), DECODE_MODES, "preprocessing.decode_mode")
    _one_of(block.get("resize"), RESIZES, "preprocessing.resize")
    _one_of(block.get("interpolation"), INTERPOLATIONS, "preprocessing.interpolation")
    multiple = _require(block, "multiple_of", int, "preprocessing.")
    sizes = _require(block, "sizes", list, "preprocessing.")
    size = _require(block, "size", int, "preprocessing.")
    if (
        multiple < 1
        or not sizes
        or size not in sizes
        or not all(isinstance(item, int) and item > 0 and item % multiple == 0 for item in sizes)
    ):
        raise ComponentError("preprocessing.sizes", "sizes must be multiples of multiple_of, size among them")
    for key in ("mean", "std"):
        values = _require(block, key, list, "preprocessing.")
        if len(values) != 3 or not all(isinstance(item, (int, float)) for item in values):
            raise ComponentError(f"preprocessing.{key}", "needs three numbers")
    return dict(block)


def _worker(data: dict[str, Any], folder: Path) -> Path:
    """Find the worker module of a component.

    Args:
        data: the component file.
        folder: the folder of the file.

    Returns:
        The resolved path of the module.

    Raises:
        ComponentError: if it is not a Python file inside the ML folder or the catalogue folder.
    """
    relative = _require(data, "worker", str)
    path = (folder / relative).resolve()
    inside = path.is_relative_to(ML_DIR) or path.is_relative_to(folder.resolve())
    if not path.is_file() or path.suffix != ".py" or not inside:
        raise ComponentError("worker", "no worker module inside the ML folder")
    return Path(path)


def validate_component(data: Any, path: Path) -> Component:
    """Check a component file against the contract.

    Args:
        data: the parsed file.
        path: the file (its stem must be the id).

    Returns:
        The component.

    Raises:
        ComponentError: at the first field that breaks the contract.
    """
    if not isinstance(data, dict):
        raise ComponentError("component", "is not a JSON object")
    version = _require(data, "component_version", int)
    if version < COMPONENT_VERSION:
        raise ComponentError("component_version", f"must be {COMPONENT_VERSION} or more")
    component_id = _require(data, "id", str)
    if component_id != path.stem:
        raise ComponentError("id", f"differs from the file name {path.name}")
    names = _require(data, "name", dict)
    if not all(isinstance(names.get(lang), str) and names[lang] for lang in LANGUAGES):
        raise ComponentError("name", f"needs a text in {', '.join(LANGUAGES)}")
    requires = _require(data, "requires", list)
    if not all(isinstance(item, str) and item for item in requires):
        raise ComponentError("requires", "must list import names")
    licence = _require(data, "licence", dict)
    for key in ("code", "weights", "source"):
        _require(licence, key, str, "licence.")
    output = _require(data, "output", dict)
    _one_of(output.get("token"), TOKENS, "output.token")
    _one_of(output.get("normalise"), NORMALISATIONS, "output.normalise")
    _one_of(output.get("dtype"), DTYPES, "output.dtype")
    near_duplicates = data.get("near_duplicates", True)
    if not isinstance(near_duplicates, bool):
        raise ComponentError("near_duplicates", "must be true or false")
    try:
        code = parse_code(data)
    except CodeError as error:
        raise ComponentError("code", str(error)) from error
    return Component(
        id=component_id,
        version=version,
        kind=_one_of(data.get("kind"), KINDS, "kind"),
        name={lang: str(names[lang]) for lang in LANGUAGES},
        extra=_require(data, "extra", str),
        requires=tuple(requires),
        worker=_worker(data, path.parent),
        licence=dict(licence),
        preprocessing=_preprocessing(data),
        output={key: str(value) for key, value in output.items()},
        variants=_variants(data),
        near_duplicates=near_duplicates,
        config=_config(data),
        code=code,
    )


def load_component(path: Path) -> Component:
    """Read and validate a component file.

    Args:
        path: the ``<id>.json`` file.

    Returns:
        The component.

    Raises:
        ComponentError: if the file is unreadable, not JSON, or breaks the contract.
    """
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ComponentError("component", f"unreadable: {type(error).__name__}") from error
    return validate_component(data, path)


def extractor_description(
    component: Component, variant: Variant, size: int, views: int = 1
) -> dict[str, Any]:
    """Write down everything that decides an embedding.

    Args:
        component: the component.
        variant: the variant.
        size: the input size in pixels.
        views: how many rotated views are averaged (1: none; 4 or 8 for images without orientation). It is
            part of the description only above 1, so the embeddings cached before the option stay valid.

    Returns:
        The fields the fingerprint hashes (also kept next to the cached embeddings).
    """
    preprocessing = component.preprocessing
    description: dict[str, Any] = {
        "component": component.id,
        "component_version": component.version,
        "variant": variant.id,
        "model": variant.model,
        "weights_sha256": variant.weights.sha256 if variant.weights else None,
        "dim": variant.dim,
        "size": size,
        "decode_mode": preprocessing["decode_mode"],
        "resize": preprocessing["resize"],
        "interpolation": preprocessing["interpolation"],
        "mean": [float(value) for value in preprocessing["mean"]],
        "std": [float(value) for value in preprocessing["std"]],
        "token": component.output["token"],
        "normalise": component.output["normalise"],
        "dtype": component.output["dtype"],
    }
    if views > 1:
        description["views"] = views
    return description


def extractor_fingerprint(description: dict[str, Any]) -> str:
    """Hash an extractor description.

    Args:
        description: what ``extractor_description`` gives.

    Returns:
        The first 16 hex digits of the SHA-256 of its canonical JSON.
    """
    text = json.dumps(description, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:FP_LENGTH]


def check_installed(component: Component, probe: Probe) -> None:
    """Refuse to queue work the ML Python cannot run.

    Args:
        component: the component.
        probe: the device probe answer.

    Raises:
        MlPythonUnavailable: if the ML Python did not answer the probe.
        ComponentNotInstalled: if a required module is missing.
    """
    if not probe.ok:
        raise MlPythonUnavailable(probe.python, str(probe.error_params.get("reason", "")))
    missing = probe.missing(component.requires)
    if missing:
        raise ComponentNotInstalled(component.id, component.extra, missing)


@dataclass
class Components:
    """The catalogue of components read from one or more folders (the in-tree ``ml/components`` by default).

    Attributes:
        roots: folders whose ``*.json`` files are components.
        components: the valid components by id.
        damaged: the files whose content is invalid, with the reason.
    """

    roots: Sequence[Path] = (COMPONENTS_DIR,)
    components: dict[str, Component] = field(default_factory=dict)
    damaged: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.reload()

    def reload(self) -> None:
        """Read every component file again."""
        self.components, self.damaged = {}, {}
        for root in self.roots:
            for path in sorted(root.glob("*.json")):
                try:
                    component = load_component(path)
                except ComponentError as error:
                    LOGGER.warning("component %s is damaged: %s", path.name, error)
                    self.damaged[path.stem] = str(error)
                    continue
                if component.id in self.components:
                    self.damaged[path.stem] = "id repeats another component"
                    continue
                self.components[component.id] = component

    def get(self, component_id: str) -> Component:
        """Find a component.

        Args:
            component_id: its id.

        Returns:
            The component.

        Raises:
            ComponentNotFound: if no valid component has the id.
        """
        component = self.components.get(component_id)
        if component is None:
            raise ComponentNotFound(component_id)
        return component

    def find(self, name: str) -> tuple[Component, Variant | None]:
        """Find a component from what a person typed: an id, ``<id>:<variant>`` or a variant alias.

        Args:
            name: ``dinov2``, ``dinov2:vits14`` or ``dinov2-s``.

        Returns:
            The component and the variant named (None when only the component was named).

        Raises:
            ComponentNotFound: if nothing matches.
        """
        component_id, _, variant_id = name.partition(":")
        if component_id in self.components:
            component = self.components[component_id]
            return component, component.variant(variant_id) if variant_id else None
        for component in self.components.values():
            for variant in component.variants:
                if variant.alias == name:
                    return component, variant
        raise ComponentNotFound(name)

    def requires(self) -> list[str]:
        """List every module the components need (what the device probe looks for).

        Returns:
            The import names, sorted, without repeats.
        """
        return sorted({name for item in self.components.values() for name in item.requires})


def variant_parts(components: Components, variant: dict[str, Any]) -> tuple[tuple[Component, Variant], ...]:
    """Resolve the components a variant of a family uses together (``component_variants``).

    A matching family, for example, names a SAM 2.1 variant and a DINOv2 variant.

    Args:
        components: the component catalogue.
        variant: the variant of the family manifest.

    Returns:
        ``(component, variant)`` pairs in the order of the manifest; empty for a variant without
        ``component_variants``.

    Raises:
        ComponentNotFound: if a name does not name a component variant.
    """
    parts: list[tuple[Component, Variant]] = []
    for name in variant.get("component_variants") or []:
        component, found = components.find(str(name))
        if found is None:
            raise ComponentNotFound(str(name))
        parts.append((component, found))
    return tuple(parts)
