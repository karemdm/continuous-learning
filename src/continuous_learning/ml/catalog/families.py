"""Model families: read and validate their manifests, and say which ones the available devices can use.

A family is a folder ``ml/families/<id>/`` with a ``manifest.json`` (static JSON, read here without importing
torch or any code of the family) and a worker module that only the ML Python runs. Adding a family means
adding a folder; nothing here changes. An invalid manifest never breaks the catalogue: the family is listed as
damaged, with the reason, and never offered.

Status of a family, from the device probe (``ml/envs/devices.py``):

- ``not_available``: every detected device is ``no`` in its manifest;
- ``needs_extra``: the ML Python lacks a module of ``requires`` (install the ``extra``;
``ml/catalog/install.py``
  does it after the person agrees);
- ``licence_gate``: the licence is gated and must be accepted first;
- ``installed``: ready.

Parameters follow a small subset of JSON Schema (``integer``, ``number``, ``boolean``, ``string`` with
``enum``, ``minimum``, ``maximum``, ``default``) plus ``x-label`` and ``x-help`` (texts in pt and en, carried
by the manifest so a family brings its own texts), ``x-default-by-device``, ``x-advanced``, ``x-fingerprint``
(``extractor`` or ``config``), ``x-tuned``, ``x-auto`` (a number that may be left empty, so the model
chooses it), ``x-step`` and ``x-enum-labels`` (the text of each ``enum`` value, keyed by the value written
as text). The field and parameter checks live in ``manifest_checks``.
"""

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from continuous_learning.core.errors_ml import (
    FamilyDeviceNotSupported,
    FamilyLicenceGate,
    FamilyNotFound,
    FamilyNotInstalled,
    FamilyParamOutOfRange,
    FamilyParamsInvalid,
    FamilyRequiresGpu,
    MlPythonUnavailable,
)
from continuous_learning.ml.catalog.manifest_checks import (
    ManifestError,
    require,
    subset,
    texts,
    validate_params,
    value_fits,
)
from continuous_learning.ml.catalog.prefixes import TEST_PREFIX
from continuous_learning.ml.envs.devices import DEVICE_KINDS, Probe, device_kind
from continuous_learning.paths import FAMILIES_DIR, ML_DIR

LOGGER = logging.getLogger(__name__)

MANIFEST_FILE = "manifest.json"
MANIFEST_VERSION = 1
DEFAULT_WORKER = "worker.py"

# functionality -> prefixes of the family ids; ``fake`` is the prefix of test families. Segmentation has two:
# ``ins`` (the model gives each object) and ``sem`` (the model gives the class of each pixel), both available
# in a segmentation type.
PREFIXES: dict[str, tuple[str, ...]] = {
    "classification": ("cls",),
    "detection": ("det",),
    "segmentation": ("ins", "sem"),
    "anomaly": ("ano",),
    "interactive": ("int",),
}
# prefix -> the prediction type a family of that prefix must produce: its output
OUTPUTS: dict[str, str] = {"ins": "instance_masks", "sem": "region_probs"}
APPROACHES = frozenset({"memory", "matching", "finetune", "normal_only", "derived", "none"})
LICENCE_KINDS = frozenset({"permissive", "custom", "research_only"})
REFUSED_LICENCE_KINDS = frozenset({"copyleft"})
SUPPORT = frozenset({"good", "slow", "batch", "no"})
OPERATIONS = frozenset({"embed", "fit", "predict", "export", "encode", "decode", "self_check"})
WHERE = frozenset({"core", "worker"})
OPERATION_LANES = frozenset({"light", "device", "cpu"})
DATA = frozenset({"image_classes", "boxes", "masks", "normal_images", "defect_masks", "none"})
PRODUCES = frozenset(
    {"class_scores", "novelty", "boxes", "instance_masks", "region_probs", "anomaly_maps", "embeddings"}
)
ARTEFACTS = frozenset({"head", "bank", "references", "weights", "none"})
MATURITY = frozenset({"proven", "practical", "experimental"})
# the groups the picker shows above the networks, in order (also the order of the recommendation); "other"
# holds a family that names none (the test families among them) and comes last
GROUPS: tuple[str, ...] = ("dino", "clip", "distilled", "cnn", "domain", "other")
OTHER_GROUP = "other"
ID_PATTERN = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)+$")

INSTALLED = "installed"
NEEDS_EXTRA = "needs_extra"
NOT_AVAILABLE = "not_available"
LICENCE_GATE = "licence_gate"


@dataclass(frozen=True)
class Family:
    """A validated family.

    Attributes:
        id: the stable id (``cls-memory-dinov2``).
        version: ``family_version``, bumped when its behaviour changes.
        functionality: what it produces (``classification``...).
        approach: how it learns (``memory``...).
        name: its name per language.
        summary: one sentence per language.
        extra: the pip extra that installs its dependencies (empty when the core install is enough).
        requires: import names the ML Python must have.
        licence: the licence block of the manifest.
        devices: ``good``, ``slow``, ``batch`` or ``no`` per device kind.
        needs: what data it learns from.
        produces: its prediction types.
        operations: where and on which lane each operation runs.
        artefact: what a model version stores.
        variants: sizes or weight sets.
        params: the parameters schema.
        maturity: ``proven``, ``practical`` or ``experimental``.
        worker: the worker module file.
        components: shared networks it uses.
        group: the group of ``GROUPS`` the picker shows it under (``other`` when the manifest names none).
        recommended_for: the device kinds this family is the recommended one on, for its functionality.
        provides_scores: for a family that produces ``region_probs``, True when they are real per-pixel
            probabilities (the review may show the threshold slider and the region levels), False for hard
            masks; always False for any other output.
    """

    id: str
    version: int
    functionality: str
    approach: str
    name: dict[str, str]
    summary: dict[str, str]
    extra: str
    requires: tuple[str, ...]
    licence: dict[str, Any]
    devices: dict[str, str]
    needs: dict[str, Any]
    produces: tuple[str, ...]
    operations: dict[str, dict[str, Any]]
    artefact: str
    variants: tuple[dict[str, Any], ...]
    params: dict[str, Any]
    maturity: str
    worker: Path
    components: tuple[str, ...] = ()
    group: str = OTHER_GROUP
    recommended_for: tuple[str, ...] = ()
    provides_scores: bool = False

    def research_terms(self) -> str:
        """Give the page of the licence to accept before a first download, for a research-only family.

        A family can be research only while its components are not (Matcher over SAM and DINOv2, or SegFormer
        weights from the Hub with no code block of their own): the family then asks for the licence itself.

        Returns:
            The ``licence.source`` page when ``licence.research_only`` is true, else an empty string.
        """
        if not self.licence.get("research_only"):
            return ""
        return str(self.licence.get("source", ""))


@dataclass(frozen=True)
class Damaged:
    """A family folder whose manifest is invalid.

    Attributes:
        id: the folder name.
        field: the field at fault.
        reason: what is wrong.
    """

    id: str
    field: str
    reason: str


@dataclass(frozen=True)
class Availability:
    """What a family can do with the available devices.

    Attributes:
        status: ``installed``, ``needs_extra``, ``not_available`` or ``licence_gate``.
        missing: the modules of ``requires`` the ML Python lacks.
        devices: the detected devices it can run on, best first.
        recommended_device: the device to use (first ``good`` one, else the first usable), or None.
    """

    status: str
    missing: tuple[str, ...] = ()
    devices: tuple[str, ...] = ()
    recommended_device: str | None = None


def _licence(data: dict[str, Any]) -> dict[str, Any]:
    """Check the licence block.

    Args:
        data: the manifest.

    Returns:
        The licence block.

    Raises:
        ManifestError: if a field is missing, or the licence is copyleft (never integrated).
    """
    licence = require(data, "licence", dict)
    kind = require(licence, "kind", str, "licence.")
    if kind in REFUSED_LICENCE_KINDS:
        raise ManifestError("licence.kind", f"{kind} licences are refused")
    subset([kind], LICENCE_KINDS, "licence.kind")
    for key in ("code", "weights", "source"):
        require(licence, key, str, "licence.")
    for key in ("gated", "research_only", "verified"):
        require(licence, key, bool, "licence.")
    return dict(licence)


def _worker(data: dict[str, Any], folder: Path) -> Path:
    """Find the worker module of a family.

    Args:
        data: the manifest.
        folder: the family folder.

    Returns:
        The resolved path of the module.

    Raises:
        ManifestError: if the file does not exist or lies outside the ML folder.
    """
    relative = data.get("worker", DEFAULT_WORKER)
    if not isinstance(relative, str):
        raise ManifestError("worker", "must be a relative path")
    path = (folder / relative).resolve()
    if not path.is_file() or path.suffix != ".py" or not path.is_relative_to(ML_DIR):
        raise ManifestError("worker", "no worker module inside the ML folder")
    return path


def _operations(data: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Check the operations block.

    Args:
        data: the manifest.

    Returns:
        The operations.

    Raises:
        ManifestError: on an unknown operation, place or lane.
    """
    operations = require(data, "operations", dict)
    subset(operations, OPERATIONS, "operations")
    for name, operation in operations.items():
        if not isinstance(operation, dict):
            raise ManifestError(f"operations.{name}", "is not an object")
        subset([operation.get("where")], WHERE, f"operations.{name}.where")
        subset([operation.get("lane")], OPERATION_LANES, f"operations.{name}.lane")
    return {name: dict(operation) for name, operation in operations.items()}


def _variants(data: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    """Check the variants.

    Args:
        data: the manifest.

    Returns:
        The variants.

    Raises:
        ManifestError: if there is none, an id repeats, or a field is wrong.
    """
    variants = require(data, "variants", list)
    if not variants:
        raise ManifestError("variants", "needs at least one variant")
    seen: set[str] = set()
    for number, variant in enumerate(variants):
        where = f"variants.{number}."
        if not isinstance(variant, dict):
            raise ManifestError(where.rstrip("."), "is not an object")
        variant_id = require(variant, "id", str, where)
        if variant_id in seen:
            raise ManifestError(where + "id", f"{variant_id} repeats")
        seen.add(variant_id)
        require(variant, "label", str, where)
        subset(variant.get("default_for", []), frozenset(DEVICE_KINDS), where + "default_for")
    return tuple(variants)


def _recommended(data: dict[str, Any]) -> tuple[str, ...]:
    """Read ``recommended_for``: the device kinds the family is recommended on.

    Args:
        data: the manifest.

    Returns:
        The device kinds (none when the field is missing).

    Raises:
        ManifestError: if it is not a list of device kinds, or the family is research-only or gated.
    """
    found = data.get("recommended_for", [])
    if not isinstance(found, list) or not all(isinstance(kind, str) for kind in found):
        raise ManifestError("recommended_for", "must list device kinds")
    kinds = tuple(subset(found, frozenset(DEVICE_KINDS), "recommended_for"))
    licence = data.get("licence")
    restricted = isinstance(licence, dict) and bool(licence.get("research_only") or licence.get("gated"))
    if kinds and restricted:
        raise ManifestError("recommended_for", "a research-only or gated family is never recommended")
    return kinds


def _provides_scores(data: dict[str, Any], produces: Sequence[str]) -> bool:
    """Read ``provides_scores``: whether the probabilities of a ``region_probs`` family are real scores.

    Args:
        data: the manifest.
        produces: the prediction types of the family.

    Returns:
        The declared value; False when the field is missing in a family that does not produce regions.

    Raises:
        ManifestError: if it is not a boolean, is missing in a ``region_probs`` family, or is true in a family
            that does not produce ``region_probs``.
    """
    regions = "region_probs" in produces
    if "provides_scores" not in data:
        if regions:
            raise ManifestError("provides_scores", "is required for a family that produces region_probs")
        return False
    found = data["provides_scores"]
    if not isinstance(found, bool):
        raise ManifestError("provides_scores", "must be true or false")
    if found and not regions:
        raise ManifestError("provides_scores", "can be true only for a family that produces region_probs")
    return found


def validate_manifest(data: Any, folder: Path) -> Family:
    """Check a manifest against the family contract.

    Args:
        data: the parsed ``manifest.json``.
        folder: the family folder (its name must be the id).

    Returns:
        The family.

    Raises:
        ManifestError: at the first field that breaks the contract.
    """
    if not isinstance(data, dict):
        raise ManifestError("manifest", "is not a JSON object")
    if data.get("manifest_version") != MANIFEST_VERSION:
        raise ManifestError("manifest_version", f"must be {MANIFEST_VERSION}")
    family_id = require(data, "id", str)
    functionality = require(data, "functionality", str)
    subset([functionality], frozenset(PREFIXES), "functionality")
    prefix = family_id.split("-")[0]
    if not ID_PATTERN.match(family_id) or prefix not in (*PREFIXES[functionality], TEST_PREFIX):
        wanted = "|".join(PREFIXES[functionality])
        raise ManifestError("id", f"must be <{wanted}>-<approach>-<network> in lower case")
    if family_id != folder.name:
        raise ManifestError("id", f"differs from the folder name {folder.name}")
    version = require(data, "family_version", int)
    if version < 1:
        raise ManifestError("family_version", "must be 1 or more")
    devices = require(data, "devices", dict)
    if set(devices) != set(DEVICE_KINDS):
        raise ManifestError("devices", f"needs exactly {list(DEVICE_KINDS)}")
    subset(devices.values(), SUPPORT, "devices")
    needs = require(data, "needs", dict)
    subset(require(needs, "data", list, "needs."), DATA, "needs.data")
    requires = require(data, "requires", list)
    if not all(isinstance(name, str) and name for name in requires):
        raise ManifestError("requires", "must list import names")
    produces = subset(require(data, "produces", list), PRODUCES, "produces")
    if prefix in OUTPUTS and OUTPUTS[prefix] not in produces:
        raise ManifestError("produces", f"must have {OUTPUTS[prefix]} for a family {prefix}-*")
    return Family(
        id=family_id,
        version=version,
        functionality=functionality,
        approach=subset([require(data, "approach", str)], APPROACHES, "approach")[0],
        name=texts(data.get("name"), "name"),
        summary=texts(data.get("summary"), "summary"),
        extra=require(data, "extra", str),
        requires=tuple(requires),
        licence=_licence(data),
        devices=dict(devices),
        needs=dict(needs),
        produces=produces,
        operations=_operations(data),
        artefact=subset([require(data, "artefact", str)], ARTEFACTS, "artefact")[0],
        variants=_variants(data),
        params=validate_params(data.get("params")),
        maturity=subset([require(data, "maturity", str)], MATURITY, "maturity")[0],
        worker=_worker(data, folder),
        components=tuple(str(item) for item in data.get("components", [])),
        group=subset([data.get("group", OTHER_GROUP)], frozenset(GROUPS), "group")[0],
        recommended_for=_recommended(data),
        provides_scores=_provides_scores(data, produces),
    )


def load_manifest(folder: Path) -> Family:
    """Read and validate the manifest of a family folder.

    Args:
        folder: the family folder.

    Returns:
        The family.

    Raises:
        ManifestError: if the file is missing, not JSON, or breaks the contract.
    """
    try:
        data = json.loads((folder / MANIFEST_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ManifestError("manifest", f"unreadable: {type(error).__name__}") from error
    return validate_manifest(data, folder)


# How the interface names the choice of a variant (the size of the network).
VARIANT_LABEL = {"pt": "Tamanho", "en": "Size"}


def params_invalid(
    family: Family, name: str, value: Any = None
) -> FamilyParamsInvalid | FamilyParamOutOfRange:
    """Build the error of a refused parameter, naming the family and the parameter as the interface does.

    Args:
        family: the family.
        name: the parameter key, or ``variant`` for the size.
        value: the value refused, or None when it is not a value of the schema.

    Returns:
        The error, with the ids and the names per language: ``FamilyParamOutOfRange`` with the bounds for a
        number of a known parameter outside its range, else ``FamilyParamsInvalid``.
    """
    spec = family.params.get("properties", {}).get(name, {})
    label = VARIANT_LABEL if name == "variant" else spec.get("x-label") or name
    if "minimum" in spec and "maximum" in spec and value is not None:
        unbounded = {key: item for key, item in spec.items() if key not in ("minimum", "maximum")}
        if value_fits(unbounded, value):  # the right kind of value, only outside the range
            low, high = spec["minimum"], spec["maximum"]
            return FamilyParamOutOfRange(family.id, name, family.name, label, low, high)
    return FamilyParamsInvalid(family.id, name, family.name, label)


def _left_to_model(spec: dict[str, Any], value: Any) -> Any:
    """Read a value saved before the parameter took any number: ``auto`` or a number written as text.

    Args:
        spec: the schema of the parameter.
        value: the value given.

    Returns:
        None for ``auto`` or an empty text, the number for a number written as text, else the value as is,
        and only for a number with ``x-auto``.
    """
    if spec.get("x-auto") is not True or not isinstance(value, str):
        return value
    try:
        return None if value in ("auto", "") else float(value)
    except ValueError:
        return value


def resolve_params(family: Family, values: dict[str, Any], kind: str) -> dict[str, Any]:
    """Fill the parameters of a job from the values given and the defaults for the device.

    Args:
        family: the family.
        values: the values chosen (may be empty).
        kind: the device kind of the job (``cpu``, ``mps``, ``cuda``).

    Returns:
        Every parameter of the schema with its value; this is what the job and the model card record.

    Raises:
        FamilyParamsInvalid: on an unknown parameter or a value the schema does not allow.
        FamilyParamOutOfRange: on a number outside the range of its parameter.
    """
    properties: dict[str, dict[str, Any]] = family.params.get("properties", {})
    values = {name: _left_to_model(properties.get(name, {}), value) for name, value in values.items()}
    for name, value in values.items():
        if name not in properties or not value_fits(properties[name], value):
            raise params_invalid(family, name, value)
    resolved: dict[str, Any] = {}
    for name, spec in properties.items():
        default = spec.get("x-default-by-device", {}).get(kind, spec["default"])
        resolved[name] = values.get(name, default)
    return resolved


def availability(family: Family, probe: Probe) -> Availability:
    """Say what a family can do with the available devices.

    Args:
        family: the family.
        probe: the device probe answer.

    Returns:
        Its status, the missing modules and the usable devices.
    """
    usable = [device for device in probe.devices if family.devices.get(device.kind, "no") != "no"]
    good = [device.id for device in usable if family.devices[device.kind] == "good"]
    recommended = good[0] if good else (usable[0].id if usable else None)
    missing = tuple(probe.missing(family.requires))
    if not usable:
        status = NOT_AVAILABLE
    elif missing:
        status = NEEDS_EXTRA
    elif family.licence.get("gated"):
        status = LICENCE_GATE
    else:
        status = INSTALLED
    return Availability(status, missing, tuple(device.id for device in usable), recommended)


def families_to_reinstall(families: "Families", probe: Probe) -> frozenset[str]:
    """List the families whose extra is missing from the ML Python, so their versions need it installed again.

    Args:
        families: the catalogue.
        probe: the device probe answer.

    Returns:
        The ids of the families that name an extra and lack a module; none when the probe did not answer.
    """
    if not probe.ok:
        return frozenset()
    return frozenset(item.id for item in families.select() if item.extra and probe.missing(item.requires))


def runnable_kinds(family: Family) -> frozenset[str]:
    """List the device kinds a family runs on.

    Args:
        family: the family.

    Returns:
        The kinds that are not ``no`` in its manifest.
    """
    return frozenset(kind for kind, support in family.devices.items() if support != "no")


def check_ready(family: Family, probe: Probe, device: str) -> None:
    """Refuse to queue a job the family cannot run on the device.

    Args:
        family: the family.
        probe: the device probe answer.
        device: the resolved device id.

    Raises:
        MlPythonUnavailable: if the ML Python did not answer the probe.
        FamilyNotInstalled: if a required module is missing.
        FamilyRequiresGpu: if the family runs only on a GPU and no GPU can be used.
        FamilyDeviceNotSupported: if the family is ``no`` on that device.
        FamilyLicenceGate: if its licence must be accepted first.
    """
    if not probe.ok:
        raise MlPythonUnavailable(probe.python, str(probe.error_params.get("reason", "")))
    found = availability(family, probe)
    if found.missing:
        raise FamilyNotInstalled(family.id, family.extra, found.missing)
    if family.devices.get(device_kind(device), "no") == "no":
        if not found.devices:
            raise FamilyRequiresGpu(family.id)
        raise FamilyDeviceNotSupported(family.id, device)
    if found.status == LICENCE_GATE:
        raise FamilyLicenceGate(family.id)


@dataclass
class Families:
    """The catalogue of families read from one or more folders (the in-tree ``ml/families`` by default).

    Attributes:
        roots: folders whose sub-folders are families.
        families: the valid families by id.
        damaged: the folders whose manifest is invalid.
    """

    roots: Sequence[Path] = (FAMILIES_DIR,)
    families: dict[str, Family] = field(default_factory=dict)
    damaged: list[Damaged] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.reload()

    def reload(self) -> None:
        """Read every manifest again."""
        self.families, self.damaged = {}, []
        for root in self.roots:
            for folder in sorted(
                path for path in root.glob("*") if path.is_dir() and not path.name.startswith("_")
            ):
                try:
                    family = load_manifest(folder)
                except ManifestError as error:
                    LOGGER.warning("family %s is damaged: %s", folder.name, error)
                    self.damaged.append(Damaged(folder.name, error.field, error.reason))
                    continue
                if family.id in self.families:
                    self.damaged.append(Damaged(folder.name, "id", "repeats another family"))
                    continue
                self.families[family.id] = family

    def select(self, functionality: str | None = None) -> list[Family]:
        """List the valid families.

        Args:
            functionality: only those of this functionality; None lists all.

        Returns:
            The families sorted by id.
        """
        return [
            family
            for key, family in sorted(self.families.items())
            if functionality is None or family.functionality == functionality
        ]

    def get(self, family_id: str) -> Family:
        """Find a family.

        Args:
            family_id: its id.

        Returns:
            The family.

        Raises:
            FamilyNotFound: if no valid family has the id.
        """
        family = self.families.get(family_id)
        if family is None:
            raise FamilyNotFound(family_id)
        return family

    def requires(self) -> list[str]:
        """List every module the families need (what the device probe looks for).

        Returns:
            The import names, sorted, without repeats.
        """
        return sorted({name for family in self.families.values() for name in family.requires})
