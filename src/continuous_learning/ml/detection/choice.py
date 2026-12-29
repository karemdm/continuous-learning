"""What a detection learning uses: the family, its variant, the components it needs and their roles."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from continuous_learning.core.errors_ml import FamilyNotTrainable
from continuous_learning.core.phases import download_progress
from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.catalog.component_types import Component, Variant
from continuous_learning.ml.catalog.components import Components, variant_parts
from continuous_learning.ml.catalog.families import (
    Families,
    Family,
    check_ready,
    params_invalid,
    resolve_params,
    runnable_kinds,
)
from continuous_learning.ml.catalog.weights import (
    ensure_code,
    ensure_weights,
    require_code_consent,
    require_consent_all,
)
from continuous_learning.ml.core.finetune_choice import FINETUNE
from continuous_learning.ml.core.runner import Context
from continuous_learning.ml.detection.box_predictions import (
    DEFAULT_NMS_IOU,
    DEFAULT_SCORE_THRESHOLD,
)
from continuous_learning.ml.detection.derived import Source
from continuous_learning.ml.envs.devices import DeviceProbe, device_kind, resolve_device

BOXES = "boxes"
BOXES_KIND = "box"
MIN_CLASSES = 1
TUNED = "auto"  # a parameter left to the family, which tunes it on the support and reports it as ``tuned``

SEGMENTER = "segmenter"

DETECTOR = "detector"

MATCHING = "matching"  # the approach of a family that finds by example

SAM_ROLE = "sam"

DINO_ROLE = "dino"

DETECTOR_ROLE = "detector"

DENSE_SIZE = 448  # the DINOv2 input of a matching family: a 32 x 32 grid of patch tokens


@dataclass(frozen=True)
class DetectChoice:
    """What a detection training runs: the family, its variant, the device and the parameters.

    Attributes:
        family: the family.
        variant: the variant of the manifest.
        device: the resolved device.
        params: the resolved parameters.
    """

    family: Family
    variant: dict[str, Any]
    device: str
    params: dict[str, Any]
    parts: tuple[tuple[Component, Variant], ...] = ()
    tuned: Mapping[str, Any] = field(default_factory=dict)
    source: Source | None = None

    def value(self, name: str, default: float) -> float:
        """Give a numeric parameter of the core, the value the family tuned when it was left at ``auto``.

        Args:
            name: ``score_threshold`` or ``nms_iou``.
            default: the default of the core.

        Returns:
            The parameter, the tuned value for ``auto`` (the default before the family reported one).
        """
        given = self.params.get(name, default)
        if given is None or given == TUNED:
            return float(self.tuned.get(name, default))
        return float(given)

    @property
    def score_threshold(self) -> float:
        """Give the least score of a suggested box.

        Returns:
            The ``score_threshold`` parameter (tuned when left to the model), or the default of the core.
        """
        return self.value("score_threshold", DEFAULT_SCORE_THRESHOLD)

    @property
    def nms_iou(self) -> float:
        """Give the IoU of the non-maximum suppression.

        Returns:
            The ``nms_iou`` parameter (tuned when left to the model), or the default of the core.
        """
        return self.value("nms_iou", DEFAULT_NMS_IOU)


def is_detector(family: Family) -> bool:
    """Tell whether a family trains a detector the core can follow.

    Args:
        family: the family.

    Returns:
        True when it predicts boxes, learns from boxes and runs ``fit`` and ``predict`` in a worker.
    """
    operations = family.operations
    return (
        BOXES in family.produces
        and BOXES in family.needs.get("data", [])
        and operations.get("fit", {}).get("where") == "worker"
        and operations.get("predict", {}).get("where") == "worker"
    )


def choose(
    families: Families,
    devices: DeviceProbe,
    family_id: str,
    variant_id: str | None,
    device: str,
    params: dict[str, Any],
    components: Components | None = None,
    trainable: Callable[[Family], bool] = is_detector,
) -> DetectChoice:
    """Resolve the family, variant, device and parameters of a detection training.

    Args:
        families: the family catalogue.
        devices: the device probe.
        family_id: the family.
        variant_id: the variant, or None for the default of the device kind.
        device: ``auto`` or a device id.
        params: the parameter values given.
        components: the component catalogue (the networks a variant names in ``component_variants``); None
            reads the in-tree one.
        trainable: tells whether the core can follow a family (a detector by default;
        ``ml/segmentation/segment.py`` gives
            the one of the segmentation families).

    Returns:
        The choice.

    Raises:
        FamilyNotFound: if the family does not exist.
        FamilyNotTrainable: if ``trainable`` refuses it (by default: not a detector that trains in a worker).
        DeviceUnavailable: if the device was not detected.
        MlPythonUnavailable: if the ML Python does not answer.
        FamilyNotInstalled: if a module is missing.
        FamilyDeviceNotSupported: if the family does not run on the device.
        FamilyParamsInvalid: if a parameter or the variant is not allowed.
        ComponentNotFound: if a component the variant names is not in the catalogue.
    """
    family = families.get(family_id)
    if not trainable(family):
        raise FamilyNotTrainable(family.id)
    probe = devices.get()
    resolved = resolve_device(device, probe, runnable_kinds(family))
    check_ready(family, probe, resolved)
    kind = device_kind(resolved)
    values = resolve_params(family, params, kind)
    if variant_id is None:
        variant = next((item for item in family.variants if kind in item.get("default_for", [])), None)
        variant = variant or family.variants[0]
    else:
        variant = next((item for item in family.variants if item["id"] == variant_id), {})
        if not variant:
            raise params_invalid(family, "variant")
    parts = variant_parts(components or Components(), variant) if family.components else ()
    return DetectChoice(family, variant, resolved, values, parts)


def uses_own_weights(family: Family) -> bool:
    """Tell whether a version of the family predicts with the weights it trained.

    A fine-tuned version keeps its trained weights in its own folder; its worker builds the network from
    the architecture of the component and loads them, so the pretrained file the training started from is
    not read.

    Args:
        family: the family of the version.

    Returns:
        True for a fine-tuning family.
    """
    return family.approach == FINETUNE


def require_consent_to_run(
    workspace_root: Path, family: Family, parts: Sequence[tuple[Component, Variant]]
) -> None:
    """Refuse a prediction, a measure or an export that would download weights without consent.

    A fine-tuned version needs no weights (``uses_own_weights``): only the model code a component downloads on
    demand is checked for it.

    Args:
        workspace_root: the workspace.
        family: the family of the version.
        parts: ``(component, variant)`` pairs the job uses together.

    Raises:
        WeightsConsentRequired: if a download is needed (for a fine-tuned version, only of the code).
    """
    if uses_own_weights(family):
        require_code_consent(workspace_root, parts, False)
    else:
        require_consent_all(workspace_root, parts, False)


def component_specs(
    root: Path, choice: DetectChoice, consent: bool, context: Context, running: bool = False
) -> JsonObject:
    """Make the networks of a variant that names components ready and describe them for the worker.

    Args:
        root: the workspace.
        choice: the training choice (its ``parts``).
        consent: whether the person agreed to download the weights.
        context: the job or bench context (progress and cancel of the downloads).
        running: the job runs a version that exists (a prediction, a measure, an export): a fine-tuned one
            has its own weights, so its pretrained file is neither downloaded nor named in the spec.

    Returns:
        ``{sam: {...}, dino: {...}}`` (one entry per component, keyed by its role: ``sam`` for the segmenter,
        ``dino`` for the backbone, ``detector`` for a detector) with the model, input size, preprocessing and
        the cached weights file (a component with model code downloaded on demand also gets ``code``: its
        folder and the SHA-256 of its files; a detector also gets ``config``, its architecture, and its own
        input size; a backbone whose component names a ``config``, SegFormer, gets it too);
        empty for a family without components.

    Raises:
        WeightsConsentRequired: if a download is needed without consent.
        DownloadCancelled: if the job was cancelled during a download.
    """
    specs: JsonObject = {}
    own = running and uses_own_weights(choice.family)
    for component, variant in choice.parts:
        progress = download_progress(context)
        code = ensure_code(root, component, consent, progress, context.cancelled)
        weights = (
            None if own else ensure_weights(root, component, variant, consent, progress, context.cancelled)
        )
        preprocessing = component.preprocessing
        segmenter = component.kind == SEGMENTER
        spec: JsonObject = {
            "id": component.id,
            "variant": variant.id,
            "model": variant.model,
            "size": int(preprocessing["size"]) if segmenter else DENSE_SIZE,
            "mean": preprocessing["mean"],
            "std": preprocessing["std"],
            "interpolation": preprocessing["interpolation"],
            "weights": None if weights is None else str(weights),
        }
        if code is not None and component.code is not None:
            spec["code"] = {"root": str(code), "files": component.code.hashes()}
        config = component.variant_config(variant)
        if component.kind == DETECTOR:
            spec["size"] = int(config.pop("resolution", preprocessing["size"]))
            spec["config"] = config
            specs[DETECTOR_ROLE] = spec
        else:
            if config:  # a backbone built from its architecture (SegFormer)
                spec["config"] = config
            specs[SAM_ROLE if segmenter else DINO_ROLE] = spec
    return specs
