"""What an anomaly learning uses: the family, its variant and the parameters the person set."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from continuous_learning.core.errors_ml import FamilyNotTrainable, FamilyParamsInvalid
from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.catalog.component_types import Component, Variant
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import (
    Families,
    Family,
    check_ready,
    resolve_params,
    runnable_kinds,
)
from continuous_learning.ml.envs.devices import AUTO, DeviceProbe, device_kind, resolve_device

ANOMALY_FAMILY = "ano-anomalydino"  # the family of a learning of the anomaly type that names none


ANOMALY_FUNCTIONALITY = "anomaly"


@dataclass(frozen=True)
class AnomalyChoice:
    """What a learning of the anomaly type runs: family, variant, network, device and parameters.

    Attributes:
        family: the family.
        variant: the variant of the manifest.
        component: the backbone component.
        component_variant: its variant.
        device: the resolved device.
        params: the resolved parameters.
        extras: the other files the variant downloads (``extra_components``: ``component:variant``), such as
            the images EfficientAD trains against.
    """

    family: Family
    variant: dict[str, Any]
    component: Component
    component_variant: Variant
    device: str
    params: dict[str, Any]
    extras: tuple[tuple[Component, Variant], ...] = ()


def choose(
    families: Families,
    devices: DeviceProbe,
    components: Components,
    family_id: str = ANOMALY_FAMILY,
    variant_id: str | None = None,
    device: str = AUTO,
    params: dict[str, Any] | None = None,
) -> AnomalyChoice:
    """Resolve the family, variant, backbone, device and parameters of a learning of the anomaly type.

    Args:
        families: the family catalogue.
        devices: the device probe.
        components: the component catalogue.
        family_id: the family (an anomaly family whose ``fit`` and ``predict`` run in a worker).
        variant_id: the variant, or None for the default of the device kind.
        device: ``auto`` or a device id.
        params: the parameter values given.

    Returns:
        The choice. A variant names its backbone variant with ``component_variant`` (``component:variant``),
        else the backbone variant of the same id.

    Raises:
        FamilyNotFound: if the family does not exist.
        FamilyNotTrainable: if it is not an anomaly family run by a worker.
        DeviceUnavailable: if the device was not detected.
        FamilyNotInstalled: if a module is missing.
        FamilyParamsInvalid: if a parameter or the variant is not allowed.
        ComponentNotFound: if the backbone or its variant is not in the catalogue.
    """
    family = families.get(family_id)
    operations = family.operations
    if (
        family.functionality != ANOMALY_FUNCTIONALITY
        or not family.components
        or operations.get("fit", {}).get("where") != "worker"
        or operations.get("predict", {}).get("where") != "worker"
    ):
        raise FamilyNotTrainable(family.id)
    probe = devices.get()
    resolved = resolve_device(device, probe, runnable_kinds(family))
    check_ready(family, probe, resolved)
    kind = device_kind(resolved)
    values = resolve_params(family, params or {}, kind)
    if variant_id is None:
        variant = next((item for item in family.variants if kind in item.get("default_for", [])), None)
        variant = variant or family.variants[0]
    else:
        variant = next((item for item in family.variants if item["id"] == variant_id), {})
        if not variant:
            raise FamilyParamsInvalid(family.id, "variant")
    named, _, inner = str(variant.get("component_variant", "")).partition(":")
    component = components.get(named or family.components[0])
    extras = []
    for name in variant.get("extra_components", []):
        extra_id, _, extra_variant = str(name).partition(":")
        extra = components.get(extra_id)
        extras.append(
            (extra, extra.variant(extra_variant) if extra_variant else extra.default_variant(resolved))
        )
    return AnomalyChoice(
        family,
        variant,
        component,
        component.variant(inner or str(variant["id"])),
        resolved,
        values,
        tuple(extras),
    )


def component_spec(
    weights: Path | None, choice: AnomalyChoice, extras: dict[str, Path] | None = None
) -> JsonObject:
    """Describe the backbone for the worker.

    Args:
        weights: the cached pretrained weights (None for a network without a download).
        choice: the learning choice.
        extras: the cached files of the extra components, by component id.

    Returns:
        ``{id, variant, model, weights, mean, std, interpolation}``, and ``extras`` (component id to path)
        when the variant has any.
    """
    preprocessing = choice.component.preprocessing
    found: JsonObject = {"extras": {name: str(path) for name, path in extras.items()}} if extras else {}
    return {
        **found,
        "id": choice.component.id,
        "variant": choice.component_variant.id,
        "model": choice.component_variant.model,
        "weights": None if weights is None else str(weights),
        "mean": preprocessing["mean"],
        "std": preprocessing["std"],
        "interpolation": preprocessing["interpolation"],
    }
