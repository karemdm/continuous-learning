"""What a fine-tuning uses: the family, its variant, the components and the specs the worker is given."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from continuous_learning.core.errors_ml import (
    FamilyNotTrainable,
    FamilyParamsInvalid,
)
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.threads import cpu_threads
from continuous_learning.ml.catalog.component_types import Component, Variant
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import (
    Families,
    Family,
    check_ready,
    resolve_params,
    runnable_kinds,
)
from continuous_learning.ml.core.protocol import PROTOCOL_VERSION
from continuous_learning.ml.envs.devices import CPU, DeviceProbe, device_kind, resolve_device

FINETUNE = "finetune"


WEIGHTS_FILE = "weights/model.pt"
DEFAULT_FAMILY = "cls-finetune-timm"


@dataclass(frozen=True)
class Choice:
    """What a training runs: the family, its variant, the component behind it and the parameters.

    Attributes:
        family: the family.
        variant: the variant of the manifest.
        component: the component whose weights the variant starts from.
        component_variant: the variant of the component.
        device: the resolved device.
        params: the resolved parameters.
    """

    family: Family
    variant: dict[str, Any]
    component: Component
    component_variant: Variant
    device: str
    params: dict[str, Any]


def choose(
    families: Families,
    components: Components,
    devices: DeviceProbe,
    family_id: str,
    variant_id: str | None,
    device: str,
    params: dict[str, Any],
) -> Choice:
    """Resolve the family, variant, device and parameters of a training, refusing what cannot run.

    Args:
        families: the family catalogue.
        components: the component catalogue.
        devices: the device probe.
        family_id: the family.
        variant_id: the variant, or None for the default of the device kind.
        device: ``auto`` or a device id.
        params: the parameter values given.

    Returns:
        The choice.

    Raises:
        FamilyNotFound: if the family does not exist.
        FamilyNotTrainable: if it does not fine-tune.
        DeviceUnavailable: if the device was not detected.
        MlPythonUnavailable: if the ML Python does not answer.
        FamilyNotInstalled: if a module is missing.
        FamilyDeviceNotSupported: if the family does not run on the device.
        FamilyParamsInvalid: if a parameter, the variant or the image size is not allowed.
        ComponentNotFound: if the variant names an unknown component.
    """
    family = families.get(family_id)
    if family.approach != FINETUNE:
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
            raise FamilyParamsInvalid(family.id, "variant")
    component, component_variant = components.find(str(variant.get("component_variant", "")))
    if component_variant is None:
        raise FamilyParamsInvalid(family.id, "variant")
    try:
        component.size_of(int(values.get("image_size", component.preprocessing["size"])))
    except ValueError as error:
        raise FamilyParamsInvalid(family.id, "image_size") from error
    return Choice(family, variant, component, component_variant, resolved, values)


def trainable_support(support: dict[str, str], minimum: int) -> tuple[dict[str, str], dict[str, int]]:
    """Keep the examples of the classes that have enough of them.

    Args:
        support: image id to class id.
        minimum: the least examples a class needs.

    Returns:
        The examples kept and, for each class left out, its count.
    """
    counts = Counter(support.values())
    kept = {image_id: name for image_id, name in support.items() if counts[name] >= minimum}
    left_out = {name: count for name, count in sorted(counts.items()) if count < minimum}
    return kept, left_out


def data_fingerprint(family: str, variant: str, support: dict[str, str]) -> str:
    """Fingerprint the training data of one class per image: the same images and classes give the same text.

    An image id is the hash of its bytes, so a changed image is another id.

    Args:
        family: the family id.
        variant: the variant id.
        support: image id to class id.

    Returns:
        The first 16 hex digits of a SHA-256.
    """
    text = json.dumps([family, variant, sorted(support.items())], separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


GEOMETRY_DIGITS = 1  # decimals kept of a coordinate: a move below a tenth of a pixel is the same label


def rounded(value: Any) -> Any:
    """Round every number of a label to ``GEOMETRY_DIGITS`` decimals, inside lists and objects too.

    Args:
        value: a value of a dataset view line.

    Returns:
        The same value with its numbers as rounded floats and the keys of its objects sorted.
    """
    if isinstance(value, int | float) and not isinstance(value, bool):
        return round(float(value), GEOMETRY_DIGITS)
    if isinstance(value, dict):
        return {str(key): rounded(value[key]) for key in sorted(value)}
    if isinstance(value, list | tuple):
        return [rounded(item) for item in value]
    return value


def lines_fingerprint(family: str, variant: str, lines: list[JsonObject]) -> str:
    """Fingerprint the labels of a set of objects: equal text means the same images and the same labels.

    An image id is the hash of its bytes, so a changed image is another id. Each line keeps its objects (class
    and geometry, rounded), the classes marked absent and the complete mark, so moving, adding or deleting a
    box or a mask gives another fingerprint.

    Args:
        family: the family id.
        variant: the variant id.
        lines: the dataset view lines (``{image_id, objects, absent, complete}``).

    Returns:
        The first 16 hex digits of a SHA-256.
    """
    canonical = sorted(
        (
            str(line["image_id"]),
            bool(line.get("complete")),
            sorted(str(name) for name in line.get("absent", [])),
            sorted(json.dumps(rounded(item), separators=(",", ":")) for item in line.get("objects", [])),
        )
        for line in lines
    )
    text = json.dumps([family, variant, canonical], separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def component_spec(choice: Choice, weights: Path | None) -> JsonObject:
    """Describe the network a worker builds.

    Args:
        choice: the training choice.
        weights: the cached pretrained weights.

    Returns:
        ``{id, variant, model, size, mean, std, interpolation, weights}``.
    """
    preprocessing = choice.component.preprocessing
    return {
        "id": choice.component.id,
        "variant": choice.component_variant.id,
        "model": choice.component_variant.model,
        "size": int(choice.params.get("image_size", preprocessing["size"])),
        "mean": preprocessing["mean"],
        "std": preprocessing["std"],
        "interpolation": preprocessing["interpolation"],
        "weights": None if weights is None else str(weights),
    }


def worker_spec(
    job_id: str,
    family: Family,
    variant: str,
    device: str,
    op: str,
    params: dict[str, Any],
    component: JsonObject,
    inputs: JsonObject,
) -> JsonObject:
    """Write the spec of a fine-tuning operation.

    Args:
        job_id: the job.
        family: the family.
        variant: the variant id.
        device: the device id.
        op: ``fit``, ``predict`` or ``export``.
        params: the resolved parameters.
        component: the network (``component_spec``).
        inputs: the inputs of the operation.

    Returns:
        The spec.
    """
    return {
        "protocol": PROTOCOL_VERSION,
        "job": job_id,
        "op": op,
        "family": family.id,
        "family_version": family.version,
        "worker": str(family.worker),
        "variant": variant,
        "device": device,
        "threads": cpu_threads() if device == CPU else 0,
        "seed": int(params.get("seed", 0)),
        "params": params,
        "component": component,
        "inputs": inputs,
        "out_dir": "out",
    }
