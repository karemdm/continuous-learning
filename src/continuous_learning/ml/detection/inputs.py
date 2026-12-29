"""The inputs of a detection worker: the cached embeddings and masks, and the source of the version."""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import (
    Families,
)
from continuous_learning.ml.catalog.weights import require_consent_all
from continuous_learning.ml.core.operation import operation_spec
from continuous_learning.ml.core.patch_cache import enforce_ceiling, patch_cache_folder
from continuous_learning.ml.detection.choice import (
    DENSE_SIZE,
    DETECTOR,
    DINO_ROLE,
    MATCHING,
    SEGMENTER,
    DetectChoice,
    component_specs,
)
from continuous_learning.ml.detection.derived import is_derived, kind_of_source, open_source
from continuous_learning.ml.detection.derived_anomaly import anomaly_source_inputs
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.segmentation.sam_cache import DEFAULT_PRECISION, SamCache
from continuous_learning.ml.versions.models import read_support

MATCHING_CACHE = Path("cache") / "matching"
REGIONS_SIDE = 1024  # the longest side of the masks the regions are found on (_sam_masks.WORK_SIDE)


def cache_inputs(root: Path, choice: DetectChoice) -> JsonObject:
    """Give a matching worker its cache folders: the regions per image and the SAM embeddings of the support.

    The regions folder is named after everything that changes them (SAM variant, points per side, the side
    of the masks, DINOv2 variant and input size; for a detector that matches by example, its variant and
    input size), so another choice never reads them.

    Args:
        root: the workspace.
        choice: the training choice.

    Returns:
        ``{cache, sam_cache}`` for a family with a segmenter, ``{cache}`` for a detector that matches by
        example (OWLv2); empty for the others.
    """
    roles = {component.kind: (component, variant) for component, variant in choice.parts}
    if SEGMENTER not in roles:
        if choice.family.approach != MATCHING or DETECTOR not in roles:
            return {}
        detector, detector_variant = roles[DETECTOR]
        config = detector.variant_config(detector_variant)
        size = int(config.get("resolution", detector.preprocessing["size"]))
        return {"cache": str(root / MATCHING_CACHE / f"{detector.id}-{detector_variant.id}-{size}")}
    sam, sam_variant = roles[SEGMENTER]
    points = int(choice.params.get("points_per_side", 32))
    names = [f"{sam.id}-{sam_variant.id}", f"p{points}", f"w{REGIONS_SIDE}"]
    names += [
        f"{component.id}-{variant.id}-{DENSE_SIZE}"
        for component, variant in choice.parts
        if component.kind != SEGMENTER
    ]
    cache = SamCache(root, sam.id, sam_variant.id, DEFAULT_PRECISION)
    return {"cache": str(root / MATCHING_CACHE / "_".join(names)), "sam_cache": str(cache.folder)}


def keep_sam_cache(root: Path, choice: DetectChoice, keep: Sequence[str]) -> None:
    """Bring the SAM cache back under its ceiling after a matching job, keeping the support images.

    Args:
        root: the workspace.
        choice: the training choice.
        keep: the image ids whose embeddings stay.
    """
    for component, variant in choice.parts:
        if component.kind == SEGMENTER:
            SamCache(root, component.id, variant.id, DEFAULT_PRECISION).enforce_ceiling(keep)


def attach_source(
    images: Images,
    families: Families,
    devices: DeviceProbe,
    components: Components | None,
    project_id: str,
    annotation_type: str,
    choice: DetectChoice,
    card: JsonObject | None = None,
) -> DetectChoice:
    """Give a family that derives boxes the region version it follows (any other choice stays as it is).

    Args:
        images: the image store.
        families: the family catalogue.
        devices: the device probe.
        components: the component catalogue; None reads the in-tree one.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        choice: the choice.
        card: the card of a version being predicted or measured again: its recorded source is followed; None
            takes the current region version (a new training).

    Returns:
        The choice with its ``source``.

    Raises:
        DerivedSourceMissing: if there is no region version to follow.
        FamilyNotInstalled: if the source family lacks a module.
        FamilyDeviceNotSupported: if the source family does not run on the device.
        WeightsConsentRequired: if the networks of the source are not downloaded.
    """
    if not is_derived(choice.family):
        return choice
    recorded: dict[str, Any] = dict((card or {}).get("source") or {})
    project_dir = images.projects.path_of(project_id)
    kind = kind_of_source(
        project_dir,
        families,
        str(choice.params.get("source", "auto")),
        recorded.get("type") if card is not None else None,
    )
    source = open_source(
        images.projects.get(project_id),
        project_dir,
        families,
        components or Components(),
        annotation_type,
        devices.get(),
        choice.device,
        recorded.get("model") if card is not None else None,
        recorded.get("class_map") if card is not None else None,
        kind,
    )
    require_consent_all(images.projects.workspace.root, source.parts, False)
    return replace(choice, source=source)


def source_inputs(root: Path, choice: DetectChoice, context: JobContext) -> JsonObject:
    """Describe the region version a derived family follows, as the spec of its ``predict``.

    Args:
        root: the workspace.
        choice: the choice (its ``source``).
        context: the job context.

    Returns:
        ``{source, class_map}`` for a family that derives boxes; empty for the others.
    """
    source = choice.source
    if source is None:
        return {}
    if source.scale is not None:
        return anomaly_source_inputs(root, source, choice.device, context)
    spec_choice = DetectChoice(source.family, source.variant, choice.device, source.params, source.parts)
    component = component_specs(root, spec_choice, False, context)
    inputs: JsonObject = {"classes": source.classes, "weights": str(source.weights)}
    cache = patch_cache_folder(root, source.params, component.get(DINO_ROLE) or {})
    if cache is not None:
        inputs["cache"] = str(cache)
    spec = operation_spec(context.job_id, source, choice.device, "predict", component, inputs)
    return {"source": spec, "class_map": source.class_map}


def keep_source_cache(root: Path, project_dir: Path, choice: DetectChoice) -> None:
    """Bring the patch cache of the region version back under its ceiling after a derived job.

    Args:
        root: the workspace.
        project_dir: the project folder.
        choice: the choice (its ``source``).
    """
    if choice.source is not None and choice.source.params.get("keep_patches"):
        enforce_ceiling(root, read_support(project_dir, choice.source.number) or [])
