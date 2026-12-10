"""The spec of the anomaly version a derived family follows (``det-derived-regions`` with an anomaly source).

The worker of the derived family runs the ``predict`` of the anomaly family on the images (the bank of
the version is its input) and reads the patch maps it writes; this module writes that ``predict`` spec,
with the backbone files of the version, and the scale the maps are put on: ``(median, threshold)`` of the
version, where a map value at the threshold is 0.5 (``ml/anomaly/anomaly.py``, ``map_values``), so the region
threshold of the derived family means the same thing as for a region model.
"""

from pathlib import Path

from continuous_learning.core.phases import download_progress
from continuous_learning.core.scheduler import JobContext
from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.catalog.components import Component, Variant
from continuous_learning.ml.catalog.weights import ensure_weights
from continuous_learning.ml.detection.derived import Source
from continuous_learning.ml.detection.finetune_choice import worker_spec


def anomaly_source_inputs(root: Path, source: Source, device: str, context: JobContext) -> JsonObject:
    """Describe the anomaly version a derived family follows, as the spec of its ``predict``.

    Args:
        root: the workspace.
        source: the source (``scale`` is set: it is an anomaly version).
        device: the device id of the job.
        context: the job context.

    Returns:
        ``{source, class_map, anomaly}``: the spec of the ``predict`` of the anomaly family (its
        ``inputs`` get the images from the derived worker), the pairing of the classes and
        ``{median, threshold}``.
    """
    component, variant = source.parts[0] if source.parts else (None, None)
    weights = None
    extras: dict[str, Path] = {}
    if component is not None and variant is not None:
        weights = ensure_weights(
            root, component, variant, False, download_progress(context), context.cancelled
        )
        for extra, extra_variant in source.parts[1:]:
            found = ensure_weights(
                root, extra, extra_variant, False, download_progress(context), context.cancelled
            )
            if found is not None:
                extras[extra.id] = found
    median, threshold = source.scale or (0.0, 1.0)
    spec = worker_spec(
        context.job_id,
        source.family,
        str(source.variant["id"]),
        device,
        "predict",
        source.params,
        _component(source, weights, extras),
        {"bank": str(source.weights)},
    )
    return {
        "source": spec,
        "class_map": source.class_map,
        "anomaly": {"median": median, "threshold": threshold},
    }


def _component(source: Source, weights: Path | None, extras: dict[str, Path]) -> JsonObject:
    """Describe the backbone of the anomaly version for its worker (as ``anomaly/learn.component_spec`` does).

    Args:
        source: the source.
        weights: the cached weights of the backbone (None for a family with none).
        extras: the cached extra files by component id.

    Returns:
        ``{id, variant, model, weights, mean, std, interpolation}`` and ``extras`` when there are any; empty
        for a family with no backbone.
    """
    if not source.parts:
        return {}
    component: Component
    variant: Variant
    component, variant = source.parts[0]
    preprocessing = component.preprocessing
    found: JsonObject = {"extras": {name: str(path) for name, path in extras.items()}} if extras else {}
    return {
        **found,
        "id": component.id,
        "variant": variant.id,
        "model": variant.model,
        "weights": None if weights is None else str(weights),
        "mean": preprocessing["mean"],
        "std": preprocessing["std"],
        "interpolation": preprocessing["interpolation"],
    }
