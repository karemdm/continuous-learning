"""Export a fine-tuned version of separate objects (instance masks) to ONNX, and say how to read the file.

A family of polygons and masks that fine-tunes a network per object (``ins-finetune-rfdetr``,
``ins-finetune-maskrcnn``) exports when its manifest declares an ``export`` that runs in its worker. The job
is the one of the regions (``model_export.run_region_export``): the worker loads the weights of the version,
writes ``model.onnx`` and checks it in ONNX Runtime against PyTorch; ``model.json`` says how to read the
outputs (``instance_description``)::

    RF-DETR     input "image" float32 (N, 3, size, size); outputs "scores" (N, queries, classes), "boxes"
                (N, queries, 4) relative (cx, cy, w, h) and "masks" (N, queries, grid, grid), the mask logits
    Mask R-CNN  input "image" float32 (3, h, w) in 0 to 1, any size; outputs "scores" (n,), "labels" (n,)
                from 1, "boxes" (n, 4) in pixels and "masks" (n, h, w), the probabilities pasted on the image

A version learned before its weights were kept is refused with ``model_not_exportable``; a family of separate
objects that does not fine-tune (by example, matching, derived) or does not export, with
``family_not_exportable``.
"""

from collections.abc import Callable
from functools import partial

from continuous_learning.core.errors_ml import FamilyNotExportable, ModelNotExportable
from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.catalog.components import Components, variant_parts
from continuous_learning.ml.catalog.families import Families, Family
from continuous_learning.ml.core.finetune_choice import FINETUNE
from continuous_learning.ml.detection.choice import DETECTOR_ROLE, DetectChoice
from continuous_learning.ml.envs.devices import CPU
from continuous_learning.ml.segmentation.state import is_segmenter, output_of
from continuous_learning.ml.versions.export_description import FORMAT_VERSION

INSTANCE_OUTPUT = "instance_masks"
WEIGHTS_ARTEFACT = "weights"
WORKER = "worker"
QUERIES = "queries"  # a file that gives every query (RF-DETR); else the objects it found (Mask R-CNN)
STRETCH_LOGITS = (
    "the mask logits of a query stretched to the original image, bilinear; a pixel is in the mask where the "
    "stretched logit is above 0 (a probability of 0.5)"
)
PASTED = "the probabilities are already pasted on the input image; a pixel is in the mask from mask_threshold"
BILINEAR = "bilinear"
MASK_THRESHOLD = 0.5  # what the worker of Mask R-CNN keeps of a pasted mask


def is_instance_card(card: JsonObject) -> bool:
    """Tell whether a card is the one of a fine-tuned version of separate objects.

    Args:
        card: the card of a version.

    Returns:
        True when its output is ``instance_masks`` and its approach ``finetune``.
    """
    return card.get("output") == INSTANCE_OUTPUT and card.get("approach") == FINETUNE


def exports_instances(family: Family) -> bool:
    """Tell whether the versions of a family of separate objects export.

    Args:
        family: the family.

    Returns:
        True for a segmentation family of instance masks that fine-tunes a network, keeps its weights and
        whose manifest declares an ``export`` that runs in its worker.
    """
    export = family.operations.get("export") or {}
    return (
        is_segmenter(family)
        and output_of(family) == INSTANCE_OUTPUT
        and family.approach == FINETUNE
        and family.artefact == WEIGHTS_ARTEFACT
        and export.get("where") == WORKER
    )


def instance_choice(families: Families, components: Components, card: JsonObject) -> DetectChoice:
    """Rebuild the choice of a fine-tuned version of separate objects, for its export.

    Args:
        families: the family catalogue.
        components: the component catalogue.
        card: the card of the version (``is_instance_card``).

    Returns:
        The family, variant (with its network), ``cpu`` and the parameters of the version.

    Raises:
        ModelNotExportable: if the version keeps no weights.
        FamilyNotExportable: if the family does not export.
    """
    number = int(card["number"])
    artefact = card.get("artefact") or {}
    if artefact.get("kind") != WEIGHTS_ARTEFACT or not artefact.get("files"):
        raise ModelNotExportable(number)
    family = families.get(str(card["family"]))
    if not exports_instances(family):
        raise FamilyNotExportable(number, family.id)
    variant = next(
        (item for item in family.variants if item["id"] == card["variant"]), {"id": card["variant"]}
    )
    parts = variant_parts(components, variant) if family.components else ()
    return DetectChoice(family, variant, CPU, dict(card["params"]), parts)


def instance_describer(
    card: JsonObject, names: dict[str, str], component: JsonObject
) -> Callable[[JsonObject], JsonObject] | None:
    """Give the description of the file of a fine-tuned version of separate objects.

    Args:
        card: the card of the version.
        names: class id to class name.
        component: the networks of the job (``component_specs``; the ``detector`` one is read).

    Returns:
        The result of the worker -> the content of ``model.json``, or None for any other version.
    """
    if not is_instance_card(card):
        return None
    return partial(instance_description, card, names, component.get(DETECTOR_ROLE) or {})


def query_layout(size: int, grid: int, classes: int, component: JsonObject) -> JsonObject:
    """Say what the file of RF-DETR takes and gives.

    Args:
        size: the input side.
        grid: the side of the grid of the mask logits.
        classes: how many classes.
        component: the network (its mean, std and interpolation).

    Returns:
        ``{input, outputs, preprocessing, objects, masks}``.
    """
    return {
        "input": {"name": "image", "shape": ["batch", 3, size, size], "dtype": "float32"},
        "outputs": [
            {
                "name": "scores",
                "shape": ["batch", "queries", classes],
                "meaning": "probability of each class",
            },
            {"name": "boxes", "shape": ["batch", "queries", 4], "meaning": "relative cx, cy, w, h"},
            {
                "name": "masks",
                "shape": ["batch", "queries", grid, grid],
                "meaning": "mask logits of each query",
            },
        ],
        "preprocessing": {
            "decode": "8-bit RGB after the EXIF orientation",
            "resize": f"the whole image to size x size (squash), {component.get('interpolation', BILINEAR)}",
            "size": size,
            "scale": "pixel / 255",
            "mean": component.get("mean"),
            "std": component.get("std"),
            "layout": "NCHW",
        },
        "objects": "the best class of each query and its score; class i of classes is column i of scores",
        "masks": STRETCH_LOGITS,
    }


def object_layout(size: int) -> JsonObject:
    """Say what the file of Mask R-CNN takes and gives.

    Args:
        size: the short side the network brings an image to inside.

    Returns:
        ``{input, outputs, preprocessing, objects, masks, mask_threshold}``.
    """
    return {
        "input": {"name": "image", "shape": [3, "height", "width"], "dtype": "float32"},
        "outputs": [
            {"name": "scores", "shape": ["objects"], "meaning": "score of each object, best first"},
            {
                "name": "labels",
                "shape": ["objects"],
                "meaning": "class of each object: label l is class l - 1",
            },
            {"name": "boxes", "shape": ["objects", 4], "meaning": "x0, y0, x1, y1 in pixels of the image"},
            {"name": "masks", "shape": ["objects", "height", "width"], "meaning": "mask probability"},
        ],
        "preprocessing": {
            "decode": "8-bit RGB after the EXIF orientation",
            "resize": "none: the image keeps its size; the network brings its short side to size inside",
            "size": size,
            "scale": "pixel / 255",
            "mean": None,
            "std": None,
            "layout": "CHW, one image",
        },
        "objects": "one per row, already suppressed by the network",
        "masks": PASTED,
        "mask_threshold": MASK_THRESHOLD,
    }


def instance_description(
    card: JsonObject, names: dict[str, str], component: JsonObject, check: JsonObject
) -> JsonObject:
    """Write what a program needs to use the exported file of a fine-tuned version of separate objects.

    Args:
        card: the card of the version.
        names: class id to class name.
        component: the network (``component_specs``: ``detector``).
        check: the result of the worker (``layout``, ``size``, ``grid``, ``check``, ``check_reason``,
            ``max_difference``, ``mask_difference``, ``opset``).

    Returns:
        The content of ``model.json``.
    """
    params: JsonObject = dict(card.get("params") or {})
    classes = [str(item) for item in card["classes"]]
    size = int(check.get("size") or component.get("size") or 0)
    if check.get("layout") == QUERIES:
        layout = query_layout(size, int(check.get("grid") or 0), len(classes), component)
    else:
        layout = object_layout(size)
    masks, objects, threshold = layout.pop("masks"), layout.pop("objects"), layout.pop("mask_threshold", None)
    return {
        "format_version": FORMAT_VERSION,
        "file": "model.onnx",
        "opset": check.get("opset"),
        **layout,
        "classes": [{"id": class_id, "name": names.get(class_id, class_id)} for class_id in classes],
        "postprocessing": {
            "objects": objects,
            "masks": masks,
            "mask_threshold": threshold,
            "score_threshold": params.get("score_threshold"),
            "nms_iou": params.get("nms_iou"),
            "likely_from": (card.get("levels") or {}).get("likely_from"),
        },
        "check": {
            "status": check.get("check"),
            "reason": check.get("check_reason", ""),
            "max_difference": check.get("max_difference"),
            "mask_difference": check.get("mask_difference"),
        },
        "card": card,
    }
