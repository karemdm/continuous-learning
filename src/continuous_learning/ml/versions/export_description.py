"""What ``model.json`` says next to an exported ``model.onnx``: one description per kind of version.

Every description has ``format_version``, the file, the opset, the input, the outputs, the classes (id and
name, in the order of the outputs), the preprocessing, the check of the worker and the card of the version; a
kind adds what a program needs to read its outputs (the head and the levels of a memory version, the
postprocessing of a detector or of a version of regions).
"""

from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.detection.choice import DetectChoice
from continuous_learning.ml.embeddings.embed import Extractor
from continuous_learning.ml.embeddings.heads import finite_or_none
from continuous_learning.ml.segmentation.mask_predictions import DEFAULT_REGION_THRESHOLD

FORMAT_VERSION = 1


def model_description(
    card: JsonObject, names: dict[str, str], component: JsonObject, check: JsonObject
) -> JsonObject:
    """Write what a program needs to use the exported file.

    Args:
        card: the card of the version.
        names: class id to class name.
        component: the network (``component_spec``).
        check: the result of the worker (``check``, ``check_reason``, ``max_difference``, ``opset``).

    Returns:
        The content of ``model.json``.
    """
    return {
        "format_version": FORMAT_VERSION,
        "file": "model.onnx",
        "opset": check.get("opset"),
        "input": {
            "name": "image",
            "shape": ["N", 3, component["size"], component["size"]],
            "dtype": "float32",
        },
        "output": {"name": "logits", "shape": ["N", len(card["classes"])], "then": "softmax"},
        "classes": [{"id": class_id, "name": names.get(class_id, class_id)} for class_id in card["classes"]],
        "preprocessing": {
            "decode": "8-bit RGB after the EXIF orientation",
            "resize": "the whole image to size x size (squash), bicubic",
            "size": component["size"],
            "scale": "pixel / 255",
            "mean": component["mean"],
            "std": component["std"],
            "layout": "NCHW",
        },
        "check": {
            "status": check.get("check"),
            "reason": check.get("check_reason", ""),
            "max_difference": check.get("max_difference"),
        },
        "card": card,
    }


def detector_description(
    card: JsonObject, names: dict[str, str], choice: DetectChoice, component: JsonObject, check: JsonObject
) -> JsonObject:
    """Write what a program needs to use the exported file of a detector.

    Args:
        card: the card of the version.
        names: class id to class name.
        choice: the family, variant and parameters of the version.
        component: the network (``component_specs``: ``detector``).
        check: the result of the worker (``size``, ``check``, ``check_reason``, ``max_difference``,
            ``opset``).

    Returns:
        The content of ``model.json``.
    """
    size = int(check.get("size") or component["size"])
    classes = len(card["classes"])
    return {
        "format_version": FORMAT_VERSION,
        "file": "model.onnx",
        "opset": check.get("opset"),
        "input": {"name": "image", "shape": ["N", 3, size, size], "dtype": "float32"},
        "outputs": [
            {"name": "scores", "shape": ["N", "queries", classes], "meaning": "probability of each class"},
            {"name": "boxes", "shape": ["N", "queries", 4], "meaning": "relative cx, cy, w, h"},
        ],
        "classes": [{"id": class_id, "name": names.get(class_id, class_id)} for class_id in card["classes"]],
        "preprocessing": {
            "decode": "8-bit RGB after the EXIF orientation",
            "resize": f"the whole image to size x size (squash), {component['interpolation']}",
            "size": size,
            "scale": "pixel / 255",
            "mean": component["mean"],
            "std": component["std"],
            "layout": "NCHW",
        },
        "postprocessing": {
            "box": "the best class of each query and its score; the box in pixels of the original image",
            "score_threshold": choice.score_threshold,
            "nms_iou": choice.nms_iou,
            "likely_from": (card.get("levels") or {}).get("likely_from"),
        },
        "check": {
            "status": check.get("check"),
            "reason": check.get("check_reason", ""),
            "max_difference": check.get("max_difference"),
        },
        "card": card,
    }


def memory_description(
    card: JsonObject, names: dict[str, str], extractor: Extractor, check: JsonObject
) -> JsonObject:
    """Write what a program needs to use the exported file of a memory version.

    Args:
        card: the card of the version.
        names: class id to class name.
        extractor: the backbone, its size and views.
        check: the result of the worker (``check``, ``check_reason``, ``max_difference``, ``opset``,
            ``classes``).

    Returns:
        The content of ``model.json``.
    """
    head: JsonObject = dict(card.get("head") or {})
    classes = [str(item) for item in check.get("classes", [])]
    preprocessing = extractor.component.preprocessing
    return {
        "format_version": FORMAT_VERSION,
        "file": "model.onnx",
        "opset": check.get("opset"),
        "input": {"name": "image", "shape": ["N", 3, extractor.size, extractor.size], "dtype": "float32"},
        "outputs": [
            {"name": "scores", "shape": ["N", len(classes)], "then": "the largest is the answer"},
            {"name": "distance", "shape": ["N"], "then": "Don't know from distance_threshold"},
        ],
        "head": head.get("head"),
        "levels": {
            "likely": "margin (best minus second best score) at least margin_threshold",
            "dont_know": "distance above distance_threshold",
            "margin_threshold": finite_or_none(float(check.get("margin_threshold", float("inf")))),
            "distance_threshold": finite_or_none(float(check.get("distance_threshold", float("inf")))),
        },
        "classes": [{"id": class_id, "name": names.get(class_id, class_id)} for class_id in classes],
        "preprocessing": {
            "decode": "8-bit RGB after the EXIF orientation",
            "resize": f"the whole image to size x size (squash), {preprocessing['interpolation']}",
            "size": extractor.size,
            "scale": "pixel / 255",
            "mean": preprocessing["mean"],
            "std": preprocessing["std"],
            "layout": "NCHW",
            "views": extractor.views,
        },
        "check": {
            "status": check.get("check"),
            "reason": check.get("check_reason", ""),
            "max_difference": check.get("max_difference"),
        },
        "card": card,
    }


def region_description(
    card: JsonObject, names: dict[str, str], component: JsonObject, check: JsonObject
) -> JsonObject:
    """Write what a program needs to use the exported file of a version of regions with a dense head.

    Args:
        card: the card of the version.
        names: class id to class name.
        component: the backbone (``component_specs``: ``dino``; its mean, std and interpolation).
        check: the result of the worker (``classes``, ``size``, ``grid``, ``check``, ``check_reason``,
            ``max_difference``, ``opset``).

    Returns:
        The content of ``model.json``.
    """
    params: JsonObject = dict(card.get("params") or {})
    classes = [str(item) for item in check.get("classes") or card["classes"]]
    size = int(check.get("size") or params.get("resolution") or component["size"])
    grid = [int(value) for value in check.get("grid") or []]
    thresholds = dict(params.get("class_thresholds") or {})
    return {
        "format_version": FORMAT_VERSION,
        "file": "model.onnx",
        "opset": check.get("opset"),
        "input": {"name": "image", "shape": ["N", 3, size, size], "dtype": "float32"},
        "output": {
            "name": "probs",
            "shape": ["N", len(classes), *grid],
            "meaning": "probability of each class on the patch grid, the background left out; the threshold "
            "each class chose on the examples is moved to 0.5",
        },
        "head": params.get("head"),
        "classes": [{"id": class_id, "name": names.get(class_id, class_id)} for class_id in classes],
        "preprocessing": {
            "decode": "8-bit RGB after the EXIF orientation",
            "resize": f"the whole image to size x size (squash), {component['interpolation']}",
            "size": size,
            "scale": "pixel / 255",
            "mean": component["mean"],
            "std": component["std"],
            "layout": "NCHW",
        },
        "postprocessing": {
            "resize": "each plane stretched to the original image, bilinear with pixel centres aligned "
            "(align_corners false) and the edges clamped",
            "class": "a pixel takes the class of the highest probability among the classes at or above their "
            "threshold; the background when none is",
            "region_threshold": float(params.get("region_threshold", DEFAULT_REGION_THRESHOLD)),
            "class_thresholds": {str(key): float(value) for key, value in thresholds.items()},
            "refine_edges": {"version": bool(params.get("refine_edges", False)), "in_file": False},
        },
        "check": {
            "status": check.get("check"),
            "reason": check.get("check_reason", ""),
            "max_difference": check.get("max_difference"),
        },
        "card": card,
    }
