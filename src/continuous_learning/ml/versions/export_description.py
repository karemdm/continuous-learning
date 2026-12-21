"""What ``model.json`` says next to an exported ``model.onnx``: one description per kind of version.

Every description has ``format_version``, the file, the opset, the input, the outputs (always a list under
``outputs``, one item per output of the file, so one reader takes every kind), the classes (id and
name, in the order of the outputs), the preprocessing, the check of the worker and the card of the version; a
kind adds what a program needs to read its outputs (the head and the levels of a memory version, the
postprocessing of a detector or of a version of regions, and the windows of a fine-tuned version of regions
that reads the image in tiles). ``stamped`` adds what ties the file to the app and the version: the SHA-256
and the size of ``model.onnx`` and the version of the app (the card carries the version and its data).
"""

import hashlib
from pathlib import Path

from continuous_learning import __version__
from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.detection.choice import DetectChoice
from continuous_learning.ml.embeddings.embed import Extractor
from continuous_learning.ml.embeddings.heads import finite_or_none
from continuous_learning.ml.segmentation.mask_predictions import DEFAULT_REGION_THRESHOLD

FORMAT_VERSION = 2  # 2: one ``outputs`` list for every kind (1 had ``output`` for some kinds)
HASH_CHUNK = 1 << 20
STRETCH = (
    "each plane stretched to the original image, bilinear with pixel centres aligned (align_corners false) "
    "and the edges clamped"
)
PIXEL_CLASS = (
    "a pixel takes the class of the highest probability among the classes at or above their threshold; the "
    "background when none is"
)
SQUASH = (
    "the whole image to size x size (squash), bilinear"  # the worker of the U-Net resizes with PIL bilinear
)
KEEP_SCALE = "none: the image keeps its scale and is read in windows of size x size (tiles)"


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
            "shape": ["batch", 3, component["size"], component["size"]],
            "dtype": "float32",
        },
        "outputs": [{"name": "logits", "shape": ["batch", len(card["classes"])], "then": "softmax"}],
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
        "input": {"name": "image", "shape": ["batch", 3, size, size], "dtype": "float32"},
        "outputs": [
            {
                "name": "scores",
                "shape": ["batch", "queries", classes],
                "meaning": "probability of each class",
            },
            {"name": "boxes", "shape": ["batch", "queries", 4], "meaning": "relative cx, cy, w, h"},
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
        "input": {"name": "image", "shape": ["batch", 3, extractor.size, extractor.size], "dtype": "float32"},
        "outputs": [
            {"name": "scores", "shape": ["batch", len(classes)], "then": "the largest is the answer"},
            {"name": "distance", "shape": ["batch"], "then": "Don't know from distance_threshold"},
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
        "input": {"name": "image", "shape": ["batch", 3, size, size], "dtype": "float32"},
        "outputs": [
            {
                "name": "probs",
                "shape": ["batch", len(classes), *grid],
                "meaning": "probability of each class on the patch grid, the background left out; the "
                "threshold each class chose on the examples is moved to 0.5",
            }
        ],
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
            "resize": STRETCH,
            "class": PIXEL_CLASS,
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


def tiles_description(size: int, tiles: JsonObject) -> JsonObject:
    """Say how the application reads an image in windows, so a program reads it the same way.

    Args:
        size: the side of a window (the input of the network).
        tiles: what the worker answered (``step``, ``max_side``).

    Returns:
        The ``tiles`` block of ``model.json``.
    """
    return {
        "size": size,
        "step": int(tiles["step"]),
        "max_side": int(tiles["max_side"]),
        "image": "the image keeps its scale; when its longest side is above max_side it is brought down to "
        "max_side, bilinear, before the normalisation",
        "windows": "windows of size x size start every step pixels from the top left, with one more flush "
        "with the right and the bottom edges; an image smaller than a window is padded at the right and the "
        "bottom with 0 after the normalisation",
        "merge": "the planes of the windows are averaged where they overlap, then cut to the image",
    }


def finetuned_region_description(
    card: JsonObject, names: dict[str, str], component: JsonObject, check: JsonObject
) -> JsonObject:
    """Write what a program needs to use the exported file of a fine-tuned version of regions (a U-Net).

    The network gives one plane per class plus the background (plane 0), on the pixels of its input; the
    application leaves the background plane out and reads the planes of the classes as it reads the regions of
    a dense head. With ``tile_size`` the image keeps its scale and is read in windows (``tiles``).

    Args:
        card: the card of the version.
        names: class id to class name.
        component: the encoder (``component_specs``: ``dino``; its mean and std).
        check: the result of the worker (``size``, ``tiles``, ``check``, ``check_reason``, ``max_difference``,
            ``opset``).

    Returns:
        The content of ``model.json``.
    """
    params: JsonObject = dict(card.get("params") or {})
    classes = [str(item) for item in card["classes"]]
    size = int(check.get("size") or params.get("tile_size") or params.get("resolution") or component["size"])
    tiles = check.get("tiles")
    thresholds = dict(params.get("class_thresholds") or {})
    return {
        "format_version": FORMAT_VERSION,
        "file": "model.onnx",
        "opset": check.get("opset"),
        "input": {"name": "image", "shape": ["batch", 3, size, size], "dtype": "float32"},
        "outputs": [
            {
                "name": "probs",
                "shape": ["batch", len(classes) + 1, size, size],
                "meaning": "the softmax over the planes, on the pixels of the input: plane 0 is the "
                "background and plane i + 1 the class i of classes",
            }
        ],
        "classes": [{"id": class_id, "name": names.get(class_id, class_id)} for class_id in classes],
        "preprocessing": {
            "decode": "8-bit RGB after the EXIF orientation",
            "resize": KEEP_SCALE if tiles else SQUASH,
            "size": size,
            "scale": "pixel / 255",
            "mean": component["mean"],
            "std": component["std"],
            "layout": "NCHW",
        },
        "tiles": tiles_description(size, tiles) if tiles else None,
        "postprocessing": {
            "planes": "plane 0, the background, is left out; the application reads the planes of the classes",
            "resize": STRETCH,
            "class": PIXEL_CLASS,
            "region_threshold": float(params.get("region_threshold", DEFAULT_REGION_THRESHOLD)),
            "class_thresholds": {str(key): float(value) for key, value in thresholds.items()},
        },
        "check": {
            "status": check.get("check"),
            "reason": check.get("check_reason", ""),
            "max_difference": check.get("max_difference"),
        },
        "card": card,
    }


def file_sha256(path: Path) -> str:
    """Hash a file in chunks.

    Args:
        path: the file.

    Returns:
        The SHA-256 of its bytes, in hexadecimal.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stamped(description: JsonObject, model_file: Path) -> JsonObject:
    """Add to a description what ties it to its file and to the app that wrote it.

    Args:
        description: the content of ``model.json``.
        model_file: the exported ``model.onnx``.

    Returns:
        The description with ``sha256`` and ``bytes`` of the file and ``app_version``.
    """
    return {
        **description,
        "sha256": file_sha256(model_file),
        "bytes": model_file.stat().st_size,
        "app_version": __version__,
    }
