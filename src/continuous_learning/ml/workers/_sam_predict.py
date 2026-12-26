"""What the SAM adapters share: a prompt decoded by the predictor, and logits brought back over the image.

The predictors of SAM 2.1, MobileSAM and SAM-HQ decode one prompt the same way. MobileSAM and SAM-HQ resize
the longest side to 1024 and pad the rest, so their low resolution logits cover the padded square.

``torch`` is imported lazily, so this module imports with NumPy alone.
"""

import importlib
from typing import Any

import numpy as np

SIZE = 1024  # the square side MobileSAM and SAM-HQ resize and pad the image to
LOW_RES = 256  # side of the mask logits (a quarter of the input)


def predict_masks(
    torch: Any,
    predictor: Any,
    points: np.ndarray,
    labels: np.ndarray,
    box: np.ndarray | None,
    multimask: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Decode a prompt with a predictor that already holds the embedding of the image.

    Args:
        torch: the ``torch`` module.
        predictor: the predictor of the package (its ``predict`` takes the prompt in pixels).
        points: ``(P, 2)`` pixels as ``(x, y)``.
        labels: ``(P,)`` 1 inside, 0 outside.
        box: ``(4,)`` pixels, or None.
        multimask: three masks instead of one.

    Returns:
        Boolean masks ``(K, H, W)`` and their predicted IoU ``(K,)``.
    """
    with torch.inference_mode():
        masks, scores, _ = predictor.predict(
            point_coords=points if points.shape[0] else None,
            point_labels=labels if points.shape[0] else None,
            box=box,
            multimask_output=multimask,
        )
    return np.asarray(masks) > 0, np.asarray(scores, dtype=np.float32)


def over_image(low: Any, input_size: tuple[int, int]) -> Any:
    """Crop low resolution logits to the image and stretch them back to the low resolution square.

    Args:
        low: logits ``(N, K, 256, 256)`` over the padded square.
        input_size: height and width of the resized image inside the 1024 square.

    Returns:
        Logits ``(N, K, 256, 256)`` over the image alone.
    """
    functional = importlib.import_module("torch.nn.functional")
    full = functional.interpolate(low, (SIZE, SIZE), mode="bilinear", align_corners=False)
    cropped = full[..., : input_size[0], : input_size[1]]
    return functional.interpolate(cropped, (LOW_RES, LOW_RES), mode="bilinear", align_corners=False)
