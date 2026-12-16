"""The RF-DETR segmentation network of ``ins-finetune-rfdetr``, through ``transformers``.

It is ``_rfdetr.RfDetrEngine`` with ``RfDetrForInstanceSegmentation`` as the model: the same build (the
architecture of the variant, the pretrained class rows), optimiser, schedule, state and files. What changes is
the target of a training step, which carries one mask per object, and the prediction, which gives each of the
best queries its mask logits.

The model computes the whole loss from the labels (focal classification, L1 and generalised IoU on boxes, and
the mask loss with Hungarian matching): a label is ``{class_labels, boxes, masks}``, the boxes relative
``(cx, cy, w, h)`` and the masks on the grid of the logits (the input side divided
by ``mask_downsample_ratio``), which a squash resize leaves aligned with the image. The mask logits of a
prediction are on that same grid; the worker stretches them to the image.

The ONNX export is the one of the detector with a third output, ``masks``: the mask logits of every query on
that grid (``seg_export_forward``).
"""

from typing import Any

import numpy as np
from _rfdetr import RfDetrEngine

MAX_INSTANCES = 100  # the best queries kept per image
DEFAULT_RATIO = 4  # ``mask_downsample_ratio`` of the published checkpoints


class RfDetrSegEngine(RfDetrEngine):  # type: ignore[misc]  # a neighbour module, not on the path of mypy
    """RF-DETR instance segmentation from ``transformers``, trained and run on one device.

    Args:
        spec: the content of ``spec.json``.
    """

    MODEL_CLASS = "RfDetrForInstanceSegmentation"
    OUTPUTS = ("scores", "boxes", "masks")

    def grid(self) -> int:
        """Give the side of the grid of the mask logits.

        Returns:
            The input side divided by the downsample ratio of the masks.
        """
        return int(self.size) // int(self.config.get("mask_downsample_ratio", DEFAULT_RATIO))

    def train_step(
        self, pixels: np.ndarray, targets: list[tuple[np.ndarray, np.ndarray, np.ndarray]]
    ) -> float:
        """Learn from one batch; the optimiser steps once ``accumulate`` batches were seen.

        Args:
            pixels: float32 ``(N, 3, size, size)``.
            targets: per image, its relative ``(cx, cy, w, h)`` boxes ``(n, 4)``, class numbers ``(n,)`` and
                masks ``(n, grid, grid)`` as a third item.

        Returns:
            The loss of the batch.
        """
        torch = self.torch
        self.model.train()
        labels = [
            {
                "class_labels": torch.from_numpy(item[1].astype(np.int64)).to(self.device),
                "boxes": torch.from_numpy(item[0].astype(np.float32)).to(self.device),
                "masks": torch.from_numpy(item[2].astype(np.float32)).to(self.device),
            }
            for item in targets
        ]
        loss = self.model(pixel_values=self.tensor(pixels), labels=labels).loss
        (loss / self.accumulate).backward()
        self.accumulated += 1
        if self.accumulated >= self.accumulate:
            self.step()
        return float(loss.detach().cpu())

    def predict(self, pixels: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Find the objects of a batch.

        Args:
            pixels: float32 ``(N, 3, size, size)``.

        Returns:
            Per image: class numbers ``(n,)``, scores ``(n,)`` and mask logits ``(n, grid, grid)``, the best
            queries first.
        """
        torch = self.torch
        self.model.eval()
        found: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        with torch.inference_mode():
            output = self.model(pixel_values=self.tensor(pixels))
            probabilities = output.logits.float().sigmoid().cpu().numpy()
            for row in range(probabilities.shape[0]):
                labels = probabilities[row].argmax(axis=1)
                scores = probabilities[row][np.arange(labels.shape[0]), labels]
                order = np.argsort(-scores, kind="stable")[:MAX_INSTANCES]
                chosen = torch.as_tensor(order, dtype=torch.long, device=output.pred_masks.device)
                masks = output.pred_masks[row].index_select(0, chosen).float().cpu().numpy()
                found.append((labels[order].astype(np.int64), scores[order].astype(np.float32), masks))
        return found

    def export_function(self) -> Any:
        """Give the ``forward`` of the exported module.

        Returns:
            ``seg_export_forward``.
        """
        return seg_export_forward


def seg_export_forward(self: Any, image: Any) -> tuple[Any, Any, Any]:
    """The ``forward`` of the exported module: the scores, boxes and mask logits of every query.

    Args:
        self: the module (``inner`` is the network).
        image: the normalised batch.

    Returns:
        ``(scores, boxes, masks)``: the sigmoid of the logits ``(N, queries, classes)``, the relative
        ``(cx, cy, w, h)`` boxes ``(N, queries, 4)`` and the mask logits ``(N, queries, grid, grid)``.
    """
    output = self.inner(pixel_values=image)
    return output.logits.sigmoid(), output.pred_boxes, output.pred_masks
