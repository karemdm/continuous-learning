"""The worker of ``ins-matching-ntt``: instances by example, the masks of SAM 2.1 kept, no training.

It is the worker of ``det-matching-ntt`` (``det_matching``, extended here, not copied) with three changes.

- **Exemplars** come from the objects a person drew as masks (a polygon is painted into a mask by the server,
  ``needs.rasterise``): the DINOv2 tokens under the drawn pixels are pooled, no SAM decode. An object given
  as a box is still decoded by SAM with the box as prompt.
- **Regions** keep their masks (``keep_masks``): the automatic masks of SAM 2.1 and the guided ones. The
  regions are not cached, because the cache holds boxes and embeddings only.
- **Output** is one ``instances/<image id>.npz`` per image (``validation.instances/`` for the validation
  images, ``_instances``) with the mask of each region that has a class, scored like the boxes of detection
  (``_matching.class_scores``); the core applies the score threshold and the mask NMS. At most ``MAX_WRITTEN``
  masks are written per image, best first. The support images, each scored without its own exemplars and
  negatives (the leave-one-image-out of the tuning), go to ``support.instances/`` in the same format: the core
  calibrates the levels on them too, as on ``support.boxes.jsonl`` for detection.

The references (``weights/references.json`` and ``.npz``), the negatives, the guided regions and the cancel
checks are those of detection. The same seed and inputs always give the same masks.
"""

from typing import Any

import _common
import _det_guided
import _embedding
import _instances
import _matching
import _matching_nested
import _sam_masks
import det_matching
import numpy as np
from PIL import Image, ImageDraw

INSTANCES = "instances"
VALIDATION = "validation.instances"
SUPPORT = "support.instances"
FOLDERS = {det_matching.BOXES_FILE: INSTANCES, det_matching.VALIDATION_FILE: VALIDATION}
MAX_WRITTEN = 200


def read_mask(path: str, height: int, width: int) -> np.ndarray | None:
    """Read the pixels of an object from its 1-bit PNG.

    Args:
        path: the PNG file.
        height: image height.
        width: image width.

    Returns:
        Booleans ``(height, width)``, or None when the file cannot be read or has another size.
    """
    try:
        with Image.open(path) as image:
            pixels = np.asarray(image) > 0
    except (OSError, ValueError):
        return None
    return pixels if pixels.shape == (height, width) else None


def polygon_mask(item: dict[str, Any], height: int, width: int) -> np.ndarray:
    """Paint a polygon (relative vertices, holes cut out) into a mask.

    The server paints the polygons before the job (``needs.rasterise``); this is for a view that still has
    some.

    Args:
        item: an object of kind ``polygon`` (``points`` and ``holes``).
        height: image height.
        width: image width.

    Returns:
        Booleans ``(height, width)``.
    """
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    for ring, value in [(item.get("points") or [], 1), *[(hole, 0) for hole in item.get("holes") or []]]:
        if len(ring) >= 3:
            draw.polygon([(float(x) * width, float(y) * height) for x, y in ring], fill=value)
    return np.asarray(canvas) > 0


def kept_masks(
    bank: _matching.Bank, best: np.ndarray, scores: np.ndarray, masks: np.ndarray, boxes: np.ndarray
) -> list[tuple[str, np.ndarray, float]]:
    """Give the masks of an image that are written: a class, a score of at least ``MIN_SCORE`` and a pixel.

    A mask that is a part of a larger one of its class, or the background around it, at the threshold of the
    bank is not written (``_matching_nested``).

    Args:
        bank: the references (their class ids and the tuned threshold).
        best: the best class of each region (-1 for none).
        scores: the score of each region.
        masks: the pixels of each region ``(R, H, W)``.
        boxes: the box of each region ``(R, 4)`` relative ``x, y, w, h``.

    Returns:
        ``(class id, mask, score)`` of at most ``MAX_WRITTEN`` regions, best score first.
    """
    parts = _matching_nested.left_out(boxes, best, scores, bank.threshold, masks)
    rows = [
        row
        for row in range(len(best))
        if best[row] >= 0
        and scores[row] >= det_matching.MIN_SCORE
        and bool(masks[row].any())
        and row not in parts
    ]
    rows = sorted(rows, key=lambda row: (-float(scores[row]), row))[:MAX_WRITTEN]
    return [(bank.classes[int(best[row])], masks[row], round(float(scores[row]), 6)) for row in rows]


class Family(det_matching.Family):  # type: ignore[misc]  # a neighbour module, not on the path of mypy
    """The worker of ``ins-matching-ntt``.

    Args:
        spec: the content of ``spec.json``.
    """

    keep_masks = True

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__(spec)
        self.cache = None  # the regions keep masks, which the cache of detection does not hold

    def support_objects(
        self, line: dict[str, Any], index: dict[str, int]
    ) -> tuple[list[dict[str, Any]], list[list[float]], list[np.ndarray | None] | None]:
        """Read the exemplar objects of one support image: masks first, boxes as they are.

        Args:
            line: a line of the dataset view (``w``, ``h`` and ``objects`` of kind mask or box).
            index: class id to its number.

        Returns:
            The objects of a class of the job, their relative boxes and the pixels of each (None for a box).
        """
        height, width = int(line["h"]), int(line["w"])
        objects: list[dict[str, Any]] = []
        boxes: list[list[float]] = []
        drawn: list[np.ndarray | None] = []
        for item in line.get("objects") or []:
            if item["class"] not in index:
                continue
            if item.get("kind") in ("mask", "polygon"):
                pixels = (
                    read_mask(str(item["png"]), height, width)
                    if item["kind"] == "mask"
                    else polygon_mask(item, height, width)
                )
                if pixels is None or not pixels.any():
                    continue
                box = _det_guided.relative_box(np.asarray(_sam_masks.mask_box(pixels)), height, width)
            elif item.get("kind") == "box":
                pixels, box = None, [float(value) for value in item["bbox"]]
            else:
                continue
            objects.append(item)
            boxes.append(box)
            drawn.append(pixels)
        return objects, boxes, drawn

    def fit(self, session: Any) -> dict[str, Any]:
        """Build the references from the masks, then predict the validation images and the targets.

        Args:
            session: the protocol session.

        Returns:
            The result of detection, plus ``objects``: the exemplars learned.
        """
        result: dict[str, Any] = super().fit(session)
        result["objects"] = int(result.get("exemplars", 0))
        return result

    def write_support(self, bank: _matching.Bank, support: list[_matching.SupportImage]) -> None:
        """Write the masks of the support images, each scored without itself, into ``support.instances/``.

        Args:
            bank: the references (their class ids).
            support: the support images, scored leaving each one out, with the masks of their regions.
        """
        folder = self.out_dir / SUPPORT
        _common.kept_outputs(
            folder, [item.image_id for item in support if item.masks is not None], self.stamp
        )
        for item in support:  # scored in memory already: every file is written again
            if item.masks is None:
                continue
            size = (int(item.masks.shape[2]), int(item.masks.shape[1]))
            found = kept_masks(bank, item.labels, item.scores, item.masks, item.boxes)
            _instances.write_instances(folder / f"{item.image_id}.npz", size, found)

    def predict_file(
        self,
        bank: _matching.Bank,
        items: list[dict[str, Any]],
        name: str,
        session: Any,
        phases: tuple[str, str] = (det_matching.PHASE_MASKS, det_matching.PHASE_MATCHING),
    ) -> dict[str, Any]:
        """Predict images into one folder of ``.npz`` files, one per image that could be read.

        Args:
            bank: the references.
            items: ``[{id, path}]``.
            name: the file name detection would write (``boxes.jsonl`` or ``validation.boxes.jsonl``); it
                picks the folder (``instances`` or ``validation.instances``).
            session: the protocol session.
            phases: the phases its progress names, once the masks of an image are found and once it is
                matched (as in ``det_matching``).

        Returns:
            ``{predicted, skipped}``; an image an earlier attempt finished counts as predicted.
        """
        folder = self.out_dir / FOLDERS[name]
        kept = _common.kept_outputs(folder, [str(item["id"]) for item in items], self.stamp)
        skipped: list[str] = []
        predicted = 0
        for number, item in enumerate(items):
            if session.cancelled():
                break
            if str(item["id"]) in kept:
                predicted += 1
                session.progress(phases[1], number + 1, len(items))
                continue
            found = self.regions(item, session)
            session.progress(phases[0], number + 1, len(items))
            if found is None:
                skipped.append(str(item["id"]))
                continue
            regions = self.with_guided(item, found[0], bank.vectors)
            best, scores = _matching.class_scores(regions["vectors"], bank, self.top_k)
            masks = regions["masks"]
            if masks.shape[0]:
                size = (int(masks.shape[2]), int(masks.shape[1]))
            else:
                rgb = np.asarray(_embedding.decode(str(item["path"])))
                size = (int(rgb.shape[1]), int(rgb.shape[0]))
            _instances.write_instances(
                folder / f"{item['id']}.npz", size, kept_masks(bank, best, scores, masks, regions["boxes"])
            )
            predicted += 1
            session.progress(phases[1], number + 1, len(items))
        return {"predicted": predicted, "skipped": skipped}
