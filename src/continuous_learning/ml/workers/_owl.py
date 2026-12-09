"""OWLv2 for detection by example: a box, an objectness and a class embedding for every patch of an image.

OWLv2 (Minderer et al., "Scaling Open-Vocabulary Object Detection", 2023) predicts one box per patch of its
ViT. Each box has an objectness (how likely it holds an object, whatever the class) and a class embedding,
which the model compares with text or image queries. ``det-matching-owlv2`` uses only image queries, never
text:

1. **Patches.** The image is padded at the bottom and right to a square (grey, as the processor of
   ``transformers`` does), resized to the input size and passed once through the network (``OwlAdapter``).
   Every patch gives its box (relative to the image, clipped), its objectness and its class embedding,
   L2-normalised.
2. **Regions.** The ``count`` patches with the highest objectness are the candidate regions of the image
   (``top_regions``); the matching of ``_matching`` scores them against the exemplars, as it scores the masks
   of ``det-matching-ntt``.
3. **Exemplars.** A box a person drew becomes the class embedding of the patch whose box overlaps it best: of
   the patches whose IoU with the box reaches ``QUERY_IOU_SHARE`` of the best IoU, the one with the highest
   objectness (``query_embedding``), as OWLv2 picks the query of an image.

Everything heavy (``torch``, ``transformers``, ``safetensors``) is imported when the network is built. The
weights are the ``model.safetensors`` the server downloaded with the person's consent; the worker never
downloads anything. ``FakeOwl`` gives the same outputs in NumPy for the tests.
"""

import importlib
from pathlib import Path
from typing import Any

import _common
import _embedding
import _matching
import numpy as np
from PIL import Image

DEFAULT_SIZE = 960
PAD_GREY = (128, 128, 128)  # the padding of the processor of transformers: 0.5 on a 0 to 1 scale
QUERY_IOU_SHARE = 0.8  # the patches whose IoU with an exemplar box reaches this share of the best one
FAKE_GRID = 8  # the fake network: 8 x 8 patches
FAKE_SPAN = 3  # each fake patch predicts a box three patches wide, centred on it
EPSILON = 1e-6


def pad_square(image: Image.Image) -> Image.Image:
    """Pad an image at the bottom and right to a square, in grey.

    Args:
        image: an RGB image.

    Returns:
        A square RGB image whose side is the longer side of ``image``.
    """
    side = max(image.width, image.height)
    square = Image.new("RGB", (side, side), PAD_GREY)
    square.paste(image, (0, 0))
    return square


def relative_boxes(centres: np.ndarray, height: int, width: int) -> np.ndarray:
    """Turn boxes ``cx, cy, w, h`` relative to the padded square into ``x, y, w, h`` relative to the image.

    Args:
        centres: ``(P, 4)`` from 0 to 1 of the square.
        height: image height.
        width: image width.

    Returns:
        float32 ``(P, 4)``, clipped to the image.
    """
    side = float(max(height, width))
    cx, cy, w, h = (centres[:, index].astype(np.float64) * side for index in range(4))
    x0 = np.clip(cx - w / 2, 0.0, width)
    y0 = np.clip(cy - h / 2, 0.0, height)
    x1 = np.clip(cx + w / 2, 0.0, width)
    y1 = np.clip(cy + h / 2, 0.0, height)
    boxes = np.stack([x0 / width, y0 / height, (x1 - x0) / width, (y1 - y0) / height], axis=1)
    return boxes.astype(np.float32).reshape(-1, 4)


def top_regions(found: dict[str, np.ndarray], count: int) -> dict[str, np.ndarray]:
    """Keep the patches with the highest objectness as the regions of an image.

    Args:
        found: ``{boxes (P, 4), objectness (P,), vectors (P, D)}`` of every patch.
        count: the regions kept.

    Returns:
        ``{boxes (R, 4), vectors (R, D)}``, most likely objects first, with R at most ``count``; the vectors
        are kept in half precision, as the cache keeps them, so a cached image scores the same.
    """
    order = np.argsort(-found["objectness"], kind="stable")[:count]
    dim = int(found["vectors"].shape[1])
    return {
        "boxes": found["boxes"][order].astype(np.float32).reshape(-1, 4),
        "vectors": found["vectors"][order].astype(np.float16).astype(np.float32).reshape(-1, dim),
    }


def query_embedding(found: dict[str, np.ndarray], box: list[float]) -> np.ndarray:
    """Give the class embedding of an exemplar box: the patch whose box matches it, as OWLv2 picks a query.

    Args:
        found: ``{boxes (P, 4), objectness (P,), vectors (P, D)}`` of every patch of the image.
        box: the exemplar, relative ``x, y, w, h``.

    Returns:
        float32 ``(D,)``, L2-normalised (half precision, as the regions).
    """
    overlap = _matching.iou_matrix(found["boxes"], np.asarray([box], dtype=np.float32))[:, 0]
    best = float(overlap.max()) if overlap.shape[0] else 0.0
    candidates = np.flatnonzero(overlap >= QUERY_IOU_SHARE * best)
    chosen = int(candidates[np.argmax(found["objectness"][candidates])])
    vector: np.ndarray = found["vectors"][chosen].astype(np.float16).astype(np.float32)
    return vector


class FakeOwl:
    """A tiny NumPy stand-in for OWLv2 with the same outputs: 8 x 8 patches of the padded square.

    Each patch predicts a box three patches wide centred on it; its class embedding is the mean colour under
    the box and a constant, and its objectness how far that colour is from grey.

    Args:
        spec: the content of ``spec.json`` (unused).
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec

    def load(self) -> None:
        """Do nothing: there are no weights."""

    def patches(self, rgb: np.ndarray) -> dict[str, np.ndarray]:
        """Give the box, objectness and class embedding of every patch.

        Args:
            rgb: uint8 ``(H, W, 3)``.

        Returns:
            ``{boxes (64, 4), objectness (64,), vectors (64, 4)}``.
        """
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        square = pad_square(Image.fromarray(rgb)).resize((FAKE_GRID, FAKE_GRID), Image.Resampling.BOX)
        colour = np.asarray(square, dtype=np.float32) / 255.0
        half = FAKE_SPAN // 2
        centres, vectors, objectness = [], [], []
        for row in range(FAKE_GRID):
            for col in range(FAKE_GRID):
                under = colour[
                    max(row - half, 0) : row + half + 1, max(col - half, 0) : col + half + 1
                ].reshape(-1, 3)
                mean = under.mean(axis=0)
                span = FAKE_SPAN / FAKE_GRID
                centres.append([(col + 0.5) / FAKE_GRID, (row + 0.5) / FAKE_GRID, span, span])
                vectors.append([*mean, 0.2])
                objectness.append(float(np.abs(mean - 0.5).sum()))
        return {
            "boxes": relative_boxes(np.asarray(centres, dtype=np.float32), height, width),
            "objectness": np.asarray(objectness, dtype=np.float32),
            "vectors": _common.normalise(np.asarray(vectors, dtype=np.float32)),
        }


class OwlAdapter:
    """OWLv2 through ``Owlv2ForObjectDetection`` of ``transformers``.

    Only the image embedder and the box, objectness and class heads run, never the text tower.

    Args:
        spec: the content of ``spec.json`` (``component.detector``: config, size, mean, std, weights).
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        component: dict[str, Any] = (spec.get("component") or {}).get("detector") or {}
        self.config: dict[str, Any] = dict(component.get("config") or {})
        self.size = int(component.get("size", DEFAULT_SIZE))
        self.mean = [float(value) for value in component.get("mean", [0.48145466, 0.4578275, 0.40821073])]
        self.std = [float(value) for value in component.get("std", [0.26862954, 0.26130258, 0.27577711])]
        self.interpolation = str(component.get("interpolation", "bilinear"))
        self.weights = component.get("weights")
        self.device = str(spec.get("device") or "cpu")
        self.seed = int(spec.get("seed") or 0)
        self.random_weights = bool((spec.get("test") or {}).get("random_weights"))
        self.torch: Any = None
        self.model: Any = None

    def load(self) -> None:
        """Build the network on the device, with the pinned weights unless ``random_weights``.

        Raises:
            FileNotFoundError: if the weights file is missing.
        """
        if not self.random_weights and (not self.weights or not Path(str(self.weights)).is_file()):
            raise FileNotFoundError(f"weights file not found: {self.weights}")
        self.torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
        self.torch.manual_seed(self.seed)
        config = dict(self.config)
        vision = {**(config.pop("vision_config", None) or {}), "image_size": self.size}
        model = transformers.Owlv2ForObjectDetection(transformers.Owlv2Config(**config, vision_config=vision))
        if not self.random_weights:
            load_file = importlib.import_module("safetensors.torch").load_file
            model.load_state_dict(load_file(str(self.weights)))
        self.model = model.eval().to(self.device)

    def patches(self, rgb: np.ndarray) -> dict[str, np.ndarray]:
        """Give the box, objectness and class embedding of every patch.

        Args:
            rgb: uint8 ``(H, W, 3)``.

        Returns:
            ``{boxes (P, 4) relative x, y, w, h, objectness (P,), vectors (P, D) L2-normalised}``.
        """
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        square = pad_square(Image.fromarray(rgb))
        pixels = _embedding.preprocess(square, self.size, self.mean, self.std, self.interpolation)
        torch = self.torch
        model = self.model
        with torch.inference_mode():
            feature_map = model.image_embedder(pixel_values=torch.from_numpy(pixels[None]).to(self.device))[0]
            rows, cols, hidden = (int(value) for value in feature_map.shape[1:])
            feats = feature_map.reshape(1, rows * cols, hidden)
            embeds = model.class_predictor(feats)[1][0].float()
            centres = model.box_predictor(feats, feature_map)[0].float()
            objectness = model.objectness_predictor(feats)[0].float()
        vectors = embeds / (torch.linalg.norm(embeds, dim=-1, keepdim=True) + EPSILON)
        return {
            "boxes": relative_boxes(centres.cpu().numpy(), height, width),
            "objectness": objectness.cpu().numpy().astype(np.float32),
            "vectors": vectors.cpu().numpy().astype(np.float32),
        }
