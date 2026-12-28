"""The worker of ``det-matching-owlv2``: detection by example with the image queries of OWLv2, no training.

``run.py`` loads this module by path and builds ``Family(spec)``. The spec holds ``component.detector`` (the
architecture of the OWLv2 variant, its input size, preprocessing and cached weights file); the server
downloaded the weights with the person's consent, the worker never downloads anything.
``spec["test"]["fake"]`` (tests only) swaps the network for a tiny NumPy one with the same outputs;
``spec["test"]["random_weights"]`` builds the real network without weights.

Everything after the network is the matching of ``det-matching-ntt`` (``det_matching.Family``, ``_matching``):
the bank of exemplars and negatives, the doubtful negatives, the leave-one-image-out tuning of
``score_threshold`` and ``nms_iou``, the support boxes scored without their own image, and the files. Only the
regions of an image and the embedding of an exemplar change (``_owl``):

- **Regions.** OWLv2 runs once on the image; its ``REGIONS`` patches of highest objectness, each with its box
  and class embedding, are the regions. They do not depend on the exemplars, so they are kept in
  ``inputs.cache/<image id>.npz`` when the server gives a cache folder (named after the variant and the input
  size): an image is never processed twice and a new box only scores again. There are no guided regions: every
  patch already predicts a box.
- **Exemplars.** Each box of a support image is the class embedding of the patch whose box overlaps it best
  (``_owl.query_embedding``); a support image runs through the network again to give them.

Progress phases: ``embeddings`` (the support), ``masks`` and ``matching`` (the predicted images), as the other
family by example. An unreadable image gives a ``bad_image`` warning and no line; the cancel is checked
between images. The same seed and inputs always give the same boxes.
"""

from pathlib import Path
from typing import Any

import _common
import _embedding
import _owl
import det_matching
import numpy as np

REGIONS = 300  # the patches of highest objectness kept as the regions of an image
SELF_CHECK_SIZE = (48, 64)


class Family(det_matching.Family):  # type: ignore[misc,unused-ignore]  # a sibling module is Any to mypy
    """The worker of ``det-matching-owlv2``.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        params: dict[str, Any] = spec.get("params") or {}
        self.seed = int(spec.get("seed") or params.get("seed") or 0)
        self.top_k = int(params.get("top_k_exemplars", 5))
        self.inputs: dict[str, Any] = spec.get("inputs") or {}
        self.classes = [str(name) for name in self.inputs.get("classes") or []]
        self.out_dir = Path(str(spec.get("out_dir") or "out"))
        self.cache = Path(str(self.inputs["cache"])) if self.inputs.get("cache") else None
        self.stamp = _common.inputs_stamp(spec)  # the lines of an earlier attempt are kept only for it
        fake = bool((spec.get("test") or {}).get("fake"))
        self.owl: _owl.FakeOwl | _owl.OwlAdapter = _owl.FakeOwl(spec) if fake else _owl.OwlAdapter(spec)
        self.hits = 0
        self.doubtful = 0
        self.loaded = False

    def load(self) -> None:
        """Build the network once."""
        if not self.loaded:
            self.owl.load()
            self.loaded = True

    def settings(self) -> dict[str, int]:
        """Give the settings the references record besides the tuned values.

        Returns:
            ``{regions, top_k_exemplars}``.
        """
        return {"regions": REGIONS, "top_k_exemplars": self.top_k}

    def regions(
        self,
        item: dict[str, Any],
        session: Any,
        boxes: list[list[float]] | None = None,
        masks: list[np.ndarray | None] | None = None,
    ) -> tuple[dict[str, np.ndarray], np.ndarray] | None:
        """Give the regions of an image (cached when possible) and the embeddings of its exemplar boxes.

        Args:
            item: ``{id, path}``.
            session: the protocol session.
            boxes: the relative boxes of a support image whose exemplars are needed; None for other images.
            masks: unused here (the hook of the families that learn from masks); boxes are the exemplars.

        Returns:
            The regions ``{boxes (R, 4), vectors (R, D)}`` and the exemplar embeddings ``(B, D)``, or None for
            an unreadable image (warned).
        """
        image_id = str(item["id"] if "id" in item else item["image_id"])
        target = self.cache_path(image_id)
        if boxes is None and target is not None and target.is_file():
            try:
                with np.load(target, allow_pickle=False) as stored:
                    self.hits += 1
                    kept = {"boxes": stored["boxes"], "vectors": stored["vectors"].astype(np.float32)}
                    return kept, np.zeros((0, kept["vectors"].shape[1]), dtype=np.float32)
            except (OSError, ValueError, KeyError):
                pass
        try:
            rgb = np.asarray(_embedding.decode(str(item["path"])))
        except _embedding.UNREADABLE as error:
            _common.warn_unreadable(session, image_id, error)
            return None
        self.load()
        found = self.owl.patches(rgb)
        result = _owl.top_regions(found, REGIONS)
        if target is None or not target.is_file():
            self.store(target, result, session)
        exemplars = [_owl.query_embedding(found, box) for box in boxes or []]
        dim = int(found["vectors"].shape[1])
        return result, np.asarray(exemplars, dtype=np.float32).reshape(len(exemplars), dim)

    def with_guided(
        self, item: dict[str, Any], regions: dict[str, np.ndarray], exemplars: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Give the regions as they are: each patch of OWLv2 already predicts a box, so none is guided.

        Args:
            item: ``{id, path}`` (unused).
            regions: the regions ``{boxes, vectors}``.
            exemplars: the exemplar embeddings (unused).

        Returns:
            ``regions``.
        """
        return regions

    def self_check(self, session: Any) -> dict[str, Any]:
        """Check the patches of a random image: shapes, ranges and determinism.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, checks}``.
        """
        self.load()
        height, width = SELF_CHECK_SIZE
        rgb = np.random.default_rng(0).integers(0, 256, (height, width, 3), dtype=np.uint8)
        first, again = self.owl.patches(rgb), self.owl.patches(rgb)
        checks = []
        boxes = first["boxes"]
        count = boxes.shape[0]
        if (
            boxes.ndim == 2
            and boxes.shape[1] == 4
            and first["vectors"].shape[0] == count
            and first["objectness"].shape == (count,)
        ):
            checks.append("shape")
        norms = np.linalg.norm(first["vectors"], axis=1)
        if bool(np.all((boxes >= -1e-6) & (boxes <= 1.0 + 1e-6))) and np.allclose(norms, 1.0, atol=1e-3):
            checks.append("range")
        if np.allclose(first["vectors"], again["vectors"], atol=1e-4) and np.allclose(
            boxes, again["boxes"], atol=1e-5
        ):
            checks.append("determinism")
        session.progress("self_check", 1, 1)
        return {"ok": len(checks) == 3, "checks": checks}
