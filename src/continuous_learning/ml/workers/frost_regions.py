"""The worker of ``sem-matching-frost``: regions by a training-free density ratio on DINOv3 patch tokens.

It shares everything with ``sem-memory-dense`` (``dense_regions.py``): the patch grids (16 pixels a patch
with DINOv3), the patch cache, the patch labels painted from the masks and the output files
(``regions/<image id>.npz``). Only the head differs: no weight is learned. The labelled patches of the
support are kept (a stratified sample when they are more than ``anchor_size``), and each class is scored
against the rest with the statistics of ``_frost.py`` (positional debiasing, whitening, a von Mises-Fisher
density ratio and a bilateral smoothing). Nothing is trained and nothing is downloaded: the server verified
the DINOv3 weights file of the component.

Spec: as ``dense_regions.py``, with ``params.anchor_size`` instead of ``head``.

- ``fit``: the patch labels of every support image, the kept tokens saved in ``out/weights/support.npz``;
  then ``support.regions/``: each support image the levels can count (marked complete or with a class
  marked absent) scored with its own anchors out of both densities (``left_out``; the whitener and the
  bandwidth of each class stay those of the whole support); then ``validation.regions/`` and ``regions/``.
- ``predict``: ``regions/<image id>.npz`` for every image of ``inputs.predict`` with the support of
  ``inputs.weights``.
"""

import time
from functools import partial
from pathlib import Path
from typing import Any

import _common
import _frost
import dense_regions
import numpy as np
from PIL import Image

SUPPORT_FILE = "weights/support.npz"
DEFAULT_MODEL = "vit_small_patch16_dinov3.lvd1689m"
DEFAULT_ANCHORS = 20000
THRESHOLD = 0.5

Models = dict[int, _frost.ClassModel]


class Family(dense_regions.Family):  # type: ignore[misc]
    """The ``sem-matching-frost`` worker.

    Args:
        spec: the content of ``spec.json``.
    """

    default_model = DEFAULT_MODEL

    def __init__(self, spec: dict[str, Any]) -> None:
        """Read the parameters of the density ratio on top of those of the dense family.

        Args:
            spec: the content of ``spec.json``.
        """
        super().__init__(spec)
        params: dict[str, Any] = spec.get("params") or {}
        self.anchor_size = int(params.get("anchor_size", DEFAULT_ANCHORS))
        self.basis: np.ndarray | None = None

    def positional(self) -> np.ndarray:
        """Give the positional directions of the network at the input size (a black image).

        Returns:
            float32 ``(D, rank)``.
        """
        if self.basis is None:
            if self.model is None:
                self.load()
            black = Image.new("RGB", (self.size, self.size), (0, 0, 0))
            tokens = self.encode(black)
            self.basis = _frost.positional_basis(tokens.reshape(-1, tokens.shape[2]))
        return self.basis

    def prepare(self, tokens: np.ndarray, labels: np.ndarray) -> Models:
        """Prepare every class that has tokens of its own and of the rest.

        Args:
            tokens: float32 ``(N, D)`` the support tokens.
            labels: int ``(N,)``, 0 the background, ``i + 1`` the class ``i``.

        Returns:
            Class position to its model; a class that has no token, or no token of the rest, is left out.
        """
        basis = self.positional()
        models: Models = {}
        for position in range(len(self.classes)):
            inside = labels == position + 1
            found = _frost.build_model(tokens[inside], tokens[~inside], basis, self.seed)
            if found is not None:
                models[position] = found
        return models

    @staticmethod
    def left_out(models: Models, labels: np.ndarray, owners: np.ndarray, owner: int) -> Models:
        """Give the classes without the anchors of one support image, to score that image leaving it out.

        Args:
            models: the prepared classes of the whole support.
            labels: int ``(N,)``, the label of each kept support token (the order of the anchors).
            owners: int ``(N,)``, the support image of each kept token.
            owner: the support image left out.

        Returns:
            Class position to its model; a class left with no anchor of its own or of the rest is left out
            (it scores zero).
        """
        stays = owners != owner
        found: Models = {}
        for position, model in models.items():
            inside = labels == position + 1
            smaller = _frost.without(model, stays[inside], stays[~inside])
            if smaller is not None:
                found[position] = smaller
        return found

    def fit(self, session: Any) -> dict[str, Any]:
        """Keep the support tokens, then predict the validation and the images to suggest for.

        Args:
            session: the protocol session.

        Returns:
            ``{trained, objects, patches, anchors, thresholds, predicted, skipped, cache_hits, train_seconds,
            predict_seconds}``; ``trained`` is false when the job was cancelled.

        Raises:
            ValueError: when no patch of the support has a label of a class.
        """
        started = time.monotonic()
        lines = _common.read_lines(Path(str(self.inputs["dataset"])))
        objects = sum(
            1
            for line in lines
            for item in line.get("objects") or []
            if str(item.get("class")) in self.classes
        )
        tokens, labels, owners = self.training_patches(lines, session)
        if session.cancelled():
            return {"trained": False, "objects": objects}
        if not (labels > 0).any():
            raise ValueError("no patch of the examples has a label")
        rows = _frost.kept_rows(labels, self.anchor_size, self.seed)
        kept, kept_labels = tokens[rows], labels[rows]
        target = self.out_dir / SUPPORT_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            target,
            classes=np.array(self.classes, dtype="U32"),
            resolution=np.asarray(self.size),
            tokens=kept.astype(np.float16),
            labels=kept_labels.astype(np.uint8),
        )
        session.log(f"kept {len(kept_labels)} of {labels.size} patches of {len(lines)} images")
        models = self.prepare(kept.astype(np.float16).astype(np.float32), kept_labels)
        self.predict_support(partial(self.left_out, models, kept_labels, owners[rows]), lines, session)
        trained = time.monotonic()
        validation = self.predict_folder(
            models, list(self.inputs.get("validation") or []), f"validation.{dense_regions.REGIONS}", session
        )
        predicted = self.predict_folder(
            models, list(self.inputs.get("predict") or []), dense_regions.REGIONS, session
        )
        return {
            "trained": not session.cancelled(),
            "objects": objects,
            "patches": int(labels.size),
            "anchors": int(len(kept_labels)),
            "thresholds": dict.fromkeys(self.classes, THRESHOLD),
            "predicted": validation["predicted"] + predicted["predicted"],
            "skipped": validation["skipped"] + predicted["skipped"],
            "cache_hits": self.hits,
            "train_seconds": round(trained - started, 3),
            "predict_seconds": round(time.monotonic() - trained, 3),
        }

    def predict(self, session: Any) -> dict[str, Any]:
        """Predict ``inputs.predict`` with the support of ``inputs.weights``.

        Args:
            session: the protocol session.

        Returns:
            ``{predicted, skipped, cache_hits, predict_seconds}``.
        """
        started = time.monotonic()
        with np.load(str(self.inputs["weights"]), allow_pickle=False) as stored:
            self.classes = [str(name) for name in stored["classes"]]
            self.size = int(stored["resolution"])
            tokens = stored["tokens"].astype(np.float32)
            labels = stored["labels"].astype(np.int64)
        models = self.prepare(tokens, labels)
        result = self.predict_folder(
            models, list(self.inputs.get("predict") or []), dense_regions.REGIONS, session
        )
        return {**result, "cache_hits": self.hits, "predict_seconds": round(time.monotonic() - started, 3)}

    def image_probs(self, head: Models, image_id: str, image: Image.Image) -> np.ndarray:
        """Give the class probabilities of one image.

        Args:
            head: the prepared classes.
            image_id: the image.
            image: the decoded image.

        Returns:
            float16 ``(C, h, w)`` in 0 to 1 on the patch grid; zeros for a class with no model.
        """
        tokens = self.tokens_of(image_id, image)
        height, width = tokens.shape[:2]
        flat = tokens.reshape(-1, tokens.shape[2])
        small = image.convert("RGB").resize((width, height), Image.Resampling.BOX)
        colour = np.asarray(small, dtype=np.float32).reshape(-1, 3) / 255.0
        basis = self.positional()
        planes = np.zeros((len(self.classes), height, width), dtype=np.float32)
        for position, model in head.items():
            planes[position] = _frost.class_probabilities(model, flat, basis, colour, (height, width))
        result: np.ndarray = np.clip(planes, 0.0, 1.0).astype(np.float16)
        return result

    def self_check(self, session: Any) -> dict[str, Any]:
        """Check the contract on random inputs: grid shape, probability range and determinism.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, checks}``.
        """
        self.size = dense_regions.SELF_CHECK_CELLS * self.patch
        self.classes = list(dense_regions.SELF_CHECK_CLASSES)
        self.cache = None
        self.load()
        generator = np.random.default_rng(0)
        image = Image.fromarray(generator.integers(0, 255, (40, 40, 3), dtype=np.uint8))
        tokens = self.encode(image)
        flat = tokens.reshape(-1, tokens.shape[2])
        labels = (np.arange(len(flat)) % 2).astype(np.int64)
        models = self.prepare(flat, labels)
        first = self.image_probs(models, "a", image)
        second = self.image_probs(models, "a", image)
        session.progress("self_check", 1, 1)
        checks: list[str] = []
        if tokens.shape[:2] == self.grid() and first.shape[0] == 1:
            checks.append("shape")
        if bool(np.isfinite(first).all()) and float(first.min()) >= 0 and float(first.max()) <= 1:
            checks.append("range")
        if np.array_equal(first, second):
            checks.append("determinism")
        return {"ok": len(checks) == 3, "checks": checks}
