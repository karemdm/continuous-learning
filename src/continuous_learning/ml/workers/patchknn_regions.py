"""The worker of ``sem-matching-patchknn``: regions by k-NN of each patch on labelled patches (torch + timm).

It shares everything with ``sem-memory-dense`` (``dense_regions.py``): the frozen DINOv2 patch grids, the
patch cache, the patch labels painted from the masks and the output files (``regions/<image id>.npz``, the
probability of each class on the patch grid). Only the head differs: instead of fitting weights, the labelled
patches of the support are kept in a bank (``_patchknn_bank.py``) and each patch of a new image takes the
vote of its ``k`` nearest bank patches. Nothing is trained and nothing is downloaded.

Spec: as ``dense_regions.py``, with ``params.k`` and ``params.bank_size`` instead of ``head``.

- ``fit``: the patch labels of every support image, the bank (a stratified sample when the support is larger
  than ``bank_size`` or than the memory budget) and the threshold of each class, saved in
  ``out/weights/bank.npz``; then ``support.regions/``: each support image the levels can count (marked
  complete or with a class marked absent) scored with the bank minus its own patches (``Bank.without``: they
  do not vote; the weights of the labels and the thresholds stay those of the whole support); then
  ``validation.regions/`` and ``regions/``.
- ``predict``: ``regions/<image id>.npz`` for every image of ``inputs.predict`` with the bank of
  ``inputs.weights``.
"""

import time
from pathlib import Path
from typing import Any

import _common
import _dense_head
import _patchknn_bank
import dense_regions
import numpy as np
from PIL import Image

BANK_FILE = "weights/bank.npz"
DEFAULT_K = 5
DEFAULT_BANK_SIZE = 50000


class Family(dense_regions.Family):  # type: ignore[misc]
    """The ``sem-matching-patchknn`` worker.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        """Read the parameters of the k-NN on top of those of the dense family.

        Args:
            spec: the content of ``spec.json``.
        """
        super().__init__(spec)
        params: dict[str, Any] = spec.get("params") or {}
        self.k = int(params.get("k", DEFAULT_K))
        self.bank_size = int(params.get("bank_size", DEFAULT_BANK_SIZE))

    def fit(self, session: Any) -> dict[str, Any]:
        """Build the bank from the support patches, then predict the validation and the images to suggest for.

        Args:
            session: the protocol session.

        Returns:
            ``{trained, objects, patches, bank, thresholds, predicted, skipped, cache_hits, train_seconds,
            predict_seconds}``; ``trained`` is false when the job was cancelled.

        Raises:
            ValueError: when no patch of the support has a label.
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
        if not labels.size:
            raise ValueError("no patch of the examples has a label")
        bank = _patchknn_bank.build_bank(
            tokens, labels, owners, len(self.classes) + 1, self.k, self.bank_size, self.seed
        )
        if len(bank.labels) < labels.size:
            session.warning(
                "bank_sampled",
                f"the bank keeps {len(bank.labels)} of {labels.size} patches",
                {"kept": int(len(bank.labels)), "patches": int(labels.size)},
            )
        target = self.out_dir / BANK_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            target,
            classes=np.array(self.classes, dtype="U32"),
            resolution=np.asarray(self.size),
            k=np.asarray(self.k),
            **_patchknn_bank.bank_arrays(bank),
        )
        session.log(f"kept {len(bank.labels)} of {labels.size} patches of {len(lines)} images")
        self.predict_support(bank.without, lines, session)
        trained = time.monotonic()
        validation = self.predict_folder(
            bank, list(self.inputs.get("validation") or []), f"validation.{dense_regions.REGIONS}", session
        )
        predicted = self.predict_folder(
            bank, list(self.inputs.get("predict") or []), dense_regions.REGIONS, session
        )
        return {
            "trained": not session.cancelled(),
            "objects": objects,
            "patches": int(labels.size),
            "bank": int(len(bank.labels)),
            "thresholds": dict(
                zip(self.classes, [round(float(value), 2) for value in bank.thresholds], strict=True)
            ),
            "predicted": validation["predicted"] + predicted["predicted"],
            "skipped": validation["skipped"] + predicted["skipped"],
            "cache_hits": self.hits,
            "train_seconds": round(trained - started, 3),
            "predict_seconds": round(time.monotonic() - trained, 3),
        }

    def predict(self, session: Any) -> dict[str, Any]:
        """Predict ``inputs.predict`` with the bank of ``inputs.weights``.

        Args:
            session: the protocol session.

        Returns:
            ``{predicted, skipped, cache_hits, predict_seconds}``.
        """
        started = time.monotonic()
        with np.load(str(self.inputs["weights"]), allow_pickle=False) as stored:
            arrays = {name: stored[name] for name in stored.files}
        self.classes = [str(name) for name in arrays["classes"]]
        self.size = int(arrays["resolution"])
        self.k = int(arrays["k"])
        bank = _patchknn_bank.bank_of(arrays)
        result = self.predict_folder(
            bank, list(self.inputs.get("predict") or []), dense_regions.REGIONS, session
        )
        return {**result, "cache_hits": self.hits, "predict_seconds": round(time.monotonic() - started, 3)}

    def image_probs(self, head: Any, image_id: str, image: Image.Image) -> np.ndarray:
        """Give the class probabilities of one image.

        Args:
            head: the bank (``_patchknn_bank.Bank``).
            image_id: the image.
            image: the decoded image.

        Returns:
            float16 ``(C, h, w)`` in 0 to 1, on the patch grid or ``EDGE_SCALE`` times finer with
            ``refine_edges``.
        """
        tokens = self.tokens_of(image_id, image)
        height, width = tokens.shape[:2]
        probs = _patchknn_bank.bank_probs(head, tokens.reshape(-1, tokens.shape[2]), self.k)
        planes = probs.T.reshape(-1, height, width)
        if self.refine_edges:
            scale = _dense_head.EDGE_SCALE
            grey = image.convert("L").resize((width * scale, height * scale), Image.Resampling.BILINEAR)
            planes = _dense_head.refine(planes, np.asarray(grey, dtype=np.float32) / 255.0)
        result: np.ndarray = np.clip(planes, 0.0, 1.0).astype(np.float16)
        return result

    def self_check(self, session: Any) -> dict[str, Any]:
        """Check the contract on random inputs: grid shape, probability range and determinism.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, checks}``.
        """
        self.size = dense_regions.SELF_CHECK_SIZE
        self.classes = list(dense_regions.SELF_CHECK_CLASSES)
        self.cache = None
        self.load()
        generator = np.random.default_rng(0)
        image = Image.fromarray(generator.integers(0, 255, (40, 40, 3), dtype=np.uint8))
        tokens = self.encode(image)
        flat = tokens.reshape(-1, tokens.shape[2])
        labels = (np.arange(len(flat)) % 2).astype(np.int64)
        owners = np.zeros(len(flat), dtype=np.int64)
        bank = _patchknn_bank.build_bank(flat, labels, owners, 2, self.k, self.bank_size, self.seed)
        first = self.image_probs(bank, "a", image)
        second = self.image_probs(bank, "a", image)
        session.progress("self_check", 1, 1)
        checks: list[str] = []
        if tokens.shape[:2] == self.grid() and first.shape[0] == 1:
            checks.append("shape")
        if bool(np.isfinite(first).all()) and float(first.min()) >= 0 and float(first.max()) <= 1:
            checks.append("range")
        if np.array_equal(first, second):
            checks.append("determinism")
        return {"ok": len(checks) == 3, "checks": checks}
