"""The worker of the anomaly family ``ano-padim``: ``fit``, ``predict``, ``self_check`` (torch + timm).

PaDiM (Defard et al., ICPR 2021): the features of layers 1, 2 and 3 of a ResNet trained on ImageNet are joined
on one patch grid (the input over 8), ``features`` of their channels are kept at random (the same for every
image), and the Normal images give, at each position of the grid, a Gaussian: a mean and a covariance
(``_gaussian.py``). A patch of a new image scores its Mahalanobis distance to the Gaussian of its position, so
the images have to be aligned (same framing). Nothing is trained and the fit is a mean and a covariance. The
server verified the weights file of the component and passes its path in ``component.weights``.

The spec, the files and the protocol are those of ``anomalydino.py`` (this worker builds on its ``Family``):
``params`` are ``resolution``, ``features`` and ``batch_size``; ``spec["test"]["random_weights"]`` (tests
only) builds the network with random weights.

- ``fit``: the mean and the inverse covariance of every position go into ``out/bank.npz`` (float32, with the
  channels kept, the patch grid and ``masked`` always false: PaDiM has no foreground mask). Each Normal image
  is also scored against the Gaussians of the images of the other near-duplicate groups (leave one out,
  exact: the moments of its group are subtracted): ``out/normal_scores.npy`` and ``out/normal_ids.json``,
  which is what the server chooses the threshold from; ``out/normal_vectors.npy`` is the global embedding of
  each Normal image (its L2-normalised mean feature).
- ``predict``: every image gets its patch score map ``out/anomaly/<image id>.npy`` (float16, the patch
  grid), its image score (the largest patch score) in ``out/image_scores.npy``, and its global embedding in
  ``out/vectors.npy``; the ids are in ``out/ids.json``.
"""

import json
import time
from pathlib import Path
from typing import Any

import _gaussian
import numpy as np
import timm
import torch
from anomalydino import Family as PatchKnnFamily

DEFAULT_RESOLUTION = 256
DEFAULT_FEATURES = 100
OUT_INDICES = (1, 2, 3)  # layers 1, 2 and 3 of the ResNet: strides 4, 8 and 16
STRIDE = 8  # the patch grid is the input over 8
FIT_PHASE = "bank"
LOO_PHASE = "normal_scores"
PREDICT_PHASE = "score"
BANK_FILE = "bank.npz"
VECTORS_FILE = "vectors.npy"
NORMAL_VECTORS_FILE = "normal_vectors.npy"
SELF_CHECK_SIZE = 64  # an 8 x 8 grid of patches
SELF_CHECK_FEATURES = 16


class Family(PatchKnnFamily):  # type: ignore[misc]
    """The PaDiM worker.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__(spec)
        params: dict[str, Any] = spec.get("params") or {}
        self.model: Any = None
        self.size = int(params.get("resolution", DEFAULT_RESOLUTION))
        self.features = max(1, int(params.get("features", DEFAULT_FEATURES)))
        self.indices = np.zeros(0, dtype=np.int64)

    def load(self) -> float:
        """Build the network, cut after layer 3, on the device, and choose the channels kept.

        Returns:
            The seconds it took.

        Raises:
            FileNotFoundError: if the weights file is missing.
        """
        started = time.perf_counter()
        if self.device == "cpu" and self.threads > 0:
            torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        options: dict[str, Any] = {"features_only": True, "out_indices": OUT_INDICES}
        if self.random_weights:
            options["pretrained"] = False
        else:
            if not self.weights or not Path(str(self.weights)).is_file():
                raise FileNotFoundError(f"weights file not found: {self.weights}")
            options["pretrained"] = True
            options["pretrained_cfg_overlay"] = {"file": str(self.weights)}
        self.model = timm.create_model(self.model_name, **options).eval().to(self.device)
        total = self.channels()
        generator = np.random.default_rng(self.seed)
        self.indices = np.sort(generator.permutation(total)[: min(self.features, total)]).astype(np.int64)
        return time.perf_counter() - started

    def channels(self) -> int:
        """Give the channels of the three layers together.

        Returns:
            The width of the joined features before the choice of the channels kept.
        """
        return int(sum(self.model.feature_info.channels()))

    def encode(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Give the features kept at each position and the global embedding.

        Args:
            batch: float32 ``(B, 3, size, size)``.

        Returns:
            float32 ``(B, positions, features)`` and float32 ``(B, channels)``, the L2-normalised mean of all
            the joined channels of each image.
        """
        grid = self.grid()
        with torch.inference_mode():
            layers = self.model(torch.from_numpy(batch).to(self.device))
            resized = [
                torch.nn.functional.adaptive_avg_pool2d(layer, grid)
                if int(layer.shape[2]) > grid[0]
                else torch.nn.functional.interpolate(layer, size=grid, mode="bilinear", align_corners=False)
                for layer in layers
            ]
            joined = torch.cat(resized, dim=1).float().flatten(2).transpose(1, 2)
            whole = torch.nn.functional.normalize(joined.mean(dim=1), dim=1)
            kept = joined[:, :, torch.from_numpy(self.indices).to(self.device)]
        tokens: np.ndarray = np.ascontiguousarray(kept.cpu().numpy(), dtype=np.float32)
        vectors: np.ndarray = np.ascontiguousarray(whole.cpu().numpy(), dtype=np.float32)
        return tokens, vectors

    def grid(self) -> tuple[int, int]:
        """Give the patch grid of the input size.

        Returns:
            ``(h, w)`` in patches.
        """
        return self.size // STRIDE, self.size // STRIDE

    def stack_vectors(self, vectors: list[np.ndarray]) -> np.ndarray:
        """Stack the global embeddings in a float16 matrix, empty but with the right width when none.

        Args:
            vectors: the embedding of each image read, float32 ``(dim,)``.

        Returns:
            float16 ``(len(vectors), dim)``.
        """
        if not vectors:
            return np.zeros((0, self.channels()), dtype=np.float16)
        return np.asarray(np.stack(vectors), dtype=np.float16)

    def fit(self, session: Any) -> dict[str, Any]:
        """Build the Gaussian of every position and the leave-one-out scores of the Normal images.

        Args:
            session: the protocol session.

        Returns:
            ``{normal_images, skipped, patches, grid, features, foreground_mask, seconds, device}``.

        Raises:
            ValueError: when no Normal image could be read.
        """
        started = time.perf_counter()
        self.load()
        shape = self.grid()
        read, tokens, vectors = self.read(session, FIT_PHASE)
        if not read:
            raise ValueError("no Normal image could be read")
        total = _gaussian.empty(shape[0] * shape[1], len(self.indices))
        for item in tokens:
            total = total + _gaussian.moments(item)
        mean, inverse = _gaussian.gaussian(total)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        ids = [str(item["id"]) for item in read]
        groups = [str(item.get("group") or item["id"]) for item in read]
        np.savez(
            self.out_dir / BANK_FILE,
            mean=mean,
            inverse=inverse,
            indices=self.indices,
            ids=np.asarray(ids),
            grid=np.asarray(shape, dtype=np.int32),
            masked=np.asarray(False),
        )
        np.save(self.out_dir / NORMAL_VECTORS_FILE, self.stack_vectors(vectors))
        normal_scores = self.leave_one_group_out(session, tokens, groups, total)
        np.save(self.out_dir / "normal_scores.npy", normal_scores)
        loo_ids = ids if len(normal_scores) else []
        (self.out_dir / "normal_ids.json").write_text(json.dumps(loo_ids), encoding="utf-8")
        return {
            "normal_images": len(read),
            "skipped": [item["id"] for item in self.images if item not in read],
            "patches": int(len(read) * shape[0] * shape[1]),
            "grid": list(shape),
            "features": int(len(self.indices)),
            "foreground_mask": False,
            "seconds": round(time.perf_counter() - started, 3),
            "device": self.device,
        }

    def leave_one_group_out(
        self, session: Any, tokens: list[np.ndarray], groups: list[str], total: _gaussian.Moments
    ) -> np.ndarray:
        """Score every Normal image against the Gaussians of the images of the other groups.

        Args:
            session: the protocol session.
            tokens: the features of each Normal image, float32 ``(positions, features)``.
            groups: the near-duplicate group of each.
            total: the moments of all the Normal images.

        Returns:
            float32 ``(n,)``, empty when every Normal image is in one group (nothing to compare with).
        """
        if len(set(groups)) < 2:
            return np.zeros(0, dtype=np.float32)
        scores = np.zeros(len(tokens), dtype=np.float32)
        done = 0
        for group in dict.fromkeys(groups):
            if session.cancelled():
                break
            members = [index for index, name in enumerate(groups) if name == group]
            rest = total
            for index in members:
                rest = rest - _gaussian.moments(tokens[index])
            mean, inverse = _gaussian.gaussian(rest)
            for index in members:
                scores[index] = float(_gaussian.mahalanobis(tokens[index], mean, inverse).max())
            done += len(members)
            session.progress(LOO_PHASE, done, len(tokens))
        return scores

    def predict(self, session: Any) -> dict[str, Any]:
        """Score the images of the spec against the Gaussians of a ``fit``.

        Args:
            session: the protocol session.

        Returns:
            ``{scored, skipped, total, seconds, images_per_second, foreground_mask, device}``.
        """
        load = np.load(str(self.bank_path))
        mean, inverse = load["mean"], load["inverse"]
        self.load()
        self.indices = load["indices"].astype(np.int64)
        maps_dir = self.out_dir / "anomaly"
        maps_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        shape = self.grid()
        read, tokens, vectors = self.read(session, PREDICT_PHASE)
        scores = np.zeros(len(read), dtype=np.float32)
        for index, (image, item) in enumerate(zip(read, tokens, strict=True)):
            if session.cancelled():
                break
            heat = _gaussian.mahalanobis(item, mean, inverse).reshape(shape)
            scores[index] = float(heat.max())
            np.save(maps_dir / f"{image['id']}.npy", heat.astype(np.float16))
        np.save(self.out_dir / "image_scores.npy", scores)
        np.save(self.out_dir / VECTORS_FILE, self.stack_vectors(vectors))
        (self.out_dir / "ids.json").write_text(json.dumps([image["id"] for image in read]), encoding="utf-8")
        seconds = time.perf_counter() - started
        return {
            "scored": len(read),
            "skipped": [item["id"] for item in self.images if item not in read],
            "total": len(self.images),
            "seconds": round(seconds, 3),
            "images_per_second": round(len(read) / seconds, 3) if seconds > 0 and read else 0.0,
            "foreground_mask": False,
            "device": self.device,
        }

    def self_check(self, session: Any) -> dict[str, Any]:
        """Check the contract on random inputs: feature shape, unit embeddings, 0 on the mean.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, checks}``.
        """
        self.size = SELF_CHECK_SIZE
        self.features = SELF_CHECK_FEATURES
        self.load()
        generator = np.random.default_rng(0)
        batch = generator.standard_normal((2, 3, self.size, self.size)).astype(np.float32)
        tokens, vectors = self.encode(batch)
        shape = self.grid()
        session.progress("self_check", 1, 1)
        checks: list[str] = []
        if tokens.shape[1:] == (shape[0] * shape[1], len(self.indices)):
            checks.append("shape")
        if np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
            checks.append("norm")
        mean, inverse = _gaussian.gaussian(_gaussian.moments(tokens[0]))
        near = float(_gaussian.mahalanobis(tokens[0], mean, inverse).max())
        far = float(_gaussian.mahalanobis(tokens[1], mean, inverse).max())
        if near < 1e-3 < far:
            checks.append("self_distance")
        return {"ok": len(checks) == 3, "checks": checks}
