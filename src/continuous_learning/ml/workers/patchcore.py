"""The worker of the anomaly family ``ano-patchcore``: ``fit``, ``predict``, ``self_check`` (torch + timm).

PatchCore (Roth et al., CVPR 2022): the mid-level features of a WideResNet-50-2 trained on ImageNet (layers 2
and 3) are averaged over a 3 x 3 neighbourhood, joined on the grid of layer 2 and kept as the patches of every
Normal image; a greedy coreset (``_coreset.py``) shrinks that memory bank, and a patch of a new image scores
its Euclidean distance to the nearest patch of the bank. Nothing is trained. The server verified the weights
file of the component and passes its path in ``component.weights``.

The spec, the files and the protocol are those of ``anomalydino.py`` (this worker builds on its ``Family``):
``params`` are ``resolution``, ``coreset_ratio`` and ``batch_size``; ``spec["test"]["random_weights"]`` (tests
only) builds the network with random weights.

- ``fit``: the patches of every Normal image are shrunk by the coreset into ``out/bank.npz`` (float32 patches,
  the image each row comes from, the patch grid, ``masked`` always false: PatchCore has no foreground mask).
  Each Normal image is also scored against the rows of the bank that come from other near-duplicate groups
  (leave one out): ``out/normal_scores.npy`` and ``out/normal_ids.json``, which is what the server chooses the
  threshold from; ``out/normal_vectors.npy`` is the global embedding of each Normal image (its L2-normalised
  mean feature).
- ``predict``: every image gets its patch score map ``out/anomaly/<image id>.npy`` (float16, the patch grid),
  its image score (the largest patch score) in ``out/image_scores.npy``, and its global embedding in
  ``out/vectors.npy``; the ids are in ``out/ids.json``.
"""

import json
import time
from pathlib import Path
from typing import Any

import _coreset
import numpy as np
import timm
import torch
from anomalydino import Family as PatchKnnFamily

DEFAULT_RESOLUTION = 256
DEFAULT_RATIO = 0.1
OUT_INDICES = (2, 3)  # layers 2 and 3 of the ResNet: strides 8 and 16
STRIDE = 8  # the stride of the joined features: the patch grid is the input over 8
BANK_CHUNK = 16384  # bank rows compared at once (patches x chunk x 4 bytes of distances)
FIT_PHASE = "bank"
LOO_PHASE = "normal_scores"
PREDICT_PHASE = "score"
BANK_FILE = "bank.npz"
VECTORS_FILE = "vectors.npy"
NORMAL_VECTORS_FILE = "normal_vectors.npy"
SELF_CHECK_SIZE = 64  # an 8 x 8 grid of patches
SELF_TOLERANCE = 0.05  # the distance of a patch to itself the matrix product of ``cdist`` may leave


class Family(PatchKnnFamily):  # type: ignore[misc]
    """The PatchCore worker.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__(spec)
        self.model: Any = None
        params: dict[str, Any] = spec.get("params") or {}
        self.size = int(params.get("resolution", DEFAULT_RESOLUTION))
        self.ratio = float(params.get("coreset_ratio", DEFAULT_RATIO))

    def load(self) -> float:
        """Build the network, cut after layer 3, on the device.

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
        return time.perf_counter() - started

    def encode(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Give the patch features (layers 2 and 3, averaged over neighbours, joined) and the embedding.

        Args:
            batch: float32 ``(B, 3, size, size)``.

        Returns:
            float32 ``(B, patches, dim)`` and float32 ``(B, dim)``, the L2-normalised mean feature of each
            image.
        """
        with torch.inference_mode():
            layers = self.model(torch.from_numpy(batch).to(self.device))
            pooled = [torch.nn.functional.avg_pool2d(layer, 3, stride=1, padding=1) for layer in layers]
            height, width = int(pooled[0].shape[2]), int(pooled[0].shape[3])
            resized = [
                torch.nn.functional.interpolate(
                    layer, size=(height, width), mode="bilinear", align_corners=False
                )
                for layer in pooled[1:]
            ]
            joined = torch.cat([pooled[0], *resized], dim=1).float()
            patches = joined.flatten(2).transpose(1, 2)
            whole = torch.nn.functional.normalize(patches.mean(dim=1), dim=1)
        tokens: np.ndarray = np.ascontiguousarray(patches.cpu().numpy(), dtype=np.float32)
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
            return np.zeros((0, int(sum(self.model.feature_info.channels()))), dtype=np.float16)
        return np.asarray(np.stack(vectors), dtype=np.float16)

    def nearest(self, query: np.ndarray, bank: Any, keep: Any = None) -> np.ndarray:
        """Give the patch scores of one image against the bank: the distance to the nearest row.

        Args:
            query: float32 ``(patches, dim)``.
            bank: float32 tensor ``(rows, dim)`` on the device.
            keep: optional boolean tensor ``(rows,)``, the rows that may be neighbours.

        Returns:
            float32 ``(patches,)``.
        """
        rows = bank if keep is None else bank[keep]
        best = torch.full((query.shape[0],), float("inf"), device=self.device)
        with torch.inference_mode():
            patches = torch.from_numpy(query).to(self.device)
            for start in range(0, int(rows.shape[0]), BANK_CHUNK):
                distances = torch.cdist(patches, rows[start : start + BANK_CHUNK])
                best = torch.minimum(best, distances.min(dim=1).values)
        result: np.ndarray = best.cpu().numpy().astype(np.float32)
        return result

    def patch_map(
        self, tokens: np.ndarray, shape: tuple[int, int], bank: Any, keep: Any = None
    ) -> np.ndarray:
        """Score one image: its patch map.

        Args:
            tokens: float32 ``(patches, dim)``.
            shape: the patch grid.
            bank: the bank on the device.
            keep: the rows of the bank that may be neighbours (None: all).

        Returns:
            float32 ``(h, w)``.
        """
        return self.nearest(tokens, bank, keep).reshape(shape)

    def fit(self, session: Any) -> dict[str, Any]:
        """Build the coreset bank of Normal patches and the leave-one-out scores of the Normal images.

        Args:
            session: the protocol session.

        Returns:
            ``{normal_images, skipped, patches, bank_rows, grid, foreground_mask, seconds, device}``.

        Raises:
            ValueError: when no Normal image could be read.
        """
        started = time.perf_counter()
        self.load()
        shape = self.grid()
        read, tokens, vectors = self.read(session, FIT_PHASE)
        if not read:
            raise ValueError("no Normal image could be read")
        owners = np.repeat(np.arange(len(read), dtype=np.int32), [len(item) for item in tokens])
        stacked = np.concatenate(tokens)
        chosen = _coreset.greedy_coreset(stacked, _coreset.target_count(len(stacked), self.ratio), self.seed)
        rows = stacked[chosen]
        bank_owners = owners[chosen]
        self.out_dir.mkdir(parents=True, exist_ok=True)
        ids = [str(item["id"]) for item in read]
        groups = [str(item.get("group") or item["id"]) for item in read]
        np.savez(
            self.out_dir / BANK_FILE,
            tokens=rows,
            owners=bank_owners,
            ids=np.asarray(ids),
            grid=np.asarray(shape, dtype=np.int32),
            masked=np.asarray(False),
        )
        np.save(self.out_dir / NORMAL_VECTORS_FILE, self.stack_vectors(vectors))
        normal_scores = self.coreset_leave_one_out(session, tokens, groups, bank_owners, rows, shape)
        np.save(self.out_dir / "normal_scores.npy", normal_scores)
        loo_ids = ids if len(normal_scores) else []
        (self.out_dir / "normal_ids.json").write_text(json.dumps(loo_ids), encoding="utf-8")
        return {
            "normal_images": len(read),
            "skipped": [item["id"] for item in self.images if item not in read],
            "patches": int(stacked.shape[0]),
            "bank_rows": int(rows.shape[0]),
            "grid": list(shape),
            "foreground_mask": False,
            "seconds": round(time.perf_counter() - started, 3),
            "device": self.device,
        }

    def coreset_leave_one_out(
        self,
        session: Any,
        tokens: list[np.ndarray],
        groups: list[str],
        bank_owners: np.ndarray,
        rows: np.ndarray,
        shape: tuple[int, int],
    ) -> np.ndarray:
        """Score every Normal image against the rows of the coreset that come from the other groups.

        Args:
            session: the protocol session.
            tokens: the patches of each Normal image.
            groups: the near-duplicate group of each.
            bank_owners: the image each row of the coreset comes from.
            rows: the coreset, float32 ``(rows, dim)``.
            shape: the patch grid.

        Returns:
            float32 ``(n,)``, empty when every Normal image is in one group (nothing to compare with); an
            image whose group owns the whole coreset scores 0.
        """
        if len(set(groups)) < 2:
            return np.zeros(0, dtype=np.float32)
        group_of_row = np.asarray(groups)[bank_owners]
        bank = torch.from_numpy(rows).to(self.device)
        scores = np.zeros(len(tokens), dtype=np.float32)
        for index, item in enumerate(tokens):
            if session.cancelled():
                break
            allowed = group_of_row != groups[index]
            if allowed.any():
                keep = torch.from_numpy(allowed).to(self.device)
                scores[index] = float(self.patch_map(item, shape, bank, keep).max())
            session.progress(LOO_PHASE, index + 1, len(tokens))
        return scores

    def predict(self, session: Any) -> dict[str, Any]:
        """Score the images of the spec against the bank of a ``fit``.

        Args:
            session: the protocol session.

        Returns:
            ``{scored, skipped, total, seconds, images_per_second, foreground_mask, device}``.
        """
        load = np.load(str(self.bank_path))
        self.load()
        shape = self.grid()
        bank = torch.from_numpy(load["tokens"].astype(np.float32)).to(self.device)
        maps_dir = self.out_dir / "anomaly"
        maps_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        read, tokens, vectors = self.read(session, PREDICT_PHASE)
        scores = np.zeros(len(read), dtype=np.float32)
        for index, (image, item) in enumerate(zip(read, tokens, strict=True)):
            if session.cancelled():
                break
            heat = self.patch_map(item, shape, bank)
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
        """Check the contract on random inputs: patch shape, a patch scores 0 against itself, a far one above.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, checks}``.
        """
        self.size = SELF_CHECK_SIZE
        self.load()
        generator = np.random.default_rng(0)
        batch = generator.standard_normal((2, 3, self.size, self.size)).astype(np.float32)
        tokens, vectors = self.encode(batch)
        shape = self.grid()
        session.progress("self_check", 1, 1)
        checks: list[str] = []
        if tokens.shape[1] == shape[0] * shape[1]:
            checks.append("shape")
        if np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-4):
            checks.append("norm")
        bank = torch.from_numpy(tokens[0]).to(self.device)
        if (
            float(self.nearest(tokens[0], bank).max())
            < SELF_TOLERANCE
            < float(self.nearest(tokens[1], bank).max())
        ):
            checks.append("self_distance")
        return {"ok": len(checks) == 3, "checks": checks}
