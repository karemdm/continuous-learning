"""The worker of the anomaly family ``ano-patchcore``: ``fit``, ``predict``, ``self_check`` (torch + timm).

PatchCore (Roth et al., CVPR 2022): the mid-level features of a WideResNet-50-2 trained on ImageNet (layers 2
and 3) are averaged over a 3 x 3 neighbourhood, joined on the grid of layer 2 and kept as the patches of every
Normal image; a greedy coreset (``_coreset.py``) shrinks that memory bank, and a patch of a new image scores
its Euclidean distance to the nearest patch of the bank. Nothing is trained. The server verified the weights
file of the component and passes its path in ``component.weights``.

The spec, the files and the protocol are those of ``anomalydino.py`` (this worker builds on its ``Family``
through ``_resnet_patches.py``, which builds the ResNet): ``params`` are ``resolution``,
``coreset_ratio`` and ``batch_size``; ``spec["test"]["random_weights"]`` (tests only) builds the network
with random weights.

- ``fit``: the patches of every Normal image are shrunk by the coreset into ``out/bank.npz`` (float32 patches,
  the image each row comes from, the patch grid, ``masked`` always false: PatchCore has no foreground mask).
  Each Normal image is also scored against the rows of the bank that come from other near-duplicate groups
  (leave one out): ``out/normal_scores.npy`` and ``out/normal_ids.json``, which is what the server chooses the
  threshold from; ``out/normal_vectors.npy`` is the global embedding of each Normal image (its L2-normalised
  mean feature). The bank and each leave-one-out score are kept as soon as they are made (``_kept_fit.py``): a
  job that resumes builds neither again.
- ``predict``: every image gets its patch score map ``out/anomaly/<image id>.npy`` (float16, the patch grid),
  its image score (the largest patch score) in ``out/image_scores.npy``, and its global embedding in
  ``out/vectors.npy``; the ids are in ``out/ids.json``. Each answer is kept as soon as it is made, as in
  ``anomalydino.py`` (``score_all``), so a job that resumes does not score the images again.
"""

import json
import time
from functools import partial
from typing import Any

import _coreset
import _kept_fit
import numpy as np
import torch
from _common import FIT_PHASE, NORMAL_VECTORS_FILE
from _resnet_patches import ResNetFamily

DEFAULT_RESOLUTION = 256
DEFAULT_RATIO = 0.1
BANK_CHUNK = 16384  # bank rows compared at once (patches x chunk x 4 bytes of distances)
SELF_CHECK_SIZE = 64  # an 8 x 8 grid of patches
SELF_TOLERANCE = 0.05  # the distance of a patch to itself the matrix product of ``cdist`` may leave


class Family(ResNetFamily):  # type: ignore[misc]
    """The PatchCore worker.

    Args:
        spec: the content of ``spec.json``.
    """

    OUT_INDICES = (2, 3)  # layers 2 and 3 of the ResNet: strides 8 and 16

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__(spec)
        params: dict[str, Any] = spec.get("params") or {}
        self.size = int(params.get("resolution", DEFAULT_RESOLUTION))
        self.ratio = float(params.get("coreset_ratio", DEFAULT_RATIO))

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
        patches = sum(len(item) for item in tokens)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        ids = [str(item["id"]) for item in read]
        groups = [str(item.get("group") or item["id"]) for item in read]
        kept = _kept_fit.kept_bank(self.out_dir, self.fit_stamp, ids)
        if kept is None:
            kept = self.coreset_bank(tokens, ids, shape)
        rows, bank_owners = kept["tokens"], kept["owners"]
        np.save(self.out_dir / NORMAL_VECTORS_FILE, self.stack_vectors(vectors))
        score_group = partial(self.group_scores, tokens, groups, bank_owners, rows, shape)
        normal_scores = _kept_fit.leave_one_group_out(
            session, self.out_dir, self.fit_stamp, ids, groups, score_group
        )
        np.save(self.out_dir / "normal_scores.npy", normal_scores)
        loo_ids = ids if len(normal_scores) else []
        (self.out_dir / "normal_ids.json").write_text(json.dumps(loo_ids), encoding="utf-8")
        return {
            "normal_images": len(read),
            "skipped": [item["id"] for item in self.images if item not in read],
            "patches": int(patches),
            "bank_rows": int(rows.shape[0]),
            "grid": list(shape),
            "foreground_mask": False,
            "seconds": round(time.perf_counter() - started, 3),
            "device": self.device,
        }

    def coreset_bank(
        self, tokens: list[np.ndarray], ids: list[str], shape: tuple[int, int]
    ) -> dict[str, Any]:
        """Shrink the patches of the Normal images by the coreset and write the bank (``_kept_fit``).

        Args:
            tokens: the patches of each Normal image.
            ids: the id of each.
            shape: the patch grid.

        Returns:
            The arrays of ``bank.npz`` by name.
        """
        owners = np.repeat(np.arange(len(tokens), dtype=np.int32), [len(item) for item in tokens])
        stacked = np.concatenate(tokens)
        chosen = _coreset.greedy_coreset(stacked, _coreset.target_count(len(stacked), self.ratio), self.seed)
        arrays = {
            "tokens": stacked[chosen],
            "owners": owners[chosen],
            "ids": np.asarray(ids),
            "grid": np.asarray(shape, dtype=np.int32),
            "masked": np.asarray(False),
        }
        _kept_fit.save_bank(self.out_dir, self.fit_stamp, **arrays)
        return arrays

    def group_scores(
        self,
        tokens: list[np.ndarray],
        groups: list[str],
        bank_owners: np.ndarray,
        rows: np.ndarray,
        shape: tuple[int, int],
        members: list[int],
    ) -> list[float]:
        """Score the Normal images of one group against the rows of the coreset from the other groups.

        Args:
            tokens: the patches of each Normal image.
            groups: the near-duplicate group of each.
            bank_owners: the image each row of the coreset comes from.
            rows: the coreset, float32 ``(rows, dim)``.
            shape: the patch grid.
            members: the indices of the images of the group.

        Returns:
            The image score of each member, in order; 0 when its group owns the whole coreset.
        """
        allowed = np.asarray(groups)[bank_owners] != groups[members[0]]
        if not allowed.any():
            return [0.0] * len(members)
        bank = torch.from_numpy(rows).to(self.device)
        keep = torch.from_numpy(allowed).to(self.device)
        return [float(self.patch_map(tokens[index], shape, bank, keep).max()) for index in members]

    def predict(self, session: Any) -> dict[str, Any]:
        """Score the images of the spec against the bank of a ``fit`` (``score_all``).

        Args:
            session: the protocol session.

        Returns:
            ``{scored, skipped, total, seconds, images_per_second, foreground_mask, device}``.
        """
        load = np.load(str(self.bank_path))
        self.load()
        bank = torch.from_numpy(load["tokens"].astype(np.float32)).to(self.device)
        return {**self.score_all(session, partial(self.max_map, self.grid(), bank)), "foreground_mask": False}

    def max_map(self, shape: tuple[int, int], bank: Any, tokens: np.ndarray) -> tuple[np.ndarray, float]:
        """Give the patch map of one image and its image score, the highest patch score.

        Args:
            shape: the patch grid.
            bank: the coreset on the device.
            tokens: float32 ``(patches, dim)``.

        Returns:
            ``(map float32 (h, w), image score)``.
        """
        heat = self.patch_map(tokens, shape, bank)
        return heat, float(heat.max())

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
