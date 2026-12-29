"""The worker of the anomaly family ``ano-anomalydino``: ``fit``, ``predict``, ``self_check`` (torch + timm).

AnomalyDINO (Damm et al., WACV 2025): the patch tokens of DINOv2 are compared with a bank of patches of Normal
images; a patch far from every Normal patch is abnormal. Nothing is trained and nothing is downloaded: the
server verified the DINOv2 weights file of the component (the same file the classification families use) and
passes its path in ``component.weights``.

Spec (written by the server, or by ``tools/eval/anomaly/measure.py``): ``component`` (timm ``model``,
``weights``,
``mean``, ``std``, ``interpolation``), ``params`` (``resolution``, ``k``, ``foreground_mask``,
``batch_size``), ``inputs.images`` (``[{id, path, group}]``; ``group`` is the near-duplicate group,
optional), ``inputs.bank`` (``predict``: the ``bank.npz`` of a ``fit``), ``device``, ``threads``, ``seed``,
``out_dir``.
``spec["test"]["random_weights"]`` (tests only) builds the network with random weights.

- ``fit``: the patch tokens of every Normal image go into ``out/bank.npz`` (float16 tokens, the image each row
  comes from, the patch grid and whether the foreground mask is used). Each Normal image is also scored
  against the bank without itself and without its near-duplicate group (leave one out):
  ``out/normal_scores.npy`` and ``out/normal_ids.json``, which is what the server chooses the threshold from.
  ``out/normal_vectors.npy`` (float16) is the global embedding of each Normal image (its L2-normalised class
  token), in the order of the ``ids`` of the bank.
- ``predict``: every image gets its patch score map ``out/anomaly/<image id>.npy`` (float16, the patch grid)
  and its image score in ``out/image_scores.npy`` (float32, in the order of ``out/ids.json``), and its global
  embedding in ``out/vectors.npy`` (float16, same order), which the server orders the images with. The images
  are read and scored batch by batch, and each one keeps its score and embedding in ``out/scored/<id>.npz`` as
  soon as it is scored (``score_all``): a job that resumes after a restart or a cancel does not score them
  again when the bank, the version and the settings are the same (``_common.kept_outputs``).

The scoring itself (k-NN, top-1% aggregation, foreground mask) is ``_anomaly.py``.
"""

import hashlib
import json
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import _anomaly
import _common
import _embedding
import numpy as np
import timm
import torch
from _common import BANK_FILE, FIT_PHASE, LOO_PHASE, NORMAL_VECTORS_FILE, PREDICT_PHASE, VECTORS_FILE

DEFAULT_RESOLUTION = 448
BANK_CHUNK = 32768  # bank rows compared at once (patches x chunk x 4 bytes of similarities)
SELF_CHECK_SIZE = 56  # four patches a side
MAPS_DIR = "anomaly"  # ``predict``: the patch score map of each image
SCORED_DIR = (
    "scored"  # ``predict``: the score and embedding of each image scored, kept for a job that resumes
)


class Family:
    """The AnomalyDINO worker.

    Args:
        spec: the content of ``spec.json``.
    """

    CHECK_SIZE = SELF_CHECK_SIZE  # the side of the self-check input: a multiple of the patch size

    def __init__(self, spec: dict[str, Any]) -> None:
        component: dict[str, Any] = spec.get("component") or {}
        params: dict[str, Any] = spec.get("params") or {}
        self.model_name = str(component.get("model", ""))
        self.weights = component.get("weights")
        self.mean = [float(value) for value in component.get("mean", [0.485, 0.456, 0.406])]
        self.std = [float(value) for value in component.get("std", [0.229, 0.224, 0.225])]
        self.interpolation = str(component.get("interpolation", "bicubic"))
        self.size = int(params.get("resolution", DEFAULT_RESOLUTION))
        self.k = max(1, int(params.get("k", 1)))
        self.mask_setting = str(params.get("foreground_mask", _anomaly.MASK_AUTO))
        self.batch_size = max(1, int(params.get("batch_size", 4)))
        self.device = str(spec.get("device") or "cpu")
        self.threads = int(spec.get("threads") or 0)
        self.seed = int(spec.get("seed") or 0)
        self.random_weights = bool((spec.get("test") or {}).get("random_weights"))
        self.out_dir = Path(str(spec.get("out_dir") or "out"))
        inputs: dict[str, Any] = spec.get("inputs") or {}
        self.images: list[dict[str, Any]] = list(inputs.get("images") or [])
        self.bank_path = inputs.get("bank")
        # the images are left out: each answer is of one image (``score_all``)
        self.stamp = _common.inputs_stamp(
            {**spec, "inputs": {k: v for k, v in inputs.items() if k != "images"}}
        )
        self.model: Any = None

    def load(self) -> float:
        """Build the network on the device.

        Returns:
            The seconds it took.

        Raises:
            FileNotFoundError: if the weights file is missing.
        """
        started = time.perf_counter()
        if self.device == "cpu" and self.threads > 0:
            torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        options: dict[str, Any] = {"num_classes": 0, "img_size": self.size}
        if self.random_weights:
            options["pretrained"] = False
        else:
            if not self.weights or not Path(str(self.weights)).is_file():
                raise FileNotFoundError(f"weights file not found: {self.weights}")
            options["pretrained"] = True
            options["pretrained_cfg_overlay"] = {"file": str(self.weights)}
        self.model = timm.create_model(self.model_name, **options).eval().to(self.device)
        return time.perf_counter() - started

    def tokens(self, batch: np.ndarray) -> np.ndarray:
        """Give the L2-normalised patch tokens of the last block (after its norm).

        Args:
            batch: float32 ``(B, 3, size, size)``.

        Returns:
            float32 ``(B, patches, dim)``.
        """
        return self.encode(batch)[0]

    def encode(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Give the L2-normalised patch tokens and class token of the last block (after its norm).

        Args:
            batch: float32 ``(B, 3, size, size)``.

        Returns:
            float32 ``(B, patches, dim)`` and float32 ``(B, dim)``, the global embedding of each image.
        """
        with torch.inference_mode():
            features = self.model.forward_features(torch.from_numpy(batch).to(self.device))
            patches = features[:, int(getattr(self.model, "num_prefix_tokens", 1)) :, :].float()
            patches = torch.nn.functional.normalize(patches, dim=2)
            whole = torch.nn.functional.normalize(features[:, 0, :].float(), dim=1)
        tokens: np.ndarray = np.ascontiguousarray(patches.cpu().numpy(), dtype=np.float32)
        vectors: np.ndarray = np.ascontiguousarray(whole.cpu().numpy(), dtype=np.float32)
        return tokens, vectors

    def grid(self) -> tuple[int, int]:
        """Give the patch grid of the input size.

        Returns:
            ``(h, w)`` in patches.
        """
        patch = self.model.patch_embed.patch_size
        side = patch[0] if isinstance(patch, tuple | list) else int(patch)
        return self.size // side, self.size // side

    def read(
        self, session: Any, phase: str
    ) -> tuple[list[dict[str, Any]], list[np.ndarray], list[np.ndarray]]:
        """Decode the images of the spec and give their patch tokens; an unreadable image is skipped.

        Args:
            session: the protocol session.
            phase: the progress phase.

        Returns:
            ``(images read, tokens of each, global embedding of each)``, tokens float32 ``(patches, dim)``,
            embeddings float32 ``(dim,)``.
        """
        read: list[dict[str, Any]] = []
        tokens: list[np.ndarray] = []
        vectors: list[np.ndarray] = []
        total = len(self.images)
        session.progress(phase, 0, total)
        for start in range(0, total, self.batch_size):
            if session.cancelled():
                break
            found = self.read_batch(session, self.images[start : start + self.batch_size])
            read.extend(found[0])
            tokens.extend(found[1])
            vectors.extend(found[2])
            session.progress(phase, min(total, start + self.batch_size), total)
        return read, tokens, vectors

    def read_batch(
        self, session: Any, images: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[np.ndarray], list[np.ndarray]]:
        """Decode a batch of images and give their patch tokens; an unreadable image is skipped.

        Args:
            session: the protocol session (a ``bad_image`` warning for an unreadable image).
            images: ``[{id, path}]``.

        Returns:
            As ``read``, for the images of the batch.
        """
        arrays: list[np.ndarray] = []
        read: list[dict[str, Any]] = []
        for image in images:
            try:
                arrays.append(
                    _embedding.prepare(image["path"], self.size, self.mean, self.std, self.interpolation)
                )
                read.append(image)
            except _embedding.UNREADABLE as error:
                _common.warn_unreadable(session, image["id"], error)
        if not arrays:
            return [], [], []
        tokens, vectors = self.encode(np.stack(arrays))
        return read, list(tokens), list(vectors)

    def score_all(
        self, session: Any, heat_of: Callable[[np.ndarray], tuple[np.ndarray, float]]
    ) -> dict[str, Any]:
        """Read and score the images of the spec batch by batch, keeping each answer as soon as it is made.

        The images an earlier attempt of the job scored with the same bank, version and settings are not read
        again (``_common.kept_outputs``); they count as done and kept. ``image_scores.npy``, ``vectors.npy``
        and ``ids.json`` are written at the end from the answers kept, in the order of the spec.

        Args:
            session: the protocol session.
            heat_of: gives the patch map (float32, the grid) and the image score of the tokens of one image.

        Returns:
            ``{scored, skipped, total, seconds, images_per_second, device}``; the speed counts this attempt.
        """
        started = time.perf_counter()
        ids = [str(image["id"]) for image in self.images]
        digest = hashlib.sha256(self.stamp.encode("utf-8"))
        digest.update(Path(str(self.bank_path)).read_bytes())  # a bank learned again scores differently
        scored = self.out_dir / SCORED_DIR
        kept = _common.kept_outputs(scored, ids, digest.hexdigest())
        maps = self.out_dir / MAPS_DIR
        maps.mkdir(parents=True, exist_ok=True)
        left = [image for image in self.images if str(image["id"]) not in kept]
        done, total, new = len(kept), len(self.images), 0
        session.progress(PREDICT_PHASE, done, total, kept=len(kept))
        for start in range(0, len(left), self.batch_size):
            if session.cancelled():
                break
            batch = left[start : start + self.batch_size]
            read, tokens, vectors = self.read_batch(session, batch)
            for image, item, vector in zip(read, tokens, vectors, strict=True):
                heat, value = heat_of(item)
                np.save(maps / f"{image['id']}.npy", heat.astype(np.float16))  # whole before its answer
                _common.save_npz(
                    scored / f"{image['id']}.npz", score=np.float32(value), vector=vector.astype(np.float16)
                )
            done, new = done + len(batch), new + len(read)
            session.progress(PREDICT_PHASE, done, total, kept=len(kept))
        answered = {image_id: None for image_id in ids if (scored / f"{image_id}.npz").is_file()}
        values: list[float] = []
        vectors_kept: list[np.ndarray] = []
        for image_id in answered:
            with np.load(scored / f"{image_id}.npz") as answer:
                values.append(float(answer["score"]))
                vectors_kept.append(answer["vector"])
        np.save(self.out_dir / "image_scores.npy", np.asarray(values, dtype=np.float32))
        np.save(self.out_dir / VECTORS_FILE, self.stack_vectors(vectors_kept))
        (self.out_dir / "ids.json").write_text(json.dumps(list(answered)), encoding="utf-8")
        seconds = time.perf_counter() - started
        return {
            "scored": len(answered),
            "skipped": [image_id for image_id in ids if image_id not in answered],
            "total": total,
            "seconds": round(seconds, 3),
            "images_per_second": round(new / seconds, 3) if seconds > 0 and new else 0.0,
            "device": self.device,
        }

    def mask_shares(self, tokens: list[np.ndarray], shape: tuple[int, int]) -> list[tuple[float, float]]:
        """Say how much of the centre and of the image the foreground mask keeps on each Normal image.

        Args:
            tokens: the patch tokens of each Normal image, float32 ``(patches, dim)``.
            shape: the patch grid.

        Returns:
            ``_anomaly.mask_shares`` of each image mask; the family decides from them whether it is used.
        """
        return [_anomaly.mask_shares(_anomaly.foreground_mask(item, shape)) for item in tokens]

    def stack_vectors(self, vectors: list[np.ndarray]) -> np.ndarray:
        """Stack the global embeddings in a float16 matrix, empty but with the right width when none.

        Args:
            vectors: the embedding of each image read, float32 ``(dim,)``.

        Returns:
            float16 ``(len(vectors), dim)``.
        """
        if not vectors:
            return np.zeros((0, int(self.model.num_features)), dtype=np.float16)
        return np.asarray(np.stack(vectors), dtype=np.float16)

    def nearest(self, query: np.ndarray, bank: Any, keep: Any = None) -> np.ndarray:
        """Give the patch scores of one image against the bank.

        Args:
            query: float32 ``(patches, dim)``.
            bank: float32 tensor ``(rows, dim)`` on the device.
            keep: optional boolean tensor ``(rows,)``, the rows that may be neighbours.

        Returns:
            float32 ``(patches,)``.
        """
        rows = bank if keep is None else bank[keep]
        best = np.zeros((query.shape[0], 0), dtype=np.float32)
        with torch.inference_mode():
            patches = torch.from_numpy(query).to(self.device)
            for start in range(0, int(rows.shape[0]), BANK_CHUNK):
                similarities = patches @ rows[start : start + BANK_CHUNK].T
                top = torch.topk(similarities, min(self.k, int(similarities.shape[1])), dim=1).values
                best = _anomaly.merge_top(best, top.cpu().numpy().astype(np.float32), self.k)
        result: np.ndarray = _anomaly.patch_scores(best)
        return result

    def score(
        self, tokens: np.ndarray, shape: tuple[int, int], masked: bool, bank: Any, keep: Any = None
    ) -> tuple[np.ndarray, float]:
        """Score one image: its patch map and its image score.

        Args:
            tokens: float32 ``(patches, dim)``.
            shape: the patch grid.
            masked: whether the foreground mask is used.
            bank: the bank on the device.
            keep: the rows of the bank that may be neighbours (None: all).

        Returns:
            ``(map float32 (h, w), image score)``; patches outside the mask score 0 on the map.
        """
        scores = self.nearest(tokens, bank, keep).reshape(shape)
        mask = _anomaly.foreground_mask(tokens, shape) if masked else None
        if mask is not None:
            scores = np.where(mask, scores, np.float32(0.0)).astype(np.float32)
        return scores, _anomaly.image_score(scores, mask)

    def fit(self, session: Any) -> dict[str, Any]:
        """Build the bank of Normal patches and the leave-one-out scores of the Normal images.

        Args:
            session: the protocol session.

        Returns:
            ``{normal_images, skipped, patches, grid, foreground_mask, seconds, device}``.

        Raises:
            ValueError: when no Normal image could be read.
        """
        started = time.perf_counter()
        self.load()
        shape = self.grid()
        read, tokens, vectors = self.read(session, FIT_PHASE)
        if not read:
            raise ValueError("no Normal image could be read")
        shares = self.mask_shares(tokens, shape)
        masked = _anomaly.use_mask(self.mask_setting, shares)
        owners = np.repeat(np.arange(len(read), dtype=np.int32), [len(item) for item in tokens])
        stacked = np.concatenate(tokens)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        ids = [str(item["id"]) for item in read]
        groups = [str(item.get("group") or item["id"]) for item in read]
        np.savez(
            self.out_dir / BANK_FILE,
            tokens=stacked.astype(np.float16),
            owners=owners,
            ids=np.asarray(ids),
            grid=np.asarray(shape, dtype=np.int32),
            masked=np.asarray(masked),
        )
        np.save(self.out_dir / NORMAL_VECTORS_FILE, self.stack_vectors(vectors))
        normal_scores = self.leave_one_out(session, tokens, groups, owners, stacked, shape, masked)
        np.save(self.out_dir / "normal_scores.npy", normal_scores)
        loo_ids = ids if len(normal_scores) else []
        (self.out_dir / "normal_ids.json").write_text(json.dumps(loo_ids), encoding="utf-8")
        return {
            "normal_images": len(read),
            "skipped": [item["id"] for item in self.images if item not in read],
            "patches": int(stacked.shape[0]),
            "grid": list(shape),
            "foreground_mask": masked,
            "seconds": round(time.perf_counter() - started, 3),
            "device": self.device,
        }

    def leave_one_out(
        self,
        session: Any,
        tokens: list[np.ndarray],
        groups: list[str],
        owners: np.ndarray,
        stacked: np.ndarray,
        shape: tuple[int, int],
        masked: bool,
    ) -> np.ndarray:
        """Score every Normal image against the bank of the other groups.

        Args:
            session: the protocol session.
            tokens: the tokens of each Normal image.
            groups: the near-duplicate group of each.
            owners: the image of each bank row.
            stacked: the bank, float32 ``(rows, dim)``.
            shape: the patch grid.
            masked: whether the foreground mask is used.

        Returns:
            float32 ``(n,)``, empty when every Normal image is in one group (nothing to compare with).
        """
        group_of_row = np.asarray(groups)[owners]
        if len(set(groups)) < 2:
            return np.zeros(0, dtype=np.float32)
        bank = torch.from_numpy(stacked).to(self.device)
        scores = np.zeros(len(tokens), dtype=np.float32)
        for index, item in enumerate(tokens):
            if session.cancelled():
                break
            keep = torch.from_numpy(group_of_row != groups[index]).to(self.device)
            scores[index] = self.score(item, shape, masked, bank, keep)[1]
            session.progress(LOO_PHASE, index + 1, len(tokens))
        return scores

    def predict(self, session: Any) -> dict[str, Any]:
        """Score the images of the spec against the bank of a ``fit`` (``score_all``).

        Args:
            session: the protocol session.

        Returns:
            ``{scored, skipped, total, seconds, images_per_second, foreground_mask, device}``.
        """
        load = np.load(str(self.bank_path))
        stacked = load["tokens"].astype(np.float32)
        masked = bool(load["masked"])
        self.load()
        bank = torch.from_numpy(stacked).to(self.device)
        heat_of = partial(self.score, shape=self.grid(), masked=masked, bank=bank)
        return {**self.score_all(session, heat_of), "foreground_mask": masked}

    def self_check(self, session: Any) -> dict[str, Any]:
        """Check the contract on random inputs: token shape and norm, a patch scores 0 against itself.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, checks}``.
        """
        self.size = self.CHECK_SIZE
        self.load()
        generator = np.random.default_rng(0)
        batch = generator.standard_normal((2, 3, self.size, self.size)).astype(np.float32)
        tokens = self.tokens(batch)
        shape = self.grid()
        session.progress("self_check", 1, 1)
        checks: list[str] = []
        if tokens.shape[1] == shape[0] * shape[1]:
            checks.append("shape")
        if np.allclose(np.linalg.norm(tokens, axis=2), 1.0, atol=1e-4):
            checks.append("norm")
        bank = torch.from_numpy(tokens[0]).to(self.device)
        if float(self.nearest(tokens[0], bank).max()) < 1e-4:
            checks.append("self_distance")
        return {"ok": len(checks) == 3, "checks": checks}
