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
  token), in the order of the ``ids`` of the bank. Each leave-one-out score is kept as soon as it is made
  (``_kept_fit.py``): a job that resumes scores only the groups left.
- ``predict``: every image gets its patch score map ``out/anomaly/<image id>.npy`` (float16, the patch grid)
  and its image score in ``out/image_scores.npy`` (float32, in the order of ``out/ids.json``), and its global
  embedding in ``out/vectors.npy`` (float16, same order), which the server orders the images with. The images
  are read and scored batch by batch, and each answer is kept as soon as it is made (``_kept_scores.py``): a
  job that resumes after a restart or a pause does not score the images again.

The scoring itself (k-NN, top-1% aggregation, foreground mask) is ``_anomaly.py``.
"""

import json
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import _anomaly
import _common
import _embedding
import _kept_fit
import _kept_scores
import numpy as np
import timm
import torch
from _common import BANK_FILE, FIT_PHASE, NORMAL_VECTORS_FILE

DEFAULT_RESOLUTION = 448
BANK_CHUNK = 32768  # bank rows compared at once (patches x chunk x 4 bytes of similarities)
SELF_CHECK_SIZE = 56  # four patches a side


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
        self.stamp = _kept_scores.predict_stamp(spec)
        self.fit_stamp = _common.inputs_stamp(spec)  # what the bank and the scores of a ``fit`` depend on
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
        """Read and score the images of the spec batch by batch, keeping each answer (``_kept_scores``).

        Args:
            session: the protocol session.
            heat_of: gives the patch map (float32, the grid) and the image score of the tokens of one image.

        Returns:
            ``{scored, skipped, total, seconds, images_per_second, device}``; the speed counts this attempt.
        """
        answer = partial(self.answer_batch, session, heat_of)
        width = int(self.stack_vectors([]).shape[1])  # a family that builds on this one has its own width
        found = _kept_scores.score_kept(
            session, self.out_dir, self.images, self.stamp, self.batch_size, width, answer
        )
        return {**found, "device": self.device}

    def answer_batch(
        self,
        session: Any,
        heat_of: Callable[[np.ndarray], tuple[np.ndarray, float]],
        images: list[dict[str, Any]],
    ) -> list[_kept_scores.Answer]:
        """Read a batch of images and score each one.

        Args:
            session: the protocol session.
            heat_of: as in ``score_all``.
            images: ``[{id, path}]``.

        Returns:
            ``(id, map, score, embedding)`` of each image read.
        """
        read, tokens, vectors = self.read_batch(session, images)
        answers: list[_kept_scores.Answer] = []
        for image, item, vector in zip(read, tokens, vectors, strict=True):
            heat, value = heat_of(item)
            answers.append((str(image["id"]), heat, value, vector))
        return answers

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
        bank = torch.from_numpy(stacked).to(self.device)
        score_group = partial(
            self.group_scores, tokens, groups, np.asarray(groups)[owners], shape, masked, bank
        )
        normal_scores = _kept_fit.leave_one_group_out(
            session, self.out_dir, self.fit_stamp, ids, groups, score_group
        )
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

    def group_scores(
        self,
        tokens: list[np.ndarray],
        groups: list[str],
        group_of_row: np.ndarray,
        shape: tuple[int, int],
        masked: bool,
        bank: Any,
        members: list[int],
    ) -> list[float]:
        """Score the Normal images of one group against the rows of the bank of the other groups.

        Args:
            tokens: the tokens of each Normal image.
            groups: the near-duplicate group of each.
            group_of_row: the group of each bank row.
            shape: the patch grid.
            masked: whether the foreground mask is used.
            bank: the bank on the device, float32 ``(rows, dim)``.
            members: the indices of the images of the group.

        Returns:
            The image score of each member, in order.
        """
        keep = torch.from_numpy(group_of_row != groups[members[0]]).to(self.device)
        return [self.score(tokens[index], shape, masked, bank, keep)[1] for index in members]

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
