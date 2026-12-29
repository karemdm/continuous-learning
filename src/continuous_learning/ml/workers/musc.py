"""The worker of the anomaly family ``ano-musc``: ``fit``, ``predict``, ``self_check`` (torch + timm).

MuSc (Li et al., ICLR 2024): an image is scored against the other images of a pool, with no label
(``_musc.py``). The worker builds on the AnomalyDINO worker (``anomalydino.py``): the same DINOv2 weights
file, files and protocol. The features of an image are those of four middle blocks (their patch tokens
averaged over a 3 x 3 neighbourhood, each L2-normalised, joined and scaled so that a dot product is the
mean cosine of the layers).

Spec: ``component`` (timm ``model``, ``weights``, ``mean``, ``std``, ``interpolation``), ``params``
(``resolution``, ``closest_share``, ``batch_size``), ``inputs.images`` (``[{id, path, group}]``),
``inputs.bank`` (``predict``), ``device``, ``threads``, ``seed``, ``out_dir``.
``spec["test"]["random_weights"]`` (tests only).

- ``fit``: the Normal images, when there are any, are the part of the pool known to be normal: their
  features go into ``out/bank.npz`` (float16, the image and group each row comes from). Each of them is
  also scored against the others of other groups (``out/normal_scores.npy``, ``out/normal_ids.json``), each
  score kept as soon as it is made (``_kept_fit.py``); with fewer than two groups nothing is scored. With no
  Normal image the bank is empty: the family works from the pool alone.
- ``predict``: the pool is the bank and the images of the spec; each image of the spec is scored against
  all the others: ``out/anomaly/<image id>.npy`` (float16, the patch grid), ``out/image_scores.npy``,
  ``out/vectors.npy`` (the L2-normalised mean of the last block's tokens), ``out/ids.json``. The Normal
  images of the bank are scored in the same pool and replace ``normal_scores.npy`` and ``normal_ids.json``:
  a score depends on the size of its pool, so the threshold is chosen from them. The features of each image
  are kept in ``out/features/<image id>.npz`` as soon as it is read (``read_kept``), so a job that resumes
  does not read the images again; the pool is scored again whole.
"""

import json
import time
from functools import partial
from typing import Any

import _common
import _kept_fit
import _musc
import numpy as np
import torch
from _common import BANK_FILE, FIT_PHASE, PREDICT_PHASE
from anomalydino import Family as PatchKnnFamily

DEFAULT_RESOLUTION = 224
DEFAULT_SHARE = 0.1
LAYERS = (5, 7, 9, 11)  # the blocks (from 0) whose tokens are compared
SELF_CHECK_SIZE = 56
FEATURES_DIR = "features"  # ``predict``: the features of each image read, kept for a job that resumes


class Family(PatchKnnFamily):  # type: ignore[misc]
    """The MuSc worker.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__(spec)
        params: dict[str, Any] = spec.get("params") or {}
        self.size = int(params.get("resolution", DEFAULT_RESOLUTION))
        self.share = float(params.get("closest_share", DEFAULT_SHARE))
        self.model: Any = None

    def encode(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Give the features of the patches (four blocks joined) and the global embedding.

        Args:
            batch: float32 ``(B, 3, size, size)``.

        Returns:
            float32 ``(B, patches, 4 * dim)`` and float32 ``(B, dim)``, the L2-normalised mean token of the
            last block of each image.
        """
        with torch.inference_mode():
            layers = self.model.forward_intermediates(
                torch.from_numpy(batch).to(self.device),
                indices=list(LAYERS),
                norm=False,
                output_fmt="NCHW",
                intermediates_only=True,
            )
            pooled = [torch.nn.functional.avg_pool2d(item, 3, stride=1, padding=1) for item in layers]
            rows = [torch.nn.functional.normalize(item.flatten(2).transpose(1, 2), dim=2) for item in pooled]
            joined = torch.cat(rows, dim=2) / float(len(LAYERS)) ** 0.5
            whole = torch.nn.functional.normalize(layers[-1].flatten(2).mean(dim=2), dim=1)
        tokens: np.ndarray = np.ascontiguousarray(joined.cpu().numpy(), dtype=np.float32)
        vectors: np.ndarray = np.ascontiguousarray(whole.cpu().numpy(), dtype=np.float32)
        return tokens, vectors

    def patch(self) -> int:
        """Give the side of a patch of the encoder in pixels.

        Returns:
            The patch size.
        """
        found = self.model.patch_embed.patch_size
        return int(found[0] if isinstance(found, tuple | list) else found)

    def fit(self, session: Any) -> dict[str, Any]:
        """Keep the features of the Normal images and score each of them against the others.

        Args:
            session: the protocol session.

        Returns:
            ``{normal_images, skipped, bank_rows, grid, foreground_mask, seconds, device}``.
        """
        started = time.perf_counter()
        self.load()
        read, tokens, vectors = self.read(session, FIT_PHASE)
        groups = [str(item.get("group") or item["id"]) for item in read]
        ids = [str(item["id"]) for item in read]
        side = self.size // self.patch()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        np.savez(
            self.out_dir / BANK_FILE,
            tokens=np.stack(tokens).astype(np.float16)
            if tokens
            else np.zeros((0, side * side, 0), np.float16),
            groups=np.asarray(groups),
            ids=np.asarray(ids),
            grid=np.asarray([side, side], dtype=np.int32),
            masked=np.asarray(False),
        )
        np.save(self.out_dir / "normal_vectors.npy", self.stack_vectors(vectors))
        score_group = partial(self.group_scores, tokens, groups)
        scores = _kept_fit.leave_one_group_out(
            session, self.out_dir, self.fit_stamp, ids, groups, score_group
        )
        np.save(self.out_dir / "normal_scores.npy", scores)
        names = ids if len(scores) else []
        (self.out_dir / "normal_ids.json").write_text(json.dumps(names), encoding="utf-8")
        return {
            "normal_images": len(read),
            "skipped": [item["id"] for item in self.images if item not in read],
            "bank_rows": int(sum(item.shape[0] for item in tokens)),
            "grid": [side, side],
            "foreground_mask": False,
            "seconds": round(time.perf_counter() - started, 3),
            "device": self.device,
        }

    def group_scores(self, tokens: list[np.ndarray], groups: list[str], members: list[int]) -> list[float]:
        """Score the Normal images of one group against the Normal images of the other groups.

        Args:
            tokens: the features of each Normal image.
            groups: the near-duplicate group of each.
            members: the indices of the images of the group.

        Returns:
            The image score of each member, in order.
        """
        return [_musc.image_score(item) for item in _musc.pool_scores(tokens, groups, self.share, members)]

    def predict(self, session: Any) -> dict[str, Any]:
        """Score the images of the spec against the pool: the bank and the other images of the spec.

        Args:
            session: the protocol session.

        Returns:
            ``{scored, skipped, total, pool, seconds, images_per_second, foreground_mask, device}``.
        """
        known = np.load(str(self.bank_path)) if self.bank_path else None
        bank = [] if known is None else [item.astype(np.float32) for item in known["tokens"]]
        bank_groups = [] if known is None else [str(item) for item in known["groups"]]
        self.load()
        maps_dir = self.out_dir / "anomaly"
        maps_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        read, tokens, vectors = self.read_kept(session)
        names = [f"new:{image['id']}" for image in read]
        pool, groups = bank + tokens, bank_groups + names
        scored = _musc.pool_scores(pool, groups, self.share)
        found = scored[len(bank) :]
        self.write_bank_scores(known, scored[: len(bank)])
        side = self.size // self.patch()
        scores = np.asarray([_musc.image_score(item) for item in found], dtype=np.float32)
        for image, heat in zip(read, found, strict=True):
            np.save(maps_dir / f"{image['id']}.npy", heat.reshape(side, side).astype(np.float16))
        np.save(self.out_dir / "image_scores.npy", scores)
        np.save(self.out_dir / "vectors.npy", self.stack_vectors(vectors))
        (self.out_dir / "ids.json").write_text(json.dumps([image["id"] for image in read]), encoding="utf-8")
        seconds = time.perf_counter() - started
        return {
            "scored": len(read),
            "skipped": [item["id"] for item in self.images if item not in read],
            "total": len(self.images),
            "pool": len(pool),
            "seconds": round(seconds, 3),
            "images_per_second": round(len(read) / seconds, 3) if seconds > 0 and read else 0.0,
            "foreground_mask": False,
            "device": self.device,
        }

    def read_kept(self, session: Any) -> tuple[list[dict[str, Any]], list[np.ndarray], list[np.ndarray]]:
        """Read the images of the spec batch by batch, keeping the features of each one as soon as it is read.

        The features an earlier attempt of the job read with the same version and settings are not read again
        (``_common.kept_outputs``); they count as done and kept. The pool is scored whole each time, because
        the score of an image depends on all the others.

        Args:
            session: the protocol session.

        Returns:
            As ``read``, in the order of the spec; the features are rounded to float16 as in the bank.
        """
        folder = self.out_dir / FEATURES_DIR
        kept = _common.kept_outputs(folder, [str(image["id"]) for image in self.images], self.stamp)
        left = [image for image in self.images if str(image["id"]) not in kept]
        done, total = len(kept), len(self.images)
        session.progress(PREDICT_PHASE, done, total, kept=len(kept))
        for start in range(0, len(left), self.batch_size):
            if session.cancelled():
                break
            batch = left[start : start + self.batch_size]
            for image, item, vector in zip(*self.read_batch(session, batch), strict=True):
                _common.save_npz(folder / f"{image['id']}.npz", tokens=item.astype(np.float16), vector=vector)
            done += len(batch)
            session.progress(PREDICT_PHASE, done, total, kept=len(kept))
        read: list[dict[str, Any]] = []
        tokens: list[np.ndarray] = []
        vectors: list[np.ndarray] = []
        for image in self.images:
            path = folder / f"{image['id']}.npz"
            if path.is_file():
                with np.load(path) as stored:
                    tokens.append(stored["tokens"].astype(np.float32))
                    vectors.append(stored["vector"])
                read.append(image)
        return read, tokens, vectors

    def write_bank_scores(self, known: Any, scores: list[np.ndarray]) -> None:
        """Score the Normal images of the bank in the pool of this prediction, for the threshold.

        The score of an image depends on the pool it is scored in (the more images, the nearer the closest
        ones), so the threshold must come from Normal images scored in the same pool as the images to
        suggest, not from the smaller pool of ``fit``. These files replace those of ``fit``.

        Args:
            known: the bank file (``ids``), or None without a bank.
            scores: the patch scores of the bank images, in the pool of this prediction.
        """
        if known is None or len(scores) < 2:
            return
        values = np.asarray([_musc.image_score(item) for item in scores], np.float32)
        np.save(self.out_dir / "normal_scores.npy", values)
        names = [str(item) for item in known["ids"]]
        (self.out_dir / "normal_ids.json").write_text(json.dumps(names), encoding="utf-8")

    def self_check(self, session: Any) -> dict[str, Any]:
        """Check the contract on random inputs: feature shape and norm, an outlier among copies scores higher.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, checks}``.
        """
        self.size = SELF_CHECK_SIZE
        self.load()
        generator = np.random.default_rng(0)
        base = generator.standard_normal((1, 3, self.size, self.size)).astype(np.float32)
        odd = generator.standard_normal((1, 3, self.size, self.size)).astype(np.float32)
        tokens, _ = self.encode(np.concatenate([base, base, base, base, odd]))
        session.progress("self_check", 1, 1)
        checks: list[str] = []
        side = self.size // self.patch()
        if tokens.shape[1] == side * side:
            checks.append("shape")
        if np.allclose(np.linalg.norm(tokens, axis=2), 1.0, atol=1e-3):
            checks.append("norm")
        found = _musc.pool_scores(list(tokens), [str(index) for index in range(5)], self.share)
        if _musc.image_score(found[4]) > _musc.image_score(found[0]):
            checks.append("outlier")
        return {"ok": len(checks) == 3, "checks": checks}
