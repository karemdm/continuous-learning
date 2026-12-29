"""The worker of the anomaly family ``ano-dinomaly``: ``fit``, ``predict``, ``self_check`` (torch + timm).

Dinomaly (Guo et al., CVPR 2025): a frozen DINOv2 encoder (with registers) and a decoder trained on the
Normal images to rebuild the encoder's tokens; where it cannot, the patch is abnormal (``_dinomaly.py``).
The worker builds on the EfficientAD worker (``efficientad.py``): the same files, protocol, reading of the
images and the same split of whole near-duplicate groups, a fifth of them (at least 5, at most half) left
out of the training.

Spec: ``component`` (timm ``model``, ``weights`` the verified safetensors file, ``mean``, ``std``),
``params`` (``steps``, ``resolution``, ``batch_size``), ``inputs.images`` (``[{id, path, group}]``),
``inputs.bank`` (``predict``), ``device``, ``threads``, ``seed``, ``out_dir``.
``spec["test"]["random_weights"]`` (tests only) builds the encoder with random weights.

- ``fit``: the decoder is trained for ``steps`` steps on the Normal images that were not left out. The
  maps of the left-out images give the scale (their 90th and 99.5th percentile put a map on 0 to 1) and
  their image scores are ``out/normal_scores.npy`` and ``out/normal_ids.json``. The decoder goes into
  ``out/bank.npz`` (float32 arrays, ``rec.<name>``) with the scale; ``out/normal_vectors.npy`` is the
  global embedding of every Normal image.
- ``predict``: ``out/anomaly/<image id>.npy`` (float16, the patch grid), ``out/image_scores.npy`` (the
  largest value of the map), ``out/vectors.npy``, ``out/ids.json``; each answer is kept as soon as it is made
  (``_kept_scores.py``), so a job that resumes does not score the images again.
"""

import json
import time
from functools import partial
from pathlib import Path
from typing import Any

import _checkpoint
import _dinomaly
import _embedding
import _kept_scores
import numpy as np
import timm
import torch
from _common import BANK_FILE
from efficientad import Family as TrainedFamily

DEFAULT_STEPS = 1500
DEFAULT_SIZE = 224
PATCH = 14
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
TRAIN_BATCH = 4
LOW_QUANTILE = 0.9
HIGH_QUANTILE = 0.995
MIN_SCALE = 1e-6
TRAIN_PHASE = "train"
PREFIX = "rec."
SELF_CHECK_SIZE = 56


class Family(TrainedFamily):  # type: ignore[misc]
    """The Dinomaly worker.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__(spec)
        params: dict[str, Any] = spec.get("params") or {}
        self.steps = max(1, int(params.get("steps", DEFAULT_STEPS)))
        self.size = int(params.get("resolution", DEFAULT_SIZE))
        self.encoder: Any = None

    def load(self) -> None:
        """Build the frozen encoder on the device.

        Raises:
            FileNotFoundError: if the weights file is missing.
        """
        if self.device == "cpu" and self.threads > 0:
            torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        options: dict[str, Any] = {"num_classes": 0, "img_size": self.size, "pretrained": False}
        if not self.random_weights:
            if not self.weights or not Path(str(self.weights)).is_file():
                raise FileNotFoundError(f"weights file not found: {self.weights}")
            options["pretrained"] = True
            options["pretrained_cfg_overlay"] = {"file": str(self.weights)}
        self.encoder = timm.create_model(self.model_name, **options).eval().to(self.device)
        for parameter in self.encoder.parameters():
            parameter.requires_grad_(False)

    def prepare(self, path: str) -> np.ndarray:
        """Decode and preprocess one image to the size of the encoder.

        Args:
            path: the file.

        Returns:
            float32 ``(3, size, size)``.
        """
        array: np.ndarray = _embedding.prepare(path, self.size, self.mean, self.std, "bicubic")
        return array

    def side(self) -> int:
        """Give the patches on a side of the grid.

        Returns:
            ``size`` over the patch size of the encoder.
        """
        return self.size // PATCH

    def tokens(self, batch: np.ndarray) -> list[Any]:
        """Give the patch tokens of the layers the decoder rebuilds.

        Args:
            batch: float32 ``(B, 3, size, size)``.

        Returns:
            One tensor ``(B, N, dim)`` per layer, on the device.
        """
        with torch.inference_mode():
            found = self.encoder.forward_intermediates(
                torch.from_numpy(batch).to(self.device),
                indices=list(_dinomaly.LAYERS),
                norm=False,
                output_fmt="NLC",
                intermediates_only=True,
            )
        return [item.clone() for item in found]

    def make(self) -> Any:
        """Build an untrained decoder for the encoder.

        Returns:
            The ``Reconstructor`` on the device.
        """
        return _dinomaly.Reconstructor(int(self.encoder.embed_dim)).to(self.device)

    def learn(self, session: Any, arrays: list[np.ndarray]) -> Any:
        """Train the decoder.

        Args:
            session: the protocol session.
            arrays: the Normal images to train on.

        Returns:
            The decoder in evaluation mode.
        """
        decoder = self.make().train()
        optimiser = torch.optim.AdamW(decoder.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimiser, self.steps, eta_min=LEARNING_RATE / 10
        )
        generator = np.random.default_rng(self.seed)
        parts = {"decoder": decoder, "optimiser": optimiser, "schedule": schedule}
        resumable = _checkpoint.Resumable(
            self.out_dir, parts, device=self.device, inputs=self.inputs, unit="step"
        )
        kept = _checkpoint.restore_steps(resumable, session, generator)
        session.progress(TRAIN_PHASE, kept, self.steps, "steps", kept=kept)
        for step in range(kept, self.steps):
            if session.cancelled():
                _checkpoint.save_steps(resumable, step, self.steps, generator, stopped=True)
                break
            picks = generator.integers(len(arrays), size=min(TRAIN_BATCH, len(arrays)))
            encoded = self.tokens(np.stack([arrays[int(index)] for index in picks]))
            value = _dinomaly.loss(encoded, decoder(encoded))
            optimiser.zero_grad()
            value.backward()
            optimiser.step()
            schedule.step()
            session.progress(TRAIN_PHASE, step + 1, self.steps, "steps", kept=kept)
            _checkpoint.save_steps(resumable, step + 1, self.steps, generator)
        if not session.cancelled():
            resumable.clear()  # trained: a later attempt starts again
        return decoder.eval()

    def measure(self, arrays: list[np.ndarray], decoder: Any) -> tuple[np.ndarray, np.ndarray]:
        """Give the anomaly maps and the global embeddings of images.

        Args:
            arrays: the images.
            decoder: the trained decoder.

        Returns:
            float32 ``(n, side, side)`` maps and float32 ``(n, dim)`` L2-normalised embeddings.
        """
        found: list[np.ndarray] = []
        vectors: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(arrays), self.batch_size):
                encoded = self.tokens(np.stack(arrays[start : start + self.batch_size]))
                found.append(_dinomaly.maps(encoded, decoder(encoded), self.side()).cpu().numpy())
                whole = torch.nn.functional.normalize(encoded[-1].mean(dim=1), dim=1)
                vectors.append(whole.cpu().numpy())
        width = int(self.encoder.embed_dim)
        side = self.side()
        return (
            np.concatenate(found).astype(np.float32) if found else np.zeros((0, side, side), np.float32),
            np.concatenate(vectors).astype(np.float32) if vectors else np.zeros((0, width), np.float32),
        )

    @staticmethod
    def scaled(heat: np.ndarray, scale: np.ndarray) -> np.ndarray:
        """Put maps on the scale of a version.

        Args:
            heat: the maps.
            scale: ``(start, end)``.

        Returns:
            float32 maps: 0 at the start and 1 at the end.
        """
        result: np.ndarray = ((heat - scale[0]) / max(float(scale[1] - scale[0]), MIN_SCALE)).astype(
            np.float32
        )
        return result

    def fit(self, session: Any) -> dict[str, Any]:
        """Train on the Normal images and score the ones left out.

        Args:
            session: the protocol session.

        Returns:
            ``{normal_images, skipped, trained_on, left_out, steps, grid, foreground_mask, seconds, device}``.

        Raises:
            ValueError: when no Normal image could be read.
        """
        started = time.perf_counter()
        self.load()
        read, arrays = self.read(session)
        if not read:
            raise ValueError("no Normal image could be read")
        train, left = self.split([str(item.get("group") or item["id"]) for item in read])
        decoder = self.learn(session, [arrays[index] for index in train])
        checked = left or train
        heat, _ = self.measure([arrays[index] for index in checked], decoder)
        scale = np.asarray(
            [np.quantile(heat, LOW_QUANTILE), np.quantile(heat, HIGH_QUANTILE)], dtype=np.float32
        )
        scores = self.scaled(heat, scale).reshape(len(checked), -1).max(axis=1)
        _, vectors = self.measure(arrays, decoder)
        self.store(read, decoder, scale, vectors, scores if left else np.zeros(0, np.float32), left)
        return {
            "normal_images": len(read),
            "skipped": [item["id"] for item in self.images if item not in read],
            "trained_on": len(train),
            "left_out": len(left),
            "steps": self.steps,
            "grid": [self.side()] * 2,
            "foreground_mask": False,
            "seconds": round(time.perf_counter() - started, 3),
            "device": self.device,
        }

    def store(
        self,
        read: list[dict[str, Any]],
        decoder: Any,
        scale: np.ndarray,
        vectors: np.ndarray,
        scores: np.ndarray,
        left: list[int],
    ) -> None:
        """Write the files of a ``fit``.

        Args:
            read: the images read.
            decoder: the trained decoder.
            scale: ``(start, end)`` of the maps.
            vectors: the global embedding of each image read.
            scores: the scores of the left-out images (empty when none was left out).
            left: the indices of the left-out images.
        """
        self.out_dir.mkdir(parents=True, exist_ok=True)
        state = {PREFIX + key: value.cpu().numpy() for key, value in decoder.state_dict().items()}
        np.savez(
            self.out_dir / BANK_FILE,
            **state,
            scale=scale,
            ids=np.asarray([str(item["id"]) for item in read]),
            grid=np.asarray([self.side()] * 2, dtype=np.int32),
            masked=np.asarray(False),
        )
        np.save(self.out_dir / "normal_vectors.npy", vectors.astype(np.float16))
        np.save(self.out_dir / "normal_scores.npy", scores.astype(np.float32))
        names = [str(read[index]["id"]) for index in left]
        (self.out_dir / "normal_ids.json").write_text(json.dumps(names), encoding="utf-8")

    def predict(self, session: Any) -> dict[str, Any]:
        """Score the images of the spec with the decoder of a ``fit``.

        Args:
            session: the protocol session.

        Returns:
            ``{scored, skipped, total, seconds, images_per_second, foreground_mask, device}``.
        """
        stored = np.load(str(self.bank_path))
        self.load()
        decoder = self.make()
        decoder.load_state_dict(
            {
                key[len(PREFIX) :]: torch.from_numpy(stored[key])
                for key in stored.files
                if key.startswith(PREFIX)
            }
        )
        decoder.eval()
        answer = partial(self.answer_decoded, session, decoder, stored["scale"])
        width = int(self.encoder.embed_dim)
        found = _kept_scores.score_kept(
            session, self.out_dir, self.images, self.stamp, self.batch_size, width, answer
        )
        return {**found, "foreground_mask": False, "device": self.device}

    def answer_decoded(
        self, session: Any, decoder: Any, scale: np.ndarray, images: list[dict[str, Any]]
    ) -> list[_kept_scores.Answer]:
        """Read a batch of images and score each one: its map, the largest value of the map and its embedding.

        Args:
            session: the protocol session.
            decoder: the trained decoder.
            scale: the scale of the version (``scaled``).
            images: ``[{id, path}]``.

        Returns:
            ``(id, map, score, embedding)`` of each image read.
        """
        read, arrays = self.read_batch(session, images)
        heat, vectors = self.measure(arrays, decoder)
        heat = self.scaled(heat, scale)
        return [
            (str(image["id"]), item, float(item.max()), vector)
            for image, item, vector in zip(read, heat, vectors, strict=True)
        ]

    def self_check(self, session: Any) -> dict[str, Any]:
        """Check the contract on random inputs: layers, shapes and a map in the patch grid.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, checks}``.
        """
        self.random_weights = True
        self.size = SELF_CHECK_SIZE
        self.load()
        array = np.random.default_rng(0).standard_normal((1, 3, self.size, self.size)).astype(np.float32)
        encoded = self.tokens(array)
        decoder = self.make().eval()
        session.progress("self_check", 1, 1)
        checks: list[str] = []
        if len(encoded) == len(_dinomaly.LAYERS) and encoded[0].shape[1] == self.side() ** 2:
            checks.append("layers")
        with torch.inference_mode():
            decoded = decoder(encoded)
            heat = _dinomaly.maps(encoded, decoded, self.side())
        if len(decoded) == len(encoded) and tuple(heat.shape) == (1, self.side(), self.side()):
            checks.append("map")
        if bool(torch.isfinite(heat).all()):
            checks.append("finite")
        return {"ok": len(checks) == 3, "checks": checks}
