"""The worker of the anomaly family ``ano-efficientad``: ``fit``, ``predict``, ``self_check`` (torch).

EfficientAD (Batzner et al., WACV 2024): a student network learns to reproduce a frozen, pretrained teacher on
the Normal images (and an autoencoder learns to reproduce the teacher through a bottleneck); a patch where the
student disagrees with the teacher, or with the autoencoder, is abnormal (``_efficientad.py``).

Spec (written by the server): ``component`` (``model`` ``small`` or ``medium``; ``weights``, the zip of the
authors' pretrained teachers; ``extras.imagenette``, the Imagenette archive the student is penalised on;
``mean``, ``std``), ``params`` (``steps``, ``batch_size``), ``inputs.images`` (``[{id, path, group}]``),
``inputs.bank`` (``predict``: the ``bank.npz`` of a ``fit``), ``device``, ``threads``, ``seed``, ``out_dir``.
``spec["test"]["random_weights"]`` (tests only) builds the teacher with random weights and the penalty images
from noise.

- ``fit``: the student and the autoencoder are trained for ``steps`` steps, one Normal image and one penalty
  image per step. Whole near-duplicate groups are left out of the training (a fifth, at least 5 and at most
  half of them, when there are two groups or more): they give the quantiles that put the two maps on one
  scale, and their image scores are ``out/normal_scores.npy`` and ``out/normal_ids.json``, which the server
  chooses the threshold from. The state of the networks and the scale go into ``out/bank.npz`` (float32
  arrays); the teacher is not stored. ``out/normal_vectors.npy`` is the global embedding (the L2-normalised
  mean of the teacher's output) of every Normal image, in the order of the ``ids`` of the bank.
- ``predict``: every image gets its map ``out/anomaly/<image id>.npy`` (float16, 64 x 64), its image score
  (the largest value of the map) in ``out/image_scores.npy``, and its embedding in ``out/vectors.npy``; the
  ids are in ``out/ids.json``.
"""

import io
import json
import tarfile
import time
import zipfile
from functools import partial
from pathlib import Path
from typing import Any

import _checkpoint
import _common
import _efficientad
import _embedding
import _kept_scores
import numpy as np
import torch
from _common import BANK_FILE, FIT_PHASE, NORMAL_VECTORS_FILE
from PIL import Image

DEFAULT_STEPS = 1000
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-5
DECAY_AT = 0.95  # the share of the steps after which the learning rate drops tenfold
VALIDATION_SHARE = 0.2
MIN_LEFT_OUT = 5  # images left out when there are enough: the server needs 5 scores to choose a threshold
LOW_QUANTILE = 0.9  # of the maps of the left-out images: where the scale starts
HIGH_QUANTILE = 0.995  # and where it ends
PENALTY_IMAGES = 400
PENALTY_FOLDER = "/train/"
TRAIN_PHASE = "train"
STUDENT_PREFIX = "student."
AE_PREFIX = "ae."
MIN_SCALE = 1e-6


class Family:
    """The EfficientAD worker.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        component: dict[str, Any] = spec.get("component") or {}
        params: dict[str, Any] = spec.get("params") or {}
        self.model_name = str(component.get("model") or "small")
        self.weights = component.get("weights")
        self.penalty_path = (component.get("extras") or {}).get("imagenette")
        self.mean = [float(value) for value in component.get("mean", [0.485, 0.456, 0.406])]
        self.std = [float(value) for value in component.get("std", [0.229, 0.224, 0.225])]
        self.steps = max(1, int(params.get("steps", DEFAULT_STEPS)))
        self.batch_size = max(1, int(params.get("batch_size", 4)))
        self.device = str(spec.get("device") or "cpu")
        self.threads = int(spec.get("threads") or 0)
        self.seed = int(spec.get("seed") or 0)
        self.random_weights = bool((spec.get("test") or {}).get("random_weights"))
        self.out_dir = Path(str(spec.get("out_dir") or "out"))
        inputs: dict[str, Any] = spec.get("inputs") or {}
        self.inputs = inputs  # what a checkpoint of the training names (``_checkpoint.fingerprint``)
        self.images: list[dict[str, Any]] = list(inputs.get("images") or [])
        self.bank_path = inputs.get("bank")
        self.stamp = _kept_scores.predict_stamp(spec)
        self.teacher: Any = None

    def load(self) -> None:
        """Build the teacher on the device with the pretrained weights and freeze it.

        Raises:
            FileNotFoundError: if the weights file is missing.
            ValueError: if the zip holds no teacher of the model.
        """
        if self.device == "cpu" and self.threads > 0:
            torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        teacher = _efficientad.pdn(self.model_name)
        if not self.random_weights:
            if not self.weights or not Path(str(self.weights)).is_file():
                raise FileNotFoundError(f"weights file not found: {self.weights}")
            teacher.load_state_dict(self.read_teacher())
        self.teacher = teacher.eval().to(self.device)
        for parameter in self.teacher.parameters():
            parameter.requires_grad_(False)

    def read_teacher(self) -> dict[str, Any]:
        """Read the state of the teacher of the model from the zip of the authors, without running any code.

        Returns:
            The state dictionary.

        Raises:
            ValueError: if the zip holds no file for the model.
        """
        with zipfile.ZipFile(str(self.weights)) as archive:
            names = [name for name in archive.namelist() if name.endswith(f"teacher_{self.model_name}.pth")]
            if not names:
                raise ValueError(f"no teacher_{self.model_name}.pth in {self.weights}")
            data = archive.read(names[0])
        state: dict[str, Any] = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        return state

    def prepare(self, path: str) -> np.ndarray:
        """Decode and preprocess one image to the input of the networks.

        Args:
            path: the file.

        Returns:
            float32 ``(3, 256, 256)``.
        """
        array: np.ndarray = _embedding.prepare(path, _efficientad.SIZE, self.mean, self.std, "bilinear")
        return array

    def read(self, session: Any, phase: str = FIT_PHASE) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
        """Decode the images of the spec; an unreadable image is skipped.

        Args:
            session: the protocol session.
            phase: what the progress calls it (``bank`` when learning).

        Returns:
            ``(images read, their float32 arrays)``.
        """
        read: list[dict[str, Any]] = []
        arrays: list[np.ndarray] = []
        total = len(self.images)
        session.progress(phase, 0, total, "images")
        for index, image in enumerate(self.images):
            if session.cancelled():
                break
            found = self.read_batch(session, [image])
            read.extend(found[0])
            arrays.extend(found[1])
            session.progress(phase, index + 1, total, "images")
        return read, arrays

    def read_batch(
        self, session: Any, images: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
        """Decode a batch of images; an unreadable image is skipped with a ``bad_image`` warning.

        Args:
            session: the protocol session.
            images: ``[{id, path}]``.

        Returns:
            ``(images read, their float32 arrays)``.
        """
        read: list[dict[str, Any]] = []
        arrays: list[np.ndarray] = []
        for image in images:
            try:
                arrays.append(self.prepare(image["path"]))
                read.append(image)
            except _embedding.UNREADABLE as error:
                _common.warn_unreadable(session, image["id"], error)
        return read, arrays

    def penalty_images(self) -> list[np.ndarray]:
        """Read the images the student is penalised on: a sample of the Imagenette archive.

        Returns:
            float32 ``(3, 256, 256)`` arrays; noise when the weights are random (tests).

        Raises:
            FileNotFoundError: if the archive is missing.
        """
        if self.random_weights:
            generator = np.random.default_rng(self.seed)
            return [
                generator.standard_normal((3, _efficientad.SIZE, _efficientad.SIZE)).astype(np.float32)
                for _ in range(4)
            ]
        if not self.penalty_path or not Path(str(self.penalty_path)).is_file():
            raise FileNotFoundError(f"penalty images not found: {self.penalty_path}")
        found: list[np.ndarray] = []
        seen = 0
        with tarfile.open(str(self.penalty_path), "r:gz") as archive:
            for member in archive:
                if (
                    not member.isfile()
                    or PENALTY_FOLDER not in member.name
                    or not member.name.endswith(".JPEG")
                ):
                    continue
                seen += 1
                if seen % 20 or len(found) >= PENALTY_IMAGES:
                    continue
                handle = archive.extractfile(member)
                if handle is None:
                    continue
                with Image.open(io.BytesIO(handle.read())) as opened:
                    image = opened.convert("RGB").resize((_efficientad.SIZE,) * 2, Image.Resampling.BILINEAR)
                scaled = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
                found.append(
                    (
                        (scaled - np.asarray(self.mean, np.float32)[:, None, None])
                        / np.asarray(self.std, np.float32)[:, None, None]
                    ).astype(np.float32)
                )
        return found

    def split(self, groups: list[str]) -> tuple[list[int], list[int]]:
        """Choose the images to train on and the whole groups to leave out.

        Args:
            groups: the near-duplicate group of each image.

        Returns:
            ``(train indices, left-out indices)``: a fifth of the images, at least ``MIN_LEFT_OUT`` and at
            most half of them; nothing is left out below two groups.
        """
        names = list(dict.fromkeys(groups))
        if len(names) < 2:
            return list(range(len(groups))), []
        order = np.random.default_rng(self.seed).permutation(len(names))
        wanted = min(max(MIN_LEFT_OUT, round(VALIDATION_SHARE * len(groups))), len(groups) // 2)
        wanted = max(1, wanted)
        out: set[str] = set()
        count = 0
        for position in order[:-1]:  # at least one group stays to train on
            if count >= wanted:
                break
            out.add(names[int(position)])
            count += groups.count(names[int(position)])
        left = [index for index, name in enumerate(groups) if name in out]
        return [index for index in range(len(groups)) if index not in set(left)], left

    def teacher_output(self, batch: np.ndarray, mean: Any, std: Any) -> Any:
        """Run the teacher and normalise its channels.

        Args:
            batch: float32 ``(B, 3, 256, 256)``.
            mean: the channel means of the teacher on the Normal images.
            std: their standard deviations.

        Returns:
            The normalised output tensor ``(B, 384, 64, 64)``.
        """
        with torch.inference_mode():
            return (self.teacher(torch.from_numpy(batch).to(self.device)) - mean) / std

    def channel_stats(self, arrays: list[np.ndarray]) -> tuple[Any, Any]:
        """Measure the mean and the standard deviation of each channel of the teacher on the Normal images.

        Args:
            arrays: the Normal images.

        Returns:
            Two tensors ``(1, 384, 1, 1)``.
        """
        total = torch.zeros(_efficientad.OUT_CHANNELS, device=self.device)
        squares = torch.zeros(_efficientad.OUT_CHANNELS, device=self.device)
        count = 0
        with torch.inference_mode():
            for start in range(0, len(arrays), self.batch_size):
                output = self.teacher(
                    torch.from_numpy(np.stack(arrays[start : start + self.batch_size])).to(self.device)
                )
                total += output.sum(dim=(0, 2, 3))
                squares += (output**2).sum(dim=(0, 2, 3))
                count += int(output.shape[0] * output.shape[2] * output.shape[3])
        mean = total / count
        std = (squares / count - mean**2).clamp_min(MIN_SCALE).sqrt()
        return mean.view(1, -1, 1, 1), std.view(1, -1, 1, 1)

    def train(
        self, session: Any, arrays: list[np.ndarray], penalty: list[np.ndarray], mean: Any, std: Any
    ) -> tuple[Any, Any]:
        """Train the student and the autoencoder.

        Args:
            session: the protocol session.
            arrays: the Normal images to train on.
            penalty: the penalty images.
            mean: the teacher's channel means.
            std: their standard deviations.

        Returns:
            ``(student, autoencoder)``, in evaluation mode on the device.
        """
        student = _efficientad.pdn(self.model_name, 2 * _efficientad.OUT_CHANNELS).to(self.device).train()
        autoencoder = _efficientad.autoencoder().to(self.device).train()
        optimiser = torch.optim.Adam(
            [*student.parameters(), *autoencoder.parameters()], lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimiser, step_size=max(1, int(DECAY_AT * self.steps)), gamma=0.1
        )
        generator = np.random.default_rng(self.seed)
        parts = {
            "student": student,
            "autoencoder": autoencoder,
            "optimiser": optimiser,
            "schedule": scheduler,
        }
        resumable = _checkpoint.Resumable(
            self.out_dir, parts, device=self.device, inputs=self.inputs, unit="step"
        )
        kept = _checkpoint.restore_steps(resumable, session, generator)
        session.progress(TRAIN_PHASE, kept, self.steps, "steps", kept=kept)
        channels = _efficientad.OUT_CHANNELS
        for step in range(kept, self.steps):
            if session.cancelled():
                _checkpoint.save_steps(resumable, step, self.steps, generator, stopped=True)
                break
            image = np.stack([arrays[int(generator.integers(len(arrays)))]])
            other = torch.from_numpy(np.stack([penalty[int(generator.integers(len(penalty)))]])).to(
                self.device
            )
            target = self.teacher_output(image, mean, std)
            picture = torch.from_numpy(image).to(self.device)
            output = student(picture)
            rebuilt = autoencoder(picture)
            loss = (
                _efficientad.hard_loss(target, output[:, :channels])
                + (student(other)[:, :channels] ** 2).mean()
                + ((target - rebuilt) ** 2).mean()
                + ((rebuilt - output[:, channels:]) ** 2).mean()
            )
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            scheduler.step()
            session.progress(TRAIN_PHASE, step + 1, self.steps, "steps", kept=kept)
            _checkpoint.save_steps(resumable, step + 1, self.steps, generator)
        if not session.cancelled():
            resumable.clear()  # trained: a later attempt starts again
        return student.eval(), autoencoder.eval()

    def raw_maps(
        self, arrays: list[np.ndarray], networks: tuple[Any, Any], stats: tuple[Any, Any]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Give the two disagreement maps and the embedding of images.

        Args:
            arrays: the images.
            networks: ``(student, autoencoder)``.
            stats: the teacher's channel ``(mean, std)``.

        Returns:
            float32 ``(n, 64, 64)`` student maps, float32 ``(n, 64, 64)`` autoencoder maps and float32
            ``(n, 384)`` L2-normalised embeddings.
        """
        local: list[np.ndarray] = []
        logical: list[np.ndarray] = []
        vectors: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(arrays), self.batch_size):
                chunk = np.stack(arrays[start : start + self.batch_size])
                target = self.teacher_output(chunk, *stats)
                picture = torch.from_numpy(chunk).to(self.device)
                first, second = _efficientad.maps(target, networks[0](picture), networks[1](picture))
                local.append(first.cpu().numpy())
                logical.append(second.cpu().numpy())
                vectors.append(torch.nn.functional.normalize(target.mean(dim=(2, 3)), dim=1).cpu().numpy())
        grid = (0, _efficientad.SIZE // 4, _efficientad.SIZE // 4)
        empty = np.zeros(grid, dtype=np.float32)
        return (
            np.concatenate(local).astype(np.float32) if local else empty,
            np.concatenate(logical).astype(np.float32) if logical else empty,
            np.concatenate(vectors).astype(np.float32)
            if vectors
            else np.zeros((0, _efficientad.OUT_CHANNELS), np.float32),
        )

    @staticmethod
    def combine(local: np.ndarray, logical: np.ndarray, scale: np.ndarray) -> np.ndarray:
        """Put the two maps on one scale and average them.

        Args:
            local: the student maps.
            logical: the autoencoder maps.
            scale: ``(start student, end student, start autoencoder, end autoencoder)``.

        Returns:
            float32 maps of the same shape.
        """
        first = (local - scale[0]) / max(float(scale[1] - scale[0]), MIN_SCALE)
        second = (logical - scale[2]) / max(float(scale[3] - scale[2]), MIN_SCALE)
        combined: np.ndarray = (0.5 * (first + second)).astype(np.float32)
        return combined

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
        groups = [str(item.get("group") or item["id"]) for item in read]
        train, left = self.split(groups)
        stats = self.channel_stats([arrays[index] for index in train])
        networks = self.train(session, [arrays[index] for index in train], self.penalty_images(), *stats)
        checked = left or train
        local, logical, _ = self.raw_maps([arrays[index] for index in checked], networks, stats)
        scale = np.asarray(
            [
                np.quantile(local, LOW_QUANTILE),
                np.quantile(local, HIGH_QUANTILE),
                np.quantile(logical, LOW_QUANTILE),
                np.quantile(logical, HIGH_QUANTILE),
            ],
            dtype=np.float32,
        )
        scores = self.combine(local, logical, scale).reshape(len(checked), -1).max(axis=1)
        _, _, vectors = self.raw_maps(arrays, networks, stats)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        state = {
            **{STUDENT_PREFIX + key: value.cpu().numpy() for key, value in networks[0].state_dict().items()},
            **{AE_PREFIX + key: value.cpu().numpy() for key, value in networks[1].state_dict().items()},
        }
        np.savez(
            self.out_dir / BANK_FILE,
            **state,
            mean=stats[0].cpu().numpy(),
            std=stats[1].cpu().numpy(),
            scale=scale,
            ids=np.asarray([str(item["id"]) for item in read]),
            grid=np.asarray([_efficientad.SIZE // 4] * 2, dtype=np.int32),
            masked=np.asarray(False),
        )
        np.save(self.out_dir / NORMAL_VECTORS_FILE, vectors.astype(np.float16))
        np.save(
            self.out_dir / "normal_scores.npy", scores.astype(np.float32) if left else np.zeros(0, np.float32)
        )
        loo_ids = [str(read[index]["id"]) for index in left]
        (self.out_dir / "normal_ids.json").write_text(json.dumps(loo_ids), encoding="utf-8")
        return {
            "normal_images": len(read),
            "skipped": [item["id"] for item in self.images if item not in read],
            "trained_on": len(train),
            "left_out": len(left),
            "steps": self.steps,
            "grid": [_efficientad.SIZE // 4] * 2,
            "foreground_mask": False,
            "seconds": round(time.perf_counter() - started, 3),
            "device": self.device,
        }

    def predict(self, session: Any) -> dict[str, Any]:
        """Score the images of the spec with the networks of a ``fit``.

        Args:
            session: the protocol session.

        Returns:
            ``{scored, skipped, total, seconds, images_per_second, foreground_mask, device}``.
        """
        load = np.load(str(self.bank_path))
        self.load()
        student = _efficientad.pdn(self.model_name, 2 * _efficientad.OUT_CHANNELS)
        autoencoder = _efficientad.autoencoder()
        student.load_state_dict(
            {
                key[len(STUDENT_PREFIX) :]: torch.from_numpy(load[key])
                for key in load.files
                if key.startswith(STUDENT_PREFIX)
            }
        )
        autoencoder.load_state_dict(
            {
                key[len(AE_PREFIX) :]: torch.from_numpy(load[key])
                for key in load.files
                if key.startswith(AE_PREFIX)
            }
        )
        networks = (student.eval().to(self.device), autoencoder.eval().to(self.device))
        stats = (
            torch.from_numpy(load["mean"]).to(self.device),
            torch.from_numpy(load["std"]).to(self.device),
        )
        answer = partial(self.answer_batch, session, networks, stats, load["scale"])
        found = _kept_scores.score_kept(
            session, self.out_dir, self.images, self.stamp, self.batch_size, _efficientad.OUT_CHANNELS, answer
        )
        return {**found, "foreground_mask": False, "device": self.device}

    def answer_batch(
        self,
        session: Any,
        networks: tuple[Any, Any],
        stats: tuple[Any, Any],
        scale: np.ndarray,
        images: list[dict[str, Any]],
    ) -> list[_kept_scores.Answer]:
        """Read a batch of images and score each one: its map, the largest value of the map and its embedding.

        Args:
            session: the protocol session.
            networks: ``(student, autoencoder)``.
            stats: the teacher's channel ``(mean, std)``.
            scale: the scale of the two maps (``combine``).
            images: ``[{id, path}]``.

        Returns:
            ``(id, map, score, embedding)`` of each image read.
        """
        read, arrays = self.read_batch(session, images)
        local, logical, vectors = self.raw_maps(arrays, networks, stats)
        heat = self.combine(local, logical, scale)
        return [
            (str(image["id"]), item, float(item.max()), vector)
            for image, item, vector in zip(read, heat, vectors, strict=True)
        ]

    def self_check(self, session: Any) -> dict[str, Any]:
        """Check the contract on random inputs: the three networks give 64 x 64 maps of the right channels.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, checks}``.
        """
        self.random_weights = True
        self.load()
        generator = np.random.default_rng(0)
        batch = generator.standard_normal((1, 3, _efficientad.SIZE, _efficientad.SIZE)).astype(np.float32)
        picture = torch.from_numpy(batch).to(self.device)
        grid = _efficientad.SIZE // 4
        checks: list[str] = []
        with torch.inference_mode():
            if tuple(self.teacher(picture).shape) == (1, _efficientad.OUT_CHANNELS, grid, grid):
                checks.append("teacher")
            student = _efficientad.pdn(self.model_name, 2 * _efficientad.OUT_CHANNELS).eval().to(self.device)
            if tuple(student(picture).shape) == (1, 2 * _efficientad.OUT_CHANNELS, grid, grid):
                checks.append("student")
            if tuple(_efficientad.autoencoder().eval().to(self.device)(picture).shape) == (
                1,
                _efficientad.OUT_CHANNELS,
                grid,
                grid,
            ):
                checks.append("autoencoder")
        session.progress("self_check", 1, 1)
        return {"ok": len(checks) == 3, "checks": checks}
