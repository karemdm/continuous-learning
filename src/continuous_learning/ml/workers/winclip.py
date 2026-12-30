"""The worker of the anomaly family ``ano-winclip``: ``fit``, ``predict``, ``self_check`` (torch + open_clip).

WinCLIP (Jeong et al., CVPR 2023): a CLIP model compares windows of the image with sentences that describe
the normal and the abnormal object (zero-shot, nothing to learn from the project), and, when Normal images
are given, with the windows of up to ``shots`` of them (few-shot). The prompts and the window scoring are in
``_winclip.py``; the model is the OpenCLIP ViT-B/16 of the component, whose ``open_clip_model.safetensors``
the server verified and passes in ``component.weights``.

Spec (written by the server): ``component`` (``model`` the OpenCLIP name, ``weights``, ``mean``, ``std``),
``params`` (``object_name``, ``shots``, ``scales``), ``inputs.images`` (``[{id, path, group}]``; none is
fine), ``inputs.bank`` (``predict``: the ``bank.npz`` of a ``fit``), ``device``, ``threads``, ``seed``,
``out_dir``. ``spec["test"]["random_weights"]`` (tests only) builds the model with random weights.

Each window is embedded alone: the patch tokens of the window go through the transformer with the class token,
as in the paper; the whole image goes through once more, for its own embedding and the tokens of its patches
in context (scale 1). The zero-shot map is the mean of the abnormal probability of the whole image (spread
over the grid) and, for each scale of windows (2 x 2 and 3 x 3 patches), of the harmonic mean per patch of the
abnormal probability of the windows that contain it. With a bank, the few-shot map is the mean over the scales
(1, 2 and 3) of the distance to the nearest bank row of the same scale (half of one minus the cosine
similarity); the map is the mean of the two maps. The image score is the abnormal probability of the whole
image, averaged with the largest value of the few-shot map when there is a bank, as in the paper (the largest
window alone ranks the images near chance).

- ``fit``: the bank (``out/bank.npz``: the patch and window embeddings of the ``shots`` Normal images chosen,
  float32, and the image each row comes from) and the score of every Normal image (``out/normal_scores.npy``,
  ``out/normal_ids.json``): a Normal image in the bank is scored against the rows of the other groups, so
  the scores are out of sample (one in a single group is scored zero-shot). With no Normal image the bank is
  empty and nothing is scored.
- ``predict``: ``out/anomaly/<image id>.npy`` (float16, the patch grid), ``out/image_scores.npy``,
  ``out/vectors.npy`` (the L2-normalised image embedding), ``out/ids.json``; each answer is kept as soon as it
  is made (``_kept_scores.py``), so a job that resumes does not score the images again.
"""

import json
import time
from functools import partial
from pathlib import Path
from typing import Any

import _common
import _embedding
import _kept_scores
import _winclip
import numpy as np
import open_clip
import torch
from _common import BANK_FILE, FIT_PHASE, NORMAL_VECTORS_FILE
from safetensors.torch import load_file

SIZE = 224
GRID = 14  # patches a side for ViT-B/16 at 224
DEFAULT_SHOTS = 4
DEFAULT_OBJECT = "object"
DEFAULT_SCALES = (2, 3)
PATCHES = 1  # the scale of the bank that holds the patch tokens of the whole image
CHUNK = 128  # windows embedded at once
WIDTH = 512  # the width of the image embedding of ViT-B/16


class Family:
    """The WinCLIP worker.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        component: dict[str, Any] = spec.get("component") or {}
        params: dict[str, Any] = spec.get("params") or {}
        self.model_name = str(component.get("model") or "ViT-B-16")
        self.weights = component.get("weights")
        self.mean = [float(value) for value in component.get("mean", [0.48145466, 0.4578275, 0.40821073])]
        self.std = [float(value) for value in component.get("std", [0.26862954, 0.26130258, 0.27577711])]
        self.object_name = str(params.get("object_name") or DEFAULT_OBJECT)
        self.shots = max(0, int(params.get("shots", DEFAULT_SHOTS)))
        self.scales = tuple(int(value) for value in params.get("scales") or DEFAULT_SCALES if int(value) > 1)
        self.device = str(spec.get("device") or "cpu")
        self.threads = int(spec.get("threads") or 0)
        self.seed = int(spec.get("seed") or 0)
        self.random_weights = bool((spec.get("test") or {}).get("random_weights"))
        self.out_dir = Path(str(spec.get("out_dir") or "out"))
        inputs: dict[str, Any] = spec.get("inputs") or {}
        self.images: list[dict[str, Any]] = list(inputs.get("images") or [])
        self.bank_path = inputs.get("bank")
        self.stamp = _kept_scores.predict_stamp(spec)
        self.model: Any = None
        self.text: Any = None

    def load(self) -> None:
        """Build the model on the device and embed the prompts of the two states.

        Raises:
            FileNotFoundError: if the weights file is missing.
        """
        if self.device == "cpu" and self.threads > 0:
            torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        model = open_clip.create_model(self.model_name, pretrained=None)
        if not self.random_weights:
            if not self.weights or not Path(str(self.weights)).is_file():
                raise FileNotFoundError(f"weights file not found: {self.weights}")
            model.load_state_dict(load_file(str(self.weights)))
        self.model = model.eval().to(self.device)
        tokenizer = open_clip.get_tokenizer(self.model_name)
        normal, abnormal = _winclip.prompts(self.object_name)
        with torch.inference_mode():
            states = [
                torch.nn.functional.normalize(
                    torch.nn.functional.normalize(
                        self.model.encode_text(tokenizer(texts).to(self.device)), dim=-1
                    ).mean(dim=0, keepdim=True),
                    dim=-1,
                )
                for texts in (normal, abnormal)
            ]
        self.text = torch.cat(states, dim=0)

    def encode(self, patches: Any, cls: Any, indices: Any) -> tuple[Any, Any]:
        """Run sets of patches through the transformer, each set alone with the class token.

        Args:
            patches: the patch embeddings of the image with their positions ``(196, width)``.
            cls: the class token with its position ``(1, 1, width)``.
            indices: int64 ``(sets, patches per set)``.

        Returns:
            ``(pooled, tokens)``: the L2-normalised embedding of each set ``(sets, dim)`` and of each of its
            patches ``(sets, patches per set, dim)``.
        """
        vision = self.model.visual
        tokens = torch.cat([cls.expand(int(indices.shape[0]), 1, -1), patches[indices]], dim=1)
        pooled, outputs = vision._pool(vision.transformer(vision.ln_pre(tokens)))
        normalize = torch.nn.functional.normalize
        return normalize(pooled @ vision.proj, dim=-1), normalize(outputs @ vision.proj, dim=-1)

    def embed(self, picture: Any) -> tuple[Any, dict[int, Any]]:
        """Embed the whole image, the tokens of its patches and every window of every scale.

        Args:
            picture: float32 tensor ``(1, 3, 224, 224)`` on the device.

        Returns:
            ``(image, by scale)``: the L2-normalised embedding of the image ``(dim,)`` and, by scale, the
            embeddings ``(rows, dim)``: the patches in the context of the whole image at scale 1, the windows
            embedded alone at the other scales.
        """
        vision = self.model.visual
        patches = vision.conv1(picture).flatten(2).transpose(1, 2)[0] + vision.positional_embedding[1:]
        cls = (vision.class_embedding + vision.positional_embedding[0]).view(1, 1, -1)
        whole = torch.arange(GRID * GRID, device=self.device).view(1, -1)
        image, tokens = self.encode(patches, cls, whole)
        found = {PATCHES: tokens[0]}
        for scale in self.scales:
            indices = torch.from_numpy(_winclip.window_indices(GRID, scale)).to(self.device)
            parts = [
                self.encode(patches, cls, indices[start : start + CHUNK])[0]
                for start in range(0, len(indices), CHUNK)
            ]
            found[scale] = torch.cat(parts)
        return image[0], found

    def read(self, session: Any, phase: str) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
        """Decode the images of the spec; an unreadable image is skipped.

        Args:
            session: the protocol session.
            phase: the progress phase.

        Returns:
            ``(images read, their float32 arrays (3, 224, 224))``.
        """
        read: list[dict[str, Any]] = []
        arrays: list[np.ndarray] = []
        session.progress(phase, 0, len(self.images))
        for index, image in enumerate(self.images):
            if session.cancelled():
                break
            try:
                arrays.append(_embedding.prepare(image["path"], SIZE, self.mean, self.std, "bicubic"))
                read.append(image)
            except _embedding.UNREADABLE as error:
                _common.warn_unreadable(session, image["id"], error)
            session.progress(phase, index + 1, len(self.images))
        return read, arrays

    def maps(
        self,
        views: tuple[Any, dict[int, Any]],
        bank: dict[int, Any] | None,
        keep: dict[int, Any] | None = None,
    ) -> tuple[np.ndarray, float]:
        """Turn the embeddings of one image into its patch map and its score.

        Args:
            views: the embedding of the image and its embeddings by scale (``embed``).
            bank: the bank rows by scale (None or empty: zero-shot only).
            keep: boolean tensors of the bank rows that may be neighbours, by scale (None: all).

        Returns:
            ``(map, score)``: float32 ``(14, 14)`` and the score of the image, both from 0 to 1.
        """
        image, by_scale = views
        whole = float(_winclip.abnormal_probability((image[None] @ self.text.T).cpu().numpy())[0])
        zero: list[np.ndarray] = [np.full((GRID, GRID), whole, dtype=np.float32)]
        few: list[np.ndarray] = []
        for scale, embeddings in by_scale.items():
            if scale != PATCHES:
                similarities = (embeddings @ self.text.T).cpu().numpy()
                zero.append(_winclip.patch_scores(_winclip.abnormal_probability(similarities), GRID, scale))
            rows = None if bank is None else bank.get(scale)
            if rows is not None and keep is not None:
                rows = rows[keep[scale]]
            if rows is not None and int(rows.shape[0]) > 0:
                nearest = (embeddings @ rows.T).max(dim=1).values.cpu().numpy()
                few.append(_winclip.mean_patch_scores(0.5 * (1.0 - nearest), GRID, scale))
        result: np.ndarray = np.mean(zero, axis=0).astype(np.float32)
        if not few:
            return result, whole
        visual: np.ndarray = np.mean(few, axis=0)
        return (0.5 * (result + visual)).astype(np.float32), 0.5 * (whole + float(visual.max()))

    def views(self, array: np.ndarray) -> tuple[Any, dict[int, Any]]:
        """Embed an image, its patches and its windows at every scale.

        Args:
            array: float32 ``(3, 224, 224)``.

        Returns:
            The views of ``embed``.
        """
        with torch.inference_mode():
            return self.embed(torch.from_numpy(array[None]).to(self.device))

    def fit(self, session: Any) -> dict[str, Any]:
        """Build the few-shot bank from the Normal images and score each of them out of sample.

        Args:
            session: the protocol session.

        Returns:
            ``{normal_images, skipped, shots, bank_rows, grid, foreground_mask, seconds, device}``.
        """
        started = time.perf_counter()
        self.load()
        read, arrays = self.read(session, FIT_PHASE)
        groups = [str(item.get("group") or item["id"]) for item in read]
        order = np.random.default_rng(self.seed).permutation(len(read))
        chosen = sorted(int(index) for index in order[: self.shots])
        embedded = [self.views(array) for array in arrays]
        scales = (PATCHES, *self.scales)
        bank = (
            {scale: torch.cat([embedded[index][1][scale] for index in chosen]) for scale in scales}
            if chosen
            else {}
        )
        owners = {
            scale: np.repeat(
                np.asarray([groups[index] for index in chosen]), _winclip.window_indices(GRID, scale).shape[0]
            )
            for scale in scales
        }
        scores = np.zeros(len(read), dtype=np.float32)
        with torch.inference_mode():
            for index, item in enumerate(embedded):
                keep = {
                    scale: torch.from_numpy(owners[scale] != groups[index]).to(self.device)
                    for scale in owners
                }
                scores[index] = self.maps(item, bank, keep)[1]
        vectors = (
            np.stack([item[0].cpu().numpy().astype(np.float32) for item in embedded])
            if embedded
            else np.zeros((0, WIDTH), np.float32)
        )
        self.out_dir.mkdir(parents=True, exist_ok=True)
        arrays_out: dict[str, Any] = {}
        for scale in scales:
            arrays_out[f"scale{scale}"] = (
                bank[scale].cpu().numpy() if bank else np.zeros((0, WIDTH), np.float32)
            )
            arrays_out[f"owners{scale}"] = owners[scale] if chosen else np.zeros(0, dtype="<U1")
        np.savez(
            self.out_dir / BANK_FILE,
            ids=np.asarray([str(read[index]["id"]) for index in chosen]),
            scales=np.asarray(scales, dtype=np.int32),
            grid=np.asarray([GRID, GRID], dtype=np.int32),
            masked=np.asarray(False),
            **arrays_out,
        )
        np.save(self.out_dir / NORMAL_VECTORS_FILE, vectors.astype(np.float16))
        np.save(self.out_dir / "normal_scores.npy", scores)
        (self.out_dir / "normal_ids.json").write_text(
            json.dumps([str(item["id"]) for item in read]), encoding="utf-8"
        )
        return {
            "normal_images": len(read),
            "skipped": [item["id"] for item in self.images if item not in read],
            "shots": len(chosen),
            "bank_rows": int(sum(int(rows.shape[0]) for rows in bank.values())),
            "grid": [GRID, GRID],
            "foreground_mask": False,
            "seconds": round(time.perf_counter() - started, 3),
            "device": self.device,
        }

    def predict(self, session: Any) -> dict[str, Any]:
        """Score the images of the spec, with the bank of a ``fit`` when it has rows.

        Args:
            session: the protocol session.

        Returns:
            ``{scored, skipped, total, seconds, images_per_second, foreground_mask, device}``.
        """
        self.load()
        bank: dict[int, Any] = {}
        if self.bank_path:
            stored = np.load(str(self.bank_path))
            for scale in (int(value) for value in stored["scales"]):
                if int(stored[f"scale{scale}"].shape[0]) > 0:
                    bank[scale] = torch.from_numpy(stored[f"scale{scale}"]).to(self.device)
        answer = partial(self.answer_batch, session, bank or None)
        found = _kept_scores.score_kept(session, self.out_dir, self.images, self.stamp, 1, WIDTH, answer)
        return {**found, "foreground_mask": False, "device": self.device}

    def answer_batch(
        self, session: Any, bank: dict[int, Any] | None, images: list[dict[str, Any]]
    ) -> list[_kept_scores.Answer]:
        """Read images and score each one: its map, the largest value of the map and its embedding.

        Args:
            session: the protocol session.
            bank: the bank windows by scale (None: zero-shot only).
            images: ``[{id, path}]``.

        Returns:
            ``(id, map, score, embedding)`` of each image read.
        """
        answers: list[_kept_scores.Answer] = []
        for image in images:
            try:
                array = _embedding.prepare(image["path"], SIZE, self.mean, self.std, "bicubic")
            except _embedding.UNREADABLE as error:
                _common.warn_unreadable(session, image["id"], error)
                continue
            views = self.views(array)
            with torch.inference_mode():
                heat, score = self.maps(views, bank)
            answers.append((str(image["id"]), heat, score, views[0].cpu().numpy().astype(np.float32)))
        return answers

    def self_check(self, session: Any) -> dict[str, Any]:
        """Check the contract on random inputs: window and prompt shapes, probabilities in 0 to 1.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, checks}``.
        """
        self.random_weights = True
        self.load()
        array = np.random.default_rng(0).standard_normal((3, SIZE, SIZE)).astype(np.float32)
        views = self.views(array)
        session.progress("self_check", 1, 1)
        checks: list[str] = []
        if tuple(self.text.shape) == (2, int(self.model.visual.proj.shape[1])):
            checks.append("text")
        if all(
            int(item.shape[0]) == _winclip.window_indices(GRID, scale).shape[0]
            for scale, item in views[1].items()
        ):
            checks.append("windows")
        heat, score = self.maps(views, None)
        if (
            heat.shape == (GRID, GRID)
            and float(heat.min()) >= 0.0
            and float(heat.max()) <= 1.0
            and 0 <= score <= 1
        ):
            checks.append("map")
        return {"ok": len(checks) == 3, "checks": checks}
