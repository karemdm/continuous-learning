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
as in the paper. The map of an image is the mean over the scales (windows of 2 x 2 and 3 x 3 patches) of the
harmonic mean, per patch, of the abnormal probability of the windows that contain it; with a bank it is the
mean of that map and of the same measure on the nearest bank window (half of one minus the cosine similarity).
The image score is the largest value of the map.

- ``fit``: the bank (``out/bank.npz``: the window embeddings of the ``shots`` Normal images chosen, float32,
  and the image each row comes from) and the score of every Normal image (``out/normal_scores.npy``,
  ``out/normal_ids.json``): a Normal image in the bank is scored against the rows of the other groups, so
  the scores are out of sample (one in a single group is scored zero-shot). With no Normal image the bank is
  empty and nothing is scored.
- ``predict``: ``out/anomaly/<image id>.npy`` (float16, the patch grid), ``out/image_scores.npy``,
  ``out/vectors.npy`` (the L2-normalised image embedding), ``out/ids.json``.
"""

import json
import time
from pathlib import Path
from typing import Any

import _embedding
import _winclip
import numpy as np
import open_clip
import torch
from PIL import Image
from safetensors.torch import load_file

SIZE = 224
GRID = 14  # patches a side for ViT-B/16 at 224
DEFAULT_SHOTS = 4
DEFAULT_OBJECT = "object"
DEFAULT_SCALES = (2, 3)
FIT_PHASE = "bank"
PREDICT_PHASE = "score"
BANK_FILE = "bank.npz"
VECTORS_FILE = "vectors.npy"
NORMAL_VECTORS_FILE = "normal_vectors.npy"
CHUNK = 128  # windows embedded at once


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
        self.scales = tuple(int(value) for value in params.get("scales") or DEFAULT_SCALES)
        self.device = str(spec.get("device") or "cpu")
        self.threads = int(spec.get("threads") or 0)
        self.seed = int(spec.get("seed") or 0)
        self.random_weights = bool((spec.get("test") or {}).get("random_weights"))
        self.out_dir = Path(str(spec.get("out_dir") or "out"))
        inputs: dict[str, Any] = spec.get("inputs") or {}
        self.images: list[dict[str, Any]] = list(inputs.get("images") or [])
        self.bank_path = inputs.get("bank")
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

    def embed_windows(self, picture: Any, scale: int) -> Any:
        """Embed every window of one scale of an image, each alone.

        Args:
            picture: float32 tensor ``(1, 3, 224, 224)`` on the device.
            scale: the side of a window in patches.

        Returns:
            The L2-normalised embeddings ``(windows, dim)``.
        """
        vision = self.model.visual
        indices = torch.from_numpy(_winclip.window_indices(GRID, scale)).to(self.device)
        patches = vision.conv1(picture).flatten(2).transpose(1, 2)[0] + vision.positional_embedding[1:]
        cls = (vision.class_embedding + vision.positional_embedding[0]).view(1, 1, -1)
        found = []
        for start in range(0, int(indices.shape[0]), CHUNK):
            part = indices[start : start + CHUNK]
            tokens = torch.cat([cls.expand(int(part.shape[0]), 1, -1), patches[part]], dim=1)
            pooled, _ = vision._pool(vision.transformer(vision.ln_pre(tokens)))
            found.append(pooled @ vision.proj)
        return torch.nn.functional.normalize(torch.cat(found), dim=-1)

    def embed_image(self, picture: Any) -> Any:
        """Embed the whole image.

        Args:
            picture: float32 tensor ``(1, 3, 224, 224)`` on the device.

        Returns:
            The L2-normalised embedding ``(dim,)``.
        """
        return torch.nn.functional.normalize(self.model.encode_image(picture), dim=-1)[0]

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
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                session.warning("bad_image", f"cannot read {image['id']}: {error}", {"image": image["id"]})
            session.progress(phase, index + 1, len(self.images))
        return read, arrays

    def maps(
        self, windows: dict[int, Any], bank: dict[int, Any] | None, keep: dict[int, Any] | None = None
    ) -> np.ndarray:
        """Turn the window embeddings of one image into its patch map.

        Args:
            windows: the embeddings of the windows of the image, by scale.
            bank: the bank windows by scale (None or empty: zero-shot only).
            keep: boolean tensors of the bank rows that may be neighbours, by scale (None: all).

        Returns:
            float32 ``(14, 14)``.
        """
        zero: list[np.ndarray] = []
        few: list[np.ndarray] = []
        for scale, embeddings in windows.items():
            similarities = (embeddings @ self.text.T).cpu().numpy()
            zero.append(_winclip.patch_scores(_winclip.abnormal_probability(similarities), GRID, scale))
            rows = None if bank is None else bank.get(scale)
            if rows is not None and keep is not None:
                rows = rows[keep[scale]]
            if rows is not None and int(rows.shape[0]) > 0:
                nearest = (embeddings @ rows.T).max(dim=1).values.cpu().numpy()
                few.append(_winclip.mean_patch_scores(0.5 * (1.0 - nearest), GRID, scale))
        result: np.ndarray = np.mean(zero, axis=0).astype(np.float32)
        if few:
            result = (0.5 * (result + np.mean(few, axis=0))).astype(np.float32)
        return result

    def window_sets(self, array: np.ndarray) -> dict[int, Any]:
        """Embed the windows of an image at every scale.

        Args:
            array: float32 ``(3, 224, 224)``.

        Returns:
            The embeddings by scale.
        """
        with torch.inference_mode():
            picture = torch.from_numpy(array[None]).to(self.device)
            return {scale: self.embed_windows(picture, scale) for scale in self.scales}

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
        windows = [self.window_sets(array) for array in arrays]
        bank = (
            {scale: torch.cat([windows[index][scale] for index in chosen]) for scale in self.scales}
            if chosen
            else {}
        )
        owners = {
            scale: np.repeat(
                np.asarray([groups[index] for index in chosen]), _winclip.window_indices(GRID, scale).shape[0]
            )
            for scale in self.scales
        }
        scores = np.zeros(len(read), dtype=np.float32)
        with torch.inference_mode():
            for index, item in enumerate(windows):
                keep = {
                    scale: torch.from_numpy(owners[scale] != groups[index]).to(self.device)
                    for scale in owners
                }
                scores[index] = float(self.maps(item, bank, keep).max())
        vectors = (
            np.stack([self.image_vector(array) for array in arrays])
            if arrays
            else np.zeros((0, 512), np.float32)
        )
        self.out_dir.mkdir(parents=True, exist_ok=True)
        arrays_out: dict[str, Any] = {}
        for scale in self.scales:
            arrays_out[f"scale{scale}"] = (
                bank[scale].cpu().numpy() if bank else np.zeros((0, 512), np.float32)
            )
            arrays_out[f"owners{scale}"] = owners[scale] if chosen else np.zeros(0, dtype="<U1")
        np.savez(
            self.out_dir / BANK_FILE,
            ids=np.asarray([str(read[index]["id"]) for index in chosen]),
            scales=np.asarray(self.scales, dtype=np.int32),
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

    def image_vector(self, array: np.ndarray) -> np.ndarray:
        """Give the global embedding of an image.

        Args:
            array: float32 ``(3, 224, 224)``.

        Returns:
            float32 ``(dim,)``.
        """
        with torch.inference_mode():
            vector: np.ndarray = self.embed_image(torch.from_numpy(array[None]).to(self.device)).cpu().numpy()
        return vector.astype(np.float32)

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
        maps_dir = self.out_dir / "anomaly"
        maps_dir.mkdir(parents=True, exist_ok=True)
        started = time.perf_counter()
        read, arrays = self.read(session, PREDICT_PHASE)
        scores = np.zeros(len(read), dtype=np.float32)
        for index, (image, array) in enumerate(zip(read, arrays, strict=True)):
            if session.cancelled():
                break
            with torch.inference_mode():
                heat = self.maps(self.window_sets(array), bank or None)
            scores[index] = float(heat.max())
            np.save(maps_dir / f"{image['id']}.npy", heat.astype(np.float16))
        vectors = (
            np.stack([self.image_vector(array) for array in arrays])
            if arrays
            else np.zeros((0, 512), np.float32)
        )
        np.save(self.out_dir / "image_scores.npy", scores)
        np.save(self.out_dir / VECTORS_FILE, vectors.astype(np.float16))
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
        """Check the contract on random inputs: window and prompt shapes, probabilities in 0 to 1.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, checks}``.
        """
        self.random_weights = True
        self.load()
        array = np.random.default_rng(0).standard_normal((3, SIZE, SIZE)).astype(np.float32)
        windows = self.window_sets(array)
        session.progress("self_check", 1, 1)
        checks: list[str] = []
        if tuple(self.text.shape) == (2, int(self.model.visual.proj.shape[1])):
            checks.append("text")
        if all(
            int(item.shape[0]) == _winclip.window_indices(GRID, scale).shape[0]
            for scale, item in windows.items()
        ):
            checks.append("windows")
        heat = self.maps(windows, None)
        if heat.shape == (GRID, GRID) and float(heat.min()) >= 0.0 and float(heat.max()) <= 1.0:
            checks.append("map")
        return {"ok": len(checks) == 3, "checks": checks}
