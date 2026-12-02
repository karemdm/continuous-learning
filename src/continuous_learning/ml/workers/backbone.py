"""The worker of the backbone components (ViTs and CNNs through timm): ``embed`` and ``self_check``.

``run.py`` loads this module by path and builds ``Family(spec)`` (the name the worker contract uses for every
worker module, family or component). Everything it needs is in the spec the server wrote: ``component`` (timm
model name, embedding length, input size, preprocessing, the pooling and the path of the cached weights
file), ``inputs.images`` (``[{id, path}]``), ``params`` (``batch_size``, ``segment_size``), ``device``,
``threads`` and ``out_dir``. It never downloads anything: the server downloaded and verified the weights
before (with the person's consent) and timm reads them from that file. ``spec["test"]["random_weights"]``
(tests only) builds the network with random weights.

**Embedding: the pooled token of the component.** ``component.token`` names the pooling (timm
``global_pool``, ``num_classes=0``); the output is in float32, L2-normalised.

- ``cls`` (DINOv2): the class token after the last norm. DINOv2's image-level objective is applied to the
  class token, and the DINOv2 paper evaluates k-NN and linear classifiers on it; mean-pooled patch tokens
  favour texture and layout averages and belong to the dense heads, which will read the patches themselves.
  The position embeddings of the checkpoint (trained at 518 px) are resampled by timm to the input size.
- ``map`` (SigLIP 2): the attention-pooling head of the image tower (one learned query over the patch
  tokens), the vector SigLIP aligns with the text during its training.
- ``avg``: the global average of the last features (a CNN: ConvNeXt, EfficientNet). A CNN takes any input
  size, so only a vision transformer is built for the size of the job.

**Views.** ``params.views`` (1, 4 or 8) averages the embeddings of the rotations (and mirror images) of every
image for pictures that have no orientation (``_embedding.encode_views``); 1 is the plain embedding.
"""

import time
from pathlib import Path
from typing import Any

import _embedding
import numpy as np
import timm
import torch

SELF_CHECK_IMAGES = 2
# the token of the component file -> the ``global_pool`` of timm
POOLS = {"cls": "token", "map": "map", "avg": "avg"}
DEFAULT_TOKEN = "cls"  # a spec written before the token was passed
VIT_PREFIX = "vit_"  # timm names of the vision transformers (built for the input size of the job)


class Family:
    """The backbone worker.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        component: dict[str, Any] = spec.get("component") or {}
        params: dict[str, Any] = spec.get("params") or {}
        self.model_name = str(component["model"])
        self.weights = component.get("weights")
        self.dim = int(component["dim"])
        self.size = int(component["size"])
        self.mean = [float(value) for value in component["mean"]]
        self.std = [float(value) for value in component["std"]]
        self.interpolation = str(component.get("interpolation", "bicubic"))
        self.pool = POOLS[str(component.get("token", DEFAULT_TOKEN))]
        self.device = str(spec.get("device") or "cpu")
        self.threads = int(spec.get("threads") or 0)
        self.seed = int(spec.get("seed") or 0)
        self.batch_size = int(params.get("batch_size", 16))
        self.segment_size = int(params.get("segment_size", 64))
        self.views = int(params.get("views", 1))
        self.random_weights = bool((spec.get("test") or {}).get("random_weights"))
        self.out_dir = Path(str(spec.get("out_dir") or "out"))
        self.images: list[dict[str, str]] = list((spec.get("inputs") or {}).get("images") or [])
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
        torch.manual_seed(self.seed)  # random weights (tests) are then the same on every run
        options: dict[str, Any] = {"num_classes": 0, "global_pool": self.pool}
        if self.model_name.startswith(VIT_PREFIX):  # a CNN has no input size to build for
            options["img_size"] = self.size
        if self.random_weights:
            options["pretrained"] = False
        else:
            if not self.weights or not Path(str(self.weights)).is_file():
                raise FileNotFoundError(f"weights file not found: {self.weights}")
            options["pretrained"] = True
            options["pretrained_cfg_overlay"] = {"file": str(self.weights)}
        self.model = timm.create_model(self.model_name, **options).eval().to(self.device)
        return time.perf_counter() - started

    def encode(self, batch: np.ndarray) -> np.ndarray:
        """Embed a batch.

        Args:
            batch: float32 ``(B, 3, size, size)``.

        Returns:
            float32 ``(B, dim)``, L2-normalised.
        """
        with torch.inference_mode():
            features = self.model(torch.from_numpy(batch).to(self.device)).float()
            features = torch.nn.functional.normalize(features, dim=1)
        result: np.ndarray = np.ascontiguousarray(features.cpu().numpy(), dtype=np.float32)
        return result

    def encode_batch(self, batch: np.ndarray) -> np.ndarray:
        """Embed a batch as the mean of its views (one view unless the job asked for rotations).

        Args:
            batch: float32 ``(B, 3, size, size)``.

        Returns:
            float32 ``(B, dim)``, L2-normalised.
        """
        result: np.ndarray = _embedding.encode_views(self.encode, batch, self.views)
        return result

    def prepare(self, path: str) -> np.ndarray:
        """Decode and preprocess one file.

        Args:
            path: the file.

        Returns:
            float32 ``(3, size, size)``.
        """
        result: np.ndarray = _embedding.prepare(path, self.size, self.mean, self.std, self.interpolation)
        return result

    def embed(self, session: Any) -> dict[str, Any]:
        """Embed ``inputs.images`` into segments.

        Args:
            session: the protocol session.

        Returns:
            ``{embedded, skipped, total, seconds, images_per_second, load_seconds, dim, device}``.
        """
        load_seconds = self.load()
        session.log(f"{self.model_name} on {self.device} in {load_seconds:.1f} s")
        writer = _embedding.SegmentWriter(self.out_dir, session, self.segment_size)
        result = _embedding.embed_images(
            self.images, self.encode_batch, self.prepare, session, writer, self.batch_size
        )
        return {**result, "load_seconds": round(load_seconds, 3), "dim": self.dim, "device": self.device}

    def self_check(self, session: Any) -> dict[str, Any]:
        """Check shape, norm and determinism on random inputs.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, dim, checks}``.
        """
        self.load()
        generator = np.random.default_rng(0)
        batch = generator.standard_normal((SELF_CHECK_IMAGES, 3, self.size, self.size)).astype(np.float32)
        first, again = self.encode(batch), self.encode(batch)
        session.progress("self_check", 1, 1)
        checks = []
        if first.shape == (SELF_CHECK_IMAGES, self.dim):
            checks.append("shape")
        if np.allclose(np.linalg.norm(first, axis=1), 1.0, atol=1e-4):
            checks.append("norm")
        if np.allclose(first, again, atol=1e-5):
            checks.append("determinism")
        return {"ok": len(checks) == 3, "dim": self.dim, "checks": checks}
