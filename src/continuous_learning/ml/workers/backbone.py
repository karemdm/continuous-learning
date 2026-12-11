"""The worker of the backbone components (ViTs and CNNs through timm): ``embed``, ``export``, ``self_check``.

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

**Export** (a memory version to ONNX). ``inputs.head`` is the ``head.npz`` the learning kept next to the card;
the backbone (with its views), the L2 normalisation and the head (prototype, ridge or k-NN, as
``ml/embeddings/heads.py`` computes it in the server) become one network with the outputs ``scores`` ``(N,
classes)`` and ``distance`` ``(N,)`` (mean cosine distance to the 3 nearest examples). When ``onnxruntime`` is
installed the file is run once on random inputs and compared with PyTorch; otherwise the check is skipped and
the result says why.
"""

import importlib
import importlib.util
import time
from pathlib import Path
from typing import Any

import _embedding
import numpy as np
import timm
import torch
from _common import ONNX_OPSET, ONNX_TOLERANCE

SELF_CHECK_IMAGES = 2
DISTANCE_K = 3  # the nearest examples of the distance of "Don't know" (``heads.DISTANCE_K``)
# the token of the component file -> the ``global_pool`` of timm
POOLS = {"cls": "token", "map": "map", "avg": "avg"}
DEFAULT_TOKEN = "cls"  # a spec written before the token was passed
OPEN_CLIP = "open_clip"  # ``config.loader`` of a variant built with OpenCLIP instead of timm
TIPS = "tips"  # ``config.loader`` of a variant built from ``_tips.py`` instead of timm
VIT_PREFIX = "vit_"  # timm names of the vision transformers (built for the input size of the job)


def quarter_turns(image: Any, turns: int) -> Any:
    """Rotate a batch like ``np.rot90(batch, turns, axes=(2, 3))``, with operations ONNX knows (no ``rot90``).

    Args:
        image: ``(N, C, H, W)``.
        turns: 0 to 3 quarter turns.

    Returns:
        The rotated batch.
    """
    if turns == 1:
        return torch.flip(image, dims=[3]).transpose(2, 3)
    if turns == 2:
        return torch.flip(image, dims=[2, 3])
    if turns == 3:
        return torch.flip(image.transpose(2, 3), dims=[3])
    return image


class Views(torch.nn.Module):  # type: ignore[misc,unused-ignore]  # torch is Any where it is not installed
    """The backbone on the views of an image: the normalised mean of the embeddings of its rotations.

    Args:
        backbone: the timm model (``num_classes=0``).
        views: 1, 4 or 8 (as ``_embedding.views_of``).
    """

    def __init__(self, backbone: Any, views: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.views = views

    def forward(self, image: Any) -> Any:
        """Embed a batch.

        Args:
            image: float32 ``(N, 3, size, size)``.

        Returns:
            float32 ``(N, dim)``, L2-normalised.
        """
        flips = [image, torch.flip(image, dims=[3])] if self.views == _embedding.DIHEDRAL else [image]
        turns = 1 if self.views == 1 else _embedding.QUARTER_TURNS
        views = [quarter_turns(flipped, turn) for flipped in flips for turn in range(turns)]
        parts = [torch.nn.functional.normalize(self.backbone(view).float(), dim=1) for view in views]
        total: Any = parts[0]
        for part in parts[1:]:
            total = total + part
        return total if len(parts) == 1 else torch.nn.functional.normalize(total, dim=1)


class MemoryModel(torch.nn.Module):  # type: ignore[misc,unused-ignore]  # torch is Any where it is not installed
    """A memory version as one network: the embedding, the head and the distance to the examples.

    Args:
        embed: the ``Views`` module.
        arrays: the content of ``head.npz`` (``heads.head_arrays``).
    """

    prototypes: Any
    coef: Any
    intercept: Any
    support: Any
    votes: Any

    def __init__(self, embed: Any, arrays: dict[str, np.ndarray]) -> None:
        super().__init__()
        self.embed = embed
        self.head = str(arrays["head"])
        self.k = int(arrays["k"])
        self.near = min(DISTANCE_K, int(arrays["support"].shape[0]))
        classes = int(arrays["prototypes"].shape[0])
        votes = np.eye(classes, dtype=np.float32)[arrays["y"].astype(np.int64)]
        for name, value in (
            ("prototypes", arrays["prototypes"]),
            ("coef", arrays["coef"]),
            ("intercept", arrays["intercept"]),
            ("support", arrays["support"]),
            ("votes", votes),
        ):
            self.register_buffer(name, torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32)))

    def forward(self, image: Any) -> tuple[Any, Any]:
        """Score the classes of a batch.

        Args:
            image: float32 ``(N, 3, size, size)``.

        Returns:
            ``scores`` float32 ``(N, classes)`` and ``distance`` float32 ``(N,)``.
        """
        vectors = self.embed(image)
        sims = vectors @ self.support.T
        if self.head == "prototype":
            scores = vectors @ self.prototypes.T
        elif self.head == "ridge":
            scores = vectors @ self.coef + self.intercept
        else:  # k-NN: the k most similar examples vote with max(cosine, 0); no positive vote: equal votes
            values, order = torch.topk(sims, self.k, dim=1)
            weights = torch.clamp(values, min=0.0)
            weights = torch.where(weights.sum(dim=1, keepdim=True) > 0, weights, torch.ones_like(weights))
            scores = (weights.unsqueeze(-1) * self.votes[order]).sum(dim=1) / weights.sum(dim=1, keepdim=True)
        near = torch.topk(sims, self.near, dim=1).values
        return scores, 1.0 - near.mean(dim=1)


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
        self.config: dict[str, Any] = dict(component.get("config") or {})
        self.device = str(spec.get("device") or "cpu")
        self.threads = int(spec.get("threads") or 0)
        self.seed = int(spec.get("seed") or 0)
        self.batch_size = int(params.get("batch_size", 16))
        self.segment_size = int(params.get("segment_size", 64))
        self.views = int(params.get("views", 1))
        self.random_weights = bool((spec.get("test") or {}).get("random_weights"))
        self.out_dir = Path(str(spec.get("out_dir") or "out"))
        self.inputs: dict[str, Any] = spec.get("inputs") or {}
        self.images: list[dict[str, str]] = list(self.inputs.get("images") or [])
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
        weights = self.weights_file()
        if self.config.get("loader") == OPEN_CLIP:  # the image tower of an OpenCLIP network (BioCLIP)
            tower = importlib.import_module("_openclip").build_image_tower(
                str(self.config["openclip_model"]), weights
            )
            self.model = tower.to(self.device)
            return time.perf_counter() - started
        if self.config.get("loader") == TIPS:  # the image tower of TIPS, from its own module
            tower = importlib.import_module("_tips").build_image_tower(
                str(self.config["tips_model"]), int(self.config["grid"]), weights
            )
            self.model = tower.to(self.device)
            return time.perf_counter() - started
        options: dict[str, Any] = {"num_classes": 0, "global_pool": self.pool}
        if self.model_name.startswith(VIT_PREFIX):  # a CNN has no input size to build for
            options["img_size"] = self.size
        if weights is None:
            options["pretrained"] = False
        else:
            options["pretrained"] = True
            options["pretrained_cfg_overlay"] = {"file": str(weights)}
        self.model = timm.create_model(self.model_name, **options).eval().to(self.device)
        return time.perf_counter() - started

    def weights_file(self) -> Path | None:
        """Find the weights file.

        Returns:
            The cached file, or None when the test asks for random weights.

        Raises:
            FileNotFoundError: if the weights file is missing.
        """
        if self.random_weights:
            return None
        if not self.weights or not Path(str(self.weights)).is_file():
            raise FileNotFoundError(f"weights file not found: {self.weights}")
        return Path(str(self.weights))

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

    def export(self, session: Any) -> dict[str, Any]:
        """Write ``model.onnx``: the backbone and the head of a memory version as one network.

        Args:
            session: the protocol session.

        Returns:
            ``{file, bytes, opset, classes, margin_threshold, distance_threshold, check, check_reason,
            max_difference}``; ``check`` is ``passed``, ``failed`` or ``skipped``.
        """
        self.load()
        with np.load(str(self.inputs.get("head")), allow_pickle=False) as stored:
            arrays = {name: stored[name] for name in stored.files}
        model = MemoryModel(Views(self.model, self.views), arrays).eval().to(self.device)
        example = torch.from_numpy(
            np.random.default_rng(self.seed).standard_normal((2, 3, self.size, self.size)).astype(np.float32)
        ).to(self.device)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        target = self.out_dir / "model.onnx"
        session.progress("export", 0, 2)
        torch.onnx.export(
            model,
            (example,),
            str(target),
            input_names=["image"],
            output_names=["scores", "distance"],
            dynamic_axes={"image": {0: "batch"}, "scores": {0: "batch"}, "distance": {0: "batch"}},
            opset_version=ONNX_OPSET,
            dynamo=False,
        )
        session.progress("export", 1, 2)
        result: dict[str, Any] = {
            "file": target.name,
            "bytes": target.stat().st_size,
            "opset": ONNX_OPSET,
            "classes": [str(name) for name in arrays["classes"]],
            "margin_threshold": float(arrays["margin_threshold"]),
            "distance_threshold": float(arrays["distance_threshold"]),
        }
        if importlib.util.find_spec("onnxruntime") is None:  # optional: the check is skipped without it
            session.progress("export", 2, 2)
            return {**result, "check": "skipped", "check_reason": "onnxruntime is not installed"}
        onnxruntime = importlib.import_module("onnxruntime")
        runtime = onnxruntime.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        exported = runtime.run(["scores", "distance"], {"image": example.cpu().numpy()})
        with torch.inference_mode():
            expected = [part.float().cpu().numpy() for part in model(example)]
        difference = max(
            float(np.max(np.abs(got - want))) for got, want in zip(exported, expected, strict=True)
        )
        session.progress("export", 2, 2)
        return {
            **result,
            "check": "passed" if difference <= ONNX_TOLERANCE else "failed",
            "check_reason": "",
            "max_difference": difference,
        }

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
