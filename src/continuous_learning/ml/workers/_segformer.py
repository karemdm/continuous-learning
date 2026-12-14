"""The network of ``sem-finetune-segformer``: a SegFormer of the ``transformers`` library.

The worker loop is the one of ``sem-finetune-unet`` (``sem_finetune.Family``); this module is the engine it
drives when the spec names the ``segformer`` component. Everything heavy (``torch``, ``transformers``,
``safetensors``) is imported when the network is built, so this module loads, and its helpers are tested,
without them. Nothing is downloaded: the architecture is the ``config`` of the component variant and the
weights are the file of the component, verified by the server (``component.dino.weights``, a ADE20K
checkpoint: ``model.safetensors`` or ``pytorch_model.bin``).

The class head of the checkpoint (150 ADE20K classes) is replaced by one with a plane per class plus the
background (plane 0); the rest of the network, the Mix Transformer encoder and the MLP decoder, starts from
the checkpoint and is fine-tuned whole. The decoder answers at a quarter of the input side; its logits are
stretched back to the input before the loss and the softmax. The loss is the cross entropy plus the multiclass
Dice loss; AdamW with the encoder at ``ENCODER_FACTOR`` times the rate of the decoder and a cosine schedule.
"""

import importlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from _common import ONNX_OPSET

STRIDE = 32  # the input side is a multiple of this (the last stage of the encoder is at 1/32)
ENCODER_FACTOR = 0.2
WEIGHT_DECAY = 1e-2
WEIGHTS_FILE = "model.safetensors"
DEFAULT_SIZE = 256
CHECK_SIZE = 64
PICKLE_FILE = "pytorch_model.bin"
DICE_EPS = 1.0
TINY_CONFIG: dict[str, Any] = {  # a very small network with random weights, for the tests
    "hidden_sizes": [8, 16, 24, 32],
    "num_attention_heads": [1, 1, 1, 1],
    "depths": [1, 1, 1, 1],
    "decoder_hidden_size": 16,
}


def snap(side: int) -> int:
    """Round an input side to a multiple of ``STRIDE``, at least one.

    Args:
        side: the wanted side in pixels.

    Returns:
        The nearest multiple of ``STRIDE``, never below ``STRIDE``.
    """
    return max(STRIDE, round(side / STRIDE) * STRIDE)


def link_or_copy(source: Path, target: Path) -> None:
    """Put a file at a second path: a hard link, or a copy where a link cannot be made.

    Args:
        source: the file.
        target: the new path.
    """
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def dice_loss(logits: Any, target: Any) -> Any:
    """Give the multiclass soft Dice loss, over the planes present in the target of the batch.

    Args:
        logits: float ``(N, C, h, w)``.
        target: int64 ``(N, h, w)``.

    Returns:
        The mean of ``1 - Dice`` over the planes that have pixels in the target (a scalar tensor).
    """
    torch = importlib.import_module("torch")
    probs = torch.softmax(logits, dim=1)
    truth = torch.nn.functional.one_hot(target, logits.shape[1]).permute(0, 3, 1, 2).to(probs.dtype)
    inter = (probs * truth).sum(dim=(0, 2, 3))
    total = probs.sum(dim=(0, 2, 3)) + truth.sum(dim=(0, 2, 3))
    score = (2 * inter + DICE_EPS) / (total + DICE_EPS)
    present = (truth.sum(dim=(0, 2, 3)) > 0).to(probs.dtype)
    return ((1 - score) * present).sum() / present.sum().clamp(min=1)


class SegformerEngine:
    """The SegFormer, its optimiser and its files.

    Args:
        spec: the spec of the job (``component.dino``: ``config``, ``weights``, ``mean``, ``std``,
            ``interpolation``; ``device``, ``threads``, ``seed``, ``test.random_weights``, ``test.tiny``).
    """

    mirror = True

    def __init__(self, spec: dict[str, Any]) -> None:
        component: dict[str, Any] = (spec.get("component") or {}).get("dino") or {}
        params: dict[str, Any] = spec.get("params") or {}
        test: dict[str, Any] = spec.get("test") or {}
        self.config: dict[str, Any] = dict(TINY_CONFIG if test.get("tiny") else component.get("config") or {})
        self.weights = component.get("weights")
        self.mean = [float(value) for value in component.get("mean", [0.485, 0.456, 0.406])]
        self.std = [float(value) for value in component.get("std", [0.229, 0.224, 0.225])]
        self.interpolation = str(component.get("interpolation", "bilinear"))
        self.size = snap(int(params.get("tile_size") or params.get("resolution") or DEFAULT_SIZE))
        self.learning_rate = float(params.get("learning_rate", 0.0005))
        self.device = str(spec.get("device") or "cpu")
        self.threads = int(spec.get("threads") or 0)
        self.seed = int(spec.get("seed") or params.get("seed") or 0)
        self.random_weights = bool(test.get("random_weights") or test.get("tiny"))
        self.epochs = 1
        self.net: Any = None
        self.optimiser: Any = None
        self.schedule: Any = None
        self.classes: list[str] = []

    def plan(self, epochs: int) -> None:
        """Set the epochs of the cosine schedule, before ``build``.

        Args:
            epochs: how many epochs the training runs at most.
        """
        self.epochs = max(1, epochs)

    def check_size(self) -> int:
        """Give the small input side of the self-check.

        Returns:
            ``CHECK_SIZE``.
        """
        return CHECK_SIZE

    def build(self, classes: list[str], pretrained: bool, start: Path | None = None) -> None:
        """Build the network for the classes, from the checkpoint or from an earlier version.

        Args:
            classes: the class ids of the job (the output has ``len(classes) + 1`` planes).
            pretrained: load the checkpoint of the component (false: random).
            start: a weights file of an earlier version with the same classes (a warm start).

        Raises:
            FileNotFoundError: if the checkpoint is wanted and the file is missing.
            ValueError: if a weights file does not fit the network.
        """
        torch = importlib.import_module("torch")
        transformers = importlib.import_module("transformers")
        if self.device == "cpu" and self.threads > 0:
            torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        self.classes = list(classes)
        if pretrained and start is None and not self.random_weights:
            self.net = self.load_checkpoint(classes)
        else:
            config = transformers.SegformerConfig(**self.config, num_labels=len(classes) + 1)
            self.net = transformers.SegformerForSemanticSegmentation(config)
        if start is not None:
            self.load_weights(start)
        self.net.to(self.device)
        encoder = list(self.net.segformer.parameters())
        encoder_ids = {id(item) for item in encoder}
        rest = [item for item in self.net.parameters() if id(item) not in encoder_ids]
        self.optimiser = torch.optim.AdamW(
            [
                {"params": encoder, "lr": self.learning_rate * ENCODER_FACTOR},
                {"params": rest, "lr": self.learning_rate},
            ],
            weight_decay=WEIGHT_DECAY,
        )
        self.schedule = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimiser, T_max=self.epochs)

    def load_checkpoint(self, classes: list[str]) -> Any:
        """Build the network from the checkpoint of the component, with a new class head.

        ``from_pretrained`` reads a folder, so the file is linked (or copied) beside a ``config.json`` in a
        temporary folder; it maps the names of an older checkpoint to the current ones and leaves the class
        head of the checkpoint out (``ignore_mismatched_sizes``).

        Args:
            classes: the class ids of the job.

        Returns:
            The ``SegformerForSemanticSegmentation``.

        Raises:
            FileNotFoundError: if the file is missing.
        """
        if not self.weights or not Path(str(self.weights)).is_file():
            raise FileNotFoundError(f"weights file not found: {self.weights}")
        transformers = importlib.import_module("transformers")
        transformers.logging.set_verbosity_error()  # the load report goes to the log, never to the protocol
        transformers.logging.disable_progress_bar()
        source = Path(str(self.weights))
        with tempfile.TemporaryDirectory() as folder:
            name = WEIGHTS_FILE if source.suffix == ".safetensors" else PICKLE_FILE
            link_or_copy(source, Path(folder) / name)
            (Path(folder) / "config.json").write_text(
                json.dumps({**self.config, "model_type": "segformer"}), encoding="utf-8"
            )
            return transformers.SegformerForSemanticSegmentation.from_pretrained(
                folder,
                num_labels=len(classes) + 1,
                ignore_mismatched_sizes=True,
                local_files_only=True,
                use_safetensors=source.suffix == ".safetensors",
            )

    def logits(self, images: Any) -> Any:
        """Run the network and stretch its logits to the side of the input.

        Args:
            images: float tensor ``(N, 3, size, size)`` on the device.

        Returns:
            float ``(N, classes + 1, size, size)``.
        """
        torch = importlib.import_module("torch")
        small = self.net(pixel_values=images).logits
        return torch.nn.functional.interpolate(
            small, size=images.shape[-2:], mode="bilinear", align_corners=False
        )

    def train_step(self, pixels: np.ndarray, masks: np.ndarray) -> float:
        """Learn from one batch.

        Args:
            pixels: float32 ``(N, 3, size, size)``, normalised.
            masks: int ``(N, size, size)`` with 0 for the background and ``i + 1`` for class ``i``.

        Returns:
            The loss of the batch.
        """
        torch = importlib.import_module("torch")
        if len(pixels) == 1:  # the batch norm of the decoder needs two samples to train
            pixels, masks = np.concatenate([pixels, pixels]), np.concatenate([masks, masks])
        self.net.train()
        target = torch.from_numpy(masks.astype(np.int64)).to(self.device)
        logits = self.logits(torch.from_numpy(pixels).to(self.device))
        loss = torch.nn.functional.cross_entropy(logits, target) + dice_loss(logits, target)
        self.optimiser.zero_grad()
        loss.backward()
        self.optimiser.step()
        return float(loss.detach().cpu())

    def end_epoch(self) -> None:
        """Close an epoch: one step of the learning rate schedule."""
        self.schedule.step()

    def predict(self, pixels: np.ndarray) -> np.ndarray:
        """Give the class probabilities of a batch.

        Args:
            pixels: float32 ``(N, 3, size, size)``, normalised.

        Returns:
            float32 ``(N, classes + 1, size, size)``, the softmax over the planes (plane 0: background).
        """
        torch = importlib.import_module("torch")
        self.net.eval()
        with torch.inference_mode():
            logits = self.logits(torch.from_numpy(pixels).to(self.device))
            probs: np.ndarray = torch.softmax(logits.float(), dim=1).cpu().numpy()
        return probs

    def state(self) -> dict[str, Any]:
        """Copy the weights (to keep the best epoch).

        Returns:
            The state dict, on the CPU.
        """
        return {name: value.detach().cpu().clone() for name, value in self.net.state_dict().items()}

    def load_state(self, state: dict[str, Any]) -> None:
        """Put back weights taken with ``state``.

        Args:
            state: what ``state`` returned.
        """
        self.net.load_state_dict(state)

    def save(self, folder: Path) -> str:
        """Write the weights.

        Args:
            folder: the folder of the artefact.

        Returns:
            The file name.
        """
        safetensors = importlib.import_module("safetensors.torch")
        state = {name: value.contiguous() for name, value in self.state().items()}
        safetensors.save_file(state, str(folder / WEIGHTS_FILE))
        return WEIGHTS_FILE

    def load_weights(self, file: Path) -> None:
        """Load a weights file written by ``save`` into the network.

        Args:
            file: the file.

        Raises:
            ValueError: if the weights do not fit the network.
        """
        safetensors = importlib.import_module("safetensors.torch")
        try:
            self.net.load_state_dict(safetensors.load_file(str(file)))
        except RuntimeError as error:
            raise ValueError(f"the weights file does not fit the network: {error}") from error

    def load(self, folder: Path, classes: list[str], file: str) -> None:
        """Build the network of a version and load its weights.

        Args:
            folder: the folder of the artefact.
            classes: the classes of the version.
            file: the weights file name.
        """
        self.build(classes, pretrained=False, start=folder / file)

    def export(self, target: Path, example: np.ndarray) -> np.ndarray:
        """Write the ONNX file (input ``image``, output ``probs``) and give what the network answers.

        Args:
            target: the ``.onnx`` file.
            example: float32 ``(N, 3, size, size)``.

        Returns:
            The probabilities of the example, to compare with ONNX Runtime.
        """
        torch = importlib.import_module("torch")
        expected = self.predict(example)
        torch.onnx.export(
            importlib.import_module("_segformer_onnx").Stretched(self.net).eval(),
            (torch.from_numpy(example).to(self.device),),
            str(target),
            input_names=["image"],
            output_names=["probs"],
            dynamic_axes={"image": {0: "batch"}, "probs": {0: "batch"}},
            opset_version=ONNX_OPSET,
            dynamo=False,
        )
        return expected

    def versions(self) -> dict[str, str]:
        """Give the versions of the libraries that made the weights.

        Returns:
            ``{torch, transformers}``.
        """
        return {name: str(importlib.import_module(name).__version__) for name in ("torch", "transformers")}
