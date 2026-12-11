"""The network of ``sem-finetune-unet``: a U-Net of ``segmentation_models_pytorch`` over a ``timm`` encoder.

Everything heavy (``torch``, ``segmentation_models_pytorch``, ``safetensors``) is imported when the network is
built, so this module loads, and its helpers are tested, without them. Nothing is downloaded: the encoder
weights are the file of the component, verified by the server (``component.dino.weights``), and are loaded
into the ``timm`` model inside the encoder, so the library never fetches a checkpoint of its own.

The network predicts one plane per class plus the background (plane 0); the loss is the cross entropy plus
the multiclass Dice loss; AdamW with the encoder at ``ENCODER_FACTOR`` times the rate of the decoder and a
cosine schedule over the epochs.
"""

import importlib
from pathlib import Path
from typing import Any

import numpy as np
from _common import ONNX_OPSET

STRIDE = 32  # the input side of a U-Net is a multiple of this
ENCODER_FACTOR = 0.2
WEIGHT_DECAY = 1e-4
WEIGHTS_FILE = "model.safetensors"
DEFAULT_MODEL = "resnet18.a1_in1k"
DEFAULT_SIZE = 256
CHECK_SIZE = 64


def encoder_name(model: str) -> str:
    """Give the name of the ``smp`` encoder that wraps a ``timm`` model.

    Args:
        model: the timm model name (``resnet18.a1_in1k``).

    Returns:
        ``tu-`` and the architecture (``tu-resnet18``).
    """
    return "tu-" + model.split(".")[0]


def snap(side: int) -> int:
    """Round an input side to a multiple of ``STRIDE``, at least one.

    Args:
        side: the wanted side in pixels.

    Returns:
        The nearest multiple of ``STRIDE``, never below ``STRIDE``.
    """
    return max(STRIDE, round(side / STRIDE) * STRIDE)


class UnetEngine:
    """The U-Net, its optimiser and its files.

    Args:
        spec: the spec of the job (``component.dino``: ``model``, ``weights``, ``mean``, ``std``,
            ``interpolation``; ``device``, ``threads``, ``seed``, ``test.random_weights``).
    """

    mirror = True

    def __init__(self, spec: dict[str, Any]) -> None:
        component: dict[str, Any] = (spec.get("component") or {}).get("dino") or {}
        params: dict[str, Any] = spec.get("params") or {}
        self.model_name = str(component.get("model", DEFAULT_MODEL))
        self.weights = component.get("weights")
        self.mean = [float(value) for value in component.get("mean", [0.485, 0.456, 0.406])]
        self.std = [float(value) for value in component.get("std", [0.229, 0.224, 0.225])]
        self.interpolation = str(component.get("interpolation", "bilinear"))
        self.size = snap(int(params.get("tile_size") or params.get("resolution") or DEFAULT_SIZE))
        self.learning_rate = float(params.get("learning_rate", 0.0005))
        self.device = str(spec.get("device") or "cpu")
        self.threads = int(spec.get("threads") or 0)
        self.seed = int(spec.get("seed") or params.get("seed") or 0)
        self.random_weights = bool((spec.get("test") or {}).get("random_weights"))
        self.epochs = 1
        self.net: Any = None
        self.optimiser: Any = None
        self.schedule: Any = None
        self.loss_dice: Any = None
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
        """Build the network for the classes, with the encoder weights or from an earlier version.

        Args:
            classes: the class ids of the job (the output has ``len(classes) + 1`` planes).
            pretrained: load the encoder weights of the component (false: random).
            start: a weights file of an earlier version with the same classes (a warm start).

        Raises:
            FileNotFoundError: if the encoder weights are wanted and the file is missing.
            ValueError: if a weights file does not fit the network.
        """
        torch = importlib.import_module("torch")
        smp = importlib.import_module("segmentation_models_pytorch")
        if self.device == "cpu" and self.threads > 0:
            torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        self.classes = list(classes)
        self.net = smp.Unet(
            encoder_name=encoder_name(self.model_name), encoder_weights=None, classes=len(classes) + 1
        )
        if start is not None:
            self.load_weights(start)
        elif pretrained and not self.random_weights:
            self.load_encoder()
        self.net.to(self.device)
        encoder = list(self.net.encoder.parameters())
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
        self.loss_dice = smp.losses.DiceLoss(mode="multiclass")

    def load_encoder(self) -> None:
        """Load the weights file of the component into the ``timm`` model of the encoder.

        Raises:
            FileNotFoundError: if the file is missing.
            ValueError: if a weight of the encoder is not in the file.
        """
        if not self.weights or not Path(str(self.weights)).is_file():
            raise FileNotFoundError(f"weights file not found: {self.weights}")
        safetensors = importlib.import_module("safetensors.torch")
        found = self.net.encoder.model.load_state_dict(safetensors.load_file(str(self.weights)), strict=False)
        if found.missing_keys:
            raise ValueError(f"the weights file lacks {len(found.missing_keys)} weights of the encoder")

    def train_step(self, pixels: np.ndarray, masks: np.ndarray) -> float:
        """Learn from one batch.

        Args:
            pixels: float32 ``(N, 3, size, size)``, normalised.
            masks: int ``(N, size, size)`` with 0 for the background and ``i + 1`` for class ``i``.

        Returns:
            The loss of the batch.
        """
        torch = importlib.import_module("torch")
        if len(pixels) == 1:  # batch norm needs two samples to train
            pixels, masks = np.concatenate([pixels, pixels]), np.concatenate([masks, masks])
        self.net.train()
        images = torch.from_numpy(pixels).to(self.device)
        target = torch.from_numpy(masks.astype(np.int64)).to(self.device)
        logits = self.net(images)
        loss = torch.nn.functional.cross_entropy(logits, target) + self.loss_dice(logits, target)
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
            logits = self.net(torch.from_numpy(pixels).to(self.device))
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
        safetensors.save_file(self.state(), str(folder / WEIGHTS_FILE))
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
        wrapped = torch.nn.Sequential(self.net, torch.nn.Softmax(dim=1)).eval()
        torch.onnx.export(
            wrapped,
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
            ``{torch, segmentation_models_pytorch}``.
        """
        return {
            name: str(importlib.import_module(name).__version__)
            for name in ("torch", "segmentation_models_pytorch")
        }
