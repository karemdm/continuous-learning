"""The network of ``ins-finetune-maskrcnn``: the Mask R-CNN ResNet-50 FPN of ``torchvision``.

Everything heavy (``torch``, ``torchvision``, ``safetensors``) is imported when the network is built, so this
module loads, and its helpers are tested, without them. Nothing is downloaded: the COCO weights are the file
of the component, verified by the server (``component.detector.weights``, a ``.pth`` state dict). A zip
file is read with ``weights_only``; the official COCO file is an older pickle that ``weights_only`` refuses,
so it is read in full only when its SHA-256 is the one pinned in ``maskrcnn.json`` (``read_state``). The box
head and the mask head are replaced by new ones with ``classes + 1`` outputs (the background is class 0); the
rest keeps the COCO weights. The batch norm layers are frozen, as in the recipe
of torchvision, and the stem and the first residual stage do not train.

The images keep their size: the network resizes them inside (``min_size`` is the ``resolution`` parameter),
and its masks come back at the size of the image.

The ONNX export (``export``) is the whole network as it predicts, on one image of any size: the resize, the
region proposals, the suppression and the pasting of the masks are traced with it (opset 11 or later).
"""

import hashlib
import importlib
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from _common import ONNX_OPSET

DEFAULT_SIZE = 512
TRAINABLE_LAYERS = 3  # the last three residual stages of the ResNet train
COCO_CLASSES = 91
MAX_DETECTIONS = 100
MIN_SCORE = 0.05
MASK_THRESHOLD = 0.5
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
WEIGHTS_FILE = "model.safetensors"
CHECK_SIZE = 64
HIDDEN = 256  # the width of the mask head
OUTPUTS = ("scores", "labels", "boxes", "masks")  # the outputs of the exported file, in this order
# the SHA-256 of the official COCO file, as pinned in components/maskrcnn.json
COCO_SHA256 = "bf2d0c1efbc936eeee2bc95a48e80ebc86b891f61b0106485937fc29f9315fc0"
CHUNK = 1 << 20


def sha256_of(path: Path) -> str:
    """Return the SHA-256 of a file, read in chunks.

    Args:
        path: the file.

    Returns:
        The hex digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_state(path: Path, torch: Any) -> Any:
    """Read a state dict: a zip file with ``weights_only``, the older pickle only when it is the pinned file.

    Args:
        path: the ``.pth`` file.
        torch: the ``torch`` module.

    Returns:
        The state dict.

    Raises:
        ValueError: if the file is an older pickle that is not the official COCO file.
    """
    if zipfile.is_zipfile(path):
        return torch.load(str(path), map_location="cpu", weights_only=True)
    if sha256_of(path) != COCO_SHA256:
        raise ValueError("the weights file is not a zip state dict nor the official COCO file")
    return torch.load(str(path), map_location="cpu", weights_only=False)


Target = tuple[np.ndarray, np.ndarray, np.ndarray]
Found = tuple[np.ndarray, np.ndarray, np.ndarray]


def boxes_of(masks: np.ndarray) -> np.ndarray:
    """Give the tight box of each mask.

    Args:
        masks: booleans ``(N, h, w)``, each with at least one pixel.

    Returns:
        float32 ``(N, 4)`` as ``x0, y0, x1, y1`` in pixels, the far edge one pixel past the last one.
    """
    boxes = np.zeros((len(masks), 4), np.float32)
    for number, mask in enumerate(masks):
        rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        boxes[number] = (columns[0], rows[0], columns[-1] + 1, rows[-1] + 1)
    return boxes


class MaskRcnnEngine:
    """Mask R-CNN, its optimiser and its files.

    Args:
        spec: the spec of the job (``component.detector``: ``weights``, ``size``; ``params``: ``resolution``,
            ``learning_rate``; ``device``, ``threads``, ``seed``, ``test.random_weights``).
    """

    mirror = True

    def __init__(self, spec: dict[str, Any]) -> None:
        component: dict[str, Any] = (spec.get("component") or {}).get("detector") or {}
        params: dict[str, Any] = spec.get("params") or {}
        self.weights = component.get("weights")
        self.size = int(params.get("resolution") or component.get("size") or DEFAULT_SIZE)
        self.learning_rate = float(params.get("learning_rate", 0.005))
        self.device = str(spec.get("device") or "cpu")
        self.threads = int(spec.get("threads") or 0)
        self.seed = int(spec.get("seed") or params.get("seed") or 0)
        self.random_weights = bool((spec.get("test") or {}).get("random_weights"))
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
        """Build the network for the classes, from the COCO weights or from an earlier version.

        Args:
            classes: the class ids of the job (the heads have ``len(classes) + 1`` outputs).
            pretrained: load the COCO weights of the component (false: random).
            start: a weights file of an earlier version with the same classes (a warm start).

        Raises:
            FileNotFoundError: if the COCO weights are wanted and the file is missing.
            ValueError: if a weights file does not fit the network.
        """
        torch = importlib.import_module("torch")
        if self.device == "cpu" and self.threads > 0:
            torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        self.classes = list(classes)
        count = len(classes) + 1
        if start is not None:
            self.net = self.skeleton(count)
            self.load_weights(start)
        else:
            self.net = self.skeleton(COCO_CLASSES)
            if pretrained and not self.random_weights:
                self.load_coco()
            self.new_heads(count)
        self.net.transform.min_size = (self.size,)
        self.net.transform.max_size = int(self.size * 5 / 3)
        self.net.roi_heads.score_thresh = MIN_SCORE
        self.net.roi_heads.detections_per_img = MAX_DETECTIONS
        self.net.to(self.device)
        trainable = [item for item in self.net.parameters() if item.requires_grad]
        self.optimiser = torch.optim.SGD(
            trainable, lr=self.learning_rate, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY
        )
        self.schedule = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimiser, T_max=self.epochs)

    def skeleton(self, count: int) -> Any:
        """Build the architecture with frozen batch norm and no weights.

        Args:
            count: the outputs of the box and mask heads.

        Returns:
            The torchvision model.
        """
        detection = importlib.import_module("torchvision.models.detection")
        backbone_utils = importlib.import_module("torchvision.models.detection.backbone_utils")
        resnet = importlib.import_module("torchvision.models.resnet")
        ops = importlib.import_module("torchvision.ops.misc")
        body = resnet.resnet50(weights=None, norm_layer=ops.FrozenBatchNorm2d)
        backbone = backbone_utils._resnet_fpn_extractor(body, TRAINABLE_LAYERS)
        model: Any = detection.MaskRCNN(backbone, num_classes=count)
        return model

    def load_coco(self) -> None:
        """Load the COCO state dict of the component.

        Raises:
            FileNotFoundError: if the file is missing.
            ValueError: if the file does not fit the architecture.
        """
        if not self.weights or not Path(str(self.weights)).is_file():
            raise FileNotFoundError(f"weights file not found: {self.weights}")
        torch = importlib.import_module("torch")
        state = read_state(Path(str(self.weights)), torch)
        found = self.net.load_state_dict(state, strict=False)
        if found.missing_keys:
            raise ValueError(f"the weights file lacks {len(found.missing_keys)} weights of the network")

    def new_heads(self, count: int) -> None:
        """Replace the box and mask predictors by new ones.

        Args:
            count: the outputs, classes plus the background.
        """
        predictors = importlib.import_module("torchvision.models.detection.faster_rcnn")
        mask_rcnn = importlib.import_module("torchvision.models.detection.mask_rcnn")
        heads = self.net.roi_heads
        heads.box_predictor = predictors.FastRCNNPredictor(heads.box_predictor.cls_score.in_features, count)
        heads.mask_predictor = mask_rcnn.MaskRCNNPredictor(
            heads.mask_predictor.conv5_mask.in_channels, HIDDEN, count
        )

    def train_step(self, images: list[np.ndarray], targets: list[Target]) -> float:
        """Learn from one batch.

        Args:
            images: float32 ``(3, h, w)`` in 0 to 1, one per image.
            targets: per image the boxes ``(N, 4)`` as x0, y0, x1, y1, the labels ``(N,)`` from 1 and the
                masks booleans ``(N, h, w)``.

        Returns:
            The sum of the losses of the batch.
        """
        torch = importlib.import_module("torch")
        self.net.train()
        inputs = [torch.from_numpy(image).to(self.device) for image in images]
        wanted = [
            {
                "boxes": torch.from_numpy(boxes).to(self.device),
                "labels": torch.from_numpy(labels.astype(np.int64)).to(self.device),
                "masks": torch.from_numpy(masks.astype(np.uint8)).to(self.device),
            }
            for boxes, labels, masks in targets
        ]
        losses = self.net(inputs, wanted)
        total = sum(losses.values())
        self.optimiser.zero_grad()
        total.backward()
        self.optimiser.step()
        return float(total.detach().cpu())

    def end_epoch(self) -> None:
        """Close an epoch: one step of the learning rate schedule."""
        self.schedule.step()

    def predict(self, images: list[np.ndarray]) -> list[Found]:
        """Find the objects of each image.

        Args:
            images: float32 ``(3, h, w)`` in 0 to 1.

        Returns:
            Per image the labels ``(N,)`` from 1, the scores ``(N,)`` and the masks booleans ``(N, h, w)``,
            best score first.
        """
        torch = importlib.import_module("torch")
        self.net.eval()
        found: list[Found] = []
        with torch.inference_mode():
            outputs = self.net([torch.from_numpy(image).to(self.device) for image in images])
        for output in outputs:
            masks = output["masks"][:, 0].cpu().numpy() > MASK_THRESHOLD
            found.append((output["labels"].cpu().numpy(), output["scores"].cpu().numpy(), masks))
        return found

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

    def export(self, target: Path, example: np.ndarray) -> tuple[np.ndarray, ...]:
        """Write ``model.onnx`` (input ``image``, the outputs of ``OUTPUTS``) from the loaded version.

        Args:
            target: the ``model.onnx`` path.
            example: one image ``(3, h, w)``, float32 in 0 to 1; the file takes any height and width.

        Returns:
            The outputs of the network on the example, in the order of ``OUTPUTS``, to compare with the file.
        """
        torch = importlib.import_module("torch")
        module = type("MaskRcnnExport", (torch.nn.Module,), {"forward": export_forward})()
        module.inner = self.net
        module.eval()
        tensor = torch.from_numpy(example).to(self.device)
        objects = {name: {0: "objects"} for name in OUTPUTS}
        torch.onnx.export(
            module,
            (tensor,),
            str(target),
            input_names=["image"],
            output_names=list(OUTPUTS),
            dynamic_axes={"image": {1: "height", 2: "width"}, **objects},
            opset_version=ONNX_OPSET,
            dynamo=False,
        )
        with torch.inference_mode():
            outputs = module(tensor)
        return tuple(item.cpu().numpy() for item in outputs)

    def versions(self) -> dict[str, str]:
        """Give the versions of the libraries that made the weights.

        Returns:
            ``{torch, torchvision}``.
        """
        return {name: str(importlib.import_module(name).__version__) for name in ("torch", "torchvision")}


def export_forward(self: Any, image: Any) -> tuple[Any, Any, Any, Any]:
    """The ``forward`` of the exported module: the objects of one image, as the network predicts them.

    Args:
        self: the module (``inner`` is the network).
        image: one image ``(3, h, w)`` in 0 to 1.

    Returns:
        ``(scores, labels, boxes, masks)``: the scores ``(n,)``, the labels ``(n,)`` from 1, the boxes
        ``(n, 4)`` as ``x0, y0, x1, y1`` in pixels of the image and the mask probabilities ``(n, h, w)``
        pasted on the image, best score first.
    """
    found = self.inner([image])[0]
    return found["scores"], found["labels"], found["boxes"], found["masks"][:, 0]
