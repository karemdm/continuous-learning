"""The DEIMv2 network of ``det-finetune-deimv2``: the model code of the authors, downloaded on demand.

DEIMv2 is a real-time DETR of the D-FINE lineage (an HGNetv2 backbone, a light encoder, a decoder that refines
each box side as a distribution, a Hungarian loss with matching of dense one-to-one targets). It is not in
``transformers``, and its code is under the DEIMv2 License (research and other non-commercial use only), so
it is not shipped: the server downloads it, unchanged and pinned to a commit, once the person accepted that
licence (``component.detector.code``), and ``_deimv2_code`` checks and loads it. The network is built from
those modules with the architecture of the variant (``component.detector.config``, the configuration file the
authors publish with each checkpoint) and one output per class of the job. ``DeimEngine`` keeps the
loop, the optimiser, the prediction, the weights files and the export of ``_rfdetr.RfDetrEngine``, and
changes:

- the network and its pretrained weights: the tensors of the ``model.safetensors`` of the authors are
  copied by name wherever their shape fits (the class heads, whose shape depends on the number of classes,
  start from the initial values of the authors);
- the loss: ``DEIMCriterion`` (matching-aware focal loss, L1 and generalised IoU on the boxes, the
  fine-grained localisation and self-distillation terms, as D-FINE) over the outputs of the network and of
  its denoising queries;
- the batch-norm layers of the backbone keep their statistics while training (a batch of a few images is too
  small to estimate them);
- the input side: a multiple of 32, 640 for N and Pico, 416 for Femto and 320 for Atto; the images are
  scaled to ``[0, 1]`` without a mean and a standard deviation, as the authors trained them.
"""

import contextlib
import copy
import importlib
import sys
from pathlib import Path
from typing import Any

import _deimv2_code
import numpy as np
from _rfdetr import RfDetrEngine, decode_queries, fit_resolution

STRIDE = 32  # the largest stride of the network: every input side is a multiple of it
CHECK_SIZE = 320  # enough anchors for the queries of every variant
BACKBONE_LR_FACTOR = 0.1
REG_MAX = 32  # the bins of the distribution each box side is refined as
WEIGHT_DICT = {"loss_mal": 1, "loss_bbox": 5, "loss_giou": 2, "loss_fgl": 0.15, "loss_ddf": 1.5}
MATCHER_COSTS = {"cost_class": 2, "cost_bbox": 5, "cost_giou": 2}
LOSSES = ["mal", "boxes", "local"]
CRITERION_GAMMA = 1.5
CRITERION_ALPHA = 0.75
MATCHER_ALPHA = 0.25
MATCHER_GAMMA = 2.0
BATCH_NORM_TYPES = ("BatchNorm2d", "FrozenBatchNorm2d")


def make_network(config: dict[str, Any], classes: int) -> Any:
    """Build a DEIMv2 network of the downloaded modules with one output per class.

    The modules of the authors print while they build; that goes to stderr, since stdout carries the lines of
    the worker protocol.

    Args:
        config: the architecture of the variant (``HGNetv2``, ``HybridEncoder`` or ``LiteEncoder``, and
            ``DEIMTransformer``).
        classes: the classes of the job.

    Returns:
        The ``DEIM`` module (``backbone``, ``encoder``, ``decoder``), with random weights.
    """
    config = copy.deepcopy(config)  # the decoder edits the lists it is given
    module = _deimv2_code.module
    with contextlib.redirect_stdout(sys.stderr):
        backbone = module("backbone.hgnetv2").HGNetv2(**config["HGNetv2"], pretrained=False)
        if "HybridEncoder" in config:
            encoder = module("deim.hybrid_encoder").HybridEncoder(**config["HybridEncoder"])
        else:
            encoder = module("deim.lite_encoder").LiteEncoder(**config["LiteEncoder"])
        decoder = module("deim.deim_decoder").DEIMTransformer(
            **{**config["DEIMTransformer"], "num_classes": classes, "eval_spatial_size": None}
        )
        return module("deim.deim").DEIM(backbone, encoder, decoder)


def make_criterion(classes: int) -> Any:
    """Build the loss of DEIMv2 (the recipe of the authors, without the change of matcher late in a long run).

    Args:
        classes: the classes of the job.

    Returns:
        The ``DEIMCriterion``.
    """
    module = _deimv2_code.module
    with contextlib.redirect_stdout(sys.stderr):
        matcher = module("deim.matcher").HungarianMatcher(
            weight_dict=MATCHER_COSTS, use_focal_loss=True, alpha=MATCHER_ALPHA, gamma=MATCHER_GAMMA
        )
        return module("deim.deim_criterion").DEIMCriterion(
            matcher,
            weight_dict=WEIGHT_DICT,
            losses=LOSSES,
            alpha=CRITERION_ALPHA,
            gamma=CRITERION_GAMMA,
            num_classes=classes,
            reg_max=REG_MAX,
        )


def deim_export_forward(self: Any, image: Any) -> tuple[Any, Any]:
    """The ``forward`` of the exported module: the class scores and the boxes of every query.

    Args:
        self: the module (``inner`` is the network).
        image: the normalised batch.

    Returns:
        ``(scores, boxes)``: the sigmoid of the logits ``(N, queries, classes)`` and the relative
        ``(cx, cy, w, h)`` boxes ``(N, queries, 4)``.
    """
    output = self.inner(image)
    return output["pred_logits"].sigmoid(), output["pred_boxes"]


class DeimEngine(RfDetrEngine):  # type: ignore[misc,unused-ignore]  # a sibling module is Any to mypy
    """DEIMv2 from the downloaded model code, trained and run on one device.

    Args:
        spec: the content of ``spec.json``.
    """

    BACKBONE_PREFIX = "backbone"
    BACKBONE_FACTOR = BACKBONE_LR_FACTOR
    LAYER_DECAY = 1.0  # the convolutional backbone learns at one rate
    KEEP_CLASS_ROWS = False

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__(spec)
        self.criterion: Any = None
        component: dict[str, Any] = (spec.get("component") or {}).get("detector") or {}
        self.code: dict[str, Any] = dict(component.get("code") or {})

    def fit_size(self, asked: int) -> int:
        """Give the input side the network runs at for a resolution asked for.

        Args:
            asked: the resolution, in pixels.

        Returns:
            The nearest multiple of ``STRIDE``.
        """
        return int(fit_resolution(asked, STRIDE))

    def check_size(self) -> int:
        """Give the input side of the self-check.

        Returns:
            ``CHECK_SIZE``.
        """
        return CHECK_SIZE

    def modules(self) -> tuple[Any, Any]:
        """Import ``torch`` and check and load the downloaded code of DEIMv2.

        Returns:
            ``torch`` and the ``deimv2_engine`` package.

        Raises:
            FileNotFoundError: if the spec names no code.
            _deimv2_code.CodeMismatch: if a file of the code is missing or is not the pinned one.
        """
        self.torch = importlib.import_module("torch")
        if not self.code.get("root"):
            raise FileNotFoundError("the model code of DEIMv2 is not downloaded")
        _deimv2_code.load(Path(str(self.code["root"])), dict(self.code.get("files") or {}))
        return self.torch, importlib.import_module(_deimv2_code.PACKAGE)

    def build(
        self,
        classes: list[str],
        pretrained: bool,
        start: Path | None = None,
        examples: list[tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]] | None = None,
    ) -> None:
        """Build the network, with the pretrained weights when asked, its loss and its optimiser.

        Args:
            classes: the class ids of the job.
            pretrained: load ``component.detector.weights`` (always false with ``random_weights``).
            start: the weights of an earlier version with the same classes (a warm start), loaded instead.
            examples: unused (the class heads start from the initial values of the authors).

        Raises:
            FileNotFoundError: if the pretrained weights file is missing.
        """
        torch, _ = self.modules()
        torch.manual_seed(self.seed)
        model = make_network(self.config, len(classes))
        path = start
        if path is None and pretrained and not self.random_weights:
            path = Path(str(self.weights)) if self.weights else None
            if path is None or not path.is_file():
                raise FileNotFoundError(f"weights file not found: {self.weights}")
        if path is not None:
            self.dropped = self.copy_weights(model, path)
        if self.freeze_backbone:
            for name, parameter in model.named_parameters():
                if name.startswith(self.BACKBONE_PREFIX):
                    parameter.requires_grad_(False)
        self.model = model.to(self.device)
        self.criterion = make_criterion(len(classes)).to(self.device)
        self.make_optimiser()

    def copy_weights(self, model: Any, path: Path) -> list[str]:
        """Copy the tensors of a weights file into the network wherever the name and the shape fit.

        Args:
            model: the network.
            path: the ``model.safetensors`` file (pretrained, or of an earlier version).

        Returns:
            The sorted names of the tensors of the file that were not copied (the class heads of another
            number of classes).
        """
        checkpoint = importlib.import_module("safetensors.torch").load_file(str(path))
        own = model.state_dict()
        fitting = {
            name: value
            for name, value in checkpoint.items()
            if name in own and own[name].shape == value.shape
        }
        model.load_state_dict(fitting, strict=False)
        return sorted(set(checkpoint) - set(fitting))

    def train_step(self, pixels: np.ndarray, targets: list[tuple[np.ndarray, np.ndarray]]) -> float:
        """Learn from one batch; the optimiser steps once ``accumulate`` batches were seen.

        Args:
            pixels: float32 ``(N, 3, size, size)``.
            targets: per image, its relative ``(cx, cy, w, h)`` boxes ``(n, 4)`` and class numbers ``(n,)``.

        Returns:
            The loss of the batch.
        """
        torch = self.torch
        self.model.train()
        self.keep_backbone_statistics()
        labels = [
            {
                "labels": torch.from_numpy(classes.astype(np.int64)).to(self.device),
                "boxes": torch.from_numpy(boxes.astype(np.float32)).to(self.device),
            }
            for boxes, classes in targets
        ]
        outputs = self.model(self.tensor(pixels), targets=labels)
        loss = sum(self.criterion(outputs, labels, epoch=0).values())
        (loss / self.accumulate).backward()
        self.accumulated += 1
        if self.accumulated >= self.accumulate:
            self.step()
        return float(loss.detach().cpu())

    def keep_backbone_statistics(self) -> None:
        """Put the batch-norm layers of the backbone in evaluation mode: a small batch cannot fit them."""
        for module in self.model.backbone.modules():
            if type(module).__name__ in BATCH_NORM_TYPES:
                module.eval()

    def predict(self, pixels: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Find the boxes of a batch.

        Args:
            pixels: float32 ``(N, 3, size, size)``.

        Returns:
            Per image: relative ``x, y, w, h`` boxes ``(n, 4)``, class numbers ``(n,)`` and scores ``(n,)``.
        """
        torch = self.torch
        self.model.eval()
        with torch.inference_mode():
            found = self.model(self.tensor(pixels))
            probabilities = found["pred_logits"].float().sigmoid().cpu().numpy()
            centres = found["pred_boxes"].float().cpu().numpy()
        return [decode_queries(probabilities[row], centres[row]) for row in range(probabilities.shape[0])]

    def export_function(self) -> Any:
        """Give the ``forward`` of the exported module.

        Returns:
            ``deim_export_forward``.
        """
        return deim_export_forward

    def prepare_export(self, torch: Any) -> None:
        """Nothing to fix: the anchors of DEIMv2 follow the traced input.

        Args:
            torch: the ``torch`` module (unused).
        """

    def versions(self) -> dict[str, str]:
        """Give the versions of the libraries, for the card.

        Returns:
            ``{torch, torchvision}``.
        """
        torch, _ = self.modules()
        return {
            "torch": str(torch.__version__),
            "torchvision": str(importlib.import_module("torchvision").__version__),
        }
